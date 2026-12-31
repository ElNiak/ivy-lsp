"""What another user puts into the runtime or temporary folder is not used.

Both are ``/tmp`` by default, and several files and one folder of the engine have names
there that any user can foresee: the session id file, the port files, the last logs and
the folder of the sessions. Each is used only when it is this user's own, and a link in
its place is never followed. The user's own files work as before.

The same holds for a workspace marker and for PANTHER, which the engine looks for in
each folder above the one it starts in, and ``/tmp`` can be one of those.

A test cannot give a file to another user, so the reader runs under another user id.
"""

from __future__ import annotations

import asyncio
import errno
import json
import logging
import os
import signal
import stat
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import pytest

from ivy_lsp.core.staging.flat import FlatStagingStrategy
from ivy_lsp.core.workspace.detection import detect_ivy_workspace
from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.observability import (
    get_session_id,
    init_tracer,
    profile,
    resolve_session_log_dir,
    workspace_hash,
)
from ivy_lsp.infra.observability.handlers import DebugTracer, reset_tracer
from ivy_lsp.infra.observability.session import reset_session_pin
from ivy_lsp.infra.utils.shared_folder import OwnRotatingFileHandler, may_be_planted
from ivy_lsp.mcp import client, sidecar
from tests.helpers.editor import Editor
from tests.helpers.entry_point import ivy_lsp_root, read_or_unreadable, run_lsp_child
from tests.helpers.iut_tool import iut_test_tool, panther_root

pytestmark = pytest.mark.unit

_ROOT = "/some/workspace"
_HASH = workspace_hash(_ROOT)
_SESSION = "00893aaf-19fa-41d2-8238-13269b9b3ca0"
_PORT = 4242
_PID = 77


@pytest.fixture
def shared(monkeypatch, tmp_path):
    """The runtime folder of a process that no session source but the file names."""
    for name in (
        "IVY_SESSION_ID",
        "CLAUDE_SESSION_ID",
        "CLAUDE_CODE_SESSION_ID",
        "IVY_OBSERVABILITY_DIR",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    monkeypatch.setenv("IVY_WORKSPACE_ROOT", _ROOT)
    folder = tmp_path / "shared"
    folder.mkdir()
    monkeypatch.setenv("IVY_LSP_RUNTIME_DIR", str(folder))
    reset_config()
    reset_session_pin()
    yield folder
    reset_config()
    reset_session_pin()


@pytest.fixture
def another_user(monkeypatch):
    """Make every file another user's, from when the test calls it."""
    return lambda: monkeypatch.setattr(os, "geteuid", lambda: os.getuid() + 1)


@pytest.fixture
def anothers(monkeypatch):
    """Make a path, and all that is below it, another user's."""
    lstat = os.lstat

    def _give(top: Path) -> None:
        def _theirs(path, **options):
            found = lstat(path, **options)
            if not Path(path).is_relative_to(top):
                return found
            return os.stat_result([*found[:4], found.st_uid + 1, *found[5:]])

        monkeypatch.setattr(os, "lstat", _theirs)

    return _give


@pytest.fixture
def owners(monkeypatch):
    """Give each path to the user whose id stands beside it, and nothing below it."""
    lstat = os.lstat

    def _give(ids: dict[Path, int]) -> None:
        def _of_them(path, **options):
            found = lstat(path, **options)
            uid = ids.get(Path(os.fsdecode(path)), found.st_uid)
            return os.stat_result([*found[:4], uid, *found[5:]])

        monkeypatch.setattr(os, "lstat", _of_them)

    return _give


@pytest.fixture
def not_as_root():
    """Skip a test whose user makes the folders that root is not to own."""
    if os.getuid() == 0:
        pytest.skip("a folder that root owns counts for every user")


@pytest.fixture
def in_five_seconds():
    """End a test that waits for the other end of a pipe."""

    def _held_up(_signal, _frame):
        pytest.fail("a reader waits for the pipe's writer")

    earlier = signal.signal(signal.SIGALRM, _held_up)
    signal.alarm(5)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, earlier)


def _precious(tmp_path: Path, text: str = "mine\n") -> Path:
    """A file outside the shared folder that a link there leads to."""
    target = tmp_path / "precious"
    target.write_text(text)
    target.chmod(0o644)
    return target


# --- Files the engine reads ---------------------------------------------------------

_READ = {
    "session id": (f"ivy-session-{_HASH}.id", _SESSION, get_session_id),
    "workspace slot": (
        f"ivy-mcp-{_HASH}.port",
        _PORT,
        lambda: client.read_port_file(ws_hash=_HASH),
    ),
    "session slot": (
        f"ivy-sidecar-{_HASH}-{_PID}.port",
        _PORT,
        lambda: client.read_session_slot(_HASH, _PID),
    ),
}


@pytest.mark.parametrize("kind", _READ)
class TestAFileThatIsRead:
    def test_the_users_own_closed_file_is_read(self, shared, kind):
        """The plugin writes the session id file with mode 0600."""
        name, value, read = _READ[kind]
        (shared / name).write_text(f"{value}\n")
        (shared / name).chmod(0o600)

        assert read() == value

    def test_a_link_is_not_followed(self, shared, tmp_path, kind):
        name, value, read = _READ[kind]
        (shared / name).symlink_to(_precious(tmp_path, f"{value}\n"))

        assert read() is None

    def test_another_users_file_is_not_read(self, shared, another_user, kind):
        name, value, read = _READ[kind]
        (shared / name).write_text(f"{value}\n")
        assert read() == value

        another_user()

        assert read() is None

    def test_an_old_file_under_a_second_name_is_not_read(self, shared, tmp_path, kind):
        """Another user cannot write it, and can give it its old name again."""
        name, value, read = _READ[kind]
        os.link(_precious(tmp_path, f"{value}\n"), shared / name)

        assert read() is None

    @pytest.mark.usefixtures("in_five_seconds")
    def test_a_pipe_holds_no_reader_up(self, shared, kind):
        name, _value, read = _READ[kind]
        os.mkfifo(shared / name)

        assert read() is None


@pytest.mark.parametrize("text", ["../../elsewhere", "..", "a/b", "a b", "a\nb"])
def test_what_is_no_plain_name_is_no_session_id(shared, text):
    (shared / f"ivy-session-{_HASH}.id").write_text(text)

    assert get_session_id() is None


def test_only_the_users_own_session_slots_are_listed(shared, tmp_path, another_user):
    own = shared / f"ivy-sidecar-{_HASH}-{_PID}.port"
    own.write_text(str(_PORT))
    (shared / f"ivy-sidecar-{_HASH}-78.port").symlink_to(_precious(tmp_path))
    assert client.list_session_slots(_HASH) == [(str(own), _PID)]

    another_user()

    assert client.list_session_slots(_HASH) == []


# --- The port files the engine writes and removes -----------------------------------

_WRITTEN = {
    "workspace slot": lambda: sidecar._write_port_file(_ROOT, _PORT),
    "session slot": lambda: sidecar._write_session_slot(_ROOT, _PORT, _PID),
}


@pytest.mark.parametrize("slot", _WRITTEN)
def test_a_link_in_a_port_files_place_is_replaced(shared, tmp_path, slot):
    path = Path(_WRITTEN[slot]())
    path.unlink()
    target = _precious(tmp_path)
    path.symlink_to(target)

    assert _WRITTEN[slot]() == str(path)

    assert target.read_text() == "mine\n"
    assert not path.is_symlink()
    assert path.read_text() == str(_PORT)
    assert list(shared.iterdir()) == [path]


def test_a_port_file_that_is_not_the_users_own_is_not_removed(shared, another_user):
    path = shared / "ivy-mcp-x.port"
    path.write_text(str(_PORT))

    another_user()

    assert sidecar._remove_port_file(str(path), _PORT) is False
    assert path.exists()


def test_a_server_uses_the_runtime_folder_that_it_is_given(shared, tmp_path):
    """Set to a folder that only the user can open, it closes the shared one out."""
    root = tmp_path / "ws"
    (root / "protocol-testing" / "bgp").mkdir(parents=True)
    model = root / "protocol-testing" / "bgp" / "bgp.ivy"
    model.write_text("#lang ivy1.7\ntype cid\n")
    digest = workspace_hash(str(root.resolve()))
    (shared / f"ivy-session-{digest}.id").write_text(_SESSION)
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("IVY", "CLAUDE", "COV_CORE_", "COVERAGE_"))
    } | {
        "PYTHONPATH": ivy_lsp_root(),
        "IVY_LSP_LOG_FILE": str(tmp_path / "server.log"),
        "IVY_LSP_RUNTIME_DIR": str(shared),
        "IVY_WORKSPACE_ROOT": str(root.resolve()),
        "CLAUDE_CONFIG_DIR": str(tmp_path / "claude"),
    }
    editor = Editor([sys.executable, "-m", "ivy_lsp"], env, root, tmp_path)
    try:
        editor.open(root, model)
        editor.wait_for("ivy/serverReady")
        log = editor.log.read_text()
        assert (shared / f"ivy-mcp-{digest}.port").read_text().isdigit(), log
        assert _SESSION in log
        assert [name for name in os.listdir("/tmp") if digest in name] == []
    finally:
        editor.close()


# --- The last logs ------------------------------------------------------------------


@pytest.mark.usefixtures("in_five_seconds")
@pytest.mark.parametrize("planted", ["link", "second name", "pipe", "other"])
def test_a_log_in_a_shared_folder_is_the_users_own(
    shared, tmp_path, another_user, request, planted
):
    log, target = shared / "ivy-lsp.log", _precious(tmp_path)
    if planted == "link":
        log.symlink_to(target)
    elif planted == "second name":
        os.link(target, log)
    elif planted == "pipe":
        # Its reader is there: without one, no pipe can be opened to write at all.
        os.mkfifo(log)
        reader = os.open(log, os.O_RDONLY | os.O_NONBLOCK)
        request.addfinalizer(lambda: os.close(reader))
    else:
        log.write_text("theirs\n")
        log.chmod(0o644)
        another_user()

    with pytest.raises(OSError):
        OwnRotatingFileHandler(log)

    assert target.read_text() == "mine\n"
    assert stat.S_IMODE(target.stat().st_mode) == 0o644
    if planted == "other":
        assert log.read_text() == "theirs\n"
        assert stat.S_IMODE(log.stat().st_mode) == 0o644


def test_the_users_own_log_is_added_to_and_closed(shared):
    log = shared / "ivy-lsp.log"
    log.write_text("earlier\n")
    log.chmod(0o644)

    handler = OwnRotatingFileHandler(log, maxBytes=20, backupCount=1)
    for text in ("one", "two and longer"):
        handler.emit(logging.makeLogRecord({"msg": text}))
    handler.close()

    assert (shared / "ivy-lsp.log.1").read_text() == "earlier\none\n"
    assert log.read_text() == "two and longer\n"
    assert {stat.S_IMODE(path.stat().st_mode) for path in shared.iterdir()} == {0o600}


def test_a_trace_file_that_is_a_link_leaves_tracing_off(
    shared, tmp_path, monkeypatch, caplog
):
    """The real path is in /tmp, which no test writes to, so the open is redirected."""
    target = _precious(tmp_path)
    (shared / "trace.log").symlink_to(target)
    real_open = os.open

    def _open_here(path, *args, **kwargs):
        if str(path).startswith("/tmp/ivy-lsp-debug-"):
            path = shared / "trace.log"
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", _open_here)
    try:
        assert init_tracer(workspace_root=_ROOT) is None
    finally:
        reset_tracer()

    assert "tracing is off" in caplog.text
    assert target.read_text() == "mine\n"


def test_a_trace_file_the_user_names_may_be_a_link(tmp_path):
    target = _precious(tmp_path)
    (tmp_path / "trace.log").symlink_to(target)
    try:
        tracer = init_tracer(log_path=str(tmp_path / "trace.log"))
        assert isinstance(tracer, DebugTracer)
    finally:
        reset_tracer()

    assert "TRACE STARTED" in target.read_text()


@pytest.mark.parametrize("name", ["of the process", "last resort"])
def test_a_server_does_not_log_through_a_link(tmp_path, name):
    """The real start in a child: it goes on, and logs to standard error alone."""
    target = _precious(tmp_path)
    temporary, site = tmp_path / "temporary", tmp_path / "site"
    temporary.mkdir()
    site.mkdir()
    blocked = tmp_path / "a-file"
    blocked.write_text("")
    env = {
        "IVY_LSP_LOG_FILE": None,
        "TMPDIR": str(temporary),
        "PYTHONPATH": os.pathsep.join((str(site), ivy_lsp_root())),
    }
    if name == "of the process":
        # The child's own number is in the name, so the link is made as it starts.
        (site / "sitecustomize.py").write_text(
            "import os\n"
            f"os.symlink({str(target)!r}, "
            f"f'{temporary}/ivy-lsp-{{os.getpid()}}.log')\n"
        )
        env |= {
            "IVY_WORKSPACE_ROOT": None,
            "IVY_SESSION_ID": None,
            "CLAUDE_SESSION_ID": None,
            "CLAUDE_CODE_SESSION_ID": None,
            "CLAUDE_CONFIG_DIR": str(tmp_path / "no-claude"),
        }
    else:
        (temporary / "last.log").symlink_to(target)
        # No test writes to /tmp: the fixed name there leads to the link here.
        (site / "sitecustomize.py").write_text(
            "import os\n"
            "_open = os.open\n"
            "def _here(path, *args, **kwargs):\n"
            "    if str(path) == '/tmp/ivy-lsp.log':\n"
            f"        path = {str(temporary / 'last.log')!r}\n"
            "    return _open(path, *args, **kwargs)\n"
            "os.open = _here\n"
        )
        env |= {"IVY_SESSION_ID": _SESSION, "IVY_OBSERVABILITY_DIR": str(blocked)}

    returncode, files, _pid = run_lsp_child(tmp_path, hold="return", env=env)

    told = read_or_unreadable(files["stderr"])
    assert returncode == 0, told
    assert target.read_text() == "mine\n"
    assert "cannot be opened" in told and "logging to stderr alone" in told


# --- The folder of the sessions -----------------------------------------------------


class TestTheFolderOfTheSessions:
    @pytest.fixture
    def folder(self, shared, monkeypatch) -> Path:
        monkeypatch.delenv("IVY_WORKSPACE_ROOT")
        reset_config()
        return shared / f"ivy-observability-{os.getuid()}"

    def test_a_free_name_and_the_users_own_folder_are_taken(self, folder):
        for _free_then_the_users_own in range(2):
            assert resolve_session_log_dir(_SESSION) == folder / "sessions" / _SESSION
            assert stat.S_IMODE(folder.stat().st_mode) == 0o700

    @pytest.mark.parametrize("planted", ["link", "other", "just before it is made"])
    def test_a_planted_one_is_left_for_one_nobody_else_can_write(
        self, folder, tmp_path, another_user, planted, monkeypatch, capfd
    ):
        def _plant_a_link(path=folder, *_args, **_kwargs):
            path.symlink_to(tmp_path / "theirs")
            raise FileExistsError(errno.EEXIST, "File exists", str(path))

        (tmp_path / "theirs").mkdir()
        if planted == "link":
            folder.symlink_to(tmp_path / "theirs")
        elif planted == "other":
            folder.mkdir()
            another_user()
        else:
            monkeypatch.setattr(Path, "mkdir", _plant_a_link)

        # The plugin's hooks take the same folder when they meet a planted one.
        private = tmp_path / "claude" / "panther-ivy-plugin" / "observability"
        for _time in range(2):
            assert resolve_session_log_dir(_SESSION) == private / "sessions" / _SESSION
        told = [line for line in capfd.readouterr().err.splitlines() if line]
        assert len(told) == 1
        assert "IVY_OBSERVABILITY_DIR names a folder for them" in told[0]


class TestTheFolderOfTheSessionsInAWorkspace:
    """``.observability`` can be a link that the repository brought."""

    @pytest.fixture(params=[".observability", ".observability/sessions"])
    def linked(self, request, shared, tmp_path) -> tuple[Path, Path]:
        workspace, elsewhere = tmp_path / "ws", tmp_path / "elsewhere"
        link = workspace / request.param
        link.parent.mkdir(parents=True)
        elsewhere.mkdir()
        link.symlink_to(elsewhere)
        subprocess.run(["git", "init", "-q", str(workspace)], check=True)
        return workspace, link

    def _place(self, workspace: Path) -> Path:
        return resolve_session_log_dir(_SESSION, workspace_root=str(workspace))

    def test_the_repositorys_is_passed_over(self, shared, linked, capfd):
        workspace, link = linked
        subprocess.run(["git", "add", "-A"], cwd=workspace, check=True)

        folder = shared / f"ivy-observability-{os.getuid()}"
        for _time in range(2):
            assert self._place(workspace) == folder / "sessions" / _SESSION
        told = capfd.readouterr().err.splitlines()
        assert [f"{link}, a link that the repository holds" in x for x in told] == [
            True
        ]

    def test_the_users_own_is_followed(self, linked, capfd):
        workspace, _link = linked

        expected = workspace / ".observability" / "sessions" / _SESSION
        assert self._place(workspace) == expected
        assert capfd.readouterr().err == ""

    def test_one_that_stays_in_the_workspace_is_too(self, shared, tmp_path):
        workspace = tmp_path / "ws"
        (workspace / "kept").mkdir(parents=True)
        (workspace / ".observability").symlink_to("kept")
        subprocess.run(["git", "init", "-q", str(workspace)], check=True)
        subprocess.run(["git", "add", "-A"], cwd=workspace, check=True)

        expected = workspace / ".observability" / "sessions" / _SESSION
        assert self._place(workspace) == expected


# --- Names that are searched for, or made from a process number ---------------------


@pytest.mark.usefixtures("in_five_seconds")
def test_another_users_staging_folder_is_passed_over(shared, monkeypatch, another_user):
    monkeypatch.setattr(tempfile, "tempdir", str(shared))
    theirs = shared / "ivy-lsp-stage-theirs"
    theirs.mkdir()
    os.mkfifo(theirs / ".ivy-lsp-owner")
    old = time.time() - 7200
    os.utime(theirs, (old, old))
    another_user()

    strategy = FlatStagingStrategy()
    strategy.prepare([], _ROOT)
    strategy.cleanup()

    assert theirs.exists()


def _save_a_profile(monkeypatch, stem: Path, save) -> str:
    """Start a profile and end it, with a yappi whose stats *save* writes."""
    stats = types.SimpleNamespace(save=save)
    monkeypatch.setitem(
        sys.modules,
        "yappi",
        types.SimpleNamespace(
            set_clock_type=lambda _clock: None,
            start=lambda **_options: None,
            stop=lambda: None,
            get_func_stats=lambda: stats,
        ),
    )
    for name in (profile.PROFILE_ENV, profile.STEM_ENV):
        monkeypatch.setenv(name, "")
    try:
        path = profile.start_server_profile("yappi", f"{stem}.log")
        profile.save_active()
    finally:
        profile.reset_active()
    return path


def test_a_profile_is_not_saved_through_a_link(shared, tmp_path, monkeypatch):
    target = _precious(tmp_path)
    stem = shared / f"ivy-lsp-{os.getpid()}"
    Path(f"{stem}.yappi-wall.pstat.tmp-{os.getpid()}").symlink_to(target)

    path = _save_a_profile(
        monkeypatch, stem, lambda path, type: Path(path).write_text(type)
    )

    assert target.read_text() == "mine\n"
    assert not os.path.islink(path)
    assert Path(path).read_text() == "pstat"
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600


def test_a_profile_that_cannot_be_saved_leaves_no_file_behind(
    shared, monkeypatch, capfd
):
    def _no_space(path, type):
        raise OSError(errno.ENOSPC, "No space left on device", path)

    _save_a_profile(monkeypatch, shared / "ivy-lsp-1", _no_space)

    assert "No space left on device" in capfd.readouterr().err
    assert list(shared.iterdir()) == []


# --- A root that the engine finds, or is given ---------------------------------------

_BGP = "protocol-testing/bgp"
_PLUGIN = "panther/plugins/services/testers/panther_ivy"


def _open_to_all(root: Path) -> None:
    """Give a folder and all below it the mode that some disks show for each."""
    for folder in (root, *filter(Path.is_dir, root.rglob("*"))):
        folder.chmod(0o777)


class TestARootInAFolderThatEveryUserWritesTo:
    """As ``/tmp`` is: the engine goes up through it from a start below."""

    @pytest.fixture
    def open_folder(self, tmp_path, monkeypatch) -> Path:
        # Deep enough that no walk up leaves the temporary folder.
        folder = tmp_path.joinpath(*"abcdefghij", "open")
        (folder / "work").mkdir(parents=True)
        folder.chmod(0o1777)
        monkeypatch.delenv("IVY_WORKSPACE_ROOT", raising=False)
        monkeypatch.delenv("IVY_LSP_WORKSPACE_HINT", raising=False)
        reset_config()
        yield folder
        reset_config()

    @staticmethod
    def _mark(folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / ".ivyworkspace").write_text('{"version": 3}')

    def _root(self, start: Path) -> str:
        return detect_ivy_workspace(start_dir=str(start)).workspace_root

    def test_a_marker_there_is_passed_over(self, open_folder, caplog):
        """Whoever owns it: the plugin's rule knows no exception either."""
        self._mark(open_folder)

        assert self._root(open_folder / "work") == str(open_folder / "work")
        assert f"{open_folder / '.ivyworkspace'} is passed over" in caplog.text
        assert "name it in IVY_WORKSPACE_ROOT or --workspace" in caplog.text

    def test_one_in_the_users_own_folder_below_it_is_used(self, open_folder):
        self._mark(open_folder / "work")
        (open_folder / "work" / "deep").mkdir()

        assert self._root(open_folder / "work" / "deep") == str(open_folder / "work")

    def test_a_root_that_the_user_names_is_used(self, open_folder, monkeypatch, caplog):
        """Some disks show every folder as open to all."""
        self._mark(open_folder)
        monkeypatch.setenv("IVY_WORKSPACE_ROOT", str(open_folder))
        reset_config()

        config = detect_ivy_workspace(start_dir=str(open_folder / "work"))

        assert config.workspace_root == str(open_folder)
        assert config.marker_path == str(open_folder / ".ivyworkspace")
        assert "passed over" not in caplog.text

    def test_what_another_user_put_into_it_is_not(
        self, open_folder, monkeypatch, another_user, caplog
    ):
        self._mark(open_folder)
        monkeypatch.setenv("IVY_WORKSPACE_ROOT", str(open_folder))
        reset_config()
        another_user()

        config = detect_ivy_workspace(start_dir=str(open_folder / "work"))

        assert config.marker_path is None
        assert "passed over" in caplog.text

    @pytest.mark.parametrize("mode, used", [(0o1777, False), (0o755, True)])
    def test_a_marker_that_the_hint_leads_to_is_asked_too(
        self, open_folder, monkeypatch, caplog, mode, used
    ):
        """The hint names a place to look at, not the root."""
        self._mark(open_folder)
        open_folder.chmod(mode)
        monkeypatch.setenv("IVY_LSP_WORKSPACE_HINT", str(open_folder))
        reset_config()

        config = detect_ivy_workspace(start_dir=str(open_folder / "work"))

        root = open_folder if used else open_folder / "work"
        assert config.workspace_root == str(root)
        assert (config.detected_by == "hint") is used
        assert ("passed over" in caplog.text) is not used

    @pytest.mark.usefixtures("not_as_root")
    @pytest.mark.parametrize("named", [False, True])
    def test_of_what_root_owns_there_only_a_real_folder_counts(
        self, open_folder, tmp_path, owners, named
    ):
        """No other user can normally make one. The user's own checkout is in each of them."""
        for place in (open_folder / "closed", open_folder / "open", tmp_path / "real"):
            (place / "ws").mkdir(parents=True)
        (open_folder / "open").chmod(0o1777)
        (open_folder / "link").symlink_to(tmp_path / "real")
        (open_folder / "file").write_text("")
        names = ("closed", "open", "link", "file")
        owners({open_folder / name: 0 for name in names})

        def _planted(place: str) -> bool:
            return may_be_planted(str(open_folder / place), named=named)

        assert not _planted("closed/ws")
        assert not _planted("open/ws")
        assert _planted("link/ws")
        assert may_be_planted(str(open_folder), "file", named=named)
        # An open folder of root's is as open as another one.
        assert _planted("open") is not named
        owners({open_folder / "open": 0, open_folder / "open/ws": os.getuid() + 1})
        assert _planted("open/ws")

    @pytest.mark.usefixtures("not_as_root")
    @pytest.mark.parametrize("named", [False, True])
    def test_a_checkout_in_a_folder_that_root_made_there_is_used(
        self, open_folder, owners, caplog, named
    ):
        """``/scratch`` is open to all, and root made the project's folder in it."""
        root = open_folder / "project" / "me" / "ws"
        (root / "deep").mkdir(parents=True)
        data = {"version": 3, "exclude_paths": [_BGP]}
        (root / ".ivyworkspace").write_text(json.dumps(data))
        owners({open_folder / "project": 0})

        config = detect_ivy_workspace(str(root / "deep"), str(root) if named else None)

        assert config.workspace_root == str(root)
        assert config.marker_path == str(root / ".ivyworkspace")
        assert config.exclude_paths == [_BGP]
        assert "is passed over" not in caplog.text

    @pytest.mark.usefixtures("not_as_root")
    @pytest.mark.parametrize("theirs", [False, True])
    def test_the_plugin_of_a_panther_above(self, open_folder, another_user, theirs):
        """Its root is the plugin's folder; ``panther`` in the open one leads there."""
        plugin = open_folder / "panther" / "plugins/services/testers/panther_ivy"
        protocol = plugin / "protocol-testing" / "bgp"
        self._mark(protocol)
        marker = '{"version": 3, "workspace_root_offset": "../.."}'
        (protocol / ".ivyworkspace").write_text(marker)
        if theirs:
            another_user()

        start = open_folder / "work"
        assert self._root(start) == str(start if theirs else plugin)

    @pytest.mark.parametrize(
        "named, theirs, used",
        [(True, False, True), (True, True, False), (False, True, False)],
    )
    def test_a_marker_above_the_root_excludes_folders_when_it_may_be_used(
        self, open_folder, anothers, named, theirs, used
    ):
        """The start is the user's own closed folder, and the marker names it."""
        work, marker = open_folder / "work", open_folder / ".ivyworkspace"
        data = {
            "version": 3,
            "workspace_root_offset": "work",
            "exclude_paths": [_BGP],
        }
        marker.write_text(json.dumps(data))
        if theirs:
            anothers(marker)

        config = detect_ivy_workspace(str(work), str(work) if named else None)

        assert config.workspace_root == str(work)
        assert config.exclude_paths == ([_BGP] if used else [])

    @pytest.mark.parametrize("theirs", [False, True])
    def test_a_marker_of_a_protocol_excludes_folders_unless_it_is_anothers(
        self, open_folder, anothers, caplog, theirs
    ):
        """The user's own marker names an open root, and its folder is open too."""
        for place in (_BGP, self._QUIC):
            data = {
                "version": 3,
                "workspace_root_offset": "../..",
                "exclude_paths": [f"{place}/old"],
            }
            self._mark(open_folder / place)
            (open_folder / place / ".ivyworkspace").write_text(json.dumps(data))
        (open_folder / "protocol-testing").chmod(0o777)
        (open_folder / self._QUIC).chmod(0o777)
        if theirs:
            anothers(open_folder / self._QUIC)

        config = detect_ivy_workspace(str(open_folder / _BGP))

        assert config.workspace_root == str(open_folder)
        own, other = f"{_BGP}/old", f"{self._QUIC}/old"
        assert config.exclude_paths == ([own] if theirs else [own, other])
        assert ("is passed over" in caplog.text) is theirs

    _QUIC = "protocol-testing/quic"

    @pytest.mark.parametrize("mode, used", [(0o1777, False), (0o755, True)])
    @pytest.mark.parametrize("start", ["", _PLUGIN, f"{_PLUGIN}/{_QUIC}"])
    def test_another_users_closed_checkout(
        self, open_folder, anothers, caplog, start, mode, used
    ):
        """An administrator's works, in folders that are closed as well."""
        checkout = open_folder / "theirs"
        plugin = checkout / _PLUGIN
        marker = {
            "version": 3,
            "workspace_root_offset": "../..",
            "workspace_layers": [{"id": "quic", "include_paths": [self._QUIC]}],
            "exclude_paths": [f"{self._QUIC}/old"],
        }
        (plugin / self._QUIC).mkdir(parents=True)
        (plugin / self._QUIC / ".ivyworkspace").write_text(json.dumps(marker))
        (plugin / "panther_ivy.py").write_text("")
        open_folder.chmod(mode)
        anothers(checkout)

        config = detect_ivy_workspace(str(checkout / start))

        assert config.workspace_root == str(plugin if used else checkout / start)
        layers = [layer.id for layer in config.workspace_layers]
        assert layers == (["quic"] if used else [])
        assert config.exclude_paths == ([f"{self._QUIC}/old"] if used else [])
        assert ("is passed over" in caplog.text) is not used

    @pytest.mark.parametrize("theirs", ["", "the link", "what it leads to"])
    def test_a_hint_that_is_a_link(
        self, open_folder, tmp_path, anothers, monkeypatch, theirs
    ):
        """The link, and the folder that it leads to, are asked with those above."""
        link, real = open_folder / "link", tmp_path / "real"
        if theirs == "what it leads to":
            link, real = tmp_path / "link", open_folder / "real"
        self._mark(real / "ws")
        link.symlink_to(real)
        if theirs:
            anothers(link if theirs == "the link" else real)
        monkeypatch.setenv("IVY_LSP_WORKSPACE_HINT", str(link / "ws"))
        reset_config()

        config = detect_ivy_workspace(str(open_folder / "work"))

        assert (config.detected_by == "hint") is not bool(theirs)

    @pytest.mark.parametrize("theirs", [False, True])
    def test_a_named_root_is_taken_as_written_and_its_marker_is_asked(
        self, open_folder, anothers, theirs
    ):
        """As the plugin does it: the folder above the root is another user's."""
        root = open_folder / "checkout" / "ws"
        self._mark(root)
        data = {"version": 3, "exclude_paths": [_BGP]}
        (root / ".ivyworkspace").write_text(json.dumps(data))
        if theirs:
            anothers(open_folder / "checkout")

        config = detect_ivy_workspace(str(root), explicit_workspace=str(root))

        assert config.workspace_root == str(root)
        assert (config.marker_path is None) is theirs
        assert config.exclude_paths == ([] if theirs else [_BGP])

    #: How a later look comes to a root that is open to all: the marker, whether the
    #: root is a checkout, and where the look starts.
    _WAYS = {
        "the marker of the root": ("", False, "deep"),
        "a marker below the start": (_BGP, False, ""),
        "a start in a protocol": (_BGP, False, _BGP),
        "the start is a checkout": (_BGP, True, ""),
        "a start in the checkout": (_BGP, True, "deep"),
        "a start in a protocol of the checkout": (_BGP, True, _BGP),
        "PANTHER around the plugin": (f"{_PLUGIN}/{_BGP}", False, ""),
        "the main tree of a worktree": (_BGP, True, None),
    }
    #: Those that can merge the markers in ``protocol-testing/``, and find it alone.
    _MERGED = frozenset(list(_WAYS)[3:])

    def _tree(self, root: Path, way: str) -> str:
        """Make a root that is open to all, and name where the look at it starts."""
        marked, is_a_checkout, start = self._WAYS[way]
        marker = {
            "version": 3,
            "workspace_layers": [{"id": "bgp", "include_paths": [_BGP]}],
        }
        if marked:
            marker["workspace_root_offset"] = "../.."
        (root / "deep").mkdir(parents=True)
        self._mark(root / marked)
        (root / marked / ".ivyworkspace").write_text(json.dumps(marker))
        if is_a_checkout:
            (root / "panther_ivy.py").write_text("")
        tree = root.with_name(f"{root.name}-tree")
        if start is None:
            gitdir = root / ".git" / "worktrees" / "work"
            gitdir.mkdir(parents=True)
            (gitdir / "commondir").write_text("../..")
            tree.mkdir()
            (tree / ".git").write_text(f"gitdir: {gitdir}\n")
        _open_to_all(root)
        return str(tree if start is None else root / start)

    @pytest.mark.parametrize("way", _WAYS)
    def test_one_counts_at_every_look_once_it_was_named(
        self, open_folder, monkeypatch, caplog, way
    ):
        """``--workspace`` reaches the first look alone, and others follow it."""
        unnamed = self._tree(open_folder / "unnamed", way)
        assert detect_ivy_workspace(unnamed).workspace_layers == []
        assert "is passed over" in caplog.text

        # Another root, as a warning is given once for each.
        root, marked = open_folder / "root", self._WAYS[way][0]
        begin = self._tree(root, way)
        detect_ivy_workspace(begin, explicit_workspace=str(root))
        caplog.clear()
        config = detect_ivy_workspace(begin)
        assert [layer.id for layer in config.workspace_layers] == ["bgp"]
        found = root / _PLUGIN if marked.startswith(_PLUGIN) else root
        assert config.workspace_root == str(found)
        assert "is passed over" not in caplog.text

        # It is enough that the last name on the way is another user's.
        last = "protocol-testing" if way in self._MERGED else ".ivyworkspace"
        lstat = os.lstat

        def _theirs(path, **options):
            found = lstat(path, **options)
            if os.path.basename(path) != last:
                return found
            return os.stat_result([*found[:4], found.st_uid + 1, *found[5:]])

        monkeypatch.setattr(os, "lstat", _theirs)
        assert detect_ivy_workspace(begin).workspace_layers == []


@pytest.mark.usefixtures("no_panther_on_path")
class TestTheProgramOfPanther:
    """``ivy_iut_test`` starts the one that it finds in or above the workspace."""

    @pytest.fixture
    def panther(self, tmp_path) -> tuple[Path, Path, Path]:
        """PANTHER's root, the tester's folder in it, and the sign of a start."""
        ran = tmp_path / "ran"
        root, submodule = panther_root(tmp_path, f"#!/bin/sh\ntouch {ran}\n")
        return root, submodule, ran

    @staticmethod
    def _test(workspace: Path) -> dict:
        tool = iut_test_tool(str(workspace))
        return asyncio.run(tool(protocol="bgp", test_name="t", iut_name="frr_bgp"))

    @pytest.mark.parametrize("mode, runs", [(0o1777, False), (0o755, True)])
    def test_of_a_root_that_the_engine_finds(self, panther, mode, runs):
        root, submodule, ran = panther
        root.chmod(mode)

        result = self._test(submodule)

        assert ran.exists() is runs
        assert ("PANTHER root not found" in result["error"]) is not runs

    @pytest.mark.parametrize("mode, runs", [(0o1777, False), (0o755, True)])
    def test_in_a_folder_above_that_root(self, panther, tmp_path, mode, runs):
        root, submodule, ran = panther
        (root / ".venv").rename(tmp_path / ".venv")
        tmp_path.chmod(mode)

        self._test(submodule)

        assert ran.exists() is runs

    @pytest.mark.parametrize("mode, runs", [(0o1777, False), (0o755, True)])
    def test_of_another_users_closed_checkout(
        self, panther, tmp_path, anothers, mode, runs
    ):
        root, submodule, ran = panther
        tmp_path.chmod(mode)
        anothers(root)

        result = self._test(submodule)

        assert ran.exists() is runs
        assert ("PANTHER root not found" in result["error"]) is not runs

    @pytest.mark.usefixtures("not_as_root")
    def test_of_a_checkout_that_root_made_a_folder_for(self, panther, tmp_path, owners):
        root, submodule, ran = panther
        tmp_path.chmod(0o1777)
        owners({root: 0})

        self._test(submodule)

        assert ran.exists()

    @pytest.mark.parametrize("theirs", [False, True])
    def test_below_a_root_that_the_user_names(
        self, panther, tmp_path, monkeypatch, anothers, theirs
    ):
        """On a disk that shows every folder as open to all."""
        root, submodule, ran = panther
        _open_to_all(root)
        monkeypatch.setenv("IVY_WORKSPACE_ROOT", str(tmp_path))
        reset_config()
        detect_ivy_workspace(start_dir=str(tmp_path))
        if theirs:
            anothers(root / ".venv")

        self._test(submodule)

        reset_config()
        assert ran.exists() is not theirs

    @pytest.mark.usefixtures("not_as_root")
    @pytest.mark.parametrize("theirs", [False, True])
    def test_of_a_root_that_the_user_names(
        self, panther, monkeypatch, another_user, theirs
    ):
        root, _submodule, ran = panther
        root.chmod(0o1777)
        monkeypatch.setenv("IVY_WORKSPACE_ROOT", str(root))
        reset_config()
        detect_ivy_workspace(start_dir=str(root))
        if theirs:
            another_user()

        self._test(root)

        reset_config()
        assert ran.exists() is not theirs

    @pytest.mark.usefixtures("not_as_root")
    def test_above_a_root_that_the_user_names(self, panther, monkeypatch, another_user):
        """The usual layout, on a disk that shows every folder as open to all."""
        root, submodule, ran = panther
        (submodule / _BGP).mkdir(parents=True)
        _open_to_all(root)
        monkeypatch.setenv("IVY_WORKSPACE_ROOT", str(submodule))
        reset_config()
        config = detect_ivy_workspace(start_dir=str(submodule))
        assert config.workspace_root == str(submodule)

        self._test(submodule)
        assert ran.exists()

        ran.unlink()
        another_user()
        refused = self._test(submodule)
        reset_config()
        assert not ran.exists()
        assert "IVY_WORKSPACE_ROOT or --workspace names it" in refused["error"]
