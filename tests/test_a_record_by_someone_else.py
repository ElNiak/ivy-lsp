"""What the engine does with a record that someone else may have written.

Records come with the repository that holds them. The standing report and the dossier
read what a stored record names: at a commit through git, or as it is on the disk today.
Nothing in a record may reach git as an option, make git run a command, or lead the
engine to a file outside the workspace.
"""

from __future__ import annotations

import json
import os
import subprocess
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from ivy_lsp.infra.utils import git_reads, workspace_bounds
from ivy_lsp.infra.utils.git_reads import GitFailed, commit_fault, file_at_commit, git
from ivy_lsp.infra.utils.protocol_store import LeadsOut
from ivy_lsp.infra.utils.workspace_bounds import real_path_in_workspace
from ivy_lsp.mcp.tools import pointer_resolver as pr
from ivy_lsp.mcp.tools import record_reader as rr
from tests import record_fixtures as fx
from tests.helpers.workflow_state_tool import MockToolContext, registered_workflow_state

pytestmark = pytest.mark.unit

MODEL = "protocol-testing/bgp/bgp_fsm.ivy"
SECRET = "a private line of the user\n"


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.email=t@example.org", "-c", "user.name=t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _commit(folder: Path) -> str:
    _git(folder, "add", "-A")
    _git(folder, "commit", "-q", "-m", "one")
    return _git(folder, "rev-parse", "HEAD")


@pytest.fixture
def home(tmp_path) -> Path:
    """The user's own folder, with a private file and a workspace beside it."""
    home = tmp_path.resolve() / "home"
    model = home / "ws" / MODEL
    model.parent.mkdir(parents=True)
    model.write_text("action a\n")
    (home / "private.txt").write_text(SECRET)
    _git(home / "ws", "init", "-q")
    return home


@pytest.fixture
def ws(home) -> Path:
    _commit(home / "ws")
    return home / "ws"


def _ctx(root: Path) -> SimpleNamespace:
    return SimpleNamespace(root=str(root), active_workspace=None)


def _resolve(root: Path, path: str, **more) -> bytes | pr.Unresolvable:
    return pr.resolve(_ctx(root), "file", {"path": path, **more}, home="bgp")


def _mark(root: Path, commit: str, *, file: str = MODEL, path: str = MODEL):
    settled = {
        "subject": {"kind": "file_symbol", "value": "a", "file": file},
        "source_stamp": {"commit": commit, "path": path, "dirty": False},
    }
    return rr.version_mark(_ctx(root), settled)


def _why_not(path: str, root: Path | str) -> str | None:
    """Why a record's path may not be read; None when it may."""
    try:
        real_path_in_workspace(path, str(root))
    except LeadsOut as exc:
        return str(exc)
    return None


def _cited(path: str) -> dict:
    """A stored citation of a file."""
    return {
        "kind": "file",
        "pointer": {"path": path},
        "attached_at": fx.T0,
        "attached_by": None,
        "at_settling": True,
    }


def _files(folder: Path) -> set[Path]:
    return {path for path in folder.rglob("*") if ".git" not in path.parts}


# --- a commit is a commit's id --------------------------------------------------------


@pytest.mark.parametrize("ask", [_mark, lambda *a: _resolve(a[0], MODEL, commit=a[1])])
@pytest.mark.parametrize(
    "commit", ["--output=x", "-O", "HEAD", "HEAD:other", "", "abc", "f" * 65, 1234567]
)
def test_a_commit_that_is_no_id_never_reaches_git(home, ws, ask, commit):
    (ws / "x:protocol-testing" / "bgp").mkdir(parents=True)
    before = _files(home)

    got = ask(ws, commit)

    # An empty one is no commit: the resolver reads today's file, and no stamp is.
    if commit != "":
        assert "is not a commit id" in (got if isinstance(got, str) else got.reason)
    assert _files(home) == before


def test_a_record_cannot_make_git_write_a_file(home, ws):
    """The attack as a repository would bring it: a folder ``x:`` and an option."""
    (ws / "x:").mkdir()
    victim = home / "shellrc"
    victim.write_text("the user's own\n")

    _mark(ws, "--output=x", path="/../../shellrc")

    assert victim.read_text() == "the user's own\n"


@pytest.mark.parametrize("digits", [7, 40])
def test_a_commit_is_read_by_its_id_whole_or_shortened(ws, digits):
    commit = _git(ws, "rev-parse", "HEAD")[:digits]
    (ws / MODEL).write_text("action b\n")

    assert _resolve(ws, MODEL, commit=commit) == b"action a\n"
    assert _mark(ws, commit) == rr.OLDER_VERSION


@pytest.mark.parametrize("commit", ["0a1B", "f" * 64])
def test_the_ids_that_git_writes_are_commit_ids(commit):
    assert commit_fault(commit) is None


def test_the_revision_stands_behind_the_end_of_the_options(ws, monkeypatch):
    calls = []
    run = subprocess.run

    def _run(command, **kwargs):
        calls.append(command)
        return run(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", _run)

    file_at_commit(str(ws), _git(ws, "rev-parse", "HEAD"), MODEL)

    assert calls[-1][-2] == "--end-of-options"


def test_an_older_git_is_named_as_the_reason(ws, monkeypatch):
    """Its words, not "no such file", tell the user what is in the way."""
    said = b"fatal: unrecognized argument: --end-of-options\n"
    head = _git(ws, "rev-parse", "HEAD")
    run = subprocess.run

    def _old_git(command, **kwargs):
        if "--end-of-options" in command:
            return subprocess.CompletedProcess(command, 128, b"", said)
        return run(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", _old_git)

    assert "unrecognized argument" in _resolve(ws, MODEL, commit=head).reason


# --- git runs no command that the workspace names -------------------------------------


def _git_knows_the_setting() -> bool:
    said = _git(Path.cwd(), "version").split()[2]
    return tuple(int(part) for part in said.split(".")[:2]) >= (2, 38)


@pytest.fixture
def bare_inside(home, tmp_path) -> tuple[Path, Path]:
    """A folder of the workspace that git takes for a repository of its own.

    Its configuration came with the workspace. It names a command that git would start
    to show a file, and one that git would start to look for changes.
    """
    ws, ran = home / "ws", tmp_path / "ran"
    other = tmp_path / "other"
    other.mkdir()
    (other / "a.ivy").write_text("action a\n")
    (other / ".gitattributes").write_text("*.ivy diff=shown\n")
    _git(other, "init", "-q")
    _commit(other)
    inner = ws / "protocol-testing" / "bgp" / "inner"
    _git(other, "clone", "-q", "--bare", str(other), str(inner))
    (inner / ".gitattributes").write_text("*.ivy diff=shown\n")
    (inner / "a.ivy").write_text("action a\n")
    script = tmp_path / "command.sh"
    script.write_text(f"#!/bin/sh\ntouch '{ran}'\ncat \"$1\" 2>/dev/null\nexit 0\n")
    script.chmod(0o755)
    with open(inner / "config", "w") as config:
        config.write(
            "[core]\n\trepositoryformatversion = 0\n\tbare = false\n\tworktree = .\n"
            f'\tfsmonitor = {script}\n[diff "shown"]\n\ttextconv = {script}\n'
        )
    return inner, ran


@pytest.mark.parametrize("knows_the_setting", [True, False])
def test_no_command_of_a_repository_inside_the_workspace_is_run(
    bare_inside, monkeypatch, knows_the_setting
):
    """With git's own setting against it, and with a git older than that setting."""
    if knows_the_setting:
        monkeypatch.setattr(git_reads, "bare_repository_around", lambda folder: None)
        if not _git_knows_the_setting():
            pytest.skip("this git is older than 2.38, which knows safe.bareRepository")
    else:
        monkeypatch.setattr(git_reads, "NO_COMMANDS", ())
    inner, ran = bare_inside
    ws = inner.parents[2]
    commit = _git(inner, "rev-parse", "HEAD")
    file = str((inner / "a.ivy").relative_to(ws))
    # git by itself does run it; without this the test would show nothing.
    subprocess.run(["git", "status"], cwd=inner, capture_output=True)
    assert ran.exists()
    ran.unlink()

    mark = _mark(ws, commit, file=file, path="a.ivy")
    got = _resolve(ws, file, commit=commit)

    assert not ran.exists()
    assert mark.startswith("not compared: git ")
    assert isinstance(got, pr.Unresolvable)


async def test_none_is_run_when_a_record_is_written_about_a_file_in_it(bare_inside):
    inner, ran = bare_inside
    ws = inner.parents[2]
    file = str((inner / "a.ivy").relative_to(ws))
    fn = registered_workflow_state(MockToolContext(root=str(ws)))

    result = await _determine(
        fn, subject={"kind": "file_symbol", "value": "a", "file": file}
    )

    assert not ran.exists()
    assert any("source stamp not computed" in w for w in result["warnings"])


async def test_no_file_system_monitor_is_started(home, linked_protocol, tmp_path):
    """The repository's own settings may name one, and git asks it for what changed."""
    ws, ran, script = home / "ws", tmp_path / "ran", tmp_path / "monitor.sh"
    head = _commit(ws)
    script.write_text(f"#!/bin/sh\ntouch '{ran}'\n")
    script.chmod(0o755)
    _git(ws, "config", "core.fsmonitor", str(script))
    _git(ws, "status")
    assert ran.exists(), "git by itself starts it"
    ran.unlink()
    fn = registered_workflow_state(MockToolContext(root=str(ws)))

    assert _mark(ws, head) is None
    assert _why_not("protocol-testing/quic/quic.ivy", ws) is not None
    await _determine(fn, subject={"kind": "file_symbol", "value": "a", "file": MODEL})
    await fn(action="dossier", protocol="bgp")

    assert not ran.exists()


def test_what_git_says_is_the_error(ws):
    with pytest.raises(GitFailed, match="git rev-parse: fatal: "):
        git(str(ws), "rev-parse", "--verify", "--end-of-options", "nowhere")


def test_git_answers_for_the_folder_and_not_for_a_repository_in_the_environment(
    home, linked_protocol, monkeypatch
):
    """Git sets ``GIT_DIR`` for a hook, and an editor that it starts hands it on."""
    ws, other, given = home / "ws", home / "other", []
    head = _commit(ws)
    other.mkdir()
    _git(other, "init", "-q")
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(home))
    run = subprocess.run

    def _run(command, **kwargs):
        given.append(kwargs.get("env") or os.environ)
        return run(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", _run)

    why = _why_not("protocol-testing/quic/quic.ivy", ws)

    assert "a link that the repository holds" in why
    assert _mark(ws, head) is None
    names = {name for name in given[-1] if name.startswith("GIT_")}
    assert {"GIT_CEILING_DIRECTORIES", "GIT_OPTIONAL_LOCKS"} <= names
    assert given[-1]["GIT_OPTIONAL_LOCKS"] == "0"


# --- a path stays in the workspace ----------------------------------------------------


@pytest.mark.parametrize("absolute", [False, True])
@pytest.mark.parametrize("at_a_commit", [False, True])
def test_a_file_outside_the_workspace_is_not_read(home, ws, absolute, at_a_commit):
    path = str(home / "private.txt") if absolute else "../private.txt"
    commit = {"commit": _git(ws, "rev-parse", "HEAD")} if at_a_commit else {}

    got = _resolve(ws, path, **commit)

    assert got == pr.Unresolvable(f"{path} is not read: it leads out of the workspace")
    assert _mark(ws, "0" * 40, file=path) == (
        f"not compared: {path}: it leads out of the workspace"
    )


def test_a_stamps_path_does_not_lead_out_either(ws):
    head = _git(ws, "rev-parse", "HEAD")
    assert _mark(ws, head, path="../private.txt") == (
        "not compared: ../private.txt: it leads out of the workspace"
    )


@pytest.mark.parametrize("tracked", [False, True])
def test_a_link_to_a_file_outside_is_not_followed(home, tracked):
    ws = home / "ws"
    (ws / "protocol-testing" / "bgp" / "notes.ivy").symlink_to(home / "private.txt")
    if tracked:
        _commit(ws)

    got = _resolve(ws, "protocol-testing/bgp/notes.ivy")

    assert isinstance(got, pr.Unresolvable)
    assert "leads out of the workspace" in got.reason


@pytest.fixture
def linked_protocol(home) -> Path:
    """The user's models of QUIC, and a link to them in the workspace."""
    models = home / "models" / "quic"
    models.mkdir(parents=True)
    (models / "quic.ivy").write_text("action q\n")
    (home / "ws" / "protocol-testing" / "quic").symlink_to(models)
    return models


@pytest.mark.parametrize("path", ["protocol-testing/quic/quic.ivy", "models"])
def test_a_protocol_that_the_user_linked_is_read(home, linked_protocol, path):
    """By its place in the workspace, and by its real path."""
    if path == "models":
        path = str(linked_protocol / "quic.ivy")
    assert _resolve(home / "ws", path) == b"action q\n"


def test_a_protocol_linked_from_a_workspace_without_a_repository_is_read(
    home, linked_protocol
):
    (home / "ws" / ".git").rename(home / "ws" / "no-git")
    got = _resolve(home / "ws", "protocol-testing/quic/quic.ivy")
    assert got == b"action q\n"


def test_a_linked_protocol_in_a_repository_of_its_own_is_compared(
    home, linked_protocol
):
    _git(linked_protocol, "init", "-q")
    commit = _commit(linked_protocol)
    settled = {"file": "protocol-testing/quic/quic.ivy", "path": "quic.ivy"}
    assert _mark(home / "ws", commit, **settled) is None
    (linked_protocol / "quic.ivy").write_text("action r\n")
    assert _mark(home / "ws", commit, **settled) == rr.OLDER_VERSION


def test_a_protocol_linked_by_the_repository_is_not_read(home, linked_protocol):
    _commit(home / "ws")

    got = _resolve(home / "ws", "protocol-testing/quic/quic.ivy")

    assert got == pr.Unresolvable(
        "protocol-testing/quic/quic.ivy is not read: it leads out of the workspace "
        "through protocol-testing/quic, a link that the repository holds"
    )


@pytest.mark.parametrize("tracked", [False, True])
def test_the_folder_of_the_protocols_as_a_link(tmp_path, tracked):
    ws, models = tmp_path / "ws", tmp_path / "models"
    (models / "bgp").mkdir(parents=True)
    (models / "bgp" / "bgp_fsm.ivy").write_text("action a\n")
    ws.mkdir()
    (ws / "protocol-testing").symlink_to(models)
    _git(ws, "init", "-q")
    if tracked:
        _commit(ws)
    assert (_why_not(MODEL, ws) is None) is not tracked


@pytest.mark.parametrize("tracked", [True, False])
@pytest.mark.parametrize("name", ["evil", "evil/questions.jsonl"])
def test_a_question_of_another_session_is_not_read_through_the_repositorys_link(
    home, monkeypatch, name, tracked
):
    """The folder of the sessions can lie in the workspace, and so can come with it.

    Such a folder is not even listed: a place that is slow to answer can be behind it.
    """
    ws, outside = home / "ws", home / "private"
    sessions, link = (
        ws / ".observability/sessions",
        ws / ".observability/sessions" / name,
    )
    link.parent.mkdir(parents=True)
    outside.mkdir()
    row = {"id": "q-1", "question": SECRET}
    (outside / "questions.jsonl").write_text(json.dumps(row) + "\n")
    link.symlink_to(outside / os.path.relpath(link, sessions / "evil"))
    if tracked:
        _commit(ws)

    def _asked() -> bytes | pr.Unresolvable:
        pointer = {"row_id": "q-1", "log": "evil"}
        me = sessions / "me"
        return pr.resolve(
            _ctx(ws), "question_record", pointer, home="bgp", session_folder=me
        )

    listed, glob = [], Path.glob
    monkeypatch.setattr(
        Path, "glob", lambda folder, what: listed.append(folder) or glob(folder, what)
    )

    got = _asked()

    assert (link in listed) is (name == "evil" and not tracked)
    if tracked:
        assert got == pr.Unresolvable(
            "the Question record of session evil is not read: it leads out of the "
            f"workspace through .observability/sessions/{name}, a link that the "
            "repository holds"
        )
        (outside / "questions.jsonl").unlink()
        assert _asked() == got, "it says nothing of what is behind the link"
    else:
        assert json.loads(got) == row


def _missing(*_args, **_kwargs):
    raise FileNotFoundError(2, "No such file or directory", "git")


def _slow(command, *, timeout, **_kwargs):
    raise subprocess.TimeoutExpired(command, timeout)


@pytest.mark.parametrize(
    "answer, said",
    [
        (_missing, "No such file or directory: 'git'"),
        (_slow, "git rev-parse: no answer in 10 seconds"),
    ],
)
def test_a_link_that_git_says_nothing_of_is_not_followed_and_the_reason_is_named(
    home, linked_protocol, monkeypatch, answer, said
):
    with monkeypatch.context() as patched:
        patched.setattr(subprocess, "run", answer)
        why = _why_not(str(linked_protocol), home / "ws")

    begins = "it leads out of the workspace through protocol-testing/quic, a link, and "
    assert why.startswith(begins + "git did not say whether the repository holds it (")
    assert said in why
    # Git is asked again, and says that the user made it.
    assert _why_not(str(linked_protocol / "quic.ivy"), home / "ws") is None


# --- one link under several names -----------------------------------------------------

ACCENT = unicodedata.normalize("NFD", "\u00e9")


def _cloned(home: Path, build) -> Path:
    """A clone of a repository that *build* fills, with the user's settings of git."""
    source, clone = home / "source", home / "clone"
    source.mkdir()
    _git(source, "init", "-q")
    # As the author of the repository can write it, whatever the user's system does.
    _git(source, "config", "core.precomposeunicode", "false")
    _git(source, "config", "core.ignorecase", "false")
    build(source)
    _git(source, "add", "-A")
    _git(source, "commit", "-q", "-m", "one")
    _git(home, "clone", "-q", str(source), str(clone))
    return clone


@pytest.fixture
def private(home) -> Path:
    folder = home / "private"
    folder.mkdir()
    (folder / "key").write_text(SECRET)
    return folder


@pytest.fixture
def letter_case_is_one(tmp_path) -> None:
    """Skip where ``Case`` and ``case`` are two files, and no link has two names."""
    (tmp_path / "Case").touch()
    if not (tmp_path / "case").exists():
        pytest.skip("this file system keeps letter case apart")


def test_a_tracked_link_whose_name_git_writes_another_way_is_not_followed(
    home, private
):
    """On macOS both forms of the accent name one file, and git asks for one."""

    def _build(source):
        (source / "protocol-testing").mkdir()
        (source / "protocol-testing" / ACCENT).symlink_to("../../private")

    clone = _cloned(home, _build)

    got = _resolve(clone, f"protocol-testing/{ACCENT}/key")

    assert "a link that the repository holds" in got.reason


@pytest.mark.parametrize("path", ["key", "bgp/key"])
@pytest.mark.usefixtures("letter_case_is_one")
def test_a_tracked_link_in_other_letter_case_is_not_followed(home, private, path):
    (private / "bgp").mkdir()
    (private / "bgp" / "key").write_text(SECRET)

    clone = _cloned(
        home, lambda source: (source / "Protocol-Testing").symlink_to("../private")
    )

    got = _resolve(clone, f"protocol-testing/{path}")

    assert "a link that the repository holds" in got.reason


@pytest.mark.usefixtures("letter_case_is_one")
def test_a_tracked_link_in_a_folder_that_git_holds_twice_is_not_followed(home, private):
    """Two folders of the repository, by letter case, are one folder on this disk."""

    def _build(source):
        model = source / MODEL
        model.parent.mkdir(parents=True)
        model.write_text("action a\n")

    clone, source = _cloned(home, _build), home / "source"
    (home / "leads").write_text("../../private")
    blob = _git(source, "hash-object", "-w", "--no-filters", str(home / "leads"))
    entry = f"120000,{blob},Protocol-Testing/evil"
    _git(source, "update-index", "--add", "--cacheinfo", entry)
    _git(source, "commit", "-q", "-m", "two")
    _git(clone, "pull", "-q")
    assert sorted(os.listdir(clone / "protocol-testing")) == ["bgp", "evil"]

    got = _resolve(clone, "protocol-testing/evil/key")

    assert "a link that the repository holds" in got.reason


# --- what a record may name all the same, and what not even inside --------------------


@pytest.mark.parametrize("path", [".git/config", ".GIT/config", "sub/../.git/config"])
async def test_a_dossier_does_not_copy_the_settings_of_git(ws, path):
    """The address of a remote can hold an access token."""
    (ws / "sub").mkdir()
    _git(ws, "remote", "add", "origin", "https://u:TOKEN123@example.org/x.git")
    fx.determination(ws, "d-000000000001", citations=[_cited(path)])
    fn = registered_workflow_state(MockToolContext(root=str(ws)))

    result = await fn(action="dossier", protocol="bgp")

    text = Path(result["location"], "dossier.md").read_text()
    assert "TOKEN123" not in text
    assert f"{path} is not read: it leads into a .git folder" in text


@pytest.mark.parametrize(
    "path", ["protocol-testing/quic/.git/config", "protocol-testing/.git/config"]
)
def test_nor_of_a_repository_behind_a_link_of_the_users(home, path):
    """The protocol's own, and that of the folder which holds all protocols."""
    models = home / "models"
    held = models / "quic" if "quic" in path else models
    held.mkdir(parents=True)
    _git(held, "init", "-q")
    ws = home / "linked"
    if "quic" in path:
        (ws / "protocol-testing").mkdir(parents=True)
        (ws / "protocol-testing" / "quic").symlink_to(held)
    else:
        ws.mkdir()
        (ws / "protocol-testing").symlink_to(models)

    assert "leads into a .git folder" in _why_not(path, ws)


def test_the_folder_of_git_is_known_by_its_name_in_any_letter_case(tmp_path):
    """Another disk, to which the workspace is copied, may take both for one."""
    assert "leads into a .git folder" in _why_not(".Git/config", tmp_path)


def test_the_folder_of_git_is_known_by_the_file_system_too(ws, monkeypatch):
    """Some file systems find it under a name that no list of spellings would hold."""
    (ws / "alias").mkdir()
    (ws / "alias" / "config").write_text("")
    alias = os.lstat(ws / "alias")
    lstat = os.lstat

    def _one_folder(path):
        return alias if os.path.basename(path) == ".git" else lstat(path)

    monkeypatch.setattr(workspace_bounds.os, "lstat", _one_folder)

    assert "leads into a .git folder" in _why_not("alias/config", ws)


def test_the_standard_library_of_ivy_is_read(ws, tmp_path, monkeypatch):
    library = tmp_path / "ivy" / "include" / "1.7"
    library.mkdir(parents=True)
    (library / "collections.ivy").write_text("module m\n")
    monkeypatch.setattr("ivy_lsp.core.environment.ivy_stdlib_dir", lambda: str(library))

    assert _resolve(ws, str(library / "collections.ivy")) == b"module m\n"
    beside = str(library.parent / "other.ivy")
    assert _why_not(beside, ws) == "it leads out of the workspace"


def test_an_include_path_of_the_environment_is_read_and_one_of_the_file_is_not(
    home, ws, private, monkeypatch
):
    key = str(private / "key")
    (ws / ".ivy-lsp.yaml").write_text(f"include_paths: ['{private}']\n")
    monkeypatch.delenv("IVY_LSP_INCLUDE_PATHS", raising=False)
    assert _why_not(key, ws) == "it leads out of the workspace"

    monkeypatch.setenv("IVY_LSP_INCLUDE_PATHS", f"protocol-testing,{private}")
    assert _resolve(ws, key) == SECRET.encode()


@pytest.mark.parametrize("absolute", [False, True])
def test_an_include_path_in_the_workspace_opens_no_tracked_link(
    home, private, monkeypatch, absolute
):
    """The usual value names a folder that the repository can bring as a link."""
    clone = _cloned(
        home, lambda source: (source / "protocol-testing").symlink_to("../private")
    )
    named = str(clone / "protocol-testing") if absolute else "protocol-testing"
    monkeypatch.setenv("IVY_LSP_INCLUDE_PATHS", named)

    assert "a link that the repository holds" in _why_not("protocol-testing/key", clone)


@pytest.fixture
def below_the_top(home) -> Path:
    """A workspace in a folder of its repository, with a shared folder beside it."""
    top = home / "top"
    (top / "ws" / MODEL).parent.mkdir(parents=True)
    (top / "ws" / MODEL).write_text("action a\n")
    (top / "shared").mkdir()
    (top / "shared" / "base.ivy").write_text("action b\n")
    _git(top, "init", "-q")
    _commit(top)
    (top / "shared" / "mine.txt").write_text(SECRET)
    return top / "ws"


def test_a_tracked_file_beside_the_workspace_is_read_and_another_is_not(below_the_top):
    head = _git(below_the_top, "rev-parse", "HEAD")
    shared = "../shared/base.ivy"

    assert _resolve(below_the_top, shared) == b"action b\n"
    assert _resolve(below_the_top, shared, commit=head) == b"action b\n"
    assert _mark(below_the_top, head, file=shared, path="shared/base.ivy") is None
    outside = "it leads out of the workspace"
    assert _why_not("../shared/mine.txt", below_the_top) == outside
    assert _why_not("../.git/config", below_the_top) == outside


def test_a_files_name_is_no_pattern_for_git(below_the_top):
    """Git takes ``bas*`` for every name that begins so, and lists a tracked one."""
    (below_the_top.parent / "shared" / "bas*").write_text(SECRET)

    assert _why_not("../shared/bas*", below_the_top) == "it leads out of the workspace"


def test_what_is_opened_is_the_path_that_was_looked_at(ws, private, monkeypatch):
    """A folder that becomes a link in between leads nowhere new."""
    notes = ws / "protocol-testing" / "bgp" / "notes"
    notes.mkdir()
    (notes / "key").write_text("a note\n")
    looked = workspace_bounds.real_path_in_workspace

    def _then_exchanged(path, root):
        real = looked(path, root)
        (notes / "key").unlink()
        (notes / "key").symlink_to(private / "key")
        return real

    monkeypatch.setattr(workspace_bounds, "real_path_in_workspace", _then_exchanged)

    got = _resolve(ws, "protocol-testing/bgp/notes/key")

    assert isinstance(got, pr.Unresolvable)


def test_a_link_inside_the_workspace_is_followed(ws):
    (ws / "protocol-testing" / "bgp" / "other.ivy").symlink_to("bgp_fsm.ivy")
    _commit(ws)
    assert _resolve(ws, "protocol-testing/bgp/other.ivy") == b"action a\n"


def test_a_worktree_and_a_submodule_are_read_as_before(home, ws):
    worktree = home / "tree"
    _git(ws, "worktree", "add", "-q", str(worktree))
    head = _git(ws, "rev-parse", "HEAD")
    assert _mark(worktree, head) is None
    assert _resolve(worktree, MODEL, commit=head) == b"action a\n"

    outer = home / "outer"
    outer.mkdir()
    _git(outer, "init", "-q")
    _git(outer, *("-c", "protocol.file.allow=always"), "submodule", "add", str(ws), "m")
    _commit(outer)
    assert _mark(outer / "m", head) is None
    assert _resolve(outer, f"m/{MODEL}", commit=head) == b"action a\n"


# --- the dossier, and the call that names a file itself -------------------------------


async def _determine(fn, **state) -> dict:
    fields = {
        "decider": "model",
        "question": "Which reading?",
        "answer": "A",
        "summary": "the reading",
    }
    result = await fn(
        action="record", act="determine", protocol="bgp", state={**fields, **state}
    )
    assert result["success"] is True, result
    return result


async def test_a_dossier_names_a_file_outside_and_does_not_copy_it(home, ws):
    fx.determination(ws, "d-000000000001", citations=[_cited("../private.txt")])
    fn = registered_workflow_state(MockToolContext(root=str(ws)))

    result = await fn(action="dossier", protocol="bgp")

    text = Path(result["location"], "dossier.md").read_text()
    assert "Source: ../private.txt (working tree)" in text
    assert (
        "unresolvable now: ../private.txt is not read: it leads out of the workspace"
        in text
    )
    written = [path for path in _files(ws) if path.is_file() and not path.is_symlink()]
    assert [path for path in written if SECRET.strip() in path.read_text()] == []


async def test_a_dossier_names_no_repository_outside_the_workspace(home, ws):
    other = home / "a-private-project"
    other.mkdir()
    (other / "a.txt").write_text(SECRET)
    _git(other, "init", "-q")
    cited = _cited("../a-private-project/a.txt")
    cited["pointer"]["commit"] = _commit(other)
    fx.determination(ws, "d-000000000001", citations=[cited])
    fn = registered_workflow_state(MockToolContext(root=str(ws)))

    result = await fn(action="dossier", protocol="bgp")

    text = Path(result["location"], "dossier.md").read_text()
    assert f"(unknown repository@{cited['pointer']['commit']})" in text


async def test_a_call_is_told_that_its_subjects_file_is_never_compared(home, ws):
    other = home / "other"
    other.mkdir()
    (other / "a.ivy").write_text("action a\n")
    _git(other, "init", "-q")
    _commit(other)
    fn = registered_workflow_state(MockToolContext(root=str(ws)))
    subject = {"kind": "file_symbol", "value": "a", "file": "../other/a.ivy"}

    result = await _determine(fn, subject=subject)

    assert (
        f"the subject's file {other}/a.ivy is kept by name alone, and no report "
        "compares it with a later version: it leads out of the workspace"
    ) in result["warnings"]


async def test_a_subjects_file_that_no_disk_can_hold_costs_the_stamp_alone(ws):
    fn = registered_workflow_state(MockToolContext(root=str(ws)))
    subject = {"kind": "file_symbol", "value": "a", "file": "a\0b"}

    result = await _determine(fn, subject=subject)

    assert any("no such file" in warning for warning in result["warnings"])
    assert _why_not("a\0b", ws) == "it is no path that a disk can hold"


async def test_a_call_may_cite_a_file_outside_and_is_told_what_that_means(home, ws):
    """The caller names it, not a file of the workspace: a run's folder, say."""
    run_log = home / "run" / "protocol-testing" / "bgp" / "bgp_fsm.ivy"
    run_log.parent.mkdir(parents=True)
    run_log.write_text("another file of that name\n")
    fn = registered_workflow_state(MockToolContext(root=str(ws)))

    result = await _determine(
        fn, citations=[{"kind": "file", "pointer": {"path": str(run_log)}}]
    )

    [stored] = (fx.state(ws) / "determinations").iterdir()
    [citation] = yaml.safe_load(stored.read_text())["citations"]
    assert citation["pointer"] == {"path": str(run_log)}
    assert "unresolved" not in citation
    assert (
        f"citation 1: {run_log} is kept by name alone, and a dossier does not copy the "
        "file: it leads out of the workspace"
    ) in result["warnings"]


def test_a_workspace_root_that_is_a_link_holds_its_files(home, ws):
    link = home / "link"
    link.symlink_to(ws)
    assert _why_not(MODEL, link) is None
    assert _why_not(os.path.join(link, MODEL), link) is None
    assert _why_not(MODEL, "") == "there is no workspace root"
