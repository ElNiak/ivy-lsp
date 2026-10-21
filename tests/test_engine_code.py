"""A server reports the engine code it runs, as the launcher handed it.

The plugin's launcher hands every server it starts ``IVY_ENGINE_MODE``,
``IVY_ENGINE_COMMIT``, ``IVY_ENGINE_UNCOMMITTED`` and, after a failed snapshot
export, ``IVY_ENGINE_SNAPSHOT_ERROR``. A server started any other way is handed
none of them and says it was not told. The report is read from the environment
only: no git runs for it.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid

import pytest

from ivy_lsp.infra.engine_code import (
    ENGINE_MODES,
    ENGINE_TOKEN,
    LIVE_FALLBACK,
    LIVE_OPTIN,
    PINNED,
    EngineCode,
    ivy_status_engine,
    running_engine,
)
from ivy_lsp.mcp.client import (
    ROUTE_OWN,
    ROUTE_SLOT,
    HostEngine,
    set_sidecar_host_engine,
    sidecar_host_engine,
)

pytestmark = pytest.mark.unit

_COMMIT = "0123456789abcdef0123456789abcdef01234567"
_OTHER = "fedcba9876543210fedcba9876543210fedcba98"
_ENGINE_VARS = (
    "IVY_ENGINE_MODE",
    "IVY_ENGINE_COMMIT",
    "IVY_ENGINE_UNCOMMITTED",
    "IVY_ENGINE_SNAPSHOT_ERROR",
)


def _env(mode=None, commit=None, uncommitted=None, error=None) -> dict[str, str]:
    """The launcher's engine variables, leaving out each one given as None."""
    values = (mode, commit, uncommitted, error)
    return {k: v for k, v in zip(_ENGINE_VARS, values) if v is not None}


# ---------------------------------------------------------------------------
# The module's constants
# ---------------------------------------------------------------------------


def test_the_token_is_the_literal_the_plugin_finds_the_line_by():
    assert ENGINE_TOKEN == "[ENGINE]"


def test_the_modes_are_the_three_the_launcher_hands():
    assert ENGINE_MODES == ("pinned", "live-optin", "live-fallback")


def test_each_mode_has_a_named_constant():
    assert (PINNED, LIVE_OPTIN, LIVE_FALLBACK) == ENGINE_MODES


# ---------------------------------------------------------------------------
# from_environ and as_dict, in every state
# ---------------------------------------------------------------------------


def test_pinned():
    engine = EngineCode.from_environ(_env("pinned", _COMMIT, "3"))

    assert engine == EngineCode(True, "pinned", _COMMIT, 3, None)
    assert engine.as_dict() == {
        "told": True,
        "mode": "pinned",
        "commit": _COMMIT,
        "uncommitted": 3,
    }
    assert list(engine.as_dict()) == ["told", "mode", "commit", "uncommitted"]


def test_live_optin_with_a_commit():
    engine = EngineCode.from_environ(_env("live-optin", _COMMIT, "0"))

    assert engine.as_dict() == {
        "told": True,
        "mode": "live-optin",
        "commit": _COMMIT,
        "uncommitted": 0,
    }


def test_live_optin_without_a_commit():
    engine = EngineCode.from_environ(_env("live-optin", None, "unknown"))

    assert engine.as_dict() == {
        "told": True,
        "mode": "live-optin",
        "commit": None,
        "uncommitted": "unknown",
    }


def test_live_fallback_with_an_error_carries_it_last():
    engine = EngineCode.from_environ(
        _env("live-fallback", _COMMIT, "2", "git archive failed")
    )

    assert engine.snapshot_error == "git archive failed"
    assert list(engine.as_dict().items()) == [
        ("told", True),
        ("mode", "live-fallback"),
        ("commit", _COMMIT),
        ("uncommitted", 2),
        ("snapshot_error", "git archive failed"),
    ]


def test_live_fallback_without_an_error_has_no_error_key():
    engine = EngineCode.from_environ(_env("live-fallback", _COMMIT, "2"))

    assert engine.snapshot_error is None
    assert "snapshot_error" not in engine.as_dict()


def test_no_variable_is_not_told():
    engine = EngineCode.from_environ({})

    assert engine == EngineCode(False, None, None, None, None)
    assert engine.as_dict() == {"told": False}


def test_a_commit_without_a_mode_is_not_told_and_keeps_no_commit():
    engine = EngineCode.from_environ(
        _env(None, _COMMIT, "4", "an export error nobody asked about")
    )

    assert engine == EngineCode(False, None, None, None, None)
    assert engine.as_dict() == {"told": False}


def test_an_empty_or_blank_mode_is_not_told():
    assert not EngineCode.from_environ(_env("", _COMMIT)).told
    assert not EngineCode.from_environ(_env("   ", _COMMIT)).told


def test_each_value_is_stripped_and_an_empty_one_is_unset():
    engine = EngineCode.from_environ(_env(" pinned\n", f"  {_COMMIT} ", " 7 ", "   "))

    assert engine == EngineCode(True, "pinned", _COMMIT, 7, None)
    assert EngineCode.from_environ(_env("pinned", "  ", "")).commit is None
    assert EngineCode.from_environ(_env("pinned", "  ", "")).uncommitted is None


@pytest.mark.parametrize(
    ("raw", "read"),
    [
        ("12", 12),
        ("0", 0),
        ("unknown", "unknown"),
        (None, None),
        ("", None),
        ("lots", "lots"),
        ("-1", "-1"),
        ("3.5", "3.5"),
        ("²", "²"),  # a digit to str.isdigit, not to int()
    ],
)
def test_uncommitted_is_an_int_unknown_unset_or_the_string_given(raw, read):
    engine = EngineCode.from_environ(_env("pinned", _COMMIT, raw))

    assert engine.uncommitted == read
    assert type(engine.uncommitted) is type(read)


def test_an_unrecognised_mode_is_told_and_kept_as_given():
    engine = EngineCode.from_environ(_env("frozen", _COMMIT, "1"))

    assert engine.as_dict() == {
        "told": True,
        "mode": "frozen",
        "commit": _COMMIT,
        "uncommitted": 1,
    }


def test_none_reads_the_process_environment(monkeypatch):
    for name in _ENGINE_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("IVY_ENGINE_MODE", "pinned")
    monkeypatch.setenv("IVY_ENGINE_COMMIT", _COMMIT)

    assert EngineCode.from_environ() == EngineCode(True, "pinned", _COMMIT, None, None)


# ---------------------------------------------------------------------------
# startup_message: exact strings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("env", "message"),
    [
        (
            _env("pinned", _COMMIT, "3"),
            f"[ENGINE] This server runs engine commit {_COMMIT} (pinned: the engine "
            "snapshot); uncommitted engine files not running: 3",
        ),
        (
            _env("pinned"),
            "[ENGINE] This server runs engine commit an unknown commit (pinned: the "
            "engine snapshot); uncommitted engine files not running: not reported",
        ),
        (
            _env("live-optin", _COMMIT, "unknown"),
            "[ENGINE] This server runs the live engine tree by choice "
            f"(IVY_ENGINE_LIVE) at {_COMMIT}; uncommitted engine files running: "
            "unknown",
        ),
        (
            _env("live-optin", None, "0"),
            "[ENGINE] This server runs the live engine tree by choice "
            "(IVY_ENGINE_LIVE) at an unknown commit; uncommitted engine files "
            "running: 0",
        ),
        (
            _env("live-fallback", _COMMIT, "2", "git archive failed"),
            "[ENGINE] This server runs the live engine tree after a failed snapshot "
            f"export (git archive failed) at {_COMMIT}; uncommitted engine files "
            "running: 2",
        ),
        (
            _env("live-fallback", None, None),
            "[ENGINE] This server runs the live engine tree after a failed snapshot "
            "export (reason not reported) at an unknown commit; uncommitted engine "
            "files running: not reported",
        ),
        (
            _env("frozen", _COMMIT, "1"),
            "[ENGINE] This server was told an unrecognised engine mode 'frozen' at "
            f"{_COMMIT}; uncommitted engine files: 1",
        ),
        (
            _env(None, _COMMIT, "1"),
            "[ENGINE] This server was not told which engine code it runs: it started "
            "without the launcher's engine variables (by hand, or a published "
            "release)",
        ),
    ],
)
def test_startup_message(env, message):
    assert EngineCode.from_environ(env).startup_message() == message


def test_every_startup_message_starts_with_the_token():
    for env in (_env("pinned"), _env("live-optin"), _env("live-fallback"), {}):
        assert EngineCode.from_environ(env).startup_message().startswith(ENGINE_TOKEN)


# ---------------------------------------------------------------------------
# running_engine: this process's, read once
# ---------------------------------------------------------------------------


@pytest.fixture
def process_engine(monkeypatch):
    """Set this process's engine variables; ``running_engine`` re-reads them."""

    def _set(**values) -> None:
        for name in _ENGINE_VARS:
            monkeypatch.delenv(name, raising=False)
        for name, value in _env(**values).items():
            monkeypatch.setenv(name, value)
        running_engine.cache_clear()

    _set()
    yield _set
    running_engine.cache_clear()


def test_running_engine_reads_the_process_environment_once(process_engine, monkeypatch):
    process_engine(mode="pinned", commit=_COMMIT, uncommitted="1")

    first = running_engine()
    monkeypatch.setenv("IVY_ENGINE_COMMIT", _OTHER)

    assert first == EngineCode(True, "pinned", _COMMIT, 1, None)
    assert running_engine() is first


# ---------------------------------------------------------------------------
# The start-up line: every server logs exactly one
# ---------------------------------------------------------------------------

# The child runs the real entry point in MCP mode with the ``mcp`` package made
# absent, so it logs its start-up lines and then exits at the missing package.
_CHILD_SCRIPT = """
import sys


class _McpNotInstalled:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "mcp" or fullname.startswith("mcp."):
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
        return None


sys.meta_path.insert(0, _McpNotInstalled())
sys.argv = ["ivy_lsp", "--mcp", "--workspace", sys.argv[1]]

import ivy_lsp.__main__ as entry

entry.main()
"""


def _ivy_lsp_root() -> str:
    """The checkout the test process imports ``ivy_lsp`` from."""
    import ivy_lsp

    return os.path.dirname(os.path.dirname(os.path.abspath(ivy_lsp.__file__)))


def _start_up_lines(tmp_path, engine_env: dict[str, str]) -> tuple[list[str], str]:
    """Start a server with *engine_env* as its only engine variables.

    Every path the child writes is under *tmp_path*, and no ``IVY``, Claude or
    coverage variable of the session running the suite reaches it.

    Args:
        tmp_path: Directory for every file the child reads or writes.
        engine_env: The engine variables the child is handed.

    Returns:
        The log file's lines carrying the engine token, and the child's stderr.
    """
    workspace = tmp_path / "ws"
    workspace.mkdir()
    log_file = tmp_path / "ivy-lsp.log"
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("COV_CORE_", "COVERAGE_", "CLAUDE", "IVY"))
    }
    env.update(
        {
            "IVY_LSP_LOG_FILE": str(log_file),
            "IVY_LSP_RUNTIME_DIR": str(tmp_path / "run"),
            "IVY_OBSERVABILITY_DIR": str(tmp_path / "obs"),
            "IVY_WORKSPACE_ROOT": str(workspace),
            "IVY_SESSION_ID": f"engine-code-test-{uuid.uuid4().hex}",
            "TMPDIR": str(tmp_path),
            "PYTHONPATH": os.pathsep.join(
                p for p in (_ivy_lsp_root(), env.get("PYTHONPATH")) if p
            ),
            **engine_env,
        }
    )
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD_SCRIPT, str(workspace)],
        cwd=str(tmp_path),
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 1, proc.stderr[-2000:]
    lines = [ln for ln in log_file.read_text().splitlines() if ENGINE_TOKEN in ln]
    return lines, proc.stderr


@pytest.mark.parametrize(
    ("engine_env", "level"),
    [
        (_env("pinned", _COMMIT, "3"), "INFO"),
        (_env("live-optin", None, "unknown"), "INFO"),
        (_env("live-fallback", _COMMIT, "2", "git archive failed"), "WARNING"),
        ({}, "INFO"),
    ],
    ids=["pinned", "live-optin", "live-fallback", "not-told"],
)
def test_a_server_logs_exactly_one_engine_line_at_start(tmp_path, engine_env, level):
    engine = EngineCode.from_environ(engine_env)

    lines, stderr = _start_up_lines(tmp_path, engine_env)

    assert len(lines) == 1, lines
    (line,) = lines
    assert f" ivy_lsp {level}: [MIL:startup] {engine.startup_message()} | " in line
    data = json.loads(line.split(" | ", 1)[1])
    assert data.pop("call_id").startswith("startup-")
    assert data == engine.as_dict()
    # The stderr handler is demoted to WARNING: only a failed export shows there.
    assert (ENGINE_TOKEN in stderr) is (level == "WARNING")


# ---------------------------------------------------------------------------
# ivy_status_engine: the comparison, every branch, and the note
# ---------------------------------------------------------------------------

_ROUTE = (19850, ROUTE_OWN)


def _own(
    mode: str = "pinned",
    commit: str | None = _COMMIT,
    uncommitted: str | None = "0",
) -> EngineCode:
    return EngineCode.from_environ(_env(mode, commit, uncommitted))


def _host(
    mode: str = "pinned",
    commit: str | None = _COMMIT,
    uncommitted: int | str | None = 0,
) -> HostEngine:
    return HostEngine(
        True,
        {"told": True, "mode": mode, "commit": commit, "uncommitted": uncommitted},
    )


def test_no_route_cannot_compare_and_names_no_language_server():
    section = ivy_status_engine(_own(), None, _host())

    assert section == {
        "told": True,
        "mode": "pinned",
        "commit": _COMMIT,
        "uncommitted": 0,
        "language_server": None,
        "comparison": "cannot compare: no Language Server holds this session's route",
    }


def test_the_section_keys_are_in_order():
    own = EngineCode.from_environ(
        _env("live-fallback", _COMMIT, "2", "git archive failed")
    )
    section = ivy_status_engine(own, _ROUTE, _host())

    assert list(section) == [
        "told",
        "mode",
        "commit",
        "uncommitted",
        "snapshot_error",
        "language_server",
        "comparison",
        "note",
    ]


def test_a_route_with_no_host_record_is_not_reported():
    section = ivy_status_engine(_own(), (19851, ROUTE_SLOT), None)

    assert section["language_server"] == {
        "route": "slot",
        "port": 19851,
        "reported": False,
        "engine": None,
    }
    assert section["comparison"] == (
        "cannot compare: the Language Server's /health does not report its engine"
    )


def test_a_host_whose_health_predates_the_field_is_not_reported():
    section = ivy_status_engine(_own(), _ROUTE, HostEngine(False, None))

    assert section["language_server"] == {
        "route": "own",
        "port": 19850,
        "reported": False,
        "engine": None,
    }
    assert section["comparison"] == (
        "cannot compare: the Language Server's /health does not report its engine"
    )


def test_an_unreadable_report_cannot_be_read():
    section = ivy_status_engine(_own(), _ROUTE, HostEngine(True, None))

    assert section["language_server"]["reported"] is True
    assert section["language_server"]["engine"] is None
    assert section["comparison"] == (
        "cannot compare: the Language Server's engine report cannot be read"
    )


def test_this_server_not_told_cannot_compare():
    section = ivy_status_engine(EngineCode.from_environ({}), _ROUTE, _host())

    assert section["told"] is False
    assert (
        section["comparison"] == "cannot compare: this server was not told its engine"
    )


def test_the_language_server_not_told_cannot_compare():
    section = ivy_status_engine(_own(), _ROUTE, HostEngine(True, {"told": False}))

    assert section["language_server"]["engine"] == {"told": False}
    assert section["comparison"] == (
        "cannot compare: the Language Server was not told its engine"
    )


def test_a_report_without_told_is_not_told():
    """A hand-built record whose report lacks ``told`` is read as not told."""
    section = ivy_status_engine(_own(), _ROUTE, HostEngine(True, {}))

    assert section["comparison"] == (
        "cannot compare: the Language Server was not told its engine"
    )


def test_the_section_holds_a_copy_of_the_host_record():
    """Changing the returned section leaves the module's host record as it was."""
    report = {"told": True, "mode": "pinned", "commit": _COMMIT, "uncommitted": 0}
    set_sidecar_host_engine(19850, {"engine": report})
    try:
        section = ivy_status_engine(_own(), _ROUTE, sidecar_host_engine(19850))
        section["language_server"]["engine"]["commit"] = _OTHER

        assert sidecar_host_engine(19850).engine == report
    finally:
        set_sidecar_host_engine(None, {})


def test_this_servers_unknown_commit_cannot_compare():
    section = ivy_status_engine(_own(commit=None), _ROUTE, _host())

    assert section["comparison"] == "cannot compare: this server's commit is unknown"


@pytest.mark.parametrize("commit", [None, 1234, ["x"]])
def test_the_language_servers_unknown_commit_cannot_compare(commit):
    section = ivy_status_engine(_own(), _ROUTE, _host(commit=commit))

    assert section["comparison"] == (
        "cannot compare: the Language Server's commit is unknown"
    )


def test_equal_commits_are_the_same_commit():
    section = ivy_status_engine(_own(), _ROUTE, _host())

    assert section["comparison"] == "same commit"
    assert "note" not in section
    assert section["language_server"] == {
        "route": "own",
        "port": 19850,
        "reported": True,
        "engine": {
            "told": True,
            "mode": "pinned",
            "commit": _COMMIT,
            "uncommitted": 0,
        },
    }


def test_unequal_commits_are_different_commits():
    section = ivy_status_engine(_own(), _ROUTE, _host(commit=_OTHER))

    assert section["comparison"] == "different commits"
    assert "note" not in section


def test_the_earlier_rule_wins():
    """Both sides unknown and the LS unreadable: the unreadable report is named."""
    section = ivy_status_engine(_own(commit=None), _ROUTE, HostEngine(True, None))

    assert section["comparison"] == (
        "cannot compare: the Language Server's engine report cannot be read"
    )


_NOTE = "the commit comparison does not cover uncommitted engine files running live on "


@pytest.mark.parametrize(
    ("own", "host", "who"),
    [
        (_own("live-optin", uncommitted="3"), _host(), "this server"),
        (_own("live-fallback", uncommitted="unknown"), _host(), "this server"),
        (_own(), _host("live-optin", uncommitted=2), "the Language Server"),
        (_own(), _host("live-fallback", uncommitted="unknown"), "the Language Server"),
        (
            _own("live-optin", uncommitted="1"),
            _host("live-fallback", uncommitted=5),
            "both",
        ),
        # A count that is not reported, or not a whole number, may hide running
        # files: only a reported 0 leaves a live side out.
        (_own("live-optin", uncommitted=None), _host(), "this server"),
        (_own(), _host("live-optin", uncommitted=None), "the Language Server"),
        (
            _own("live-optin", uncommitted=None),
            _host("live-optin", uncommitted=None),
            "both",
        ),
        (
            _own("live-optin", uncommitted="junk"),
            _host("live-optin", uncommitted=True),
            "both",
        ),
        (_own("live-fallback", uncommitted="-1"), _host(), "this server"),
        (_own(), _host("live-optin", uncommitted=False), "the Language Server"),
        (
            _own("live-optin", uncommitted="0"),
            _host("live-fallback", uncommitted="lots"),
            "the Language Server",
        ),
    ],
)
def test_the_note_names_the_live_sides_with_uncommitted_files(own, host, who):
    for host_commit, comparison in (
        (_COMMIT, "same commit"),
        (_OTHER, "different commits"),
    ):
        engine = dict(host.engine, commit=host_commit)
        section = ivy_status_engine(own, _ROUTE, HostEngine(True, engine))

        assert section["comparison"] == comparison
        assert section["note"] == _NOTE + who


@pytest.mark.parametrize(
    ("own", "host"),
    [
        # Live with a reported count of no uncommitted files.
        (_own("live-optin", uncommitted="0"), _host("live-fallback", uncommitted=0)),
        # Pinned: uncommitted files are not running, whatever their count.
        (_own("pinned", uncommitted="9"), _host("pinned", uncommitted="unknown")),
        (_own("pinned", uncommitted=None), _host("pinned", uncommitted=None)),
        (_own("pinned", uncommitted="junk"), _host("pinned", uncommitted=True)),
    ],
)
def test_no_note_without_live_uncommitted_files(own, host):
    assert "note" not in ivy_status_engine(own, _ROUTE, host)


def test_no_note_when_the_comparison_could_not_be_made():
    own = _own("live-optin", commit=None, uncommitted="3")

    section = ivy_status_engine(own, _ROUTE, _host())

    assert section["comparison"].startswith("cannot compare")
    assert "note" not in section


# ---------------------------------------------------------------------------
# ivy_status: both modes carry the engine section
# ---------------------------------------------------------------------------


@pytest.fixture
def status_world(process_engine, monkeypatch, tmp_path):
    """No config file, no held route and no host record, restored after."""
    from ivy_lsp.infra.config import reset_config
    from ivy_lsp.mcp import client as sidecar_client

    monkeypatch.delenv("IVY_WORKSPACE_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    held = sidecar_client.get_sidecar_route()
    sidecar_client.set_sidecar_route(None)
    sidecar_client.set_sidecar_host_engine(None, {})
    reset_config()
    yield sidecar_client
    sidecar_client.set_sidecar_route(held)
    sidecar_client.set_sidecar_host_engine(None, {})
    reset_config()


async def _status(tmp_path, mode: str) -> dict:
    from ivy_lsp.mcp.context import ToolContext
    from ivy_lsp.mcp.server import create_mcp_app
    from tests.helpers.mcp_helpers import extract_text

    ctx = ToolContext(root=str(tmp_path), staging_dir=None)
    result = await create_mcp_app(ctx).call_tool("ivy_status", {"mode": mode})
    return json.loads(extract_text(result))


@pytest.mark.parametrize("mode", ["capabilities", "health"])
async def test_ivy_status_with_no_route_reports_this_servers_engine_alone(
    status_world, process_engine, tmp_path, mode
):
    process_engine(mode="pinned", commit=_COMMIT, uncommitted="2")

    status = await _status(tmp_path, mode)

    assert status["engine"] == {
        "told": True,
        "mode": "pinned",
        "commit": _COMMIT,
        "uncommitted": 2,
        "language_server": None,
        "comparison": "cannot compare: no Language Server holds this session's route",
    }


@pytest.mark.parametrize("mode", ["capabilities", "health"])
async def test_ivy_status_compares_with_the_held_routes_host(
    status_world, process_engine, tmp_path, mode
):
    sidecar_client = status_world
    process_engine(mode="live-optin", commit=_COMMIT, uncommitted="1")
    host = {"told": True, "mode": "pinned", "commit": _OTHER, "uncommitted": 0}
    sidecar_client.set_sidecar_route((19850, ROUTE_OWN))
    sidecar_client.set_sidecar_host_engine(19850, {"engine": host})

    status = await _status(tmp_path, mode)

    assert status["engine"] == {
        "told": True,
        "mode": "live-optin",
        "commit": _COMMIT,
        "uncommitted": 1,
        "language_server": {
            "route": "own",
            "port": 19850,
            "reported": True,
            "engine": host,
        },
        "comparison": "different commits",
        "note": _NOTE + "this server",
    }


async def test_ivy_status_reads_no_host_record_of_another_port(
    status_world, process_engine, tmp_path
):
    sidecar_client = status_world
    process_engine(mode="pinned", commit=_COMMIT, uncommitted="0")
    sidecar_client.set_sidecar_route((19851, ROUTE_SLOT))
    sidecar_client.set_sidecar_host_engine(19850, {"engine": {"told": False}})

    status = await _status(tmp_path, "health")

    assert status["engine"]["language_server"] == {
        "route": "slot",
        "port": 19851,
        "reported": False,
        "engine": None,
    }
    assert status["engine"]["comparison"] == (
        "cannot compare: the Language Server's /health does not report its engine"
    )
