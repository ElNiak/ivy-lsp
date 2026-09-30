"""One argument validator at every protocol-identifier join, and ``runtime_dir``.

Engine Landing ticket 16 (rulings of tickets 27, 50 and the plan-time rulings
P1/P2 on 16):

- a protocol identifier (``protocol``, ``iut_name``, ``reference_protocol``)
  matches ``[A-Za-z0-9_-]+`` before any tool joins it into a filesystem path,
  through ONE helper in ``mcp/tools/_helpers.py``; a refusal names the argument
  and never quotes file content;
- ``ivy_iut_test``'s ``config_path`` is contained under the PANTHER root;
- the engine's runtime files (port file, session-id file, observability
  fallback, heartbeat) live under the configured ``runtime_dir``;
- every touched file ends with no silent broad ``except``.

Every ``ivy_lsp`` import sits inside a test function or fixture, so a missing
symbol fails the one row that needs it rather than the whole file at collection.
The helper's name, ``validated_identifier_or_error(argument, value)``, is this
file's choice: it returns ``None`` for an identifier and an ``error_response``
dict otherwise.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

import pytest
import yaml
from _silent_handlers import find_silent_broad_handlers

from tests.helpers.mcp_helpers import extract_text, get_mcp_app

pytestmark = pytest.mark.unit

_ENV_PREFIXES = ("IVY_LSP_", "IVY_OBSERVABILITY_", "IVY_MCP_")
_ENV_NAMES = (
    "IVY_DOCKER_IMAGE",
    "IVY_BASE_PATH",
    "IVY_CANONICAL_ROOT",
    "IVY_WORKSPACE_ROOT",
    "IVY_SESSION_ID",
    "CLAUDE_SESSION_ID",
    "CLAUDE_CODE_SESSION_ID",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _names(text: str, argument: str) -> bool:
    """True when *text* names *argument* as a token of its own.

    A path such as ``protocol-testing/../x`` or a longer name such as
    ``reference_protocol`` does not count as naming ``protocol``.
    """
    pattern = rf"(?<![\w/.-]){re.escape(argument)}(?![\w/-])"
    return re.search(pattern, text) is not None


def _refusal_text(data: dict) -> str:
    return str(data.get("message") or data.get("error") or "")


def _assert_refused(data: dict, argument: str) -> None:
    assert data.get("success") is False, data
    assert _names(_refusal_text(data), argument), data


def _refused_naming(data: dict, argument: str) -> bool:
    return data.get("success") is False and _names(_refusal_text(data), argument)


#: A struct ``ivy_propagation(mode="variants")`` finds, one per protocol.
_STRUCT_SOURCE = """#lang ivy1.7

type cid

object {name} = {{
    type this = struct {{
        payload : cid
    }}
}}
"""


def _build_workspace(tmp_path: Path) -> Path:
    """A workspace that would let a traversing identifier resolve.

    ``protocol-testing/../x`` is ``ws/x``, and the PANTHER plugin tree has a
    ``x`` beside every real protocol and IUT, so a tool that joins the raw
    value finds a directory instead of failing on a missing one.
    """
    ws = tmp_path / "ws"
    stack = ws / "protocol-testing" / "minip" / "minip_stack"
    stack.mkdir(parents=True)
    (stack / "minip_types.ivy").write_text(_STRUCT_SOURCE.format(name="ping_packet"))
    other = ws / "protocol-testing" / "other" / "other_stack"
    other.mkdir(parents=True)
    (other / "other_types.ivy").write_text(_STRUCT_SOURCE.format(name="other_packet"))
    (ws / "x").mkdir()
    plugins = ws / "panther" / "plugins"
    (plugins / "protocols" / "client_server" / "bgp").mkdir(parents=True)
    (plugins / "protocols" / "x").mkdir(parents=True)
    (plugins / "services" / "iut" / "bgp" / "frr_bgp").mkdir(parents=True)
    (plugins / "services" / "iut" / "bgp" / "x").mkdir(parents=True)
    (plugins / "services" / "x" / "frr_bgp").mkdir(parents=True)
    return ws


@pytest.fixture
def workspace(tmp_path):
    return _build_workspace(tmp_path)


@pytest.fixture
def app(workspace, monkeypatch):
    """The real registered tools over ``workspace``, with no PANTHER binary.

    ``_resolve_panther_bin`` names a path that does not exist, so a call that
    gets past validation fails to spawn instead of launching anything.
    """
    from ivy_lsp.mcp.tools import iut_testing

    monkeypatch.setattr(
        iut_testing, "_resolve_panther_bin", lambda root: "/nonexistent/panther"
    )
    return get_mcp_app(workspace_root=str(workspace))


async def _call(app, tool: str, args: dict) -> dict:
    return json.loads(extract_text(await app.call_tool(tool, args)))


# ---------------------------------------------------------------------------
# 1. The helper
# ---------------------------------------------------------------------------


class TestIdentifierHelper:
    @pytest.mark.parametrize("value", ["quic", "apt_quic", "bgp-2", "plugin", "all"])
    def test_an_identifier_is_accepted(self, value):
        from ivy_lsp.mcp.tools._helpers import validated_identifier_or_error

        assert validated_identifier_or_error("protocol", value) is None

    @pytest.mark.parametrize(
        "value", ["../x", "a/b", "", "a b", "quic.ivy", "quic\n", "..", "a\\b"]
    )
    def test_a_non_identifier_is_refused(self, value):
        from ivy_lsp.mcp.tools._helpers import validated_identifier_or_error

        err = validated_identifier_or_error("protocol", value)
        assert err is not None
        assert err["success"] is False

    @pytest.mark.parametrize("argument", ["protocol", "iut_name", "reference_protocol"])
    def test_the_refusal_names_the_argument(self, argument):
        from ivy_lsp.mcp.tools._helpers import validated_identifier_or_error

        err = validated_identifier_or_error(argument, "../x")
        assert err is not None
        assert _names(err["message"], argument), err


# ---------------------------------------------------------------------------
# 2. Every tool boundary that joins an identifier into a path
# ---------------------------------------------------------------------------

_WORKFLOW_ARGS = {
    "get": {},
    "get_journal": {},
    "get_build": {},
    "set": {"workflow": "refine", "phase": "compile"},
    "clear": {},
    "set_build": {"state": {"k": "v"}},
    "append_journal": {"event_type": "decision", "state": {"note": "n"}},
}

_REFUSED = [
    pytest.param(
        "ivy_workflow_state",
        {"action": action, "protocol": "../x", **extra},
        "protocol",
        id=f"workflow_state-{action}",
    )
    for action, extra in _WORKFLOW_ARGS.items()
] + [
    pytest.param(
        "ivy_iut_test",
        {"protocol": "../x", "test_name": "t", "iut_name": "frr_bgp"},
        "protocol",
        id="iut_test-protocol",
    ),
    pytest.param(
        "ivy_iut_test",
        {"protocol": "bgp", "test_name": "t", "iut_name": "../x"},
        "iut_name",
        id="iut_test-iut_name",
    ),
    pytest.param(
        "ivy_index",
        {"protocol": "../x", "status": True},
        "protocol",
        id="index-status",
    ),
    pytest.param("ivy_index", {"protocol": "../x"}, "protocol", id="index-build"),
    pytest.param(
        "ivy_propagation",
        {"type_name": "ping_packet", "protocol": "../x"},
        "protocol",
        id="propagation",
    ),
    pytest.param(
        "ivy_patterns",
        {"protocol": "../x", "mode": "check"},
        "protocol",
        id="patterns-check",
    ),
    pytest.param(
        "ivy_patterns",
        {"protocol": "../x", "mode": "analyze"},
        "protocol",
        id="patterns-analyze",
    ),
    pytest.param(
        "ivy_patterns",
        {"protocol": "minip", "mode": "compare", "reference_protocol": "../x"},
        "reference_protocol",
        id="patterns-reference_protocol",
    ),
    pytest.param(
        "ivy_quality",
        {"mode": "gate", "protocol": "../x"},
        "protocol",
        id="quality-gate",
    ),
    pytest.param(
        "ivy_extract_requirements",
        {
            "mode": "manifest",
            "rfc_name": "RFC1",
            "rfc_text": "A peer MUST reply.",
            "protocol": "../x",
        },
        "protocol",
        id="extract_requirements",
    ),
    pytest.param(
        "ivy_coverage",
        {"mode": "stats", "protocol": "../x"},
        "protocol",
        id="coverage",
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("tool,args,argument", _REFUSED)
async def test_a_traversing_identifier_is_refused_naming_the_argument(
    app, tool, args, argument
):
    _assert_refused(await _call(app, tool, args), argument)


@pytest.mark.asyncio
async def test_a_refused_write_creates_nothing_under_the_traversal_target(
    app, workspace
):
    await _call(
        app,
        "ivy_workflow_state",
        {"action": "set", "workflow": "refine", "phase": "compile", "protocol": "../x"},
    )
    assert not (workspace / "x" / ".panther-ivy").exists()


# ---------------------------------------------------------------------------
# 3. A valid identifier still resolves
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_workflow_state_accepts_a_real_protocol(app):
    data = await _call(
        app, "ivy_workflow_state", {"action": "get", "protocol": "minip"}
    )
    assert data["success"] is True


@pytest.mark.asyncio
async def test_plugin_still_names_the_protocol_testing_root(app, workspace):
    data = await _call(
        app,
        "ivy_workflow_state",
        {"action": "set", "workflow": "meta", "phase": "init", "protocol": "plugin"},
    )
    assert data["success"] is True
    assert data["protocol_dir"] == str(workspace / "protocol-testing")


@pytest.mark.asyncio
async def test_index_all_still_means_every_protocol(app):
    data = await _call(app, "ivy_index", {"protocol": "all", "status": True})
    assert [r["protocol"] for r in data["status_reports"]] == ["minip", "other"]


@pytest.mark.asyncio
async def test_index_status_accepts_a_real_protocol(app):
    data = await _call(app, "ivy_index", {"protocol": "minip", "status": True})
    assert data.get("success") is not False
    assert data["protocol"] == "minip"


@pytest.mark.asyncio
async def test_patterns_check_accepts_a_real_protocol(app):
    data = await _call(app, "ivy_patterns", {"protocol": "minip", "mode": "check"})
    assert {lp["layer"] for lp in data["layers_present"]} >= {"types"}


@pytest.mark.asyncio
async def test_extract_requirements_builds_the_suggested_path(app):
    data = await _call(
        app,
        "ivy_extract_requirements",
        {
            "mode": "manifest",
            "rfc_name": "RFC1",
            "rfc_text": "A peer MUST reply.",
            "protocol": "minip",
        },
    )
    assert data["suggested_path"] == (
        "protocol-testing/minip/rfc1_requirements.generated.yaml"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool,args",
    [
        ("ivy_quality", {"mode": "gate", "protocol": "minip"}),
        ("ivy_coverage", {"mode": "stats", "protocol": "minip"}),
    ],
)
async def test_a_real_protocol_is_not_refused_as_an_argument(app, tool, args):
    data = await _call(app, tool, args)
    assert not _refused_naming(data, "protocol"), data


# ---------------------------------------------------------------------------
# 4. A well-formed protocol that names no directory is an argument error
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool,args",
    [
        ("ivy_index", {"protocol": "nope", "status": True}),
        ("ivy_index", {"protocol": "nope"}),
        ("ivy_propagation", {"type_name": "ping_packet", "protocol": "nope"}),
    ],
    ids=["index-status", "index-build", "propagation"],
)
async def test_a_protocol_naming_no_directory_is_an_argument_error(app, tool, args):
    _assert_refused(await _call(app, tool, args), "protocol")


@pytest.mark.asyncio
async def test_propagation_finds_a_type_inside_the_named_protocol(app):
    data = await _call(
        app, "ivy_propagation", {"type_name": "ping_packet", "protocol": "minip"}
    )
    assert data["kind"] == "struct", data
    assert data["file"].endswith("minip_types.ivy"), data


@pytest.mark.asyncio
async def test_propagation_with_a_protocol_does_not_see_another_protocols_types(app):
    data = await _call(
        app, "ivy_propagation", {"type_name": "other_packet", "protocol": "minip"}
    )
    assert "kind" not in data, data


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "type_name,file_name",
    [("ping_packet", "minip_types.ivy"), ("other_packet", "other_types.ivy")],
)
async def test_propagation_without_a_protocol_keeps_the_whole_root_scope(
    app, type_name, file_name
):
    data = await _call(app, "ivy_propagation", {"type_name": type_name})
    assert data["kind"] == "struct", data
    assert data["file"].endswith(file_name), data


# ---------------------------------------------------------------------------
# 5. ivy_iut_test's config_path
# ---------------------------------------------------------------------------

_USER_CONFIG = {
    "tests": [
        {
            "name": "t",
            "services": {"s": {"implementation": {"name": "x", "type": "iut"}}},
        }
    ]
}


def _iut_args(config_path: str) -> dict:
    return {
        "protocol": "bgp",
        "test_name": "t",
        "iut_name": "frr_bgp",
        "config_path": config_path,
    }


@pytest.mark.asyncio
async def test_a_config_path_outside_the_panther_root_is_refused(app, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "c.yaml").write_text(yaml.safe_dump(_USER_CONFIG))

    data = await _call(app, "ivy_iut_test", _iut_args(str(outside / "c.yaml")))

    _assert_refused(data, "config_path")
    text = _refusal_text(data)
    assert "PANTHER root" in text, text
    assert "workspace root" not in text, text


@pytest.mark.asyncio
async def test_a_relative_config_path_resolves_under_the_panther_root(
    app, workspace, monkeypatch
):
    from ivy_lsp.mcp.tools import iut_testing

    (workspace / "exp").mkdir()
    (workspace / "exp" / "c.yaml").write_text(yaml.safe_dump(_USER_CONFIG))
    seen: list[str] = []

    def _record(config_path, test_name, timeout):
        seen.append(config_path)
        raise ValueError("stop after recording")

    monkeypatch.setattr(iut_testing, "_prepare_user_config", _record)

    await _call(app, "ivy_iut_test", _iut_args("exp/c.yaml"))

    assert seen == [str(Path(os.path.realpath(workspace)) / "exp" / "c.yaml")]


@pytest.mark.asyncio
async def test_a_yaml_error_names_config_path_and_the_type_not_the_text(app, workspace):
    secret = "SECRET_XYZ_VALUE"
    text = f"tests: [\n  {secret}: a: b\n"
    try:
        yaml.safe_load(text)
    except yaml.YAMLError as exc:
        assert secret in str(exc), "premise: a YAML problem mark quotes the file"
        exc_type = type(exc).__name__
    else:
        pytest.fail("premise: the fixture text must be invalid YAML")
    bad = workspace / "bad.yaml"
    bad.write_text(text)

    data = await _call(app, "ivy_iut_test", _iut_args(str(bad)))

    message = _refusal_text(data)
    assert data.get("success") is False, data
    assert _names(message, "config_path"), message
    assert exc_type in message, message
    assert secret not in message, message


@pytest.mark.asyncio
async def test_a_missing_config_file_keeps_its_path_message(app, workspace):
    missing = workspace / "nope.yaml"

    data = await _call(app, "ivy_iut_test", _iut_args(str(missing)))

    assert data.get("success") is False, data
    assert data["error"] == f"Config file not found: {os.path.realpath(missing)}"


@pytest.mark.asyncio
async def test_a_config_without_tests_keeps_its_path_message(app, workspace):
    empty = workspace / "empty.yaml"
    empty.write_text("tests: []\n")

    data = await _call(app, "ivy_iut_test", _iut_args(str(empty)))

    assert data["error"] == (
        f"No tests found in config at {os.path.realpath(empty)}"
    ), data


@pytest.mark.asyncio
async def test_a_temporary_config_write_failure_names_the_temp_path(
    app, workspace, monkeypatch
):
    from ivy_lsp.mcp.tools import iut_testing

    good = workspace / "good.yaml"
    good.write_text(yaml.safe_dump(_USER_CONFIG))

    def _fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(iut_testing.yaml, "dump", _fail)

    data = await _call(app, "ivy_iut_test", _iut_args(str(good)))

    message = _refusal_text(data)
    assert data.get("success") is False, data
    assert "temporary config" in message, message
    assert "ivy-iut-" in message and "config.yaml" in message, message
    assert "OSError" in message, message
    assert "config_path" not in message, message
    assert "disk full" not in message, message


# ---------------------------------------------------------------------------
# 6. The fingerprint recorder declines, warns, never raises
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ctx_kind", ["fingerprint", "verify_journal"])
def test_an_invalid_inferred_or_named_protocol_records_nothing(
    tmp_path, caplog, ctx_kind
):
    from ivy_lsp.mcp.tools import verification, verify_journal
    from ivy_lsp.mcp.tools.verification_cache import (
        CacheEntry,
        content_sha_for,
        get_file_mtime,
    )

    ws = _build_workspace(tmp_path)

    class _Ctx:
        root = str(ws)
        active_workspace = None
        workspace_context = None

    src = ws / "x.ivy"
    src.write_text("#lang ivy1.7\n")
    caplog.set_level(logging.WARNING)

    if ctx_kind == "fingerprint":
        entry = CacheEntry(
            result={"success": True},
            file_mtime=get_file_mtime(str(src)),
            include_mtimes={},
            content_sha=content_sha_for(str(src)),
        )
        verification._record_fingerprint(
            _Ctx(),
            "protocol-testing/../x.ivy",
            (str(src), None),
            entry,
            tool="ivy_verify",
            result={"success": True},
        )
        assert not list(ws.rglob(verification.INDEX_DIR_NAME))
        assert any(r.levelno >= logging.WARNING for r in caplog.records)
        return

    state = ws / "x" / ".panther-ivy"
    state.mkdir()
    (state / "active-workflow").write_text(
        yaml.safe_dump({"workflow": "refine", "phase": "verify"})
    )
    result = {
        "success": True,
        "check_results": {
            "isolate_summary": [{"name": "iso_a", "passed": 1, "failed": 0}],
        },
    }
    warnings = verify_journal.journal_verify_result(
        _Ctx(), "protocol-testing/bgp/x.ivy", None, result, "../x"
    )
    assert len(warnings) == 1
    assert _names(warnings[0], "protocol"), warnings
    assert "journal_event_ids" not in result
    assert not (state / "workflow-journal.yaml").exists()


# ---------------------------------------------------------------------------
# 8. runtime_dir
# ---------------------------------------------------------------------------


@pytest.fixture
def runtime_env(monkeypatch, tmp_path):
    """Loader-relevant env cleared; config and session singletons reset around."""
    from ivy_lsp.infra.config import reset_config
    from ivy_lsp.infra.observability import reset_session_logger, reset_session_pin

    for name in list(os.environ):
        if name.startswith(_ENV_PREFIXES) or name in _ENV_NAMES:
            monkeypatch.delenv(name, raising=False)
    root = tmp_path / "cfgroot"
    root.mkdir()
    monkeypatch.setenv("IVY_LSP_WORKSPACE", str(root))
    rt = tmp_path / "rt"
    rt.mkdir()

    def _reset() -> None:
        reset_config()
        reset_session_logger()
        reset_session_pin()

    _reset()
    yield rt
    _reset()


def _use_runtime_dir(monkeypatch, rt: Path) -> None:
    from ivy_lsp.infra.config import reset_config

    monkeypatch.setenv("IVY_LSP_RUNTIME_DIR", str(rt))
    reset_config()


def _ws_hash(ws: str) -> str:
    from ivy_lsp.infra.observability import workspace_hash

    return workspace_hash(ws)


class TestPortFile:
    def test_the_port_file_is_written_under_runtime_dir(self, runtime_env, monkeypatch):
        from ivy_lsp.mcp.sidecar import _write_port_file

        _use_runtime_dir(monkeypatch, runtime_env)
        ws = "/some/workspace"

        path = _write_port_file(ws, 4242)

        assert path == str(runtime_env / f"ivy-mcp-{_ws_hash(ws)}.port")
        assert Path(path).read_text() == "4242"

    def test_read_port_file_finds_it_by_default(self, runtime_env, monkeypatch):
        from ivy_lsp.mcp.client import read_port_file
        from ivy_lsp.mcp.sidecar import _write_port_file

        _use_runtime_dir(monkeypatch, runtime_env)
        ws = "/some/workspace"
        _write_port_file(ws, 4242)

        assert read_port_file(ws_hash=_ws_hash(ws)) == 4242

    def test_with_the_env_unset_the_port_paths_do_not_move(
        self, runtime_env, monkeypatch
    ):
        from ivy_lsp.mcp import client, sidecar

        ws = "/some/workspace"
        opened: list[str] = []

        def _refuse(path, *args, **kwargs):
            opened.append(str(path))
            raise OSError("recorded, not opened")

        monkeypatch.setattr(sidecar, "open", _refuse, raising=False)
        monkeypatch.setattr(client, "open", _refuse, raising=False)

        assert sidecar._write_port_file(ws, 4242) == (
            f"/tmp/ivy-mcp-{_ws_hash(ws)}.port"
        )
        assert client.read_port_file(ws_hash=_ws_hash(ws)) is None
        assert opened == [f"/tmp/ivy-mcp-{_ws_hash(ws)}.port"] * 2


class TestSessionFiles:
    def _session_file(self, rt: Path, ws: str, session_id: str) -> None:
        (rt / f"ivy-session-{_ws_hash(ws)}.id").write_text(session_id + "\n")

    def test_the_session_id_readers_default_to_runtime_dir(
        self, runtime_env, monkeypatch, tmp_path
    ):
        from ivy_lsp.infra.observability import (
            _read_session_file,
            get_session_id,
            get_session_id_with_source,
            get_session_logger,
        )

        ws = str(tmp_path / "workspace")
        monkeypatch.setenv("IVY_WORKSPACE_ROOT", ws)
        _use_runtime_dir(monkeypatch, runtime_env)
        self._session_file(runtime_env, ws, "rt-session")

        assert _read_session_file(ws) == "rt-session"
        assert get_session_id() == "rt-session"
        assert get_session_id_with_source() == ("rt-session", "session file")
        events_file = get_session_logger().events_file
        assert events_file is not None
        assert "rt-session" in str(events_file)

    def test_with_the_env_unset_the_session_file_is_read_from_tmp(
        self, runtime_env, tmp_path, monkeypatch
    ):
        from ivy_lsp.infra.config import get_config
        from ivy_lsp.infra.observability import _read_session_file

        get_config()
        ws = str(tmp_path / "workspace")
        read: list[Path] = []

        def _record(self, *args, **kwargs):
            read.append(self)
            raise OSError("recorded, not read")

        monkeypatch.setattr(Path, "read_text", _record)

        assert _read_session_file(ws) is None
        assert read == [Path("/tmp") / f"ivy-session-{_ws_hash(ws)}.id"]

    def test_the_last_log_dir_fallback_is_under_runtime_dir(
        self, runtime_env, monkeypatch
    ):
        from ivy_lsp.infra.observability import resolve_session_log_dir

        _use_runtime_dir(monkeypatch, runtime_env)

        assert resolve_session_log_dir("abc") == (
            runtime_env / "ivy-observability" / "sessions" / "abc"
        )

    def test_with_the_env_unset_the_log_dir_fallback_does_not_move(self, runtime_env):
        from ivy_lsp.infra.observability import resolve_session_log_dir

        assert resolve_session_log_dir("abc") == Path(
            "/tmp/ivy-observability/sessions/abc"
        )


# ---------------------------------------------------------------------------
# 9. sessions_dir: the heartbeat reads it
# ---------------------------------------------------------------------------


class TestHeartbeat:
    def _beat(self, sessions: Path, ws: str, tag: str) -> Path:
        directory = sessions / _ws_hash(ws)
        directory.mkdir(parents=True)
        beat = directory / f"{tag}.heartbeat"
        beat.write_text("")
        return beat

    def test_an_explicit_sessions_dir_is_where_the_heartbeat_is_found(
        self, runtime_env, monkeypatch, tmp_path
    ):
        from ivy_lsp.__main__ import _find_session_heartbeat

        ws = "/some/workspace"
        sessions = tmp_path / "custom-sessions"
        beat = self._beat(sessions, ws, "tag-1")
        monkeypatch.setenv("IVY_WORKSPACE_ROOT", ws)
        monkeypatch.setenv("IVY_SESSION_ID", "tag-1")
        monkeypatch.setenv("IVY_LSP_SESSIONS_DIR", str(sessions))

        assert _find_session_heartbeat() == str(beat)

    def test_the_derived_sessions_dir_follows_runtime_dir(
        self, runtime_env, monkeypatch
    ):
        from ivy_lsp.__main__ import _find_session_heartbeat

        ws = "/some/workspace"
        beat = self._beat(runtime_env / "ivy-lsp-sessions", ws, "tag-2")
        monkeypatch.setenv("IVY_WORKSPACE_ROOT", ws)
        monkeypatch.setenv("IVY_SESSION_ID", "tag-2")
        _use_runtime_dir(monkeypatch, runtime_env)

        assert _find_session_heartbeat() == str(beat)


# ---------------------------------------------------------------------------
# 10. R4: no silent broad handler in any file this landing touches
# ---------------------------------------------------------------------------

_TOUCHED_HERE = [
    "mcp/tools/_helpers.py",
    "mcp/tools/workflow_state.py",
    "mcp/tools/verify_journal.py",
    "mcp/tools/verification.py",
    "mcp/tools/iut_testing.py",
    "mcp/tools/analysis.py",
    "mcp/tools/propagation.py",
    "mcp/tools/patterns.py",
    "mcp/tools/quality.py",
    "mcp/tools/traceability_extraction.py",
    "mcp/tools/traceability.py",
    "mcp/sidecar.py",
]


@pytest.mark.parametrize("relative", _TOUCHED_HERE)
def test_no_silent_broad_handler(relative):
    import ivy_lsp

    path = Path(ivy_lsp.__file__).resolve().parent / relative
    assert find_silent_broad_handlers(str(path)) == []
