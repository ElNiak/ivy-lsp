"""Tests for verification tool module.

Covers:
- Verify cache lock serialization (TOCTOU prevention)
- Per-isolate result caching from full verification output
- Diagnostics layer error surfacing
- ivy_verify wiring via MCP app (file-not-found, cache hit)
- ivy_compile's one route, the native compile (mock)
- LRU cache eviction
"""

import asyncio
import json
import sys
import types
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml

from ivy_lsp.infra.progress import progress
from tests.helpers.mcp_helpers import CapturingMcp, extract_text, get_mcp_app
from tests.helpers.run_result import run_result
from tests.helpers.scripted_interpreter import ScriptedInterpreter

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# ivy_verify gates on ivy.ivy_check being importable (Engine Landing 19), not
# on a console script on PATH; patching it makes these tests independent of
# whether the test interpreter has Ivy.
_IMPORTABLE_PATCH = "ivy_lsp.core.ivy_run.ServerInterpreter.importable"


# ---------------------------------------------------------------------------
# Unit tests for _ISOLATE_STATUS_RE pattern
# ---------------------------------------------------------------------------


class TestIsolateStatusPattern:
    def test_isolate_status_regex_matches(self):
        """The isolate status regex matches expected output lines."""
        from ivy_lsp.mcp.tools.verification_cache import ISOLATE_STATUS_RE

        output = (
            "  isolate quic_server_test_stream: PASS\n"
            "  isolate quic_server_test_handshake: FAIL\n"
            "  isolate quic_ok_test: OK\n"
        )
        matches = list(ISOLATE_STATUS_RE.finditer(output))
        assert len(matches) == 3
        assert matches[0].group(1) == "quic_server_test_stream"
        assert matches[0].group(2) == "PASS"
        assert matches[1].group(2) == "FAIL"
        assert matches[2].group(2) == "OK"


class TestCacheMaxSize:
    def test_cache_max_size_constant_exists(self):
        """The CACHE_MAX_SIZE constant should be defined at module level."""
        from ivy_lsp.mcp.tools.verification_cache import CACHE_MAX_SIZE

        assert CACHE_MAX_SIZE == 100


# ---------------------------------------------------------------------------
# ivy_compile's one route
# ---------------------------------------------------------------------------


class TestCompileRunsNatively:
    @pytest.mark.asyncio
    async def test_a_context_carrying_an_executor_still_compiles_natively(
        self, tmp_path, monkeypatch
    ):
        """An executor and a base path on the context are not a second route."""
        from ivy_lsp.mcp.context import ToolContext
        from ivy_lsp.mcp.tools import verification

        (tmp_path / "test.ivy").write_text("#lang ivy1.7\n\ntype cid\n")
        executor = MagicMock()
        executor.execute.side_effect = OSError("no container runtime")
        compiler = types.ModuleType("panther_ivy.api.compiler")
        compiler.generate_compile_commands = MagicMock()
        for name in ("panther_ivy", "panther_ivy.api"):
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        monkeypatch.setitem(sys.modules, "panther_ivy.api.compiler", compiler)

        ctx = ToolContext(root=str(tmp_path))
        ctx.executor = executor
        ctx.base_path = str(tmp_path)
        mcp = CapturingMcp()
        verification.register_verification_tools(mcp, ctx)

        native = run_result(target="test")
        with (
            patch(_IMPORTABLE_PATCH, return_value=True),
            patch(
                "ivy_lsp.core.ivy_run.IvyRunner.compile",
                new_callable=AsyncMock,
                return_value=native,
            ) as native_compile,
        ):
            result = await mcp.tools["ivy_compile"](relative_path="test.ivy")
        data = getattr(result, "structuredContent", result)

        native_compile.assert_awaited_once()
        executor.execute.assert_not_called()
        compiler.generate_compile_commands.assert_not_called()
        assert data["success"] is True
        assert "fallback" not in data
        assert "fallback_reason" not in data


# ---------------------------------------------------------------------------
# The three tools run Ivy through one runner
# ---------------------------------------------------------------------------

_CHECK_REPLY = [
    "success",
    "diagnostics",
    "diagnostic_count",
    "error_summary",
    "check_results",
    "raw_output",
    "duration_seconds",
]
_COMPILE_REPLY = [
    "success",
    "diagnostics",
    "diagnostic_count",
    "error_summary",
    "raw_output",
    "target",
    "duration_seconds",
    "exit_message",
]
_SHOW_REPLY = [
    "success",
    "diagnostics",
    "diagnostic_count",
    "error_summary",
    "raw_output",
    "duration_seconds",
]


def _tools_on(interpreter, tmp_path) -> dict:
    """Register the tools with every Ivy run on the scripted interpreter.

    The workspace has a staging root and no layer, so each run opens the file
    through the root's copy.
    """
    from ivy_lsp.mcp.context import ToolContext
    from ivy_lsp.mcp.tools import verification

    async def _no_graph(timeout: float = 0.0):
        return None

    staging = tmp_path / "staging"
    staging.mkdir()
    for folder in (tmp_path, staging):
        (folder / "model.ivy").write_text("#lang ivy1.7\n")
    ctx = ToolContext(root=str(tmp_path), staging_dir=str(staging))
    ctx.get_req_graph_or_none = _no_graph
    mcp = CapturingMcp()
    with patch.object(verification, "ServerInterpreter", return_value=interpreter):
        verification.register_verification_tools(mcp, ctx)
    return mcp.tools


async def _call_on(interpreter, tmp_path, tool: str, **kwargs) -> dict:
    """Call *tool* on ``model.ivy``, every Ivy run on the scripted interpreter."""
    handler = _tools_on(interpreter, tmp_path)[tool]
    result = await handler(relative_path="model.ivy", **kwargs)
    return getattr(result, "structuredContent", result)


@pytest.mark.parametrize(
    "tool, kwargs, arguments, keys",
    [
        (
            "ivy_verify",
            {"isolate": "iso", "action": "send", "seed": 7, "compact": False},
            ["isolate=iso", "action=send", "seed=7"],
            _CHECK_REPLY,
        ),
        ("ivy_verify", {"compact": False}, [], _CHECK_REPLY),
        (
            "ivy_compile",
            {"target": "repl", "isolate": "iso"},
            ["target=repl", "isolate=iso"],
            _COMPILE_REPLY,
        ),
        ("ivy_model_info", {"isolate": "iso"}, ["isolate=iso"], _SHOW_REPLY),
        ("ivy_model_info", {}, ["coi=false"], _SHOW_REPLY),
    ],
)
async def test_a_tool_runs_ivy_through_the_runner_and_keeps_its_reply(
    tmp_path, tool, kwargs, arguments, keys
):
    """The command line it starts, and the run's keys its reply opens with."""
    interpreter = ScriptedInterpreter("OK")

    data = await _call_on(interpreter, tmp_path, tool, **kwargs)

    (call,) = interpreter.calls
    assert call.argv[3:] == [*arguments, "model.ivy"]
    if tool != "ivy_compile":
        assert call.cwd == str(tmp_path / "staging")
    assert list(data)[: len(keys)] == keys
    assert {"timed_out", "cannot_run", "staging_failed"}.isdisjoint(data)
    assert ("exit_message" in data) is (tool == "ivy_compile")


async def test_a_run_reads_the_resolver_the_context_holds_when_it_starts(tmp_path):
    """A resolver set after registration is the one the next run stages through."""
    from ivy_lsp.mcp.context import ToolContext
    from ivy_lsp.mcp.tools import verification

    layer = tmp_path / "layer"
    layer.mkdir()
    for folder in (tmp_path, layer):
        (folder / "model.ivy").write_text("#lang ivy1.7\n")
    interpreter = ScriptedInterpreter("OK")
    ctx = ToolContext(root=str(tmp_path))
    mcp = CapturingMcp()
    with patch.object(verification, "ServerInterpreter", return_value=interpreter):
        verification.register_verification_tools(mcp, ctx)

    ctx.include_resolver = types.SimpleNamespace(
        file_to_layer={str((tmp_path / "model.ivy").resolve()): "p"},
        partition_staging={"p": str(layer)},
    )
    await mcp.tools["ivy_verify"](relative_path="model.ivy", isolate="this")

    assert [call.cwd for call in interpreter.calls] == [str(layer)]


@pytest.mark.parametrize("tool", ["ivy_verify", "ivy_compile"])
async def test_a_reply_says_a_run_was_killed_at_its_timeout(tmp_path, tool):
    interpreter = ScriptedInterpreter(
        ok=False, message="Timed out after 9.0s", timed_out=True
    )

    data = await _call_on(interpreter, tmp_path, tool)

    assert data["timed_out"] is True
    assert data["outcome"]["reason"] == "timeout"


async def test_a_compile_reply_says_its_folder_could_not_be_prepared(tmp_path):
    from ivy_lsp.core import ivy_run
    from ivy_lsp.core.compile_folder import CompileFolder

    interpreter = ScriptedInterpreter()
    refused = CompileFolder(failure="disk full")
    with patch.object(ivy_run, "prepare_compile_folder", return_value=refused):
        data = await _call_on(interpreter, tmp_path, "ivy_compile")

    assert interpreter.calls == []
    assert data["staging_failed"] == "disk full"
    assert data["outcome"]["reason"] == "staging_failed"


_ENTRY_OF = {
    "ivy_verify": "ivy_check",
    "ivy_compile": "ivy_to_cpp",
    "ivy_model_info": "ivy_show",
}


@pytest.mark.parametrize("tool, module", _ENTRY_OF.items())
async def test_a_tool_is_refused_only_for_its_own_ivy_module(tmp_path, tool, module):
    """The two modules it does not start may be missing: the tool still runs."""
    others = set(_ENTRY_OF.values()) - {module}
    interpreter = ScriptedInterpreter("OK", missing=others)

    data = await _call_on(interpreter, tmp_path, tool)

    assert [call.name for call in interpreter.calls] == [
        "ivyc" if tool == "ivy_compile" else module
    ]
    assert data["success"] is True


async def test_a_refusal_names_every_module_that_does_not_import(tmp_path):
    interpreter = ScriptedInterpreter(missing={"ivy_check", "ivy_show"})

    data = await _call_on(interpreter, tmp_path, "ivy_verify")

    assert interpreter.calls == []
    assert data["outcome"]["reason"] == "environment_missing"
    assert data["message"] == (
        "Ivy cannot run here: ivy.ivy_check, ivy.ivy_show are not importable by "
        "this server's interpreter (/scripted/bin/python), and every Ivy run starts "
        "in that interpreter, so Ivy must be installed into it."
    )


class _InterpreterLosingIvy(ScriptedInterpreter):
    """Ivy imports when a tool reads readiness, and is gone when its run starts.

    Attributes:
        losing: The module that goes missing after its first reading, or None.
    """

    def __init__(self, losing: str) -> None:
        super().__init__("OK")
        self.losing: str | None = losing
        self._readings = 0

    def importable(self, module: str) -> bool:
        if module == self.losing:
            self._readings += 1
            if self._readings > 1:
                self.missing.add(module)
        return super().importable(module)


@pytest.mark.parametrize(
    "tool, kwargs",
    [
        ("ivy_verify", {}),
        ("ivy_verify", {"isolate": "iso"}),
        ("ivy_verify", {"isolate": "iso", "action": "send"}),
        ("ivy_compile", {}),
        ("ivy_model_info", {}),
    ],
)
async def test_a_run_that_finds_ivy_gone_answers_as_the_gate_does(
    tmp_path, tool, kwargs
):
    """Nothing started, so the reply is the refusal, never a run cut short."""
    for name in ("gate", "run"):
        (tmp_path / name).mkdir()
    gated = ScriptedInterpreter(missing={_ENTRY_OF[tool]})
    refusal = await _call_on(gated, tmp_path / "gate", tool, **kwargs)
    interpreter = _InterpreterLosingIvy(_ENTRY_OF[tool])

    data = await _call_on(interpreter, tmp_path / "run", tool, **kwargs)

    assert interpreter.calls == []
    assert (data["outcome"]["status"], data["outcome"]["reason"]) == (
        "ERROR",
        "environment_missing",
    )
    assert data == refusal


async def test_a_verify_that_finds_ivy_gone_holds_up_no_later_call(tmp_path):
    """Its in-flight slot is released: the same call runs at once, Ivy back."""
    interpreter = _InterpreterLosingIvy("ivy_check")
    verify = _tools_on(interpreter, tmp_path)["ivy_verify"]
    await verify(relative_path="model.ivy")
    assert interpreter.calls == []

    interpreter.losing = None
    interpreter.missing.clear()
    await asyncio.wait_for(verify(relative_path="model.ivy"), timeout=10)

    assert len(interpreter.calls) == 1


# ---------------------------------------------------------------------------
# MCP wiring tests
# ---------------------------------------------------------------------------


class TestIvyVerifyMCP:
    @pytest.mark.asyncio
    async def test_verify_file_not_found(self, tmp_path):
        """ivy_verify returns error for non-existent file."""
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        result = await mcp.call_tool("ivy_verify", {"relative_path": "nonexistent.ivy"})
        text = extract_text(result)
        data = json.loads(text)
        assert data["success"] is False
        assert (
            "not found" in data["message"].lower()
            or "File not found" in data["message"]
        )

    @pytest.mark.asyncio
    async def test_verify_path_traversal_blocked(self, tmp_path):
        """ivy_verify rejects path traversal attempts."""
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        result = await mcp.call_tool(
            "ivy_verify", {"relative_path": "../../../etc/passwd"}
        )
        text = extract_text(result)
        data = json.loads(text)
        assert data["success"] is False


class TestIvyDiagnosticsMCP:
    @pytest.mark.asyncio
    async def test_diagnostics_structural_layer(self, tmp_path):
        """ivy_diagnostics structural layer detects missing #lang header."""
        (tmp_path / "no_header.ivy").write_text("type cid\n")
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        result = await mcp.call_tool(
            "ivy_diagnostics",
            {"relative_path": "no_header.ivy", "layers": ["structural"]},
        )
        text = extract_text(result)
        data = json.loads(text)
        assert data["success"] is True
        assert data["diagnostic_count"] > 0
        # At least one diagnostic should mention lang header
        msgs = [d["message"] for d in data["diagnostics"]]
        assert any("lang" in m.lower() for m in msgs)

    @pytest.mark.asyncio
    async def test_diagnostics_layer_errors_surfaced(self, tmp_path):
        """layer_errors and partial fields are present in response."""
        (tmp_path / "ok.ivy").write_text("#lang ivy1.7\n\ntype cid\n")
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        result = await mcp.call_tool(
            "ivy_diagnostics",
            {"relative_path": "ok.ivy", "layers": ["structural"]},
        )
        text = extract_text(result)
        data = json.loads(text)
        assert "layer_errors" in data
        assert "partial" in data

    @pytest.mark.asyncio
    async def test_diagnostics_severity_filter(self, tmp_path):
        """min_severity filter excludes lower severity diagnostics."""
        (tmp_path / "test_file.ivy").write_text(
            "#lang ivy1.7\n\n"
            "type cid\n"
            "action send(src:cid, dst:cid)\n"
            "export action send\n"
            "\n"
            "before send {\n"
            "    require src ~= dst;\n"
            "}\n"
        )
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        result = await mcp.call_tool(
            "ivy_diagnostics",
            {
                "relative_path": "test_file.ivy",
                "layers": ["pattern"],
                "min_severity": "error",
            },
        )
        text = extract_text(result)
        data = json.loads(text)
        # All returned diagnostics must be error severity or above
        for d in data["diagnostics"]:
            assert d["severity"] == "error"

    @pytest.mark.asyncio
    async def test_diagnostics_file_not_found(self, tmp_path):
        """ivy_diagnostics returns error for missing file."""
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        result = await mcp.call_tool(
            "ivy_diagnostics", {"relative_path": "missing.ivy"}
        )
        text = extract_text(result)
        data = json.loads(text)
        assert data["success"] is False


# ---------------------------------------------------------------------------
# verify_result journaling (spec 2026-09-05)
# ---------------------------------------------------------------------------


def _verify_result(summary):
    failed = sum(e["failed"] for e in summary)
    return {
        "success": failed == 0,
        "diagnostics": [],
        "diagnostic_count": 0,
        "error_summary": "",
        "check_results": {
            "total": sum(e["passed"] + e["failed"] for e in summary),
            "passed": sum(e["passed"] for e in summary),
            "failed": failed,
            "isolate_summary": summary,
            "failed_checks": [],
        },
        "raw_output": "",
        "duration_seconds": 0.5,
        "timed_out": False,
        "cannot_run": False,
    }


class TestVerifyJournalsResult:
    def _workspace(self, tmp_path, active: bool):
        proto = tmp_path / "protocol-testing" / "bgp"
        (proto / "bgp_tests").mkdir(parents=True)
        (proto / "bgp_tests" / "t.ivy").write_text("#lang ivy1.7\n\ntype cid\n")
        state = proto / ".panther-ivy"
        if active:
            state.mkdir()
            (state / "active-workflow").write_text("workflow: refine\nphase: verify\n")
        return state

    @pytest.mark.asyncio
    async def test_completed_run_journals_once_and_cache_hit_journals_nothing(
        self, tmp_path
    ):
        state = self._workspace(tmp_path, active=True)
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        summary = [
            {"name": "iso_a", "passed": 1, "failed": 0, "by_type": {}},
            {"name": "iso_b", "passed": 0, "failed": 1, "by_type": {}},
        ]
        with patch(
            "ivy_lsp.core.ivy_run.IvyRunner.check",
            new_callable=AsyncMock,
            return_value=_verify_result(summary),
        ):
            with patch(_IMPORTABLE_PATCH, return_value=True):
                first = json.loads(
                    extract_text(
                        await mcp.call_tool(
                            "ivy_verify",
                            {
                                "relative_path": "protocol-testing/bgp/bgp_tests/t.ivy",
                                "protocol": "bgp",
                            },
                        )
                    )
                )
                # The first run's record ages out (progress_retention), so the
                # second call is the verify cache's hit, not a recovery.
                progress.clear()
                second = json.loads(
                    extract_text(
                        await mcp.call_tool(
                            "ivy_verify",
                            {
                                "relative_path": "protocol-testing/bgp/bgp_tests/t.ivy",
                                "use_cache": True,
                                "protocol": "bgp",
                            },
                        )
                    )
                )
        assert "warnings" not in first or first["warnings"] == []
        assert second.get("cached") is True
        with open(state / "workflow-journal.yaml") as f:
            entries = yaml.safe_load(f)
        assert {e["type"] for e in entries} == {"verify_result"}
        assert [e["payload"] for e in entries] == [
            {"status": "PASS", "isolate": "iso_a"},
            {"status": "FAIL", "isolate": "iso_b", "reason": "check_failed"},
        ]

    @pytest.mark.asyncio
    async def test_no_active_workflow_yields_warning_and_no_journal(self, tmp_path):
        state = self._workspace(tmp_path, active=False)
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        summary = [{"name": "iso_a", "passed": 1, "failed": 0, "by_type": {}}]
        with patch(
            "ivy_lsp.core.ivy_run.IvyRunner.check",
            new_callable=AsyncMock,
            return_value=_verify_result(summary),
        ):
            with patch(_IMPORTABLE_PATCH, return_value=True):
                data = json.loads(
                    extract_text(
                        await mcp.call_tool(
                            "ivy_verify",
                            {
                                "relative_path": "protocol-testing/bgp/bgp_tests/t.ivy",
                                "protocol": "bgp",
                            },
                        )
                    )
                )
        assert data["warnings"] == [
            "verify_result not journalled: no active workflow for protocol bgp"
        ]
        assert not state.exists()
        assert not (state / "workflow-journal.yaml").exists()

    @pytest.mark.asyncio
    async def test_no_protocol_yields_warning_and_no_journal(self, tmp_path):
        """A verify that names no protocol is not journalled, and says so.

        Journal map ticket 06 ruling 6 (landed by 16): the run's home is the
        caller's workflow, named by ``protocol`` -- never the verified file's
        own protocol -- so even with bgp's workflow active nothing is written,
        and the warning says what to pass.
        """
        state = self._workspace(tmp_path, active=True)
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        summary = [{"name": "iso_a", "passed": 1, "failed": 0, "by_type": {}}]
        with patch(
            "ivy_lsp.core.ivy_run.IvyRunner.check",
            new_callable=AsyncMock,
            return_value=_verify_result(summary),
        ):
            with patch(_IMPORTABLE_PATCH, return_value=True):
                data = json.loads(
                    extract_text(
                        await mcp.call_tool(
                            "ivy_verify",
                            {"relative_path": "protocol-testing/bgp/bgp_tests/t.ivy"},
                        )
                    )
                )
        assert data["warnings"] == [
            "verify_result not journalled: no protocol named -- pass protocol=<the "
            "workflow's protocol> to file the verify_result in its home"
        ]
        assert "journal_event_ids" not in data
        assert not (state / "workflow-journal.yaml").exists()


# ---------------------------------------------------------------------------
# compact mode must keep the machine-addressable counterexample
# ---------------------------------------------------------------------------

_CEX_OUTPUT = (
    "The following assertion at line 42 is not always true:\n"
    "  require conn_state = connected\n"
    "\n"
    "Counterexample:\n"
    "  Step 0:\n"
    "    Action: protocol.send\n"
    "    conn_state = idle\n"
    "    pkt_count = 0\n"
)


def _failing_result_with_counterexample():
    return {
        "success": False,
        "diagnostics": [],
        "diagnostic_count": 0,
        "error_summary": "1 check failed",
        "check_results": {
            "total": 1,
            "passed": 0,
            "failed": 1,
            "isolate_summary": [
                {"name": "iso_a", "passed": 0, "failed": 1, "by_type": {}}
            ],
            "failed_checks": [],
        },
        "raw_output": _CEX_OUTPUT,
        "duration_seconds": 0.5,
        "timed_out": False,
        "cannot_run": False,
    }


class TestCompactKeepsCounterexample:
    """compact=True strips raw_output but retains the structured counterexample.

    The structure is the only machine-addressable form of the failure -- the
    assertion line and per-step assignments -- and unlike raw_output it is
    bounded in size, so context-window pressure is not a reason to drop it.
    """

    @pytest.mark.asyncio
    async def test_compact_default_keeps_structured_counterexample(self, tmp_path):
        proto = tmp_path / "protocol-testing" / "bgp" / "bgp_tests"
        proto.mkdir(parents=True)
        (proto / "t.ivy").write_text("#lang ivy1.7\n\ntype cid\n")
        mcp = get_mcp_app(workspace_root=str(tmp_path))

        with patch(
            "ivy_lsp.core.ivy_run.IvyRunner.check",
            new_callable=AsyncMock,
            return_value=_failing_result_with_counterexample(),
        ):
            with patch(_IMPORTABLE_PATCH, return_value=True):
                result = json.loads(
                    extract_text(
                        await mcp.call_tool(
                            "ivy_verify",
                            {"relative_path": "protocol-testing/bgp/bgp_tests/t.ivy"},
                        )
                    )
                )

        assert "raw_output" not in result

        cex = result.get("counterexample")
        assert cex is not None, "structured counterexample dropped under compact=True"
        assert cex["assertion_line"] == 42
        assert len(cex["steps"]) == 1
        assert cex["steps"][0]["action"] == "protocol.send"
        assert cex["steps"][0]["assignments"]["conn_state"] == "idle"

        assert result.get("counterexample_trace")


# ---------------------------------------------------------------------------
# cache invalidation must follow the transitive include closure
# ---------------------------------------------------------------------------


class _BasenameResolver:
    """Minimal stand-in for IncludeResolver.resolve over a flat directory."""

    def __init__(self, root):
        self._root = root

    def resolve(self, include_name, from_file):
        candidate = self._root / f"{include_name}.ivy"
        return str(candidate) if candidate.exists() else None


class TestIncludeClosureInvalidation:
    """The cache must key on the whole include closure, not direct includes.

    A two-hop chain is the minimum that distinguishes the two: a direct-only
    walk sees b.ivy but never c.ivy, so editing c.ivy leaves a stale entry
    reporting a verification result for source that no longer exists.
    """

    def _chain(self, tmp_path):
        (tmp_path / "a.ivy").write_text("#lang ivy1.7\ninclude b\n")
        (tmp_path / "b.ivy").write_text("#lang ivy1.7\ninclude c\n")
        (tmp_path / "c.ivy").write_text("#lang ivy1.7\ntype cid\n")
        return _BasenameResolver(tmp_path)

    def test_closure_reaches_the_second_hop(self, tmp_path):
        from ivy_lsp.mcp.tools.verification_cache import resolve_include_closure

        resolver = self._chain(tmp_path)
        mtimes = resolve_include_closure(str(tmp_path / "a.ivy"), resolver).mtimes

        assert str(tmp_path / "b.ivy") in mtimes, "direct include missing"
        assert str(tmp_path / "c.ivy") in mtimes, "transitive include not reached"
        assert all(v > 0 for v in mtimes.values()), "closure holds unresolved paths"

    def test_editing_a_transitive_include_invalidates(self, tmp_path):
        import os

        from ivy_lsp.mcp.tools.verification_cache import (
            CacheEntry,
            cache_is_fresh,
            get_file_mtime,
            resolve_include_closure,
        )

        resolver = self._chain(tmp_path)
        abs_path = str(tmp_path / "a.ivy")
        entry = CacheEntry(
            result={"success": True},
            file_mtime=get_file_mtime(abs_path),
            include_mtimes=resolve_include_closure(abs_path, resolver).mtimes,
        )
        assert cache_is_fresh(entry, abs_path)

        deep = tmp_path / "c.ivy"
        deep.write_text("#lang ivy1.7\ntype cid\ntype other\n")
        os.utime(deep, (1, 1))

        assert not cache_is_fresh(entry, abs_path), "stale entry survived an edit"

    def test_per_isolate_entries_carry_the_closure(self, tmp_path):
        from ivy_lsp.mcp.tools.verification_cache import (
            cache_per_isolate_results,
            resolve_include_closure,
        )

        resolver = self._chain(tmp_path)
        abs_path = str(tmp_path / "a.ivy")
        closure = resolve_include_closure(abs_path, resolver).mtimes
        cache = {}

        cache_per_isolate_results(
            cache,
            abs_path,
            "  isolate iso_a: PASS\n",
            {"diagnostics": [], "duration_seconds": 0.1},
            include_mtimes=closure,
        )

        entry = cache[(abs_path, "iso_a", None, 0)]
        assert entry.include_mtimes == closure, "per-isolate entry lost the closure"
