"""A check reads FAIL in its own failure terms.

``ivy_quality``'s gate reads FAIL ``gate_failed`` when one of its checks did not pass,
and ``ivy_diagnostics`` reads FAIL ``diagnostic_error`` on an error-severity diagnostic
(structural and full modes) or on a collision within one layer (collisions mode).
Warnings, infos and hints stay findings on a PASS. Each builder attaches the outcome
itself: under ``IVY_LSP_RAW_JSON=1`` ``safe_tool`` adds none, so every outcome read here
is the tool's own.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from ivy_lsp.mcp import outcome as oc
from ivy_lsp.mcp.context import ToolContext
from tests.helpers.diagnostics_tool import (
    TAGGED_SOURCE,
    SpyResolver,
    diagnostics_reply,
    in_a_workspace,
    language_server_stand_in,
    semantic_layer,
    standalone_context,
)
from tests.helpers.lsp_helpers import model_with_an_orphaned_tag
from tests.helpers.mcp_helpers import (
    create_protocol_workspace,
    extract_text,
    get_mcp_app,
)

pytestmark = pytest.mark.unit

_LAYERS = ("structural", "lexer", "semantic", "coverage", "pattern")
_CLEAN = "#lang ivy1.7\ntype t\n"
_STRAY_BRACE = "#lang ivy1.7\ntype t\n}\n"


class _Resolver(SpyResolver):
    """A spy resolver whose folders never moved: a call's disk check finds nothing."""

    def refresh_if_moved(self):
        return None


def _evidence(out: dict) -> tuple[str, int, int, int]:
    ev = out["evidence"]
    return ev["kind"], ev["evaluated"], ev["discharged"], ev["refuted"]


# --- the quality gate -----------------------------------------------------------------


async def _gate(root: Path, level: str = "minimal") -> dict[str, Any]:
    mcp = get_mcp_app(workspace_root=str(root))
    result = await mcp.call_tool(
        "ivy_quality", {"mode": "gate", "protocol": "minip", "gate_level": level}
    )
    return json.loads(extract_text(result))


def _stack(root: Path) -> Path:
    return root / "protocol-testing" / "minip" / "minip_stack"


class TestTheGate:
    @pytest.mark.asyncio
    async def test_a_check_that_did_not_pass_reads_fail_gate_failed(self, tmp_path):
        ws = create_protocol_workspace(tmp_path)
        (_stack(ws) / "no_header.ivy").write_text("type bad_type\n")

        data = await _gate(ws)

        out = data["outcome"]
        assert out["tool"] == "ivy_quality"
        assert out["status"] == oc.FAIL
        assert out["reason"] == "gate_failed"
        assert _evidence(out) == ("checks", 3, 2, 1)
        assert out["evidence"]["subjects"] == ["minip"]
        assert out["detail"] == (
            "1 of 3 gate check(s) failed at level minimal: lang_header"
        )
        assert data["passed"] is False
        oc.validate(out)

    @pytest.mark.asyncio
    async def test_the_failed_checks_are_named_in_the_order_they_ran(self, tmp_path):
        ws = create_protocol_workspace(tmp_path)
        (_stack(ws) / "no_header.ivy").write_text("type bad_type\n")
        (_stack(ws) / "bad_inc.ivy").write_text(
            "#lang ivy1.7\n\ninclude nonexistent_module\n\ntype x\n"
        )

        out = (await _gate(ws))["outcome"]

        assert out["detail"] == (
            "2 of 3 gate check(s) failed at level minimal: "
            "lang_header, includes_resolve"
        )
        assert _evidence(out) == ("checks", 3, 1, 2)

    @pytest.mark.asyncio
    async def test_every_check_passing_reads_pass_with_the_same_evidence(
        self, tmp_path
    ):
        ws = create_protocol_workspace(tmp_path)

        data = await _gate(ws, "standard")

        out = data["outcome"]
        assert out["status"] == oc.PASS
        assert out["reason"] is None
        assert _evidence(out) == ("checks", 6, 6, 0)
        assert out["evidence"]["subjects"] == ["minip"]
        assert data["passed"] is True
        oc.validate(out)

    @pytest.mark.asyncio
    async def test_an_unknown_level_is_refused_before_any_check(self, tmp_path):
        ws = create_protocol_workspace(tmp_path)

        data = await _gate(ws, "bogus")

        assert data["success"] is False
        assert "checks" not in data
        assert "bogus" in data["message"]
        for level in ("minimal", "standard", "comprehensive"):
            assert level in data["message"]
        # The refusal carries no outcome of its own; the floor reads it ERROR.
        assert oc.default_outcome("ivy_quality", data)["status"] == oc.ERROR


# --- ivy_diagnostics, structural and full ---------------------------------------------


def _building(ctx) -> None:
    """Give *ctx* a semantic model and a requirement graph, both still building."""

    async def _no_graph(timeout: float = 0.0):
        return None

    ctx.get_model_status = lambda: {"state": "building"}
    ctx.get_model_or_none = lambda timeout=5.0: None
    ctx.get_req_graph_or_none = _no_graph
    ctx.get_req_graph_status = lambda: {"state": "building"}


def _graph_failed(ctx) -> None:
    async def _no_graph(timeout: float = 0.0):
        return None

    ctx.get_req_graph_or_none = _no_graph
    ctx.get_req_graph_status = lambda: {"state": "failed", "error": "boom"}


def _first_error(parsed: dict) -> str:
    return next(d["message"] for d in parsed["diagnostics"] if d["severity"] == "error")


class TestStructural:
    @pytest.mark.asyncio
    async def test_an_error_diagnostic_reads_fail_diagnostic_error(self, tmp_path):
        (tmp_path / "m.ivy").write_text(_STRAY_BRACE)
        _state, ctx = standalone_context(tmp_path, _Resolver())

        parsed = await diagnostics_reply(ctx, relative_path="m.ivy", mode="structural")

        out = parsed["outcome"]
        assert out["tool"] == "ivy_diagnostics"
        assert out["status"] == oc.FAIL
        assert out["reason"] == "diagnostic_error"
        assert _evidence(out) == ("checks", 1, 0, 1)
        assert out["evidence"]["subjects"] == ["m.ivy"]
        assert out["detail"] == (
            f"{parsed['error_count']} error diagnostic(s) in m.ivy: "
            f"{_first_error(parsed)}"
        )
        assert parsed["success"] is True
        oc.validate(out)

    @pytest.mark.asyncio
    async def test_a_clean_file_reads_pass_with_one_checks_unit(self, tmp_path):
        (tmp_path / "m.ivy").write_text(_CLEAN)
        _state, ctx = standalone_context(tmp_path, _Resolver())

        parsed = await diagnostics_reply(ctx, relative_path="m.ivy", mode="structural")

        out = parsed["outcome"]
        assert out["status"] == oc.PASS
        assert _evidence(out) == ("checks", 1, 1, 0)
        assert out["evidence"]["subjects"] == ["m.ivy"]
        oc.validate(out)

    @pytest.mark.asyncio
    async def test_a_warning_alone_stays_a_finding_on_a_pass(self, tmp_path):
        (tmp_path / "m.ivy").write_text(_CLEAN)
        _state, ctx = standalone_context(tmp_path, _Resolver())
        warning = {"file": "m.ivy", "line": 0, "severity": "warning", "message": "w"}
        ctx.check_structural_issues = lambda source, path, cb: [dict(warning)]

        parsed = await diagnostics_reply(ctx, relative_path="m.ivy", mode="structural")

        assert parsed["warning_count"] == 1
        assert parsed["outcome"]["status"] == oc.PASS

    @pytest.mark.parametrize(
        "least, kept",
        [
            (None, ["error", "warning", "hint"]),
            ("hint", ["error", "warning", "hint"]),
            ("info", ["error", "warning"]),
            ("warning", ["error", "warning"]),
            ("error", ["error"]),
        ],
    )
    async def test_min_severity_filters_as_in_full_mode(self, tmp_path, least, kept):
        (tmp_path / "m.ivy").write_text(_CLEAN)
        _state, ctx = standalone_context(tmp_path, _Resolver())
        found = [
            {"file": "m.ivy", "line": 1, "severity": severity, "message": severity}
            for severity in ("error", "warning", "hint")
        ]
        ctx.check_structural_issues = lambda source, path, cb: list(found)

        for call in ({"mode": "structural"}, {"layers": ["structural"]}):
            parsed = await diagnostics_reply(
                ctx, relative_path="m.ivy", min_severity=least, **call
            )

            assert [d["severity"] for d in parsed["diagnostics"]] == kept, call
            assert parsed["diagnostic_count"] == len(kept), call
            assert parsed["error_count"] == 1, call
            assert parsed["warning_count"] == kept.count("warning"), call

    async def test_a_list_that_leaves_the_structural_layer_out_is_refused(
        self, tmp_path
    ):
        """The mode runs that layer alone, so the call asks for nothing it can run."""
        (tmp_path / "m.ivy").write_text(_STRAY_BRACE)
        _state, ctx = standalone_context(tmp_path, _Resolver())

        parsed = await diagnostics_reply(
            ctx, relative_path="m.ivy", mode="structural", layers=["semantic"]
        )

        out = parsed["outcome"]
        assert (out["status"], out["reason"]) == (oc.ERROR, "invalid_argument")
        assert "'layers'" in out["detail"]
        assert "mode='full'" in out["detail"]
        assert "diagnostics" not in parsed

    async def test_a_named_layer_the_mode_does_not_run_is_named(self, tmp_path):
        (tmp_path / "m.ivy").write_text(_CLEAN)
        _state, ctx = standalone_context(tmp_path, _Resolver())

        parsed = await diagnostics_reply(
            ctx,
            relative_path="m.ivy",
            mode="structural",
            layers=["pattern", "structural", "lexer"],
        )

        out = parsed["outcome"]
        assert out["status"] == oc.PASS
        assert out["evidence"]["unevaluated"] == ["lexer", "pattern"]
        assert out["detail"].endswith("; not run: lexer, pattern")

    @pytest.mark.asyncio
    async def test_an_error_with_no_resolver_fails_and_keeps_the_unchecked_count(
        self, tmp_path
    ):
        (tmp_path / "m.ivy").write_text(_STRAY_BRACE)
        _state, ctx = standalone_context(tmp_path)

        parsed = await diagnostics_reply(ctx, relative_path="m.ivy", mode="structural")

        assert parsed["outcome"]["status"] == oc.FAIL
        assert parsed["outcome"]["reason"] == "diagnostic_error"
        assert parsed["success"] is False
        assert parsed["includes_unchecked"] == 0
        assert "includes unchecked" in parsed["note"]
        assert _evidence(parsed["outcome"]) == ("checks", 1, 0, 1)

    @pytest.mark.asyncio
    async def test_an_error_of_another_layer_discharges_no_unchecked_include(
        self, tmp_path
    ):
        """The lexer refutes; the structural layer finds nothing, includes unread."""
        (tmp_path / "m.ivy").write_text("#lang ivy1.7\ntype t ?\n")
        _state, ctx = standalone_context(tmp_path)

        parsed = await diagnostics_reply(
            ctx, relative_path="m.ivy", mode="full", layers=["structural", "lexer"]
        )

        out = parsed["outcome"]
        assert (out["status"], out["reason"]) == (oc.FAIL, "diagnostic_error")
        assert "Lexer error" in out["detail"]
        assert _evidence(out) == ("checks", 2, 0, 1)


@pytest.mark.parametrize(
    "arguments, ran, not_run",
    [
        ({"mode": "structural"}, 1, []),
        (
            {"mode": "structural", "layers": ["pattern", "structural", "lexer"]},
            1,
            ["lexer", "pattern"],
        ),
        ({"mode": "full"}, 3, ["semantic", "coverage"]),
    ],
    ids=["structural", "structural-with-other-layers-named", "full"],
)
async def test_a_run_with_no_resolver_and_no_error_names_the_layers_that_did_not_run(
    tmp_path, arguments, ran, not_run
):
    (tmp_path / "m.ivy").write_text(_CLEAN)
    _state, ctx = standalone_context(tmp_path)
    _building(ctx)

    parsed = await diagnostics_reply(ctx, relative_path="m.ivy", **arguments)

    out = parsed["outcome"]
    assert (out["status"], out["reason"]) == (oc.INCOMPLETE, "resolver_unavailable")
    # The structural layer ran without its include check, so nothing discharged it.
    assert _evidence(out) == ("checks", ran, ran - 1, 0)
    assert out["evidence"]["subjects"] == ["m.ivy"]
    assert out["evidence"]["unevaluated"] == not_run
    named = f"; not run: {', '.join(not_run)}" if not_run else ""
    assert out["detail"] == parsed["note"] + named


class TestFull:
    @pytest.mark.asyncio
    async def test_a_pass_lists_the_layers_that_did_not_run(self, tmp_path):
        (tmp_path / "m.ivy").write_text(_CLEAN)
        _state, ctx = standalone_context(tmp_path, _Resolver())
        _building(ctx)

        parsed = await diagnostics_reply(ctx, relative_path="m.ivy", mode="full")

        out = parsed["outcome"]
        assert out["status"] == oc.PASS
        assert _evidence(out) == ("checks", 3, 3, 0)
        assert out["evidence"]["unevaluated"] == ["semantic", "coverage"]
        assert out["evidence"]["subjects"] == ["m.ivy"]
        oc.validate(out)

    @pytest.mark.asyncio
    async def test_an_error_fails_first_whatever_did_not_run(self, tmp_path):
        (tmp_path / "m.ivy").write_text(_STRAY_BRACE)
        _state, ctx = standalone_context(tmp_path, _Resolver())
        _building(ctx)

        parsed = await diagnostics_reply(ctx, relative_path="m.ivy", mode="full")

        out = parsed["outcome"]
        assert out["status"] == oc.FAIL
        assert out["reason"] == "diagnostic_error"
        kind, evaluated, discharged, refuted = _evidence(out)
        assert (kind, evaluated) == ("checks", 3)
        assert refuted >= 1 and discharged == evaluated - refuted
        assert out["evidence"]["unevaluated"] == ["semantic", "coverage"]
        assert out["detail"] == (
            f"{parsed['error_count']} error diagnostic(s) in m.ivy: "
            f"{_first_error(parsed)}"
        )
        oc.validate(out)

    @pytest.mark.asyncio
    async def test_only_a_building_layer_asked_reads_still_computing(self, tmp_path):
        (tmp_path / "m.ivy").write_text(_CLEAN)
        _state, ctx = standalone_context(tmp_path, _Resolver())
        _building(ctx)

        parsed = await diagnostics_reply(
            ctx, relative_path="m.ivy", mode="full", layers=["semantic"]
        )

        out = parsed["outcome"]
        assert out["status"] == oc.INCOMPLETE
        assert out["reason"] == "still_computing"
        assert out["partial"] is True
        assert out["evidence"]["unevaluated"] == ["semantic"]
        assert out["detail"] == parsed["layer_errors"][0]["error"]
        oc.validate(out)

    @pytest.mark.asyncio
    async def test_a_layer_that_raised_did_not_run(self, tmp_path, monkeypatch):
        from ivy_lsp.core.parsing import fallback_scanner

        def _boom(source, path):
            raise RuntimeError("boom")

        monkeypatch.setattr(fallback_scanner, "fallback_scan", _boom)
        (tmp_path / "m.ivy").write_text(_CLEAN)
        _state, ctx = standalone_context(tmp_path, _Resolver())

        alone = await diagnostics_reply(
            ctx, relative_path="m.ivy", mode="full", layers=["lexer"]
        )
        _building(ctx)
        every_layer = await diagnostics_reply(ctx, relative_path="m.ivy", mode="full")

        assert alone["outcome"]["status"] == oc.ERROR
        assert alone["outcome"]["reason"] == "internal_error"
        assert alone["outcome"]["detail"] == "boom"
        assert every_layer["outcome"]["status"] == oc.PASS
        assert every_layer["outcome"]["evidence"]["unevaluated"] == [
            "lexer",
            "semantic",
            "coverage",
        ]

    @pytest.mark.asyncio
    async def test_only_a_failed_layer_asked_reads_error_with_its_message(
        self, tmp_path
    ):
        (tmp_path / "m.ivy").write_text(_CLEAN)
        _state, ctx = standalone_context(tmp_path, _Resolver())
        _graph_failed(ctx)

        parsed = await diagnostics_reply(
            ctx, relative_path="m.ivy", mode="full", layers=["coverage"]
        )

        out = parsed["outcome"]
        assert out["status"] == oc.ERROR
        assert out["reason"] == "internal_error"
        assert out["detail"] == parsed["layer_errors"][0]["error"]
        oc.validate(out)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "layers",
        [["bogus"], ["structural", "bogus"], []],
        ids=["one", "mixed", "empty"],
    )
    async def test_a_layers_list_naming_no_known_layer_is_refused(
        self, tmp_path, layers
    ):
        (tmp_path / "m.ivy").write_text(_CLEAN)
        _state, ctx = standalone_context(tmp_path, _Resolver())

        parsed = await diagnostics_reply(
            ctx, relative_path="m.ivy", mode="full", layers=layers
        )

        assert parsed["success"] is False
        assert "diagnostics" not in parsed
        for layer in _LAYERS:
            assert layer in parsed["message"]
        assert oc.default_outcome("ivy_diagnostics", parsed)["status"] == oc.ERROR


class TestASemanticLayerAloneThatDidNotRun:
    """Only a workspace file not analysed yet is a build a retry can wait out."""

    @pytest.mark.asyncio
    async def test_a_workspace_file_not_analysed_yet_reads_still_computing(
        self, tmp_path
    ):
        ivy_file = tmp_path / "x.ivy"
        ivy_file.write_text(TAGGED_SOURCE)
        ctx, _pipeline, _server = language_server_stand_in(
            tmp_path, model_with_an_orphaned_tag(str(ivy_file), line=2)
        )

        result = await semantic_layer(ctx, "x.ivy")

        out = result["outcome"]
        assert out["status"] == oc.INCOMPLETE
        assert out["reason"] == "still_computing"
        assert out["evidence"]["unevaluated"] == ["semantic"]
        oc.validate(out)

    @pytest.mark.asyncio
    async def test_a_file_outside_the_active_workspace_reads_error(self, tmp_path):
        ivy_file = tmp_path / "x.ivy"
        ivy_file.write_text(TAGGED_SOURCE)
        ctx, pipeline, server = language_server_stand_in(
            tmp_path, model_with_an_orphaned_tag(str(ivy_file), line=2)
        )
        in_a_workspace("bgp")(ctx, pipeline, server, str(ivy_file))

        result = await semantic_layer(ctx, "x.ivy")

        out = result["outcome"]
        assert out["status"] == oc.ERROR
        assert out["reason"] == "internal_error"
        assert out["detail"].startswith("x.ivy lies outside the active workspace 'bgp'")
        oc.validate(out)


# --- ivy_diagnostics, collisions ------------------------------------------------------


async def _collisions(
    collision_map: dict, file_to_layer: dict, staged: dict, active=None
) -> dict:
    resolver = MagicMock()
    resolver.collision_map = collision_map
    resolver.file_to_layer = file_to_layer
    resolver.active_layers = set(active or ())
    resolver.staged_files = staged
    ctx = ToolContext(root="/ws", include_resolver=resolver)
    return await diagnostics_reply(ctx, mode="collisions")


_A1, _A2 = "/ws/quic/types.ivy", "/ws/quic/sub/types.ivy"
_B1, _B2 = "/ws/quic/frame.ivy", "/ws/tls/frame.ivy"
_STAGED = {"types.ivy": _A1, "frame.ivy": _B1, "conn.ivy": "/ws/quic/conn.ivy"}


class TestCollisions:
    @pytest.mark.asyncio
    async def test_an_intra_layer_collision_reads_fail_by_basename(self):
        result = await _collisions(
            {"types.ivy": [_A1, _A2], "frame.ivy": [_B1, _B2]},
            {_A1: "quic", _A2: "quic", _B1: "quic", _B2: "tls"},
            _STAGED,
            active={"quic"},
        )

        out = result["outcome"]
        assert out["tool"] == "ivy_diagnostics"
        assert out["status"] == oc.FAIL
        assert out["reason"] == "diagnostic_error"
        assert _evidence(out) == ("files", 3, 2, 1)
        assert out["evidence"]["subjects"] == ["types.ivy"]
        assert out["detail"] == "1 intra-layer collision(s): types.ivy"
        assert result["total_collisions"] == 2
        oc.validate(out)

    @pytest.mark.asyncio
    async def test_a_cross_layer_collision_alone_reads_pass(self):
        result = await _collisions(
            {"frame.ivy": [_B1, _B2]},
            {_B1: "quic", _B2: "tls"},
            _STAGED,
            active={"quic"},
        )

        out = result["outcome"]
        assert out["status"] == oc.PASS
        assert _evidence(out) == ("files", 3, 3, 0)
        assert out["evidence"]["subjects"] == []
        assert result["by_severity"]["warning"] == 1
        oc.validate(out)

    @pytest.mark.asyncio
    async def test_no_resolver_reads_incomplete_and_keeps_its_keys(self):
        ctx = ToolContext(root="/ws", include_resolver=None)

        result = await diagnostics_reply(ctx, mode="collisions")

        assert result["collisions"] == []
        assert result["error"] == "Resolver not available"
        assert result["outcome"]["status"] == oc.INCOMPLETE
        assert result["outcome"]["reason"] == "resolver_unavailable"
        oc.validate(result["outcome"])

    @pytest.mark.asyncio
    async def test_no_staged_basename_reads_no_files_matched(self):
        result = await _collisions({}, {}, {})

        assert result["outcome"]["status"] == oc.ERROR
        assert result["outcome"]["reason"] == "no_files_matched"
        oc.validate(result["outcome"])


# --- the descriptions -----------------------------------------------------------------


async def _descriptions() -> dict[str, str]:
    mcp = get_mcp_app(workspace_root="/tmp/test-check-fail-outcomes")
    return {t.name: t.description for t in await mcp.list_tools()}


def _named_keys(description: str, mode: str) -> tuple[set[str], set[str]]:
    """The top-level keys a mode's line names: (required, optional with a ``?``)."""
    line = next(ln for ln in description.splitlines() if ln.startswith(f"- {mode}:"))
    body = line.split("→ {", 1)[1]
    depth, field, fields = 0, "", []
    for ch in body:
        if ch in "[{":
            depth += 1
        elif ch in "]}":
            if depth == 0:
                break
            depth -= 1
        if ch == "," and depth == 0:
            fields.append(field)
            field = ""
        else:
            field += ch
    fields.append(field)
    names = [re.match(r"\s*([A-Za-z_]+)(\??)", f) for f in fields]
    required = {m.group(1) for m in names if m and not m.group(2)}
    optional = {m.group(1) for m in names if m and m.group(2)}
    return required, optional


class TestTheDescriptions:
    @pytest.mark.asyncio
    async def test_each_diagnostics_mode_names_the_keys_its_reply_carries(
        self, tmp_path
    ):
        description = (await _descriptions())["ivy_diagnostics"]
        (tmp_path / "m.ivy").write_text(_CLEAN)
        _state, ctx = standalone_context(tmp_path, _Resolver())
        _building(ctx)
        replies = {
            "structural": await diagnostics_reply(
                ctx, relative_path="m.ivy", mode="structural"
            ),
            "full": await diagnostics_reply(ctx, relative_path="m.ivy", mode="full"),
            "collisions": await _collisions({}, {}, _STAGED),
            "dashboard": json.loads(
                extract_text(
                    await get_mcp_app(workspace_root=str(tmp_path)).call_tool(
                        "ivy_diagnostics", {"mode": "dashboard"}
                    )
                )
            ),
        }
        for mode, reply in replies.items():
            required, optional = _named_keys(description, mode)
            keys = set(reply) - {"outcome"}
            assert required <= keys, (mode, required - keys)
            assert keys <= required | optional | {"mode"}, (
                mode,
                keys - required - optional,
            )

    @pytest.mark.asyncio
    async def test_each_description_says_when_its_check_reads_fail(self):
        descriptions = await _descriptions()
        assert "gate_failed" in descriptions["ivy_quality"]
        assert "diagnostic_error" in descriptions["ivy_diagnostics"]
