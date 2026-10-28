"""One include chain for the structural lints (Engine Landing 24, task 1).

Every lint include question is answered by ``IncludeResolver.resolve`` or not
at all. The MCP callback factories hand back the resolver's own bound
``resolve`` (never a basename-cache closure that can cross protocols), and
``ivy_diagnostics`` answers INCOMPLETE ``resolver_unavailable`` when there is
no resolver, instead of ``success: True`` over a check that never ran.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ivy_lsp.mcp import outcome as oc
from tests.helpers.mcp_helpers import extract_text

pytestmark = pytest.mark.unit

_SOURCE = "#lang ivy1.7\ninclude alpha_mod\ninclude beta_mod\ntype t\n"


class _SpyResolver:
    """A resolver that records every ``resolve`` call and answers nothing."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def resolve(self, name: str, from_file: str) -> str | None:
        self.calls.append((name, from_file))
        return None


def _state_context(root: Path, resolver: Any = None):
    """A standalone-server ToolContext, with or without a resolver."""
    from ivy_lsp.mcp.server import McpServerState

    state = McpServerState(root=str(root), resolver=resolver)
    return state, state.build_tool_context()


async def _diagnostics(ctx, **args: Any) -> dict[str, Any]:
    from ivy_lsp.mcp.server import create_mcp_app

    result = await create_mcp_app(ctx).call_tool("ivy_diagnostics", args)
    return json.loads(extract_text(result))


class TestStandaloneFactory:
    def test_the_callback_is_the_resolvers_own_resolve(self, tmp_path: Path):
        from ivy_lsp.core.indexer.include_resolver import IncludeResolver

        resolver = IncludeResolver(str(tmp_path))
        state, _ctx = _state_context(tmp_path, resolver)

        cb = state.make_resolve_callback()

        assert cb == resolver.resolve
        assert cb.__self__ is resolver

    def test_no_resolver_means_no_callback(self, tmp_path: Path):
        state, ctx = _state_context(tmp_path)

        assert state.make_resolve_callback() is None
        assert ctx.make_resolve_callback() is None


class TestNoResolverEnvelope:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("args", [{"mode": "structural"}, {"mode": "full"}])
    async def test_the_include_check_is_reported_unchecked(
        self, tmp_path: Path, args: dict[str, str]
    ):
        (tmp_path / "m.ivy").write_text(_SOURCE + "}\n")
        _state, ctx = _state_context(tmp_path)

        parsed = await _diagnostics(ctx, relative_path="m.ivy", **args)

        assert parsed["success"] is False
        assert parsed["includes_unchecked"] == 2
        assert "2 includes unchecked" in parsed["note"]
        codes = {d["code"] for d in parsed["diagnostics"]}
        assert "ivy.module.unresolvedInclude" not in codes
        assert "ivy.include.nearMiss" not in codes
        # The other structural checks still ran: the stray closing brace, an
        # error-severity finding, so the run reads FAIL whatever went unchecked.
        assert any("brace" in d["message"].lower() for d in parsed["diagnostics"])
        assert parsed["outcome"]["status"] == oc.FAIL
        assert parsed["outcome"]["reason"] == "diagnostic_error"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("args", [{"mode": "structural"}, {"mode": "full"}])
    async def test_unchecked_includes_and_no_error_read_incomplete(
        self, tmp_path: Path, args: dict[str, str]
    ):
        (tmp_path / "m.ivy").write_text(_SOURCE)
        _state, ctx = _state_context(tmp_path)

        parsed = await _diagnostics(ctx, relative_path="m.ivy", **args)

        assert parsed["success"] is False
        assert parsed["includes_unchecked"] == 2
        assert parsed["outcome"]["status"] == oc.INCOMPLETE
        assert parsed["outcome"]["reason"] == "resolver_unavailable"
        assert "2 includes unchecked" in parsed["outcome"]["detail"]

    @pytest.mark.asyncio
    async def test_a_file_with_no_includes_counts_zero(self, tmp_path: Path):
        (tmp_path / "m.ivy").write_text("#lang ivy1.7\ntype t\n")
        _state, ctx = _state_context(tmp_path)

        parsed = await _diagnostics(ctx, relative_path="m.ivy", mode="structural")

        assert parsed["outcome"]["reason"] == "resolver_unavailable"
        assert parsed["includes_unchecked"] == 0

    @pytest.mark.asyncio
    async def test_a_layers_filter_without_structural_is_not_an_include_check(
        self, tmp_path: Path
    ):
        (tmp_path / "m.ivy").write_text(_SOURCE)
        _state, ctx = _state_context(tmp_path)

        parsed = await _diagnostics(
            ctx, relative_path="m.ivy", mode="full", layers=["lexer"]
        )

        assert "includes_unchecked" not in parsed
        assert parsed.get("outcome", {}).get("reason") != "resolver_unavailable"

    @pytest.mark.asyncio
    async def test_structural_mode_asks_the_resolver_exactly_once_per_include(
        self, tmp_path: Path
    ):
        (tmp_path / "m.ivy").write_text(_SOURCE)
        spy = _SpyResolver()
        _state, ctx = _state_context(tmp_path, spy)

        await _diagnostics(ctx, relative_path="m.ivy", mode="structural")

        assert [name for name, _ in spy.calls] == ["alpha_mod", "beta_mod"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("args", [{"mode": "structural"}, {"mode": "full"}])
    async def test_with_a_resolver_the_check_runs_through_it(
        self, tmp_path: Path, args: dict[str, str]
    ):
        (tmp_path / "m.ivy").write_text(_SOURCE)
        spy = _SpyResolver()
        _state, ctx = _state_context(tmp_path, spy)

        parsed = await _diagnostics(ctx, relative_path="m.ivy", **args)

        # Full mode also builds the semantic model, which resolves includes
        # through the same resolver; the lint's own questions must be among them.
        assert {"alpha_mod", "beta_mod"} <= {name for name, _ in spy.calls}
        assert parsed["success"] is True
        assert "includes_unchecked" not in parsed
        unresolved = [
            d
            for d in parsed["diagnostics"]
            if d["code"] == "ivy.module.unresolvedInclude"
        ]
        assert len(unresolved) == 2
