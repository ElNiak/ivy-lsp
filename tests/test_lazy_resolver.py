"""Test that ToolContext.include_resolver lazily resolves from the LSP server."""

from unittest.mock import MagicMock

import pytest


def test_include_resolver_direct_assignment():
    """Direct assignment via setter should be returned by the getter."""
    from ivy_lsp.mcp.context import ToolContext

    ctx = ToolContext(root="/tmp", staging_dir=None, executor=None, base_path=None)
    resolver = MagicMock()
    ctx.include_resolver = resolver
    assert ctx.include_resolver is resolver


def test_include_resolver_defaults_to_none():
    """Without assignment or server ref, include_resolver should be None."""
    from ivy_lsp.mcp.context import ToolContext

    ctx = ToolContext(root="/tmp", staging_dir=None, executor=None, base_path=None)
    assert ctx.include_resolver is None


def test_include_resolver_lazy_from_server_ref():
    """When _lsp_server_ref is set and indexer has a resolver, return it lazily."""
    from ivy_lsp.mcp.context import ToolContext

    ctx = ToolContext(root="/tmp", staging_dir=None, executor=None, base_path=None)

    mock_resolver = MagicMock()
    mock_indexer = MagicMock()
    mock_indexer.resolver = mock_resolver
    mock_server = MagicMock()
    mock_server._indexer = mock_indexer

    ctx._lsp_server_ref = mock_server
    assert ctx.include_resolver is mock_resolver


def test_include_resolver_lazy_none_when_indexer_not_ready():
    """When server ref is set but indexer is None, return None."""
    from ivy_lsp.mcp.context import ToolContext

    ctx = ToolContext(root="/tmp", staging_dir=None, executor=None, base_path=None)

    mock_server = MagicMock()
    mock_server._indexer = None

    ctx._lsp_server_ref = mock_server
    assert ctx.include_resolver is None


def test_include_resolver_direct_takes_precedence_over_lazy():
    """Direct assignment should take precedence over lazy resolution."""
    from ivy_lsp.mcp.context import ToolContext

    ctx = ToolContext(root="/tmp", staging_dir=None, executor=None, base_path=None)

    direct_resolver = MagicMock(name="direct")
    lazy_resolver = MagicMock(name="lazy")
    mock_indexer = MagicMock()
    mock_indexer.resolver = lazy_resolver
    mock_server = MagicMock()
    mock_server._indexer = mock_indexer

    ctx._lsp_server_ref = mock_server
    ctx.include_resolver = direct_resolver

    assert ctx.include_resolver is direct_resolver


def test_include_resolver_lazy_picks_up_late_indexer():
    """If indexer initializes after context creation, lazy resolution picks it up."""
    from ivy_lsp.mcp.context import ToolContext

    ctx = ToolContext(root="/tmp", staging_dir=None, executor=None, base_path=None)

    mock_server = MagicMock()
    mock_server._indexer = None
    ctx._lsp_server_ref = mock_server

    assert ctx.include_resolver is None

    late_resolver = MagicMock(name="late")
    mock_indexer = MagicMock()
    mock_indexer.resolver = late_resolver
    mock_server._indexer = mock_indexer

    assert ctx.include_resolver is late_resolver


def test_from_lsp_server_stores_server_ref():
    """from_lsp_server should store the server as _lsp_server_ref."""
    from ivy_lsp.mcp.context import ToolContext

    mock_server = MagicMock()
    mock_server._indexer = None
    mock_server._semantic_model = None
    mock_server._initializing = False

    ctx = ToolContext.from_lsp_server(mock_server)
    assert ctx._lsp_server_ref is mock_server


def test_from_lsp_server_lazy_resolver_with_late_indexer():
    """from_lsp_server context should pick up resolver from a late-initializing indexer."""
    from ivy_lsp.mcp.context import ToolContext

    mock_server = MagicMock()
    mock_server._indexer = None
    mock_server._semantic_model = None
    mock_server._initializing = False

    ctx = ToolContext.from_lsp_server(mock_server)

    assert ctx.include_resolver is None

    late_resolver = MagicMock(name="late_resolver")
    late_resolver._staging_dir = "/tmp/staging"
    late_resolver._exclude_paths = []
    mock_indexer = MagicMock()
    mock_indexer.resolver = late_resolver
    mock_server._indexer = mock_indexer

    assert ctx.include_resolver is late_resolver


def _make_uninit_server():
    """Create a mock LSP server with no indexer (simulates early sidecar start)."""
    mock_server = MagicMock()
    mock_server._indexer = None
    mock_server._semantic_model = None
    mock_server._initializing = False
    mock_server._workspace_context = None
    return mock_server


def _attach_late_indexer(mock_server, ws_root, resolver):
    """Simulate late indexer initialization on a mock server."""
    mock_indexer = MagicMock()
    mock_indexer.resolver = resolver
    mock_indexer._workspace_root = ws_root
    mock_indexer.requirement_graph = None
    mock_server._indexer = mock_indexer


def test_from_lsp_server_resolve_callback_is_read_per_call(tmp_path):
    """The factory reads the resolver when called, never when the context is built.

    The sidecar starts before the indexer is ready, so a callback captured at
    ``from_lsp_server`` time would stay None (or stale) for the whole session.
    """
    from ivy_lsp.core.indexer.include_resolver import IncludeResolver
    from ivy_lsp.mcp.context import ToolContext

    mock_server = _make_uninit_server()
    ctx = ToolContext.from_lsp_server(mock_server)

    # Before the indexer: there is no resolver, so there is no callback.
    assert ctx.make_resolve_callback() is None

    resolver = IncludeResolver(str(tmp_path))
    mock_indexer = MagicMock()
    mock_indexer.resolver = resolver
    mock_server._indexer = mock_indexer

    # After the indexer, on the SAME context: the resolver's own bound resolve.
    cb = ctx.make_resolve_callback()
    assert cb == resolver.resolve
    assert cb.__self__ is resolver


@pytest.mark.asyncio
async def test_from_lsp_server_structural_diagnostics_no_false_unresolved(tmp_path):
    """Structural diagnostics resolve includes after late indexer init.

    Before the indexer is ready the include check is reported as skipped
    (INCOMPLETE ``resolver_unavailable``), never as unresolved; once it is
    ready no false 'unresolved-include' diagnostics are produced.
    """
    import json

    from ivy_lsp.core.indexer.include_resolver import IncludeResolver
    from ivy_lsp.mcp import outcome
    from ivy_lsp.mcp.context import ToolContext
    from ivy_lsp.mcp.server import create_mcp_app
    from tests.helpers.mcp_helpers import extract_text

    inc_name = "zz_diag_test_util"
    ivy_file = f"{inc_name}.ivy"

    utils_dir = tmp_path / "protocol-testing" / "bgp" / "bgp_utils"
    utils_dir.mkdir(parents=True)
    (utils_dir / ivy_file).write_text("#lang ivy1.7\n# utility\n")

    test_dir = tmp_path / "protocol-testing" / "bgp" / "bgp_tests"
    test_dir.mkdir(parents=True)
    test_file = test_dir / "test.ivy"
    test_file.write_text(f"#lang ivy1.7\ninclude order\ninclude {inc_name}\n")

    mock_server = _make_uninit_server()
    ctx = ToolContext.from_lsp_server(mock_server)

    # Before indexer ready: the include check is skipped and says so.
    assert ctx.make_resolve_callback() is None
    ctx.root = str(tmp_path)
    app = create_mcp_app(ctx)
    result = await app.call_tool(
        "ivy_diagnostics",
        {
            "relative_path": str(test_file.relative_to(tmp_path)),
            "mode": "structural",
        },
    )
    parsed = json.loads(extract_text(result))
    assert parsed["success"] is False
    assert parsed["includes_unchecked"] == 2
    assert parsed["outcome"]["status"] == outcome.INCOMPLETE
    assert parsed["outcome"]["reason"] == "resolver_unavailable"
    assert not [
        d
        for d in parsed["diagnostics"]
        if d.get("code") == "ivy.module.unresolvedInclude"
    ]

    # The indexer arrives late, on the SAME context and the SAME app: a REAL
    # resolver that resolves the include from the including file's directory.
    # A mock here would answer every name and prove nothing about the lint.
    late_file = utils_dir / "late.ivy"
    late_file.write_text(f"#lang ivy1.7\ninclude {inc_name}\n")
    _attach_late_indexer(mock_server, str(tmp_path), IncludeResolver(str(tmp_path)))

    result_after = await app.call_tool(
        "ivy_diagnostics",
        {
            "relative_path": str(late_file.relative_to(tmp_path)),
            "mode": "structural",
        },
    )
    after = json.loads(extract_text(result_after))
    assert after.get("success") is not False
    assert "includes_unchecked" not in after
    assert "resolver_unavailable" not in json.dumps(after.get("outcome", {}))
    assert not [
        d
        for d in after["diagnostics"]
        if d.get("code") == "ivy.module.unresolvedInclude"
    ], f"Expected no unresolved includes after indexer ready, got: {after}"
