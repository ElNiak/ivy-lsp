"""``ivy_rfc``'s section call made through the MCP app, and its reply read.

The tree the calls run over is ``tests/helpers/bgp_section_tree.py``'s.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ivy_lsp.core.analysis.requirement_graph import RequirementNode
from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel, TestScope
from ivy_lsp.core.rfc.fetcher import FetchResult
from ivy_lsp.infra.config import reset_config
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.model_builder import merge_stored_requirement_graphs
from tests.helpers.bgp_section_tree import (
    BGP,
    CHECK,
    CHECK_TAGS,
    HARNESS,
    RFC_TEXT,
    TESTS,
    UPDATE,
    UPDATE_TAGS,
)
from tests.helpers.mcp_helpers import extract_text
from tests.helpers.reply import reply_text


def _scope(root: Path, test: str, kind: str = "entry_point") -> TestScope:
    return TestScope(
        test_file=str(root / test),
        include_closure=frozenset(str(root / f) for f in (test, UPDATE, CHECK)),
        exported_actions=frozenset({"recv"}),
        imported_actions=frozenset(),
        tester_role="client",
        kind=kind,
    )


def stored_section_graph(root: Path, *, scopes: bool = True):
    """The MCP process's graph as the stored merge gives it: nodes and test scopes.

    With *scopes* False the protocol's stored index holds no test scope.

    Args:
        root: The tree's root.
        scopes: Whether the stored index holds the ten tests' and the harness's scopes.

    Returns:
        The merged graph.
    """
    graph = ScopedRequirementModel()
    for rel, tags in ((UPDATE, UPDATE_TAGS), (CHECK, CHECK_TAGS)):
        for i in range(len(tags)):
            line = 7 + i
            graph.add_requirement(
                RequirementNode(
                    id=f"{root / rel}:{line}",
                    kind="require",
                    formula_text="m ~= n",
                    line=line,
                    start_col=4,
                    file=str(root / rel),
                    monitor_action="recv",
                    mixin_kind="before",
                )
            )
    if scopes:
        for test in TESTS:
            graph.register_test_scope(_scope(root, test))
        graph.register_test_scope(_scope(root, HARNESS, kind="harness"))
    # The tree's other protocol holds no requirement; the merge takes all or none.
    stored = {"bgp": graph, "quic": ScopedRequirementModel()}
    indexes = {
        protocol: SimpleNamespace(
            requirement_graph=its_graph,
            staleness=SimpleNamespace(status="fresh"),
            manifest={},
            index_dir=str(root / "protocol-testing" / protocol / ".ivy-index"),
        )
        for protocol, its_graph in stored.items()
    }
    merge = merge_stored_requirement_graphs(indexes, str(root), lambda: False)
    assert merge.graph is not None
    return merge.graph


def app_and_context(root: Path, graph: object = None):
    """Run ``start_mcp`` over *root*; with *graph*, the context's graph is that one.

    Args:
        root: The workspace root.
        graph: The requirement graph every call reads; None keeps the server's own.

    Returns:
        ``(app, ctx)``.
    """
    from ivy_lsp.mcp import startup

    seen = []
    real = startup.create_mcp_app

    def capture(ctx):
        seen.append(ctx)
        return real(ctx)

    with patch.object(startup, "create_mcp_app", side_effect=capture):
        app = startup.start_mcp(workspace_root=str(root), _return_app=True)
    (ctx,) = seen
    if graph is not None:

        async def get_req_graph_or_none(timeout: float = 0.0):
            return graph

        ctx.get_req_graph_or_none = get_req_graph_or_none
    return app, ctx


@contextmanager
def rfc_4271_fetched():
    """While it is open, RFC 4271 is fetched as ``RFC_TEXT``."""
    with patch("ivy_lsp.core.rfc.service.fetch_rfc") as fetch:
        fetch.return_value = FetchResult(
            text=RFC_TEXT,
            source="https://rfc-editor.org/rfc/rfc4271.txt",
            content_hash="abc",
        )
        yield


async def _reply(app, tool: str, **args):
    with rfc_4271_fetched():
        return await app.call_tool(tool, args)


async def tool_result(app, tool: str, **args) -> dict:
    """Call *tool* with *args* and return its raw JSON result."""
    return json.loads(extract_text(await _reply(app, tool, **args)))


async def tool_text(app, tool: str, **args) -> str:
    """Call *tool* and return the text a client receives.

    A rendered reply is one ``CallToolResult``.
    """
    return reply_text(await _reply(app, tool, **args))


async def section_result(app, **args) -> dict:
    """Return the raw JSON result of a call for section 6.3, with *args* added."""
    return await tool_result(
        app, "ivy_rfc", mode="section", number="4271", section="6.3", **args
    )


async def section_text(app, section: str = "6.3", **args) -> str:
    """Return the text a client receives for a call for *section*."""
    return await tool_text(
        app, "ivy_rfc", mode="section", number="4271", section=section, **args
    )


async def set_workspace(app, **args) -> dict:
    """Set the active workspace with *args* and return the result, a success."""
    data = await tool_result(app, "ivy_workspace", action="set", **args)
    assert data["success"] is True, data
    return data


def as_a_client(monkeypatch, cut: int | None = None) -> None:
    """From here on, a reply is the text a client receives, its body cut at *cut*.

    The suite returns raw JSON; the production path renders each reply, cuts its
    body at ``max_result_chars`` and puts the reply header on it.

    Args:
        monkeypatch: The test's ``monkeypatch``.
        cut: The body's length limit; None keeps the default.
    """
    monkeypatch.delenv("IVY_LSP_RAW_JSON", raising=False)
    if cut is not None:
        monkeypatch.setenv("IVY_LSP_MAX_RESULT_CHARS", str(cut))
    reset_config()


def header_of(text: str) -> dict:
    """Return the reply header *text* opens with, parsed."""
    header = _outcome.parse_reply_header(text)
    assert header is not None, text[:200]
    return header


def body_of(text: str) -> str:
    """The reply's body: what follows the header's closing blank line."""
    return text.split("\n\n", 1)[1]


def preserved_store(root: Path) -> Path:
    """Return the folder bgp's preserved tool results are kept in."""
    return root / BGP / ".panther-ivy" / "preserved" / "tool_output"


def kept_result(root: Path, pointer: dict) -> dict:
    """Return the kept result a pointer names, read from bgp's store by its digest.

    Args:
        root: The tree's root.
        pointer: The pointer to the preserved result.

    Returns:
        The result, its size and digest checked against the pointer.
    """
    assert pointer["sub_kind"] == "tool_output"
    assert pointer["protocol"] == "bgp"
    data = (preserved_store(root) / pointer["digest"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == pointer["digest"]
    assert len(data) == pointer["size"]
    return json.loads(data)
