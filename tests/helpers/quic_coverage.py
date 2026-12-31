"""``ivy_coverage`` called through the MCP app over a quic folder of four files.

The folder holds two stack files, a test that the graph holds a test scope for, and
one that it does not.

``tests/conftest.py`` names this module in ``pytest_plugins``, so every test file sees
its fixture, ``quic_coverage_workspace``.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel, TestScope
from tests.helpers.mcp_helpers import extract_text
from tests.helpers.rfc_section_call import app_and_context

QUIC = "protocol-testing/quic"
HELD = f"{QUIC}/quic_tests/client_tests/quic_client_test_held.ivy"
UNHELD = f"{QUIC}/quic_tests/client_tests/quic_client_test_unheld.ivy"
FRAME = f"{QUIC}/quic_stack/quic_frame.ivy"
TYPES = f"{QUIC}/quic_stack/quic_types.ivy"
STACK = f"{QUIC}/quic_stack"


@pytest.fixture
def quic_coverage_workspace(tmp_path):
    """A quic protocol directory: two stack files, a held test, an unheld one.

    ``quic_frame.ivy`` carries ``[rfc9000:4.1]`` and the held test ``[rfc9000:8.1]``;
    the unheld test is placed and named as a test and carries nothing.
    """
    root = tmp_path.resolve()
    quic = root / QUIC
    (quic / "quic_stack").mkdir(parents=True)
    (quic / "quic_tests" / "client_tests").mkdir(parents=True)
    (quic / "quic_requirements.yaml").write_text(
        "rfc: RFC9000\n"
        "requirements:\n"
        "  rfc9000:4.1:\n"
        "    text: Sender MUST open connection before sending.\n"
        "    section: '4.1'\n"
        "    level: MUST\n"
        "    layer: transport\n"
        "    testable: true\n"
        "  rfc9000:8.1:\n"
        "    text: Receiver SHOULD validate address.\n"
        "    section: '8.1'\n"
        "    level: SHOULD\n"
        "    layer: transport\n"
        "    testable: true\n"
    )
    (root / TYPES).write_text("#lang ivy1.7\n\ntype cid\n")
    (root / FRAME).write_text(
        "#lang ivy1.7\n"
        "\n"
        "include quic_types\n"
        "\n"
        "action send(src:cid, dst:cid)\n"
        "\n"
        "before send {\n"
        "    require src ~= dst; # [rfc9000:4.1]\n"
        "}\n"
    )
    (root / HELD).write_text(
        "#lang ivy1.7\n"
        "\n"
        "include quic_frame\n"
        "\n"
        "action recv(src:cid, dst:cid)\n"
        "\n"
        "before recv {\n"
        "    require src ~= dst; # [rfc9000:8.1]\n"
        "}\n"
        "\n"
        "export send\n"
    )
    (root / UNHELD).write_text("#lang ivy1.7\n")
    return root


def quic_test_scope(root, test, closure, kind="entry_point"):
    """A test scope over *closure*, every path absolute under *root*.

    Args:
        root: The workspace root.
        test: The test's path, relative to it.
        closure: The paths of the files the scope holds, relative to it.
        kind: The scope's kind.

    Returns:
        The scope.
    """
    return TestScope(
        test_file=str(root / test),
        include_closure=frozenset(str(root / f) for f in closure),
        exported_actions=frozenset({"send"}),
        imported_actions=frozenset(),
        tester_role="client",
        kind=kind,
    )


def graph_holding(*scopes):
    """Return a graph that holds *scopes* and nothing else."""
    graph = ScopedRequirementModel()
    for scope in scopes:
        graph.register_test_scope(scope)
    return graph


def held_graph(root):
    """Return the graph that holds the test scope of ``HELD`` under *root*."""
    return graph_holding(quic_test_scope(root, HELD, [HELD, FRAME, TYPES]))


def reader_of(graph):
    """Return a ``get_req_graph_or_none`` that always reads *graph*."""

    async def get_req_graph_or_none(timeout: float = 0.0):
        return graph

    return get_req_graph_or_none


def app_with_graph(root, graph):
    """Run ``start_mcp`` over *root*, its tool context's graph set to *graph*.

    Args:
        root: The workspace root.
        graph: The graph every call reads; None reads as no graph.

    Returns:
        ``(app, ctx)``, so a test can hand the context another graph later.
    """
    app, ctx = app_and_context(root)
    ctx.get_req_graph_or_none = reader_of(graph)
    return app, ctx


def gaps_app(root, graph):
    """:func:`app_with_graph`, its handler reading *graph* as the overlay does.

    ``ctx.make_viz_server_proxy`` is the server's own method and reads the
    server's graph, not the patched ``ctx.get_req_graph_or_none``. The handler reads
    only ``server.indexer.requirement_graph`` (and ``initializing`` when there
    is no indexer), so a plain object stands in for the server.

    Args:
        root: The workspace root.
        graph: The graph every call reads.

    Returns:
        ``(app, ctx)``.
    """
    app, ctx = app_with_graph(root, graph)

    async def make_viz_server_proxy():
        return SimpleNamespace(
            indexer=SimpleNamespace(requirement_graph=graph),
            initializing=False,
            workspace_root=str(root),
        )

    ctx.make_viz_server_proxy = make_viz_server_proxy
    return app, ctx


async def coverage(app, **args) -> dict:
    """Call ``ivy_coverage`` with *args*; return its raw JSON result."""
    return json.loads(extract_text(await app.call_tool("ivy_coverage", args)))


async def coverage_mode(app, mode, path=None) -> dict:
    """Call *mode* at *path*; a diff first takes its stats baseline there.

    Args:
        app: The MCP app.
        mode: The tool's mode.
        path: The ``relative_path``; None sends none.

    Returns:
        The mode's raw JSON result.
    """
    args = {"mode": mode} if path is None else {"mode": mode, "relative_path": path}
    if mode == "diff":
        await coverage(app, **{**args, "mode": "stats"})
    return await coverage(app, **args)
