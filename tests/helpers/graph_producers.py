"""One workspace's requirement graph, as each process that makes one builds it.

A Language Server scans the workspace and wires its index's graph. An MCP process
with no stored index reads every source and builds one. An index build stores one
graph per protocol, which either process may load. Each function here runs the real
build on the files at a workspace root and reads every file with Ivy's parser, so
that two graphs differ only where two builds do.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, List

from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.core.parsing.tiered_extractor import tier1_available
from ivy_lsp.mcp.model_builder import (
    build_requirement_graph,
    merge_stored_requirement_graphs,
)
from tests.helpers.two_protocols import build_indexes, loaded_context


def ivy_files(root: Path) -> List[str]:
    """Name every Ivy file under *root*, by its path from *root*."""
    return sorted(str(p.relative_to(root)) for p in root.rglob("*.ivy"))


def _resolver(root: Path) -> IncludeResolver:
    """A resolver over *root* whose standard library is an empty folder."""
    std = root.parent / "std"
    std.mkdir(exist_ok=True)
    return IncludeResolver(str(root), ivy_include_path=str(std))


def language_server_indexer(root: Path) -> WorkspaceIndexer:
    """Index *root* as a Language Server does, then save each file once.

    The scan reads every file with the lexer; a save reads it with Ivy's parser.

    Args:
        root: The workspace root.

    Returns:
        The indexer, whose ``requirement_graph`` is the server's.
    """
    indexer = WorkspaceIndexer(str(root), IvyParserWrapper(), _resolver(root))
    indexer.index_workspace()
    for rel in ivy_files(root):
        path = os.path.join(str(root), rel)
        indexer.reindex_own_file(path, indexer.next_reindex_generation(path))
    return indexer


def mcp_build_graph(root: Path) -> Any:
    """Build *root*'s graph from its sources, as an MCP process does.

    Args:
        root: The workspace root.

    Returns:
        The graph.
    """
    graph = build_requirement_graph(
        root=str(root),
        ivy_files=ivy_files(root),
        resolver=_resolver(root),
        include_paths=[],
        exclude_dirs=(),
    )
    assert graph is not None, "the build failed"
    return graph


def build_stored_graphs(root: Path) -> None:
    """Build the stored index of each folder in ``protocol-testing/`` of *root*."""
    build_indexes(root, *_protocols(root))


def stored_graph(root: Path) -> Any:
    """Load the stored index of each protocol under *root* and merge their graphs.

    Args:
        root: The workspace root; :func:`build_stored_graphs` ran on its files.

    Returns:
        The merged graph.
    """
    merge = merge_stored_requirement_graphs(
        loaded_context(root).protocol_indexes, str(root), tier1_available
    )
    assert sorted(merge.used) == _protocols(root), merge.skipped
    return merge.graph


def _protocols(root: Path) -> List[str]:
    return sorted(p.name for p in (root / "protocol-testing").iterdir())
