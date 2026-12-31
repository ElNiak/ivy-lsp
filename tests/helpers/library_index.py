"""A protocol that instantiates library modules, and its stored index.

The workspace holds three files of Ivy's own standard library, copied, and one
protocol whose files use ``vector``. ``build_library_index`` writes the stored index
with the offline builder, and ``stored_indexer`` reads it as a Language Server's
stored start does.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict

from ivy_lsp.core.environment import ivy_stdlib_dir
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
from ivy_lsp.core.parsing.fallback_parser import FallbackOnlyParser
from ivy_lsp.core.parsing.tiered_extractor import tier1_available
from ivy_lsp.core.workspace.context import WorkspaceContext
from ivy_lsp.core.workspace.detection import WorkspaceLayer
from ivy_lsp.lsp.index_builder import IndexBuilder
from ivy_lsp.lsp.offline_index_loader import populate_from_offline_index
from ivy_lsp.mcp.model_builder import merge_stored_requirement_graphs
from tests.helpers.two_protocols import (
    STDLIB,
    loaded_context,
    server_resolver,
    two_protocol_config,
    use_stdlib,
    write_ivy_files,
)

# collections.ivy includes these two, and they include nothing: the protocol
# includes only collections, so order.ivy is a second-level library file.
LIBRARY_FILES = ("collections.ivy", "order.ivy", "collections_impl.ivy")
# 1-based line 160 of collections.ivy is ``instantiate array(domain,range)``,
# the body of ``module vector(range)``: Ivy places every vector[X] expansion's
# ``append`` there, whatever X is.
APPEND_LINE = 159
P_LAYERS = [WorkspaceLayer(id="p", include_paths=["protocol-testing/p"], priority=1)]


# Both using files instantiate vector[t]; the second also vector[u]. Each
# writes it as a struct field's type, as quic's tls_record.ivy writes
# vector[extension], so Ivy places the expansion in collections.ivy. (Written
# in an action's body or as an individual's type, it is placed at that
# statement, in the using file, and is that file's own.)
VECTOR_USERS = {
    "protocol-testing/p/p_types.ivy": "include collections\ntype t\ntype u\n",
    "protocol-testing/p/p_use_a.ivy": (
        "include p_types\ntype rec_a = struct {\n    fa : vector[t]\n}\n"
    ),
    "protocol-testing/p/p_use_b.ivy": (
        "include p_types\ntype rec_b = struct {\n"
        "    fb : vector[t],\n    fu : vector[u]\n}\n"
    ),
}


def p_folder(root: Path) -> Path:
    """Return the protocol's folder in the workspace at *root*."""
    return root / "protocol-testing" / "p"


def library_workspace(tmp_path: Path, monkeypatch, files: Dict[str, str]) -> Path:
    """Write a workspace with the library's files and make the builder find them.

    Args:
        tmp_path: The test's folder.
        monkeypatch: The test's ``monkeypatch``.
        files: The protocol's files, by their path from the root.

    Returns:
        The workspace root.
    """
    root = tmp_path.resolve() / "workspace"
    write_ivy_files(root, files)
    real_library = Path(ivy_stdlib_dir())
    (root / STDLIB).mkdir(parents=True, exist_ok=True)
    for name in LIBRARY_FILES:
        shutil.copyfile(real_library / name, root / STDLIB / name)
    use_stdlib(monkeypatch, root / STDLIB)
    return root


def build_library_index(root: Path, force: bool = False) -> None:
    """Build the protocol's stored index.

    Args:
        root: The workspace root.
        force: Whether every file is parsed again.

    Raises:
        AssertionError: The build does not end ``ok``.
    """
    builder = IndexBuilder(str(root), two_protocol_config(root, P_LAYERS), force=force)
    summary = builder.build_protocol(str(p_folder(root)))
    assert summary["status"] == "ok", summary


def library_context(root: Path) -> WorkspaceContext:
    """Return the context of the workspace at *root*, its stored index loaded."""
    return loaded_context(root, P_LAYERS)


def stored_indexer(root: Path) -> WorkspaceIndexer:
    """An indexer filled as a Language Server's stored start fills it."""
    indexer = WorkspaceIndexer(
        str(root), FallbackOnlyParser(), server_resolver(root, P_LAYERS)
    )
    context = library_context(root)
    merge = merge_stored_requirement_graphs(
        context.protocol_indexes, str(root), tier1_available
    )
    assert merge.graph is not None, merge.skipped
    populate_from_offline_index(context, indexer, requirement_graph=merge.graph)
    return indexer
