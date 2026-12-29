"""The semantic model of a folder of Ivy files, built both ways, and its edges.

``build_stored`` reads rows as an index build stores them, and ``build_live`` reads
the files as a live build does. ``tests/conftest.py`` names this module in
``pytest_plugins``, so every test file sees its fixture, ``edge_build``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Dict, FrozenSet, Optional, Set, Tuple

import pytest

from ivy_lsp.core.semantic.edges import SemanticEdgeType
from ivy_lsp.core.semantic.model_builder import (
    PrecomputedFileData,
    build_semantic_model,
)
from ivy_lsp.core.semantic.nodes import SymbolNode

# One end of an edge: (qualified name, file name).
End = Tuple[str, str]
Edge = Tuple[End, End]


def write_texts(root: Path, files: Dict[str, str]) -> str:
    """Write files into *root*.

    Args:
        root: The folder, which exists.
        files: Each file's text, by its name.

    Returns:
        The folder's path, as the builds take it.
    """
    for name, text in files.items():
        (root / name).write_text(text)
    return str(root)


def folder_resolver(root: str, *library: str) -> Callable[[str, str], Optional[str]]:
    """Return an include resolver that looks in *root*, then in *library*.

    Args:
        root: The files' folder.
        *library: More folders, read in their order.

    Returns:
        A callable from an included name and the including file to a path or None.
    """

    def resolve(name: str, _from_file: str) -> Optional[str]:
        for folder in (root, *library):
            path = os.path.join(folder, name + ".ivy")
            if os.path.isfile(path):
                return path
        return None

    return resolve


def file_scopes(
    root: str, scopes: Dict[str, Set[str]]
) -> Callable[[str], FrozenSet[str]]:
    """Return the File scope lookup of a build.

    Args:
        root: The files' folder.
        scopes: Each file's scope, all by file name. A file left out has itself alone.

    Returns:
        A callable from a file's path to its scope's paths.
    """

    def scope_of(abs_path: str) -> FrozenSet[str]:
        own = os.path.basename(abs_path)
        names = scopes.get(own, {own})
        return frozenset(os.path.join(root, n) for n in names)

    return scope_of


def ivy_files_in(root: str) -> Callable[[str], list]:
    """Return a file lister that names the Ivy files directly in *root*."""
    return lambda _root: sorted(f for f in os.listdir(root) if f.endswith(".ivy"))


def stored_rows(root: str, *library: str) -> Dict[str, PrecomputedFileData]:
    """The rows an index build stores: each file read by the parser (tier 1).

    Args:
        root: The files' folder.
        *library: More folders an include is looked for in.

    Returns:
        The rows by file path.
    """
    from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor

    extractor = TieredExtractor(resolve_callback=folder_resolver(root, *library))
    rows: Dict[str, PrecomputedFileData] = {}
    for name in ivy_files_in(root)(root):
        path = os.path.join(root, name)
        with open(path) as fh:
            result = extractor.extract(fh.read(), path)
        assert result.tier_used == 1, f"{name} did not parse at tier 1: {result.errors}"
        rows[path] = PrecomputedFileData(
            symbols=[s.to_dict() for s in result.symbols],
            tier_used=result.tier_used,
        )
    return rows


def build_stored(root: str, scopes: Dict[str, Set[str]]):
    """Build the model of *root* from the rows an index build stores.

    Args:
        root: The files' folder.
        scopes: Each file's File scope, by file name.

    Returns:
        The semantic model.
    """
    return build_semantic_model(
        root=root,
        find_files_fn=ivy_files_in(root),
        include_resolver=folder_resolver(root),
        precomputed_extractions=stored_rows(root),
        scope_of=file_scopes(root, scopes),
    )


def build_live(root: str, scopes: Optional[Dict[str, Set[str]]]):
    """Build the model of *root* from its files, with no stored row.

    Args:
        root: The files' folder.
        scopes: Each file's File scope, by file name; None gives the build no scopes.

    Returns:
        The semantic model.
    """
    return build_semantic_model(
        root=root,
        find_files_fn=ivy_files_in(root),
        include_resolver=folder_resolver(root),
        scope_of=None if scopes is None else file_scopes(root, scopes),
    )


@pytest.fixture(params=["stored", "live"])
def edge_build(request):
    """Build a model on the regex path (stored rows) or the parser path (none)."""
    if request.param == "stored":
        return lambda root, scopes: build_stored(root, scopes)
    return lambda root, scopes: build_live(root, scopes)


def end_of(model, node_id: str) -> End:
    """Return the edge end that names the node *node_id* of *model*."""
    node = model.get_node(node_id)
    return (node.qualified_name, os.path.basename(node.file))


def edges_of(model) -> Set[Tuple[SemanticEdgeType, End, End]]:
    """Return every edge out of a symbol of *model*, its type first."""
    out = set()
    for node in model.get_nodes_by_type(SymbolNode):
        for etype, target in model.get_outgoing(node.id):
            out.add((etype, end_of(model, node.id), end_of(model, target)))
    return out


def calls_of(model) -> Set[Edge]:
    """Return the ``CALLS`` edges of *model*."""
    return {
        (src, dst)
        for etype, src, dst in edges_of(model)
        if etype == SemanticEdgeType.CALLS
    }
