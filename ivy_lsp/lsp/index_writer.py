"""Index artifact persistence: write a protocol's stored index files."""

from __future__ import annotations

import json
import logging
import os
import shutil
from typing import Any, Dict, List, Optional

from ivy_lsp.lsp.library_index import LIBRARY_CONTRIBUTIONS, LIBRARY_DECLARATIONS

logger = logging.getLogger(__name__)


def write_index_artifacts(
    index_dir: str,
    manifest: dict,
    symbols_map: Dict[str, list],
    includes_map: Dict[str, list],
    includes_raw: Dict[str, List[str]],
    exports_map: Dict[str, dict],
    requirements_map: Dict[str, list],
    semantic_model: Any = None,
    requirement_graph: Any = None,
    library_declarations: Optional[Dict[str, list]] = None,
    library_contributions: Optional[dict] = None,
) -> None:
    """Write all index artifacts to *index_dir*.

    Creates the directory if it doesn't exist. Writes JSON artifacts
    and optional pickle files for semantic model and requirement graph.
    A test's scope is stored in the requirement graph alone, so a
    ``scopes/`` an earlier build left in *index_dir* is removed.

    Args:
        index_dir: The protocol's ``.ivy-index/`` directory.
        manifest: The manifest (``manifest.json``).
        symbols_map: Each own file's rows (``symbols.json``).
        includes_map: The stored include graph's edges (``includes.json``).
        includes_raw: Each own file's include names (``includes_raw.json``).
        exports_map: Each own file's export and import rows (``exports.json``).
        requirements_map: Each own file's requirements (``requirements.json``).
        semantic_model: The semantic model, pickled when given.
        requirement_graph: The requirement graph, pickled when given.
        library_declarations: The protocol's library declarations, by library
            file (:mod:`ivy_lsp.lsp.library_index`); not written when None.
        library_contributions: The build's record of them; not written when
            None.
    """
    os.makedirs(index_dir, exist_ok=True)

    _write_json(os.path.join(index_dir, "manifest.json"), manifest)
    _write_json(os.path.join(index_dir, "symbols.json"), symbols_map)
    _write_json(os.path.join(index_dir, "includes.json"), includes_map)
    _write_json(os.path.join(index_dir, "includes_raw.json"), includes_raw)
    _write_json(os.path.join(index_dir, "exports.json"), exports_map)
    _write_json(os.path.join(index_dir, "requirements.json"), requirements_map)
    if library_declarations is not None:
        _write_json(os.path.join(index_dir, LIBRARY_DECLARATIONS), library_declarations)
    if library_contributions is not None:
        _write_json(
            os.path.join(index_dir, LIBRARY_CONTRIBUTIONS), library_contributions
        )

    _remove_scopes_folder(index_dir)

    if semantic_model is not None:
        _write_pickle(index_dir, "semantic_model.pickle.gz", semantic_model)

    if requirement_graph is not None:
        _write_pickle(index_dir, "requirement_graph.pickle.gz", requirement_graph)


def _write_json(path: str, data: Any) -> None:
    from ivy_lsp.infra.utils.serialization import write_atomic

    try:
        write_atomic(path, json.dumps(data, indent=2, default=str))
    except OSError:
        logger.warning("Failed to write %s", path, exc_info=True)


def _remove_scopes_folder(index_dir: str) -> None:
    # A link is removed as a link, never followed: its target may lie outside
    # the index, and nothing there is the build's to delete.
    path = os.path.join(index_dir, "scopes")
    try:
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        elif os.path.lexists(path):
            os.unlink(path)
    except OSError:
        logger.warning(
            "Failed to remove %s, the test scopes an earlier build stored as "
            "JSON; nothing reads it, and the build goes on",
            path,
            exc_info=True,
        )


def _write_pickle(index_dir: str, filename: str, obj: Any) -> None:
    from ivy_lsp.infra.utils.serialization import write_locked_pickle

    write_locked_pickle(index_dir, filename, obj, logger)
