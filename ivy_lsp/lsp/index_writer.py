"""Index artifact persistence: write manifest, symbols, includes, exports, requirements."""

from __future__ import annotations

import json
import logging
import os
import shutil
from typing import Any, Dict, List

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
) -> None:
    """Write all index artifacts to *index_dir*.

    Creates the directory if it doesn't exist. Writes JSON artifacts
    and optional pickle files for semantic model and requirement graph.
    A test's scope is stored in the requirement graph alone, so a
    ``scopes/`` an earlier build left in *index_dir* is removed.
    """
    os.makedirs(index_dir, exist_ok=True)

    _write_json(os.path.join(index_dir, "manifest.json"), manifest)
    _write_json(os.path.join(index_dir, "symbols.json"), symbols_map)
    _write_json(os.path.join(index_dir, "includes.json"), includes_map)
    _write_json(os.path.join(index_dir, "includes_raw.json"), includes_raw)
    _write_json(os.path.join(index_dir, "exports.json"), exports_map)
    _write_json(os.path.join(index_dir, "requirements.json"), requirements_map)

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
