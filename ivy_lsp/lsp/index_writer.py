"""Index artifact persistence: write a protocol's stored index files."""

from __future__ import annotations

import gzip
import json
import os
import pickle
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.utils.protocol_store import in_its_protocol
from ivy_lsp.lsp.library_index import LIBRARY_CONTRIBUTIONS, LIBRARY_DECLARATIONS

logger = get_logger(__name__)


class IndexNotWritten(Exception):
    """A stored index was not written.

    The text names the file, gives the system's reason and says whether the index from
    before is still there.
    """


def write_index_artifacts(
    index_dir: str,
    manifest: dict,
    symbols_map: Dict[str, list],
    includes_map: Dict[str, list],
    includes_raw: Dict[str, List[str]],
    exports_map: Dict[str, dict],
    requirements_map: Dict[str, dict],
    semantic_model: Any = None,
    requirement_graph: Any = None,
    library_declarations: Optional[Dict[str, list]] = None,
    library_contributions: Optional[dict] = None,
) -> None:
    """Write all index artifacts to *index_dir*, or none of them.

    Creates the directory if it doesn't exist. Every file is written beside the index
    first, into a folder ``.new-*``, and they take their places when all are whole: a
    write that fails, as on a full disk, leaves the index from before as it was.

    The manifest is what vouches for the other files, so the one from before is
    removed first and the new one takes its place last. An index that was cut between
    the two has none: no reader loads it, it reads ``stale_major``, and the next build
    reads every source again.

    An artifact that is None is not stored, and a file of its name from an earlier
    build is removed: it holds other sources than the manifest vouches for. A test's
    scope is stored in the requirement graph alone, so a ``scopes/`` an earlier build
    left in *index_dir* is removed.

    No file lock is taken: each file takes its place whole. A process that is killed
    can leave its ``.new-*`` folder, which nothing reads.

    Args:
        index_dir: The protocol's ``.ivy-index/`` directory.
        manifest: The manifest (``manifest.json``).
        symbols_map: Each own file's rows (``symbols.json``).
        includes_map: The stored include graph's edges (``includes.json``).
        includes_raw: Each own file's include names (``includes_raw.json``).
        exports_map: Each own file's export and import rows (``exports.json``).
        requirements_map: Each own file's requirements and assignments, under
            ``requirements`` and ``writes`` (``requirements.json``).
        semantic_model: The semantic model, its paths relative to the protocol
            directory (``SemanticModel.relative_to``); None when it could not be built.
        requirement_graph: The requirement graph; None when it could not be built.
        library_declarations: The protocol's library declarations, by library
            file (:mod:`ivy_lsp.lsp.library_index`); not written when None.
        library_contributions: The build's record of them; not written when
            None.

    Raises:
        IndexNotWritten: A file could not be written or could not take its place, or a
            link leads *index_dir* elsewhere.
    """
    from ivy_lsp.infra.utils.serialization import _fsync_directory

    artifacts = {
        "symbols.json": symbols_map,
        "includes.json": includes_map,
        "includes_raw.json": includes_raw,
        "exports.json": exports_map,
        "requirements.json": requirements_map,
        LIBRARY_DECLARATIONS: library_declarations,
        LIBRARY_CONTRIBUTIONS: library_contributions,
        "semantic_model.pickle.gz": semantic_model,
        "requirement_graph.pickle.gz": requirement_graph,
    }
    index, new = Path(index_dir), None
    at = ".ivy-index/"
    before = "The stored index from before is kept, if there was one."
    try:
        in_its_protocol(index_dir)
        index.mkdir(parents=True, exist_ok=True)
        new = Path(tempfile.mkdtemp(dir=index, prefix=".new-"))
        for at, content in [*artifacts.items(), ("manifest.json", manifest)]:
            if content is not None:
                _write(new / at, content)

        # Not only put in place last: beside new files, the manifest from before reads
        # fresh when the sources are those it records, as in a forced build.
        (index / "manifest.json").unlink(missing_ok=True)
        before = "No index is stored now."
        for at, content in artifacts.items():
            if content is None:
                (index / at).unlink(missing_ok=True)
            else:
                os.replace(new / at, index / at)
        _fsync_directory(index_dir)
        at = "manifest.json"
        os.replace(new / at, index / at)
        _fsync_directory(index_dir)
    except OSError as exc:
        raise IndexNotWritten(
            f"The index was not written. {at}: {exc.strerror or exc}. {before}"
        ) from exc
    finally:
        if new is not None:
            shutil.rmtree(new, ignore_errors=True)
    _remove_scopes_folder(index_dir)


def _write(path: Path, content: Any) -> None:
    from ivy_lsp.infra.utils.serialization import write_atomic

    if path.suffix == ".json":
        write_atomic(str(path), json.dumps(content, indent=2, default=str))
    else:
        stored = pickle.dumps(content, protocol=pickle.HIGHEST_PROTOCOL)
        write_atomic(str(path), gzip.compress(stored))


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
