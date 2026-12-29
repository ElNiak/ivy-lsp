"""Offline index deserialization: load pickles, merge per-protocol models."""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional, Set

from ivy_lsp.infra.observability import (
    LogCategory,
    LogEvent,
    StructuredLogAdapter,
    get_logger,
)
from ivy_lsp.infra.utils.path_normalize import PathResolver

logger = get_logger(__name__)
slog = StructuredLogAdapter(logger, {})


def _stored_row_digests(
    proto_idx: Any, files: Set[str], paths: PathResolver
) -> Dict[str, str]:
    """Return the manifest's digest of each file a stored model holds rows for.

    The manifest is written by the same build as the model, so its digest of a
    file is the text the file's rows were made from. A file the manifest has no
    digest for is left out: nothing then says which text its rows came from,
    so it is never reported as changed on disk.

    Args:
        proto_idx: A loaded protocol index, with its ``index_dir`` and
            ``manifest``.
        files: The files its stored model holds rows for, by their real paths.
        paths: What reads a stored name as the file's real path.

    Returns:
        File path -> the digest of the file's bytes the index was built from.
    """
    files_meta = (getattr(proto_idx, "manifest", None) or {}).get("files", {})
    digests: Dict[str, str] = {}
    for rel, meta in files_meta.items():
        digest = meta.get("sha256") if isinstance(meta, dict) else None
        filepath = paths.canonicalize(rel)
        if digest and filepath in files:
            digests[filepath] = digest
    return digests


def _own_built_files(proto_idx: Any, files: Set[str], paths: PathResolver) -> Set[str]:
    """Return the files a protocol index's build read, by their real paths.

    Every file the manifest's own ``files`` map lists, in the form its include
    edges are loaded under, plus every file its stored model holds rows for. The
    manifest's ``foreign_files`` are left out.

    Args:
        proto_idx: A loaded protocol index, with its ``index_dir`` and
            ``manifest``.
        files: The files its stored model holds rows for, by their real paths.
        paths: What reads a stored name as the file's real path.

    Returns:
        The files' real paths.
    """
    files_meta = (getattr(proto_idx, "manifest", None) or {}).get("files", {})
    return {paths.canonicalize(rel) for rel in files_meta} | files


def populate_from_offline_index(
    workspace_context: Any,
    indexer: Any,
    analysis_pipeline: Any = None,
    *,
    requirement_graph: Any,
) -> Optional[Any]:
    """Populate indexer from offline index artifacts.

    Mutates *indexer* in place (symbol table, include graph, exports,
    requirement graph). Returns the merged SemanticModel if one was
    loaded, or None. Whether the stored indexes may be used at all is the
    caller's decision, made before this call: the requirement graph it
    installs is *requirement_graph*, every protocol's stored graph merged
    (``merge_stored_requirement_graphs``), never one protocol's stored graph.

    Args:
        workspace_context: Object with a ``protocol_indexes`` mapping.
        indexer: Workspace indexer to populate in place.
        analysis_pipeline: Optional pipeline for marking cached files analyzed.
        requirement_graph: The requirement graph the indexer takes, by one
            ``replace_requirement_graph``.

    Returns:
        Merged SemanticModel if any protocol index carried one, else None.
    """
    from ivy_lsp.core.indexer.workspace_indexer import FileIndexStatus
    from ivy_lsp.core.parsing.symbols import IvySymbol

    protocol_indexes = getattr(workspace_context, "protocol_indexes", None)
    if not protocol_indexes:
        return None

    prepop_start = time.time()
    total_files = 0
    total_symbols = 0
    total_edges = 0

    frozen_indexes = dict(protocol_indexes)
    # A stored name is read as the file's real path, by which every event names
    # the file, whether the protocol's folder or the file itself is a link.
    paths_of = {
        proto_name: PathResolver(os.path.dirname(proto_idx.index_dir))
        for proto_name, proto_idx in frozen_indexes.items()
    }
    # A file and a link to it are two names of one file: one set of rows.
    read_files: Set[str] = set()

    for proto_name, proto_idx in frozen_indexes.items():
        paths = paths_of[proto_name]

        for rel_path, sym_dicts in proto_idx.symbols.items():
            abs_path = paths.canonicalize(rel_path)
            if abs_path in read_files:
                continue
            read_files.add(abs_path)
            for sd in sym_dicts:
                try:
                    sym = IvySymbol.from_dict(sd)
                    sym.set_file(abs_path)
                    indexer._symbol_table.add_symbol(sym)
                    total_symbols += 1
                except Exception:
                    logger.debug(
                        "Skipping corrupt symbol in %s/%s",
                        proto_name,
                        rel_path,
                        exc_info=True,
                    )
            total_files += 1

            with indexer._progress_lock:
                indexer._deep_index_progress.file_statuses[abs_path] = FileIndexStatus(
                    filepath=abs_path,
                    shallow_indexed=True,
                    last_indexed_at=time.time(),
                )

        # A stored path into another protocol or the standard library starts
        # with "..", from the real folder: its real path is the key that
        # protocol's own rows and edges are loaded under.
        edges = proto_idx.includes.to_edges()
        for from_rel, to_rels in edges.items():
            abs_from = paths.canonicalize(from_rel)
            for to_rel in to_rels:
                abs_to = paths.canonicalize(to_rel)
                indexer._include_graph.add_edge(abs_from, abs_to)
                total_edges += 1

        for rel_path, export_info in proto_idx.exports.items():
            abs_path = paths.canonicalize(rel_path)
            patched = type(export_info)(
                file=abs_path,
                exports=list(export_info.exports),
                imports=list(export_info.imports),
                export_lines=dict(export_info.export_lines),
                import_lines=dict(export_info.import_lines),
            )
            with indexer._exports_lock:
                indexer._file_export_imports[abs_path] = patched

    indexer.replace_requirement_graph(requirement_graph)

    semantic_model: Any = None
    loaded_model_protocols = 0
    # Each stored model is built from its own protocol's files only, so the
    # files its build read are analysed once it merged; a protocol whose
    # model failed to merge adds none.
    analysed_files: Set[str] = set()
    for proto_name, proto_idx in frozen_indexes.items():
        if proto_idx.semantic_model is not None:
            if semantic_model is None:
                from ivy_lsp.core.semantic.model import SemanticModel

                semantic_model = SemanticModel()
                logger.info("Lazy-initialized SemanticModel for offline cache merge")
            try:
                placed = proto_idx.semantic_model.placed_in(
                    os.path.dirname(proto_idx.index_dir)
                )
                paths = paths_of[proto_name]
                built_files = _own_built_files(proto_idx, placed.files, paths)
                semantic_model.merge_from(placed)
                semantic_model.note_stored_rows(
                    _stored_row_digests(proto_idx, placed.files, paths)
                )
                loaded_model_protocols += 1
                analysed_files |= built_files
            except Exception:
                logger.debug(
                    "Skipping incompatible semantic model for %s",
                    proto_name,
                    exc_info=True,
                )

    if loaded_model_protocols > 0:
        slog.info(
            "Loaded cached semantic model from %d protocol(s)",
            loaded_model_protocols,
            extra={
                "event": LogEvent(
                    LogCategory.MILESTONE,
                    "offline_semantic_model",
                    {"protocols_loaded": loaded_model_protocols},
                )
            },
        )
        if analysis_pipeline is not None:
            analysis_pipeline.mark_files_analyzed(analysed_files)
            slog.info(
                "Pre-populated T1/T2 tracking sets with %d cached files",
                len(analysed_files),
                extra={
                    "event": LogEvent(
                        LogCategory.MILESTONE,
                        "tracking_sets_prepopulated",
                        {"cached_files": len(analysed_files)},
                    )
                },
            )

    slog.info(
        "Pre-populated from offline index: %d files, %d symbols, %d include edges",
        total_files,
        total_symbols,
        total_edges,
        extra={
            "event": LogEvent(
                LogCategory.MILESTONE,
                "offline_index_prepopulate",
                {
                    "files": total_files,
                    "symbols": total_symbols,
                    "include_edges": total_edges,
                },
            )
        },
    )

    indexer._wire_requirement_graph()
    indexer._load_requirement_manifests()
    indexer._wire_coverage_edges()
    indexer._compute_test_scopes()
    indexer._last_index_duration = time.time() - prepop_start
    indexer._last_index_time = time.time()

    indexer._start_deep_index()

    return semantic_model if loaded_model_protocols > 0 else None
