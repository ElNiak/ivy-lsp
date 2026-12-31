"""Mixin providing server initialization and setup pipeline.

Methods on this mixin operate on ``self`` attributes from
:class:`~ivy_lsp.lsp.server.IvyLanguageServer` via Python's MRO.
"""

import logging
import os
import sys
import threading
import time
from typing import TYPE_CHECKING, Optional, Tuple

from lsprotocol import types as lsp

from ivy_lsp.core.environment import record_ivy_install
from ivy_lsp.core.workspace.active_workspace import (
    selection_at_start,
    selection_summary,
)
from ivy_lsp.infra.config import get_config
from ivy_lsp.infra.observability import (
    LogCategory,
    LogEvent,
    StructuredLogAdapter,
    get_logger,
    timed_phase,
)
from ivy_lsp.infra.observability.session import pinned_session_id
from ivy_lsp.infra.utils import path_as_written
from ivy_lsp.lsp.lsp_log_handler import LspLogHandler

if TYPE_CHECKING:
    from pygls.lsp.server import LanguageServer as _LS

    from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
    from ivy_lsp.core.indexer.include_resolver import IncludeResolver
    from ivy_lsp.lsp._protocols import IvyServerHost

    class _SetupBase(IvyServerHost, _LS):  # type: ignore[misc]
        ...

else:
    _SetupBase = object

logger = get_logger(__name__)
slog = StructuredLogAdapter(logger, {})


class ServerSetupMixin(_SetupBase):
    """Server initialization and setup pipeline for IvyLanguageServer."""

    def _install_lsp_log_handler(self) -> None:
        """Add LSP notification handler and demote stderr to WARNING-only."""
        root = logging.getLogger()
        handler = LspLogHandler(self)  # type: ignore[arg-type]
        handler.setFormatter(logging.Formatter("%(message)s"))
        root.addHandler(handler)
        # Raise stderr handler level to WARNING so critical errors remain
        # visible in raw output, but normal logs go through LSP only.
        for h in root.handlers[:]:
            if isinstance(h, logging.StreamHandler) and h.stream is sys.stderr:
                h.setLevel(logging.WARNING)

    def _setup_indexer(self):
        """Create and populate the workspace indexer.

        Thin orchestrator that delegates to focused helpers:
        1. _configure_activity_logging --- env-based log level
        2. WorkspaceContext.detect_only --- fast workspace config (no indexes)
        3. _create_resolver --- include resolver + staging
        4. _create_parser --- z3 detection + parser creation
        5. ★ _parser_ready_event.set() --- documentSymbol unblocked (on happy path;
           on_initialized's finally block is the fallback for error paths)
        6. Background thread: load_indexes() --- offline index (best-effort)
        7. _create_indexer --- indexer construction + workspace scan
        8. _setup_analysis_pipeline --- semantic model + adapters + pipeline
        """
        with timed_phase(
            logger,
            category=LogCategory.MILESTONE,
            phase="setup",
            name="configure_activity_logging",
            channel="lsp",
        ):
            self._configure_activity_logging()

        ws_folders = self.workspace.folders
        if ws_folders:
            ws_root = path_as_written(list(ws_folders.values())[0].uri)
        else:
            ws_root = os.getcwd()

        # Detect workspace config (fast — no offline index loading)
        try:
            from ivy_lsp.core.workspace.context import WorkspaceContext

            self._workspace_context = WorkspaceContext.detect_only(ws_root)
        except Exception:
            logger.warning(
                "WorkspaceContext detection failed; proceeding with fallback",
                exc_info=True,
            )
            from ivy_lsp.core.workspace.context import WorkspaceContext
            from ivy_lsp.core.workspace.detection import WorkspaceConfig

            self._workspace_context = WorkspaceContext(
                workspace_root=ws_root,
                project_type="fallback",
                workspace_config=WorkspaceConfig(
                    workspace_root=ws_root,
                    detected_by="fallback",
                ),
            )

        # This session's own selection, else the starting workspace; the
        # session is the one this process pinned at its start.
        try:
            if hasattr(self._workspace_context, "load_active_workspace"):
                session_id = pinned_session_id()
                self._workspace_context.load_active_workspace(session_id)
                logger.info(
                    "%s",
                    selection_at_start(
                        self._workspace_context.active_workspace, session_id
                    ),
                )
        except Exception:
            logger.warning(
                "load_active_workspace failed; proceeding with cleared state",
                exc_info=True,
            )

        with timed_phase(
            logger,
            category=LogCategory.MILESTONE,
            phase="setup",
            name="create_resolver",
            channel="lsp",
        ):
            resolver, ws_root = self._create_resolver(ws_root)
        # Which Ivy this process imported, against the detected root (never
        # raises; warns on mismatch). Before the early return, so a failed
        # resolver still leaves a record.
        record_ivy_install("lsp", workspace_root=ws_root)
        if resolver is None:
            return

        # Before the offline-index thread, the parser and the indexer: every
        # start-up pass asks the resolver which files are the workspace's.
        self._apply_restored_workspace(resolver)

        with timed_phase(
            logger,
            category=LogCategory.MILESTONE,
            phase="setup",
            name="create_parser",
            channel="lsp",
        ):
            self._create_parser(resolver)

        # Tier diagnostic: probe parsing tier availability at startup
        try:
            from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor

            tier_info = TieredExtractor().probe_tiers()
            best = tier_info.get("best_available", 0)
            if best == 1:
                logger.info("Parsing tier: 1 (ast/parser) — full accuracy")
            elif best == 2:
                logger.warning(
                    "Parsing tier: 2 (lexer) — Tier 1 unavailable: %s",
                    tier_info.get("tier_1_error", "unknown"),
                )
            else:
                logger.warning("Parsing tier: 3 (regex) — Tier 1/2 unavailable")
        except Exception:
            logger.warning("Tier probe failed", exc_info=True)

        # Signal parser readiness — documentSymbol can start serving symbols.
        self._parser_ready_event.set()

        # Kick off offline index loading in a background thread.
        # If it finishes before _create_indexer checks has_index(),
        # the fast prepopulation path is used; otherwise live scan runs.
        self._index_loader = threading.Thread(
            target=self._load_offline_indexes_background,
            name="ivy-offline-index",
            daemon=True,
        )
        self._index_loader.start()

        with timed_phase(
            logger,
            category=LogCategory.MILESTONE,
            phase="setup",
            name="create_indexer",
            channel="lsp",
            payload={"workspace_root": ws_root},
        ):
            if not self._create_indexer(ws_root, resolver):
                return

        with timed_phase(
            logger,
            category=LogCategory.MILESTONE,
            phase="setup",
            name="setup_analysis_pipeline",
            channel="lsp",
        ):
            self._setup_analysis_pipeline()

    def _apply_restored_workspace(self, resolver: "IncludeResolver") -> None:
        """Give *resolver* the workspace selection this server restored.

        The start-up passes take their file lists from the resolver's filtered
        discovery, so a selection that stays in the workspace context alone
        narrows nothing. The selection is read from the context, wherever it
        was restored from. One that matches no file is applied all the same:
        the passes then cover nothing, and a warning says why.

        The step is a start-up phase whose end row names the selection
        (ivy-lsp-performance 04, R4's G16).

        Args:
            resolver: The include resolver the indexer will be built on.
        """
        context = getattr(self, "_workspace_context", None)
        with timed_phase(
            logger,
            category=LogCategory.MILESTONE,
            phase="setup",
            name="apply_restored_workspace",
            channel="lsp",
        ) as phase:
            phase.fields["active_workspace"] = selection_summary(
                getattr(context, "active_workspace", None)
            )
            if context is None:
                return
            selection = context.active_workspace
            if not selection.is_set():
                return
            resolver.set_active_workspace(selection.active_layers)
            selected = len(resolver.find_all_ivy_files(filter_active=True))
            total = len(resolver.find_all_ivy_files())
            layers = sorted(selection.active_layers)
            if selected == 0:
                logger.warning(
                    "Active workspace %s (layers %s) matches no .ivy file under %s; "
                    "the start-up passes cover nothing until the selection is changed",
                    selection.active_group,
                    layers,
                    context.workspace_root,
                )
                return
            slog.info(
                "Active workspace at start: %s (layers %s), %d of %d workspace files",
                selection.active_group,
                layers,
                selected,
                total,
                extra={
                    "event": LogEvent(
                        LogCategory.MILESTONE,
                        "active_workspace",
                        {
                            "group": selection.active_group,
                            "layers": layers,
                            "files": selected,
                            "workspace_files": total,
                        },
                    )
                },
            )

    def _load_offline_indexes_background(self) -> None:
        """Load offline protocol indexes in a background thread."""
        try:
            ws_ctx = getattr(self, "_workspace_context", None)
            if ws_ctx is None:
                return
            ws_ctx.load_indexes()
            if ws_ctx.has_index():
                protocols = ws_ctx.list_protocols()
                slog.info(
                    "Loaded offline index for %d protocol(s): %s",
                    len(protocols),
                    ", ".join(protocols),
                    extra={
                        "event": LogEvent(
                            LogCategory.MILESTONE,
                            "offline_index",
                            {"protocols": protocols},
                        )
                    },
                )
            else:
                slog.info(
                    "No offline index found; using live indexing",
                    extra={"event": LogEvent(LogCategory.DIAGNOSTIC, "offline_index")},
                )
        except Exception:
            logger.warning(
                "Background offline index loading failed",
                exc_info=True,
            )

    def _configure_activity_logging(self) -> None:
        """Configure ivy_lsp log level from IVY_LSP_ACTIVITY_LEVEL env var."""
        activity_level = get_config().activity_level
        if activity_level == "file":
            logging.getLogger("ivy_lsp").setLevel(logging.DEBUG)
        elif activity_level == "phase":
            logging.getLogger("ivy_lsp").setLevel(logging.INFO)

    def _create_resolver(
        self,
        ws_root: str,
    ) -> Tuple[Optional["IncludeResolver"], str]:
        """Create include resolver with workspace detection and staging.

        Performs workspace auto-detection, reads include/exclude paths from
        environment, constructs the IncludeResolver, and creates a flat
        staging directory for cross-directory includes.

        Returns:
            (resolver, refined_ws_root) on success, (None, ws_root) on failure.
        """
        from ivy_lsp.core.indexer.include_resolver import IncludeResolver
        from ivy_lsp.core.workspace.detection import detect_ivy_workspace

        ws_config = detect_ivy_workspace(start_dir=ws_root)
        ws_root = ws_config.workspace_root
        slog.info(
            "Workspace detection: root=%s, detected_by=%s, type=%s",
            ws_root,
            ws_config.detected_by,
            ws_config.project_type,
            extra={
                "event": LogEvent(
                    LogCategory.DIAGNOSTIC,
                    "workspace_detection",
                    {
                        "root": ws_root,
                        "detected_by": ws_config.detected_by,
                        "project_type": ws_config.project_type,
                    },
                )
            },
        )

        # Workspace marker (.ivyworkspace) takes precedence over env vars;
        # fall back to env-based config only when detection returned nothing.
        include_paths = ws_config.include_paths
        exclude_paths = ws_config.exclude_paths
        if not include_paths:
            include_paths = get_config().include_paths
        if not exclude_paths:
            exclude_paths = get_config().exclude_paths
        if include_paths:
            slog.info(
                "Include paths: %s",
                include_paths,
                extra={
                    "event": LogEvent(
                        LogCategory.DIAGNOSTIC,
                        "startup",
                        {"include_paths": include_paths},
                    )
                },
            )
        if exclude_paths:
            slog.info(
                "Exclude paths: %s",
                exclude_paths,
                extra={
                    "event": LogEvent(
                        LogCategory.DIAGNOSTIC,
                        "startup",
                        {"exclude_paths": exclude_paths},
                    )
                },
            )

        _stdlib_path = None
        if ws_config.standard_library:
            _stdlib_path = os.path.join(ws_root, ws_config.standard_library)

        try:
            resolver = IncludeResolver(
                ws_root,
                ivy_include_path=_stdlib_path,
                exclude_paths=exclude_paths,
                include_paths=include_paths,
                workspace_layers=ws_config.workspace_layers,
            )
        except Exception:
            logger.exception("IncludeResolver construction failed")
            self.window_show_message(
                lsp.ShowMessageParams(
                    type=lsp.MessageType.Warning,
                    message="Ivy include resolver failed to initialize. "
                    "Features depending on cross-file resolution will not work.",
                )
            )
            return None, ws_root

        # Create flat staging directory (mirrors ivyc's include/1.7/ model)
        try:
            staging_dir = resolver.create_staging_directory()
            slog.info(
                "Created staging directory: %s",
                staging_dir,
                extra={
                    "event": LogEvent(
                        LogCategory.DIAGNOSTIC,
                        "staging",
                        {"staging_dir": staging_dir},
                    )
                },
            )
            # Activate per-layer staging if workspace layers are configured
            if ws_config.workspace_layers:
                resolver.build_layered_staging()
                slog.info(
                    "Built layered staging for %d layers",
                    len(ws_config.workspace_layers),
                )
        except Exception:
            logger.exception("Failed to create staging, falling back to direct scan")
            self.window_show_message(
                lsp.ShowMessageParams(
                    type=lsp.MessageType.Warning,
                    message="Ivy staging directory creation failed. "
                    "Verify/compile may not resolve cross-directory includes.",
                )
            )

        return resolver, ws_root

    def _create_parser(self, resolver: "IncludeResolver") -> None:
        """Create the Ivy parser.  Z3 is mandatory.

        Sets self._parser and self._full_mode.
        Raises RuntimeError if Z3 / ivy.ivy_parser is not importable.
        """
        try:
            # Verify the full Z3-dependent import chain is available.
            # ivy.ivy_parser -> ivy_actions -> ivy_module -> ivy_solver -> z3_shim
            import ivy.ivy_parser  # noqa: F401

            from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

            self._parser = IvyParserWrapper(
                resolve_callback=resolver.resolve,
                stdlib_resolve_callback=resolver.resolve_stdlib,
            )
            self._full_mode = True
            slog.info(
                "Full parser available (z3 found)",
                extra={"event": LogEvent(LogCategory.MILESTONE, "startup")},
            )
        except Exception as e:
            slog.error(
                "Z3 is required but ivy.ivy_parser could not be imported: %s",
                e,
                extra={
                    "event": LogEvent(
                        LogCategory.DIAGNOSTIC,
                        "startup",
                        {"reason": str(e)},
                    )
                },
            )
            raise RuntimeError(
                f"Z3 is required but not available: {e}. "
                "Install via 'pip install z3-solver'."
            ) from e

    def _create_indexer(self, ws_root: str, resolver: "IncludeResolver") -> bool:
        """Create the workspace indexer and run initial indexing.

        If an offline ``.ivy-index/`` exists (loaded via ``WorkspaceContext``),
        the fast-scan phase is replaced by pre-populating the indexer from
        the cached artifacts.  Post-indexing wiring and background deep
        parse still run as normal.

        Returns True on success, False if the indexer could not be created.
        """
        from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer

        progress_cb = self.make_progress_callback(
            "Ivy Deep Index",
            "Parsing {total} test files...",
            "Indexed {total} test files",
        )
        settings = get_config()
        try:
            self._indexer = WorkspaceIndexer(
                ws_root,
                self._parser,
                resolver,
                persistent_cache=settings.persistent_cache,
                cache_dir=settings.cache_dir,
                progress_callback=progress_cb,
                done_callback=self._start_bulk_analysis,
            )
        except Exception:
            logger.exception("WorkspaceIndexer construction failed")
            self.window_show_message(
                lsp.ShowMessageParams(
                    type=lsp.MessageType.Warning,
                    message="Ivy workspace indexer failed to initialize. "
                    "Code intelligence features will not be available.",
                )
            )
            return False
        self.state_tracker.set_indexing()
        try:
            index_start = time.time()

            ws_ctx = getattr(self, "_workspace_context", None)
            stored_graph = self._stored_start_graph(ws_ctx, ws_root)
            if stored_graph is not None:
                self._prepopulate_from_offline_index(ws_ctx, stored_graph)
            else:
                self._indexer.index_workspace()

            index_duration = time.time() - index_start
            self.state_tracker.set_indexed(index_duration)
            # Files the scan (or the offline pre-population) marked shallow-
            # indexed. Not the file cache's length: that is an LRU capped at
            # 500 entries, which made every 646-file workspace read "Indexed
            # 500 of 646" (Statusline Repair map, ticket 21).
            n_files = sum(
                1
                for status in self._indexer.get_deep_index_progress()[
                    "file_statuses"
                ].values()
                if status.shallow_indexed
            )
            n_symbols = sum(1 for _ in self._indexer.lookup_all_symbols())
            # Report coverage, not just volume: "Indexed N files" reads as
            # complete even when the workspace holds many more.  The resolver
            # already knows the discoverable set (a dict-keys read once layered
            # staging is built), so the shortfall costs nothing to surface.
            # The set counted is the one the scan covers: every file with no
            # workspace active, otherwise the active workspace's own files and
            # what its entry points include.
            n_discovered = n_files
            _resolver = getattr(self._indexer, "resolver", None)
            if _resolver is not None:
                try:
                    n_discovered = max(n_files, len(self._indexer.covered_files()))
                except Exception:
                    logger.warning("Could not count discoverable files", exc_info=True)
            slog.info(
                "Indexed %d of %d files, %d symbols",
                n_files,
                n_discovered,
                n_symbols,
                extra={
                    "event": LogEvent(
                        LogCategory.MILESTONE,
                        "indexing",
                        {
                            "files": n_files,
                            "discovered": n_discovered,
                            "symbols": n_symbols,
                            "duration_s": round(index_duration, 3),
                        },
                    )
                },
            )
            if n_discovered > n_files:
                # Discovered files that neither the scan nor the offline
                # pre-population marked shallow-indexed: an unreadable file
                # (the scan warns about each one), or one outside every
                # offline index. Reported without claiming which. Until
                # ticket 21 this fired on every start, because n_files read
                # the 500-entry file cache.
                logger.info(
                    "Indexed file count (%d) is below the %d discoverable "
                    ".ivy files (%d unaccounted for)",
                    n_files,
                    n_discovered,
                    n_discovered - n_files,
                )
            # Explicit notification bypasses the log-handler rate limiter
            # so clients always see this milestone in the Output channel.
            self.window_log_message(
                lsp.LogMessageParams(
                    type=lsp.MessageType.Info,
                    message=(
                        f"Indexed {n_files} of {n_discovered} files, "
                        f"{n_symbols} symbols"
                    ),
                )
            )
            self._send_model_ready_notification()
        except Exception as exc:
            self.state_tracker.set_index_error(str(exc))
            logger.exception("Workspace indexing failed")
            self.window_show_message(
                lsp.ShowMessageParams(
                    type=lsp.MessageType.Warning,
                    message="Ivy workspace indexing failed. "
                    "Completion, go-to-definition, and other features may not work.",
                )
            )
        return True

    # ------------------------------------------------------------------
    # Offline index pre-population
    # ------------------------------------------------------------------

    def _stored_start_graph(self, ws_ctx, ws_root: str):
        """Return the stored start's requirement graph, or None to scan instead.

        The stored start is taken only once the background load of the stored
        indexes has returned, and only when every protocol's stored graph
        merges by the rule the stdio route reads them by. Nothing is filled
        before this decision, so a start that cannot be taken whole leaves the
        indexer as the workspace scan finds it. Each start that scans says why.

        Args:
            ws_ctx: The workspace context, or None.
            ws_root: The workspace root the merged graph is rooted at.

        Returns:
            Every protocol's stored graph merged, or None.
        """
        from ivy_lsp.core.parsing.tiered_extractor import tier1_available
        from ivy_lsp.core.workspace.context import NO_STORED_INDEX
        from ivy_lsp.mcp.model_builder import merge_stored_requirement_graphs

        if ws_ctx is not None and not ws_ctx.indexes_loaded():
            reason = "the stored indexes are still loading"
        elif ws_ctx is None:
            reason = NO_STORED_INDEX
        else:
            try:
                merge = merge_stored_requirement_graphs(
                    ws_ctx.protocol_indexes, ws_root, tier1_available
                )
            except Exception as exc:
                # The scan needs nothing of what is stored.
                logger.warning(
                    "The stored requirement graphs could not be merged", exc_info=True
                )
                reason = f"their merge failed: {type(exc).__name__}: {exc}"
            else:
                if merge.graph is not None:
                    return merge.graph
                reason = NO_STORED_INDEX
                if merge.skipped:
                    reason = "a protocol's stored graph cannot be used: " + ", ".join(
                        merge.skipped
                    )
        logger.info("Stored start not taken (%s): scanning the workspace", reason)
        return None

    def _prepopulate_from_offline_index(self, ws_ctx, requirement_graph) -> None:
        """Replace the fast-scan phase with pre-built index data."""
        from ivy_lsp.lsp.offline_index_loader import populate_from_offline_index

        model = populate_from_offline_index(
            workspace_context=ws_ctx,
            indexer=self._indexer,
            analysis_pipeline=getattr(self, "_analysis_pipeline", None),
            requirement_graph=requirement_graph,
        )
        self._semantic_model_from_cache = model is not None
        if model is not None:
            self._semantic_model = model

    def _setup_analysis_pipeline(self) -> None:
        """Set up semantic model, adapters, compiler manager, and analysis pipeline.

        Then start the Tier 1 sweep of the covered files beside the deep index
        (:meth:`start_tier1_sweep`), which needs the pipeline.
        """
        try:
            from ivy_lsp.core.adapters.null_adapter import (
                NullAstEnrichmentAdapter,
                NullCompilerAdapter,
            )
            from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
            from ivy_lsp.core.semantic.model import SemanticModel

            if self._semantic_model is None:
                self._semantic_model = SemanticModel()

            if self._full_mode:
                try:
                    from ivy_lsp.core.adapters.ast_enrichment_adapter import (
                        AstEnrichmentAdapter,
                    )
                    from ivy_lsp.core.adapters.compiler_adapter import CompilerAdapter

                    enrichment = AstEnrichmentAdapter()

                    # Create CompilerManager for subprocess-based compilation
                    compiler_staging_dir = None
                    try:
                        from ivy_lsp.core.compilation.compiler_manager import (
                            CompilerManager,
                        )

                        # Re-read staging dir from the resolver (not the
                        # local var from create_staging_directory) because
                        # CompilerManager needs the persistent path.
                        if self._indexer:
                            compiler_staging_dir = getattr(
                                self._indexer.resolver, "staging_dir", None
                            )
                        if compiler_staging_dir is None:
                            logger.warning(
                                "No staging directory available for CompilerManager. "
                                "Cross-directory includes will fail. "
                                "indexer=%s, has_resolver=%s",
                                self._indexer is not None,
                                (
                                    self._indexer.resolver is not None
                                    if self._indexer
                                    else False
                                ),
                            )
                        else:
                            logger.info(
                                "CompilerManager using staging dir: %s",
                                compiler_staging_dir,
                            )
                        _cfg = get_config()
                        self._compiler_manager = CompilerManager(
                            staging_dir=compiler_staging_dir,
                            timeout=_cfg.compile_timeout,
                            cache_ttl=_cfg.compile_cache_ttl,
                            max_concurrent=_cfg.compile_workers,
                            # Each compile's directory comes from the one
                            # staging lookup over this resolver's layers.
                            resolver=(
                                self._indexer.resolver if self._indexer else None
                            ),
                            queue_timeout=_cfg.compile_queue_timeout,
                        )
                        compiler = CompilerAdapter(self._compiler_manager)
                    except Exception:
                        logger.warning(
                            "CompilerManager unavailable; Tier 3 compilation is off "
                            "(Tiers 1 and 2 keep working)",
                            exc_info=True,
                        )
                        compiler = NullCompilerAdapter()
                        self.window_show_message(
                            lsp.ShowMessageParams(
                                type=lsp.MessageType.Warning,
                                message=(
                                    "Ivy CompilerManager unavailable; Tier 3 "
                                    "compilation is off. Parsing and type "
                                    "enrichment keep working."
                                ),
                            )
                        )
                except ImportError:
                    enrichment = NullAstEnrichmentAdapter()
                    compiler = NullCompilerAdapter()
                    logger.warning(
                        "Full-mode adapters unavailable; falling back to null "
                        "adapters. Tier 2/3 analysis will be inactive."
                    )
                    self.window_show_message(
                        lsp.ShowMessageParams(
                            type=lsp.MessageType.Warning,
                            message=(
                                "Ivy full-mode adapters unavailable (missing Z3 or "
                                "ivy). Type enrichment, compilation, and semantic "
                                "diagnostics are disabled."
                            ),
                        )
                    )
            else:
                enrichment = NullAstEnrichmentAdapter()
                compiler = NullCompilerAdapter()

            def _resolve_test_file(filepath: str, source: str) -> Optional[str]:
                """Return the test entry point T3 compiles for a saved file."""
                from ivy_lsp.lsp.commands_helpers import resolve_tester_target

                return resolve_tester_target(self, filepath, source)

            def _current_graph() -> "Optional[ScopedRequirementModel]":
                """Return the requirement graph the indexer holds now."""
                return getattr(self._indexer, "requirement_graph", None)

            assert self._parser is not None
            self._analysis_pipeline = AnalysisPipeline(
                self._semantic_model,
                self._parser,
                enrichment,
                compiler,
                compiler_manager=self._compiler_manager,
                test_file_resolver=_resolve_test_file,
                graph_provider=_current_graph,
                notification_callback=self._send_compilation_progress,
            )
            if self._indexer is not None:
                self._indexer.set_analysis_pipeline(self._analysis_pipeline)
            slog.info(
                "Semantic model and analysis pipeline initialized",
                extra={"event": LogEvent(LogCategory.MILESTONE, "semantic")},
            )
        except Exception:
            logger.exception("Semantic model setup failed")
            self.window_show_message(
                lsp.ShowMessageParams(
                    type=lsp.MessageType.Warning,
                    message=(
                        "Semantic analysis initialization failed. Hover enrichment, "
                        "RFC code lenses, and semantic diagnostics unavailable."
                    ),
                )
            )
        # Here, and never where the deep index starts: _create_indexer starts it
        # before this method builds the pipeline, and a sweep without one never
        # runs. Outside the try, so a sweep is never reported as a failed set-up.
        self.start_tier1_sweep()
