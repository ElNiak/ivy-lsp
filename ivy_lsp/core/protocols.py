"""Typed protocols for server interface contracts."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any, Callable, Optional, Protocol, runtime_checkable

if TYPE_CHECKING:
    from ivy_lsp.core.adapters.protocols import IParserAdapter
    from ivy_lsp.core.compilation.compiler_manager import CompilerManager
    from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
    from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
    from ivy_lsp.core.semantic.model import SemanticModel
    from ivy_lsp.core.workspace.context import WorkspaceContext
    from ivy_lsp.lsp.ui.status import ServerStateTracker


@runtime_checkable
class IvyServerProtocol(Protocol):
    """Minimal server interface expected by feature handlers.

    Describes the public attributes and methods of IvyLanguageServer that
    are accessed by LSP feature handlers (commands, monitoring, visualization, etc.).
    """

    @property
    def indexer(self) -> Optional[WorkspaceIndexer]:
        """Return the workspace indexer, if initialized."""
        ...

    @property
    def full_mode(self) -> bool:
        """Return whether full (Ivy-backed) mode is active."""
        ...

    @property
    def initializing(self) -> bool:
        """Return whether the server is still initializing."""
        ...

    @property
    def semantic_model(self) -> Optional[SemanticModel]:
        """Return the semantic model, if available."""
        ...

    @property
    def analysis_pipeline(self) -> Optional[AnalysisPipeline]:
        """Return the analysis pipeline, if available."""
        ...

    @property
    def compiler_manager(self) -> Optional[CompilerManager]:
        """Return the compiler manager, if available."""
        ...

    @property
    def parser(self) -> Optional[IParserAdapter]:
        """Return the parser adapter, if available."""
        ...

    @property
    def bulk_analysis_cancel(self) -> threading.Event:
        """Return the cancellation event for bulk analysis."""
        ...

    @property
    def shutdown_event(self) -> threading.Event:
        """Return the event set at the shutdown request.

        It is also set when the server's loop ends while a background worker or a
        recompile runs, and when a write to the client fails.
        """
        ...

    @property
    def parser_ready_event(self) -> threading.Event:
        """Return the event set once set-up has made the parser, or has ended."""
        ...

    @property
    def workspace_context(self) -> Optional[WorkspaceContext]:
        """Return the workspace context, if set-up has made it."""
        ...

    @property
    def workspace_root(self) -> str:
        """Return the absolute workspace root, or "" when there is none yet."""
        ...

    @property
    def exclude_paths(self) -> tuple[str, ...]:
        """Return the workspace-relative folders the project excludes."""
        ...

    @property
    def code_lens_enabled(self) -> bool:
        """Return whether code lenses are shown."""
        ...

    @property
    def rfc_coverage_enabled(self) -> bool:
        """Return whether code lenses show RFC coverage."""
        ...

    def start_tier1_sweep(self) -> None:
        """Start the Tier 1 sweep of the covered files on a worker of its own."""
        ...

    @property
    def client_supports_work_done_progress(self) -> bool:
        """Return whether the client declared work-done progress support."""
        ...

    def make_progress_callback(
        self,
        title: str,
        begin_msg: str,
        end_msg: str,
        throttle_seconds: float = ...,
    ) -> Callable[[int, int, Optional[str]], None]:
        """Create a callback that reports a run as work-done progress.

        Args:
            title: The progress bar's title.
            begin_msg: The first message, with a ``{total}`` placeholder.
            end_msg: The last message, with a ``{total}`` placeholder.
            throttle_seconds: The least time between two reports (0: no limit).

        Returns:
            A callable ``(completed, total, current_file) -> None``.
        """
        ...

    @property
    def incremental_stats(self) -> Optional[dict]:
        """Return what the bulk pass reused of a stored index that was not fresh."""
        ...

    last_active_uri: Optional[str]
    sidecar_compiler_manager: Optional[CompilerManager]
    state_tracker: ServerStateTracker
    workspace: Any
    work_done_progress: Any
    protocol: Any
