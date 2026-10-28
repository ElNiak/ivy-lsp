"""Typed protocols for server interface contracts."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any, Optional, Protocol, runtime_checkable

if TYPE_CHECKING:
    from ivy_lsp.core.adapters.protocols import IParserAdapter
    from ivy_lsp.core.compilation.compiler_manager import CompilerManager
    from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
    from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
    from ivy_lsp.core.semantic.model import SemanticModel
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

    def start_tier1_sweep(self) -> None:
        """Start the Tier 1 sweep of the covered files on a worker of its own."""
        ...

    _client_supports_work_done_progress: bool
    state_tracker: ServerStateTracker
    workspace: Any
    work_done_progress: Any
    protocol: Any
