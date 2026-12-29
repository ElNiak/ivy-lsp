"""An analysis pipeline over an empty model whose adapters do nothing."""

from __future__ import annotations

from ivy_lsp.core.adapters.null_adapter import (
    NullAstEnrichmentAdapter,
    NullCompilerAdapter,
)
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
from ivy_lsp.core.semantic.model import SemanticModel
from tests.helpers.null_parser import NullParserAdapter


def null_pipeline(manager=None, notify=None) -> AnalysisPipeline:
    """An analysis pipeline over an empty model, no adapter of it doing any work.

    Args:
        manager: The compiler manager; None runs no Tier 3.
        notify: What the pipeline's notifications are sent to; None sends none.

    Returns:
        The pipeline.
    """
    return AnalysisPipeline(
        model=SemanticModel(),
        parser_adapter=NullParserAdapter(),
        enrichment_adapter=NullAstEnrichmentAdapter(),
        compiler_adapter=NullCompilerAdapter(),
        compiler_manager=manager,
        notification_callback=notify,
    )
