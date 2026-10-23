"""An MCP result shows a source line 1-based; 0 means the producer has none.

The engine stores lines 0-based (Language Server positions), so every MCP tool
that passes one through converts it at the boundary. These tests pin the one
conversion the tools share.
"""

import pytest

from ivy_lsp.mcp.tools._helpers import one_based_line

pytestmark = pytest.mark.unit


def test_an_engine_line_is_shown_one_based():
    assert one_based_line(0) == 1
    assert one_based_line(41) == 42


def test_no_location_is_shown_as_zero():
    """``None`` is a producer's "no location"; 0 is never a real 1-based line."""
    assert one_based_line(None) == 0


def test_pre_extracted_includes_carry_no_line_rather_than_line_zero():
    """Includes handed over by name have no location; 0 would be the first line."""
    from ivy_lsp.core.analysis.pattern_library import detect_include_chain

    (chain,) = detect_include_chain("#lang ivy1.7\n", "f.ivy", ["quic_types"])

    assert chain.line is None
    assert chain.details["includes"] == [{"name": "quic_types", "line": None}]
