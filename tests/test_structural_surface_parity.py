"""The LSP and MCP structural surfaces must agree on one file.

The MCP aggregation omitted ``check_duplicate_tags`` and
``check_commented_out_requires``, both of which the LSP path ran. So
``ivy_diagnostics(mode="structural")`` returned a smaller code set than the
editor did for identical source, and a caller reading the MCP result as the
file's structural verdict saw a cleaner file than it was.

This is a fence, not a unit test: it compares the two aggregation entry points
directly, so a check added to one surface and not the other fails here rather
than surfacing as a discrepancy someone notices months later.
"""

import sys
from pathlib import Path

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))

from ivy_lsp.lsp.diagnostics.compute import (  # noqa: E402
    check_structural_issues as lsp_check,
)
from ivy_lsp.mcp.context import _check_structural_issues as mcp_check  # noqa: E402

# A commented-out require reaches only one of the two omitted checks; the
# unguarded write reaches the core set, so the file exercises both paths.
SOURCE = "#lang ivy1.7\naction a = {\n    # require x > 0\n    y := 1\n}\n"


def _both() -> tuple[set, set]:
    return (
        {d.code for d in lsp_check(SOURCE, "f.ivy")},
        # None: the caller skips the include check, as the LSP does with no indexer.
        {d.get("code") for d in mcp_check(SOURCE, "f.ivy", None)},
    )


def test_code_sets_match():
    lsp_codes, mcp_codes = _both()
    assert lsp_codes == mcp_codes, (
        f"LSP only: {sorted(lsp_codes - mcp_codes)}; "
        f"MCP only: {sorted(mcp_codes - lsp_codes)}"
    )


def test_the_previously_missing_check_reaches_mcp():
    """``check_commented_out_requires`` was one of the two omitted checks."""
    _, mcp_codes = _both()
    assert "ivy.require.commentedOut" in mcp_codes
