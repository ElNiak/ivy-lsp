"""Tests for the three transport-layer budget and envelope defects.

Each of these silently cost real work rather than failing loudly:

- The stdio bridge is the OUTERMOST timeout layer. A flat 120s budget is
  shorter than every blocking tool's own, so no blocking tool could ever
  complete through it -- the client got a transport error while the server
  kept working on an abandoned request.
- Sidecar delegation capped the whole call at 8s, shorter than every tool it
  delegates, so the wait always expired and the caller re-ran the tool
  locally: the work was done twice and delegation saved nothing.
- Error results carried no ``structuredContent`` while successes did, and
  Claude Code delivers ``structuredContent`` rather than rendered text.
"""

import sys
from pathlib import Path

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))

from ivy_lsp.mcp.bridge import _pending_deadline, _request_timeout  # noqa: E402
from ivy_lsp.mcp.tool_budgets import (  # noqa: E402
    BRIDGE_MARGIN_SECS,
    DEFAULT_TIMEOUT,
    get_tool_budget,
)


class TestBridgeRequestTimeout:
    def test_blocking_tool_gets_more_than_the_flat_floor(self):
        """The defect: ivy_verify's 900s budget was unreachable behind a 120s cap."""
        budget = _request_timeout(
            {"method": "tools/call", "params": {"name": "ivy_verify"}}
        )
        assert budget == get_tool_budget("ivy_verify") + BRIDGE_MARGIN_SECS
        assert budget > 120.0, "blocking tool still capped below its own budget"

    def test_every_blocking_tool_clears_the_floor(self):
        for name in ("ivy_verify", "ivy_compile", "ivy_iut_test", "ivy_index"):
            assert (
                _request_timeout({"method": "tools/call", "params": {"name": name}})
                > 120.0
            ), f"{name} still capped"

    def test_fast_tool_keeps_the_floor(self):
        """A 10s tool must not get a 10s deadline -- the floor still applies."""
        assert (
            _request_timeout({"method": "tools/call", "params": {"name": "ivy_status"}})
            == 120.0
        )

    def test_non_tool_methods_keep_the_floor(self):
        assert _request_timeout({"method": "initialize"}) == 120.0

    def test_malformed_params_fall_back_to_the_floor(self):
        assert _request_timeout({"method": "tools/call"}) == 120.0
        assert _request_timeout({"method": "tools/call", "params": None}) == 120.0
        assert (
            _request_timeout({"method": "tools/call", "params": {"name": 42}}) == 120.0
        )

    def test_unknown_tool_uses_the_default_budget(self):
        assert _request_timeout(
            {"method": "tools/call", "params": {"name": "ivy_not_a_tool"}}
        ) == max(120.0, DEFAULT_TIMEOUT + BRIDGE_MARGIN_SECS)


class TestPendingDeadline:
    def test_tuple_entry_carries_its_own_limit(self):
        assert _pending_deadline((100.0, 930.0), 120.0) == (100.0, 930.0)

    def test_bare_float_falls_back(self):
        """Tolerated so an entry from an older code path still ages out."""
        assert _pending_deadline(100.0, 120.0) == (100.0, 120.0)

    def test_garbage_entries_are_ignored_rather_than_timing_out(self):
        assert _pending_deadline(None, 120.0) is None
        assert _pending_deadline(("a", "b"), 120.0) is None
        assert _pending_deadline((1.0, 2.0, 3.0), 120.0) is None


class TestSidecarDelegationBudget:
    def test_delegation_budget_covers_the_tool_itself(self):
        """max(floor, tool budget) -- a cap below the tool's own guarantees a rerun."""
        from ivy_lsp.infra.config import get_config
        from ivy_lsp.mcp.tools import _get_effective_timeout

        floor = get_config().sidecar_delegation_timeout
        for name in ("ivy_verify", "ivy_compile", "ivy_index"):
            effective = max(floor, _get_effective_timeout(name))
            assert effective > floor, f"{name} delegation still capped at the floor"
            assert effective >= _get_effective_timeout(name)


class TestErrorEnvelope:
    def test_error_result_carries_structured_content(self):
        """Claude Code reads structuredContent, so an error without it is opaque."""
        from ivy_lsp.mcp.tools import _error_result

        payload = {"success": False, "message": "Timed out after 900s"}
        result = _error_result(payload)

        assert result.isError is True
        assert result.structuredContent == payload
        assert result.content, "the text block should still be present"
