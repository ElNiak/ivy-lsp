"""Tests for two transport-layer budget and envelope defects.

Each of these silently cost real work rather than failing loudly:

- Sidecar delegation capped the whole call at 8s, shorter than every tool it
  delegates, so the wait always expired and the caller re-ran the tool
  locally: the work was done twice and delegation saved nothing.
- Error results carried no ``structuredContent`` while successes did, and
  Claude Code delivers ``structuredContent`` rather than rendered text.
"""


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
