"""Tests for two transport-layer budget and envelope defects.

Each of these silently cost real work rather than failing loudly:

- Sidecar delegation capped the whole call at 8s, shorter than every tool it
  delegates, so the wait always expired and the caller re-ran the tool
  locally: the work was done twice and delegation saved nothing.
- Error results carried no ``structuredContent`` while successes did, and
  Claude Code delivers ``structuredContent`` rather than rendered text.
"""


class TestSidecarDelegationBudget:
    async def test_delegation_budget_covers_the_tool_itself(self):
        """Budget + margin; the handshake bound never caps the call itself."""
        from unittest.mock import AsyncMock, patch

        from ivy_lsp.infra.config import get_config
        from ivy_lsp.mcp.tools import _get_effective_timeout, _try_sidecar_delegation

        cfg = get_config()
        for name in ("ivy_verify", "ivy_compile", "ivy_index"):
            budget = _get_effective_timeout(name)
            call = AsyncMock(return_value={"ok": True})
            with (
                patch("ivy_lsp.mcp.tools.get_sidecar_port", return_value=4321),
                # The host holds no workspace, as the caller does: it is sent.
                patch(
                    "ivy_lsp.mcp.tools.sidecar_host_selection",
                    return_value={"group": None, "layers": []},
                ),
                patch("ivy_lsp.mcp.tools.call_sidecar_once", call),
            ):
                await _try_sidecar_delegation(name, {}, budget)
            waited = call.await_args.args[3]
            assert (
                waited == budget + cfg.delegation_margin > cfg.sidecar_handshake_timeout
            )


class TestErrorEnvelope:
    def test_error_result_carries_structured_content(self):
        """Claude Code reads structuredContent, so an error without it is opaque."""
        from ivy_lsp.mcp.tools import _error_result

        payload = {"success": False, "message": "Timed out after 900s"}
        result = _error_result(payload)

        assert result.isError is True
        assert result.structuredContent == payload
        assert result.content, "the text block should still be present"
