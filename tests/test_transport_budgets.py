"""Tests for two transport-layer budget and envelope defects.

Each of these silently cost real work rather than failing loudly:

- Sidecar delegation capped the whole call at 8s, shorter than every tool it
  delegates, so the wait always expired and the caller re-ran the tool
  locally: the work was done twice and delegation saved nothing.
- Error results carried no machine-readable payload while successes did. On
  stdio that payload is the reply header every reply opens with; the dict
  rides only the delegated hop, whose delegator re-renders from it.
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
                await _try_sidecar_delegation(name, {}, budget, call_id="test-call-5")
            waited = call.await_args.args[3]
            assert (
                waited == budget + cfg.delegation_margin > cfg.sidecar_handshake_timeout
            )


class TestErrorEnvelope:
    def test_an_error_result_states_its_outcome_on_each_hop(self):
        """An error without a machine-readable payload is opaque to its reader.

        On stdio the reader is the model or a hook, which reads the reply
        header; on the delegated hop it is the delegator, which reads the dict.
        """
        from ivy_lsp.mcp.tools import _error_result
        from tests.helpers.reply import on_http, reply_header

        payload = {"success": False, "message": "Timed out after 900s"}
        result = _error_result(dict(payload))

        assert result.isError is True
        header = reply_header(result)
        assert header["outcome"]["status"] == "ERROR"
        assert header["message"] == "Timed out after 900s"

        with on_http():
            over_http = _error_result(payload)
        assert over_http.structuredContent == payload
        assert over_http.structuredContent["outcome"]["status"] == "ERROR"
