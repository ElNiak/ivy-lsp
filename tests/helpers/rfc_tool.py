"""``ivy_rfc``'s handler, called over an ``RfcService`` of the test's choice."""

from __future__ import annotations

from typing import Any

from ivy_lsp.core.rfc.service import RfcService
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.tools.rfc_tools import register_rfc_tools
from tests.helpers.leaving_ivy import payload
from tests.helpers.mcp_helpers import CapturingMcp


async def rfc_reply(service: RfcService | None, **arguments: Any) -> dict[str, Any]:
    """Call ``ivy_rfc`` with *arguments* and return its result dict.

    The handler is called as registered, so no argument is checked against the
    tool's schema first. The root is a path no test writes, and no workspace is
    active.

    Args:
        service: The context's RFC service; None gives it none.
        **arguments: The call's arguments.

    Returns:
        The result.
    """
    mcp = CapturingMcp()
    register_rfc_tools(mcp, ToolContext(root="/w", rfc_service=service))
    return payload(await mcp.tools["ivy_rfc"](**arguments))
