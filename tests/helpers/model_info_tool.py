"""``ivy_model_info``'s handler, called with a stand-in for the ``ivy_show`` run."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

from ivy_lsp.core.ivy_run import IvyRunner, ServerInterpreter
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.tools import verification
from tests.helpers.leaving_ivy import payload
from tests.helpers.mcp_helpers import CapturingMcp
from tests.helpers.run_result import run_result


def registered_model_info(tmp_path, get_req_graph_or_none):
    """Register ivy_model_info over a workspace holding ``model.ivy``.

    ``get_req_graph_or_none`` is set on every case, never left at the default: a
    bare ``ToolContext`` defaults it to a *sync* ``lambda timeout=0.0: None``, and
    awaiting its ``None`` raises ``TypeError`` -- a failure shape of its own, not
    the one a case means to exercise.

    Args:
        tmp_path: The workspace root.
        get_req_graph_or_none: The context's read of the graph.

    Returns:
        ``(handler, context)``.
    """
    (tmp_path / "model.ivy").write_text("#lang ivy1.7\n")
    ctx = ToolContext(root=str(tmp_path))
    ctx.get_req_graph_or_none = get_req_graph_or_none
    mcp = CapturingMcp()
    verification.register_verification_tools(mcp, ctx)
    return mcp.tools["ivy_model_info"], ctx


def show_stub():
    """An ``ivy_show`` run stand-in returning a fresh result per call."""
    return AsyncMock(side_effect=lambda **kw: run_result(raw_output="ok"))


async def shown_model(ivy_model_info, show, **kwargs):
    """Call the handler on ``model.ivy``.

    Args:
        ivy_model_info: The handler.
        show: What stands in for ``IvyRunner.show``.
        **kwargs: The call's other arguments.

    Returns:
        The result's payload.
    """
    with (
        patch.object(IvyRunner, "show", show),
        patch.object(ServerInterpreter, "importable", return_value=True),
    ):
        result = await ivy_model_info(relative_path="model.ivy", **kwargs)
    return payload(result)
