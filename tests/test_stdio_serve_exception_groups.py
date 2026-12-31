"""What the stdio MCP server does when its serve ends in an exception group.

A group made only of cancel-scope errors, a nested group whose message names the
cancel scope included, ends the process with status 0, so Claude Code starts the
server again. A group that holds any other error is raised as it is.

``start_mcp`` runs up to its serve on an empty workspace; the serve itself and the
background pre-warm are replaced and the upgrade monitor is off, so no transport
starts.
"""

import logging

import anyio
import pytest

from ivy_lsp.infra.config import reset_config
from ivy_lsp.mcp import startup
from ivy_lsp.mcp.server import McpServerState

pytestmark = pytest.mark.unit

CANCEL_SCOPE = "Attempted to exit cancel scope in a different task"


@pytest.fixture
def serve_raising(monkeypatch, tmp_path):
    """Return a call that runs ``start_mcp`` with its serve raising the given error."""
    monkeypatch.setenv("IVY_MCP_DISABLE_UPGRADE", "1")
    reset_config()
    monkeypatch.setattr(McpServerState, "prewarm", lambda self, tool_context=None: None)

    def run(error: BaseException) -> None:
        def serve(*_args, **_kwargs):
            raise error

        monkeypatch.setattr(anyio, "run", serve)
        startup.start_mcp(workspace_root=str(tmp_path))

    yield run
    reset_config()


def test_a_group_of_cancel_scope_errors_exits_with_status_0(serve_raising, caplog):
    group = BaseExceptionGroup("serve", [RuntimeError(CANCEL_SCOPE)])
    with caplog.at_level(logging.WARNING, logger="ivy_lsp.mcp.startup"):
        with pytest.raises(SystemExit) as exited:
            serve_raising(group)
    assert exited.value.code == 0
    assert "Cancel scope crash caught at transport level" in caplog.text


def test_a_nested_group_naming_the_cancel_scope_counts_as_one(serve_raising):
    inner = BaseExceptionGroup("cancel scope crash", [ValueError("inside")])
    with pytest.raises(SystemExit) as exited:
        serve_raising(BaseExceptionGroup("serve", [inner]))
    assert exited.value.code == 0


def test_a_group_with_any_other_error_is_raised_as_it_is(serve_raising):
    group = BaseExceptionGroup(
        "serve", [RuntimeError(CANCEL_SCOPE), ValueError("not a cancel scope")]
    )
    with pytest.raises(BaseExceptionGroup) as raised:
        serve_raising(group)
    assert raised.value is group


def test_a_group_with_no_cancel_scope_error_is_raised_as_it_is(serve_raising):
    group = BaseExceptionGroup("serve", [ValueError("boom")])
    with pytest.raises(BaseExceptionGroup) as raised:
        serve_raising(group)
    assert raised.value is group
