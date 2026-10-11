"""A closed-stream session crash is DEBUG when idle, and a finding when not.

Map #9 ticket 05, rulings 3 and 4. The MCP SDK logs every session
whose stream the client closed as ``Session <id> crashed: <group>`` at ERROR
(``mcp/server/streamable_http_manager.py:254-258``). The filter on that logger
reclassifies the record by every leaf of the exception group and by the
in-flight registry the tool runner keeps:

- every leaf ``ClosedResourceError``/``BrokenResourceError``, no call running
  and none in the completed tail -> DEBUG;
- a call running -> ERROR with ``pending=[(tool, elapsed_s, call_id)]``;
- a call in the completed tail -> ERROR with
  ``reply_may_be_lost=[(tool, completed_ago_s, call_id)]``;
- any other leaf -> the untouched ERROR, which is what still surfaces a real
  crash.

The exception groups, the logger and the ``safe_tool`` wrapper are all real.
The fixture restores the manager logger's level, ``propagate``, filters and
handlers and clears the registry: leaked logger state is a known source of
ordering flakes in this suite.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import anyio
import pytest
from _silent_handlers import find_silent_broad_handlers

import ivy_lsp.mcp.sidecar as sidecar_mod
import ivy_lsp.mcp.tools as tools_mod
from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp.tools import safe_tool

if sys.version_info >= (3, 11):
    from builtins import BaseExceptionGroup
else:
    from exceptiongroup import BaseExceptionGroup

pytestmark = pytest.mark.unit

_MANAGER = "mcp.server.streamable_http_manager"
_SECONDS = r"\d+\.\d"


class _Capture(logging.Handler):
    """Record what a handler at *level* would emit, as it would see it."""

    def __init__(self, level: int) -> None:
        super().__init__(level)
        self.seen: list[SimpleNamespace] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.seen.append(
            SimpleNamespace(
                levelno=record.levelno,
                levelname=record.levelname,
                message=record.getMessage(),
                exc_info=record.exc_info,
            )
        )


@pytest.fixture
def clean_manager_logger(monkeypatch):
    """Restore the SDK manager logger and empty the registry after the test.

    Also forces local execution (no sidecar port) and a fresh concurrency
    semaphore, so a ``safe_tool`` call runs its body in this test's loop.
    """
    registry = tools_mod.in_flight
    target = logging.getLogger(_MANAGER)
    saved_level, saved_propagate = target.level, target.propagate
    saved_filters, saved_handlers = list(target.filters), list(target.handlers)
    monkeypatch.setattr(sidecar_client, "_sidecar_route", None)
    monkeypatch.setattr(tools_mod, "_tool_semaphore", None)
    registry.clear()
    try:
        target.setLevel(logging.DEBUG)
        target.propagate = False
        yield target
    finally:
        for flt in list(target.filters):
            if flt not in saved_filters:
                target.removeFilter(flt)
        for hdlr in list(target.handlers):
            if hdlr not in saved_handlers:
                target.removeHandler(hdlr)
        target.setLevel(saved_level)
        target.propagate = saved_propagate
        registry.clear()


@pytest.fixture
def manager(clean_manager_logger):
    """The manager logger with the filter installed and two capture handlers.

    ``debug`` sees everything; ``warning`` is what an operator's WARNING-level
    handler would show.
    """
    debug, warning = _Capture(logging.DEBUG), _Capture(logging.WARNING)
    clean_manager_logger.addHandler(debug)
    clean_manager_logger.addHandler(warning)
    sidecar_mod._install_closed_stream_filter()
    return SimpleNamespace(debug=debug, warning=warning)


def _log_crash(exc: BaseException) -> str:
    """Log *exc* the way the SDK logs a crashed session, and return the text.

    The shape of ``streamable_http_manager.py:254-258``: a pre-formatted
    message, no args, ``exc_info=True`` inside the handler.
    """
    try:
        raise exc
    except BaseException as caught:
        message = f"Session 5f2a crashed: {caught}"
        logging.getLogger(_MANAGER).error(message, exc_info=True)
    return message


def _closed_group() -> BaseException:
    """A client-closed session's group: closed/broken leaves, one nested group."""
    return BaseExceptionGroup(
        "unhandled errors in a TaskGroup",
        [
            anyio.ClosedResourceError(),
            BaseExceptionGroup(
                "nested",
                [anyio.BrokenResourceError(), anyio.ClosedResourceError()],
            ),
        ],
    )


def _entry(tool: str, task: asyncio.Task) -> str:
    """The rendered tuple for *tool*'s call run as *task*.

    ``safe_tool`` names a call ``<tool>-<ms>-<id(task)>``, so the task pins the
    call id without reading it back from the registry under test.
    """
    return rf"\('{tool}', {_SECONDS}, '{tool}-\d+-{id(task)}'\)"


# --- the three reclassifications --------------------------------------------


@pytest.mark.parametrize(
    "exc",
    [_closed_group(), anyio.ClosedResourceError()],
    ids=["nested-group", "bare-leaf"],
)
def test_a_closed_stream_crash_with_no_call_is_debug(manager, exc):
    """The ordinary client-closed session: nothing was lost, so no ERROR."""
    _log_crash(exc)

    assert [r.levelname for r in manager.debug.seen] == ["DEBUG"]
    assert manager.debug.seen[0].levelno == logging.DEBUG
    assert manager.debug.seen[0].exc_info[1] is exc
    assert manager.warning.seen == []


async def test_a_closed_stream_crash_while_a_call_runs_names_it(manager):
    """A call still running when its stream closed is a pending reply."""
    entered, release = asyncio.Event(), asyncio.Event()

    @safe_tool
    async def ivy_workspace():
        entered.set()
        await release.wait()
        return {"success": True}

    task = asyncio.create_task(ivy_workspace())
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        message = _log_crash(_closed_group())
    finally:
        release.set()
        await task

    [record] = manager.warning.seen
    assert record.levelname == "ERROR"
    assert re.fullmatch(
        re.escape(message) + rf" pending=\[{_entry('ivy_workspace', task)}\]",
        record.message,
    ), record.message
    assert record.exc_info is not None


async def test_a_crash_right_after_a_reply_may_have_lost_it(manager, monkeypatch):
    """The tail: a returned call's reply may have hit the closed stream.

    Past the tail the same crash is ordinary again.
    """

    @safe_tool
    async def ivy_workspace():
        return {"success": True}

    task = asyncio.create_task(ivy_workspace())
    await task
    message = _log_crash(_closed_group())

    [record] = manager.warning.seen
    assert record.levelname == "ERROR"
    assert re.fullmatch(
        re.escape(message) + rf" reply_may_be_lost=\[{_entry('ivy_workspace', task)}\]",
        record.message,
    ), record.message

    monkeypatch.setattr(tools_mod, "_COMPLETED_TAIL_S", 0.01)
    await asyncio.sleep(0.05)
    _log_crash(_closed_group())

    assert len(manager.warning.seen) == 1
    assert manager.debug.seen[-1].levelname == "DEBUG"


async def test_both_lists_when_one_call_runs_and_another_just_returned(manager):
    @safe_tool
    async def ivy_search():
        return {"success": True}

    entered, release = asyncio.Event(), asyncio.Event()

    @safe_tool
    async def ivy_workspace():
        entered.set()
        await release.wait()
        return {"success": True}

    done = asyncio.create_task(ivy_search())
    await done
    running = asyncio.create_task(ivy_workspace())
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        message = _log_crash(_closed_group())
    finally:
        release.set()
        await running

    [record] = manager.warning.seen
    assert record.levelname == "ERROR"
    assert re.fullmatch(
        re.escape(message)
        + rf" pending=\[{_entry('ivy_workspace', running)}\]"
        + rf" reply_may_be_lost=\[{_entry('ivy_search', done)}\]",
        record.message,
    ), record.message


# --- what the filter must leave alone ----------------------------------------


@pytest.mark.parametrize("call_running", [False, True], ids=["idle", "call-running"])
def test_a_group_with_any_other_leaf_is_untouched(manager, call_running):
    """A real crash stays the ERROR the SDK wrote, byte for byte."""
    if call_running:
        tools_mod.in_flight.enter("ivy_verify-1-1", "ivy_verify", time.monotonic())
    group = BaseExceptionGroup(
        "unhandled errors in a TaskGroup",
        [anyio.ClosedResourceError(), ValueError("a real crash")],
    )

    message = _log_crash(group)

    [record] = manager.warning.seen
    assert (record.levelname, record.message) == ("ERROR", message)
    assert record.exc_info[1] is group


def test_a_record_without_an_exception_is_untouched(manager):
    """INFO lines, and ``exc_info=True`` outside a handler, pass as written."""
    target = logging.getLogger(_MANAGER)
    target.info("StreamableHTTP session manager started")
    target.error("Session 5f2a crashed: nothing raised", exc_info=True)

    assert [(r.levelname, r.message) for r in manager.debug.seen] == [
        ("INFO", "StreamableHTTP session manager started"),
        ("ERROR", "Session 5f2a crashed: nothing raised"),
    ]


# --- the registry the filter reads -------------------------------------------


@pytest.mark.parametrize("ending", ["returns", "raises", "cancelled"])
async def test_the_registry_brackets_the_real_wrapper(manager, monkeypatch, ending):
    """Running during the call, completed after it, however it ended."""
    # The production formatting path, so every ending returns a CallToolResult.
    monkeypatch.delenv("IVY_LSP_RAW_JSON", raising=False)
    entered, release, body_exited = asyncio.Event(), asyncio.Event(), asyncio.Event()

    @safe_tool
    async def ivy_workspace():
        entered.set()
        try:
            await release.wait()
            if ending == "raises":
                raise ValueError("the body failed")
            return {"success": True}
        finally:
            body_exited.set()

    task = asyncio.create_task(ivy_workspace())
    await asyncio.wait_for(entered.wait(), timeout=5)
    during_running, during_tail = tools_mod.in_flight.snapshot()

    if ending == "cancelled":
        task.cancel()
        result = await task
        # The body runs in a child task the cancel does not reach; let it end
        # so the loop closes with nothing pending.
        release.set()
        await asyncio.wait_for(body_exited.wait(), timeout=5)
    else:
        release.set()
        result = await task
    after_running, after_tail = tools_mod.in_flight.snapshot()

    call_id = rf"ivy_workspace-\d+-{id(task)}"
    [(tool, elapsed, running_id)] = during_running
    assert (tool, during_tail) == ("ivy_workspace", [])
    assert re.fullmatch(call_id, running_id) and isinstance(elapsed, float)
    assert after_running == []
    [(tool, ago, completed_id)] = after_tail
    assert (tool, completed_id) == ("ivy_workspace", running_id)
    assert isinstance(ago, float)

    # The branch that ran is the one this case names.
    expected_reason = {"returns": None, "raises": "internal_error"}.get(
        ending, "cancelled"
    )
    if expected_reason is None:
        assert result.isError is False
    else:
        assert result.isError is True
        assert result.structuredContent["outcome"]["reason"] == expected_reason


# --- installation -------------------------------------------------------------


def test_the_filter_installs_once(manager):
    """A second filter would append the same finding twice."""
    sidecar_mod._install_closed_stream_filter()
    sidecar_mod._install_closed_stream_filter()
    target = logging.getLogger(_MANAGER)
    tools_mod.in_flight.enter("ivy_verify-1-1", "ivy_verify", time.monotonic())

    _log_crash(_closed_group())

    installed = [
        flt
        for flt in target.filters
        if isinstance(flt, sidecar_mod._ClosedStreamFilter)
    ]
    assert len(installed) == 1
    [record] = manager.warning.seen
    assert record.message.count("pending=") == 1


async def test_the_sidecar_installs_the_filter_before_uvicorn_starts(
    clean_manager_logger, monkeypatch
):
    """The one production call site: ``_serve_mcp_http``, before the server."""
    import uvicorn

    class _Stop(Exception):
        """Ends ``_serve_mcp_http`` at ``uvicorn.Config``."""

    installed_at_config: list[bool] = []

    def _config(*_args, **_kwargs):
        installed_at_config.append(
            any(
                isinstance(flt, sidecar_mod._ClosedStreamFilter)
                for flt in clean_manager_logger.filters
            )
        )
        raise _Stop

    class _App:
        def streamable_http_app(self):
            return object()

    monkeypatch.setattr(uvicorn, "Config", _config)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        with pytest.raises(_Stop):
            await sidecar_mod._serve_mcp_http(
                _App(), sock, "/nonexistent-root", ctx=None
            )

    assert installed_at_config == [True]


# --- ticket 16 ruling 1 -------------------------------------------------------


@pytest.mark.parametrize(
    "relpath",
    [("mcp", "tools", "__init__.py"), ("mcp", "sidecar.py")],
    ids=["tools/__init__.py", "sidecar.py"],
)
def test_file_has_no_silent_broad_handlers(relpath):
    """Ticket 16 ruling 1: no silent broad ``except`` in a file 14 touches."""
    path = os.path.join(os.path.dirname(__file__), "..", "ivy_lsp", *relpath)
    assert find_silent_broad_handlers(path) == []


# --- the module stays importable without the [mcp] extra ----------------------


def test_the_sidecar_module_imports_without_the_mcp_extra():
    """``__main__`` imports this module at load, before any MCP dependency is known.

    ``anyio``, ``mcp`` and ``uvicorn`` come only with the ``[mcp]`` extra, and an
    install without it must still start the LSP: ``start_mcp_sidecar`` catches the
    ``ImportError`` and serves no sidecar. A module-level ``import anyio`` here
    made ``python -m ivy_lsp`` fail at import instead. Runs in a child so the
    blocked modules never touch this process; the coverage variables are
    stripped so the child writes no stray data file.
    """
    env = {
        key: value
        for key, value in os.environ.items()
        # A plugin option inherited from a live session would steer the
        # child engine (Statusline Repair ticket 24).
        if not key.startswith(("COV_CORE_", "COVERAGE_", "CLAUDE_PLUGIN_OPTION_"))
    }
    code = (
        "import sys\n"
        'for name in ("anyio", "mcp", "uvicorn"):\n'
        "    sys.modules[name] = None\n"
        "import ivy_lsp.mcp.sidecar\n"
    )
    root = os.path.join(os.path.dirname(__file__), "..")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
