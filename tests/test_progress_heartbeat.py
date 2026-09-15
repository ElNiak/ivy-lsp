"""The progress heartbeat: what the spinner is told while a tool is awaited.

Ticket 12 of the hook-tool-contract wayfinder map. The heartbeat is emitted by
the **front-end** -- the process holding Claude Code's progress token -- because
in-body ``report_progress`` is a silent no-op on the normal path: every
long-running tool delegates to the LSP sidecar, whose context has no token.

These tests mock the context. The spinner itself is not observable from here
(``notifications/progress`` reaches no transcript, no hook and no stream-json
event), which is why this ticket's acceptance was a test plus a human watching a
live session -- recorded in the ticket as the one exception to the map's
wire-probe charter.

**That human acceptance was RUN on 2026-09-11 and FAILED, and these tests are
kept anyway.** The engine half is provably correct: against a live
``progressToken`` the beats fire on cadence and ``report_progress`` returns
cleanly, measured on the wire. What does not happen is rendering -- Claude Code
2.1.268 never displays MCP progress. So these tests guard a mechanism that is
deliberately dormant: they are what will tell a future reader that the silence
is the client's, not ours, and they are the regression guard if a later client
starts rendering. See wayfinder ticket 12 before deleting them as tests of
something "nobody uses".
"""

import asyncio
import sys
import time
from pathlib import Path

import pytest

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))

import ivy_lsp.mcp.tools as tools_mod  # noqa: E402
from ivy_lsp.mcp.tools import (  # noqa: E402
    HEARTBEAT_INTERVAL_S,
    _Heartbeat,
    safe_tool,
    tool_phase,
)

FAST = 0.02  # beat interval for tests; the real one is 10s


class RecordingCtx:
    """A stand-in for the FastMCP context that records what it was told."""

    def __init__(self):
        self.beats: list[dict] = []

    async def report_progress(self, progress=None, total=None, message=None):
        self.beats.append({"progress": progress, "total": total, "message": message})


class ExplodingCtx:
    """A context whose emit always fails, as a closed session's would."""

    def __init__(self):
        self.calls = 0

    async def report_progress(self, **_kwargs):
        self.calls += 1
        raise RuntimeError("session closed")


@pytest.fixture
def fast_beat(monkeypatch):
    """Shrink the interval so a test does not wait ten seconds for a beat."""
    monkeypatch.setattr(tools_mod, "HEARTBEAT_INTERVAL_S", FAST)


@pytest.fixture(autouse=True)
def _fresh_phase_cell():
    """Install the per-call cell ``safe_tool._wrapper`` would install.

    ``tool_phase.set`` is a no-op without one, by design: a phase set outside a
    tool call has nothing listening.
    """
    tool_phase.begin_call()
    yield
    tool_phase.begin_call()


# --- the beat itself --------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_a_call_shorter_than_the_interval_says_nothing(fast_beat):
    """Why the heartbeat needs no per-tool list.

    Fast tools are silent by construction rather than by configuration, so no
    table of tool names can drift out of step with ``tool_budgets``.
    """
    ctx = RecordingCtx()
    async with _Heartbeat(ctx, "ivy_status", "running locally", time.monotonic()):
        await asyncio.sleep(FAST / 4)
    assert ctx.beats == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_a_slow_call_beats_repeatedly(fast_beat):
    ctx = RecordingCtx()
    async with _Heartbeat(ctx, "ivy_verify", "running locally", time.monotonic()):
        await asyncio.sleep(FAST * 4.5)
    assert len(ctx.beats) >= 3, ctx.beats


@pytest.mark.unit
@pytest.mark.asyncio
async def test_a_total_is_never_sent(fast_beat):
    """The one thing this must never do.

    The only total available is the tool's *time budget*. Sending it would
    render a clock as a completion bar -- on tools whose runs routinely end at
    100% of the clock with no verdict at all.
    """
    ctx = RecordingCtx()
    async with _Heartbeat(ctx, "ivy_verify", "running locally", time.monotonic()):
        await asyncio.sleep(FAST * 3.5)
    assert ctx.beats
    assert all(beat["total"] is None for beat in ctx.beats)
    assert not any("%" in (beat["message"] or "") for beat in ctx.beats)


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "phase",
    [
        "queued for a concurrency slot",
        "delegated to the LSP sidecar",
        "running locally",
    ],
)
async def test_each_phase_names_itself(fast_beat, phase):
    """A queued call and a working one must not read identically."""
    ctx = RecordingCtx()
    async with _Heartbeat(ctx, "ivy_verify", phase, time.monotonic()):
        await asyncio.sleep(FAST * 2.5)
    assert ctx.beats
    assert phase in ctx.beats[0]["message"]
    assert "ivy_verify" in ctx.beats[0]["message"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_elapsed_is_reported_and_grows(fast_beat):
    ctx = RecordingCtx()
    async with _Heartbeat(ctx, "ivy_verify", "running locally", time.monotonic()):
        await asyncio.sleep(FAST * 3.5)
    progresses = [beat["progress"] for beat in ctx.beats]
    assert progresses == sorted(progresses)
    assert progresses[0] > 0


@pytest.mark.unit
@pytest.mark.asyncio
async def test_a_failing_emit_never_fails_the_tool(fast_beat):
    """A spinner is not worth an exception on a ten-minute verification."""
    ctx = ExplodingCtx()
    async with _Heartbeat(ctx, "ivy_verify", "running locally", time.monotonic()):
        await asyncio.sleep(FAST * 3.5)
    assert ctx.calls >= 1
    # And it stops rather than raising on every tick.
    assert ctx.calls <= 2


@pytest.mark.unit
@pytest.mark.asyncio
async def test_no_context_means_no_task(fast_beat):
    """The runtime injects no context when the caller sent no progress token."""
    async with _Heartbeat(
        None, "ivy_verify", "running locally", time.monotonic()
    ) as hb:
        await asyncio.sleep(FAST * 2)
        assert hb._task is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_the_beat_is_awaited_not_merely_cancelled(fast_beat):
    """Cancel-and-forget can interleave a notification with the tool result.

    Both travel the same stdio session, so the beat must be finished before the
    caller returns -- the care ``_cancel_safe_wait_for`` takes for the sidecar
    call, taken here for the notification.
    """
    ctx = RecordingCtx()
    hb = _Heartbeat(ctx, "ivy_verify", "running locally", time.monotonic())
    async with hb:
        await asyncio.sleep(FAST * 2.5)
    assert hb._task is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_the_beat_stops_when_the_block_raises(fast_beat):
    """Every return path, error paths included."""
    ctx = RecordingCtx()
    hb = _Heartbeat(ctx, "ivy_verify", "running locally", time.monotonic())
    with pytest.raises(ValueError):
        async with hb:
            await asyncio.sleep(FAST * 2)
            raise ValueError("boom")
    assert hb._task is None
    before = len(ctx.beats)
    await asyncio.sleep(FAST * 3)
    assert len(ctx.beats) == before, "the beat outlived its block"


# --- the phase slot ---------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_a_tool_phase_overrides_the_wrapper_phase(fast_beat):
    """The only thing a tool body can tell the beat, and only in-process.

    ``_run_isolates`` sets this. Under delegation the body runs in another
    process, so the slot stays empty and the wrapper's own phase stands -- that
    absence is by construction, not a defect.

    **This is also the regression guard for the bug that shaped the design.**
    The phase is set *after* the heartbeat task already exists, which is how a
    real tool body behaves. ``asyncio.create_task`` snapshots the context, so a
    ContextVar holding the phase *string* would leave the beat reading the
    value from creation time forever -- measured, and the reason the var holds
    a mutable cell instead. Keep the ``set`` inside the ``async with``: moving
    it above would make this test pass against the broken design.
    """
    ctx = RecordingCtx()
    async with _Heartbeat(ctx, "ivy_verify", "running locally", time.monotonic()):
        tool_phase.set("isolate 3 of 16")
        await asyncio.sleep(FAST * 2.5)
    assert ctx.beats
    assert "isolate 3 of 16" in ctx.beats[-1]["message"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_an_isolate_count_is_work_not_time(fast_beat):
    """A work ratio in the text is allowed; a time ratio as `total` is not."""
    ctx = RecordingCtx()
    async with _Heartbeat(ctx, "ivy_verify", "running locally", time.monotonic()):
        tool_phase.set("isolate 3 of 16")
        await asyncio.sleep(FAST * 2.5)
    assert all(beat["total"] is None for beat in ctx.beats)


# --- integration through safe_tool -----------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_safe_tool_injects_pops_and_beats(fast_beat):
    """The whole wiring: FastMCP injects the context, the wrapper pops it.

    Without the pop the tool body raises ``TypeError: got an unexpected keyword
    argument 'mcp_ctx'`` -- the pop is load-bearing, not tidiness.

    The body also sets a phase, which is the end-to-end proof of the cell. The
    cell this body mutates is the one ``_wrapper.begin_call()`` installed, and
    the body runs inside the **third** ``_Heartbeat`` block -- two beats have
    already been created and torn down by then, each having snapshotted the
    same cell object. Delegation and the semaphore are skipped here (``ctx=None``
    means no sidecar, and the slot is free), but the ordering of the installs
    is identical, which is what this asserts.
    """
    from mcp.server.fastmcp.tools.base import Tool

    @safe_tool(ctx=None)
    async def ivy_demo(relative_path: str, timeout: int = 60) -> dict:
        """Demo tool."""
        await asyncio.sleep(FAST * 2)
        tool_phase.set("a phase set from the body")
        await asyncio.sleep(FAST * 2)
        return {"ok": relative_path}

    tool = Tool.from_function(ivy_demo, name="ivy_demo")
    ctx = RecordingCtx()
    result = await tool.run({"relative_path": "x.ivy"}, context=ctx)

    assert "x.ivy" in str(result)
    assert ctx.beats, "no heartbeat reached the context"
    assert "running locally" in ctx.beats[0]["message"]
    assert "a phase set from the body" in ctx.beats[-1]["message"], (
        "the body's phase never reached the beat -- the cell the wrapper "
        "installed is not the one the body mutated"
    )


@pytest.mark.unit
def test_the_context_never_enters_the_tool_schema():
    """A model must not see or be able to pass ``mcp_ctx``."""
    from mcp.server.fastmcp.tools.base import Tool

    @safe_tool(ctx=None)
    async def ivy_demo2(relative_path: str, timeout: int = 60) -> dict:
        """Demo tool."""
        return {"ok": relative_path}

    tool = Tool.from_function(ivy_demo2, name="ivy_demo2")
    assert tool.context_kwarg == "mcp_ctx"
    assert set(tool.parameters["properties"]) == {"relative_path", "timeout"}


@pytest.mark.unit
def test_the_shipped_interval_is_ten_seconds():
    """Pinned because the tests run at 0.02s and would not notice a change."""
    assert HEARTBEAT_INTERVAL_S == 10.0
