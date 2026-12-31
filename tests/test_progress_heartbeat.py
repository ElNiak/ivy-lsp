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
starts rendering. Do not delete them as tests of something "nobody uses".

Each beat is rendered from the call's record in the progress registry, so
these tests begin a record and hand the beat its id.
"""

import asyncio
import re

import pytest

import ivy_lsp.mcp.tools as tools_mod  # noqa: E402
from ivy_lsp.infra.observability.core import call_context  # noqa: E402
from ivy_lsp.infra.progress import progress, render_line, set_detail  # noqa: E402
from ivy_lsp.mcp.tools import HEARTBEAT_INTERVAL_S, _Heartbeat, safe_tool  # noqa: E402

FAST = 0.02  # beat interval for tests; the real one is 10s
CALL_ID = "ivy_verify-1-1"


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
def _a_running_call():
    """Hold the record ``safe_tool._wrapper`` would begin for a call, then drop it.

    The beat renders that record; ``set_detail`` outside a call has nothing to
    write to, by design.
    """
    progress.clear()
    progress.begin(CALL_ID, "call", "ivy_verify")
    yield
    progress.clear()


# --- the beat itself --------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_a_call_shorter_than_the_interval_says_nothing(fast_beat):
    """Why the heartbeat needs no per-tool list.

    Fast tools are silent by construction rather than by configuration, so no
    table of tool names can drift out of step with ``tool_budgets``.
    """
    ctx = RecordingCtx()
    async with _Heartbeat(ctx, CALL_ID):
        await asyncio.sleep(FAST / 4)
    assert ctx.beats == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_a_slow_call_beats_repeatedly(fast_beat):
    ctx = RecordingCtx()
    async with _Heartbeat(ctx, CALL_ID):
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
    async with _Heartbeat(ctx, CALL_ID):
        await asyncio.sleep(FAST * 3.5)
    assert ctx.beats
    assert all(beat["total"] is None for beat in ctx.beats)
    assert not any("%" in (beat["message"] or "") for beat in ctx.beats)


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("phase", "detail"),
    [
        ("queued", "waiting for a concurrency slot"),
        ("running", "delegated to the LSP sidecar (port 19847, own)"),
        ("running", None),
    ],
)
async def test_each_phase_names_itself(fast_beat, phase, detail):
    """A queued call and a working one must not read identically.

    The frame is the record's own line: its phase, its detail, its elapsed time.
    """
    progress.update(CALL_ID, phase=phase, detail=detail)
    ctx = RecordingCtx()
    async with _Heartbeat(ctx, CALL_ID):
        await asyncio.sleep(FAST * 2.5)
    assert ctx.beats
    message = ctx.beats[0]["message"]
    # The record's own line, whole but for its elapsed seconds: those are the
    # beat's reading, which a loaded machine moves, so only their shape is pinned.
    line, _, elapsed = message.rpartition(", ")
    assert line == render_line(progress.get(CALL_ID)).rpartition(", ")[0]
    assert re.fullmatch(r"\d+s elapsed", elapsed)
    assert message.startswith(f"ivy_verify — {phase}")
    assert detail is None or detail in message


@pytest.mark.unit
@pytest.mark.asyncio
async def test_elapsed_is_reported_and_grows(monkeypatch):
    """The record's elapsed seconds, which the registry rounds to 0.1.

    A beat interval of 0.06 s keeps the first reading at 0.1 or above; at the
    other tests' 0.02 s it would round to 0.0.
    """
    monkeypatch.setattr(tools_mod, "HEARTBEAT_INTERVAL_S", 0.06)
    ctx = RecordingCtx()
    async with _Heartbeat(ctx, CALL_ID):
        await asyncio.sleep(0.06 * 3.5)
    progresses = [beat["progress"] for beat in ctx.beats]
    assert progresses == sorted(progresses)
    assert progresses[0] > 0


@pytest.mark.unit
@pytest.mark.asyncio
async def test_a_failing_emit_never_fails_the_tool(fast_beat):
    """A spinner is not worth an exception on a ten-minute verification."""
    ctx = ExplodingCtx()
    async with _Heartbeat(ctx, CALL_ID):
        await asyncio.sleep(FAST * 3.5)
    assert ctx.calls >= 1
    # And it stops rather than raising on every tick.
    assert ctx.calls <= 2


@pytest.mark.unit
@pytest.mark.asyncio
async def test_no_context_means_no_task(fast_beat):
    """The runtime injects no context when the caller sent no progress token."""
    async with _Heartbeat(None, CALL_ID) as hb:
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
    hb = _Heartbeat(ctx, CALL_ID)
    async with hb:
        await asyncio.sleep(FAST * 2.5)
    assert hb._task is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_the_beat_stops_when_the_block_raises(fast_beat):
    """Every return path, error paths included."""
    ctx = RecordingCtx()
    hb = _Heartbeat(ctx, CALL_ID)
    with pytest.raises(ValueError):
        async with hb:
            await asyncio.sleep(FAST * 2)
            raise ValueError("boom")
    assert hb._task is None
    before = len(ctx.beats)
    await asyncio.sleep(FAST * 3)
    assert len(ctx.beats) == before, "the beat outlived its block"


# --- the detail a body sets -------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_a_body_detail_reaches_the_beat(fast_beat):
    """The only thing a tool body can tell the beat, and only in-process.

    ``_run_isolates`` sets this. Under delegation the body runs in another
    process, so the record here keeps the delegation's own detail -- that
    absence is by construction, not a defect.

    **This is also the regression guard for the bug that shaped the design.**
    The detail is set *after* the heartbeat task already exists, which is how a
    real tool body behaves. ``asyncio.create_task`` snapshots the context, so a
    ContextVar holding the phase *string* would leave the beat reading the
    value from creation time forever -- measured. The beat reads the call's
    record by its id instead, so a later write reaches it. Keep the
    ``set_detail`` inside the ``async with``: moving it above would make this
    test pass against the broken design.
    """
    ctx = RecordingCtx()
    async with _Heartbeat(ctx, CALL_ID):
        with call_context(CALL_ID):
            set_detail("isolate 3 of 16")
        await asyncio.sleep(FAST * 2.5)
    assert ctx.beats
    assert "isolate 3 of 16" in ctx.beats[-1]["message"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_an_isolate_count_is_work_not_time(fast_beat):
    """A work ratio in the text is allowed; a time ratio as `total` is not."""
    ctx = RecordingCtx()
    async with _Heartbeat(ctx, CALL_ID):
        with call_context(CALL_ID):
            set_detail("isolate 3 of 16")
        await asyncio.sleep(FAST * 2.5)
    assert all(beat["total"] is None for beat in ctx.beats)


# --- integration through safe_tool -----------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_safe_tool_injects_pops_and_beats(fast_beat):
    """The whole wiring: FastMCP injects the context, the wrapper pops it.

    Without the pop the tool body raises ``TypeError: got an unexpected keyword
    argument 'mcp_ctx'`` -- the pop is load-bearing, not tidiness.

    The body also sets a detail, which is the end-to-end proof of the record:
    the wrapper begins the call's record and its one beat before delegation,
    and the body's ``set_detail`` finds that record through the call id the
    wrapper entered at its top. Delegation and the semaphore are skipped here
    (``ctx=None`` means no sidecar, and the slot is free), but the ordering is
    identical, which is what this asserts.
    """
    from mcp.server.fastmcp.tools.base import Tool

    @safe_tool(ctx=None)
    async def ivy_demo(relative_path: str, timeout: int = 60) -> dict:
        """Demo tool."""
        await asyncio.sleep(FAST * 2)
        set_detail("a phase set from the body")
        await asyncio.sleep(FAST * 2)
        return {"ok": relative_path}

    tool = Tool.from_function(ivy_demo, name="ivy_demo")
    ctx = RecordingCtx()
    result = await tool.run({"relative_path": "x.ivy"}, context=ctx)

    assert "x.ivy" in str(result)
    # One beat runs for the whole call, so a frame may fall while the call is
    # still queued or already reporting: the body's detail need only reach one.
    assert ctx.beats, "no heartbeat reached the context"
    assert all(beat["message"].startswith("ivy_demo — ") for beat in ctx.beats)
    assert any("a phase set from the body" in b["message"] for b in ctx.beats), (
        "the body's detail never reached the beat -- the record the wrapper "
        "began is not the one the body wrote to"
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
