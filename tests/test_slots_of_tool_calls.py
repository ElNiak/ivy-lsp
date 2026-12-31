"""How many tool calls a server runs at once: ``max_concurrent_tools``.

Each event loop has its own slots, and a changed limit reaches the next call. A call
keeps its slot while Ivy's command line takes one of its own.
"""

from __future__ import annotations

import asyncio
import sys

import pytest

from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.utils.async_subprocess import run_ivy_subprocess
from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp.tools import safe_tool

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _calls_run_here(monkeypatch):
    route = sidecar_client.get_sidecar_route()
    sidecar_client.set_sidecar_route(None)
    yield
    sidecar_client.set_sidecar_route(route)


@pytest.fixture
def limit(monkeypatch):
    """Set ``max_concurrent_tools``."""

    def to(slots: int) -> None:
        monkeypatch.setenv("IVY_LSP_MAX_CONCURRENT_TOOLS", str(slots))
        reset_config()

    return to


async def _most_at_once(calls: int = 4) -> int:
    """Make *calls* tool calls together; return how many of them ran at once."""
    running, most = 0, 0

    async def ivy_probe() -> dict:
        nonlocal running, most
        running += 1
        most = max(most, running)
        await asyncio.sleep(0.05)
        running -= 1
        return {"success": True}

    tool = safe_tool(ivy_probe)
    replies = await asyncio.gather(*(tool() for _ in range(calls)))
    assert all(reply["success"] for reply in replies)
    return most


async def test_a_changed_limit_reaches_the_next_calls(limit):
    limit(1)
    assert await _most_at_once() == 1
    limit(3)
    assert await _most_at_once() == 3
    limit(2)
    assert await _most_at_once() == 2


def test_a_second_event_loop_has_slots_of_its_own(limit):
    """Calls waited for a slot in the first loop, which ties a semaphore to it."""
    limit(1)
    assert asyncio.run(_most_at_once()) == 1
    assert asyncio.run(_most_at_once()) == 1


async def test_a_call_that_holds_the_last_slot_can_run_ivy(limit):
    limit(1)

    async def ivy_probe() -> dict:
        run = await run_ivy_subprocess([sys.executable, "-c", "pass"], timeout=30.0)
        return {"success": run.success}

    reply = await asyncio.wait_for(safe_tool(ivy_probe)(), timeout=30.0)
    assert reply["success"] is True
