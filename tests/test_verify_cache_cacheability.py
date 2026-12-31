"""ivy_verify caches a result only when its outcome's reason is cacheable.

A reason is cacheable when it states a fact about the model's bytes, which the
cache's freshness check guards. A timed-out or aborted run states a fact about
the machine and the moment instead, and its outcome advises a retry; serving
it from the cache would answer that retry with the result that asked for it.
A fan-out stores each sub-run on its own outcome, and its merged entry only
when every sub-run is cacheable and no unit was skipped for lack of budget.
The fingerprint ledger dates every result, stored or not.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from ivy_lsp.core.ivy_run import IvyRunner, ServerInterpreter
from ivy_lsp.infra.progress import progress
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.tools import verification
from ivy_lsp.mcp.tools import verification_cache as vc
from tests.helpers.bgp_workspace import bgp_workspace, ledger_keys
from tests.helpers.clocks import SubRunClock
from tests.helpers.mcp_helpers import get_mcp_app
from tests.helpers.verify_runs import (
    IMPORTABLE_PATCH,
    check_run,
    checkable_isolate,
    checks_by_action,
    checks_by_isolate,
    ok_probe,
    refusal_run,
    timeout_run,
)
from tests.helpers.verify_tool import (
    fan_out_actions,
    payload_or_header,
    registered_verify,
    registered_verify_listing,
    seed_probe,
)

pytestmark = pytest.mark.unit


def _aborted_run(isolate):
    """A run that died without timing out and without refuting a check."""
    run = check_run(isolate, passed=0)
    run["success"] = False
    run["check_results"]["isolate_summary"] = []
    run["raw_output"] = ""
    return run


def _with_visible_cache(register, tmp_path, *args, **kwargs):
    """Register ivy_verify over a verify cache the test can read."""
    verify_cache, lock, in_flight = vc.create_cache()
    with patch.object(
        verification, "create_cache", return_value=(verify_cache, lock, in_flight)
    ):
        registered = register(tmp_path, *args, **kwargs)
    return registered, verify_cache


def _slots(cache):
    """Each stored entry's (isolate slot, action slot)."""
    return {(key[1], key[2]) for key in cache}


async def _verify_twice(ivy_verify, stub, **kwargs):
    with (
        patch.object(IvyRunner, "check", stub),
        patch.object(ServerInterpreter, "importable", return_value=True),
    ):
        first = payload_or_header(
            await ivy_verify(relative_path="entry.ivy", use_cache=True, **kwargs)
        )
        # The first run's record ages out (progress_retention), so the second
        # call reaches the verify cache, which these tests pin, and is not
        # answered from the record.
        progress.clear()
        second = payload_or_header(
            await ivy_verify(relative_path="entry.ivy", use_cache=True, **kwargs)
        )
    return first, second


# ---------------------------------------------------------------------------
# A single run
# ---------------------------------------------------------------------------


async def test_a_timed_out_run_is_run_again_rather_than_served(tmp_path):
    ivy_verify, _ = registered_verify_listing(tmp_path, ["iso_a"])
    stub = checks_by_isolate({"iso_a": timeout_run("iso_a")})

    first, second = await _verify_twice(ivy_verify, stub, isolate="iso_a")

    assert first["outcome"]["reason"] == "timeout"
    assert stub.await_count == 2, "the stored timeout answered the retry it advised"
    assert second["cached"] is False
    assert second["outcome"]["reason"] == "timeout"


async def test_an_aborted_run_is_run_again_rather_than_served(tmp_path):
    ivy_verify, _ = registered_verify_listing(tmp_path, ["iso_a"])
    stub = checks_by_isolate({"iso_a": _aborted_run("iso_a")})

    first, second = await _verify_twice(ivy_verify, stub, isolate="iso_a")

    assert first["outcome"]["reason"] == "aborted"
    assert stub.await_count == 2
    assert second["cached"] is False


@pytest.mark.parametrize(
    ("run", "status", "reason"),
    [
        (check_run("iso_a"), _outcome.PASS, None),
        (check_run("iso_a", passed=1, failed=1), _outcome.FAIL, "check_failed"),
    ],
    ids=["pass", "check_failed"],
)
async def test_a_verdict_on_the_model_is_still_served(tmp_path, run, status, reason):
    ivy_verify, _ = registered_verify_listing(tmp_path, ["iso_a"])
    stub = checks_by_isolate({"iso_a": run})

    _first, second = await _verify_twice(ivy_verify, stub, isolate="iso_a")

    assert stub.await_count == 1
    assert second["cached"] is True
    assert second["outcome"]["status"] == status
    assert second["outcome"].get("reason") == reason


async def test_an_unknown_action_is_still_served(tmp_path):
    ivy_verify, _ = registered_verify(tmp_path)
    stub = AsyncMock(return_value=refusal_run("nope"))

    _first, second = await _verify_twice(ivy_verify, stub, isolate="c", action="nope")

    assert stub.await_count == 1
    assert second["cached"] is True
    assert second["outcome"]["reason"] == "unknown_action"


async def test_a_timed_out_run_is_still_dated_in_the_ledger(tmp_path):
    proto, _src = bgp_workspace(tmp_path)
    mcp = get_mcp_app(workspace_root=str(tmp_path))
    stub = AsyncMock(return_value=timeout_run("c"))
    args = {
        "relative_path": "protocol-testing/bgp/bgp_tests/t.ivy",
        "isolate": "c",
        "use_cache": True,
    }
    with (
        patch("ivy_lsp.core.ivy_run.IvyRunner.check", stub),
        patch(IMPORTABLE_PATCH, return_value=True),
    ):
        await mcp.call_tool("ivy_verify", args)
        await mcp.call_tool("ivy_verify", args)

    assert stub.await_count == 2
    assert len(ledger_keys(proto)) == 2, "a result the cache refused went undated"


# ---------------------------------------------------------------------------
# An isolate fan-out
# ---------------------------------------------------------------------------


async def test_a_timed_out_isolate_keeps_the_fan_out_out_of_the_cache(tmp_path):
    (ivy_verify, _), cache = _with_visible_cache(
        registered_verify_listing, tmp_path, ["iso_a", "iso_b"]
    )
    stub = checks_by_isolate(
        {
            "iso_a": check_run("iso_a", passed=1, failed=1),
            "iso_b": timeout_run("iso_b"),
        }
    )
    with (
        patch.object(IvyRunner, "check", stub),
        patch.object(ServerInterpreter, "importable", return_value=True),
    ):
        data = payload_or_header(
            await ivy_verify(relative_path="entry.ivy", fan_out=True, use_cache=True)
        )

    # The refutation outranks the timeout in the fold, so the merged verdict
    # alone would look cacheable.
    assert data["outcome"]["status"] == _outcome.FAIL
    assert _slots(cache) == {("iso_a", None)}


async def test_a_skipped_isolate_keeps_the_fan_out_out_of_the_cache(tmp_path):
    (ivy_verify, _), cache = _with_visible_cache(
        registered_verify_listing, tmp_path, ["iso_a", "iso_b"]
    )
    clock = SubRunClock()
    stub = checks_by_isolate(
        {
            "iso_a": check_run("iso_a", passed=1, failed=1),
            "iso_b": check_run("iso_b"),
        },
        clock=clock,
        spend=100.0,
    )
    with (
        patch.object(IvyRunner, "check", stub),
        patch.object(verification, "time", clock),
        patch.object(ServerInterpreter, "importable", return_value=True),
    ):
        data = payload_or_header(
            await ivy_verify(
                relative_path="entry.ivy", fan_out=True, use_cache=True, timeout=100.0
            )
        )

    assert data["isolates_skipped"] == ["iso_b"]
    assert data["outcome"]["status"] == _outcome.FAIL
    assert _slots(cache) == {("iso_a", None)}


async def test_a_fan_out_whose_isolates_all_reached_a_verdict_is_cached(tmp_path):
    (ivy_verify, _), cache = _with_visible_cache(
        registered_verify_listing, tmp_path, ["iso_a", "iso_b"]
    )
    stub = checks_by_isolate(
        {"iso_a": check_run("iso_a"), "iso_b": check_run("iso_b", failed=1)}
    )
    with (
        patch.object(IvyRunner, "check", stub),
        patch.object(ServerInterpreter, "importable", return_value=True),
    ):
        await ivy_verify(relative_path="entry.ivy", fan_out=True, use_cache=True)

    assert _slots(cache) == {
        ("iso_a", None),
        ("iso_b", None),
        (vc.FAN_OUT_CACHE_SLOT, None),
    }


# ---------------------------------------------------------------------------
# An action fan-out
# ---------------------------------------------------------------------------


async def test_a_timed_out_action_keeps_the_action_fan_out_out_of_the_cache(tmp_path):
    probe_cache = vc.create_probe_cache()
    (ivy_verify, abs_path), cache = _with_visible_cache(
        registered_verify, tmp_path, probe_cache=probe_cache
    )
    await seed_probe(
        probe_cache, abs_path, ok_probe({"c": checkable_isolate("a", "b")})
    )
    stub = checks_by_action(
        {"a": check_run("c", passed=1, failed=1), "b": timeout_run("c")}
    )

    data = await fan_out_actions(ivy_verify, stub, use_cache=True)

    assert data["outcome"]["status"] == _outcome.FAIL
    assert _slots(cache) == {("c", "a")}
