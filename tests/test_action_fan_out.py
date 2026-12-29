"""ivy_verify's per-action fan-out: ``fan_out=True`` with ``isolate=I``.

Engine Landing 22, Slice B2. The spec is map #9's 33 ruling 5, Engine Landing
67 R1-R3 and R8, 22's user rulings P2 and P5, and the controller's Rulings 10,
13, 14, 16, 19, 20, 21, 23 and 24. These tests pin:

1. the action fold: one ``ivy_check`` run per public action of ``I``, folded
   with ``mode: "action_fan_out"`` and ``subject: I``; ``evidence.subjects``
   names the actions evaluated and ``unevaluated`` the actions the budget
   never reached; even an all-PASS fold carries the caveat;
2. the probe's time, taken out of ``timeout`` before the fair share is split,
   and a fresh cached probe reused with no probe run (Ruling 20);
3. every probe-level outcome: none runs a check, and none is cached or
   journalled. Each verdict reached without a run says ``no check ran`` in
   its warnings (Ruling 10). The two argument errors are bare argument
   errors, like every other one in the handler: no such warning, and no
   scope metadata (controller Ruling 23);
4. the journal row each sub-run writes, with its action and seed;
5. the keys: the fold under the merged key, each sub-run under its action's
   key, and a whole-isolate call never served the fold, nor the reverse;
6. R8's rank, in the isolate fold and the action fold alike;
7. ``isolate=""`` is no isolate (controller Ruling 24): ``fan_out=True`` takes
   the isolate fan-out, never the probe;
8. Ivy found missing before the probe, or by every action: the answer is the
   whole-file check's. Once an action has run, the results stay and the detail
   names what is missing.
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, patch

import pytest

from ivy_lsp.core.ivy_run import IvyRunner, ServerInterpreter
from ivy_lsp.infra.progress import progress
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.tools import verification
from ivy_lsp.mcp.tools import verification_cache as vc
from ivy_lsp.mcp.tools import verify_journal
from ivy_lsp.mcp.tools.verification_cache import ACTION_FAN_OUT_SLOT
from tests.helpers.bgp_workspace import active_bgp_workspace, bgp_workspace, ledger_keys
from tests.helpers.clocks import SubRunClock
from tests.helpers.leaving_ivy import (
    CHECK_REFUSAL,
    leaving_ivy,
    payload,
    verify_losing_ivy_before_any_run,
    verify_on,
    whole_file_refusal,
)
from tests.helpers.mcp_helpers import extract_text, get_mcp_app
from tests.helpers.verify_runs import (
    IMPORTABLE_PATCH,
    PROBE_PATCH,
    check_run,
    checkable_isolate,
    checks_by_action,
    crashed_isolate,
    failed_isolate,
    ok_probe,
    probe_status,
    refusal_run,
    skipped_isolate,
    timeout_run,
)
from tests.helpers.verify_tool import (
    fan_out_actions,
    no_probe,
    registered_verify,
    registered_with_probe,
    seed_probe,
)

pytestmark = pytest.mark.unit

_NOT_JOURNALLED = "verify_result not journalled: "
_NO_CHECK_RAN = _NOT_JOURNALLED + "no check ran"
_CAVEAT = "preserve the invariants; initialization and properties were not checked."


# ---------------------------------------------------------------------------
# 1. The action fold (33 r5, Ruling 21)
# ---------------------------------------------------------------------------


async def test_n_actions_with_one_unevaluated(tmp_path):
    """The plan's test: the budget runs out before the last action."""
    ivy_verify, _, _ = await registered_with_probe(
        tmp_path, {"c": checkable_isolate("a", "b", "z")}
    )
    clock = SubRunClock()
    stub = checks_by_action(
        {act: check_run("c") for act in ("a", "b", "z")}, clock=clock, spend=50.0
    )
    data = await fan_out_actions(ivy_verify, stub, clock=clock, timeout=100.0)

    assert [c.kwargs["action"] for c in stub.await_args_list] == ["a", "b"]
    out = data["outcome"]
    assert out["mode"] == "action_fan_out"
    assert out["subject"] == "c"
    assert out["evidence"]["subjects"] == ["a", "b"]
    assert out["evidence"]["unevaluated"] == ["z"]
    # Actions nobody checked cannot ride the PASS of the ones that ran.
    assert (out["status"], out["reason"]) == (_outcome.INCOMPLETE, "timeout")
    assert data["success"] is False
    assert data["fan_out"] is True
    assert data["actions"] == ["a", "b", "z"]
    assert data["actions_skipped"] == ["z"]
    _outcome.validate(out)


async def test_an_all_pass_fold_carries_the_caveat(tmp_path):
    """33 r5: even all-PASS is never an isolate verdict."""
    ivy_verify, _, _ = await registered_with_probe(
        tmp_path, {"c": checkable_isolate("a", "b")}
    )
    stub = checks_by_action({"a": check_run("c"), "b": check_run("c")})
    data = await fan_out_actions(ivy_verify, stub)

    out = data["outcome"]
    assert out["status"] == _outcome.PASS
    assert out["detail"] == f"the public actions of isolate c {_CAVEAT}"
    assert out["mode"] == "action_fan_out"
    assert out["subject"] == "c"
    assert out["evidence"]["subjects"] == ["a", "b"]
    assert out["evidence"]["unevaluated"] == []
    assert out["partial"] is False
    assert data["success"] is True
    _outcome.validate(out)


async def test_each_action_runs_in_the_isolate_with_the_calls_seed(tmp_path):
    """One run per public action, in the probe's order (33 r5, Ruling 16)."""
    ivy_verify, _, _ = await registered_with_probe(
        tmp_path, {"c": checkable_isolate("b", "a")}
    )
    stub = checks_by_action({"a": check_run("c"), "b": check_run("c")})
    await fan_out_actions(ivy_verify, stub, seed=7)

    calls = [c.kwargs for c in stub.await_args_list]
    assert [(c["isolate"], c["action"], c["seed"]) for c in calls] == [
        ("c", "a", 7),
        ("c", "b", 7),
    ]


async def test_a_refuted_action_fails_the_fold_and_names_the_action(tmp_path):
    ivy_verify, _, _ = await registered_with_probe(
        tmp_path, {"c": checkable_isolate("a", "b")}
    )
    stub = checks_by_action({"a": check_run("c"), "b": check_run("c", failed=1)})
    data = await fan_out_actions(ivy_verify, stub)

    out = data["outcome"]
    assert (out["status"], out["reason"]) == (_outcome.FAIL, "check_failed")
    assert out["detail"].startswith("the public actions of isolate c: ")
    assert "b: check_failed" in out["detail"]
    assert out["evidence"]["subjects"] == ["a", "b"]
    assert out["evidence"]["refuted"] == 1


async def test_an_action_that_reached_no_verdict_is_unevaluated(tmp_path):
    """A timed-out action evaluated nothing, so it is never a subject."""
    ivy_verify, _, _ = await registered_with_probe(
        tmp_path, {"c": checkable_isolate("a", "b")}
    )
    stub = checks_by_action({"a": check_run("c"), "b": timeout_run()})
    data = await fan_out_actions(ivy_verify, stub)

    out = data["outcome"]
    assert (out["status"], out["reason"]) == (_outcome.INCOMPLETE, "timeout")
    assert out["evidence"]["subjects"] == ["a"]
    assert out["evidence"]["unevaluated"] == ["b"]
    assert out["partial"] is True


async def test_the_action_fold_never_names_an_isolate_as_unevaluated(tmp_path):
    """Its ``unevaluated`` lists actions only: no ``this``, no isolate name."""
    ivy_verify, _, _ = await registered_with_probe(
        tmp_path, {"c": checkable_isolate("a")}
    )
    run = check_run("c")
    # The run listed another isolate it never evaluated.
    run["check_results"]["isolate_summary"].append(
        {"name": "other", "passed": 0, "failed": 0, "by_type": {}}
    )
    data = await fan_out_actions(ivy_verify, checks_by_action({"a": run}))
    out = data["outcome"]
    assert (out["status"], out["mode"]) == (_outcome.PASS, "action_fan_out")
    assert out["evidence"]["subjects"] == ["a"]
    assert out["evidence"]["unevaluated"] == []


# ---------------------------------------------------------------------------
# 2. The probe's time (R3) and a fresh cached probe (Ruling 20)
# ---------------------------------------------------------------------------


async def test_the_probe_time_is_taken_out_of_timeout_before_the_fair_share(tmp_path):
    ivy_verify, _ = registered_verify(tmp_path)
    clock = SubRunClock()

    async def _probe_run(*_args, **_kwargs):
        clock.t += 40.0
        return ok_probe({"c": checkable_isolate("a", "b")})

    probe_stub = AsyncMock(side_effect=_probe_run)
    stub = checks_by_action(
        {"a": check_run("c"), "b": check_run("c")}, clock=clock, spend=10.0
    )
    data = await fan_out_actions(
        ivy_verify, stub, probe_stub, clock=clock, timeout=100.0
    )

    # The probe is the budget's first consumer: it may use all of it.
    assert probe_stub.await_count == 1
    assert probe_stub.await_args.kwargs["timeout"] == pytest.approx(100.0)
    budgets = [c.kwargs["timeout"] for c in stub.await_args_list]
    assert budgets == [pytest.approx(30.0), pytest.approx(50.0)]
    assert data["action_budgets"] == {
        "a": pytest.approx(30.0),
        "b": pytest.approx(50.0),
    }
    assert data["probe_seconds"] == pytest.approx(40.0)


async def test_a_fresh_cached_probe_is_reused_with_no_probe_run(tmp_path):
    ivy_verify, _, _ = await registered_with_probe(
        tmp_path, {"c": checkable_isolate("a", "b")}
    )
    clock = SubRunClock()
    probe_stub = no_probe()
    stub = checks_by_action({"a": check_run("c"), "b": check_run("c")})
    data = await fan_out_actions(
        ivy_verify, stub, probe_stub, clock=clock, timeout=100.0
    )

    assert probe_stub.await_count == 0
    budgets = [c.kwargs["timeout"] for c in stub.await_args_list]
    assert budgets == [pytest.approx(50.0), pytest.approx(100.0)]
    assert data["probe_seconds"] == 0.0


async def test_a_stale_cached_probe_is_run_again(tmp_path):
    ivy_verify, abs_path, _ = await registered_with_probe(
        tmp_path, {"c": checkable_isolate("old")}
    )
    with open(abs_path, "a", encoding="utf-8") as handle:
        handle.write("type t\n")
    probe_stub = AsyncMock(return_value=ok_probe({"c": checkable_isolate("new")}))
    stub = checks_by_action({"new": check_run("c")})
    data = await fan_out_actions(ivy_verify, stub, probe_stub)

    assert probe_stub.await_count == 1
    assert [c.kwargs["action"] for c in stub.await_args_list] == ["new"]
    assert data["outcome"]["status"] == _outcome.PASS


async def test_the_fan_outs_probe_is_cached_for_a_later_per_action_call(tmp_path):
    """R2: the fan-out caches its probe, which a later action= call reads."""
    ivy_verify, _ = registered_verify(tmp_path)
    probe_stub = AsyncMock(return_value=ok_probe({"c": checkable_isolate("a")}))
    await fan_out_actions(
        ivy_verify, checks_by_action({"a": check_run("c")}), probe_stub
    )

    stub = checks_by_action({})
    with (
        patch.object(IvyRunner, "check", stub),
        patch.object(ServerInterpreter, "importable", return_value=True),
    ):
        refused = await ivy_verify(relative_path="entry.ivy", isolate="c", action="z")
    refused = getattr(refused, "structuredContent", refused)
    assert refused["success"] is False
    assert "action='z'" in refused["message"]
    assert stub.await_count == 0


# ---------------------------------------------------------------------------
# 3. Probe-level outcomes: no check ran (R3, Rulings 10, 13, 14, P5)
# ---------------------------------------------------------------------------


async def _probe_level(tmp_path, probe, *, cached=False, argument_error=False):
    """Run one probe-level outcome twice; return the payloads and the stubs.

    The second call proves nothing was cached and that the in-flight slot was
    released: a leaked slot would hold it in the 60-second dedup poll. A
    verdict reached with no run says ``no check ran`` (Ruling 10). An argument
    error (``argument_error=True``) is the handler's bare ``error_response``,
    without that warning (controller Ruling 23).
    """
    if cached:
        cache = vc.create_probe_cache()
        ivy_verify, abs_path = registered_verify(tmp_path, probe_cache=cache)
        await seed_probe(cache, abs_path, probe)
        probe_stub = no_probe()
    else:
        ivy_verify, _ = registered_verify(tmp_path)
        probe_stub = AsyncMock(return_value=probe)
    stub = checks_by_action({})
    kwargs = {"protocol": "bgp", "use_cache": True}
    with patch.object(
        verify_journal, "journal_verify_result", return_value=[]
    ) as journal:
        first = await asyncio.wait_for(
            fan_out_actions(ivy_verify, stub, probe_stub, **kwargs), 5
        )
        second = await asyncio.wait_for(
            fan_out_actions(ivy_verify, stub, probe_stub, **kwargs), 5
        )
    assert stub.await_count == 0, "a check ran"
    assert journal.call_count == 0, "a verify_result row was written"
    for data in (first, second):
        assert data["success"] is False
        assert data.get("cached") is not True
        warnings = data.get("warnings", [])
        if argument_error:
            assert not any(w.startswith(_NOT_JOURNALLED) for w in warnings), warnings
            assert "fan_out" not in data
        else:
            assert any(w.startswith(_NO_CHECK_RAN) for w in warnings), warnings
    return first, probe_stub


def _assert_fold_envelope(out, status, reason):
    assert (out["status"], out["reason"]) == (status, reason)
    assert out["mode"] == "action_fan_out"
    assert out["subject"] == "c"
    assert out["evidence"]["subjects"] == [] or status == _outcome.FAIL
    _outcome.validate(out)


async def test_a_probe_timeout_is_incomplete_timeout(tmp_path):
    data, probe_stub = await _probe_level(
        tmp_path,
        probe_status("timeout", "the public-action probe did not finish: Timed out"),
    )
    out = data["outcome"]
    _assert_fold_envelope(out, _outcome.INCOMPLETE, "timeout")
    assert "public-action probe used the budget" in out["detail"]
    assert out["evidence"]["evaluated"] == 0
    assert out["partial"] is True
    assert probe_stub.await_count == 2, "a failed probe was cached"


async def test_an_ok_probe_that_used_the_budget_leaves_every_action_unevaluated(
    tmp_path,
):
    ivy_verify, _ = registered_verify(tmp_path)
    clock = SubRunClock()

    async def _probe_run(*_args, **_kwargs):
        clock.t += 100.0
        return ok_probe({"c": checkable_isolate("a", "b")})

    stub = checks_by_action({})
    with patch.object(
        verify_journal, "journal_verify_result", return_value=[]
    ) as journal:
        data = await fan_out_actions(
            ivy_verify,
            stub,
            AsyncMock(side_effect=_probe_run),
            clock=clock,
            timeout=100.0,
            protocol="bgp",
        )
    out = data["outcome"]
    _assert_fold_envelope(out, _outcome.INCOMPLETE, "timeout")
    assert out["evidence"]["unevaluated"] == ["a", "b"]
    assert "public-action probe used the budget" in out["detail"]
    assert stub.await_count == 0
    assert journal.call_count == 0
    assert any(w.startswith(_NO_CHECK_RAN) for w in data["warnings"])


@pytest.mark.parametrize(
    "diagnostics",
    [
        [],
        [
            {
                "file": "entry.ivy",
                "line": 3,
                "severity": "error",
                "message": "undefined: frob",
                "source": "ivy_check",
            }
        ],
    ],
)
async def test_a_probe_load_failure_is_fail_diagnostic_error(tmp_path, diagnostics):
    """P5: the word ivy_verify gives a file that fails to load."""
    data, probe_stub = await _probe_level(
        tmp_path,
        probe_status(
            "load_failed",
            "the public-action probe stopped on Ivy's error: undefined: frob",
            diagnostics,
        ),
    )
    out = data["outcome"]
    _assert_fold_envelope(out, _outcome.FAIL, "diagnostic_error")
    assert "frob" in out["detail"]
    assert out["detail"].startswith("the public actions of isolate c: ")
    assert data["diagnostics"] and data["diagnostics"][0]["severity"] == "error"
    assert probe_stub.await_count == 2


async def test_an_unparseable_probe_is_error_internal_error(tmp_path):
    """Ruling 13: a tool fault, carrying the probe's message."""
    message = "the public-action probe printed no result line (exit 1)"
    data, probe_stub = await _probe_level(
        tmp_path, probe_status("unparseable", message)
    )
    out = data["outcome"]
    _assert_fold_envelope(out, _outcome.ERROR, "internal_error")
    assert message in out["detail"]
    assert probe_stub.await_count == 2


async def test_an_isolate_the_probe_does_not_list_is_an_argument_error(tmp_path):
    """Ruling 14: named as isolate=, listing the probe's isolates."""
    data, _ = await _probe_level(
        tmp_path,
        ok_probe({"this": checkable_isolate("a"), "d": checkable_isolate("b")}),
        cached=True,
        argument_error=True,
    )
    assert "isolate='c'" in data["message"]
    assert "d, this" in data["message"]


async def test_a_skipped_isolate_is_an_argument_error_quoting_why(tmp_path):
    """R3, with Ruling 6's method: named as isolate=, quoting skip_detail."""
    detail = "isolate c is checked by the mc method, never per action"
    data, _ = await _probe_level(
        tmp_path,
        ok_probe({"c": skipped_isolate("method", detail)}),
        cached=True,
        argument_error=True,
    )
    assert "isolate='c'" in data["message"]
    assert detail in data["message"]


@pytest.mark.parametrize(
    "error",
    [
        "error: cannot create isolate c: frob",
        "ivy.logic.SortError: frob",
        "ivy.logic.SortError",
    ],
    ids=["an-ivy-error", "another-class-of-ivys", "a-class-with-no-message"],
)
async def test_an_isolate_the_probe_could_not_create_is_fail_diagnostic_error(
    tmp_path, error
):
    """P5, for the requested isolate's own error entry."""
    data, _ = await _probe_level(
        tmp_path, ok_probe({"c": failed_isolate(error)}), cached=True
    )
    out = data["outcome"]
    _assert_fold_envelope(out, _outcome.FAIL, "diagnostic_error")
    assert out["detail"].endswith(f"could not create the isolate: {error}")
    assert [diag["message"] for diag in data["diagnostics"]] == [error]
    assert out["detail"].startswith("the public actions of isolate c: ")


async def test_an_isolate_ivy_died_on_is_error_ivy_crashed(tmp_path):
    """As a plain check of it reads, and each call asks Ivy again."""
    probe = ok_probe(
        {"c": crashed_isolate("KeyError: 'x'"), "d": checkable_isolate("go")}
    )
    data, probe_stub = await _probe_level(tmp_path, probe)
    out = data["outcome"]
    _assert_fold_envelope(out, _outcome.ERROR, "ivy_crashed")
    assert out["detail"] == "the public actions of isolate c: KeyError: 'x'"
    assert data["diagnostics"] == []
    assert probe_stub.await_count == 2, "a crash was kept"


async def test_an_isolate_with_no_public_action_is_error_model_unavailable(tmp_path):
    """33 r5, R3: there is nothing to check."""
    data, _ = await _probe_level(
        tmp_path, ok_probe({"c": checkable_isolate()}), cached=True
    )
    out = data["outcome"]
    _assert_fold_envelope(out, _outcome.ERROR, "model_unavailable")
    assert out["partial"] is False


async def test_action_with_fan_out_is_still_refused(tmp_path):
    """P2 (B1's), kept: the two requests contradict each other."""
    ivy_verify, _, _ = await registered_with_probe(
        tmp_path, {"c": checkable_isolate("a")}
    )
    stub = checks_by_action({})
    data = await fan_out_actions(ivy_verify, stub, action="a")
    assert data["success"] is False
    assert "action=" in data["message"] and "fan_out=" in data["message"]
    assert stub.await_count == 0


# ---------------------------------------------------------------------------
# 4. The journal: one row per sub-run, carrying its action (Ruling 4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "seed, extra",
    [(None, {}), (5, {"seed": 5})],
)
async def test_each_sub_run_journals_its_action(tmp_path, seed, extra):
    import yaml

    state = active_bgp_workspace(tmp_path)
    mcp = get_mcp_app(workspace_root=str(tmp_path))
    args = {
        "relative_path": "protocol-testing/bgp/bgp_tests/t.ivy",
        "isolate": "c",
        "fan_out": True,
        "protocol": "bgp",
        "use_cache": False,
    }
    if seed is not None:
        args["seed"] = seed
    with (
        patch(
            "ivy_lsp.core.ivy_run.IvyRunner.check",
            checks_by_action({"a": check_run("c"), "b": check_run("c", failed=1)}),
        ),
        patch(IMPORTABLE_PATCH, return_value=True),
        patch(
            PROBE_PATCH,
            AsyncMock(return_value=ok_probe({"c": checkable_isolate("a", "b")})),
        ),
    ):
        data = json.loads(extract_text(await mcp.call_tool("ivy_verify", args)))
    with open(state / "workflow-journal.yaml") as handle:
        entries = yaml.safe_load(handle)
    assert [e["payload"] for e in entries] == [
        {"status": "PASS", "isolate": "c", "action": "a", **extra},
        {
            "status": "FAIL",
            "isolate": "c",
            "reason": "check_failed",
            "action": "b",
            **extra,
        },
    ]
    # The merged result carries every sub-run's row id.
    assert data["journal_event_ids"] == [e["event_id"] for e in entries]
    assert data["outcome"]["mode"] == "action_fan_out"


# ---------------------------------------------------------------------------
# 5. The keys (B1's hand-off: re-key the fold; 67 R5)
# ---------------------------------------------------------------------------


async def _with_cache(tmp_path, isolates):
    """Register over a visible verify cache and a fresh cached probe."""
    verify_cache, lock, in_flight = vc.create_cache()
    probe_cache = vc.create_probe_cache()
    with patch.object(
        verification, "create_cache", return_value=(verify_cache, lock, in_flight)
    ):
        ivy_verify, abs_path = registered_verify(tmp_path, probe_cache=probe_cache)
    await seed_probe(probe_cache, abs_path, ok_probe(isolates))
    return ivy_verify, abs_path, verify_cache


async def test_the_fold_is_cached_under_the_merged_key_and_a_repeat_is_a_hit(tmp_path):
    ivy_verify, abs_path, cache = await _with_cache(
        tmp_path, {"c": checkable_isolate("a", "b")}
    )
    stub = checks_by_action({"a": check_run("c"), "b": check_run("c")})
    first = await fan_out_actions(ivy_verify, stub, use_cache=True, seed=3)
    assert first["cached"] is False

    assert (abs_path, "c", ACTION_FAN_OUT_SLOT, 3) in cache
    assert (abs_path, "c", "a", 3) in cache
    assert (abs_path, "c", "b", 3) in cache
    assert (abs_path, "c", None, 3) not in cache

    stub.reset_mock()
    # The first run's record ages out (progress_retention), so the repeat
    # reaches the verify cache, which this test pins, and is not answered
    # from the record.
    progress.clear()
    again = await fan_out_actions(ivy_verify, stub, use_cache=True, seed=3)
    assert again["cached"] is True
    assert stub.await_count == 0
    assert again["outcome"]["mode"] == "action_fan_out"
    assert again["outcome"]["status"] == _outcome.PASS


async def test_the_fold_is_dated_under_its_merged_ledger_key(tmp_path):
    """One ledger record per call, for the merged key (B1's Interfaces for E)."""
    proto, src = bgp_workspace(tmp_path)
    mcp = get_mcp_app(workspace_root=str(tmp_path))
    with (
        patch(
            "ivy_lsp.core.ivy_run.IvyRunner.check",
            checks_by_action({"a": check_run("c"), "b": check_run("c")}),
        ),
        patch(IMPORTABLE_PATCH, return_value=True),
        patch(
            PROBE_PATCH,
            AsyncMock(return_value=ok_probe({"c": checkable_isolate("a", "b")})),
        ),
    ):
        await mcp.call_tool(
            "ivy_verify",
            {
                "relative_path": "protocol-testing/bgp/bgp_tests/t.ivy",
                "isolate": "c",
                "fan_out": True,
                "seed": 5,
            },
        )
    assert ledger_keys(proto) == [f"{src}\x00c\x00{ACTION_FAN_OUT_SLOT}\x005"]


async def test_a_sub_run_entry_serves_a_later_per_action_call(tmp_path):
    ivy_verify, _, _ = await _with_cache(tmp_path, {"c": checkable_isolate("a", "b")})
    stub = checks_by_action({"a": check_run("c"), "b": check_run("c")})
    await fan_out_actions(ivy_verify, stub, use_cache=True)

    stub.reset_mock()
    with (
        patch.object(IvyRunner, "check", stub),
        patch.object(ServerInterpreter, "importable", return_value=True),
    ):
        hit = await ivy_verify(
            relative_path="entry.ivy", isolate="c", action="a", use_cache=True
        )
    hit = getattr(hit, "structuredContent", hit)
    assert hit["cached"] is True
    assert stub.await_count == 0
    assert hit["outcome"]["mode"] == _outcome.ACTION_MODE
    assert hit["outcome"]["subject"] == "a"


async def test_a_whole_isolate_call_is_never_served_the_fold(tmp_path):
    ivy_verify, abs_path, cache = await _with_cache(
        tmp_path, {"c": checkable_isolate("a")}
    )
    fold = await fan_out_actions(
        ivy_verify, checks_by_action({"a": check_run("c")}), use_cache=True
    )
    # The premise: a fold is cached, so a miss below is the key's doing.
    assert fold["outcome"]["mode"] == "action_fan_out"
    assert (abs_path, "c", ACTION_FAN_OUT_SLOT, 0) in cache

    stub = AsyncMock(return_value=check_run("c"))
    with (
        patch.object(IvyRunner, "check", stub),
        patch.object(ServerInterpreter, "importable", return_value=True),
    ):
        whole = await ivy_verify(relative_path="entry.ivy", isolate="c", use_cache=True)
    whole = getattr(whole, "structuredContent", whole)
    assert whole["cached"] is False
    assert stub.await_count == 1
    assert stub.await_args.kwargs["action"] is None
    assert whole["outcome"].get("mode") is None


async def test_a_fan_out_call_is_never_served_the_whole_isolate_entry(tmp_path):
    ivy_verify, _, _ = await _with_cache(tmp_path, {"c": checkable_isolate("a")})
    with (
        patch.object(IvyRunner, "check", AsyncMock(return_value=check_run("c"))),
        patch.object(ServerInterpreter, "importable", return_value=True),
    ):
        await ivy_verify(relative_path="entry.ivy", isolate="c", use_cache=True)

    stub = checks_by_action({"a": check_run("c")})
    data = await fan_out_actions(ivy_verify, stub, use_cache=True)
    assert data["cached"] is False
    assert [c.kwargs["action"] for c in stub.await_args_list] == ["a"]
    assert data["fan_out"] is True
    assert data["outcome"]["mode"] == "action_fan_out"


# ---------------------------------------------------------------------------
# 6. R8: FAIL > ERROR > INCOMPLETE > VACUOUS > PASS, in both folds
# ---------------------------------------------------------------------------


def _fail(subject):
    return _outcome.make(
        "ivy_verify",
        _outcome.FAIL,
        reason="check_failed",
        detail="1 of 1 check(s) refuted",
        evidence_=_outcome.evidence(
            "checks", evaluated=1, refuted=1, subjects=[subject]
        ),
    )


def _error():
    return _outcome.make(
        "ivy_verify",
        _outcome.ERROR,
        reason="unknown_action",
        detail="x is not an exported action of any isolate",
        evidence_=_outcome.evidence("checks"),
    )


def _incomplete():
    return _outcome.make(
        "ivy_verify",
        _outcome.INCOMPLETE,
        reason="timeout",
        detail="run timeout",
        evidence_=_outcome.evidence("checks"),
        partial=True,
    )


def _labelled(out, action):
    return _outcome.label_action_scoped(out, action=action, isolate="c")


@pytest.mark.parametrize("reverse", [False, True])
def test_the_isolate_fold_ranks_a_fail_over_a_neighbours_error(reverse):
    runs = [("a", _error()), ("b", _fail("b"))]
    out = verification._fold_fan_out_outcome(runs[::-1] if reverse else runs, [])
    assert (out["status"], out["reason"]) == (_outcome.FAIL, "check_failed")


@pytest.mark.parametrize("reverse", [False, True])
def test_the_isolate_fold_ranks_an_error_over_a_neighbours_incomplete(reverse):
    runs = [("a", _incomplete()), ("b", _error())]
    out = verification._fold_fan_out_outcome(runs[::-1] if reverse else runs, [])
    assert (out["status"], out["reason"]) == (_outcome.ERROR, "unknown_action")
    assert out["partial"] is False


@pytest.mark.parametrize("reverse", [False, True])
def test_the_action_fold_ranks_a_fail_over_a_neighbours_error(reverse):
    runs = [("a", _labelled(_error(), "a")), ("b", _labelled(_fail("c"), "b"))]
    out = verification._fold_action_fan_out_outcome(
        "c", runs[::-1] if reverse else runs, []
    )
    assert (out["status"], out["reason"]) == (_outcome.FAIL, "check_failed")
    assert out["mode"] == "action_fan_out"


@pytest.mark.parametrize("reverse", [False, True])
def test_the_action_fold_ranks_an_error_over_a_neighbours_incomplete(reverse):
    runs = [("a", _labelled(_incomplete(), "a")), ("b", _labelled(_error(), "b"))]
    out = verification._fold_action_fan_out_outcome(
        "c", runs[::-1] if reverse else runs, []
    )
    assert (out["status"], out["reason"]) == (_outcome.ERROR, "unknown_action")
    assert sorted(out["evidence"]["unevaluated"]) == ["a", "b"]


async def test_through_the_tool_an_actions_refutation_beats_anothers_error(tmp_path):
    """The real route: an ERROR unknown_action run beside a refuted one."""
    ivy_verify, _, _ = await registered_with_probe(
        tmp_path, {"c": checkable_isolate("a", "b")}
    )
    stub = checks_by_action({"a": refusal_run("a"), "b": check_run("c", failed=1)})
    data = await fan_out_actions(ivy_verify, stub)
    out = data["outcome"]
    assert (out["status"], out["reason"]) == (_outcome.FAIL, "check_failed")
    assert "a: unknown_action" in out["detail"]
    assert out["evidence"]["unevaluated"] == ["a"]
    assert out["evidence"]["subjects"] == ["b"]


def test_the_rank_table_runs_from_fail_to_pass():
    rank = verification._STATUS_RANK
    order = [
        _outcome.FAIL,
        _outcome.ERROR,
        _outcome.INCOMPLETE,
        _outcome.VACUOUS,
        _outcome.PASS,
    ]
    assert sorted(rank, key=rank.__getitem__) == order


# ---------------------------------------------------------------------------
# 7. isolate="" is no isolate (controller Ruling 24)
# ---------------------------------------------------------------------------


async def test_an_empty_isolate_takes_the_isolate_fan_out_exactly_as_none(tmp_path):
    """``fan_out=True, isolate=""`` is the isolate fan-out: it is no isolate.

    Both read the same fresh cached probe, so neither runs one.
    """
    listing = {
        "iso_a": checkable_isolate("iso_a.go"),
        "iso_b": checkable_isolate("iso_b.go"),
        "this": checkable_isolate("iso_a.go", "iso_b.go"),
    }
    ivy_verify, _, _ = await registered_with_probe(tmp_path, listing)
    seen = {}
    for isolate in ("", None):
        # Each call alone: inside progress_retention the second is the
        # first's same call, answered with no run.
        progress.clear()
        stub = AsyncMock(side_effect=lambda **kw: check_run(kw["isolate"]))
        probe_stub = no_probe()
        data = await fan_out_actions(ivy_verify, stub, probe_stub, isolate=isolate)
        assert probe_stub.await_count == 0, f"isolate={isolate!r} ran the probe"
        seen[isolate] = (
            [(c.kwargs["isolate"], c.kwargs["action"]) for c in stub.await_args_list],
            data["isolates"],
            data["outcome"]["mode"],
            data["outcome"]["status"],
        )
    assert seen[""] == seen[None]
    assert seen[None] == (
        [("iso_a", None), ("iso_b", None)],
        ["iso_a", "iso_b"],
        "fan_out",
        _outcome.PASS,
    )

    # One key, too: on a fresh handler (an empty cache), an isolate="" fan-out
    # answers a later isolate=None one.
    ivy_verify, _, _ = await registered_with_probe(tmp_path, listing)
    stub = AsyncMock(side_effect=lambda **kw: check_run(kw["isolate"]))
    # A fresh table too: the loop's last run is this call's same call.
    progress.clear()
    first = await fan_out_actions(ivy_verify, stub, isolate="", use_cache=True)
    # The first run's record ages out (progress_retention), so the second call
    # reaches the verify cache, which this half pins.
    progress.clear()
    hit = await fan_out_actions(ivy_verify, stub, isolate=None, use_cache=True)
    assert first["cached"] is False
    assert hit["cached"] is True
    assert stub.await_count == 2


# ---------------------------------------------------------------------------
# 8. Ivy going missing during the call
# ---------------------------------------------------------------------------


async def test_ivy_gone_before_the_probe_answers_as_the_whole_file_check(tmp_path):
    """Every Ivy module is gone; a later call runs at once, Ivy back."""
    interpreter = leaving_ivy({"c": checkable_isolate("a", "b")})
    ivy_verify = verify_on(interpreter, tmp_path / "parts")
    call = {"fan_out": True, "isolate": "c"}

    data = await verify_losing_ivy_before_any_run(ivy_verify, interpreter, **call)

    assert interpreter.calls == [], "the probe started without Ivy"
    assert (data["outcome"]["status"], data["outcome"]["reason"]) == (
        _outcome.ERROR,
        "environment_missing",
    )
    assert data["message"] == CHECK_REFUSAL
    assert data == await whole_file_refusal(tmp_path / "whole")

    interpreter.missing.clear()
    again = payload(
        await asyncio.wait_for(ivy_verify(relative_path="entry.ivy", **call), 5)
    )
    assert again["outcome"]["status"] == _outcome.PASS


async def test_ivy_gone_before_every_action_answers_as_the_whole_file_check(tmp_path):
    """Nothing is stored, dated or journalled; a later call runs, Ivy back."""
    interpreter = leaving_ivy({"c": checkable_isolate("a", "b")}, after=1)
    ivy_verify = verify_on(interpreter, tmp_path / "parts")
    call = {"relative_path": "entry.ivy", "fan_out": True, "isolate": "c"}
    call["use_cache"] = True

    with (
        patch.object(
            verify_journal, "journal_verify_result", return_value=[]
        ) as journal,
        patch.object(verification, "_record_fingerprint") as dated,
    ):
        data = payload(await ivy_verify(**call))

    assert [run.name for run in interpreter.calls] == ["public_action_probe"]
    assert data == await whole_file_refusal(tmp_path / "whole")
    assert (journal.call_count, dated.call_count) == (0, 0)

    interpreter.missing.clear()
    again = payload(await asyncio.wait_for(ivy_verify(**call), 5))
    assert not again.get("cached")
    assert again["outcome"]["status"] == _outcome.PASS


async def test_ivy_gone_after_an_action_keeps_its_result_and_says_so(tmp_path):
    interpreter = leaving_ivy({"c": checkable_isolate("a", "b", "z")}, after=2)
    ivy_verify = verify_on(interpreter, tmp_path / "parts")

    data = payload(
        await ivy_verify(relative_path="entry.ivy", fan_out=True, isolate="c")
    )

    out = data["outcome"]
    assert (out["status"], out["reason"]) == (_outcome.INCOMPLETE, "aborted")
    assert out["detail"] == (
        f"the public actions of isolate c: b: aborted; z: aborted; {CHECK_REFUSAL}"
    )
    assert out["evidence"]["subjects"] == ["a"]
    assert out["evidence"]["unevaluated"] == ["b", "z"]
    assert data["check_results"]["passed"] == 1
    assert [row["status"] for row in data["runs"]] == ["PASS"] + ["INCOMPLETE"] * 2


async def test_a_refuted_action_still_wins_once_ivy_is_gone(tmp_path):
    interpreter = leaving_ivy(
        {"c": checkable_isolate("a", "b")}, after=2, failing={"a"}
    )
    ivy_verify = verify_on(interpreter, tmp_path / "parts")

    data = payload(
        await ivy_verify(relative_path="entry.ivy", fan_out=True, isolate="c")
    )

    out = data["outcome"]
    assert (out["status"], out["reason"]) == (_outcome.FAIL, "check_failed")
    assert out["detail"].endswith(CHECK_REFUSAL)
