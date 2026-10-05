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
   the isolate fan-out, never the probe.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.tools import verification
from ivy_lsp.mcp.tools import verification_cache as vc
from ivy_lsp.mcp.tools import verify_journal
from ivy_lsp.mcp.tools.verification_cache import ACTION_FAN_OUT_SLOT
from tests.helpers.mcp_helpers import extract_text, get_mcp_app
from tests.test_per_action_verify import (
    _IMPORTABLE_PATCH,
    _active_bgp_workspace,
    _bgp_workspace,
    _check_run,
    _checkable,
    _failed,
    _ledger_keys,
    _probe,
    _refusal_run,
    _register,
    _seed_probe,
    _skipped,
)

pytestmark = pytest.mark.unit

_PROBE_PATCH = "ivy_lsp.mcp.tools.verification_cache.probe_public_actions"
_NOT_JOURNALLED = "verify_result not journalled: "
_NO_CHECK_RAN = _NOT_JOURNALLED + "no check ran"
_CAVEAT = "preserve the invariants; initialization and properties were not checked."


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


class _Clock:
    """A monotonic clock the stubs advance by hand."""

    def __init__(self) -> None:
        self.t = 0.0

    def monotonic(self) -> float:
        return self.t


def _timeout_run(isolate="c"):
    """A ``run_ivy_check`` result for a run that never finished."""
    return {
        "success": False,
        "timed_out": True,
        "diagnostics": [],
        "diagnostic_count": 0,
        "error_summary": f"Timed out. isolate {isolate}",
        "check_results": {
            "total": 0,
            "passed": 0,
            "failed": 0,
            "isolate_summary": [],
            "failed_checks": [],
        },
        "raw_output": "",
        "duration_seconds": 0.02,
    }


def _by_action(results, clock=None, spend=0.0):
    """A ``shared_ivy_check`` stub dispatching on the ``action`` kwarg."""

    async def _run(**kwargs):
        if clock is not None:
            clock.t += spend
        return results[kwargs["action"]]

    return AsyncMock(side_effect=_run)


def _no_probe():
    """A probe stub that must never run: a fresh cached probe answers."""
    return AsyncMock(side_effect=AssertionError("the probe ran"))


def _probe_status(status, message, diagnostics=()):
    """A non-``ok`` result of ``probe_public_actions``."""
    return {
        "status": status,
        "isolates": {},
        "message": message,
        "diagnostics": list(diagnostics),
        "duration_seconds": 0.1,
        "raw_output_tail": "",
    }


async def _fan_out(ivy_verify, stub, probe_stub=None, clock=None, **kwargs):
    """Call ``ivy_verify(fan_out=True, isolate="c")`` with the stubs in place."""
    kwargs.setdefault("isolate", "c")
    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(verification, "ivy_entry_importable", return_value=True),
        patch(_PROBE_PATCH, probe_stub if probe_stub is not None else _no_probe()),
    ):
        if clock is None:
            result = await ivy_verify(relative_path="entry.ivy", fan_out=True, **kwargs)
        else:
            with patch.object(verification, "time", clock):
                result = await ivy_verify(
                    relative_path="entry.ivy", fan_out=True, **kwargs
                )
    return getattr(result, "structuredContent", result)


async def _registered_with_probe(tmp_path, isolates):
    """ivy_verify over a file whose fresh cached probe lists *isolates*."""
    cache = vc.create_probe_cache()
    ivy_verify, abs_path = _register(tmp_path, probe_cache=cache)
    await _seed_probe(cache, abs_path, _probe(isolates))
    return ivy_verify, abs_path, cache


# ---------------------------------------------------------------------------
# 1. The action fold (33 r5, Ruling 21)
# ---------------------------------------------------------------------------


async def test_n_actions_with_one_unevaluated(tmp_path):
    """The plan's test: the budget runs out before the last action."""
    ivy_verify, _, _ = await _registered_with_probe(
        tmp_path, {"c": _checkable("a", "b", "z")}
    )
    clock = _Clock()
    stub = _by_action(
        {act: _check_run("c") for act in ("a", "b", "z")}, clock=clock, spend=50.0
    )
    data = await _fan_out(ivy_verify, stub, clock=clock, timeout=100.0)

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
    ivy_verify, _, _ = await _registered_with_probe(
        tmp_path, {"c": _checkable("a", "b")}
    )
    stub = _by_action({"a": _check_run("c"), "b": _check_run("c")})
    data = await _fan_out(ivy_verify, stub)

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
    ivy_verify, _, _ = await _registered_with_probe(
        tmp_path, {"c": _checkable("b", "a")}
    )
    stub = _by_action({"a": _check_run("c"), "b": _check_run("c")})
    await _fan_out(ivy_verify, stub, seed=7)

    calls = [c.kwargs for c in stub.await_args_list]
    assert [(c["isolate"], c["action"], c["seed"]) for c in calls] == [
        ("c", "a", 7),
        ("c", "b", 7),
    ]


async def test_a_refuted_action_fails_the_fold_and_names_the_action(tmp_path):
    ivy_verify, _, _ = await _registered_with_probe(
        tmp_path, {"c": _checkable("a", "b")}
    )
    stub = _by_action({"a": _check_run("c"), "b": _check_run("c", failed=1)})
    data = await _fan_out(ivy_verify, stub)

    out = data["outcome"]
    assert (out["status"], out["reason"]) == (_outcome.FAIL, "check_failed")
    assert out["detail"].startswith("the public actions of isolate c: ")
    assert "b: check_failed" in out["detail"]
    assert out["evidence"]["subjects"] == ["a", "b"]
    assert out["evidence"]["refuted"] == 1


async def test_an_action_that_reached_no_verdict_is_unevaluated(tmp_path):
    """A timed-out action evaluated nothing, so it is never a subject."""
    ivy_verify, _, _ = await _registered_with_probe(
        tmp_path, {"c": _checkable("a", "b")}
    )
    stub = _by_action({"a": _check_run("c"), "b": _timeout_run()})
    data = await _fan_out(ivy_verify, stub)

    out = data["outcome"]
    assert (out["status"], out["reason"]) == (_outcome.INCOMPLETE, "timeout")
    assert out["evidence"]["subjects"] == ["a"]
    assert out["evidence"]["unevaluated"] == ["b"]
    assert out["partial"] is True


async def test_the_action_fold_never_names_an_isolate_as_unevaluated(tmp_path):
    """Its ``unevaluated`` lists actions only: no ``this``, no isolate name."""
    ivy_verify, _, _ = await _registered_with_probe(tmp_path, {"c": _checkable("a")})
    run = _check_run("c")
    # The run listed another isolate it never evaluated.
    run["check_results"]["isolate_summary"].append(
        {"name": "other", "passed": 0, "failed": 0, "by_type": {}}
    )
    data = await _fan_out(ivy_verify, _by_action({"a": run}))
    out = data["outcome"]
    assert (out["status"], out["mode"]) == (_outcome.PASS, "action_fan_out")
    assert out["evidence"]["subjects"] == ["a"]
    assert out["evidence"]["unevaluated"] == []


# ---------------------------------------------------------------------------
# 2. The probe's time (R3) and a fresh cached probe (Ruling 20)
# ---------------------------------------------------------------------------


async def test_the_probe_time_is_taken_out_of_timeout_before_the_fair_share(tmp_path):
    ivy_verify, _ = _register(tmp_path)
    clock = _Clock()

    async def _probe_run(*_args, **_kwargs):
        clock.t += 40.0
        return _probe({"c": _checkable("a", "b")})

    probe_stub = AsyncMock(side_effect=_probe_run)
    stub = _by_action(
        {"a": _check_run("c"), "b": _check_run("c")}, clock=clock, spend=10.0
    )
    data = await _fan_out(ivy_verify, stub, probe_stub, clock=clock, timeout=100.0)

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
    ivy_verify, _, _ = await _registered_with_probe(
        tmp_path, {"c": _checkable("a", "b")}
    )
    clock = _Clock()
    probe_stub = _no_probe()
    stub = _by_action({"a": _check_run("c"), "b": _check_run("c")})
    data = await _fan_out(ivy_verify, stub, probe_stub, clock=clock, timeout=100.0)

    assert probe_stub.await_count == 0
    budgets = [c.kwargs["timeout"] for c in stub.await_args_list]
    assert budgets == [pytest.approx(50.0), pytest.approx(100.0)]
    assert data["probe_seconds"] == 0.0


async def test_a_stale_cached_probe_is_run_again(tmp_path):
    ivy_verify, abs_path, _ = await _registered_with_probe(
        tmp_path, {"c": _checkable("old")}
    )
    with open(abs_path, "a", encoding="utf-8") as handle:
        handle.write("type t\n")
    probe_stub = AsyncMock(return_value=_probe({"c": _checkable("new")}))
    stub = _by_action({"new": _check_run("c")})
    data = await _fan_out(ivy_verify, stub, probe_stub)

    assert probe_stub.await_count == 1
    assert [c.kwargs["action"] for c in stub.await_args_list] == ["new"]
    assert data["outcome"]["status"] == _outcome.PASS


async def test_the_fan_outs_probe_is_cached_for_a_later_per_action_call(tmp_path):
    """R2: the fan-out caches its probe, which a later action= call reads."""
    ivy_verify, _ = _register(tmp_path)
    probe_stub = AsyncMock(return_value=_probe({"c": _checkable("a")}))
    await _fan_out(ivy_verify, _by_action({"a": _check_run("c")}), probe_stub)

    stub = _by_action({})
    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(verification, "ivy_entry_importable", return_value=True),
    ):
        refused = await ivy_verify(relative_path="entry.ivy", isolate="c", action="z")
    refused = getattr(refused, "structuredContent", refused)
    assert refused["success"] is False
    assert "action='z'" in refused["message"]
    assert stub.await_count == 0


# ---------------------------------------------------------------------------
# 3. Probe-level outcomes: no check ran (R3, Rulings 10, 13, 14, P5)
# ---------------------------------------------------------------------------


#: A resolved test scope, so `inject_scope_metadata` writes what it writes.
_SCOPE = SimpleNamespace(tester_role="client", include_closure=("x.ivy",))


async def _probe_level(tmp_path, probe, *, cached=False, argument_error=False):
    """Run one probe-level outcome twice; return the payloads and the stubs.

    The second call proves nothing was cached and that the in-flight slot was
    released: a leaked slot would hold it in the 60-second dedup poll. Both
    calls name a resolved test scope. A verdict reached with no run says ``no
    check ran`` (Ruling 10) and carries the scope metadata, like B1's P5
    result. An argument error (``argument_error=True``) is the handler's bare
    ``error_response``, with neither (controller Ruling 23).
    """
    if cached:
        cache = vc.create_probe_cache()
        ivy_verify, abs_path = _register(tmp_path, probe_cache=cache)
        await _seed_probe(cache, abs_path, probe)
        probe_stub = _no_probe()
    else:
        ivy_verify, _ = _register(tmp_path)
        probe_stub = AsyncMock(return_value=probe)
    stub = _by_action({})
    kwargs = {"protocol": "bgp", "use_cache": True, "scope": "s"}
    with (
        patch.object(
            verify_journal, "journal_verify_result", return_value=[]
        ) as journal,
        patch.object(verification, "resolve_scope", return_value=_SCOPE),
    ):
        first = await asyncio.wait_for(
            _fan_out(ivy_verify, stub, probe_stub, **kwargs), 5
        )
        second = await asyncio.wait_for(
            _fan_out(ivy_verify, stub, probe_stub, **kwargs), 5
        )
    assert stub.await_count == 0, "a check ran"
    assert journal.call_count == 0, "a verify_result row was written"
    for data in (first, second):
        assert data["success"] is False
        assert data.get("cached") is not True
        warnings = data.get("warnings", [])
        if argument_error:
            assert not any(w.startswith(_NOT_JOURNALLED) for w in warnings), warnings
            assert "scope" not in data, "an argument error got scope metadata"
            assert "fan_out" not in data
        else:
            assert any(w.startswith(_NO_CHECK_RAN) for w in warnings), warnings
            assert data["scope"] == "s"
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
        _probe_status("timeout", "the public-action probe did not finish: Timed out"),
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
    ivy_verify, _ = _register(tmp_path)
    clock = _Clock()

    async def _probe_run(*_args, **_kwargs):
        clock.t += 100.0
        return _probe({"c": _checkable("a", "b")})

    stub = _by_action({})
    with patch.object(
        verify_journal, "journal_verify_result", return_value=[]
    ) as journal:
        data = await _fan_out(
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
        _probe_status(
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
        tmp_path, _probe_status("unparseable", message)
    )
    out = data["outcome"]
    _assert_fold_envelope(out, _outcome.ERROR, "internal_error")
    assert message in out["detail"]
    assert probe_stub.await_count == 2


async def test_an_isolate_the_probe_does_not_list_is_an_argument_error(tmp_path):
    """Ruling 14: named as isolate=, listing the probe's isolates."""
    data, _ = await _probe_level(
        tmp_path,
        _probe({"this": _checkable("a"), "d": _checkable("b")}),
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
        _probe({"c": _skipped("method", detail)}),
        cached=True,
        argument_error=True,
    )
    assert "isolate='c'" in data["message"]
    assert detail in data["message"]


async def test_an_isolate_the_probe_could_not_create_is_fail_diagnostic_error(
    tmp_path,
):
    """P5, for the requested isolate's own error entry."""
    data, _ = await _probe_level(
        tmp_path,
        _probe({"c": _failed("error: cannot create isolate c: frob")}),
        cached=True,
    )
    out = data["outcome"]
    _assert_fold_envelope(out, _outcome.FAIL, "diagnostic_error")
    assert "frob" in out["detail"]
    assert out["detail"].startswith("the public actions of isolate c: ")


async def test_an_isolate_with_no_public_action_is_error_model_unavailable(tmp_path):
    """33 r5, R3: there is nothing to check."""
    data, _ = await _probe_level(tmp_path, _probe({"c": _checkable()}), cached=True)
    out = data["outcome"]
    _assert_fold_envelope(out, _outcome.ERROR, "model_unavailable")
    assert out["partial"] is False


async def test_action_with_fan_out_is_still_refused(tmp_path):
    """P2 (B1's), kept: the two requests contradict each other."""
    ivy_verify, _, _ = await _registered_with_probe(tmp_path, {"c": _checkable("a")})
    stub = _by_action({})
    data = await _fan_out(ivy_verify, stub, action="a")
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

    state = _active_bgp_workspace(tmp_path)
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
            "ivy_lsp.mcp.tools.verification.shared_ivy_check",
            _by_action({"a": _check_run("c"), "b": _check_run("c", failed=1)}),
        ),
        patch(_IMPORTABLE_PATCH, return_value=True),
        patch(
            _PROBE_PATCH, AsyncMock(return_value=_probe({"c": _checkable("a", "b")}))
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
        ivy_verify, abs_path = _register(tmp_path, probe_cache=probe_cache)
    await _seed_probe(probe_cache, abs_path, _probe(isolates))
    return ivy_verify, abs_path, verify_cache


async def test_the_fold_is_cached_under_the_merged_key_and_a_repeat_is_a_hit(tmp_path):
    ivy_verify, abs_path, cache = await _with_cache(
        tmp_path, {"c": _checkable("a", "b")}
    )
    stub = _by_action({"a": _check_run("c"), "b": _check_run("c")})
    first = await _fan_out(ivy_verify, stub, use_cache=True, seed=3)
    assert first["cached"] is False

    assert (abs_path, "c", ACTION_FAN_OUT_SLOT, 3) in cache
    assert (abs_path, "c", "a", 3) in cache
    assert (abs_path, "c", "b", 3) in cache
    assert (abs_path, "c", None, 3) not in cache

    stub.reset_mock()
    again = await _fan_out(ivy_verify, stub, use_cache=True, seed=3)
    assert again["cached"] is True
    assert stub.await_count == 0
    assert again["outcome"]["mode"] == "action_fan_out"
    assert again["outcome"]["status"] == _outcome.PASS


async def test_the_fold_is_dated_under_its_merged_ledger_key(tmp_path):
    """One ledger record per call, for the merged key (B1's Interfaces for E)."""
    proto, src = _bgp_workspace(tmp_path)
    mcp = get_mcp_app(workspace_root=str(tmp_path))
    with (
        patch(
            "ivy_lsp.mcp.tools.verification.shared_ivy_check",
            _by_action({"a": _check_run("c"), "b": _check_run("c")}),
        ),
        patch(_IMPORTABLE_PATCH, return_value=True),
        patch(
            _PROBE_PATCH, AsyncMock(return_value=_probe({"c": _checkable("a", "b")}))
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
    assert _ledger_keys(proto) == [f"{src}\x00c\x00{ACTION_FAN_OUT_SLOT}\x005"]


async def test_a_sub_run_entry_serves_a_later_per_action_call(tmp_path):
    ivy_verify, _, _ = await _with_cache(tmp_path, {"c": _checkable("a", "b")})
    stub = _by_action({"a": _check_run("c"), "b": _check_run("c")})
    await _fan_out(ivy_verify, stub, use_cache=True)

    stub.reset_mock()
    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(verification, "ivy_entry_importable", return_value=True),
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
    ivy_verify, abs_path, cache = await _with_cache(tmp_path, {"c": _checkable("a")})
    fold = await _fan_out(
        ivy_verify, _by_action({"a": _check_run("c")}), use_cache=True
    )
    # The premise: a fold is cached, so a miss below is the key's doing.
    assert fold["outcome"]["mode"] == "action_fan_out"
    assert (abs_path, "c", ACTION_FAN_OUT_SLOT, 0) in cache

    stub = AsyncMock(return_value=_check_run("c"))
    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(verification, "ivy_entry_importable", return_value=True),
    ):
        whole = await ivy_verify(relative_path="entry.ivy", isolate="c", use_cache=True)
    whole = getattr(whole, "structuredContent", whole)
    assert whole["cached"] is False
    assert stub.await_count == 1
    assert stub.await_args.kwargs["action"] is None
    assert whole["outcome"].get("mode") is None


async def test_a_fan_out_call_is_never_served_the_whole_isolate_entry(tmp_path):
    ivy_verify, _, _ = await _with_cache(tmp_path, {"c": _checkable("a")})
    with (
        patch.object(
            verification, "shared_ivy_check", AsyncMock(return_value=_check_run("c"))
        ),
        patch.object(verification, "ivy_entry_importable", return_value=True),
    ):
        await ivy_verify(relative_path="entry.ivy", isolate="c", use_cache=True)

    stub = _by_action({"a": _check_run("c")})
    data = await _fan_out(ivy_verify, stub, use_cache=True)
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
    ivy_verify, _, _ = await _registered_with_probe(
        tmp_path, {"c": _checkable("a", "b")}
    )
    stub = _by_action({"a": _refusal_run("a"), "b": _check_run("c", failed=1)})
    data = await _fan_out(ivy_verify, stub)
    out = data["outcome"]
    assert (out["status"], out["reason"]) == (_outcome.FAIL, "check_failed")
    assert "a: unknown_action" in out["detail"]
    assert out["evidence"]["unevaluated"] == ["a"]
    assert out["evidence"]["subjects"] == ["b"]


def test_the_rank_table_is_r8s_order():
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
    """``fan_out=True, isolate=""`` never runs the probe: it is no isolate."""
    ivy_verify, _ = _register(tmp_path, isolates=("iso_a", "iso_b"))
    seen = {}
    for isolate in ("", None):
        stub = AsyncMock(side_effect=lambda **kw: _check_run(kw["isolate"]))
        probe_stub = _no_probe()
        data = await _fan_out(ivy_verify, stub, probe_stub, isolate=isolate)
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
    ivy_verify, _ = _register(tmp_path, isolates=("iso_a", "iso_b"))
    stub = AsyncMock(side_effect=lambda **kw: _check_run(kw["isolate"]))
    first = await _fan_out(ivy_verify, stub, isolate="", use_cache=True)
    hit = await _fan_out(ivy_verify, stub, isolate=None, use_cache=True)
    assert first["cached"] is False
    assert hit["cached"] is True
    assert stub.await_count == 2
