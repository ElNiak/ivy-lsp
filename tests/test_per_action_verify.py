"""ivy_verify's per-action arguments: validation, the four-part key, the probe cache.

Engine Landing 22, Slice B1. The spec is map #9's 33 (rulings 1, 3 and 4),
Engine Landing 41 ("What 22 inherits"), 67 (R2, R4, R5, R6) and 22's
plan-time rulings P1, P2 and P5. These tests pin:

1. validation: ``action`` needs ``isolate`` (P1) and refuses ``fan_out`` (P2);
   ``ext:`` is stripped before the shape check (R4); ``seed`` is a
   non-negative int, and 0 is no seed;
2. the cached public-action probe, and only a cached one (R2): an unlisted
   action or a skipped isolate is an argument error, an isolate whose
   ``create_isolate`` failed is FAIL ``diagnostic_error`` with no run (P5), a
   cache miss passes through to the checker, and a stale entry names its
   actions in the ``unknown_action`` detail;
3. the key ``(abs_path, isolate, action or None, seed or 0)`` shared by the
   cache, the in-flight set and the fingerprint ledger (R5), which still reads
   a two-part record (R6) and skips a key that is not a string (controller
   Ruling 30);
4. the probe cache's freshness and its refusal to cache a failed probe;
5. the journal row a per-action run writes, and the seed every run receives;
6. the dashboard summary, which classifies a file by its whole-file and
   whole-isolate entries only (controller Ruling 29).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ivy_lsp.core.ivy_run import IvyRunner, RunWorkspace, ServerInterpreter
from ivy_lsp.infra.progress import progress
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.tools import verification
from ivy_lsp.mcp.tools import verification_cache as vc
from ivy_lsp.mcp.tools.verification_cache import (
    ACTION_FAN_OUT_SLOT,
    FAN_OUT_CACHE_SLOT,
    RESULT_FINGERPRINTS_FILENAME,
    CacheEntry,
    _encode_key,
    append_fingerprint,
    content_sha_for,
    get_cache_summary,
    get_file_mtime,
    load_fingerprints,
    resolve_include_closure,
)
from tests.helpers.bgp_workspace import active_bgp_workspace, bgp_workspace, ledger_keys
from tests.helpers.diagnostics_tool import standalone_context
from tests.helpers.full_output_calls import copies_of
from tests.helpers.leaving_ivy import payload
from tests.helpers.mcp_helpers import extract_text, get_mcp_app
from tests.helpers.run_result import run_result
from tests.helpers.scripted_interpreter import ScriptedInterpreter
from tests.helpers.verify_runs import (
    IMPORTABLE_PATCH,
    check_run,
    checkable_isolate,
    failed_isolate,
    ok_probe,
    refusal_run,
    skipped_isolate,
)
from tests.helpers.verify_tool import registered_verify, seed_probe, unstaged_runner

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


def _past_the_retention() -> None:
    """Forget every finished call's record, as ``progress_retention`` does.

    Inside the retention a repeat of the same call is answered from the first
    run's record before the verify cache is read; past it, the cache answers,
    which is what the tests calling this pin.
    """
    progress.clear()


def _stub(result=None):
    return AsyncMock(return_value=result if result is not None else check_run())


async def _call(ivy_verify, stub, **kwargs):
    with (
        patch.object(IvyRunner, "check", stub),
        patch.object(ServerInterpreter, "importable", return_value=True),
    ):
        return payload(await ivy_verify(relative_path="entry.ivy", **kwargs))


# ---------------------------------------------------------------------------
# 1. Validation (P1, P2, R4, seed)
# ---------------------------------------------------------------------------


async def test_an_action_without_an_isolate_is_an_argument_error_naming_isolate(
    tmp_path,
):
    """P1: the per-action verdict reads "action X of isolate I"."""
    ivy_verify, _ = registered_verify(tmp_path)
    stub = _stub()
    data = await _call(ivy_verify, stub, action="hit")
    assert data["success"] is False
    assert "isolate=" in data["message"]
    assert stub.await_count == 0


async def test_an_action_with_fan_out_names_both_arguments(tmp_path):
    """P2: the two requests contradict each other."""
    ivy_verify, _ = registered_verify(tmp_path)
    stub = _stub()
    data = await _call(ivy_verify, stub, isolate="c", action="hit", fan_out=True)
    assert data["success"] is False
    assert "action=" in data["message"]
    assert "fan_out=" in data["message"]
    assert stub.await_count == 0


async def test_an_ext_prefixed_action_is_forwarded_bare(tmp_path):
    """R4: ``ext:X`` and ``X`` are one action; the bare name is forwarded."""
    ivy_verify, _ = registered_verify(tmp_path)
    stub = _stub()
    data = await _call(ivy_verify, stub, isolate="c", action="ext:hit")
    assert stub.await_args.kwargs["action"] == "hit"
    assert stub.await_args.kwargs["isolate"] == "c"
    assert data["outcome"]["mode"] == _outcome.ACTION_MODE
    assert data["outcome"]["subject"] == "hit"


@pytest.mark.parametrize("bad", ["1hit", "a b", "", "ext:", "ext:ext:hit", "x;y"])
async def test_a_badly_shaped_action_is_rejected_naming_action(tmp_path, bad):
    ivy_verify, _ = registered_verify(tmp_path)
    stub = _stub()
    data = await _call(ivy_verify, stub, isolate="c", action=bad)
    assert data["success"] is False
    assert "action=" in data["message"]
    assert stub.await_count == 0


@pytest.mark.parametrize("bad", [-1, True, False, "5", 1.5])
async def test_a_negative_or_non_int_seed_is_rejected_naming_seed(tmp_path, bad):
    """A bool is not an int here: ``seed=True`` is not a seed of 1."""
    ivy_verify, _ = registered_verify(tmp_path)
    stub = _stub()
    data = await _call(ivy_verify, stub, isolate="c", seed=bad)
    assert data["success"] is False
    assert "seed=" in data["message"]
    assert stub.await_count == 0


@pytest.mark.parametrize("seed", [0, None])
async def test_seed_zero_and_no_seed_forward_no_seed(tmp_path, seed):
    """Ivy's default seed is 0, so 0 and None are the same run (33 r1)."""
    ivy_verify, _ = registered_verify(tmp_path)
    stub = _stub()
    await _call(ivy_verify, stub, isolate="c", action="hit", seed=seed)
    assert stub.await_args.kwargs["seed"] is None


async def test_a_whole_isolate_call_forwards_its_seed(tmp_path):
    """Ruling 16: the seed reaches every run, not only per-action ones."""
    ivy_verify, _ = registered_verify(tmp_path)
    stub = _stub()
    await _call(ivy_verify, stub, isolate="c", seed=5)
    assert stub.await_args.kwargs["seed"] == 5
    assert stub.await_args.kwargs["action"] is None


async def test_a_whole_file_call_forwards_its_seed(tmp_path):
    ivy_verify, _ = registered_verify(tmp_path)
    stub = _stub()
    await _call(ivy_verify, stub, seed=7)
    assert stub.await_args.kwargs["seed"] == 7
    assert stub.await_args.kwargs["isolate"] is None


async def test_every_isolate_fan_out_sub_run_receives_the_seed(tmp_path):
    """Ruling 16, the existing isolate fan-out's sub-runs included."""
    cache = vc.create_probe_cache()
    ivy_verify, abs_path = registered_verify(tmp_path, probe_cache=cache)
    await seed_probe(
        cache,
        abs_path,
        ok_probe(
            {
                "iso_a": checkable_isolate("iso_a.go"),
                "iso_b": checkable_isolate("iso_b.go"),
                "this": checkable_isolate("iso_a.go", "iso_b.go"),
            }
        ),
    )

    async def _run(**kwargs):
        return check_run(kwargs["isolate"])

    stub = AsyncMock(side_effect=_run)
    data = await _call(ivy_verify, stub, fan_out=True, seed=3, use_cache=True)
    assert data["fan_out"] is True
    assert [c.kwargs["seed"] for c in stub.await_args_list] == [3, 3]
    # ...and each sub-run is cached under its seed: an isolate= call with the
    # same seed is served from the sub-run, another seed is not.
    stub.reset_mock()
    hit = await _call(ivy_verify, stub, isolate="iso_a", seed=3, use_cache=True)
    assert hit["cached"] is True
    assert stub.await_count == 0
    miss = await _call(ivy_verify, stub, isolate="iso_a", use_cache=True)
    assert miss["cached"] is False
    assert stub.await_count == 1


async def test_a_whole_file_runs_synthesised_isolate_entries_carry_its_seed(tmp_path):
    """``cache_per_isolate_results`` keys each mined verdict by the run's seed."""
    ivy_verify, _ = registered_verify(tmp_path)
    run = check_run("this")
    run["raw_output"] = "  isolate iso_a: PASS\n"
    stub = _stub(run)
    await _call(ivy_verify, stub, seed=5, use_cache=True)
    hit = await _call(ivy_verify, stub, isolate="iso_a", seed=5, use_cache=True)
    assert hit["cached"] is True
    assert stub.await_count == 1
    miss = await _call(ivy_verify, stub, isolate="iso_a", use_cache=True)
    assert miss["cached"] is False
    assert stub.await_count == 2


# ---------------------------------------------------------------------------
# 2. The cached public-action probe (R2, P5)
# ---------------------------------------------------------------------------


async def test_with_a_fresh_probe_an_unlisted_action_is_rejected_naming_the_actions(
    tmp_path,
):
    """33 r1: rejected at validation, naming the isolate's public actions."""
    cache = vc.create_probe_cache()
    ivy_verify, abs_path = registered_verify(tmp_path, probe_cache=cache)
    await seed_probe(cache, abs_path, ok_probe({"c": checkable_isolate("hit", "miss")}))
    stub = _stub()
    data = await _call(ivy_verify, stub, isolate="c", action="nope")
    assert data["success"] is False
    assert "action=" in data["message"]
    assert "hit" in data["message"] and "miss" in data["message"]
    assert stub.await_count == 0


async def test_with_a_fresh_probe_a_listed_action_runs(tmp_path):
    cache = vc.create_probe_cache()
    ivy_verify, abs_path = registered_verify(tmp_path, probe_cache=cache)
    await seed_probe(cache, abs_path, ok_probe({"c": checkable_isolate("hit", "miss")}))
    stub = _stub()
    data = await _call(ivy_verify, stub, isolate="c", action="ext:miss")
    assert stub.await_count == 1
    assert stub.await_args.kwargs["action"] == "miss"
    assert data["outcome"]["status"] == _outcome.PASS
    assert data["outcome"]["mode"] == _outcome.ACTION_MODE


@pytest.mark.parametrize(
    "code, detail",
    [
        ("extract", "it is an extract, whose actions ivy_check never verifies"),
        ("trusted", "it is a trusted isolate, which ivy_check skips"),
        ("method", "its method is mc, a model checker that checks no action"),
    ],
)
async def test_with_a_fresh_probe_a_skipped_isolate_is_rejected_quoting_why(
    tmp_path, code, detail
):
    """R3's rule (and Ruling 6's ``method``): naming isolate and quoting why."""
    cache = vc.create_probe_cache()
    ivy_verify, abs_path = registered_verify(tmp_path, probe_cache=cache)
    await seed_probe(cache, abs_path, ok_probe({"c": skipped_isolate(code, detail)}))
    stub = _stub()
    data = await _call(ivy_verify, stub, isolate="c", action="hit")
    assert data["success"] is False
    assert "isolate=" in data["message"]
    assert detail in data["message"]
    assert stub.await_count == 0


@pytest.mark.parametrize(
    "message",
    [
        # Location-less: parse_ivy_output reads no diagnostic from it, and
        # without the tool's own diagnostic it would read INCOMPLETE aborted.
        "error: cannot create isolate c: no such object frob",
        # Located: Ivy's own diagnostic is used.
        "entry.ivy: line 3: error: undefined: frob",
    ],
)
async def test_with_a_fresh_probe_a_failed_isolate_is_a_fail_with_no_run(
    tmp_path, message
):
    """P5: FAIL diagnostic_error, action-scoped, no run, no journal row."""
    from ivy_lsp.mcp.tools import verify_journal

    cache = vc.create_probe_cache()
    ivy_verify, abs_path = registered_verify(tmp_path, probe_cache=cache)
    await seed_probe(cache, abs_path, ok_probe({"c": failed_isolate(message)}))
    stub = _stub()
    with patch.object(
        verify_journal, "journal_verify_result", return_value=[]
    ) as journal:
        data = await _call(
            ivy_verify, stub, isolate="c", action="hit", protocol="bgp", use_cache=True
        )
    out = data["outcome"]
    assert out["status"] == _outcome.FAIL
    assert out["reason"] == "diagnostic_error"
    assert out["mode"] == _outcome.ACTION_MODE
    assert out["subject"] == "hit"
    assert out["detail"].startswith("action hit of isolate c: ")
    assert "frob" in out["detail"]
    assert data["success"] is False
    assert data["cached"] is False
    assert stub.await_count == 0
    assert journal.call_count == 0
    assert any(
        w.startswith("verify_result not journalled: no check ran")
        for w in data["warnings"]
    ), data.get("warnings")
    _outcome.validate(out)

    # Nothing was cached for the key: with the probe gone, the same call runs.
    cache.clear()
    again = await _call(ivy_verify, stub, isolate="c", action="hit", use_cache=True)
    assert again["cached"] is False
    assert stub.await_count == 1


async def test_another_isolates_probe_error_never_blocks_this_one(tmp_path):
    """Ruling 7: an error entry speaks for its own isolate only."""
    cache = vc.create_probe_cache()
    ivy_verify, abs_path = registered_verify(tmp_path, probe_cache=cache)
    await seed_probe(
        cache,
        abs_path,
        ok_probe(
            {"c": checkable_isolate("hit"), "d": failed_isolate("error: d is broken")}
        ),
    )
    stub = _stub()
    data = await _call(ivy_verify, stub, isolate="c", action="hit")
    assert stub.await_count == 1
    assert data["outcome"]["status"] == _outcome.PASS


async def test_with_no_cached_probe_the_action_passes_through(tmp_path):
    """R2: the checker's end-of-run refusal becomes ERROR unknown_action."""
    ivy_verify, _ = registered_verify(tmp_path)
    stub = _stub(refusal_run("nope"))
    data = await _call(ivy_verify, stub, isolate="c", action="nope")
    assert stub.await_count == 1
    assert stub.await_args.kwargs["action"] == "nope"
    out = data["outcome"]
    assert out["status"] == _outcome.ERROR
    assert out["reason"] == "unknown_action"
    assert out["mode"] == _outcome.ACTION_MODE
    assert "known public actions" not in out["detail"]


async def test_with_a_stale_probe_the_unknown_action_detail_names_the_cached_actions(
    tmp_path,
):
    """R2: "naming the cached actions when any are known", from a stale entry."""
    cache = vc.create_probe_cache()
    ivy_verify, abs_path = registered_verify(tmp_path, probe_cache=cache)
    await seed_probe(cache, abs_path, ok_probe({"c": checkable_isolate("hit", "miss")}))
    # An edit makes the entry stale: it no longer refuses at validation...
    with open(abs_path, "a", encoding="utf-8") as handle:
        handle.write("type t\n")
    stub = _stub(refusal_run("nope"))
    data = await _call(ivy_verify, stub, isolate="c", action="nope")
    assert stub.await_count == 1
    out = data["outcome"]
    assert out["reason"] == "unknown_action"
    # ...but its actions still name what was known.
    assert "known public actions: hit, miss" in out["detail"]


async def test_the_cached_known_actions_reach_a_cache_hit_too(tmp_path):
    """Every path that returns an action-scoped result computes with the action."""
    cache = vc.create_probe_cache()
    ivy_verify, abs_path = registered_verify(tmp_path, probe_cache=cache)
    await seed_probe(cache, abs_path, ok_probe({"c": checkable_isolate("hit")}))
    with open(abs_path, "a", encoding="utf-8") as handle:
        handle.write("type t\n")
    stub = _stub(refusal_run("nope"))
    await _call(ivy_verify, stub, isolate="c", action="nope", use_cache=True)
    _past_the_retention()
    data = await _call(ivy_verify, stub, isolate="c", action="nope", use_cache=True)
    assert data["cached"] is True
    assert stub.await_count == 1
    assert data["outcome"]["reason"] == "unknown_action"
    assert "known public actions: hit" in data["outcome"]["detail"]


# ---------------------------------------------------------------------------
# 3. The four-part key: cache and in-flight (R5, 33 r3)
# ---------------------------------------------------------------------------


async def test_two_actions_never_share_a_cache_entry(tmp_path):
    ivy_verify, _ = registered_verify(tmp_path)
    stub = _stub()
    await _call(ivy_verify, stub, isolate="c", action="a", use_cache=True)
    other = await _call(ivy_verify, stub, isolate="c", action="b", use_cache=True)
    assert other["cached"] is False
    assert stub.await_count == 2
    _past_the_retention()
    again = await _call(ivy_verify, stub, isolate="c", action="a", use_cache=True)
    assert again["cached"] is True
    assert stub.await_count == 2
    # A cache hit is still the action's verdict, never the isolate's.
    assert again["outcome"]["mode"] == _outcome.ACTION_MODE
    assert again["outcome"]["subject"] == "a"


async def test_two_seeds_never_share_a_cache_entry(tmp_path):
    ivy_verify, _ = registered_verify(tmp_path)
    stub = _stub()
    await _call(ivy_verify, stub, isolate="c", action="a", seed=1, use_cache=True)
    other = await _call(
        ivy_verify, stub, isolate="c", action="a", seed=2, use_cache=True
    )
    assert other["cached"] is False
    assert stub.await_count == 2
    _past_the_retention()
    again = await _call(
        ivy_verify, stub, isolate="c", action="a", seed=1, use_cache=True
    )
    assert again["cached"] is True
    assert stub.await_count == 2


async def test_seed_zero_and_no_seed_share_one_entry(tmp_path):
    ivy_verify, _ = registered_verify(tmp_path)
    stub = _stub()
    await _call(ivy_verify, stub, isolate="c", seed=0, use_cache=True)
    _past_the_retention()
    data = await _call(ivy_verify, stub, isolate="c", use_cache=True)
    assert data["cached"] is True
    assert stub.await_count == 1


async def test_a_whole_isolate_entry_never_answers_an_action_scoped_call(tmp_path):
    ivy_verify, _ = registered_verify(tmp_path)
    stub = _stub()
    await _call(ivy_verify, stub, isolate="c", use_cache=True)
    data = await _call(ivy_verify, stub, isolate="c", action="a", use_cache=True)
    assert data["cached"] is False
    assert stub.await_count == 2


async def test_an_action_scoped_entry_never_answers_a_whole_isolate_call(tmp_path):
    ivy_verify, _ = registered_verify(tmp_path)
    stub = _stub()
    await _call(ivy_verify, stub, isolate="c", action="a", use_cache=True)
    data = await _call(ivy_verify, stub, isolate="c", use_cache=True)
    assert data["cached"] is False
    assert stub.await_count == 2
    assert data["outcome"].get("mode") is None


async def test_two_concurrent_calls_differing_only_in_action_both_run(tmp_path):
    """No in-flight dedup across actions: both runs start before either ends.

    Each stubbed run waits until both have started. Were the two calls one
    in-flight key, the second would poll behind the first, the first would
    time out waiting, and its result would be an error.
    """
    ivy_verify, _ = registered_verify(tmp_path)
    started = 0
    both = asyncio.Event()

    async def _run(**kwargs):
        nonlocal started
        started += 1
        if started == 2:
            both.set()
        await asyncio.wait_for(both.wait(), timeout=3)
        return check_run()

    stub = AsyncMock(side_effect=_run)
    with (
        patch.object(IvyRunner, "check", stub),
        patch.object(ServerInterpreter, "importable", return_value=True),
    ):
        first, second = await asyncio.gather(
            ivy_verify(relative_path="entry.ivy", isolate="c", action="a"),
            ivy_verify(relative_path="entry.ivy", isolate="c", action="b"),
        )
    assert stub.await_count == 2
    assert {c.kwargs["action"] for c in stub.await_args_list} == {"a", "b"}
    assert payload(first)["success"] is True
    assert payload(second)["success"] is True


async def test_an_in_flight_waiter_is_served_the_actions_verdict(tmp_path):
    """A waiter on the same call is served its verdict, and labelled.

    It joins the running call's record before the handler's in-flight set:
    the first run's result is recovered, so it carries ``recovered_from``
    with the run's own ``cached: False``.
    """
    ivy_verify, _ = registered_verify(tmp_path)
    release = asyncio.Event()

    async def _run(**kwargs):
        await asyncio.wait_for(release.wait(), timeout=3)
        return check_run()

    stub = AsyncMock(side_effect=_run)
    with (
        patch.object(IvyRunner, "check", stub),
        patch.object(ServerInterpreter, "importable", return_value=True),
    ):
        call = dict(relative_path="entry.ivy", isolate="c", action="a", use_cache=True)
        first = asyncio.ensure_future(ivy_verify(**call))
        while stub.await_count == 0:
            await asyncio.sleep(0.01)
        second = asyncio.ensure_future(ivy_verify(**call))
        await asyncio.sleep(0.15)  # the second call now waits on the first's record
        release.set()
        _first, waited = await asyncio.gather(first, second)
    waited = payload(waited)
    assert stub.await_count == 1
    assert waited["recovered_from"].startswith("ivy_verify-")
    assert waited["cached"] is False
    assert waited["outcome"]["mode"] == _outcome.ACTION_MODE
    assert waited["outcome"]["subject"] == "a"


def test_the_key_builder_normalises_no_action_and_no_seed():
    assert vc.verify_cache_key("/a/f.ivy", "c") == ("/a/f.ivy", "c", None, 0)
    assert vc.verify_cache_key("/a/f.ivy", "c", None, None) == (
        "/a/f.ivy",
        "c",
        None,
        0,
    )
    assert vc.verify_cache_key("/a/f.ivy", "c", "", 0) == ("/a/f.ivy", "c", None, 0)
    assert vc.verify_cache_key("/a/f.ivy", None, "hit", 5) == (
        "/a/f.ivy",
        None,
        "hit",
        5,
    )


def test_the_reserved_slots_cannot_be_produced_by_a_real_name():
    """B2's action fan-out slot, like the isolate fan-out's, fails the shape check."""
    from ivy_lsp.infra.utils.validation import validate_ivy_param

    for slot in (vc.ACTION_FAN_OUT_SLOT, FAN_OUT_CACHE_SLOT):
        with pytest.raises(ValueError):
            validate_ivy_param(slot)
    assert vc.ACTION_FAN_OUT_SLOT != FAN_OUT_CACHE_SLOT


# ---------------------------------------------------------------------------
# 4. The fingerprint ledger (R5, R6)
# ---------------------------------------------------------------------------


def _entry(**overrides) -> CacheEntry:
    fields = {
        "result": {"success": True},
        "file_mtime": 1.0,
        "include_mtimes": {},
        "content_sha": "deadbeef",
        "closure_complete": True,
    }
    fields.update(overrides)
    return CacheEntry(**fields)


def test_the_on_disk_encoding_is_four_nul_separated_parts():
    """The shape Slice E's plugin decoder reads: path, isolate, action, seed."""
    assert _encode_key(("/a/f.ivy", None, None, 0)) == "/a/f.ivy\x00\x00\x000"
    assert _encode_key(("/a/f.ivy", "c", "hit", 5)) == "/a/f.ivy\x00c\x00hit\x005"
    assert (
        _encode_key(("/a/f.ivy", FAN_OUT_CACHE_SLOT, None, 0))
        == "/a/f.ivy\x00*fan_out\x00\x000"
    )


@pytest.mark.parametrize(
    "bad",
    [
        ("/a/f.ivy", "c"),
        ("/a/f.ivy", "c", None),
        ("/a/f.ivy", "c", None, 0, "x"),
        ("/a/f.ivy", "c", None, -1),
        ("/a/f.ivy", "c", None, True),
        ("/a/f.ivy", "c", None, "5"),
    ],
)
def test_a_key_that_is_not_four_parts_cannot_be_encoded(bad):
    with pytest.raises(ValueError):
        _encode_key(bad)


def test_a_four_part_record_round_trips(tmp_path):
    key = ("/a/f.ivy", "c", "hit", 5)
    append_fingerprint(str(tmp_path), key, _entry(), tool="ivy_verify", status="PASS")
    loaded = load_fingerprints(str(tmp_path))
    assert list(loaded) == [key]
    assert loaded[key]["status"] == "PASS"


@pytest.mark.parametrize(
    "encoded, decoded",
    [
        ("/a/f.ivy\x00c", ("/a/f.ivy", "c", None, 0)),
        ("/a/f.ivy\x00", ("/a/f.ivy", None, None, 0)),
        ("/a/f.ivy\x00*fan_out", ("/a/f.ivy", FAN_OUT_CACHE_SLOT, None, 0)),
    ],
)
def test_a_two_part_record_on_disk_reads_as_no_action_seed_zero(
    tmp_path, encoded, decoded
):
    """R6: a record written before the widening stays readable."""
    path = tmp_path / RESULT_FINGERPRINTS_FILENAME
    path.write_text(json.dumps({"key": encoded, "status": "PASS"}) + "\n")
    assert list(load_fingerprints(str(tmp_path))) == [decoded]


def test_a_new_record_supersedes_the_old_two_part_one_for_the_same_run(tmp_path):
    path = tmp_path / RESULT_FINGERPRINTS_FILENAME
    path.write_text(json.dumps({"key": "/a/f.ivy\x00c", "status": "FAIL"}) + "\n")
    append_fingerprint(
        str(tmp_path),
        ("/a/f.ivy", "c", None, 0),
        _entry(),
        tool="ivy_verify",
        status="PASS",
    )
    loaded = load_fingerprints(str(tmp_path))
    assert list(loaded) == [("/a/f.ivy", "c", None, 0)]
    assert loaded[("/a/f.ivy", "c", None, 0)]["status"] == "PASS"


@pytest.mark.parametrize(
    "encoded",
    [
        "/a/f.ivy",
        "/a/f.ivy\x00c\x00hit",
        "/a/f.ivy\x00c\x00hit\x005\x00x",
        "/a/f.ivy\x00c\x00hit\x00five",
        "/a/f.ivy\x00c\x00hit\x00-1",
        "/a/f.ivy\x00c\x00hit\x00",
    ],
)
def test_a_record_of_any_other_shape_is_skipped_not_guessed(tmp_path, encoded):
    path = tmp_path / RESULT_FINGERPRINTS_FILENAME
    path.write_text(json.dumps({"key": encoded, "status": "PASS"}) + "\n")
    assert load_fingerprints(str(tmp_path)) == {}


def test_an_encoding_problem_does_not_raise_out_of_record_fingerprint(tmp_path, caplog):
    """A ledger must never cost a verification: logged at WARNING, not raised."""
    _proto, src = bgp_workspace(tmp_path)

    class _Ctx:
        root = str(tmp_path)
        active_workspace = None
        workspace_context = None

        def validate_path(self, path):
            return str(tmp_path / path)

    caplog.set_level(logging.WARNING)
    verification._record_fingerprint(
        _Ctx(),
        "protocol-testing/bgp/bgp_tests/t.ivy",
        (str(src), None),  # two parts: the shape the ledger no longer writes
        _entry(),
        tool="ivy_verify",
        result={"success": True},
    )
    assert any(
        r.levelno >= logging.WARNING and "fingerprint" in r.getMessage()
        for r in caplog.records
    )


async def test_ivy_compile_writes_a_four_part_key(tmp_path):
    proto, src = bgp_workspace(tmp_path)
    mcp = get_mcp_app(workspace_root=str(tmp_path))
    compiled = run_result(target="test")
    with (
        patch(
            "ivy_lsp.core.ivy_run.IvyRunner.compile",
            new_callable=AsyncMock,
            return_value=compiled,
        ),
        patch(IMPORTABLE_PATCH, return_value=True),
    ):
        await mcp.call_tool(
            "ivy_compile", {"relative_path": "protocol-testing/bgp/bgp_tests/t.ivy"}
        )
    assert ledger_keys(proto) == [f"{src}\x00\x00\x000"]


async def test_ivy_verify_dates_an_action_run_under_its_four_part_key(tmp_path):
    proto, src = bgp_workspace(tmp_path)
    mcp = get_mcp_app(workspace_root=str(tmp_path))
    with (
        patch(
            "ivy_lsp.core.ivy_run.IvyRunner.check",
            new_callable=AsyncMock,
            return_value=check_run("c"),
        ),
        patch(IMPORTABLE_PATCH, return_value=True),
    ):
        await mcp.call_tool(
            "ivy_verify",
            {
                "relative_path": "protocol-testing/bgp/bgp_tests/t.ivy",
                "isolate": "c",
                "action": "ext:hit",
                "seed": 5,
            },
        )
    assert ledger_keys(proto) == [f"{src}\x00c\x00hit\x005"]


# ---------------------------------------------------------------------------
# 5. The probe cache (controller Ruling 1)
# ---------------------------------------------------------------------------


async def test_a_probe_is_a_hit_while_nothing_changed(tmp_path):
    src = tmp_path / "entry.ivy"
    src.write_text("#lang ivy1.7\n")
    cache = vc.create_probe_cache()
    probe = ok_probe({"c": checkable_isolate("hit")})
    returned = await seed_probe(cache, str(src), probe)
    assert returned == probe
    lookup = vc.cached_probe(cache, str(src))
    assert lookup.fresh is True
    assert lookup.result == probe


async def test_a_probe_is_stale_after_a_closure_edit(tmp_path):
    inc = tmp_path / "inc.ivy"
    inc.write_text("#lang ivy1.7\n")
    src = tmp_path / "entry.ivy"
    src.write_text("#lang ivy1.7\ninclude inc\n")

    class _Resolver:
        def resolve(self, name, from_file):
            return str(tmp_path / f"{name}.ivy")

    cache = vc.create_probe_cache()
    probe = ok_probe({"c": checkable_isolate("hit")})
    with patch.object(IvyRunner, "probe", AsyncMock(return_value=probe)):
        await vc.probe_and_cache(
            cache,
            str(src),
            runner=unstaged_runner(),
            closure=resolve_include_closure(str(src), _Resolver()),
            content_sha=content_sha_for(str(src)),
            timeout=5.0,
        )
    assert vc.cached_probe(cache, str(src)).fresh is True

    inc.write_text("#lang ivy1.7\ntype t\n")
    os.utime(inc, (1, 1))

    lookup = vc.cached_probe(cache, str(src))
    assert lookup.fresh is False
    # The stale entry is still handed back, for known_actions.
    assert lookup.result == probe


async def test_an_absent_probe_is_a_miss(tmp_path):
    lookup = vc.cached_probe(vc.create_probe_cache(), str(tmp_path / "entry.ivy"))
    assert lookup.result is None
    assert lookup.fresh is False


@pytest.mark.parametrize("status", ["timeout", "load_failed", "unparseable"])
async def test_a_failed_probe_is_never_cached(tmp_path, status):
    src = tmp_path / "entry.ivy"
    src.write_text("#lang ivy1.7\n")
    cache = vc.create_probe_cache()
    failed = {
        "status": status,
        "isolates": {},
        "message": f"the probe ended {status}",
        "diagnostics": [],
        "duration_seconds": 0.1,
        "raw_output_tail": "",
    }
    returned = await seed_probe(cache, str(src), failed)
    assert returned == failed
    assert vc.cached_probe(cache, str(src)).result is None
    assert cache == {}


async def test_probe_and_cache_runs_the_probe_as_the_check_runs(tmp_path):
    """The probe opens the file through the runner, as the tool's checks do."""
    stage = tmp_path / "stage"
    stage.mkdir()
    src = tmp_path / "entry.ivy"
    for path in (src, stage / "entry.ivy"):
        path.write_text("#lang ivy1.7\n")
    interpreter = ScriptedInterpreter()
    runner = IvyRunner(interpreter, lambda: RunWorkspace(None, str(stage)))
    await runner.check(str(src))
    await vc.probe_and_cache(
        vc.create_probe_cache(),
        str(src),
        runner=runner,
        closure=resolve_include_closure(str(src), None),
        content_sha=content_sha_for(str(src)),
        timeout=12.5,
    )
    check, probe = interpreter.calls
    assert probe.name == "public_action_probe"
    assert probe.timeout == 12.5
    assert (probe.cwd, probe.argv[-1]) == (check.cwd, check.argv[-1])
    assert probe.cwd == str(stage)


async def test_a_cached_probe_cannot_be_mutated_through_a_lookup(tmp_path):
    src = tmp_path / "entry.ivy"
    src.write_text("#lang ivy1.7\n")
    cache = vc.create_probe_cache()
    await seed_probe(cache, str(src), ok_probe({"c": checkable_isolate("hit")}))
    vc.cached_probe(cache, str(src)).result["isolates"]["c"]["actions"].append("x")
    assert vc.cached_probe(cache, str(src)).result["isolates"]["c"]["actions"] == [
        "hit"
    ]


async def test_the_probe_cache_is_bounded(tmp_path):
    cache = vc.create_probe_cache()
    for index in range(vc.CACHE_MAX_SIZE + 5):
        src = tmp_path / f"f{index}.ivy"
        src.write_text("#lang ivy1.7\n")
        await seed_probe(cache, str(src), ok_probe({}))
    assert len(cache) == vc.CACHE_MAX_SIZE
    assert str(tmp_path / "f0.ivy") not in cache


async def test_a_probe_cache_entry_records_the_closure_fingerprint(tmp_path):
    """Freshness is the verify cache's own closure fingerprint (Ruling 1)."""
    src = tmp_path / "entry.ivy"
    src.write_text("#lang ivy1.7\n")
    cache = vc.create_probe_cache()
    await seed_probe(cache, str(src), ok_probe({}))
    entry = cache[str(src)]
    assert isinstance(entry, CacheEntry)
    assert entry.content_sha == content_sha_for(str(src))
    assert entry.file_mtime == get_file_mtime(str(src))


# ---------------------------------------------------------------------------
# 6. The journal row a per-action run writes (Ruling 4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "seed, expected",
    [
        (None, {"status": "PASS", "isolate": "c", "action": "hit"}),
        (5, {"status": "PASS", "isolate": "c", "action": "hit", "seed": 5}),
    ],
)
async def test_a_per_action_run_journals_its_action(tmp_path, seed, expected):
    import yaml

    state = active_bgp_workspace(tmp_path)
    mcp = get_mcp_app(workspace_root=str(tmp_path))
    args = {
        "relative_path": "protocol-testing/bgp/bgp_tests/t.ivy",
        "isolate": "c",
        "action": "hit",
        "protocol": "bgp",
        "use_cache": False,
    }
    if seed is not None:
        args["seed"] = seed
    with (
        patch(
            "ivy_lsp.core.ivy_run.IvyRunner.check",
            new_callable=AsyncMock,
            return_value=check_run("c"),
        ),
        patch(IMPORTABLE_PATCH, return_value=True),
    ):
        data = json.loads(extract_text(await mcp.call_tool("ivy_verify", args)))
    assert data.get("journal_event_ids"), data
    with open(state / "workflow-journal.yaml") as handle:
        entries = yaml.safe_load(handle)
    assert [e["payload"] for e in entries] == [expected]


# ---------------------------------------------------------------------------
# 7. The schema (41 r2/r6)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def app():
    from ivy_lsp.mcp.server import create_mcp_app

    return create_mcp_app(ToolContext(root="/tmp/test-per-action-verify"))


@pytest.mark.parametrize("name", ["action", "seed", "fan_out"])
async def test_the_field_descriptions_fit_the_200_character_rule(app, name):
    tools = {t.name: t for t in await app.list_tools()}
    text = tools["ivy_verify"].inputSchema["properties"][name]["description"]
    assert 0 < len(text) <= 200, (name, len(text))


async def test_fan_out_no_longer_says_it_is_ignored_with_an_isolate(app):
    tools = {t.name: t for t in await app.list_tools()}
    text = tools["ivy_verify"].inputSchema["properties"]["fan_out"]["description"]
    assert "Ignored with isolate" not in text
    assert "action" in text


async def test_the_description_says_a_per_action_check_is_no_isolate_verdict(app):
    tools = {t.name: t for t in await app.list_tools()}
    text = tools["ivy_verify"].description
    assert "not an isolate verdict" in text
    assert "initialization" in text and "properties" in text


# ---------------------------------------------------------------------------
# 8. Fix round 1: controller Rulings 19, 18a and 17
# ---------------------------------------------------------------------------

#: Ivy's end-of-run refusal as ``ErrorPrinter`` prints it (no location), for an
#: action named ``nope`` (``ivy_check.py:949-950``).
_NOPE_REFUSAL = "error: nope is not an exported action of any isolate"

#: Slice C's ``initializer_checked`` shape: a passed initializer check comes
#: first, so the summary reads as passed and the refusal survives only as
#: ``raw_output``'s last non-empty line (controller Ruling 12).
_INITIALIZER_CHECKED = (
    "Isolate this:\nAny assertions in initializers must be checked ... PASS\n\n"
    + _NOPE_REFUSAL
)


def _parsed_run(raw: str) -> dict:
    """A check-shaped result built by the real parsers.

    ``ivy_check`` exits 1 on an ``IvyError``, so ``success`` is False.
    """
    from ivy_lsp.infra.utils.ivy_output import (
        extract_error_summary,
        parse_check_results,
        parse_ivy_output,
    )

    diagnostics = parse_ivy_output(raw)
    check_results = parse_check_results(raw)
    return {
        "success": False,
        "diagnostics": diagnostics,
        "diagnostic_count": len(diagnostics),
        "error_summary": extract_error_summary(raw, diagnostics, check_results),
        "check_results": check_results,
        "raw_output": raw.strip(),
        "duration_seconds": 0.1,
        "timed_out": False,
        "cannot_run": False,
    }


def _journal_payloads(state):
    import yaml

    with open(state / "workflow-journal.yaml") as handle:
        return [entry["payload"] for entry in yaml.safe_load(handle)]


_UNKNOWN = {
    "status": "ERROR",
    "isolate": "this",
    "reason": "unknown_action",
    "action": "nope",
}


async def test_compact_never_hides_the_refusal_from_the_outcome_or_the_journal(
    tmp_path,
):
    """Ruling 19: the outcome and the row are computed before compact strips.

    The reviewer's reproduction: under the default ``compact=True`` a fresh
    run read INCOMPLETE ``aborted`` (and journalled it) while its cache hit
    read ERROR ``unknown_action``.
    """
    state = active_bgp_workspace(tmp_path)
    run = _parsed_run(_INITIALIZER_CHECKED)
    # The shape's premise: nothing but raw_output's last line names the refusal.
    assert "not an exported action" not in run["error_summary"]
    assert run["diagnostics"] == []
    mcp = get_mcp_app(workspace_root=str(tmp_path))
    args = {
        "relative_path": "protocol-testing/bgp/bgp_tests/t.ivy",
        "isolate": "this",
        "action": "nope",
        "protocol": "bgp",
        "use_cache": True,
    }
    stub = copies_of(run)
    with (
        patch("ivy_lsp.core.ivy_run.IvyRunner.check", stub),
        patch(IMPORTABLE_PATCH, return_value=True),
    ):
        fresh = json.loads(extract_text(await mcp.call_tool("ivy_verify", args)))
        _past_the_retention()
        cached = json.loads(extract_text(await mcp.call_tool("ivy_verify", args)))

    assert stub.await_count == 1
    assert "raw_output" not in fresh, "compact=True still strips what is returned"
    assert (fresh["outcome"]["status"], fresh["outcome"]["reason"]) == (
        "ERROR",
        "unknown_action",
    )
    assert cached["cached"] is True
    for key in ("status", "reason", "detail", "mode", "subject"):
        assert cached["outcome"][key] == fresh["outcome"][key], key
    assert _journal_payloads(state) == [_UNKNOWN]


async def test_the_raw_output_cap_never_cuts_the_refusal_from_the_outcome(tmp_path):
    """Ruling 19: the 2000-character cap applies to what is returned, after."""
    state = active_bgp_workspace(tmp_path)
    filler = "\n".join(f"  trace {index:04d} ok" for index in range(200))
    raw = (
        "Isolate this:\nAny assertions in initializers must be checked ... PASS\n"
        + filler
        + "\n\n"
        + _NOPE_REFUSAL
    )
    assert raw.index(_NOPE_REFUSAL) > 2000
    run = _parsed_run(raw)
    assert "not an exported action" not in run["error_summary"]
    mcp = get_mcp_app(workspace_root=str(tmp_path))
    with (
        patch("ivy_lsp.core.ivy_run.IvyRunner.check", copies_of(run)),
        patch(IMPORTABLE_PATCH, return_value=True),
    ):
        data = json.loads(
            extract_text(
                await mcp.call_tool(
                    "ivy_verify",
                    {
                        "relative_path": "protocol-testing/bgp/bgp_tests/t.ivy",
                        "isolate": "this",
                        "action": "nope",
                        "protocol": "bgp",
                        "compact": False,
                    },
                )
            )
        )

    assert "[cut at 2000 characters" in data["raw_output"]
    assert _NOPE_REFUSAL not in data["raw_output"]
    assert (data["outcome"]["status"], data["outcome"]["reason"]) == (
        "ERROR",
        "unknown_action",
    )
    assert _journal_payloads(state) == [_UNKNOWN]


async def _wire_call(tmp_path, seed):
    """``ivy_verify`` through the registered FastMCP app, as a client sends it.

    Returns:
        ``(refusal, stub)``: the ToolError's text or the handler's
        argument-error message, or None when the call ran.
    """
    from mcp.server.fastmcp.exceptions import ToolError

    from ivy_lsp.mcp.server import create_mcp_app

    (tmp_path / "t.ivy").write_text("#lang ivy1.7\n")
    app = create_mcp_app(ToolContext(root=str(tmp_path)))
    stub = _stub()
    with (
        patch.object(IvyRunner, "check", stub),
        patch(IMPORTABLE_PATCH, return_value=True),
    ):
        try:
            result = await app.call_tool(
                "ivy_verify", {"relative_path": "t.ivy", "isolate": "c", "seed": seed}
            )
        except ToolError as exc:
            return str(exc), stub
    data = json.loads(extract_text(result))
    return (None if data.get("success") is not False else data["message"]), stub


@pytest.mark.parametrize("seed", [True, False, "5", "true", 1.5])
async def test_the_wire_refuses_a_seed_that_is_not_an_int(tmp_path, seed):
    """Ruling 18a: no bool, string or float reaches the run as a seed."""
    refusal, stub = await _wire_call(tmp_path, seed)
    assert refusal is not None, f"seed={seed!r} ran"
    assert "seed" in refusal
    assert stub.await_count == 0


async def test_the_wire_refuses_a_negative_seed_naming_it(tmp_path):
    refusal, stub = await _wire_call(tmp_path, -1)
    assert refusal is not None and "seed=" in refusal
    assert stub.await_count == 0


async def test_the_wire_accepts_an_int_seed(tmp_path):
    refusal, stub = await _wire_call(tmp_path, 3)
    assert refusal is None
    assert stub.await_args.kwargs["seed"] == 3


async def test_with_a_fresh_probe_an_isolate_it_does_not_list_is_refused(tmp_path):
    """Ruling 17: naming isolate= and listing the probe's isolates."""
    cache = vc.create_probe_cache()
    ivy_verify, abs_path = registered_verify(tmp_path, probe_cache=cache)
    await seed_probe(
        cache,
        abs_path,
        ok_probe({"this": checkable_isolate("hit"), "c": checkable_isolate("hit")}),
    )
    stub = _stub()
    data = await _call(ivy_verify, stub, isolate="d", action="hit")
    assert data["success"] is False
    assert "isolate=" in data["message"]
    assert "c, this" in data["message"]
    assert stub.await_count == 0


async def test_with_a_stale_probe_an_unlisted_isolate_passes_through(tmp_path):
    cache = vc.create_probe_cache()
    ivy_verify, abs_path = registered_verify(tmp_path, probe_cache=cache)
    await seed_probe(cache, abs_path, ok_probe({"this": checkable_isolate("hit")}))
    with open(abs_path, "a", encoding="utf-8") as handle:
        handle.write("type t\n")
    stub = _stub(check_run("d"))
    await _call(ivy_verify, stub, isolate="d", action="hit")
    assert stub.await_count == 1


# ---------------------------------------------------------------------------
# 9. Final-review fix wave: controller Rulings 29 and 30
# ---------------------------------------------------------------------------


def test_the_dashboard_lists_a_per_action_only_file_as_neither_verified_nor_failed():
    """Ruling 29: per-action entries, the fold included, never classify a file.

    One action's PASS is not the file's: its fold failed. Before the ruling the
    first entry met for the path decided, so action ``a``'s PASS listed the
    file as verified.
    """
    path = "/a/f.ivy"
    cache = {
        (path, "c", "a", 0): _entry(result={"success": True}),
        (path, "c", "b", 0): _entry(result={"success": False}),
        (path, "c", ACTION_FAN_OUT_SLOT, 0): _entry(result={"success": False}),
    }
    summary = get_cache_summary(cache)
    assert summary["verified_files"] == []
    assert summary["failed_files"] == []
    assert summary["cache_size"] == 3


@pytest.mark.asyncio
async def test_the_dashboard_counts_a_checked_file_as_no_longer_pending(tmp_path):
    """The cache names a file by its absolute path, the file list from the root."""
    from ivy_lsp.mcp.tools.diagnostics_tool import register_diagnostic_tools

    for name in ("passed.ivy", "failed.ivy", "unchecked.ivy"):
        (tmp_path / name).write_text("#lang ivy1.7\n")
    cache = {
        (str(tmp_path / "passed.ivy"), None, None, 0): _entry(result={"success": True}),
        (str(tmp_path / "failed.ivy"), None, None, 0): _entry(
            result={"success": False}
        ),
    }
    _state, ctx = standalone_context(tmp_path)
    tools = {}
    mcp = MagicMock()
    mcp.tool = lambda: lambda fn: tools.setdefault(fn.__name__, fn)
    register_diagnostic_tools(mcp, ctx, lambda: get_cache_summary(cache))

    reply = await tools["ivy_diagnostics"].__wrapped__(mode="dashboard")

    assert (reply["total_files"], reply["verified"], reply["failed"]) == (3, 1, 1)
    assert reply["pending"] == 1


@pytest.mark.asyncio
async def test_a_second_dashboard_counts_a_check_made_after_the_first(tmp_path):
    """No file changes when a file is checked, so no earlier dashboard may answer."""
    for name in ("one.ivy", "two.ivy"):
        (tmp_path / name).write_text("#lang ivy1.7\n")
    app = get_mcp_app(workspace_root=str(tmp_path))

    async def dashboard():
        reply = await app.call_tool("ivy_diagnostics", {"mode": "dashboard"})
        return json.loads(extract_text(reply))

    before = await dashboard()
    with patch.object(IvyRunner, "check", _stub(check_run("d"))):
        await app.call_tool("ivy_verify", {"relative_path": "one.ivy"})
    after = await dashboard()

    assert (before["verified"] + before["failed"], before["pending"]) == (0, 2)
    assert (after["verified"] + after["failed"], after["pending"]) == (1, 1)
    assert "recovered_from" not in after


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["structural", "collisions"])
async def test_the_other_diagnostics_are_answered_again_until_a_file_changes(
    tmp_path, mode
):
    """Only the dashboard is made anew by each call."""
    (tmp_path / "one.ivy").write_text("#lang ivy1.7\n")
    app = get_mcp_app(workspace_root=str(tmp_path))

    async def call():
        reply = await app.call_tool(
            "ivy_diagnostics", {"relative_path": "one.ivy", "mode": mode}
        )
        return json.loads(extract_text(reply))

    first, second = await call(), await call()
    (tmp_path / "one.ivy").write_text("#lang ivy1.7\ntype t\n")
    third = await call()

    assert ["recovered_from" in r for r in (first, second, third)] == [
        False,
        True,
        False,
    ]


@pytest.mark.parametrize("slot", [None, "c", FAN_OUT_CACHE_SLOT])
@pytest.mark.parametrize("success", [True, False])
def test_a_whole_scope_entry_still_classifies_its_file(slot, success):
    """A whole-file, whole-isolate or isolate fan-out entry classifies its file.

    A per-action entry met first for the same path no longer takes precedence.
    """
    path = "/a/f.ivy"
    cache = {
        (path, "c", "a", 0): _entry(result={"success": not success}),
        (path, slot, None, 0): _entry(result={"success": success}),
    }
    summary = get_cache_summary(cache)
    assert summary["verified_files"] == ([path] if success else [])
    assert summary["failed_files"] == ([] if success else [path])


@pytest.mark.parametrize("raw_key", [None, 5], ids=["null", "int"])
def test_a_record_whose_key_is_not_a_string_is_skipped_and_logged(
    tmp_path, caplog, raw_key
):
    """Ruling 30: a null or non-string key is undecodable, never an AttributeError."""
    path = tmp_path / RESULT_FINGERPRINTS_FILENAME
    path.write_text(json.dumps({"key": raw_key, "status": "PASS"}) + "\n")
    caplog.set_level(logging.WARNING)
    assert load_fingerprints(str(tmp_path)) == {}
    assert any(
        record.levelno == logging.WARNING and "skipping key" in record.getMessage()
        for record in caplog.records
    )


def test_compacting_a_ledger_with_non_string_keys_does_not_raise(tmp_path, monkeypatch):
    """The escape Ruling 30 closes: compaction reads through `load_fingerprints`.

    ``append_fingerprint`` suppresses only ``OSError`` around the compaction,
    so an ``AttributeError`` from a null key escaped the append.
    """
    ledger = tmp_path / RESULT_FINGERPRINTS_FILENAME
    ledger.write_text(
        json.dumps({"key": None, "status": "PASS"})
        + "\n"
        + json.dumps({"key": 5, "status": "PASS"})
        + "\n"
    )
    monkeypatch.setattr(vc, "FINGERPRINT_LEDGER_MAX_BYTES", 0)
    key = ("/a/f.ivy", "c", None, 0)
    append_fingerprint(str(tmp_path), key, _entry(), tool="ivy_verify", status="PASS")
    # The compaction ran: only the decodable record is left on disk.
    assert len(ledger.read_text().splitlines()) == 1
    assert list(load_fingerprints(str(tmp_path))) == [key]
