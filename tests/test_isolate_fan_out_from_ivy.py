"""The isolate fan-out takes its isolates from Ivy's own load of the entry point.

``ivy_verify(fan_out=True)`` with no ``isolate=`` runs one check for each
isolate Ivy's whole-file check of the entry point would check, under the full
name Ivy gives it, read from the public-action probe's load of the file. The
semantic model's isolate rows are never read: every stored row is named
``iso``, which no ``isolate=`` spelling reaches, and a Language Server's
analysis writes none. An isolate Ivy's whole-file check skips (``trusted``, an
``extract``) is not run, and the top-level scope ``this`` is never a subject.

When the probe gives no list, no check runs and the reply says so, as the
per-action fan-out's probe outcomes do. When it lists no isolate to fan out
over, the whole file runs, as before, and its run is cached.
"""

from __future__ import annotations

import asyncio
import contextlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ivy_lsp.core.adapters.null_adapter import (
    NullAstEnrichmentAdapter,
    NullCompilerAdapter,
)
from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.tools import verification
from ivy_lsp.mcp.tools import verification_cache as vc
from ivy_lsp.mcp.tools import verify_journal
from tests.helpers.null_parser import NullParserAdapter
from tests.test_action_fan_out import _probe_status
from tests.test_per_action_verify import (
    _check_run,
    _checkable,
    _failed,
    _FakeMcp,
    _payload,
    _probe,
    _register,
    _seed_probe,
    _skipped,
)
from tests.test_public_action_probe import _child_env, requires_ivy  # noqa: F401

pytestmark = pytest.mark.unit

_PROBE_PATCH = "ivy_lsp.mcp.tools.verification_cache.probe_public_actions"
_NO_CHECK_RAN = "verify_result not journalled: no check ran"
_NONE_TO_CHECK = (
    "ivy_check would check no isolate of this file or its includes but the "
    "top-level scope"
)
_TRUSTED = _skipped("trusted", "it is a trusted isolate, which ivy_check never checks")
_EXTRACT = _skipped("extract", "it is an extract, so nothing in it is verified")


class _Clock:
    """A monotonic clock the stubs advance by hand."""

    def __init__(self) -> None:
        self.t = 0.0

    def monotonic(self) -> float:
        return self.t


def _by_isolate(clock=None, spend=0.0):
    """A ``shared_ivy_check`` stub answering a passing run for any isolate."""

    async def _run(**kwargs):
        if clock is not None:
            clock.t += spend
        return _check_run(kwargs.get("isolate") or "this")

    return AsyncMock(side_effect=_run)


async def _fan_out(ivy_verify, stub, probe_stub=None, clock=None, **kwargs):
    """Call ``ivy_verify(fan_out=True)`` with no isolate, the stubs in place.

    With no *probe_stub* the real probe runs, on real Ivy.
    """
    probe_patch = (
        patch(_PROBE_PATCH, probe_stub)
        if probe_stub is not None
        else contextlib.nullcontext()
    )
    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(verification, "ivy_entry_importable", return_value=True),
        probe_patch,
    ):
        if clock is None:
            result = await ivy_verify(relative_path="entry.ivy", fan_out=True, **kwargs)
        else:
            with patch.object(verification, "time", clock):
                result = await ivy_verify(
                    relative_path="entry.ivy", fan_out=True, **kwargs
                )
    return _payload(result)


def _run_isolates(stub):
    return [call.kwargs["isolate"] for call in stub.await_args_list]


# ---------------------------------------------------------------------------
# Against real Ivy: the probe's load names the isolates
# ---------------------------------------------------------------------------

# One module declaring `isolate iso = this`, instantiated twice at top level, as
# bgp's serdes modules are: Ivy names the two isolates `a.iso` and `b.iso`.
_TWO_INSTANCES = """\
#lang ivy1.7

module counter = {
    relation seen
    after init {
        seen := false
    }
    action mark = {
        seen := true
    }
    invariant seen | ~seen
    isolate iso = this
}

instance a : counter
instance b : counter

export a.mark
export b.mark
"""

_TRUSTED_AND_EXTRACT = """\
#lang ivy1.7

type t

isolate counter = {
    relation seen(X:t)
    after init {
        seen(X) := false
    }
    export action mark(x:t) = {
        seen(x) := true
    }
    invariant seen(X) | ~seen(X)
}

extract counter_impl = counter

trusted isolate helper = {
    relation flag
    after init {
        flag := false
    }
    export action poke = {
        flag := true
    }
}
"""

# `stack.ivy` includes nothing, so parsed alone it cannot expand the sequence;
# Ivy's load of the entry, which includes `collections`, does.
_ENTRY_OF_A_STACK = "#lang ivy1.7\n\ninclude collections\ninclude stack\n"
_STACK_WITHOUT_INCLUDES = """\
#lang ivy1.7

object thing = {
    instance idx : unbounded_sequence
}
"""


@requires_ivy
async def test_two_instances_of_one_module_fan_out_under_ivys_names(
    tmp_path, _child_env
):
    """Ivy's names, never the bare ``iso`` every stored model row carries.

    The context's model holds the stored rows' shape, two rows named ``iso``,
    which the fan-out used to run as one ``isolate=iso`` that Ivy rejects.
    """
    ivy_verify, _ = _register(tmp_path, isolates=("iso", "iso"), source=_TWO_INSTANCES)
    stub = _by_isolate()

    data = await _fan_out(ivy_verify, stub, timeout=120.0)

    assert _run_isolates(stub) == ["a.iso", "b.iso"]
    assert data["fan_out"] is True
    assert data["isolates"] == ["a.iso", "b.iso"]


@requires_ivy
async def test_a_trusted_isolate_and_an_extract_are_not_run(tmp_path, _child_env):
    """Ivy's whole-file check skips both, so the fan-out does too."""
    ivy_verify, _ = _register(tmp_path, source=_TRUSTED_AND_EXTRACT)
    stub = _by_isolate()

    data = await _fan_out(ivy_verify, stub, timeout=120.0)

    assert _run_isolates(stub) == ["counter"]
    assert data["isolates"] == ["counter"]


@requires_ivy
async def test_an_isolate_expanded_in_a_file_without_its_include_is_run(
    tmp_path, _child_env
):
    """No model row could hold it; Ivy's load of the entry names it."""
    (tmp_path / "stack.ivy").write_text(_STACK_WITHOUT_INCLUDES)
    ivy_verify, _ = _register(tmp_path, source=_ENTRY_OF_A_STACK)
    stub = _by_isolate()

    data = await _fan_out(ivy_verify, stub, timeout=120.0)

    assert _run_isolates(stub) == ["thing.idx.iso"]
    assert data["fan_out"] is True


# ---------------------------------------------------------------------------
# A Language Server's route takes the same list
# ---------------------------------------------------------------------------


class _ModelWithNoIsolateRow:
    """A Language Server's model: its analysis writes no isolate row."""

    def get_nodes_in_file(self, _filepath: str) -> list:
        return []

    def get_nodes_by_type(self, _node_type: type) -> list:
        return []


def _language_server(tmp_path):
    """ivy_verify registered over a Language Server's sidecar context."""
    (tmp_path / "entry.ivy").write_text("#lang ivy1.7\n")
    server = MagicMock()
    server._indexer = SimpleNamespace(
        resolver=IncludeResolver(str(tmp_path)),
        _workspace_root=str(tmp_path),
        get_deep_index_progress=lambda: {
            "running": False,
            "total_test_files": 1,
            "completed_test_files": 1,
            "current_file": None,
            "started_at": 1.0,
            "file_status_count": 0,
            "file_statuses": {},
        },
    )
    server._semantic_model = _ModelWithNoIsolateRow()
    server._workspace_context = None
    server.analysis_pipeline = AnalysisPipeline(
        model=SemanticModel(),
        parser_adapter=NullParserAdapter(),
        enrichment_adapter=NullAstEnrichmentAdapter(),
        compiler_adapter=NullCompilerAdapter(),
    )
    ctx = ToolContext.from_lsp_server(server)
    mcp = _FakeMcp()
    verification.register_verification_tools(mcp, ctx)
    return mcp.tools["ivy_verify"]


async def test_a_language_server_fans_out_over_the_probes_list(tmp_path):
    """Its model holds no isolate row, and the fan-out never reads one."""
    ivy_verify = _language_server(tmp_path)
    stub = _by_isolate()
    probe = AsyncMock(
        return_value=_probe(
            {
                "a.iso": _checkable("a.mark"),
                "b.iso": _checkable("b.mark"),
                "this": _checkable("a.mark", "b.mark"),
            }
        )
    )

    data = await _fan_out(ivy_verify, stub, probe)

    assert _run_isolates(stub) == ["a.iso", "b.iso"]
    assert data["fan_out"] is True
    assert "fan_out_skipped_reason" not in data


# ---------------------------------------------------------------------------
# When the probe gives no list, no check runs
# ---------------------------------------------------------------------------


async def _no_list(tmp_path, probe, clock=None, timeout=None):
    """Run a fan-out whose probe gives no list twice; return the first reply.

    The second call proves nothing was cached and that the in-flight slot was
    released: a leaked slot would hold it in the 60-second dedup poll.
    """
    ivy_verify, _ = _register(tmp_path)
    probe_stub = (
        probe if isinstance(probe, AsyncMock) else AsyncMock(return_value=probe)
    )
    stub = _by_isolate()
    kwargs = {"protocol": "bgp", "use_cache": True}
    if timeout is not None:
        kwargs["timeout"] = timeout
    with patch.object(
        verify_journal, "journal_verify_result", return_value=[]
    ) as journal:
        first = await asyncio.wait_for(
            _fan_out(ivy_verify, stub, probe_stub, clock=clock, **kwargs), 5
        )
        second = await asyncio.wait_for(
            _fan_out(ivy_verify, stub, probe_stub, clock=clock, **kwargs), 5
        )
    assert stub.await_count == 0, "a check ran"
    assert journal.call_count == 0, "a verify_result row was written"
    assert probe_stub.await_count == 2, "a probe that gave no list was cached"
    for data in (first, second):
        assert data["success"] is False
        assert data["fan_out"] is True
        assert data.get("cached") is not True
        assert any(w.startswith(_NO_CHECK_RAN) for w in data["warnings"]), data
        assert data["outcome"]["mode"] == "fan_out"
        _outcome.validate(data["outcome"])
    return first


async def test_a_probe_timeout_is_incomplete_timeout_with_no_check_run(tmp_path):
    data = await _no_list(
        tmp_path,
        _probe_status("timeout", "the public-action probe did not finish: Timed out"),
    )

    out = data["outcome"]
    assert (out["status"], out["reason"]) == (_outcome.INCOMPLETE, "timeout")
    assert out["detail"] == (
        "fan-out: Ivy's load of this file and its includes used the budget "
        "before any isolate could run, and the isolates are unknown (the "
        "public-action probe did not finish: Timed out)"
    )
    assert data["isolates"] == []


async def test_a_file_ivy_cannot_load_fails_with_its_error_and_no_check_run(
    tmp_path,
):
    message = "entry.ivy: line 3: error: unknown symbol: nosuch"
    diagnostics = [
        {
            "file": "entry.ivy",
            "line": 3,
            "severity": "error",
            "message": "unknown symbol: nosuch",
        }
    ]
    data = await _no_list(tmp_path, _probe_status("load_failed", message, diagnostics))

    out = data["outcome"]
    assert (out["status"], out["reason"]) == (_outcome.FAIL, "diagnostic_error")
    assert out["detail"] == f"fan-out: {message}"
    assert data["diagnostics"] == diagnostics


async def test_an_unreadable_probe_is_an_internal_error_with_no_check_run(tmp_path):
    message = "the public-action probe printed no result line"
    data = await _no_list(tmp_path, _probe_status("unparseable", message))

    out = data["outcome"]
    assert (out["status"], out["reason"]) == (_outcome.ERROR, "internal_error")
    assert out["detail"] == f"fan-out: {message}"


async def test_a_probe_that_used_the_budget_runs_no_isolate(tmp_path):
    """Decided before any isolate's run, so it is a no-run verdict, uncached.

    The probe itself was ``ok``, so it is cached: the next call reads it for
    nothing and runs the isolates, which shows the verdict was not kept.
    """
    ivy_verify, _ = _register(tmp_path)
    clock = _Clock()

    async def _probe_run(*_args, **_kwargs):
        clock.t += 100.0
        return _probe(
            {
                "a.iso": _checkable("a.mark"),
                "b.iso": _checkable("b.mark"),
                "this": _checkable("a.mark", "b.mark"),
            }
        )

    probe_stub = AsyncMock(side_effect=_probe_run)
    stub = _by_isolate()
    kwargs = {"protocol": "bgp", "use_cache": True, "timeout": 100.0}
    with patch.object(
        verify_journal, "journal_verify_result", return_value=[]
    ) as journal:
        data = await asyncio.wait_for(
            _fan_out(ivy_verify, stub, probe_stub, clock=clock, **kwargs), 5
        )
    assert stub.await_count == 0, "a check ran"
    assert journal.call_count == 0, "a verify_result row was written"
    assert any(w.startswith(_NO_CHECK_RAN) for w in data["warnings"]), data
    assert data["success"] is False
    assert data["fan_out"] is True
    _outcome.validate(data["outcome"])

    again = await asyncio.wait_for(
        _fan_out(ivy_verify, stub, probe_stub, clock=clock, **kwargs), 5
    )
    assert probe_stub.await_count == 1
    assert _run_isolates(stub) == ["a.iso", "b.iso"]
    assert again["cached"] is False
    assert again["probe_seconds"] == 0.0

    out = data["outcome"]
    assert (out["status"], out["reason"]) == (_outcome.INCOMPLETE, "timeout")
    assert out["detail"] == (
        "fan-out: Ivy's load of this file and its includes used the budget "
        "(100.00 of 100.00 s) before any isolate could run"
    )
    assert out["evidence"]["unevaluated"] == ["a.iso", "b.iso", "this"]
    assert data["isolates"] == ["a.iso", "b.iso"]
    assert data["isolates_skipped"] == ["a.iso", "b.iso"]
    assert data["probe_seconds"] == 100.0


# ---------------------------------------------------------------------------
# When the probe lists no isolate to fan out over, the whole file runs
# ---------------------------------------------------------------------------


async def test_a_file_whose_isolates_ivy_never_checks_runs_whole_and_is_cached(
    tmp_path,
):
    """Only ``this``, a trusted isolate and an extract: nothing to fan out over.

    The whole-file run gets what the probe left of the caller's timeout.
    """
    ivy_verify, _ = _register(tmp_path)
    clock = _Clock()

    async def _probe_run(*_args, **_kwargs):
        clock.t += 10.0
        return _probe(
            {
                "helper": _TRUSTED,
                "counter_impl": _EXTRACT,
                "this": _checkable("helper.poke"),
            }
        )

    probe_stub = AsyncMock(side_effect=_probe_run)
    stub = _by_isolate()

    first = await _fan_out(
        ivy_verify, stub, probe_stub, clock=clock, timeout=100.0, use_cache=True
    )
    second = await _fan_out(
        ivy_verify, stub, probe_stub, clock=clock, timeout=100.0, use_cache=True
    )

    assert _run_isolates(stub) == [None]
    assert stub.await_args.kwargs["timeout"] == pytest.approx(90.0)
    assert first["fan_out"] is False
    assert first["fan_out_skipped_reason"] == _NONE_TO_CHECK
    assert first["probe_seconds"] == 10.0
    assert first["cached"] is False
    assert second["cached"] is True, "the whole-file run was not kept"
    assert second["fan_out_skipped_reason"] == _NONE_TO_CHECK


# ---------------------------------------------------------------------------
# What runs, and what the reply says
# ---------------------------------------------------------------------------


async def test_an_isolate_ivy_could_not_create_is_run_like_any_other(tmp_path):
    """``ivy_check isolate=b`` reports Ivy's own error for it, as a whole run would."""
    ivy_verify, _ = _register(tmp_path)
    probe = AsyncMock(
        return_value=_probe(
            {
                "a": _checkable("a.go"),
                "b": _failed("error: Call out to c.poke may have visible effect"),
                "this": _checkable("a.go"),
            }
        )
    )
    stub = _by_isolate()

    data = await _fan_out(ivy_verify, stub, probe)

    assert _run_isolates(stub) == ["a", "b"]
    assert data["isolates"] == ["a", "b"]


async def test_a_fresh_cached_probe_runs_no_probe_and_costs_nothing(tmp_path):
    cache = vc.create_probe_cache()
    ivy_verify, abs_path = _register(tmp_path, probe_cache=cache)
    await _seed_probe(
        cache, abs_path, _probe({"a": _checkable("a.go"), "this": _checkable("a.go")})
    )
    stub = _by_isolate()

    data = await _fan_out(
        ivy_verify, stub, AsyncMock(side_effect=AssertionError("the probe ran"))
    )

    assert _run_isolates(stub) == ["a"]
    assert data["probe_seconds"] == 0.0


async def test_the_isolate_fan_outs_probe_serves_a_later_action_fan_out(tmp_path):
    """One probe per file, whichever fan-out asked first."""
    ivy_verify, _ = _register(tmp_path)
    probe = AsyncMock(
        return_value=_probe({"a": _checkable("a.go"), "this": _checkable("a.go")})
    )
    stub = _by_isolate()

    await _fan_out(ivy_verify, stub, probe)
    assert probe.await_count == 1, "the isolate fan-out did not ask the probe"
    action = await _fan_out(ivy_verify, stub, probe, isolate="a")

    assert probe.await_count == 1, "the action fan-out probed again"
    assert action["outcome"]["mode"] == "action_fan_out"


async def test_this_is_never_a_subject_and_the_reply_carries_the_probes_time(
    tmp_path,
):
    """The isolates run in the probe's sorted order, under what it left."""
    ivy_verify, _ = _register(tmp_path)
    clock = _Clock()

    async def _probe_run(*_args, **_kwargs):
        clock.t += 20.0
        return _probe(
            {
                "b": _checkable("b.go"),
                "a": _checkable("a.go"),
                "this": _checkable("a.go", "b.go"),
            }
        )

    stub = _by_isolate(clock, spend=1.0)

    data = await _fan_out(
        ivy_verify, stub, AsyncMock(side_effect=_probe_run), clock=clock, timeout=100.0
    )

    assert _run_isolates(stub) == ["a", "b"]
    assert "this" not in data["outcome"]["evidence"]["subjects"]
    assert "this" in data["outcome"]["evidence"]["unevaluated"]
    assert data["probe_seconds"] == 20.0
    assert data["isolate_budgets"]["a"] == pytest.approx(40.0)
