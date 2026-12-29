"""ivy_index witnesses. Three of these four incidents cost dedicated investigations.

A degraded parse tier and a refused process pool both produce a plausible,
complete-looking index. No status enum can express either, so the witness
fields carry them.

The tier rule is the delicate one. ``default_parse_tier`` records build
*policy*, not capability: a ``fast`` build writes ``lexer`` for every file even
where the parser was importable. apt's manifest showed 325 files at ``lexer``
with zero parse errors and nothing wrong with it, so a rule that fired on the
lexer share alone would flag every correct fast build. Degradation is ``lexer``
output the policy did not ask for, or ``lexer`` output alongside a Tier-1
parse error.

The payload shapes here are the ones ``IndexBuilder`` actually produces --
``{"summaries": [...]}``, tier keys ``ast``/``lexer``/``regex``/``unknown`` --
and the cases that matter are driven through a real build rather than
hand-written, because a rule asserted against an invented shape is a rule that
can never fire.
"""

from __future__ import annotations

import concurrent.futures
import concurrent.futures.process
import json
from pathlib import Path

import pytest

IVY_ROOT = Path(__file__).resolve().parent.parent

from ivy_lsp.lsp.index_builder import IndexBuilder, IndexJob  # noqa: E402
from ivy_lsp.mcp import outcome as oc  # noqa: E402
from tests.helpers.log_records import without_session_notice  # noqa: E402
from tests.helpers.process_pools import (  # noqa: E402
    PoolRefusedItsQueueThread,
    PoolRefusedItsThread,
    failing_pool,
    pool_refused_a_later_worker,
)

pytestmark = pytest.mark.unit


SAMPLE_IVY = (
    "#lang ivy1.7\n\ntype packet\n\nrelation seen(P:packet)\n\n"
    "after init {\n    seen(P) := false\n}\n"
)
#: Unbalanced parenthesis plus an illegal character: Tier 1 raises, the file
#: falls to the lexer, and the manifest records a parse_error.
BROKEN_IVY = (
    "#lang ivy1.7\n\ntype packet\n\nrelation seen(P:packet\n\n"
    "after init {\n    seen(P) := ???\n}\n"
)


def _protocol(tmp_path: Path, files: dict[str, str]):
    """A real one-protocol workspace, so the builder is exercised end to end."""
    from ivy_lsp.core.workspace.detection import WorkspaceConfig

    proto_dir = tmp_path / "protocol-testing" / "demo"
    proto_dir.mkdir(parents=True)
    for rel, body in files.items():
        target = proto_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body)
    config = WorkspaceConfig(workspace_root=str(tmp_path), detected_by="test")
    return str(tmp_path), str(proto_dir), config


def _outcome_of(summary: dict) -> dict:
    return oc.compute_index_outcome({"summaries": [summary]})


# ---------------------------------------------------------------------------
# Driven through a real build
# ---------------------------------------------------------------------------


class TestPolicyLexerIsNotDegradation:
    """The crying-wolf guard: a deliberate fast build must stay `genuine`."""

    def test_a_fast_build_is_not_flagged(self, tmp_path):
        root, proto, config = _protocol(tmp_path, {"types.ivy": SAMPLE_IVY})
        summary = IndexBuilder(root, config, fast=True).build_protocol(proto)

        assert summary["parse_tiers"] == {"lexer": 1}
        assert summary["default_parse_tier"] == "lexer"
        assert summary["parse_errors"] == 0

        out = _outcome_of(summary)
        assert out["status"] == oc.PASS
        assert out["confidence"]["level"] == "genuine"
        assert "lexer_tier_parse" not in out["confidence"]["qualifiers"]
        oc.validate(out)

    def test_a_full_build_that_fell_to_the_lexer_is_flagged(self, tmp_path):
        """Same tier counts as the fast build above; only the policy differs."""
        root, proto, config = _protocol(tmp_path, {"types.ivy": BROKEN_IVY})
        summary = IndexBuilder(root, config, fast=False).build_protocol(proto)

        assert summary["parse_tiers"] == {"lexer": 1}
        assert summary["default_parse_tier"] == "ast"
        assert summary["parse_errors"] == 1

        out = _outcome_of(summary)
        assert out["confidence"]["level"] == "potentially_spurious"
        assert "lexer_tier_parse" in out["confidence"]["qualifiers"]
        oc.validate(out)

    def test_a_clean_full_build_passes_without_qualifiers(self, tmp_path):
        root, proto, config = _protocol(tmp_path, {"types.ivy": SAMPLE_IVY})
        summary = IndexBuilder(root, config).build_protocol(proto)

        assert summary["parse_tiers"] == {"ast": 1}
        out = _outcome_of(summary)
        assert out["status"] == oc.PASS
        assert out["confidence"]["level"] == "genuine"
        assert out["confidence"]["qualifiers"] == []
        oc.validate(out)


class TestSequentialFallbackIsSurfaced:
    @pytest.mark.parametrize("refusal", [PermissionError, NotImplementedError])
    def test_a_refused_process_pool_reaches_the_outcome(
        self, tmp_path, monkeypatch, refusal
    ):
        """A refused pool must reach the outcome, not just the log.

        ProcessPoolExecutor raises PermissionError under the Bash sandbox, or
        NotImplementedError where the system has too few semaphores, and the
        builder degrades to sequential. Only logging that is how a run
        whose parallel path never executed still reported green.
        """

        class _Refused:
            def __init__(self, *args, **kwargs):
                raise refusal("no process pool here")

        monkeypatch.setattr(
            concurrent.futures, "ProcessPoolExecutor", _Refused, raising=True
        )
        sources = {
            f"f{i}.ivy": SAMPLE_IVY.replace("packet", f"packet{i}") for i in range(6)
        }
        root, proto, config = _protocol(tmp_path, sources)
        summary = IndexBuilder(root, config, workers=4).build_protocol(proto)

        assert summary["execution_mode"] == "sequential_fallback"
        assert summary["fallback_reason"] == refusal.__name__

        out = _outcome_of(summary)
        witness = out["evidence"]["witness"]
        assert witness["execution_mode"] == "sequential_fallback"
        assert witness["fallback_reason"] == refusal.__name__
        assert "sandbox_degraded" in out["confidence"]["qualifiers"]
        oc.validate(out)

    @pytest.mark.parametrize("pool", [PoolRefusedItsThread, PoolRefusedItsQueueThread])
    def test_a_pool_refused_one_of_its_threads_reaches_the_outcome(
        self, tmp_path, monkeypatch, pool
    ):
        monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", pool)
        sources = {f"f{i}.ivy": SAMPLE_IVY for i in range(6)}
        root, proto, config = _protocol(tmp_path, sources)
        summary = IndexBuilder(root, config, workers=4).build_protocol(proto)

        assert summary["parse_tiers"] == {"ast": 6}
        assert summary["errors"] is None
        assert summary["execution_mode"] == "sequential_fallback"
        assert summary["fallback_reason"] == "BlockingIOError"

    def test_a_pool_refused_its_thread_at_the_interpreters_end_says_so(
        self, tmp_path, monkeypatch
    ):
        """The refusal's own words reach the caller, not those of a failed close."""

        class _AtTheEnd(PoolRefusedItsThread):
            words = "can't create new thread at interpreter shutdown"

        monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", _AtTheEnd)
        sources = {f"f{i}.ivy": SAMPLE_IVY for i in range(6)}
        root, proto, config = _protocol(tmp_path, sources)
        with pytest.raises(RuntimeError, match="at interpreter shutdown"):
            IndexBuilder(root, config, workers=4).build_protocol(proto)

    def test_a_pool_refused_a_later_worker_reaches_the_outcome(
        self, tmp_path, monkeypatch
    ):
        """The build then reads every file itself, and ends whole."""
        pool = pool_refused_a_later_worker(takes=3)
        monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", pool)
        sources = {f"f{i}.ivy": SAMPLE_IVY for i in range(6)}
        root, proto, config = _protocol(tmp_path, sources)
        summary = IndexBuilder(root, config, workers=4).build_protocol(proto)

        assert summary["parse_tiers"] == {"ast": 6}
        assert summary["errors"] is None
        assert summary["execution_mode"] == "sequential_fallback"
        assert summary["fallback_reason"] == "BlockingIOError"
        # The files that waited for the worker are not read by the pool too.
        assert len(pool.read) == 1

    @pytest.mark.parametrize("takes", [None, 4], ids=["its-results", "the-hand-out"])
    def test_a_file_a_broken_pool_did_not_read_is_in_the_index(
        self, tmp_path, monkeypatch, caplog, takes
    ):
        broken = concurrent.futures.process.BrokenProcessPool("a worker died")
        pool = failing_pool(broken, reads=2, takes=takes)
        monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", pool)
        sources = {f"f{i}.ivy": SAMPLE_IVY for i in range(6)}
        root, proto, config = _protocol(tmp_path, sources)
        summary = IndexBuilder(root, config, workers=4).build_protocol(proto)

        assert len(pool.read) == 2
        assert summary["files"] == 6
        assert summary["parse_tiers"] == {"ast": 6}
        assert summary["errors"] is None
        assert summary["execution_mode"] == "parallel"
        records = without_session_notice(caplog.records)
        warned = [r.getMessage() for r in records if r.levelname == "WARNING"]
        assert warned == [
            "The process pool broke and gave no result for 4 of 6 files; "
            "reading them one by one"
        ]

    def test_a_workers_own_error_is_an_error_and_its_file_is_not_read_again(
        self, tmp_path, monkeypatch, caplog
    ):
        pool = failing_pool(ValueError("bad file"), reads=5)
        monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", pool)
        sources = {f"f{i}.ivy": SAMPLE_IVY for i in range(6)}
        root, proto, config = _protocol(tmp_path, sources)
        summary = IndexBuilder(root, config, workers=4).build_protocol(proto)

        assert len(pool.read) == 5
        assert summary["parse_tiers"]["ast"] == 5
        assert [text.partition(":")[0] for text in summary["errors"]] == [
            "worker error"
        ]
        assert "bad file" in summary["errors"][0]
        assert not [r for r in caplog.records if "one by one" in r.getMessage()]

    def test_a_deliberate_sequential_build_is_not_a_fallback(self, tmp_path):
        root, proto, config = _protocol(tmp_path, {"types.ivy": SAMPLE_IVY})
        summary = IndexBuilder(root, config, workers=1).build_protocol(proto)

        assert summary["execution_mode"] == "sequential"
        assert summary["fallback_reason"] is None
        assert (
            "sandbox_degraded" not in _outcome_of(summary)["confidence"]["qualifiers"]
        )

    def test_a_fallback_does_not_leak_onto_the_next_protocol(self, tmp_path):
        """build_all reuses one builder, so the mode has to reset per protocol."""
        root, proto, config = _protocol(tmp_path, {"types.ivy": SAMPLE_IVY})
        builder = IndexBuilder(root, config, workers=4)
        builder._execution_mode = "sequential_fallback"
        builder._fallback_reason = "PermissionError"

        summary = builder.build_protocol(proto)
        assert summary["execution_mode"] == "sequential"
        assert summary["fallback_reason"] is None


class TestZeroIndexedWithSourcesPresent:
    def test_sources_the_resolver_never_reaches_are_vacuous(self, tmp_path):
        """Zero indexed while sources exist is a defect, not a fact about scope.

        A schema-v1 stub was written over an intact 15 MB v2 index and the
        manifest read `indexed: 0` while the payload sat there untouched. Here
        the sources are real but sit under a pruned directory basename, so the
        build honestly indexes nothing while sources exist.
        """
        root, proto, config = _protocol(tmp_path, {"build/types.ivy": SAMPLE_IVY})
        summary = IndexBuilder(root, config).build_protocol(proto)

        assert summary["files"] == 0
        assert summary["files_available"] == 1

        out = _outcome_of(summary)
        assert out["status"] == oc.VACUOUS
        assert out["reason"] == "empty_scope"
        assert "1 available" in out["detail"]
        oc.validate(out)

    def test_a_protocol_with_no_sources_is_no_evidence_not_empty_scope(self, tmp_path):
        root, proto, config = _protocol(tmp_path, {"README.md": "not ivy\n"})
        summary = IndexBuilder(root, config).build_protocol(proto)

        assert summary["files_available"] == 0
        out = _outcome_of(summary)
        assert out["status"] == oc.VACUOUS
        assert out["reason"] == "no_evidence"
        oc.validate(out)


class TestRefusedTierDowngrade:
    def test_the_peers_refusal_is_typed_as_an_error(self, tmp_path):
        """The peer's guard is typable in place, without restructuring it.

        It returns rather than raising, so the refusal arrives at the outcome
        unchanged. Without this it read as a generic internal_error.
        """
        root, proto, config = _protocol(tmp_path, {"types.ivy": SAMPLE_IVY})
        IndexBuilder(root, config, fast=False).build_protocol(proto)
        summary = IndexBuilder(root, config, fast=True).build_protocol(proto)

        assert summary["status"] == "refused_tier_downgrade"

        out = _outcome_of(summary)
        assert out["status"] == oc.ERROR
        assert out["reason"] == "schema_downgrade"
        assert out["detail"] == summary["errors"][0]
        assert out["evidence"]["witness"]["refused_protocols"] == ["demo"]
        oc.validate(out)

    def test_the_deliberate_override_is_not_an_error(self, tmp_path):
        root, proto, config = _protocol(tmp_path, {"types.ivy": SAMPLE_IVY})
        IndexBuilder(root, config, fast=False).build_protocol(proto)
        summary = IndexBuilder(
            root, config, fast=True, allow_tier_downgrade=True
        ).build_protocol(proto)

        assert summary["status"] == "ok"
        assert _outcome_of(summary)["status"] == oc.PASS


class TestStagingWitness:
    def test_the_staging_fact_sits_next_to_the_tier_counts(self, tmp_path):
        root, proto, config = _protocol(tmp_path, {"types.ivy": SAMPLE_IVY})
        summary = IndexBuilder(root, config).build_protocol(proto)

        assert summary["staging_dir_present"] is True
        assert (
            _outcome_of(summary)["evidence"]["witness"]["staging_dir_present"] is True
        )


# ---------------------------------------------------------------------------
# The recorded incidents, at their measured magnitudes
# ---------------------------------------------------------------------------


class TestRecordedIncidents:
    def test_the_quic_staging_gc_is_flagged(self):
        """The QUIC staging-GC incident, at its measured magnitude.

        39 of 199 files fell to the lexer tier because the staging dir was
        GC'd mid-build. The sources were fine.
        """
        out = oc.compute_index_outcome(
            {
                "summaries": [
                    {
                        "protocol": "quic",
                        "status": "ok",
                        "files": 199,
                        "files_available": 199,
                        "parse_tiers": {"ast": 160, "lexer": 39},
                        "default_parse_tier": "ast",
                        "parse_errors": 39,
                        "staging_dir_present": False,
                        "execution_mode": "parallel",
                        "fallback_reason": None,
                    }
                ]
            }
        )
        assert out["status"] == oc.PASS
        assert out["confidence"]["level"] == "potentially_spurious"
        assert "lexer_tier_parse" in out["confidence"]["qualifiers"]
        assert out["evidence"]["witness"]["staging_dir_present"] is False
        assert out["evidence"]["evaluated"] == 199
        oc.validate(out)

    def test_the_apt_fast_build_is_not_flagged(self):
        """The apt fast build, at its measured magnitude.

        325 files at lexer with zero parse errors is the signature of a build
        policy. This is the case a lexer-share rule would have cried wolf on.
        """
        out = oc.compute_index_outcome(
            {
                "summaries": [
                    {
                        "protocol": "apt",
                        "status": "ok",
                        "files": 325,
                        "files_available": 325,
                        "parse_tiers": {"lexer": 325},
                        "default_parse_tier": "lexer",
                        "parse_errors": 0,
                        "staging_dir_present": True,
                        "execution_mode": "parallel",
                        "fallback_reason": None,
                    }
                ]
            }
        )
        assert out["status"] == oc.PASS
        assert out["confidence"]["level"] == "genuine"
        assert out["confidence"]["qualifiers"] == []
        oc.validate(out)


class TestWorkspaceRollUp:
    """`protocol="all"` returns one summary per protocol."""

    def _payload(self) -> dict:
        return {
            "summaries": [
                {
                    "protocol": "bgp",
                    "status": "ok",
                    "files": 40,
                    "files_available": 40,
                    "parse_tiers": {"ast": 40},
                    "default_parse_tier": "ast",
                    "parse_errors": 0,
                    "staging_dir_present": True,
                    "execution_mode": "parallel",
                    "fallback_reason": None,
                },
                {
                    "protocol": "quic",
                    "status": "skipped_fresh",
                    "files": 199,
                    "tests": 0,
                },
            ]
        }

    def test_a_fresh_skip_counts_and_says_so(self):
        out = oc.compute_index_outcome(self._payload())
        witness = out["evidence"]["witness"]
        assert out["evidence"]["evaluated"] == 239
        assert out["evidence"]["skipped"] == 0
        assert witness["files_from_fresh_index"] == 199
        assert witness["granularity"] == "files"
        assert [p["protocol"] for p in witness["protocols"]] == ["bgp", "quic"]
        oc.validate(out)

    def test_the_worst_execution_mode_wins(self):
        payload = self._payload()
        payload["summaries"][0]["execution_mode"] = "sequential_fallback"
        payload["summaries"][0]["fallback_reason"] = "PermissionError"
        payload["summaries"].append(
            {
                "protocol": "coap",
                "status": "ok",
                "files": 5,
                "files_available": 5,
                "execution_mode": "parallel",
            }
        )
        out = oc.compute_index_outcome(payload)
        assert out["evidence"]["witness"]["execution_mode"] == "sequential_fallback"
        assert "sandbox_degraded" in out["confidence"]["qualifiers"]

    def test_one_refused_protocol_fails_the_whole_call(self):
        payload = self._payload()
        payload["summaries"].append(
            {
                "protocol": "apt",
                "status": "refused_tier_downgrade",
                "files": 325,
                "errors": ["A fast build would replace this protocol's index."],
            }
        )
        out = oc.compute_index_outcome(payload)
        assert out["status"] == oc.ERROR
        assert out["reason"] == "schema_downgrade"
        assert out["evidence"]["witness"]["refused_protocols"] == ["apt"]
        oc.validate(out)

    def test_an_empty_workspace_is_no_evidence(self):
        out = oc.compute_index_outcome({"summaries": []})
        assert out["status"] == oc.VACUOUS
        assert out["reason"] == "no_evidence"
        oc.validate(out)


class TestVacuousPassGuardHolds:
    def test_a_pass_can_never_report_nothing_evaluated(self):
        """The invariant, exercised on this family's own construction path."""
        out = oc.compute_index_outcome(
            {"summaries": [{"protocol": "d", "status": "ok", "files": 3}]}
        )
        assert out["status"] == oc.PASS
        assert out["evidence"]["evaluated"] == 3


# ---------------------------------------------------------------------------
# The handler attaches it
# ---------------------------------------------------------------------------


def test_the_handler_source_attaches_the_index_outcome():
    """The handler, not safe_tool, is what makes the witnesses ship.

    safe_tool only injects default_outcome when the handler set none, so the
    attachment has to happen in the handler.
    """
    source = (IVY_ROOT / "ivy_lsp" / "mcp" / "tools" / "analysis.py").read_text()
    assert 'build_result["outcome"] = _outcome.compute_index_outcome(' in source


def test_the_outcome_survives_json_round_trip():
    """The envelope crosses the MCP wire as structuredContent."""
    out = oc.compute_index_outcome(
        {
            "summaries": [
                {
                    "protocol": "d",
                    "status": "ok",
                    "files": 2,
                    "files_available": 2,
                    "parse_tiers": {"ast": 2},
                    "staging_dir_present": None,
                }
            ]
        }
    )
    assert json.loads(json.dumps(out)) == out


class TestAStoppedBuildIsNotAResult:
    """A stop ends INCOMPLETE ``cancelled``, whatever the other protocols gave."""

    @pytest.mark.parametrize(
        "others, detail",
        [
            ({}, "stopped, and no new index written: demo"),
            (
                {"a": "ok"},
                "stopped, and no new index written: demo; the others: a (ok)",
            ),
            (
                {"a": "refused_tier_downgrade", "b": "skipped_fresh"},
                "stopped, and no new index written: demo; "
                "the others: a (refused_tier_downgrade), b (skipped_fresh)",
            ),
        ],
    )
    def test_the_outcome_names_what_was_stopped_and_how_the_others_ended(
        self, tmp_path, others, detail
    ):
        root, proto, config = _protocol(tmp_path, {"types.ivy": SAMPLE_IVY})
        job = IndexJob(root, ["demo"])
        job.stop()
        summary = IndexBuilder(root, config, job=job).build_protocol(proto)
        assert (summary["status"], summary["files"]) == ("stopped", 0)
        rest = [{**summary, "protocol": p, "status": s} for p, s in others.items()]

        out = oc.compute_index_outcome({"summaries": [*rest, summary]})
        assert (out["status"], out["reason"]) == (oc.INCOMPLETE, "cancelled")
        assert out["detail"] == detail
        oc.validate(out)
