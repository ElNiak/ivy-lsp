"""``ivy_iut_test`` derives its outcome from ``verdict``, not from ``error``.

``iut_testing`` populates ``error`` only for the error/timeout verdicts, so a
``verdict == "fail"`` run -- a protocol test that failed against a real
implementation -- carried ``error: None`` and reached ``default_outcome``'s
PASS branch. The payload shapes below are copied from the handler's own
return statement, not invented.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ivy_lsp.mcp import outcome as oc
from ivy_lsp.mcp.tools.iut_testing import _verdict_outcome

TEST_NAME = "bgp_server_test_open"


def _result(verdict: str, **over) -> dict:
    """The literal return shape of ivy_lsp/mcp/tools/iut_testing.py."""
    payload = {
        "verdict": verdict,
        "test_name": TEST_NAME,
        "iut_name": "frr_bgp",
        "protocol": "bgp",
        "test_stdout": "",
        "test_stderr": "",
        "iut_logs": "",
        "duration_seconds": 12.5,
        "output_dir": "/w/outputs/ivy-iut-ab12cd34",
        "experiment_summary": {"tests": {"results": [{"status": "failed"}]}},
        "error": None,
    }
    payload.update(over)
    return payload


def test_a_failing_verdict_is_a_fail_not_a_pass():
    """The last false PASS: error is None, so only the verdict can say."""
    out = _verdict_outcome(_result("fail"))
    assert out["status"] == oc.FAIL
    assert out["reason"] == "check_failed"
    assert oc.next_action(out["status"]) == "fix_model"
    assert out["partial"] is False
    assert out["evidence"]["evaluated"] == 1
    assert out["evidence"]["refuted"] == 1
    assert out["evidence"]["discharged"] == 0
    assert out["evidence"]["subjects"] == [TEST_NAME]
    oc.validate(out)


def test_a_passing_verdict_passes_and_names_its_subject():
    out = _verdict_outcome(_result("pass"))
    assert out["status"] == oc.PASS
    assert out["reason"] is None
    assert oc.next_action(out["status"]) == "proceed"
    assert out["evidence"]["evaluated"] == 1
    assert out["evidence"]["discharged"] == 1
    assert out["evidence"]["subjects"] == [TEST_NAME]
    oc.validate(out)


def test_a_timeout_is_incomplete_and_partial():
    """A killed run may still have produced artefacts.

    ``output_dir``, ``experiment_summary`` and ``iut_logs`` are all collected
    after the timeout handler, so output can exist and re-polling can help.
    """
    out = _verdict_outcome(_result("timeout", error="Timeout exceeded"))
    assert out["status"] == oc.INCOMPLETE
    assert out["reason"] == "timeout"
    assert oc.next_action(out["status"]) == "retry_with_budget"
    assert out["partial"] is True
    assert out["evidence"]["evaluated"] == 0
    assert out["detail"] == "Timeout exceeded"
    oc.validate(out)


def test_an_error_verdict_never_started_a_test():
    out = _verdict_outcome(_result("error", error="PermissionError: denied"))
    assert out["status"] == oc.ERROR
    assert out["reason"] == "internal_error"
    assert oc.next_action(out["status"]) == "fix_environment"
    assert out["partial"] is False
    assert out["evidence"]["evaluated"] == 0
    assert out["detail"] == "PermissionError: denied"
    oc.validate(out)


@pytest.mark.parametrize("verdict", ["pass", "fail", "timeout", "error"])
def test_the_witness_carries_the_artefacts_a_reader_needs(verdict):
    """A reader checking the verdict needs the path to what produced it."""
    out = _verdict_outcome(_result(verdict))
    witness = out["evidence"]["witness"]
    assert witness["output_dir"] == "/w/outputs/ivy-iut-ab12cd34"
    assert witness["experiment_summary"] == {
        "tests": {"results": [{"status": "failed"}]}
    }


@pytest.mark.parametrize("verdict", ["pass", "fail"])
def test_evaluated_counts_the_run_not_its_assertions(verdict):
    """The 1 is the run, not an assertion.

    One IUT run exercises one test against one implementation. The tester
    checks many properties during that run and reports no tally of them, so
    ``granularity`` says on the wire what the 1 counts.
    """
    out = _verdict_outcome(_result(verdict))
    assert out["evidence"]["kind"] == "checks"
    assert out["evidence"]["evaluated"] == 1
    assert out["evidence"]["witness"]["granularity"] == "test_run"


def test_an_unrecognised_verdict_is_never_silently_a_pass():
    with pytest.raises(oc.ContractViolation):
        _verdict_outcome(_result("inconclusive"))


class TestOutcomeReachesTheHandlerResult:
    """The helper being right proves nothing until the handler attaches it."""

    def _make_tool(self, root: str):
        from ivy_lsp.mcp.tools.iut_testing import register_iut_testing_tools

        mock_mcp = MagicMock()
        captured = {}

        def capture_tool():
            def decorator(fn):
                captured["fn"] = fn
                return fn

            return decorator

        mock_mcp.tool = capture_tool

        def noop_safe_tool(**_kwargs):
            def passthrough(fn):
                return fn

            return passthrough

        ctx = MagicMock()
        ctx.root = root
        with patch(
            "ivy_lsp.mcp.tools.iut_testing.safe_tool", noop_safe_tool, create=True
        ):
            with patch("ivy_lsp.mcp.tools.safe_tool", noop_safe_tool):
                register_iut_testing_tools(mock_mcp, ctx)
        return captured["fn"]

    def _run(self, tmp_path, returncode: int) -> dict:
        proto = tmp_path / "panther" / "plugins" / "protocols" / "client_server" / "bgp"
        proto.mkdir(parents=True)
        iut = tmp_path / "panther" / "plugins" / "services" / "iut" / "bgp" / "frr_bgp"
        iut.mkdir(parents=True)

        tool = self._make_tool(str(tmp_path))
        mock_proc = AsyncMock()
        mock_proc.communicate = AsyncMock(return_value=(b"", b""))
        mock_proc.returncode = returncode

        with patch("shutil.which", return_value="/usr/bin/panther"):
            with patch("asyncio.create_subprocess_exec", return_value=mock_proc):
                return asyncio.run(
                    tool(protocol="bgp", test_name=TEST_NAME, iut_name="frr_bgp")
                )

    def test_a_nonzero_exit_reaches_the_caller_as_fail(self, tmp_path):
        result = self._run(tmp_path, returncode=1)
        assert result["verdict"] == "fail"
        assert result["error"] is None
        assert result["outcome"]["status"] == oc.FAIL
        assert result["outcome"]["reason"] == "check_failed"
        oc.validate(result["outcome"])

    def test_a_clean_exit_reaches_the_caller_as_pass(self, tmp_path):
        result = self._run(tmp_path, returncode=0)
        assert result["verdict"] == "pass"
        assert result["outcome"]["status"] == oc.PASS
        oc.validate(result["outcome"])
