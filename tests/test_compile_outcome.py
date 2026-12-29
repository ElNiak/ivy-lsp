"""What ``ivy_compile``'s outcome says about a compile.

A compile Ivy rejects reads FAIL ``diagnostic_error``, its error diagnostics as
the evidence. A C++ build whose only errors are included files the host does
not have reads ERROR ``environment_missing``: Ivy's front end and C++
generation passed, and this host cannot build the test binary. A compile that
hit its timeout reads INCOMPLETE ``timeout``; one that failed with no error
diagnostic INCOMPLETE ``aborted``, quoting how the process ended. A clean one
reads PASS. The reply keeps ``timed_out`` and the process's exit message, which
those INCOMPLETE readings need. The run is cut at
``compile_timeout``, so that key raises the budget a timeout hits.

The handler is driven through the real app with the compile mocked; each
compile result is built from a raw output by the parsers the runner
uses, so the diagnostics are the shape a real run produces.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import pytest

from ivy_lsp.core.ivy_run import IvyRunner, RunResult, RunWorkspace
from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.utils.ivy_output import extract_error_summary, parse_ivy_output
from ivy_lsp.mcp import outcome as oc
from ivy_lsp.mcp.tools.verification_cache import INDEX_DIR_NAME, load_fingerprints
from tests.helpers.bgp_workspace import BGP_TEST, bgp_workspace
from tests.helpers.mcp_helpers import extract_text, get_mcp_app
from tests.helpers.run_result import run_result
from tests.helpers.scripted_interpreter import ScriptedInterpreter

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def caller(output_caller):
    """The session every test here runs as; gives the root of its files."""
    return output_caller


_COMPILE_PATCH = "ivy_lsp.core.ivy_run.IvyRunner.compile"
_COMPILE_IMPORTABLE = "ivy_lsp.core.ivy_run.ServerInterpreter.importable"

#: The line ivyc prints before it runs the host's C++ build.
_BUILD_CMD = (
    "g++ -Wno-parentheses-equality -std=c++11 -I/opt/z3/include "
    "-o bgp_t bgp_t.cpp -lz3 -pthread"
)

#: clang's report of a missing include, as it prints it after the build line.
_CLANG_MISSING = "\n".join(
    [
        _BUILD_CMD,
        "bgp_t.cpp:3:10: fatal error: 'linux/if_packet.h' file not found",
        "#include <linux/if_packet.h>",
        "         ^~~~~~~~~~~~~~~~~~~",
        "1 error generated.",
    ]
)

#: gcc's report of the same missing include.
_GCC_MISSING = "\n".join(
    [
        _BUILD_CMD,
        "bgp_t.cpp:3:10: fatal error: linux/if_packet.h: No such file or directory",
        "    3 | #include <linux/if_packet.h>",
        "      |          ^~~~~~~~~~~~~~~~~~~",
        "compilation terminated.",
    ]
)

#: Three errors from Ivy's front end, in two files, and a warning.
_IVY_REJECTS = "\n".join(
    [
        "bgp_t.ivy: line 5: error: unknown symbol x",
        "bgp_types.ivy: line 9: error: sort mismatch",
        "bgp_t.ivy: line 7: error: wrong number of arguments",
        "bgp_t.ivy: line 2: warning: unused variable y",
    ]
)


def _compiled(raw: str, *, success: bool, **extra) -> dict:
    """One compile's result for *raw*, parsed as the real run parses it."""
    diagnostics = parse_ivy_output(raw)
    return run_result(
        **{
            "success": success
            and not any(d["severity"] == "error" for d in diagnostics),
            "diagnostics": diagnostics,
            "error_summary": extract_error_summary(raw, diagnostics),
            "raw_output": raw,
            "target": "test",
            "duration_seconds": 1.5,
            **extra,
        }
    )


async def _compile(tmp_path, result: dict) -> dict:
    """Run the real ``ivy_compile`` handler on a compile that returns *result*."""
    bgp_workspace(tmp_path)
    mcp = get_mcp_app(workspace_root=str(tmp_path))
    with (
        patch(_COMPILE_PATCH, AsyncMock(return_value=dict(result))),
        patch(_COMPILE_IMPORTABLE, return_value=True),
    ):
        reply = await mcp.call_tool(
            "ivy_compile", {"relative_path": BGP_TEST, "protocol": "bgp"}
        )
    return json.loads(extract_text(reply))


def _outcome_of(data: dict) -> dict:
    out = data["outcome"]
    oc.validate(out)
    assert out["tool"] == "ivy_compile"
    return out


# ---------------------------------------------------------------------------
# FAIL: Ivy rejects the model
# ---------------------------------------------------------------------------


async def test_an_ivy_front_end_error_reads_fail_diagnostic_error(tmp_path):
    result = _compiled(_IVY_REJECTS, success=False, exit_message="Exit code 1")
    out = _outcome_of(await _compile(tmp_path, result))

    assert (out["status"], out["reason"]) == (oc.FAIL, "diagnostic_error")
    ev = out["evidence"]
    assert ev["kind"] == "diagnostics"
    assert ev["evaluated"] == ev["refuted"] == 3
    assert ev["discharged"] == 0
    assert ev["subjects"] == ["bgp_t.ivy", "bgp_types.ivy"]
    assert out["detail"] == result["error_summary"]
    assert out["partial"] is False


async def test_a_repeated_declaration_reads_fail_diagnostic_error(tmp_path):
    """Ivy prints this error with its line in brackets; it is graded no differently."""
    result = _compiled(
        "dup.ivy(4): error: redefining r (from dup.ivy: line 3)",
        success=False,
        exit_message="Exit code 1",
    )
    out = _outcome_of(await _compile(tmp_path, result))

    assert (out["status"], out["reason"]) == (oc.FAIL, "diagnostic_error")
    assert out["evidence"]["subjects"] == ["dup.ivy"]


@pytest.mark.parametrize(
    "companion",
    [
        "bgp_t.ivy: line 5: error: unknown symbol x",
        "bgp_t.cpp:40:5: error: use of undeclared identifier 'conn'",
    ],
    ids=["ivy-error", "cpp-error"],
)
async def test_a_missing_header_beside_another_error_reads_fail(tmp_path, companion):
    raw = f"{companion}\n{_CLANG_MISSING}"
    result = _compiled(raw, success=False, exit_message="Exit code 1")
    out = _outcome_of(await _compile(tmp_path, result))

    assert (out["status"], out["reason"]) == (oc.FAIL, "diagnostic_error")
    assert out["evidence"]["kind"] == "diagnostics"
    assert out["evidence"]["evaluated"] == out["evidence"]["refuted"] == 2


@pytest.mark.parametrize(
    "line",
    [
        "bgp_t.ivy: line 3: error: 'nonexistent_module.ivy' file not found",
        "bgp_t.ivy: line 3: error: nonexistent_module.ivy: No such file or directory",
    ],
    ids=["clang-wording", "gcc-wording"],
)
async def test_a_missing_file_ivy_itself_reports_reads_fail(tmp_path, line):
    """Only the host's C++ build missing a header is the host's fault.

    Ivy's front end naming a file it cannot find is a defect in the model's
    includes, so it reads FAIL even when worded as a C++ compiler words it.
    """
    result = _compiled(line, success=False, exit_message="Exit code 1")
    (error,) = [d for d in result["diagnostics"] if d["severity"] == "error"]
    assert error["source"] == "ivy_check"
    out = _outcome_of(await _compile(tmp_path, result))

    assert (out["status"], out["reason"]) == (oc.FAIL, "diagnostic_error")


# ---------------------------------------------------------------------------
# ERROR: the host lacks an included file
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("raw", [_CLANG_MISSING, _GCC_MISSING], ids=["clang", "gcc"])
async def test_a_lone_missing_host_header_reads_error_environment_missing(
    tmp_path, raw
):
    result = _compiled(raw, success=False, exit_message="Exit code 1")
    (error,) = [d for d in result["diagnostics"] if d["severity"] == "error"]
    assert error["source"] == "cpp_compiler"
    out = _outcome_of(await _compile(tmp_path, result))

    assert (out["status"], out["reason"]) == (oc.ERROR, "environment_missing")
    assert "linux/if_packet.h" in out["detail"]
    assert "front-end check and C++ generation passed" in out["detail"]
    assert "this host cannot build the test binary" in out["detail"]
    assert out["evidence"]["evaluated"] == 0
    assert out["partial"] is False


# ---------------------------------------------------------------------------
# INCOMPLETE: the run did not finish, or died saying nothing
# ---------------------------------------------------------------------------


async def test_a_timed_out_compile_reads_incomplete_timeout(tmp_path):
    # An error in the partial output does not outrank the timeout.
    result = _compiled(
        "bgp_t.ivy: line 5: error: unknown symbol x",
        success=False,
        timed_out=True,
        exit_message="Timed out after 300.0s",
    )
    out = _outcome_of(await _compile(tmp_path, result))

    assert (out["status"], out["reason"]) == (oc.INCOMPLETE, "timeout")
    assert "Timed out after 300.0s" in out["detail"]
    assert out["evidence"]["evaluated"] == 0
    assert out["partial"] is True


async def test_the_run_is_cut_at_compile_timeout(tmp_path, monkeypatch):
    # The key that raises the budget a timeout hits; the default 300 s would
    # read the same as the runner's own default, so another value is set.
    monkeypatch.setenv("IVY_LSP_COMPILE_TIMEOUT", "77")
    reset_config()
    bgp_workspace(tmp_path)
    mcp = get_mcp_app(workspace_root=str(tmp_path))
    run = AsyncMock(return_value=_compiled("", success=True, exit_message="OK"))
    with patch(_COMPILE_PATCH, run), patch(_COMPILE_IMPORTABLE, return_value=True):
        await mcp.call_tool(
            "ivy_compile", {"relative_path": BGP_TEST, "protocol": "bgp"}
        )

    run.assert_awaited_once()
    assert run.await_args.kwargs["timeout"] == 77.0


async def test_a_failed_run_with_no_error_diagnostic_reads_incomplete_aborted(
    tmp_path,
):
    result = _compiled(
        "bgp_t.ivy: line 2: warning: unused variable y\n"
        "clang: error: linker command failed with exit code 1",
        success=False,
        exit_message="Exit code 1",
    )
    assert not oc.error_diagnostics(result)
    out = _outcome_of(await _compile(tmp_path, result))

    assert (out["status"], out["reason"]) == (oc.INCOMPLETE, "aborted")
    assert "Exit code 1" in out["detail"]
    assert out["evidence"]["evaluated"] == 0
    assert out["partial"] is True


async def test_a_failed_run_carrying_no_exit_message_reads_incomplete_aborted(
    tmp_path,
):
    # Nothing to quote: no diagnostics, no exit message, no summary.
    result = run_result(
        success=False, raw_output="ivyc: line 1\n", target="test", exit_message=""
    )
    out = _outcome_of(await _compile(tmp_path, result))

    assert (out["status"], out["reason"]) == (oc.INCOMPLETE, "aborted")
    assert out["detail"]
    assert out["partial"] is True


# ---------------------------------------------------------------------------
# PASS
# ---------------------------------------------------------------------------


async def test_a_clean_compile_reads_pass_with_one_evaluated(tmp_path):
    result = _compiled(_BUILD_CMD, success=True, exit_message="OK")
    out = _outcome_of(await _compile(tmp_path, result))

    assert out["status"] == oc.PASS and out["reason"] is None
    ev = out["evidence"]
    assert (ev["kind"], ev["evaluated"], ev["discharged"]) == ("none", 1, 1)
    assert out["partial"] is False


# ---------------------------------------------------------------------------
# The fingerprint ledger dates a compile as a tool call, never as a verdict
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "success", "dated"),
    [(_IVY_REJECTS, False, "FAILURE"), (_BUILD_CMD, True, "SUCCESS")],
    ids=["failed", "clean"],
)
async def test_the_ledger_dates_a_compile_success_or_failure(
    tmp_path, raw, success, dated
):
    data = await _compile(tmp_path, _compiled(raw, success=success))
    assert "outcome" in data
    index_dir = tmp_path / "protocol-testing" / "bgp" / INDEX_DIR_NAME
    statuses = [entry["status"] for entry in load_fingerprints(str(index_dir)).values()]
    assert statuses == [dated]


# ---------------------------------------------------------------------------
# A compile keeps how the process ended
# ---------------------------------------------------------------------------


async def _run_compile(tmp_path, interpreter: ScriptedInterpreter) -> RunResult:
    (tmp_path / "model.ivy").write_text("#lang ivy1.7\n")
    runner = IvyRunner(interpreter, lambda: RunWorkspace(None, None))
    return await runner.compile(str(tmp_path / "model.ivy"))


async def test_a_compile_keeps_timed_out_and_the_message_on_a_timeout(tmp_path):
    result = await _run_compile(
        tmp_path,
        ScriptedInterpreter(
            "Compiling isolate this...",
            ok=False,
            message="Timed out after 300.0s",
            duration=300.0,
            timed_out=True,
        ),
    )
    assert result["timed_out"] is True
    assert result["exit_message"] == "Timed out after 300.0s"
    assert result["success"] is False


async def test_a_compile_keeps_the_message_on_a_crash(tmp_path):
    result = await _run_compile(
        tmp_path,
        ScriptedInterpreter(
            _BUILD_CMD, ok=False, message="Exit code -11", duration=4.0
        ),
    )
    assert result["exit_message"] == "Exit code -11"
    assert result["timed_out"] is False
    assert result["success"] is False


# ---------------------------------------------------------------------------
# ERROR staging_failed: the compile folder could not be prepared, nothing ran
# ---------------------------------------------------------------------------

_STAGING_DETAIL = (
    "the server's layer folders are not built yet: /ws/proto/t_test.ivy is in "
    "layer proto"
)


async def test_a_staging_failure_reads_error_staging_failed(tmp_path):
    """Read before every other branch: a failed run with no diagnostic is not aborted.

    The compile returns ``staging_failed`` when the compile folder could
    not be prepared, and the compiler never ran.
    """
    data = await _compile(
        tmp_path,
        {
            "success": False,
            "diagnostics": [],
            "diagnostic_count": 0,
            "error_summary": f"staging failed: {_STAGING_DETAIL}",
            "raw_output": "",
            "target": "test",
            "duration_seconds": 0.0,
            "timed_out": False,
            "cannot_run": False,
            "exit_message": "",
            "staging_failed": _STAGING_DETAIL,
        },
    )

    out = _outcome_of(data)
    assert (out["status"], out["reason"]) == (oc.ERROR, "staging_failed")
    assert out["detail"] == (
        "the compile folder could not be prepared, so nothing was compiled: "
        f"{_STAGING_DETAIL}"
    )
    assert out["partial"] is False


@pytest.mark.parametrize(
    "printed, verdict",
    [
        ("eof.ivy: error: unexpected end of input", (oc.FAIL, "diagnostic_error")),
        (
            "clang: error: linker command failed with exit code 1",
            (oc.INCOMPLETE, "aborted"),
        ),
    ],
    ids=["on-a-model", "from-the-linker"],
)
async def test_an_error_with_no_line_fails_a_compile_when_it_is_on_a_model(
    tmp_path, printed, verdict
):
    result = _compiled(printed, success=False, exit_message="Exit code 1")
    out = _outcome_of(await _compile(tmp_path, result))

    assert (out["status"], out["reason"]) == verdict
