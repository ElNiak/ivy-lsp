"""Every run of the four evidence tools preserves its whole output and names it.

``ivy_verify``, ``ivy_compile``, ``ivy_iut_test`` and ``ivy_coverage`` keep
the whole output of each run in the home's preserved-output store, under the
``tool_output`` sub-kind, and the result's ``preserved_output`` field carries
``{digest, size, sub_kind, protocol}``, or a sentence starting
``not preserved:`` saying why nothing was kept: a run that ended before any
output, or a call that ended before its result, says that. A refusal before any
run carries no field. The server that ran the tool preserves, before any cut; a
delegator passes the host's field on, and says so when none came back.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from mcp.types import CallToolResult, TextContent

from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.progress import progress
from ivy_lsp.mcp.tools import (
    _try_sidecar_delegation,
    preserved,
    recovery,
    safe_tool,
    whole_result,
)
from tests.helpers.bgp_workspace import BGP_TEST, bgp_workspace
from tests.helpers.full_output_calls import (
    LONG_OUTPUT,
    call_context,
    copies_of,
    hold_host,
    run_with_output,
)
from tests.helpers.iut_tool import iut_test_tool, panther_root
from tests.helpers.mcp_helpers import extract_text, get_mcp_app
from tests.helpers.preserved_outputs import preserved_bytes
from tests.helpers.reply import reply_header
from tests.helpers.run_result import run_result
from tests.helpers.verify_runs import (
    CHECK_PATCH,
    IMPORTABLE_PATCH,
    PROBE_PATCH,
    checkable_isolate,
    ok_probe,
)
from tests.helpers.workflow_state_tool import MockToolContext

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("no_panther_on_path")]


@pytest.fixture(autouse=True)
def caller(output_caller):
    """The session every test here runs as; gives the root of its files."""
    return output_caller


_COMPILE_PATCH = "ivy_lsp.core.ivy_run.IvyRunner.compile"
_COMPILE_IMPORTABLE = "ivy_lsp.core.ivy_run.ServerInterpreter.importable"
_FOUR = ("ivy_verify", "ivy_compile", "ivy_iut_test", "ivy_coverage")


def _not_preserved(value, why: str) -> None:
    assert isinstance(value, str), value
    assert value.startswith(preserved.NOT_PRESERVED)
    assert why in value


async def _call(mcp, tool: str, args: dict) -> dict:
    return json.loads(extract_text(await mcp.call_tool(tool, args)))


# ---------------------------------------------------------------------------
# ivy_verify
# ---------------------------------------------------------------------------


async def test_a_verify_run_and_its_cache_hit_carry_one_pointer(tmp_path):
    bgp_workspace(tmp_path)
    mcp = get_mcp_app(workspace_root=str(tmp_path))
    call = {"relative_path": BGP_TEST, "use_cache": True, "protocol": "bgp"}
    stub = copies_of(run_with_output(LONG_OUTPUT))
    with patch(CHECK_PATCH, stub), patch(IMPORTABLE_PATCH, return_value=True):
        fresh = await _call(mcp, "ivy_verify", call)
        # The first run's record ages out (progress_retention), so the repeat
        # reaches the verify cache, which this test pins, and is not answered
        # from the record.
        progress.clear()
        cached = await _call(mcp, "ivy_verify", call)

    assert stub.await_count == 1 and cached["cached"] is True
    assert fresh["preserved_output"] == cached["preserved_output"]
    assert fresh["preserved_output"]["protocol"] == "bgp"
    home = tmp_path / "protocol-testing" / "bgp"
    assert preserved_bytes(home, fresh["preserved_output"]) == LONG_OUTPUT.encode()
    assert "raw_output" not in fresh, "the compact strip still applies"


async def test_a_verify_run_naming_no_protocol_preserves_nothing(tmp_path):
    bgp_workspace(tmp_path)
    mcp = get_mcp_app(workspace_root=str(tmp_path))
    with (
        patch(CHECK_PATCH, copies_of(run_with_output(LONG_OUTPUT))),
        patch(IMPORTABLE_PATCH, return_value=True),
    ):
        data = await _call(mcp, "ivy_verify", {"relative_path": BGP_TEST})
    _not_preserved(data["preserved_output"], "no protocol named")
    assert list(tmp_path.rglob("preserved")) == []


def _verify_host(root: Path, raw: str):
    async def ivy_verify(relative_path: str = "", compact: bool = True, protocol=None):
        return {"success": True, "check_results": {"failed": 0}, "raw_output": raw}

    return safe_tool(ivy_verify, ctx=MockToolContext(root=str(root)))


async def test_the_host_preserves_before_handing_a_delegator_a_cut(tmp_path):
    home = tmp_path / "protocol-testing" / "bgp"
    home.mkdir(parents=True)
    meta = {"ivy-lsp/full-output": {"max_file_bytes": 200}}
    result = await _verify_host(tmp_path, LONG_OUTPUT)(
        relative_path=BGP_TEST,
        protocol="bgp",
        mcp_ctx=call_context(meta, over_http=True),
    )
    assert len(result["raw_output"].encode()) < len(LONG_OUTPUT.encode())
    assert preserved_bytes(home, result["preserved_output"]) == LONG_OUTPUT.encode()


async def test_a_verify_result_no_check_produced_carries_no_field(tmp_path):
    (tmp_path / "protocol-testing" / "bgp").mkdir(parents=True)
    result = await _verify_host(tmp_path, "")(
        relative_path=BGP_TEST,
        protocol="bgp",
        mcp_ctx=call_context(None, over_http=False),
    )
    assert "preserved_output" not in result


@pytest.mark.parametrize("fan_out", [False, True], ids=["one-run", "a-fan-out"])
async def test_a_verify_run_that_ends_before_any_output_says_so(tmp_path, fan_out):
    bgp_workspace(tmp_path)
    mcp = get_mcp_app(workspace_root=str(tmp_path))
    silent = run_result(
        success=False,
        timed_out=True,
        duration_seconds=2.0,
        exit_message="Timed out after 2.0s",
    )
    probed = ok_probe({"this": checkable_isolate("go")})
    with (
        patch(CHECK_PATCH, copies_of(silent)),
        patch(PROBE_PATCH, AsyncMock(return_value=probed)),
        patch(IMPORTABLE_PATCH, return_value=True),
    ):
        data = await _call(
            mcp,
            "ivy_verify",
            {"relative_path": BGP_TEST, "protocol": "bgp", "fan_out": fan_out},
        )
    assert data["outcome"]["reason"] == "timeout"
    assert data["preserved_output"] == preserved.REASON_NO_OUTPUT


# ---------------------------------------------------------------------------
# A call that ends without a result
# ---------------------------------------------------------------------------


async def _failing(tool: str, failure: BaseException) -> dict:
    """What a call of *tool* answers whose body raises *failure*."""

    async def body() -> dict:
        raise failure

    body.__name__ = body.__qualname__ = tool
    return reply_header(await safe_tool(body)())


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        (ValueError("boom"), "internal_error"),
        (RuntimeError("exit cancel scope in another task"), "aborted"),
        (asyncio.CancelledError(), "cancelled"),
    ],
    ids=["an-error", "a-scope-error", "a-cancel"],
)
@pytest.mark.parametrize("tool", _FOUR)
async def test_a_call_that_fails_while_it_runs_says_nothing_was_kept(
    tool, failure, reason
):
    data = await _failing(tool, failure)
    assert data["outcome"]["reason"] == reason
    assert data["preserved_output"] == preserved.REASON_CUT_SHORT


async def test_another_tools_failed_call_gains_no_field():
    assert "preserved_output" not in await _failing("ivy_search", ValueError("boom"))


@pytest.mark.parametrize("ran", [True, False], ids=["it-ran", "it-waited-only"])
async def test_a_call_out_of_time_says_nothing_was_kept_when_it_ran(monkeypatch, ran):
    monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_IVY_VERIFY", "1")
    reset_config()

    async def ivy_verify() -> dict:
        await asyncio.sleep(60)
        return {}

    if not ran:
        waited = AsyncMock(side_effect=recovery.JoinTimeout("an-earlier-call"))
        monkeypatch.setattr(recovery, "answer_or_claim", waited)
    data = reply_header(await safe_tool(ivy_verify)())

    assert data["outcome"]["reason"] == "timeout"
    assert data.get("preserved_output") == (preserved.REASON_CUT_SHORT if ran else None)


@pytest.mark.parametrize("raw", [LONG_OUTPUT, ""], ids=["it-ran", "no-check-ran"])
async def test_a_reply_that_fails_after_the_run_says_what_the_run_kept(
    tmp_path, monkeypatch, raw
):
    home = tmp_path / "protocol-testing" / "bgp"
    home.mkdir(parents=True)

    def breaks(_ctx):
        raise ValueError("boom")

    monkeypatch.setattr(MockToolContext, "build_context_metadata", breaks)
    answer = await _verify_host(tmp_path, raw)(
        relative_path=BGP_TEST,
        protocol="bgp",
        mcp_ctx=call_context(None, over_http=False),
    )
    data = reply_header(answer)

    assert data["outcome"]["reason"] == "internal_error"
    if raw:
        assert preserved_bytes(home, data["preserved_output"]) == raw.encode()
    else:
        assert "preserved_output" not in data


# ---------------------------------------------------------------------------
# ivy_compile
# ---------------------------------------------------------------------------

_COMPILED = run_result(
    success=False, raw_output="ivyc: line 1\n" * 400, exit_message="Exit code 1"
)


async def _compile(tmp_path, compiled=_COMPILED, **args) -> dict:
    bgp_workspace(tmp_path)
    mcp = get_mcp_app(workspace_root=str(tmp_path))

    async def _one(**_kwargs):
        return dict(compiled)

    with (
        patch(_COMPILE_PATCH, AsyncMock(side_effect=_one)),
        patch(_COMPILE_IMPORTABLE, return_value=True),
    ):
        return await _call(mcp, "ivy_compile", {"relative_path": BGP_TEST, **args})


async def test_a_compile_naming_its_protocol_preserves_its_output_whole(tmp_path):
    data = await _compile(tmp_path, protocol="bgp")
    home = tmp_path / "protocol-testing" / "bgp"
    assert (
        preserved_bytes(home, data["preserved_output"])
        == _COMPILED["raw_output"].encode()
    )
    assert data["raw_output"] == _COMPILED["raw_output"]


async def test_a_compile_naming_no_protocol_preserves_nothing(tmp_path):
    data = await _compile(tmp_path)
    _not_preserved(data["preserved_output"], "no protocol named")


async def test_a_compile_that_ends_before_any_output_says_so(tmp_path):
    silent = run_result(success=False, timed_out=True, duration_seconds=2.0)
    data = await _compile(tmp_path, silent, protocol="bgp")
    assert data["outcome"]["reason"] == "timeout"
    assert data["preserved_output"] == preserved.REASON_NO_OUTPUT


async def test_a_compile_that_never_started_carries_no_field(tmp_path):
    unstaged = run_result(
        success=False, staging_failed="the disk is full", duration_seconds=0.0
    )
    data = await _compile(tmp_path, unstaged, protocol="bgp")
    assert data["outcome"]["reason"] == "staging_failed"
    assert "preserved_output" not in data


async def test_a_compile_that_passes_in_silence_keeps_its_empty_output(tmp_path):
    data = await _compile(tmp_path, run_result(duration_seconds=2.0), protocol="bgp")
    home = tmp_path / "protocol-testing" / "bgp"
    assert data["outcome"]["status"] == "PASS"
    assert preserved_bytes(home, data["preserved_output"]) == b""


async def test_a_compile_whose_protocol_names_no_home_is_refused(tmp_path):
    data = await _compile(tmp_path, protocol="quic")
    assert data["outcome"]["reason"] == "invalid_argument"
    assert "protocol 'quic' names no directory" in data["outcome"]["detail"]
    assert "preserved_output" not in data


async def test_the_compile_tool_takes_an_optional_protocol(tmp_path):
    from ivy_lsp.mcp.context import ToolContext
    from ivy_lsp.mcp.server import create_mcp_app

    app = create_mcp_app(ToolContext(root=str(tmp_path)))
    tool = {t.name: t for t in await app.list_tools()}["ivy_compile"]
    assert "protocol" in tool.inputSchema["properties"]
    assert "protocol" not in tool.inputSchema.get("required", [])
    assert "preserved_output" in tool.description


# ---------------------------------------------------------------------------
# ivy_coverage
# ---------------------------------------------------------------------------


def _coverage_app(root: Path):
    from ivy_lsp.core.semantic.nodes import RfcRequirement
    from tests.helpers.graph_views import rfc_gaps_graph

    graph = rfc_gaps_graph()
    graph.add_rfc_requirement(
        RfcRequirement(
            id="rfc9000:9.1",
            rfc="RFC9000",
            section="9.1",
            text="Must migrate",
            level="MUST",
        )
    )
    quic = root / "protocol-testing" / "quic"
    quic.mkdir(parents=True)
    # gaps counts a resolved protocol's own manifests, never the requirement
    # graph's requirements, so quic's manifest lists the two it reports.
    (quic / "quic_requirements.yaml").write_text(
        "rfc: RFC9000\n"
        "requirements:\n"
        "  rfc9000:8.1:\n"
        "    text: Must validate address\n"
        "    section: '8.1'\n"
        "    level: MUST\n"
        "  rfc9000:9.1:\n"
        "    text: Must migrate\n"
        "    section: '9.1'\n"
        "    level: MUST\n"
    )
    # One tagged file, so quic's folder, which a call with no path reads, is not
    # an empty scope: the tag names neither requirement, so both stay uncovered.
    (quic / "quic_send.ivy").write_text(
        "#lang ivy1.7\n"
        "\n"
        "type cid\n"
        "\n"
        "action send(src:cid, dst:cid)\n"
        "\n"
        "before send {\n"
        "    require src ~= dst; # [rfc9000:99.1]\n"
        "}\n"
    )
    return get_mcp_app(requirement_graph=graph, workspace_root=str(root))


async def _coverage(root: Path, args: dict) -> dict:
    result = await _coverage_app(root).call_tool("ivy_coverage", args)
    return json.loads(extract_text(result))


async def test_coverage_preserves_its_result_before_the_cut(tmp_path):
    data = await _coverage(
        tmp_path, {"mode": "gaps", "protocol": "quic", "max_items": 1}
    )
    assert len(data["uncoveredRfcRequirements"]) == 1
    assert data["uncovered_requirements_truncated"] is True

    kept = preserved_bytes(
        tmp_path / "protocol-testing" / "quic", data["preserved_output"]
    )
    whole = json.loads(kept)
    assert len(whole["uncoveredRfcRequirements"]) == 2
    assert "uncovered_requirements_truncated" not in whole
    # Indented sorted-key JSON, so a client can page through it.
    assert kept == whole_result.document(whole)


async def test_coverage_preserves_the_same_digest_for_the_same_state(tmp_path):
    args = {"mode": "gaps", "protocol": "quic"}
    app = _coverage_app(tmp_path)
    first = json.loads(extract_text(await app.call_tool("ivy_coverage", args)))
    second = json.loads(extract_text(await app.call_tool("ivy_coverage", args)))
    assert first["preserved_output"] == second["preserved_output"]


async def test_coverage_naming_no_protocol_preserves_nothing(tmp_path):
    data = await _coverage(tmp_path, {"mode": "gaps"})
    _not_preserved(data["preserved_output"], "no protocol named")
    assert list(tmp_path.rglob("preserved")) == []


async def test_coverage_refusing_its_protocol_carries_no_field(tmp_path):
    data = await _coverage(tmp_path, {"mode": "gaps", "protocol": "../quic"})
    assert "preserved_output" not in data


# ---------------------------------------------------------------------------
# ivy_iut_test
# ---------------------------------------------------------------------------

_LOUD_PANTHER = """#!/bin/sh
out=$(sed -n 's/^  output_dir: //p' "$3")
out=${out:-outputs}
exp="$out/2000-01-01_08-00-00"
mkdir -p "$exp/My_Test"
echo '{"tests": {"results": [{"status": "passed"}]}}' > "$exp/experiment_summary.json"
echo 'tester log line' > "$exp/My_Test/test.log"
printf '%6000s' '' | tr ' ' o
printf '%2500s' '' | tr ' ' e >&2
exit 0
"""


def _sections(doc: bytes) -> dict[str, bytes]:
    """Parse the one document back into its three sections, checking the form."""
    parts: dict[str, bytes] = {}
    rest = doc
    for label in ("stdout", "stderr", "iut_logs"):
        line, _, rest = rest.partition(b"\n")
        name, size, unit = line.decode().split(" ")
        assert (name, unit) == (label, "bytes")
        parts[label], rest = rest[: int(size)], rest[int(size) :]
        assert rest[:1] == b"\n"
        rest = rest[1:]
    assert rest == b""
    return parts


def test_an_iut_run_preserves_its_three_texts_whole_in_one_document(tmp_path):
    _root, submodule = panther_root(tmp_path, _LOUD_PANTHER)
    home = submodule / "protocol-testing" / "bgp"
    home.mkdir(parents=True)
    tool = iut_test_tool(str(submodule))

    result = asyncio.run(tool(protocol="bgp", test_name="My_Test", iut_name="frr_bgp"))

    assert len(result["test_stdout"]) == 5000, "the result's own cut stays"
    parts = _sections(preserved_bytes(home, result["preserved_output"]))
    assert parts["stdout"] == b"o" * 6000
    assert parts["stderr"] == b"e" * 2500
    assert parts["iut_logs"].decode() == result["iut_logs"]
    assert result["preserved_output"]["protocol"] == "bgp"


def test_an_iut_run_whose_protocol_names_no_home_preserves_nothing(tmp_path):
    _root, submodule = panther_root(tmp_path, _LOUD_PANTHER)
    tool = iut_test_tool(str(submodule))
    result = asyncio.run(tool(protocol="bgp", test_name="My_Test", iut_name="frr_bgp"))
    _not_preserved(result["preserved_output"], "names no home")


def test_an_iut_refusal_before_the_run_carries_no_field(tmp_path):
    _root, submodule = panther_root(tmp_path)
    tool = iut_test_tool(str(submodule))
    with patch("shutil.which", return_value="/usr/bin/panther"):
        result = asyncio.run(tool(protocol="coap", test_name="t", iut_name="i"))
    assert result["success"] is False
    assert "preserved_output" not in result


# ---------------------------------------------------------------------------
# The delegator: passes the host's field on, or says none came back
# ---------------------------------------------------------------------------


async def _delegate(tmp_path, tool: str, structured: dict) -> dict:
    """The delegator's reply as its stdio client reads it: the reply header.

    On the production path: the suite's raw JSON switch is off for the call.
    """
    hold_host()
    reply = CallToolResult(
        content=[TextContent(type="text", text="rendered by the host")],
        structuredContent=structured,
    )
    with (
        patch.dict(os.environ),
        patch("ivy_lsp.mcp.tools.call_sidecar_once", AsyncMock(return_value=reply)),
    ):
        os.environ.pop("IVY_LSP_RAW_JSON", None)
        reset_config()
        result = await _try_sidecar_delegation(
            tool,
            {"relative_path": BGP_TEST},
            60.0,
            call={"relative_path": BGP_TEST},
            call_id="test-call-3",
        )
    reset_config()
    return reply_header(result)


@pytest.mark.parametrize("tool", _FOUR)
async def test_a_hosts_field_is_passed_on_as_it_came(tmp_path, tool):
    pointer = {
        "digest": "ab" * 32,
        "size": 3,
        "sub_kind": "tool_output",
        "protocol": "bgp",
    }
    data = await _delegate(
        tmp_path, tool, {"success": True, "preserved_output": pointer}
    )
    assert data["preserved_output"] == pointer


@pytest.mark.parametrize("tool", _FOUR)
async def test_a_host_result_with_no_field_says_none_came_back(tmp_path, tool):
    data = await _delegate(tmp_path, tool, {"success": True})
    _not_preserved(data["preserved_output"], "returned no preservation field")
    assert data["preserved_output"] == preserved.REASON_NO_FIELD


@pytest.mark.parametrize("tool", _FOUR)
async def test_a_call_the_host_ran_out_of_time_on_keeps_the_hosts_reason(
    tmp_path, tool
):
    host = await _failing(tool, asyncio.TimeoutError())
    data = await _delegate(tmp_path, tool, host)
    assert data["outcome"]["reason"] == "timeout"
    assert data["preserved_output"] == preserved.REASON_CUT_SHORT


async def test_another_tools_delegated_result_gains_no_field(tmp_path):
    data = await _delegate(tmp_path, "ivy_model_info", {"success": True})
    assert "preserved_output" not in data
