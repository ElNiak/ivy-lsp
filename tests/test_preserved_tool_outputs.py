"""Every run of the four evidence tools preserves its whole output and names it.

``ivy_verify``, ``ivy_compile``, ``ivy_iut_test`` and ``ivy_coverage`` keep
the whole output of each run in the home's preserved-output store, under the
``tool_output`` sub-kind, and the result's ``preserved_output`` field carries
``{digest, size, sub_kind, protocol}``, or a sentence starting
``not preserved:`` saying why nothing was kept. A refusal before any run
carries no field. The server that ran the tool preserves, before any cut; a
delegator passes the host's field on, and says so when none came back.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from mcp.types import CallToolResult, TextContent

from ivy_lsp.infra.config import reset_config
from ivy_lsp.mcp.tools import _try_sidecar_delegation, preserved, safe_tool
from tests.helpers.mcp_helpers import extract_text, get_mcp_app
from tests.helpers.reply import reply_header
from tests.test_full_output import (  # noqa: F401  (caller is a fixture)
    _CHECKER_PATCH,
    _IMPORTABLE_PATCH,
    _LONG,
    _REL,
    _bgp_workspace,
    _copies_of,
    _ctx,
    _hold_host,
    _run,
    caller,
)
from tests.test_iut_testing import _fake_root, _make_iut_tool
from tests.test_tool_workflow_state import MockToolContext

pytestmark = pytest.mark.unit

_COMPILE_PATCH = "ivy_lsp.mcp.tools.verification.shared_ivy_compile"
_COMPILE_IMPORTABLE = "ivy_lsp.mcp.tools.verification.ivy_entry_importable"
_FOUR = ("ivy_verify", "ivy_compile", "ivy_iut_test", "ivy_coverage")


def _store(home: Path) -> Path:
    return home / ".panther-ivy" / "preserved" / "tool_output"


def _bytes_of(home: Path, pointer: dict) -> bytes:
    assert pointer["sub_kind"] == "tool_output"
    data = (_store(home) / pointer["digest"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == pointer["digest"]
    assert len(data) == pointer["size"]
    return data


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
    _bgp_workspace(tmp_path)
    mcp = get_mcp_app(workspace_root=str(tmp_path))
    call = {"relative_path": _REL, "use_cache": True, "protocol": "bgp"}
    stub = _copies_of(_run(_LONG))
    with patch(_CHECKER_PATCH, stub), patch(_IMPORTABLE_PATCH, return_value=True):
        fresh = await _call(mcp, "ivy_verify", call)
        cached = await _call(mcp, "ivy_verify", call)

    assert stub.await_count == 1 and cached["cached"] is True
    assert fresh["preserved_output"] == cached["preserved_output"]
    assert fresh["preserved_output"]["protocol"] == "bgp"
    home = tmp_path / "protocol-testing" / "bgp"
    assert _bytes_of(home, fresh["preserved_output"]) == _LONG.encode()
    assert "raw_output" not in fresh, "the compact strip still applies"


async def test_a_verify_run_naming_no_protocol_preserves_nothing(tmp_path):
    _bgp_workspace(tmp_path)
    mcp = get_mcp_app(workspace_root=str(tmp_path))
    with (
        patch(_CHECKER_PATCH, _copies_of(_run(_LONG))),
        patch(_IMPORTABLE_PATCH, return_value=True),
    ):
        data = await _call(mcp, "ivy_verify", {"relative_path": _REL})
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
    result = await _verify_host(tmp_path, _LONG)(
        relative_path=_REL, protocol="bgp", mcp_ctx=_ctx(meta, over_http=True)
    )
    assert len(result["raw_output"].encode()) < len(_LONG.encode())
    assert _bytes_of(home, result["preserved_output"]) == _LONG.encode()


async def test_a_verify_result_no_check_produced_carries_no_field(tmp_path):
    (tmp_path / "protocol-testing" / "bgp").mkdir(parents=True)
    result = await _verify_host(tmp_path, "")(
        relative_path=_REL, protocol="bgp", mcp_ctx=_ctx(None, over_http=False)
    )
    assert "preserved_output" not in result


# ---------------------------------------------------------------------------
# ivy_compile
# ---------------------------------------------------------------------------

_COMPILED = {
    "success": False,
    "diagnostics": [],
    "raw_output": "ivyc: line 1\n" * 400,
    "executable_path": None,
}


async def _compile(tmp_path, **args) -> dict:
    _bgp_workspace(tmp_path)
    mcp = get_mcp_app(workspace_root=str(tmp_path))

    async def _one(**_kwargs):
        return dict(_COMPILED)

    with (
        patch(_COMPILE_PATCH, AsyncMock(side_effect=_one)),
        patch(_COMPILE_IMPORTABLE, return_value=True),
    ):
        return await _call(mcp, "ivy_compile", {"relative_path": _REL, **args})


async def test_a_compile_naming_its_protocol_preserves_its_output_whole(tmp_path):
    data = await _compile(tmp_path, protocol="bgp")
    home = tmp_path / "protocol-testing" / "bgp"
    assert _bytes_of(home, data["preserved_output"]) == _COMPILED["raw_output"].encode()
    assert data["raw_output"] == _COMPILED["raw_output"]


async def test_a_compile_naming_no_protocol_preserves_nothing(tmp_path):
    data = await _compile(tmp_path)
    _not_preserved(data["preserved_output"], "no protocol named")


async def test_a_compile_whose_protocol_names_no_home_preserves_nothing(tmp_path):
    data = await _compile(tmp_path, protocol="quic")
    _not_preserved(data["preserved_output"], "names no home")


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
    from tests.test_mcp_output_quality import _build_graph_with_rfc_gaps, _get_mcp_app

    graph = _build_graph_with_rfc_gaps()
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
    return _get_mcp_app(requirement_graph=graph, workspace_root=str(root))


async def _coverage(root: Path, args: dict) -> dict:
    result = await _coverage_app(root).call_tool("ivy_coverage", args)
    return json.loads(extract_text(result))


async def test_coverage_preserves_its_result_before_the_cut(tmp_path):
    data = await _coverage(
        tmp_path, {"mode": "gaps", "protocol": "quic", "max_items": 1}
    )
    assert len(data["uncoveredRfcRequirements"]) == 1
    assert data["uncovered_requirements_truncated"] is True

    kept = _bytes_of(tmp_path / "protocol-testing" / "quic", data["preserved_output"])
    whole = json.loads(kept)
    assert len(whole["uncoveredRfcRequirements"]) == 2
    assert "uncovered_requirements_truncated" not in whole
    assert kept == json.dumps(whole, sort_keys=True, default=str).encode()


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
    _root, submodule = _fake_root(tmp_path, _LOUD_PANTHER)
    home = submodule / "protocol-testing" / "bgp"
    home.mkdir(parents=True)
    tool = _make_iut_tool(str(submodule))

    result = asyncio.run(tool(protocol="bgp", test_name="My_Test", iut_name="frr_bgp"))

    assert len(result["test_stdout"]) == 5000, "the result's own cut stays"
    parts = _sections(_bytes_of(home, result["preserved_output"]))
    assert parts["stdout"] == b"o" * 6000
    assert parts["stderr"] == b"e" * 2500
    assert parts["iut_logs"].decode() == result["iut_logs"]
    assert result["preserved_output"]["protocol"] == "bgp"


def test_an_iut_run_whose_protocol_names_no_home_preserves_nothing(tmp_path):
    _root, submodule = _fake_root(tmp_path, _LOUD_PANTHER)
    tool = _make_iut_tool(str(submodule))
    result = asyncio.run(tool(protocol="bgp", test_name="My_Test", iut_name="frr_bgp"))
    _not_preserved(result["preserved_output"], "names no home")


def test_an_iut_refusal_before_the_run_carries_no_field(tmp_path):
    _root, submodule = _fake_root(tmp_path)
    tool = _make_iut_tool(str(submodule))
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
    _hold_host()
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
            tool, {"relative_path": _REL}, 60.0, call={"relative_path": _REL}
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


async def test_another_tools_delegated_result_gains_no_field(tmp_path):
    data = await _delegate(tmp_path, "ivy_model_info", {"success": True})
    assert "preserved_output" not in data
