"""A reply that leaves part of its result out names where the whole result is.

A handler cuts a list to ``max_items``, a formatter shows the first rows of a
long table, and the body is cut at ``max_result_chars``. A reply that left
anything out ends with one closing line: the whole result is the preserved
output the reply header names, or a ``<tool>-result-<12 hex>.json`` file in
the session's Session folder (sorted-key JSON, indented), or the reason none
was written. The server answering a delegated call writes nothing; its
delegator asks for the uncut lists and keeps the whole. Every reply here is
rendered as a client receives it: raw JSON off.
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
from ivy_lsp.infra.observability.session import (
    pin_session_id,
    reset_session_logger,
    reset_session_pin,
)
from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp import outcome as oc
from ivy_lsp.mcp import tools
from ivy_lsp.mcp.tools import caller_meta, full_output, preserved, whole_result
from ivy_lsp.mcp.tools.formatters import primitives
from tests.helpers.kept_wholes import (
    closing_line,
    kept_files,
    session_files,
    session_folder,
)
from tests.helpers.reply import http_ctx, on_http, reply_text

pytestmark = pytest.mark.unit

_PORT = 47155


@pytest.fixture(autouse=True)
def session(monkeypatch, tmp_path):
    """Formatted replies, a Session folder under *tmp_path*, and no sidecar."""
    yield from session_folder(monkeypatch, tmp_path)


def _cut_at(monkeypatch, chars: int) -> None:
    monkeypatch.setenv("IVY_LSP_MAX_RESULT_CHARS", str(chars))
    reset_config()


def _rows(n: int) -> list[dict]:
    return [{"name": f"row{i:03d}", "line": i} for i in range(n)]


# ---------------------------------------------------------------------------
# 1. The body cut names its size and the whole result's file
# ---------------------------------------------------------------------------


def test_a_cut_body_ends_with_its_size_and_the_whole_results_file(monkeypatch, session):
    _cut_at(monkeypatch, 300)
    result = {"success": True, "rows": _rows(80)}

    text = tools._format_result("ivy_workspace", result)

    closing = closing_line(text)
    body = text.split("\n\n", 1)[1].rsplit("\n\n---\n", 1)[0]
    assert len(body) == 300
    (kept,) = kept_files(session)
    assert closing.startswith("*Cut at 300 of ")
    assert (
        f"The whole result: `{kept}` ({kept.stat().st_size} bytes, JSON).*" in closing
    )
    assert result[whole_result.FIELD] == str(kept)
    assert kept.name.startswith("ivy_workspace-result-")


def test_the_kept_file_is_the_uncut_result_as_indented_sorted_json(
    monkeypatch, session
):
    _cut_at(monkeypatch, 300)
    result = {"success": True, "rows": _rows(80), "zeta": 1}

    tools._format_result("ivy_workspace", result)

    (kept,) = kept_files(session)
    raw = kept.read_text()
    whole = json.loads(raw)
    assert whole["rows"] == _rows(80)
    assert whole["zeta"] == 1
    lines = raw.splitlines()
    assert len(lines) > 80
    assert max(len(line) for line in lines) < 200
    assert raw == json.dumps(whole, sort_keys=True, indent=1, ensure_ascii=False) + "\n"


def test_a_reply_that_leaves_nothing_out_has_no_closing_line(session):
    result = {"success": True, "rows": _rows(3)}

    text = tools._format_result("ivy_workspace", result)

    assert "\n\n---\n" not in text
    assert whole_result.FIELD not in result
    assert kept_files(session) == []


def test_the_old_trailer_is_gone(monkeypatch, session):
    _cut_at(monkeypatch, 100)
    text = tools._format_result("ivy_workspace", {"success": True, "rows": _rows(50)})
    assert "Truncated at" not in text
    assert "Use more specific parameters" not in text


# ---------------------------------------------------------------------------
# 2. A whole the handler already preserved is named by the header
# ---------------------------------------------------------------------------


def _home(tmp_path: Path):
    (tmp_path / "protocol-testing" / "bgp").mkdir(parents=True, exist_ok=True)

    class _Ctx:
        root = str(tmp_path)

    return _Ctx()


def test_a_preserved_whole_is_named_above_and_nothing_else_is_written(
    monkeypatch, session
):
    from ivy_lsp.mcp.tools.formatters import format_tool_body

    _cut_at(monkeypatch, 200)
    result = {"success": True, "rows": _rows(80)}
    preserved.keep_tool_output(result, _home(session), "bgp", b"the whole output")
    length = len(format_tool_body("ivy_workspace", result))

    text = tools._format_result("ivy_workspace", result)

    assert closing_line(text) == (
        f"*Cut at 200 of {length} characters. The whole result is the preserved "
        "output named above.*"
    )
    assert kept_files(session) == []
    assert whole_result.FIELD not in result


def test_the_pointer_carries_its_files_path(session):
    result: dict = {"success": True}
    preserved.keep_tool_output(result, _home(session), "bgp", b"the whole output")

    pointer = result[preserved.FIELD]
    assert set(pointer) == {"digest", "size", "sub_kind", "protocol", "path"}
    assert Path(pointer["path"]).read_bytes() == b"the whole output"
    assert pointer["path"].endswith(pointer["digest"])
    header = oc.parse_reply_header(tools._format_result("ivy_verify", result))
    assert header["preserved_output"] == pointer


def test_a_citations_pointer_still_has_three_keys_and_a_protocol(session):
    pointer = preserved.preserve(_home(session), "bgp", preserved.TOOL_OUTPUT, b"x")
    assert set(pointer) == {"digest", "size", "sub_kind", "protocol"}


# ---------------------------------------------------------------------------
# 3. A handler's cut lists are kept uncut
# ---------------------------------------------------------------------------


def test_a_remembered_list_is_kept_uncut_and_never_reaches_the_reader(session):
    rows = _rows(80)
    result = {"success": True, "rows": rows[:10], "rows_total": 80}
    whole_result.remember_uncut(result, "rows", rows)

    text = tools._format_result("ivy_workspace", result)

    (kept,) = kept_files(session)
    assert json.loads(kept.read_text())["rows"] == rows
    assert whole_result.UNCUT_KEY not in result
    assert whole_result.UNCUT_KEY not in json.loads(kept.read_text())
    assert closing_line(text) == (
        f"*The whole result: `{kept}` ({kept.stat().st_size} bytes, JSON).*"
    )


def test_a_cut_flag_with_no_uncut_copy_says_the_whole_was_not_kept(session):
    result = {"success": True, "matrix": _rows(5), "matrix_truncated": True}

    text = tools._format_result("ivy_workspace", result)

    assert closing_line(text) == (
        "*The whole result was not kept: the server that ran the tool cut a list "
        "before handing the result back, and sent no uncut copy.*"
    )
    assert kept_files(session) == []


# ---------------------------------------------------------------------------
# 4. A formatter's capped rows, and max_items=0
# ---------------------------------------------------------------------------


def _dashboard(n: int) -> dict:
    return {
        "success": True,
        "mode": "dashboard",
        "verified_files": [f"f{i:03d}.ivy" for i in range(n)],
        "failed_files": [],
    }


def test_rows_a_formatter_leaves_out_name_the_whole(session):
    text = tools._format_result("ivy_diagnostics", _dashboard(45))

    assert "- ... and 15 more" in text
    (kept,) = kept_files(session)
    assert len(json.loads(kept.read_text())["verified_files"]) == 45
    assert closing_line(text).startswith("*The whole result: `")


def test_max_items_zero_shows_every_row_a_formatter_would_cap(session):
    token = primitives.render_everything.set(True)
    try:
        text = tools._format_result("ivy_diagnostics", _dashboard(45))
    finally:
        primitives.render_everything.reset(token)

    assert "f044.ivy" in text
    assert "more" not in text
    assert kept_files(session) == []
    assert "\n\n---\n" not in text


def test_a_call_with_max_items_zero_renders_everything():
    seen = {}

    @tools.safe_tool
    async def ivy_workspace(max_items: int = 50):
        seen["everything"] = primitives.render_everything.get()
        return {"success": True}

    asyncio.run(ivy_workspace(max_items=0))
    assert seen["everything"] is True
    asyncio.run(ivy_workspace(max_items=5))
    assert seen["everything"] is False
    asyncio.run(ivy_workspace())
    assert seen["everything"] is False


def test_capped_shows_the_first_rows_and_notes_the_cut():
    with primitives.noting_cuts() as noted:
        assert primitives.capped(list(range(10)), 3) == [0, 1, 2]
        assert primitives.capped(list(range(3)), 3) == [0, 1, 2]
        assert primitives.capped(list(range(10)), 0) == list(range(10))
    assert noted == [(3, 10)]


# ---------------------------------------------------------------------------
# 5. The delegated hop
# ---------------------------------------------------------------------------


def test_the_server_answering_a_delegated_call_writes_nothing(monkeypatch, session):
    _cut_at(monkeypatch, 200)
    rows = _rows(80)
    result = {"success": True, "rows": rows[:10], "rows_total": 80}
    whole_result.remember_uncut(result, "rows", rows)

    with on_http():
        text = tools._format_result("ivy_workspace", result)

    assert kept_files(session) == []
    assert whole_result.UNCUT_KEY not in result  # no delegator asked
    assert (
        "The whole result was not kept: this server answered a delegated call" in text
    )


def test_a_host_asked_for_the_uncut_lists_hands_them_back(monkeypatch, session):
    rows = _rows(80)

    @tools.safe_tool
    async def ivy_workspace():
        result = {"success": True, "rows": rows[:10], "rows_total": 80}
        whole_result.remember_uncut(result, "rows", rows)
        return result

    meta = type("Meta", (), {"model_extra": {whole_result.META_KEY: True}})()
    reply = asyncio.run(ivy_workspace(mcp_ctx=http_ctx(meta)))

    assert reply.structuredContent[whole_result.UNCUT_KEY]["rows"] == rows
    assert kept_files(session) == []


async def test_the_delegator_keeps_a_hosts_uncut_lists_in_its_own_folder(session):
    rows = _rows(80)
    host = {"success": True, "rows": rows[:10], "rows_total": 80}
    whole_result.remember_uncut(host, "rows", rows)
    sidecar_client.set_sidecar_port(_PORT)
    sidecar_client.set_sidecar_host_selection(_PORT, {"group": None, "layers": []})
    stub = AsyncMock(
        return_value=CallToolResult(
            content=[TextContent(type="text", text="rendered by the host")],
            structuredContent=host,
        )
    )

    with patch("ivy_lsp.mcp.tools.call_sidecar_once", stub):
        stamped = await tools._try_sidecar_delegation(
            "ivy_search", {"q": "x"}, 60.0, call_id="test-call-9"
        )

    (kept,) = kept_files(session)
    assert json.loads(kept.read_text())["rows"] == rows
    assert f"The whole result: `{kept}`" in reply_text(stamped)


async def test_every_delegated_call_asks_for_the_uncut_lists(session):
    sidecar_client.set_sidecar_port(_PORT)
    sidecar_client.set_sidecar_host_selection(_PORT, {"group": None, "layers": []})
    stub = AsyncMock(
        return_value=CallToolResult(
            content=[TextContent(type="text", text="host")],
            structuredContent={"success": True},
        )
    )
    with patch("ivy_lsp.mcp.tools.call_sidecar_once", stub):
        await tools._try_sidecar_delegation(
            "ivy_search", {"query": "x"}, 60.0, call_id="test-call-10"
        )
    meta = stub.await_args.kwargs["meta"]
    assert meta[whole_result.META_KEY] is True
    assert set(meta) == {whole_result.META_KEY, caller_meta.META_KEY}


# ---------------------------------------------------------------------------
# 6. The kind's bound, and a session with no folder
# ---------------------------------------------------------------------------


def test_the_kind_removes_its_oldest_file_to_stay_under_its_total(session):
    folder = session_files(session)
    first = {"rows": _rows(40)}
    whole_result.keep(
        "ivy_search", first, folder=folder, max_file_bytes=10**6, total_bytes=10**6
    )
    (older,) = kept_files(session)
    os.utime(older, (1, 1))
    size = older.stat().st_size
    second = {"rows": _rows(41)}
    whole_result.keep(
        "ivy_search", second, folder=folder, max_file_bytes=10**6, total_bytes=size + 10
    )
    kept = kept_files(session)
    assert older not in kept and len(kept) == 1
    # Another kind's file is never counted or removed.
    other = folder / f"{full_output.FILE_PREFIX}abc.txt"
    other.write_text("x" * 10_000)
    whole_result.keep(
        "ivy_search",
        {"rows": _rows(2)},
        folder=folder,
        max_file_bytes=10**6,
        total_bytes=size + 10,
    )
    assert other.exists()


def test_a_whole_over_the_largest_file_bound_is_not_written(session):
    result = {"rows": _rows(40)}
    field = whole_result.keep(
        "ivy_search",
        result,
        folder=session_files(session),
        max_file_bytes=100,
        total_bytes=10**6,
    )
    assert field.startswith("not kept: it is ")
    assert "largest-file bound of 100 bytes" in field
    assert kept_files(session) == []


def test_no_session_folder_says_so(monkeypatch, session):
    reset_session_pin()
    pin_session_id(None)
    reset_session_logger()
    _cut_at(monkeypatch, 100)

    text = tools._format_result("ivy_workspace", {"success": True, "rows": _rows(40)})

    assert closing_line(text).endswith(
        "The whole result was not kept: no session resolved, so this server has no "
        "Session folder.*"
    )
