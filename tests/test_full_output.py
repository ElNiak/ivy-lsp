"""A verify result without the checker's whole output names the file that holds it.

``ivy_verify`` leaves ``raw_output`` out (``compact``, the default) or cuts it
to ``max_raw_output_length``. Whenever a result does not carry the whole
output and the output is not empty, the session's own MCP server keeps it in a
``verify-output-<12 hex>.txt`` file at the top level of its Session folder, and
the result's ``full_output`` field names the file or says why none was kept. A
cache hit takes the same shape as a fresh run. A delegated check is handed
back whole to a delegator that asks for it in the call's ``_meta``; a host that
does not mark its result as whole cut the output, and nothing is kept.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import socket
import threading
import time
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from mcp.server.fastmcp import Context
from mcp.types import CallToolResult, TextContent

from ivy_lsp.infra.config import get_config, reset_config
from ivy_lsp.infra.observability.session import (
    pin_session_id,
    reset_session_logger,
    reset_session_pin,
)
from ivy_lsp.infra.progress import progress
from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp.tools import (
    _try_sidecar_delegation,
    caller_meta,
    full_output,
    safe_tool,
    whole_result,
)
from tests.helpers.bgp_workspace import BGP_TEST, bgp_workspace
from tests.helpers.full_output_calls import (
    CALLER_SESSION,
    LONG_OUTPUT,
    call_context,
    copies_of,
    hold_host,
    run_with_output,
)
from tests.helpers.mcp_helpers import extract_text, get_mcp_app
from tests.helpers.reply import on_http
from tests.helpers.verify_runs import CHECK_PATCH, IMPORTABLE_PATCH

pytestmark = pytest.mark.unit

_OLD_NOTE_FILE = "/tmp/ivy-lsp-latest.log"

_SHORT = "Isolate this:\n    bgp_t.ivy: line 3: guarantee ... PASS"


@pytest.fixture(autouse=True)
def caller(output_caller):
    """The session every test here runs as; gives the root of its files."""
    return output_caller


def _folder(tmp_path: Path, session: str = CALLER_SESSION) -> Path:
    return tmp_path / "obs" / "sessions" / session


def _kept(tmp_path: Path, session: str = CALLER_SESSION) -> list[Path]:
    folder = _folder(tmp_path, session)
    if not folder.is_dir():
        return []
    return sorted(folder.glob(f"{full_output.FILE_PREFIX}*.txt"))


def _every_kept_file(tmp_path: Path) -> list[Path]:
    return sorted(tmp_path.rglob(f"{full_output.FILE_PREFIX}*"))


_CALL = {"relative_path": BGP_TEST, "isolate": "this", "action": None, "seed": None}


def _keep(result, tmp_path, *, compact, max_raw=2000, folder="default", **limits):
    return full_output.keep(
        result,
        compact=compact,
        call=_CALL,
        max_raw=max_raw,
        max_file_bytes=limits.get("max_file_bytes", 1_000_000),
        total_bytes=limits.get("total_bytes", 10_000_000),
        folder=_folder(tmp_path) if folder == "default" else folder,
    )


# ---------------------------------------------------------------------------
# 1. The rule: a file exactly when the result does not carry the whole output
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "compact, raw, max_raw, kept",
    [
        (True, _SHORT, 2000, True),  # dropped
        (True, LONG_OUTPUT, 2000, True),  # dropped
        (False, _SHORT, 2000, False),  # carried whole
        (False, LONG_OUTPUT, 2000, True),  # cut
        (False, LONG_OUTPUT, 0, False),  # no cut configured: carried whole
        (True, "", 2000, False),  # empty: nothing to keep
        (False, "", 2000, False),
    ],
)
def test_a_file_exists_exactly_when_the_result_does_not_carry_the_output(
    caller, compact, raw, max_raw, kept
):
    result = {"success": True, "raw_output": raw}
    field = _keep(result, caller, compact=compact, max_raw=max_raw)

    files = _kept(caller)
    if kept:
        assert len(files) == 1
        assert field == str(files[0].resolve())
        assert result[full_output.FULL_OUTPUT_FIELD] == field
    else:
        assert files == []
        assert field is None
        assert full_output.FULL_OUTPUT_FIELD not in result
    if compact:
        assert "raw_output" not in result
    elif not kept:
        assert result["raw_output"] == raw


def test_the_file_holds_a_header_then_the_output_byte_for_byte(caller):
    call = {"relative_path": BGP_TEST, "isolate": "this", "action": "hit", "seed": 5}
    result = {"raw_output": LONG_OUTPUT}
    full_output.keep(
        result,
        compact=True,
        call=call,
        max_raw=2000,
        max_file_bytes=1_000_000,
        total_bytes=10_000_000,
        folder=_folder(caller),
    )
    data = Path(result["full_output"]).read_bytes()
    header, _, body = data.partition(b"\n\n")
    lines = header.decode().splitlines()
    assert f"model: {BGP_TEST}" in lines
    assert "isolate: this" in lines
    assert "action: hit" in lines
    assert "seed: 5" in lines
    assert body == LONG_OUTPUT.encode("utf-8")


def test_the_name_is_the_files_own_sha256_prefix(caller):
    result = {"raw_output": LONG_OUTPUT}
    _keep(result, caller, compact=True)
    path = Path(result["full_output"])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    assert path.name == f"verify-output-{digest}.txt"
    assert path.parent == _folder(caller).resolve()


def test_a_cut_ends_with_a_note_naming_the_file(caller):
    result = {"raw_output": LONG_OUTPUT}
    field = _keep(result, caller, compact=False)
    assert result["raw_output"].startswith(LONG_OUTPUT[:2000])
    note = result["raw_output"][2000:]
    assert "cut at 2000 characters" in note
    assert field in note
    assert _OLD_NOTE_FILE not in result["raw_output"]


def test_the_same_output_twice_names_one_file_and_writes_it_once(caller):
    first = {"raw_output": LONG_OUTPUT}
    _keep(first, caller, compact=True)
    path = Path(first["full_output"])
    old = time.time() - 3600
    os.utime(path, (old, old))

    second = {"raw_output": LONG_OUTPUT}
    _keep(second, caller, compact=True)

    assert second["full_output"] == first["full_output"]
    assert _kept(caller) == [path]
    assert path.stat().st_mtime == pytest.approx(
        old
    ), "a file already there is left as it is"


def test_a_removed_file_is_written_again_under_the_same_name(caller):
    first = {"raw_output": LONG_OUTPUT}
    _keep(first, caller, compact=True)
    path = Path(first["full_output"])
    path.unlink()

    again = {"raw_output": LONG_OUTPUT}
    _keep(again, caller, compact=True)
    assert again["full_output"] == first["full_output"]
    assert path.exists()


# ---------------------------------------------------------------------------
# 1b. The bound: a total, oldest written first, and a largest single file
# ---------------------------------------------------------------------------


def test_the_defaults_are_64_mib_in_all_and_4_mib_a_file(monkeypatch):
    monkeypatch.delenv("IVY_LSP_FULL_OUTPUT_TOTAL_BYTES")
    monkeypatch.delenv("IVY_LSP_FULL_OUTPUT_MAX_FILE_BYTES")
    reset_config()
    cfg = get_config()
    assert cfg.full_output_total_bytes == 64 * 1024 * 1024
    assert cfg.full_output_max_file_bytes == 4 * 1024 * 1024


def _three_outputs(tmp_path, total_bytes):
    paths = []
    for n, stamp in enumerate((1000, 3000, 2000)):
        result = {"raw_output": f"{LONG_OUTPUT}\nrun {n}"}
        _keep(result, tmp_path, compact=True, total_bytes=total_bytes)
        path = Path(result["full_output"])
        os.utime(path, (stamp, stamp))
        paths.append(path)
    return paths


def test_over_the_total_the_oldest_written_file_goes_first(caller):
    size = len(full_output.file_content(f"{LONG_OUTPUT}\nrun 0", _CALL))
    first, second, third = _three_outputs(caller, total_bytes=10 * size)
    total = 3 * size + size // 2  # room for three, not four

    _keep(
        {"raw_output": f"{LONG_OUTPUT}\nrun 3"}, caller, compact=True, total_bytes=total
    )

    assert not first.exists(), "written first (oldest time) goes first"
    assert second.exists() and third.exists()
    assert len(_kept(caller)) == 3


def test_a_file_already_there_takes_no_room_and_removes_nothing(caller):
    size = len(full_output.file_content(f"{LONG_OUTPUT}\nrun 0", _CALL))
    paths = _three_outputs(caller, total_bytes=3 * size)

    again = {"raw_output": f"{LONG_OUTPUT}\nrun 1"}
    _keep(again, caller, compact=True, total_bytes=3 * size)

    assert again["full_output"] == str(paths[1])
    assert all(path.exists() for path in paths)


def test_other_files_in_the_folder_are_never_counted_or_removed(caller):
    folder = _folder(caller)
    folder.mkdir(parents=True)
    events = folder / "events.jsonl"
    events.write_text("x" * 50_000)
    size = len(full_output.file_content(LONG_OUTPUT, _CALL))
    _keep({"raw_output": LONG_OUTPUT}, caller, compact=True, total_bytes=size)
    assert events.exists()
    assert len(_kept(caller)) == 1


@pytest.mark.parametrize("compact", [True, False])
def test_over_the_largest_file_the_file_keeps_the_head_and_tail(caller, compact):
    result = {"raw_output": LONG_OUTPUT}
    field = _keep(result, caller, compact=compact, max_file_bytes=1000)

    data = Path(field).read_bytes()
    header, _, body = data.partition(b"\n\n")
    whole = len(LONG_OUTPUT.encode())
    assert (
        f"part: the head and the tail of an output of {whole} bytes".encode() in header
    )
    assert body.startswith(LONG_OUTPUT.encode()[:500])
    assert body.endswith(LONG_OUTPUT.encode()[-500:])
    assert f"{whole - 1000} bytes of the output left out".encode() in body
    if not compact:
        assert "holds its head and tail" in result["raw_output"][2000:]


def test_a_host_trims_to_the_delegators_limit_and_says_how_much(caller):
    result = {"raw_output": LONG_OUTPUT}
    full_output.hand_back(result, 1000)
    assert result[full_output.WHOLE_MARK] == {
        "part": True,
        "bytes": len(LONG_OUTPUT.encode()),
    }
    assert len(result["raw_output"].encode()) < len(LONG_OUTPUT.encode())

    field = _keep(result, caller, compact=True)
    header = Path(field).read_bytes().partition(b"\n\n")[0]
    assert f"an output of {len(LONG_OUTPUT.encode())} bytes".encode() in header


# ---------------------------------------------------------------------------
# 2. When nothing is kept: the field says why, and nothing is written anywhere
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("compact", [True, False])
def test_no_session_keeps_nothing_and_names_the_setting(caller, compact):
    result = {"raw_output": LONG_OUTPUT}
    field = _keep(result, caller, compact=compact, folder=None)
    assert field.startswith("not kept: ")
    assert "no session" in field
    assert "IVY_LSP_MAX_RAW_OUTPUT_LENGTH" in field
    assert _every_kept_file(caller) == []
    if not compact:
        assert field in result["raw_output"][2000:]


def test_a_failed_write_says_so_with_the_error(caller):
    blocker = caller / "not-a-folder"
    blocker.write_text("a file where the folder should be")
    result = {"raw_output": LONG_OUTPUT}
    field = _keep(result, caller, compact=True, folder=blocker / "sessions" / "x")
    assert field.startswith("not kept: writing it to ")
    assert "failed" in field
    assert _every_kept_file(caller) == []


def test_the_session_folder_is_the_session_loggers_whatever_the_switch(
    caller, monkeypatch
):
    monkeypatch.setenv("IVY_OBSERVABILITY_ENABLED", "0")
    reset_config()
    reset_session_logger()
    assert full_output.session_folder() == _folder(caller)


def test_an_unresolved_session_has_no_folder(caller):
    reset_session_pin()
    pin_session_id(None)
    reset_session_logger()
    assert full_output.session_folder() is None


# ---------------------------------------------------------------------------
# 3. Through the tool: a fresh run and a cache hit take one shape
# ---------------------------------------------------------------------------


async def _verify_twice(tmp_path, **args):
    bgp_workspace(tmp_path)
    mcp = get_mcp_app(workspace_root=str(tmp_path))
    call = {"relative_path": BGP_TEST, "use_cache": True, **args}
    stub = copies_of(run_with_output(LONG_OUTPUT))
    with patch(CHECK_PATCH, stub), patch(IMPORTABLE_PATCH, return_value=True):
        fresh = json.loads(extract_text(await mcp.call_tool("ivy_verify", call)))
        # The first run's record ages out (progress_retention), so the repeat
        # reaches the verify cache, which this test pins, and is not answered
        # from the record.
        progress.clear()
        cached = json.loads(extract_text(await mcp.call_tool("ivy_verify", call)))
    assert stub.await_count == 1
    return fresh, cached


async def test_a_default_run_and_its_cache_hit_name_the_same_file(caller):
    fresh, cached = await _verify_twice(caller)

    assert cached["cached"] is True
    for result in (fresh, cached):
        assert "raw_output" not in result, "compact leaves the output out"
        assert full_output.WHOLE_MARK not in result
    files = _kept(caller)
    assert len(files) == 1
    assert fresh["full_output"] == cached["full_output"] == str(files[0].resolve())


async def test_a_cut_run_and_its_cache_hit_end_with_the_same_note(caller):
    fresh, cached = await _verify_twice(caller, compact=False)

    for result in (fresh, cached):
        assert len(result["raw_output"]) < len(LONG_OUTPUT)
        assert result["raw_output"].startswith(LONG_OUTPUT[:2000])
        assert result["full_output"] in result["raw_output"]
        assert _OLD_NOTE_FILE not in result["raw_output"]
    assert Path(fresh["full_output"]).read_bytes().endswith(LONG_OUTPUT.encode())


async def test_a_short_output_is_returned_whole_with_no_field(caller):
    bgp_workspace(caller)
    mcp = get_mcp_app(workspace_root=str(caller))
    with (
        patch(CHECK_PATCH, copies_of(run_with_output(_SHORT))),
        patch(IMPORTABLE_PATCH, return_value=True),
    ):
        data = json.loads(
            extract_text(
                await mcp.call_tool(
                    "ivy_verify", {"relative_path": BGP_TEST, "compact": False}
                )
            )
        )
    assert data["raw_output"] == _SHORT
    assert "full_output" not in data
    assert _every_kept_file(caller) == []


async def test_the_description_names_the_field(caller):
    from ivy_lsp.mcp.context import ToolContext
    from ivy_lsp.mcp.server import create_mcp_app

    app = create_mcp_app(ToolContext(root=str(caller)))
    tools = {t.name: t for t in await app.list_tools()}
    text = tools["ivy_verify"].description
    assert "full_output" in text
    assert "not a trace" in text
    assert _OLD_NOTE_FILE not in text


# ---------------------------------------------------------------------------
# 4. The delegator: asks for the whole output, keeps it on its own side
# ---------------------------------------------------------------------------


def _host_reply(structured: dict) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text="rendered by the host")],
        structuredContent=structured,
    )


async def _delegate(reply, call=None):
    """Delegate one call, answered as on the delegated hop.

    The fields these tests read (``full_output``, ``raw_output``) are the
    stamped dict's, which rides only that hop; its text is the reply a stdio
    client reads.
    """
    hold_host()
    stub = AsyncMock(return_value=reply)
    with patch("ivy_lsp.mcp.tools.call_sidecar_once", stub), on_http():
        result = await _try_sidecar_delegation(
            "ivy_verify",
            {"relative_path": BGP_TEST},
            900.0,
            call=call,
            call_id="test-call-19",
        )
    return result, stub


def _end_rows(tmp_path: Path) -> list[dict]:
    path = _folder(tmp_path) / "events.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    return [row for row in rows if row["event_type"] == "delegation_end"]


async def test_the_delegator_asks_for_the_whole_output_in_meta(caller):
    run = run_with_output(LONG_OUTPUT)
    run[full_output.WHOLE_MARK] = {"part": False}
    _result, stub = await _delegate(_host_reply(run))
    meta = stub.await_args.kwargs["meta"]
    assert meta[full_output.META_KEY] == {"max_file_bytes": 1_000_000}
    assert set(meta) == {
        full_output.META_KEY,
        caller_meta.META_KEY,
        whole_result.META_KEY,
    }


async def test_another_tool_is_sent_with_its_caller_and_the_uncut_ask_in_meta(caller):
    # ivy-lsp-performance 04, R5: every delegated call names its caller, and
    # every one asks for its cut lists uncut.
    hold_host()
    stub = AsyncMock(return_value=_host_reply({"success": True}))
    with patch("ivy_lsp.mcp.tools.call_sidecar_once", stub):
        await _try_sidecar_delegation("ivy_compile", {}, 60.0, call_id="test-call-20")
    assert set(stub.await_args.kwargs["meta"]) == {
        caller_meta.META_KEY,
        whole_result.META_KEY,
    }


@pytest.mark.parametrize("compact", [True, False])
async def test_a_marked_result_is_kept_in_the_delegators_folder(
    caller, monkeypatch, compact
):
    monkeypatch.setenv("IVY_LSP_DEBUG_LOG", "1")
    reset_config()
    run = run_with_output(LONG_OUTPUT)
    run[full_output.WHOLE_MARK] = {"part": False}
    result, _stub = await _delegate(
        _host_reply(run), call={"relative_path": BGP_TEST, "compact": compact}
    )

    data = result.structuredContent
    files = _kept(caller)
    assert len(files) == 1
    assert data["full_output"] == str(files[0].resolve())
    assert full_output.WHOLE_MARK not in data
    if compact:
        assert "raw_output" not in data
    else:
        assert data["full_output"] in data["raw_output"]
    assert result.content[0].text != "rendered by the host", "rendered again"
    assert [row["payload"].get("full_output") for row in _end_rows(caller)] == [
        data["full_output"]
    ]


async def test_an_unmarked_compact_result_says_the_host_cut_it(caller):
    run = run_with_output(LONG_OUTPUT)
    run.pop("raw_output")
    result, _stub = await _delegate(_host_reply(run))
    data = result.structuredContent
    assert data["full_output"].startswith("not kept: ")
    assert "the server that ran the check" in data["full_output"]
    assert "restart" in data["full_output"]
    assert _every_kept_file(caller) == []


async def test_an_unmarked_cut_result_loses_the_old_note(caller):
    run = run_with_output(LONG_OUTPUT)
    run["raw_output"] = (
        LONG_OUTPUT[:2000] + "\n... [truncated at 2000 chars, full output in "
        "/tmp/ivy-lsp-latest.log]"
    )
    result, _stub = await _delegate(
        _host_reply(run), call={"relative_path": BGP_TEST, "compact": False}
    )
    data = result.structuredContent
    assert _OLD_NOTE_FILE not in data["raw_output"]
    assert data["raw_output"].startswith(LONG_OUTPUT[:2000])
    assert data["full_output"] in data["raw_output"]
    assert _every_kept_file(caller) == []


async def test_an_unmarked_refusal_keeps_nothing_and_is_not_shaped(caller):
    refusal = _host_reply({"success": False, "message": "refused before any run"})
    result, _stub = await _delegate(refusal)
    data = dict(result.structuredContent)
    data.pop("_context")
    # The one field a delegator adds: no preservation field came back.
    assert data.pop("preserved_output").startswith("not preserved: the server")
    assert data == refusal.structuredContent
    assert _every_kept_file(caller) == []


# ---------------------------------------------------------------------------
# 5. The host: whole to a landed delegator, today's cut to an older one
# ---------------------------------------------------------------------------


def _verify_tool(raw: str):
    async def ivy_verify(relative_path: str = "", compact: bool = True):
        return {"success": True, "check_results": {"failed": 0}, "raw_output": raw}

    return safe_tool(ivy_verify)


async def test_a_host_hands_a_landed_delegator_the_whole_output(caller):
    meta = {full_output.META_KEY: {"max_file_bytes": 1_000_000}}
    result = await _verify_tool(LONG_OUTPUT)(
        relative_path=BGP_TEST, mcp_ctx=call_context(meta, over_http=True)
    )
    assert result["raw_output"] == LONG_OUTPUT
    assert result[full_output.WHOLE_MARK] == {"part": False}
    assert "full_output" not in result
    assert _every_kept_file(caller) == []


@pytest.mark.parametrize("compact", [True, False])
async def test_a_host_cuts_for_an_older_delegator_and_keeps_nothing(caller, compact):
    result = await _verify_tool(LONG_OUTPUT)(
        relative_path=BGP_TEST,
        compact=compact,
        mcp_ctx=call_context(None, over_http=True),
    )
    assert full_output.WHOLE_MARK not in result
    assert result["full_output"].startswith("not kept: ")
    assert "did not ask for the whole output" in result["full_output"]
    if compact:
        assert "raw_output" not in result
    else:
        assert result["raw_output"].startswith(LONG_OUTPUT[:2000])
        assert len(result["raw_output"]) < len(LONG_OUTPUT)
    assert _every_kept_file(caller) == []


async def test_a_call_from_the_sessions_own_client_is_kept_here(caller):
    result = await _verify_tool(LONG_OUTPUT)(
        relative_path=BGP_TEST, mcp_ctx=call_context(None, over_http=False)
    )
    assert "raw_output" not in result
    assert result["full_output"] == str(_kept(caller)[0].resolve())


@pytest.mark.parametrize(
    "meta",
    [
        {full_output.META_KEY: {"max_file_bytes": 0}},
        {full_output.META_KEY: {"max_file_bytes": True}},
        {full_output.META_KEY: "yes"},
        {"other/key": {"max_file_bytes": 10}},
    ],
)
def test_a_malformed_or_foreign_meta_asks_for_nothing(meta):
    assert (
        full_output.requested_max_file_bytes(call_context(meta, over_http=True)) is None
    )


def test_no_request_context_is_a_local_call():
    class _NoRequest:
        @property
        def request_context(self):
            raise ValueError("Context is not available outside of a request")

    assert full_output.requested_max_file_bytes(_NoRequest()) is None
    assert full_output.arrived_from_another_process(_NoRequest()) is False
    assert full_output.arrived_from_another_process(None) is False


# ---------------------------------------------------------------------------
# 6. On the wire: the key crosses streamable HTTP, and an HTTP call is told
# ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


async def test_the_meta_key_and_the_http_request_reach_a_real_server():
    import uvicorn
    from mcp.server.fastmcp import FastMCP

    seen: dict = {}
    app = FastMCP("probe")

    @app.tool()
    async def probe(ctx: Context) -> str:
        seen["asked"] = full_output.requested_max_file_bytes(ctx)
        seen["over_http"] = full_output.arrived_from_another_process(ctx)
        return "ok"

    port = _free_port()
    server = uvicorn.Server(
        uvicorn.Config(
            app.streamable_http_app(), host="127.0.0.1", port=port, log_level="error"
        )
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(100):
            if server.started:
                break
            await asyncio.sleep(0.05)
        meta = {full_output.META_KEY: {"max_file_bytes": 4096}}
        reply = await sidecar_client.call_sidecar_once(
            port, "probe", {}, 10.0, meta=meta
        )
        assert reply is not None and not isinstance(reply, sidecar_client.LostInFlight)
        assert seen == {"asked": 4096, "over_http": True}

        seen.clear()
        await sidecar_client.call_sidecar_once(port, "probe", {}, 10.0)
        assert seen == {"asked": None, "over_http": True}
    finally:
        server.should_exit = True
        thread.join(timeout=5)
