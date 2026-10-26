"""ivy_readback prepares blind input, records renderings, and reports pairs."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from ivy_lsp.core.semantic.readback import load_readbacks, witness_hash
from ivy_lsp.core.workspace.context import WorkspaceContext
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.outcome import default_outcome
from ivy_lsp.mcp.server import create_mcp_app
from ivy_lsp.mcp.tools.readback import (
    _resolve_index_dir,
    prepare_readback,
    record_readback,
    register_readback_tools,
    report_readbacks,
)
from tests.helpers.mcp_helpers import extract_text, get_mcp_app

SOURCE = """#lang ivy1.7
action open_msg(h: hold_time) = {
    # [rfc4271:4.2.2] Hold Time MUST be zero or at least three seconds
    require h = 0 | h >= 3;
}
"""

MANIFEST = """rfc: RFC4271
requirements:
  rfc4271:4.2.2:
    text: "Hold Time MUST be zero or at least three seconds."
    section: "4.2.2"
    level: MUST
  rfc4271:4.3:
    text: "An UPDATE message MUST carry a well-formed path attribute."
    section: "4.3"
    level: MUST
"""


@pytest.mark.mcp
def test_prepare_returns_blind_input_without_the_tag(tmp_path):
    path = tmp_path / "bgp.ivy"
    path.write_text(SOURCE)
    out = prepare_readback(
        str(path), line=3, formula_text="h = 0 | h >= 3", kind="require"
    )
    assert "rfc4271" not in out["blind_input"]
    # An empty blind_input would satisfy the assertion above vacuously, so the
    # test that certifies this feature's one invariant could not fail on the
    # empty path. Pin that the predicate actually survived the masking.
    assert "h = 0 | h >= 3" in out["blind_input"]
    assert "Hold Time MUST" not in out["blind_input"]
    assert out["witness_hash"] == witness_hash("h = 0 | h >= 3", "require")


@pytest.mark.mcp
def test_record_persists_the_rendering(tmp_path):
    key = witness_hash("h = 0 | h >= 3", "require")
    record_readback(
        str(tmp_path),
        witness_hash=key,
        rendering="Asserts h is zero or at least three.",
        model="claude-opus-5",
        req_ids=["rfc4271:4.2.2"],
    )
    stored = load_readbacks(str(tmp_path))
    assert stored[key].rendering.startswith("Asserts h is zero")
    assert stored[key].req_ids == ["rfc4271:4.2.2"]


@pytest.mark.mcp
def test_report_pairs_each_rendering_with_its_requirement_text(tmp_path):
    """The comparison surface: RFC sentence beside the auditor's rendering.

    The brief's two tests never execute this path, and it is where the
    brief was most wrong -- ``load_requirements_from_manifests`` returns a
    list of ``RfcRequirement``, not a mapping.
    """
    protocol_dir = tmp_path / "protocol-testing" / "bgp"
    index_dir = protocol_dir / ".ivy-index"
    protocol_dir.mkdir(parents=True)
    (protocol_dir / "bgp_requirements.yaml").write_text(MANIFEST)

    key = witness_hash("h = 0 | h >= 3", "require")
    record_readback(
        str(index_dir),
        witness_hash=key,
        rendering="Asserts h is zero or at least three.",
        model="claude-opus-5",
        req_ids=["rfc4271:4.2.2"],
    )

    out = report_readbacks(str(index_dir), str(tmp_path), "bgp")

    assert out["judged"] == 1
    assert out["unjudged"] == 1
    assert len(out["pairs"]) == 1
    pair = out["pairs"][0]
    assert pair["req_id"] == "rfc4271:4.2.2"
    assert pair["rfc_text"].startswith("Hold Time MUST be zero")
    assert pair["rendering"].startswith("Asserts h is zero")
    assert pair["model"] == "claude-opus-5"


@pytest.mark.mcp
def test_report_surfaces_a_rendering_tagged_with_an_unknown_requirement(tmp_path):
    """An unpairable rendering is reported, not silently dropped.

    ``unjudged`` counts *requirements* with no rendering, so it structurally
    cannot surface a *rendering* with no requirement. A rendering costs a
    model call; losing one to a mistyped req_id would be the same class of
    loss that makes ``save_readbacks`` raise on write.
    """
    protocol_dir = tmp_path / "protocol-testing" / "bgp"
    index_dir = protocol_dir / ".ivy-index"
    protocol_dir.mkdir(parents=True)
    (protocol_dir / "bgp_requirements.yaml").write_text(MANIFEST)

    key = witness_hash("x > 0", "require")
    record_readback(
        str(index_dir),
        witness_hash=key,
        rendering="Asserts x is positive.",
        model="claude-opus-5",
        req_ids=["rfc4271:9.9.9"],
    )

    out = report_readbacks(str(index_dir), str(tmp_path), "bgp")

    assert out["pairs"] == []
    assert out["judged"] == 0
    assert out["unjudged"] == 2
    assert out["unpaired"] == [
        {
            "witness_hash": key,
            "req_ids": ["rfc4271:9.9.9"],
            "reason": "unknown_req_ids",
        }
    ]


@pytest.mark.mcp
def test_report_surfaces_a_rendering_with_no_req_ids_at_all(tmp_path):
    """The empty-req_ids shape never enters the pairing loop, so pin it too."""
    protocol_dir = tmp_path / "protocol-testing" / "bgp"
    index_dir = protocol_dir / ".ivy-index"
    protocol_dir.mkdir(parents=True)
    (protocol_dir / "bgp_requirements.yaml").write_text(MANIFEST)

    key = witness_hash("y > 0", "require")
    record_readback(
        str(index_dir),
        witness_hash=key,
        rendering="Asserts y is positive.",
        model="claude-opus-5",
    )

    out = report_readbacks(str(index_dir), str(tmp_path), "bgp")

    assert out["unpaired"] == [
        {"witness_hash": key, "req_ids": [], "reason": "no_req_ids"}
    ]


@pytest.mark.mcp
def test_a_partly_paired_record_reports_only_the_ids_that_missed(tmp_path):
    """One good id must not hide a second, broken one on the same record."""
    protocol_dir = tmp_path / "protocol-testing" / "bgp"
    index_dir = protocol_dir / ".ivy-index"
    protocol_dir.mkdir(parents=True)
    (protocol_dir / "bgp_requirements.yaml").write_text(MANIFEST)

    key = witness_hash("h = 0 | h >= 3", "require")
    record_readback(
        str(index_dir),
        witness_hash=key,
        rendering="Asserts h is zero or at least three.",
        model="claude-opus-5",
        req_ids=["rfc4271:4.2.2", "rfc4271:9.9.9"],
    )

    out = report_readbacks(str(index_dir), str(tmp_path), "bgp")

    assert len(out["pairs"]) == 1
    assert out["pairs"][0]["req_id"] == "rfc4271:4.2.2"
    assert out["unpaired"] == [
        {
            "witness_hash": key,
            "req_ids": ["rfc4271:9.9.9"],
            "reason": "unknown_req_ids",
        }
    ]


class _StubIndex:
    def __init__(self, index_dir):
        self.index_dir = index_dir


class _StubWorkspaceContext:
    def __init__(self, protocol_indexes):
        self.protocol_indexes = protocol_indexes


class _StubCtx:
    def __init__(self, protocol_indexes, root="/w"):
        self.workspace_context = _StubWorkspaceContext(protocol_indexes)
        self.root = root

    def build_context_metadata(self):
        """Non-empty on purpose.

        ``safe_tool`` only writes ``result["_context"]`` when this is
        truthy, so an empty dict would skip the very injection path the
        no-path test needs to cover. These are the shapes the real
        ``ToolContext.build_context_metadata`` emits: names, never paths.
        """
        return {"workspace": "bgp", "layers": ["bgp_stack"], "set_by": "explicit"}

    def validate_path(self, relative_path):
        return str(Path(self.root) / relative_path)


@pytest.mark.mcp
def test_index_dir_comes_from_the_loaded_protocol_index():
    """The resolver reads ProtocolIndex.index_dir; it never rebuilds the path.

    The brief invented ``ctx.index_dir_for()``. Reconstructing
    ``protocol-testing/<p>/.ivy-index`` here instead would be a second copy
    of a layout ``WorkspaceContext.load_indexes`` already owns.
    """
    ctx = _StubCtx({"bgp": _StubIndex("/w/protocol-testing/bgp/.ivy-index")})

    assert _resolve_index_dir(ctx, "bgp") == (
        "/w/protocol-testing/bgp/.ivy-index",
        "bgp",
    )


@pytest.mark.mcp
def test_index_dir_is_inferred_when_exactly_one_protocol_is_indexed():
    ctx = _StubCtx({"quic": _StubIndex("/w/protocol-testing/quic/.ivy-index")})

    assert _resolve_index_dir(ctx, None) == (
        "/w/protocol-testing/quic/.ivy-index",
        "quic",
    )


@pytest.mark.mcp
def test_unindexed_protocol_is_an_error_rather_than_a_guessed_path():
    ctx = _StubCtx({"bgp": _StubIndex("/w/protocol-testing/bgp/.ivy-index")})

    result = _resolve_index_dir(ctx, "coap")

    assert result["success"] is False
    assert "run ivy_index first" in result["message"]
    # A loaded context lacking the protocol has no stored index for it, and
    # ivy_index is its remedy: it rebuilds one and this context reloads.
    assert result["outcome"]["reason"] == "no_stored_index"
    assert result["outcome"]["detail"] == result["message"]


@pytest.mark.mcp
def test_ambiguous_protocol_is_an_error():
    ctx = _StubCtx(
        {
            "bgp": _StubIndex("/w/protocol-testing/bgp/.ivy-index"),
            "quic": _StubIndex("/w/protocol-testing/quic/.ivy-index"),
        }
    )

    result = _resolve_index_dir(ctx, None)

    assert result["success"] is False
    assert "pass protocol=" in result["message"]
    # An argument error: the resolver types it no reason of its own.
    assert "outcome" not in result


def _register_and_capture(ctx):
    """Register the readback tool on a mock MCP and return the tool function."""
    mcp = MagicMock()
    tool_fn = None

    def capture_tool():
        def decorator(fn):
            nonlocal tool_fn
            tool_fn = fn
            return fn

        return decorator

    mcp.tool = capture_tool
    register_readback_tools(mcp, ctx)
    assert tool_fn is not None, "ivy_readback tool was not registered"
    return tool_fn


@pytest.mark.mcp
async def test_record_refuses_an_empty_formula_text(tmp_path):
    """An empty formula_text hashes to one shared key and overwrites silently.

    ``witness_hash("", "require")`` is a perfectly valid digest, so without
    this guard every call that forgot formula_text would land on the same
    witness and clobber the previous rendering -- the exact loss
    ``save_readbacks`` refuses to allow one layer down.
    """
    ctx = _StubCtx({"bgp": _StubIndex(str(tmp_path))}, root=str(tmp_path))
    tool_fn = _register_and_capture(ctx)

    result = await tool_fn(
        mode="record", rendering="Asserts something.", model="claude-opus-5"
    )

    assert result["success"] is False
    assert "formula_text" in result["message"]
    assert load_readbacks(str(tmp_path)) == {}


@pytest.mark.mcp
async def test_report_does_not_require_formula_text(tmp_path):
    """The report mode derives no witness hash, so the guard exempts it."""
    ctx = _StubCtx({"bgp": _StubIndex(str(tmp_path))}, root=str(tmp_path))
    tool_fn = _register_and_capture(ctx)

    result = await tool_fn(mode="report")

    assert result["pairs"] == []
    assert result["judged"] == 0


@pytest.mark.mcp
async def test_prepare_refuses_a_negative_line(tmp_path):
    """The -1 default is a sentinel, not a line; it must not reach masking."""
    ctx = _StubCtx({"bgp": _StubIndex(str(tmp_path))}, root=str(tmp_path))
    tool_fn = _register_and_capture(ctx)

    result = await tool_fn(
        mode="prepare", relative_path="bgp.ivy", formula_text="h = 0"
    )

    assert result["success"] is False
    assert "line" in result["message"]


@pytest.mark.mcp
async def test_prepare_takes_the_line_one_based(tmp_path):
    """SOURCE has five lines; line 5, its last, is in range when 1-based.

    Masking renders the same witness for every in-range line of this file, so
    the end of the file is where the base shows: read 0-based, 5 is past the
    end and the witness comes back empty.
    """
    assert len(SOURCE.splitlines()) == 5
    (tmp_path / "bgp.ivy").write_text(SOURCE)
    ctx = _StubCtx({"bgp": _StubIndex(str(tmp_path))}, root=str(tmp_path))
    tool_fn = _register_and_capture(ctx)

    result = await tool_fn(
        mode="prepare",
        relative_path="bgp.ivy",
        line=5,
        formula_text="h = 0 | h >= 3",
    )

    assert "h = 0 | h >= 3" in result["blind_input"]


@pytest.mark.mcp
async def test_prepare_refuses_line_zero_as_not_a_one_based_line(tmp_path):
    (tmp_path / "bgp.ivy").write_text(SOURCE)
    ctx = _StubCtx({"bgp": _StubIndex(str(tmp_path))}, root=str(tmp_path))
    tool_fn = _register_and_capture(ctx)

    result = await tool_fn(
        mode="prepare", relative_path="bgp.ivy", line=0, formula_text="h = 0"
    )

    assert result["success"] is False
    assert "1-based line >= 1" in result["message"]


@pytest.mark.mcp
async def test_a_recorded_rendering_comes_back_as_a_pair_through_the_tool(tmp_path):
    """The success path both invariants live on, driven through ``tool_fn``.

    Every other tool-level test asserts a *rejection*. Without this one,
    deleting ``req_ids=req_ids`` from the record branch -- reinstating the
    brief's worst defect, a report that returns no pairs forever -- leaves
    the suite green. Hashing ``rendering`` instead of ``formula_text`` would
    also pass unnoticed.
    """
    protocol_dir = tmp_path / "protocol-testing" / "bgp"
    index_dir = protocol_dir / ".ivy-index"
    protocol_dir.mkdir(parents=True)
    (protocol_dir / "bgp_requirements.yaml").write_text(MANIFEST)

    ctx = _StubCtx({"bgp": _StubIndex(str(index_dir))}, root=str(tmp_path))
    tool_fn = _register_and_capture(ctx)

    recorded = await tool_fn(
        mode="record",
        formula_text="h = 0 | h >= 3",
        kind="require",
        rendering="Asserts h is zero or at least three.",
        model="claude-opus-5",
        req_ids=["rfc4271:4.2.2"],
    )
    assert recorded["recorded"] == witness_hash("h = 0 | h >= 3", "require")
    assert recorded["total"] == 1

    reported = await tool_fn(mode="report")

    assert reported["unpaired"] == []
    assert len(reported["pairs"]) == 1
    pair = reported["pairs"][0]
    assert pair["req_id"] == "rfc4271:4.2.2"
    assert pair["rfc_text"].startswith("Hold Time MUST be zero")
    assert pair["rendering"].startswith("Asserts h is zero")
    assert reported["judged"] == 1


@pytest.mark.mcp
async def test_a_prepare_result_carries_no_file_path(tmp_path):
    """The auditor's blindness rests on the dispatch carrying no path.

    The auditor holds a ``Read`` grant, so any path in this payload lets it
    open the unmasked source and recover the RFC tag masking removed. The
    guarantee spans two modules -- this tool's return *and* whatever
    ``safe_tool`` injects from ``ctx.build_context_metadata()`` -- so assert
    on the whole serialized result, not just the keys this module sets.
    """
    source_path = tmp_path / "bgp.ivy"
    source_path.write_text(SOURCE)

    ctx = _StubCtx({"bgp": _StubIndex(str(tmp_path))}, root=str(tmp_path))
    tool_fn = _register_and_capture(ctx)

    result = await tool_fn(
        mode="prepare",
        relative_path="bgp.ivy",
        line=4,
        formula_text="h = 0 | h >= 3",
        kind="require",
    )

    assert result["blind_input"], "guard against a vacuously path-free empty result"
    serialized = json.dumps(result)
    assert str(tmp_path) not in serialized
    assert "bgp.ivy" not in serialized
    assert os.sep not in serialized
    assert "rfc4271" not in serialized


class _StubCtxWithBuildingModel(_StubCtx):
    """A ctx whose semantic model is mid-build."""

    def get_model_status(self):
        return {"state": "building"}


@pytest.mark.mcp
async def test_readback_runs_while_the_semantic_model_is_building(tmp_path):
    """ivy_readback answers mid-build.

    It reads source, requirement manifests and readbacks.json, never the
    semantic model, so a model build in progress does not stop it.
    """
    protocol_dir = tmp_path / "protocol-testing" / "bgp"
    index_dir = protocol_dir / ".ivy-index"
    protocol_dir.mkdir(parents=True)
    (protocol_dir / "bgp_requirements.yaml").write_text(MANIFEST)

    ctx = _StubCtxWithBuildingModel(
        {"bgp": _StubIndex(str(index_dir))}, root=str(tmp_path)
    )
    tool_fn = _register_and_capture(ctx)

    result = await tool_fn(mode="report")

    assert "pairs" in result, f"tool refused to run while model built: {result}"
    assert result["judged"] == 0


@pytest.mark.mcp
async def test_every_mode_stamps_its_dispatch_key(tmp_path):
    """The formatter registry routes on result["mode"]; an unstamped branch loses it."""
    protocol_dir = tmp_path / "protocol-testing" / "bgp"
    index_dir = protocol_dir / ".ivy-index"
    protocol_dir.mkdir(parents=True)
    (protocol_dir / "bgp_requirements.yaml").write_text(MANIFEST)
    (tmp_path / "bgp.ivy").write_text(SOURCE)

    ctx = _StubCtx({"bgp": _StubIndex(str(index_dir))}, root=str(tmp_path))
    tool_fn = _register_and_capture(ctx)

    prepared = await tool_fn(
        mode="prepare", relative_path="bgp.ivy", line=4, formula_text="h = 0 | h >= 3"
    )
    recorded = await tool_fn(
        mode="record", formula_text="h = 0 | h >= 3", rendering="Asserts.", model="m"
    )
    reported = await tool_fn(mode="report")
    rejected = await tool_fn(mode="record", formula_text="", rendering="Asserts.")

    assert prepared["mode"] == "prepare"
    assert recorded["mode"] == "record"
    assert reported["mode"] == "report"
    # Error branches are stamped too -- they route through the same formatter.
    assert rejected["mode"] == "record"


# ---------------------------------------------------------------------------
# A tool context that holds no stored-index context says why it consulted none
# ---------------------------------------------------------------------------

SIDECAR_TEXT = (
    "This Language Server's tools do not read its stored indexes, so no "
    "read-back index can be consulted on this route."
)
NOT_STARTED_TEXT = (
    "No stored-index load was started for this server's tools, so no read-back "
    "index can be consulted."
)


def _failed_load_text(error):
    return (
        f"This server's stored-index load failed ({error}), so no read-back index "
        "can be consulted. Restart the MCP server to load the stored indexes again."
    )


def _sidecar_context_before_the_handshake(root):
    """A Language Server's sidecar context, built when the server builds it.

    The server starts its sidecar before the LSP handshake gives it an indexer
    or a workspace context, so the context sees no root, loads no stored index
    and holds ``workspace_context`` None for the server's whole life; the
    indexer arrives later, and the sidecar takes its root from the launcher.
    A context built with the indexer's root already set loads an empty
    workspace context instead, which is the loaded-context case, not this one.
    """
    server = MagicMock()
    server._indexer = None
    server._workspace_context = None
    ctx = ToolContext.from_lsp_server(server)
    server._indexer = SimpleNamespace(_workspace_root=str(root), resolver=None)
    ctx.root = str(root)
    assert ctx.workspace_context is None
    assert ctx._lsp_server_ref is server
    return ctx


def _failed_load_app(root):
    """An MCP process whose stored-index load failed: no context, the error kept."""
    from ivy_lsp.mcp.startup import start_mcp

    with patch.object(WorkspaceContext, "load", side_effect=RuntimeError("boom")):
        return start_mcp(workspace_root=str(root), _return_app=True)


async def _readback(app, **args):
    return json.loads(extract_text(await app.call_tool("ivy_readback", args)))


def _assert_no_stored_index(data, text):
    assert data["success"] is False
    assert data["message"] == text
    outcome = data.get("outcome") or {}
    assert (outcome.get("status"), outcome.get("reason")) == (
        "ERROR",
        "no_stored_index",
    )
    assert outcome["detail"] == text
    assert outcome["partial"] is False
    # ivy_index reloads only a context that exists, so it would change nothing.
    assert "ivy_index" not in json.dumps(data)


_RECORD = {"formula_text": "h = 0", "rendering": "Asserts h is zero.", "model": "m"}


@pytest.mark.mcp
@pytest.mark.parametrize("mode", ["record", "report"])
@pytest.mark.parametrize("protocol", [None, "bgp"], ids=["inferred", "named"])
async def test_a_sidecar_refuses_with_no_stored_index_whatever_protocol_says(
    tmp_path, mode, protocol
):
    """A sidecar's tools never read the stored indexes its server loaded.

    The refusal says so before any protocol is resolved: with none named it
    used to answer "No protocol resolved", and with one named "run ivy_index
    first", which on this route reloads nothing.
    """
    app = create_mcp_app(_sidecar_context_before_the_handshake(tmp_path))
    args = {"mode": mode, **_RECORD}
    if protocol is not None:
        args["protocol"] = protocol

    _assert_no_stored_index(await _readback(app, **args), SIDECAR_TEXT)


@pytest.mark.mcp
@pytest.mark.parametrize("mode", ["record", "report"])
async def test_an_mcp_process_whose_load_failed_names_the_error_and_the_restart(
    tmp_path, mode
):
    app = _failed_load_app(tmp_path)

    data = await _readback(app, mode=mode, protocol="bgp", **_RECORD)

    _assert_no_stored_index(data, _failed_load_text("RuntimeError: boom"))


@pytest.mark.mcp
def test_a_failed_load_known_only_to_its_record_names_that_records_error():
    """A pre-warm thread that stops mid-load leaves its error on the record alone."""
    error = "the pre-warm thread stopped before the stored-index load ended"
    ctx = SimpleNamespace(
        workspace_context=None,
        workspace_context_error=None,
        get_stored_index_load=lambda: {"state": "failed", "error": error},
    )

    result = _resolve_index_dir(ctx, "bgp")

    assert result["message"] == _failed_load_text(error)
    assert result["outcome"]["reason"] == "no_stored_index"


@pytest.mark.mcp
async def test_a_context_no_load_was_asked_for_says_so(tmp_path):
    app = create_mcp_app(ToolContext(root=str(tmp_path)))

    data = await _readback(app, mode="report", protocol="bgp")

    _assert_no_stored_index(data, NOT_STARTED_TEXT)


@pytest.mark.mcp
async def test_a_loaded_context_lacking_the_protocol_keeps_its_advice(tmp_path):
    """There ivy_index rebuilds the protocol's stored index and the context reloads."""
    app = get_mcp_app(workspace_root=str(tmp_path))

    data = await _readback(app, mode="report", protocol="bgp")

    text = "No loaded index for protocol 'bgp'; run ivy_index first."
    outcome = data.get("outcome") or {}
    assert data["message"] == text
    assert (outcome.get("status"), outcome.get("reason")) == (
        "ERROR",
        "no_stored_index",
    )
    assert outcome["detail"] == text


@pytest.mark.mcp
async def test_a_loaded_context_where_no_protocol_resolves_is_unchanged(tmp_path):
    """A loaded context holding no protocol is the argument error, not an absent one."""
    app = get_mcp_app(workspace_root=str(tmp_path))

    data = await _readback(app, mode="report")

    assert data["message"].startswith("No protocol resolved; pass protocol=")
    # The handler attaches no outcome of its own; the server's default types it.
    assert "outcome" not in data
    assert default_outcome("ivy_readback", data)["reason"] == "internal_error"
