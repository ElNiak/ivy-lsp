"""Tests for semantic diagnostics (Task 11)."""

import os
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

from ivy_lsp.core.adapters.null_adapter import (
    NullAstEnrichmentAdapter,
    NullCompilerAdapter,
)
from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.nodes import RfcAnnotation, RfcRequirement, SymbolNode
from ivy_lsp.infra.config import reset_config
from ivy_lsp.lsp.diagnostics.compute import compute_semantic_diagnostics
from ivy_lsp.mcp.context import ToolContext
from tests.helpers.null_parser import NullParserAdapter


class TestComputeSemanticDiagnostics:
    def test_returns_empty_when_no_model(self):
        diags = compute_semantic_diagnostics(None, "test.ivy", "")
        assert diags == []

    def test_returns_empty_when_no_rfc_data(self):
        model = SemanticModel()
        diags = compute_semantic_diagnostics(model, "test.ivy", "action foo = {}")
        assert diags == []

    def test_orphaned_rfc_tag(self):
        model = SemanticModel()
        # Add an annotation with a tag that has no matching requirement
        ann = RfcAnnotation(
            id="/tmp/test.ivy:5:0",
            file="/tmp/test.ivy",
            line=5,
            tags=["rfc9000:99.99"],
        )
        model.add_node(ann)
        # Add one requirement, but NOT rfc9000:99.99
        req = RfcRequirement(
            id="rfc9000:4.1",
            rfc="RFC9000",
            section="4.1",
            text="senders MUST NOT...",
            level="MUST",
        )
        model.add_node(req)

        source = "#lang ivy1.7\n\n\n\n\nrequire x > 0;  # [rfc9000:99.99]\n"
        diags = compute_semantic_diagnostics(model, "/tmp/test.ivy", source)
        orphan_diags = [d for d in diags if "Orphaned RFC tag" in d.message]
        assert len(orphan_diags) == 1
        assert "rfc9000:99.99" in orphan_diags[0].message

    def test_no_orphan_when_tag_matches(self):
        model = SemanticModel()
        ann = RfcAnnotation(
            id="/tmp/test.ivy:5:0",
            file="/tmp/test.ivy",
            line=5,
            tags=["rfc9000:4.1"],
        )
        model.add_node(ann)
        req = RfcRequirement(
            id="rfc9000:4.1",
            rfc="RFC9000",
            section="4.1",
            text="senders MUST NOT...",
            level="MUST",
        )
        model.add_node(req)

        source = "#lang ivy1.7\n\n\n\n\nrequire x > 0;  # [rfc9000:4.1]\n"
        diags = compute_semantic_diagnostics(model, "/tmp/test.ivy", source)
        orphan_diags = [d for d in diags if "Orphaned RFC tag" in d.message]
        assert len(orphan_diags) == 0

    def test_no_orphan_when_a_section_tag_reaches_named_entries(self):
        """A section tag resolves, coarsely, to its section's named entries."""
        model = SemanticModel()
        ann = RfcAnnotation(
            id="/tmp/test.ivy:5:0",
            file="/tmp/test.ivy",
            line=5,
            tags=["rfc9000:4.6"],
        )
        model.add_node(ann)
        req = RfcRequirement(
            id="rfc9000:4.6:stream_limit",
            rfc="RFC9000",
            section="4.6",
            text="Endpoints MUST NOT exceed the limit set by their peer.",
            level="MUST",
        )
        model.add_node(req)

        source = "#lang ivy1.7\n\n\n\n\nrequire x > 0;  # [rfc9000:4.6]\n"
        diags = compute_semantic_diagnostics(model, "/tmp/test.ivy", source)
        orphan_diags = [d for d in diags if "Orphaned RFC tag" in d.message]
        assert len(orphan_diags) == 0

    def test_an_untagged_assertion_draws_no_hint(self):
        """An assertion that only relates to a requirement carries no RFC tag.

        So a require without one is not a defect to point at. The orphaned
        RFC tag on the next line shows the semantic checks ran on this source.
        """
        model = SemanticModel()
        model.add_node(
            RfcRequirement(
                id="rfc9000:4.1",
                rfc="RFC9000",
                section="4.1",
                text="senders MUST NOT...",
                level="MUST",
            )
        )
        model.add_node(
            RfcAnnotation(
                id="/tmp/test.ivy:3:0",
                file="/tmp/test.ivy",
                line=3,
                tags=["rfc9000:99.99"],
            )
        )
        source = (
            "#lang ivy1.7\n"
            "before send_pkt {\n"
            "    require x > 0;\n"
            "    require y > 0;  # [rfc9000:99.99]\n"
            "}\n"
        )
        diags = compute_semantic_diagnostics(model, "/tmp/test.ivy", source)
        assert [d.code for d in diags] == ["ivy.rfc.orphanedTag"]


def test_orphaned_rfc_tag_has_code():
    model = SemanticModel()
    ann = RfcAnnotation(
        id="/tmp/test.ivy:5:0",
        file="/tmp/test.ivy",
        line=5,
        tags=["rfc9000:99.99"],
    )
    model.add_node(ann)
    req = RfcRequirement(
        id="rfc9000:4.1",
        rfc="RFC9000",
        section="4.1",
        text="senders MUST NOT...",
        level="MUST",
    )
    model.add_node(req)
    source = "#lang ivy1.7\n\n\n\n\nrequire x > 0;  # [rfc9000:99.99]\n"
    diags = compute_semantic_diagnostics(model, "/tmp/test.ivy", source)
    orphan_diags = [d for d in diags if "Orphaned RFC tag" in d.message]
    assert len(orphan_diags) == 1
    assert orphan_diags[0].code == "ivy.rfc.orphanedTag"


def test_repeated_and_integer_ended_rfc_tags_draw_no_duplicate_or_gap():
    """A repeated RFC tag is legitimate, and RFC tags are not a numbered sequence.

    Two assertions may check one requirement, so ``rfc4271:5`` twice is not a
    defect; and the sections a file cites need not be dense, so ``rfc4271:3``
    missing among ``1, 2, 4, 5, 6`` is not a gap. The orphaned RFC tag on the
    last line shows the semantic checks ran on this source.
    """
    model = SemanticModel()
    for section in ("1", "2", "4", "5", "6"):
        model.add_node(
            RfcRequirement(
                id=f"rfc4271:{section}",
                rfc="RFC4271",
                section=section,
                text="...",
                level="MUST",
            )
        )
    tags = ["rfc4271:5", "rfc4271:5", "rfc4271:1", "rfc4271:2", "rfc4271:4"]
    tags += ["rfc4271:6", "rfc9000:99.99"]
    for line, tag in enumerate(tags, start=1):
        model.add_node(
            RfcAnnotation(
                id=f"/tmp/test.ivy:{line}:0",
                file="/tmp/test.ivy",
                line=line,
                tags=[tag],
            )
        )
    source = "#lang ivy1.7\n" + "".join(f"require x > 0;  # [{t}]\n" for t in tags)
    diags = compute_semantic_diagnostics(model, "/tmp/test.ivy", source)
    assert [d.code for d in diags] == ["ivy.rfc.orphanedTag"]
    assert "rfc9000:99.99" in diags[0].message


class _ReadyModelContext:
    """The members ``ivy_diagnostics`` reads for its semantic layer, model ready.

    It models the stdio MCP process, whose model is built whole: its discovery
    is the process's walk, and its analysis record is ``ToolContext``'s default,
    which answers every file analysed.
    """

    def __init__(self, root, model):
        self.root = root
        self._model = model

    def validate_path(self, relative_path):
        return os.path.join(self.root, relative_path)

    def find_ivy_files(self, root):
        from ivy_lsp.infra.utils.ivy_output import find_ivy_files

        return find_ivy_files(root)

    def read_analysis_record(self, files, tier):
        return ToolContext(root=self.root).read_analysis_record(files, tier)

    def make_resolve_callback(self):
        return None

    def get_model_status(self):
        return {"state": "ready"}

    async def get_model(self):
        return self._model


async def test_the_mcp_semantic_layer_draws_no_hint_for_an_untagged_assertion(
    tmp_path,
):
    """``ivy_diagnostics`` has its own copy of the semantic checks.

    It too reports no RFC tag an assertion lacks; the orphaned RFC tag on the
    next line shows its semantic layer ran.
    """
    from ivy_lsp.mcp.tools.diagnostics_tool import register_diagnostic_tools

    ivy_file = tmp_path / "x.ivy"
    ivy_file.write_text(
        "#lang ivy1.7\n"
        "before send_pkt {\n"
        "    require x > 0;\n"
        "    require y > 0;  # [rfc9000:99.99]\n"
        "}\n"
    )
    model = SemanticModel()
    model.add_node(
        RfcRequirement(
            id="rfc9000:4.1",
            rfc="RFC9000",
            section="4.1",
            text="senders MUST NOT...",
            level="MUST",
        )
    )
    model.add_node(
        RfcAnnotation(
            id=f"{ivy_file}:3:0",
            file=str(ivy_file),
            line=3,
            tags=["rfc9000:99.99"],
        )
    )
    tools = {}
    mcp = MagicMock()

    def capture_tool():
        def decorator(fn):
            tools[fn.__name__] = fn
            return fn

        return decorator

    mcp.tool = capture_tool
    register_diagnostic_tools(mcp, _ReadyModelContext(str(tmp_path), model), dict)

    result = await tools["ivy_diagnostics"].__wrapped__(
        relative_path="x.ivy", mode="full", layers=["semantic"]
    )

    assert result["layer_errors"] == []
    assert [d["code"] for d in result["diagnostics"]] == ["ivy.rfc.orphanedTag"]


# ---------------------------------------------------------------------------
# The MCP semantic layer checks a file's RFC tags only once it is analysed
# ---------------------------------------------------------------------------

_TAGGED_SOURCE = (
    "#lang ivy1.7\n"
    "before send_pkt {\n"
    "    require y > 0;  # [rfc9000:99.99]\n"
    "}\n"
)


def _model_with_an_orphaned_tag(path) -> SemanticModel:
    """A model whose rows for *path* hold one RFC tag no requirement matches."""
    model = SemanticModel()
    model.add_node(
        RfcRequirement(
            id="rfc9000:4.1",
            rfc="RFC9000",
            section="4.1",
            text="senders MUST NOT...",
            level="MUST",
        )
    )
    model.add_node(
        RfcAnnotation(id=f"{path}:2:0", file=str(path), line=2, tags=["rfc9000:99.99"])
    )
    return model


def _language_server_context(root, model):
    """A Language Server's sidecar context over *root*, its model ready.

    The server's analysis pipeline starts with nothing on record and its
    resolver discovers the ``.ivy`` files under *root*.

    Returns:
        ``(ctx, pipeline)``.
    """
    ctx, pipeline, _server = _language_server(root, model)
    return ctx, pipeline


def _language_server(root, model):
    """:func:`_language_server_context`, with the stand-in server it reads.

    Returns:
        ``(ctx, pipeline, server)``.
    """
    pipeline = AnalysisPipeline(
        model=SemanticModel(),
        parser_adapter=NullParserAdapter(),
        enrichment_adapter=NullAstEnrichmentAdapter(),
        compiler_adapter=NullCompilerAdapter(),
    )
    server = MagicMock()
    server._indexer = SimpleNamespace(
        resolver=IncludeResolver(str(root)),
        _workspace_root=str(root),
        get_deep_index_progress=lambda: {
            "running": False,
            "total_test_files": 0,
            "completed_test_files": 0,
            "current_file": None,
            "started_at": 1.0,
            "file_status_count": 0,
            "file_statuses": {},
        },
    )
    server._semantic_model = model
    server._workspace_context = None
    server.analysis_pipeline = pipeline
    return ToolContext.from_lsp_server(server), pipeline, server


async def _semantic_layer(ctx, relative_path) -> dict:
    """Run ``ivy_diagnostics``' semantic layer alone on *relative_path*."""
    from ivy_lsp.mcp.tools.diagnostics_tool import register_diagnostic_tools

    tools = {}
    mcp = MagicMock()

    def capture_tool():
        def decorator(fn):
            tools[fn.__name__] = fn
            return fn

        return decorator

    mcp.tool = capture_tool
    register_diagnostic_tools(mcp, ctx, dict)
    return await tools["ivy_diagnostics"].__wrapped__(
        relative_path=relative_path, mode="full", layers=["semantic"]
    )


async def test_an_unanalysed_workspace_file_is_named_and_its_tags_go_unchecked(
    tmp_path,
):
    """A file the server has not analysed has empty rows: no tag scan reads them."""
    ivy_file = tmp_path / "x.ivy"
    ivy_file.write_text(_TAGGED_SOURCE)
    ctx, _pipeline = _language_server_context(
        tmp_path, _model_with_an_orphaned_tag(ivy_file)
    )

    result = await _semantic_layer(ctx, "x.ivy")

    assert result["layer_errors"] == [
        {
            "layer": "semantic",
            "error": (
                "x.ivy is not analysed yet, so its RFC tags were not checked; "
                "retry once the server has analysed it (when the file is "
                "opened, in its background analysis, or at its next start)"
            ),
        }
    ]
    assert result["diagnostics"] == []


# Where no analysis pass will reach the file, the error says why and promises
# only what will work.


async def _semantic_error(server_setup, tmp_path, content=None) -> str:
    """The semantic layer's one error for ``x.ivy``, after *server_setup*.

    *server_setup* gets ``(ctx, pipeline, server, path)``; *content* replaces
    the tagged source on disk when given.
    """
    ivy_file = tmp_path / "x.ivy"
    ivy_file.write_text(_TAGGED_SOURCE)
    ctx, pipeline, server = _language_server(
        tmp_path, _model_with_an_orphaned_tag(ivy_file)
    )
    if content is not None:
        ivy_file.write_bytes(content)
    server_setup(ctx, pipeline, server, str(ivy_file))

    result = await _semantic_layer(ctx, "x.ivy")

    (error,) = result["layer_errors"]
    assert error["layer"] == "semantic"
    assert result["diagnostics"] == []
    return error["error"]


def _in_a_workspace(group, covered=()):
    """Start the server with workspace *group* active, its passes covering *covered*."""

    def setup(ctx, _pipeline, server, _path):
        server._indexer.covered_files = lambda: list(covered)
        server._workspace_context = SimpleNamespace(
            active_workspace=SimpleNamespace(active_group=group)
        )
        ctx.discovery_filtered_to_active = lambda: True

    return setup


async def test_a_file_with_the_analysis_pass_turned_off_is_named_so(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("IVY_LSP_BULK_ANALYSIS", "0")
    reset_config()
    try:
        error = await _semantic_error(_in_a_workspace("quic"), tmp_path)
    finally:
        monkeypatch.undo()
        reset_config()

    assert error == (
        "x.ivy is not analysed, and this server's analysis pass is turned off "
        "(IVY_LSP_BULK_ANALYSIS=0), so its RFC tags were not checked; the server "
        "analyses it when it is opened"
    )


async def test_a_file_outside_the_active_workspace_is_named_so(tmp_path):
    error = await _semantic_error(_in_a_workspace("bgp"), tmp_path)

    assert error == (
        "x.ivy lies outside the active workspace 'bgp', which no analysis pass "
        "covers, so its RFC tags were not checked; the server analyses it when "
        "it is opened, or at a start with a workspace that covers it"
    )


async def test_a_workspace_with_no_group_name_is_the_active_workspace(tmp_path):
    error = await _semantic_error(_in_a_workspace(None), tmp_path)

    assert error.startswith(
        "x.ivy lies outside the active workspace, which no analysis pass covers,"
    )


async def test_a_file_the_latest_bulk_pass_failed_is_named_with_its_cause(tmp_path):
    def run_the_pass(_ctx, pipeline, _server, path):
        pipeline.run_bulk_t1_t2([path])

    error = await _semantic_error(run_the_pass, tmp_path, content=b"\xff\xfe\x00bad")

    assert error == (
        "x.ivy failed its analysis (unreadable), so its RFC tags were not "
        "checked; the next start fails the same way unless the file changes"
    )


async def test_an_analysed_workspace_file_has_its_tags_checked(tmp_path):
    ivy_file = tmp_path / "x.ivy"
    ivy_file.write_text(_TAGGED_SOURCE)
    ctx, pipeline = _language_server_context(
        tmp_path, _model_with_an_orphaned_tag(ivy_file)
    )
    pipeline.run_tier1(_TAGGED_SOURCE, str(ivy_file))

    result = await _semantic_layer(ctx, "x.ivy")

    assert result["layer_errors"] == []
    assert [d["code"] for d in result["diagnostics"]] == ["ivy.rfc.orphanedTag"]


async def test_the_mcp_process_context_has_every_file_checked(tmp_path):
    """The stdio MCP process builds its model whole, so no file waits on it."""
    from ivy_lsp.infra.utils.ivy_output import find_ivy_files

    ivy_file = tmp_path / "x.ivy"
    ivy_file.write_text(_TAGGED_SOURCE)
    model = _model_with_an_orphaned_tag(ivy_file)
    ctx = ToolContext(root=str(tmp_path), staging_dir=None)
    walks = []

    def _find(root):
        walks.append(root)
        return find_ivy_files(root)

    ctx.find_ivy_files = _find
    ctx.get_model_status = lambda: {"state": "ready"}

    async def _get_model():
        return model

    ctx.get_model = _get_model

    result = await _semantic_layer(ctx, "x.ivy")

    assert result["layer_errors"] == []
    assert [d["code"] for d in result["diagnostics"]] == ["ivy.rfc.orphanedTag"]
    assert walks == [], "a record naming nothing unanalysed needs no walk"


async def test_a_file_outside_the_workspace_draws_no_analysis_error(tmp_path):
    """Only workspace files are analysed, so only they can be waiting on it."""
    ivy_file = tmp_path / "build" / "x.ivy"
    ivy_file.parent.mkdir()
    ivy_file.write_text(_TAGGED_SOURCE)
    ctx, _pipeline = _language_server_context(
        tmp_path, _model_with_an_orphaned_tag(ivy_file)
    )

    result = await _semantic_layer(ctx, "build/x.ivy")

    assert result["layer_errors"] == []
    assert [d["code"] for d in result["diagnostics"]] == ["ivy.rfc.orphanedTag"]


async def test_a_file_outside_the_workspace_with_no_rows_says_why_it_went_unchecked(
    tmp_path,
):
    """No pass analyses it and no open has: a tag check would pass on nothing."""
    ivy_file = tmp_path / "build" / "x.ivy"
    ivy_file.parent.mkdir()
    ivy_file.write_text(_TAGGED_SOURCE)
    ctx, _pipeline = _language_server_context(
        tmp_path, _model_with_an_orphaned_tag(tmp_path / "elsewhere.ivy")
    )

    result = await _semantic_layer(ctx, "build/x.ivy")

    assert result["layer_errors"] == [
        {
            "layer": "semantic",
            "error": (
                "build/x.ivy is no workspace file (it lies under the excluded "
                "path build), so no analysis pass covers it and its RFC tags "
                "were not checked; a Language Server analyses it when it is "
                "opened"
            ),
        }
    ]
    assert result["diagnostics"] == []


def test_shadow_declaration_detected():
    model = SemanticModel()
    sym1 = SymbolNode(
        id="zero_rtt_allowed_base",
        name="zero_rtt_allowed",
        qualified_name="quic.zero_rtt_allowed",
        kind="relation",
        file="/test/quic_shim.ivy",
        line=42,
    )
    model.add_node(sym1)
    sym2 = SymbolNode(
        id="zero_rtt_allowed_mim",
        name="zero_rtt_allowed",
        qualified_name="quic.zero_rtt_allowed",
        kind="relation",
        file="/test/quic_shim_mim.ivy",
        line=15,
    )
    model.add_node(sym2)

    source = "#lang ivy1.7\ninclude quic_shim\nrelation zero_rtt_allowed\n"
    diags = compute_semantic_diagnostics(
        model,
        "/test/quic_shim_mim.ivy",
        source,
    )
    shadow = [d for d in diags if d.code == "ivy.include.shadowDeclaration"]
    assert len(shadow) >= 1
    assert "zero_rtt_allowed" in shadow[0].message
    assert "quic_shim.ivy" in shadow[0].message


def test_no_shadow_when_different_kind():
    model = SemanticModel()
    sym1 = SymbolNode(
        id="foo_action",
        name="foo",
        qualified_name="quic.foo",
        kind="action",
        file="/test/base.ivy",
        line=10,
    )
    model.add_node(sym1)
    sym2 = SymbolNode(
        id="foo_relation",
        name="foo",
        qualified_name="quic.foo",
        kind="relation",
        file="/test/ext.ivy",
        line=5,
    )
    model.add_node(sym2)

    source = "#lang ivy1.7\nrelation foo\n"
    diags = compute_semantic_diagnostics(model, "/test/ext.ivy", source)
    shadow = [d for d in diags if d.code == "ivy.include.shadowDeclaration"]
    assert len(shadow) == 0


class _SymbolWhoseFileReadCallsBack(SymbolNode):
    """A symbol whose first ``file`` read, once armed, calls ``on_read``."""

    armed = False
    fired = False
    on_read = None

    @property
    def file(self):
        if self.armed and not self.fired:
            self.fired = True
            self.on_read()
        return self.stored_file

    @file.setter
    def file(self, value):
        self.stored_file = value


def test_shadow_pass_survives_a_write_to_the_model_while_it_runs():
    """A write on another thread mid-pass, as the deep index makes, raises nothing."""
    model = SemanticModel()
    hook = _SymbolWhoseFileReadCallsBack(
        id="/ws/protocol-testing/bgp/bgp_utils/hook.ivy:1:hook_symbol",
        name="hook_symbol",
        qualified_name="hook_symbol",
        kind="action",
        file="/ws/protocol-testing/bgp/bgp_utils/hook.ivy",
        line=0,
    )
    model.add_node(hook)
    model.add_node(
        SymbolNode(
            id="/ws/protocol-testing/bgp/bgp_shims/bgp_shim.ivy:61:show_connected",
            name="show_connected",
            qualified_name="show_connected",
            kind="action",
            file="/ws/protocol-testing/bgp/bgp_shims/bgp_shim.ivy",
            line=60,
        )
    )
    model.add_node(
        SymbolNode(
            id="/ws/protocol-testing/bgp/bgp_utils/helpers.ivy:10:show_connected",
            name="show_connected",
            qualified_name="show_connected",
            kind="action",
            file="/ws/protocol-testing/bgp/bgp_utils/helpers.ivy",
            line=9,
        )
    )
    intruder = SymbolNode(
        id="/ws/protocol-testing/bgp/bgp_utils/late.ivy:1:intruder_symbol",
        name="intruder_symbol",
        qualified_name="intruder_symbol",
        kind="action",
        file="/ws/protocol-testing/bgp/bgp_utils/late.ivy",
        line=0,
    )
    # A new name grows the index; a write under an existing name would not.
    assert model.get_nodes_by_name("intruder_symbol") == []
    writers = []

    def write_on_another_thread():
        writer = threading.Thread(target=model.add_node, args=(intruder,))
        writers.append(writer)
        writer.start()
        writer.join(timeout=10)

    hook.on_read = write_on_another_thread
    hook.armed = True  # only now: add_node itself reads ``file``

    source = "#lang ivy1.7\n" + "\n" * 60 + "action show_connected\n"
    diags = compute_semantic_diagnostics(
        model, "/ws/protocol-testing/bgp/bgp_shims/bgp_shim.ivy", source
    )

    assert hook.fired
    assert len(writers) == 1 and not writers[0].is_alive()
    shadow = [d for d in diags if d.code == "ivy.include.shadowDeclaration"]
    assert [d.message for d in shadow] == [
        "'show_connected' shadows a declaration in 'helpers.ivy' (line 10)."
    ]
    assert model.get_nodes_by_name("intruder_symbol") == [intruder]


class TestComputeDiagnosticsIntegration:
    """Verify compute_diagnostics accepts semantic_model param."""

    def test_accepts_semantic_model_kwarg(self):
        from ivy_lsp.lsp.diagnostics.compute import compute_diagnostics

        # Should not raise even when semantic_model=None
        diags = compute_diagnostics(
            parser=None,
            source="#lang ivy1.7\n",
            filepath="/tmp/test.ivy",
            indexer=None,
            semantic_model=None,
        )
        assert isinstance(diags, list)
