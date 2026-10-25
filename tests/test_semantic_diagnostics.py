"""Tests for semantic diagnostics (Task 11)."""

import os
from unittest.mock import MagicMock

from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.nodes import RfcAnnotation, RfcRequirement, SymbolNode
from ivy_lsp.lsp.diagnostics.compute import compute_semantic_diagnostics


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
    """The members ``ivy_diagnostics`` reads for its semantic layer, model ready."""

    def __init__(self, root, model):
        self.root = root
        self._model = model

    def validate_path(self, relative_path):
        return os.path.join(self.root, relative_path)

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
