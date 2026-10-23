"""Migration tests for compute_semantic_diagnostics.

Asserts the function returns List[IvyDiagnostic] with registry-validated
codes. RFC-tag and shadow-declaration paths covered.
"""

from types import SimpleNamespace

import pytest

from ivy_lsp.core.diagnostics.rich_diagnostic import IvyDiagnostic, RelatedLocation
from ivy_lsp.core.patterns import ASSERTION_RE
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.nodes import RfcAnnotation, RfcRequirement, SymbolNode
from ivy_lsp.lsp.diagnostics.compute import (
    compute_diagnostics,
    compute_semantic_diagnostics,
)

pytestmark = pytest.mark.unit


def _make_empty_model() -> SemanticModel:
    """Return a SemanticModel with no nodes."""
    return SemanticModel()


def _make_model_with_orphaned_tag() -> SemanticModel:
    """Return a model with an RFC annotation whose tag has no matching requirement."""
    model = SemanticModel()
    ann = RfcAnnotation(
        id="/tmp/x.ivy:2:0",
        file="/tmp/x.ivy",
        line=2,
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
    return model


def _make_model_with_shadow() -> tuple[SemanticModel, str]:
    """Return a model with a shadow declaration and the filepath being tested."""
    model = SemanticModel()
    sym1 = SymbolNode(
        id="foo_base",
        name="foo",
        qualified_name="quic.foo",
        kind="relation",
        file="/test/base.ivy",
        line=10,
    )
    model.add_node(sym1)
    sym2 = SymbolNode(
        id="foo_ext",
        name="foo",
        qualified_name="quic.foo",
        kind="relation",
        file="/test/ext.ivy",
        line=5,
    )
    model.add_node(sym2)
    return model, "/test/ext.ivy"


class TestReturnType:
    def test_returns_list_on_none_model(self):
        diags = compute_semantic_diagnostics(
            model=None,
            filepath="/tmp/x.ivy",
            source="#lang ivy1.7\n",
        )
        assert isinstance(diags, list)
        assert diags == []

    def test_returns_list_on_empty_model(self):
        model = _make_empty_model()
        diags = compute_semantic_diagnostics(
            model=model,
            filepath="/tmp/x.ivy",
            source="#lang ivy1.7\n",
        )
        assert isinstance(diags, list)

    def test_every_item_is_ivydiagnostic_empty(self):
        model = _make_empty_model()
        diags = compute_semantic_diagnostics(
            model=model,
            filepath="/tmp/x.ivy",
            source="#lang ivy1.7\n",
        )
        for d in diags:
            assert isinstance(
                d, IvyDiagnostic
            ), f"expected IvyDiagnostic, got {type(d).__name__}"

    def test_every_item_is_ivydiagnostic_with_orphaned_tag(self):
        model = _make_model_with_orphaned_tag()
        diags = compute_semantic_diagnostics(
            model=model,
            filepath="/tmp/x.ivy",
            source="#lang ivy1.7\n\n\nrequire x > 0;  # [rfc9000:99.99]\n",
        )
        assert len(diags) >= 1
        for d in diags:
            assert isinstance(
                d, IvyDiagnostic
            ), f"expected IvyDiagnostic, got {type(d).__name__}"

    def test_every_item_is_ivydiagnostic_with_shadow(self):
        model, filepath = _make_model_with_shadow()
        diags = compute_semantic_diagnostics(
            model=model,
            filepath=filepath,
            source="#lang ivy1.7\nrelation foo\n",
        )
        for d in diags:
            assert isinstance(
                d, IvyDiagnostic
            ), f"expected IvyDiagnostic, got {type(d).__name__}"


class TestEmittedCodes:
    """Verify each emit-site code is what we expect.

    Note: registry membership is enforced at IvyDiagnostic construction
    (via ``__post_init__``); a successfully-returned diagnostic with an
    unregistered code is impossible. These tests only assert that the
    emit sites use the *expected* canonical codes.
    """

    def test_orphaned_tag_emit_site_uses_canonical_code(self):
        model = _make_model_with_orphaned_tag()
        diags = compute_semantic_diagnostics(
            model=model,
            filepath="/tmp/x.ivy",
            source="#lang ivy1.7\n\n\nrequire x > 0;  # [rfc9000:99.99]\n",
        )
        codes = [d.code for d in diags]
        assert "ivy.rfc.orphanedTag" in codes

    def test_missing_bracket_tag_emit_site_uses_canonical_code(self):
        model = _make_empty_model()
        diags = compute_semantic_diagnostics(
            model=model,
            filepath="/tmp/x.ivy",
            source="#lang ivy1.7\nbefore foo {\n  require x > 0;\n}\n",
        )
        codes = [d.code for d in diags]
        assert "ivy.rfc.missingBracketTag" in codes

    def test_shadow_declaration_emit_site_uses_canonical_code(self):
        model, filepath = _make_model_with_shadow()
        diags = compute_semantic_diagnostics(
            model=model,
            filepath=filepath,
            source="#lang ivy1.7\nrelation foo\n",
        )
        codes = [d.code for d in diags]
        assert "ivy.include.shadowDeclaration" in codes


class TestShadowDeclarationRelatedInfo:
    def test_shadow_has_related_location(self):
        model, filepath = _make_model_with_shadow()
        diags = compute_semantic_diagnostics(
            model=model,
            filepath=filepath,
            source="#lang ivy1.7\nrelation foo\n",
        )
        shadows = [d for d in diags if d.code == "ivy.include.shadowDeclaration"]
        assert len(shadows) >= 1
        shadow = shadows[0]
        assert shadow.related, "shadow diagnostic must carry RelatedLocation"
        assert isinstance(shadow.related[0], RelatedLocation)

    def test_shadow_related_points_to_original_file(self):
        model, filepath = _make_model_with_shadow()
        diags = compute_semantic_diagnostics(
            model=model,
            filepath=filepath,
            source="#lang ivy1.7\nrelation foo\n",
        )
        shadows = [d for d in diags if d.code == "ivy.include.shadowDeclaration"]
        assert shadows
        rel = shadows[0].related[0]
        assert rel.file == "/test/base.ivy"
        assert "original declaration" in rel.message


class TestToLspConversion:
    def test_ivydiagnostic_converts_to_lsp(self):
        """to_lsp() must produce a valid lsp.Diagnostic without error."""
        from lsprotocol import types as lsp

        model = _make_model_with_orphaned_tag()
        diags = compute_semantic_diagnostics(
            model=model,
            filepath="/tmp/x.ivy",
            source="#lang ivy1.7\n\n\nrequire x > 0;  # [rfc9000:99.99]\n",
        )
        assert diags
        for d in diags:
            lsp_diag = d.to_lsp()
            assert isinstance(lsp_diag, lsp.Diagnostic)
            assert lsp_diag.code == d.code


class TestRangePrecision:
    """Phase 5 cluster 5.4: token-precise spans on semantic diagnostics."""

    def test_orphaned_tag_spans_bracket_tag(self):
        """Span the tag value inside the bracket block, not full line."""
        model = _make_model_with_orphaned_tag()
        # Fixture marks the annotation at line 2 (0-based). Provide a
        # source where line 2 holds the bracket block so the per-tag span
        # search succeeds.
        source = "#lang ivy1.7\n\nrequire x > 0;  # [rfc9000:99.99]\n"
        diags = compute_semantic_diagnostics(
            model=model,
            filepath="/tmp/x.ivy",
            source=source,
        )
        d = next(x for x in diags if x.code == "ivy.rfc.orphanedTag")
        assert d.line == 2
        line_text = source.splitlines()[2]
        bracket_open = line_text.index("[")
        assert d.character == bracket_open + 1
        assert d.end_character == d.character + len("rfc9000:99.99")

    def test_missing_bracket_tag_spans_assertion(self):
        """Span the assertion keyword + body, not full line."""
        model = _make_empty_model()
        # Line 2 = "  require x > 0;"; assertion starts at col 2 ("require").
        source = "#lang ivy1.7\nbefore foo {\n  require x > 0;\n}\n"
        diags = compute_semantic_diagnostics(
            model=model,
            filepath="/tmp/x.ivy",
            source=source,
        )
        d = next(x for x in diags if x.code == "ivy.rfc.missingBracketTag")
        assert d.line == 2
        line_text = source.splitlines()[2]
        # Span starts at the keyword (skipping leading whitespace).
        assert d.character == line_text.index("require")
        # Span ends at the `;`.
        assert d.end_character == line_text.index(";") + 1

    def test_assertion_match_stays_on_its_keyword_line(self):
        """A match takes in neither the blank line above nor the one below.

        A match that started on the blank line above its keyword, or ran past
        the `;` onto the blank line below, would place a diagnostic on a line
        the assertion is not on.
        """
        source = "before foo {\n\n    require x > 0;\n\n}\n"
        matches = list(ASSERTION_RE.finditer(source))
        assert len(matches) == 1
        m = matches[0]
        keyword_line = source[: m.start(1)].count("\n")
        assert keyword_line == 2
        assert source[: m.start()].count("\n") == keyword_line
        assert source[: m.end()].count("\n") == keyword_line
        assert source[m.end() - 1] == ";"

    def test_missing_bracket_tag_before_a_blank_line_ends_at_the_semicolon(self):
        """An assertion followed by a blank line keeps its span on its own line.

        The blank line starts at column 0, before the keyword's column, so a
        span ending there would end before it starts.
        """
        model = _make_empty_model()
        source = "#lang ivy1.7\nbefore foo {\n    require x > 0;\n\n}\n"
        diags = compute_semantic_diagnostics(
            model=model,
            filepath="/tmp/x.ivy",
            source=source,
        )
        hints = [x for x in diags if x.code == "ivy.rfc.missingBracketTag"]
        assert len(hints) == 1
        d = hints[0]
        line_text = source.splitlines()[2]
        assert d.line == 2
        assert d.end_line == 2
        assert d.character == line_text.index("require")
        assert d.end_character == line_text.index(";") + 1

    def test_tagged_assertion_before_a_blank_line_has_no_missing_tag_hint(self):
        """A tagged assertion gets no hint.

        It holds because the assertion pattern does not match a line whose `;`
        is followed by a comment, so the tag is never looked for.
        """
        model = _make_empty_model()
        source = (
            "#lang ivy1.7\nbefore foo {\n    require x > 0;  # [rfc9000:4.1]\n\n}\n"
        )
        diags = compute_semantic_diagnostics(
            model=model,
            filepath="/tmp/x.ivy",
            source=source,
        )
        assert not [x for x in diags if x.code == "ivy.rfc.missingBracketTag"]


class TestFileDiagnosticsWithAssertions:
    def test_assertion_before_a_blank_line_keeps_the_files_diagnostics(self):
        """A file whose assertion precedes a blank line keeps its diagnostics.

        Every hint stays on its own assertion's line.
        """
        source = (
            "#lang ivy1.7\n"
            "before foo {\n"
            "    require x > 0;\n"
            "\n"
            "}\n"
            "before bar {\n"
            "    require y > 0;\n"
            "}\n"
        )
        diags = compute_diagnostics(
            parser=None,
            source=source,
            filepath="/tmp/x.ivy",
            semantic_model=_make_empty_model(),
            parse_result=SimpleNamespace(success=True, errors=[]),
        )
        hints = [d for d in diags if d.code == "ivy.rfc.missingBracketTag"]
        assert [h.range.start.line for h in hints] == [2, 6]
        for h in hints:
            assert h.range.end.line == h.range.start.line
            assert h.range.end.character > h.range.start.character
