"""Tests for the diagnostic registry, IvyDiagnostic, and severity modes."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest
from lsprotocol import types as lsp

from ivy_lsp.core.diagnostics import (
    DIAGNOSTIC_REGISTRY,
    IvyDiagnostic,
    RelatedLocation,
    get_active_mode,
)
from ivy_lsp.core.diagnostics.modes import BASIC_MODE, MODES, STANDARD_MODE, STRICT_MODE
from ivy_lsp.infra.config import DIAGNOSTIC_MODE_NAMES

# ---------------------------------------------------------------------------
# Registry tests
# ---------------------------------------------------------------------------


class TestDiagnosticRegistry:
    def test_registry_populated(self):
        assert len(DIAGNOSTIC_REGISTRY) >= 20

    def test_all_codes_have_dot_prefix(self):
        for code in DIAGNOSTIC_REGISTRY:
            assert code.startswith("ivy."), f"Code {code} doesn't start with ivy."

    def test_code_lookup(self):
        desc = DIAGNOSTIC_REGISTRY["ivy.syntax.missingLangHeader"]
        assert desc.code == "ivy.syntax.missingLangHeader"
        assert desc.has_quick_fix is True
        assert desc.default_severity == lsp.DiagnosticSeverity.Warning

    @pytest.mark.parametrize(
        "code", ["ivy.module.unresolvedInclude", "ivy.include.nearMiss"]
    )
    def test_an_include_that_nothing_answers_is_an_error_with_a_fix(self, code):
        """Ivy refuses the file, whether or not a like name exists."""
        desc = DIAGNOSTIC_REGISTRY[code]
        assert desc.default_severity == lsp.DiagnosticSeverity.Error
        assert desc.has_quick_fix is True

    def test_descriptor_is_frozen(self):
        desc = DIAGNOSTIC_REGISTRY["ivy.syntax.missingLangHeader"]
        with pytest.raises(AttributeError):
            desc.code = "changed"  # type: ignore[misc]

    def test_categories_present(self):
        categories = {code.rsplit(".", 1)[0] for code in DIAGNOSTIC_REGISTRY}
        expected = {
            "ivy.syntax",
            "ivy.naming",
            "ivy.type",
            "ivy.module",
            "ivy.action",
            "ivy.invariant",
            "ivy.rfc",
            "ivy.verify",
        }
        assert expected <= categories

    def test_each_descriptor_has_source(self):
        for code, desc in DIAGNOSTIC_REGISTRY.items():
            assert desc.source, f"{code} missing source"

    def test_each_descriptor_has_explanation(self):
        for code, desc in DIAGNOSTIC_REGISTRY.items():
            assert desc.explanation, f"{code} missing explanation"


# ---------------------------------------------------------------------------
# IvyDiagnostic tests
# ---------------------------------------------------------------------------


class TestIvyDiagnostic:
    def test_basic_to_lsp(self):
        diag = IvyDiagnostic(
            code="ivy.syntax.missingLangHeader",
            message="Missing '#lang ivy1.7' header",
            line=0,
            severity=lsp.DiagnosticSeverity.Warning,
            source="ivy-lint",
        )
        lsp_diag = diag.to_lsp()
        assert lsp_diag.code == "ivy.syntax.missingLangHeader"
        assert lsp_diag.message == "Missing '#lang ivy1.7' header"
        assert lsp_diag.severity == lsp.DiagnosticSeverity.Warning
        assert lsp_diag.source == "ivy-lint"
        assert lsp_diag.range.start.line == 0

    def test_to_lsp_with_related(self):
        diag = IvyDiagnostic(
            code="ivy.naming.duplicateDefinition",
            message="Duplicate 'foo'",
            line=5,
            severity=lsp.DiagnosticSeverity.Error,
            source="ivy",
            related=[
                RelatedLocation(
                    file="/tmp/a.ivy", line=10, message="First defined here"
                ),
                RelatedLocation(
                    file="/tmp/b.ivy", line=20, message="Also defined here"
                ),
            ],
        )
        lsp_diag = diag.to_lsp()
        assert lsp_diag.related_information is not None
        assert len(lsp_diag.related_information) == 2
        assert lsp_diag.related_information[0].message == "First defined here"

    def test_to_lsp_code_description(self):
        diag = IvyDiagnostic(
            code="ivy.syntax.missingLangHeader",
            message="test",
            line=0,
            source="ivy-lint",
        )
        lsp_diag = diag.to_lsp()
        assert lsp_diag.code_description is not None
        assert "ivy.syntax.missingLangHeader" in lsp_diag.code_description.href

    def test_to_mcp_dict(self):
        diag = IvyDiagnostic(
            code="ivy.syntax.missingLangHeader",
            message="Missing header",
            line=0,
            severity=lsp.DiagnosticSeverity.Warning,
            source="ivy-lint",
        )
        d = diag.to_mcp_dict()
        assert d["code"] == "ivy.syntax.missingLangHeader"
        assert d["line"] == 1  # 1-based
        assert d["severity"] == "warning"
        assert "explanation" in d

    def test_to_mcp_dict_with_related(self):
        diag = IvyDiagnostic(
            code="ivy.naming.duplicateDefinition",
            message="Dup",
            line=5,
            severity=lsp.DiagnosticSeverity.Error,
            source="ivy",
            related=[
                RelatedLocation(file="/tmp/a.ivy", line=10, message="here"),
            ],
        )
        d = diag.to_mcp_dict()
        assert "context" in d
        assert len(d["context"]) == 1
        assert d["context"][0]["line"] == 11  # 1-based

    def test_to_mcp_dict_with_suggested_fix(self):
        diag = IvyDiagnostic(
            code="ivy.action.noMonitor",
            message="No monitor",
            line=3,
            severity=lsp.DiagnosticSeverity.Hint,
            source="ivy-semantic",
            suggested_fix="Add an 'after' monitor block.",
        )
        d = diag.to_mcp_dict()
        assert d["suggested_fix"] == "Add an 'after' monitor block."

    def test_to_mcp_dict_quick_fix_flag(self):
        diag = IvyDiagnostic(
            code="ivy.action.noMonitor",
            message="No monitor",
            line=3,
            severity=lsp.DiagnosticSeverity.Hint,
            source="ivy-semantic",
        )
        d = diag.to_mcp_dict()
        assert d.get("has_quick_fix") is True

    def test_roundtrip_preserves_code(self):
        diag = IvyDiagnostic(
            code="ivy.module.unresolvedInclude",
            message="Unresolved include: foo",
            line=7,
            severity=lsp.DiagnosticSeverity.Warning,
            source="ivy-lint",
        )
        lsp_diag = diag.to_lsp()
        mcp_dict = diag.to_mcp_dict()
        assert lsp_diag.code == mcp_dict["code"]

    def test_diagnostic_tags_passthrough(self):
        diag = IvyDiagnostic(
            code="ivy.action.noMonitor",
            message="No monitor",
            line=3,
            severity=lsp.DiagnosticSeverity.Hint,
            source="ivy-semantic",
            tags=[lsp.DiagnosticTag.Unnecessary],
        )
        lsp_diag = diag.to_lsp()
        assert lsp_diag.tags == [lsp.DiagnosticTag.Unnecessary]


# ---------------------------------------------------------------------------
# RelatedLocation tests
# ---------------------------------------------------------------------------


class TestRelatedLocation:
    def test_to_lsp(self):
        rl = RelatedLocation(file="/tmp/a.ivy", line=10, message="defined here")
        lsp_ri = rl.to_lsp()
        assert lsp_ri.message == "defined here"
        assert lsp_ri.location.uri == "file:///tmp/a.ivy"
        assert lsp_ri.location.range.start.line == 10

    def test_file_uri_passthrough(self):
        rl = RelatedLocation(file="file:///already/uri", line=0, message="x")
        lsp_ri = rl.to_lsp()
        assert lsp_ri.location.uri == "file:///already/uri"


# ---------------------------------------------------------------------------
# Mode tests
# ---------------------------------------------------------------------------


_SEVERITY_NAMES = ("Error", "Warning", "Information", "Hint")


class TestDiagnosticModes:
    def test_basic_accepts_errors_only(self):
        assert BASIC_MODE.accepts(lsp.DiagnosticSeverity.Error)
        assert not BASIC_MODE.accepts(lsp.DiagnosticSeverity.Warning)
        assert not BASIC_MODE.accepts(lsp.DiagnosticSeverity.Information)
        assert not BASIC_MODE.accepts(lsp.DiagnosticSeverity.Hint)

    def test_standard_accepts_errors_warnings_info(self):
        assert STANDARD_MODE.accepts(lsp.DiagnosticSeverity.Error)
        assert STANDARD_MODE.accepts(lsp.DiagnosticSeverity.Warning)
        assert STANDARD_MODE.accepts(lsp.DiagnosticSeverity.Information)
        assert not STANDARD_MODE.accepts(lsp.DiagnosticSeverity.Hint)

    def test_strict_accepts_all(self):
        assert STRICT_MODE.accepts(lsp.DiagnosticSeverity.Error)
        assert STRICT_MODE.accepts(lsp.DiagnosticSeverity.Warning)
        assert STRICT_MODE.accepts(lsp.DiagnosticSeverity.Information)
        assert STRICT_MODE.accepts(lsp.DiagnosticSeverity.Hint)

    def test_get_active_mode_default(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("IVY_LSP_DIAGNOSTIC_MODE", None)
            mode = get_active_mode()
            assert mode.name == "strict"

    @pytest.mark.parametrize("text", ["basic", "Basic"])
    def test_get_active_mode_from_env(self, text):
        with patch.dict(os.environ, {"IVY_LSP_DIAGNOSTIC_MODE": text}):
            mode = get_active_mode()
            assert mode.name == "basic"

    def test_get_active_mode_invalid_falls_back(self):
        with patch.dict(os.environ, {"IVY_LSP_DIAGNOSTIC_MODE": "nonexistent"}):
            mode = get_active_mode()
            assert mode.name == "strict"

    def test_the_config_accepts_the_names_of_the_modes(self):
        assert set(DIAGNOSTIC_MODE_NAMES) == set(MODES)

    @pytest.mark.parametrize(
        ("mode", "messages"),
        [
            (BASIC_MODE, ["Error", "none"]),
            (STANDARD_MODE, ["Error", "Warning", "none", "Information"]),
            (STRICT_MODE, ["Hint", "Error", "Warning", "none", "Information"]),
        ],
        ids=lambda value: getattr(value, "name", ""),
    )
    def test_a_mode_shows_its_severities_and_a_diagnostic_with_none(
        self, mode, messages
    ):
        severities = {name: lsp.DiagnosticSeverity[name] for name in _SEVERITY_NAMES}
        given = [
            lsp.Diagnostic(
                range=lsp.Range(lsp.Position(0, 0), lsp.Position(0, 1)),
                message=name,
                severity=severities.get(name),
            )
            for name in ("Hint", "Error", "Warning", "none", "Information")
        ]
        before = list(given)
        assert [d.message for d in mode.shown(given)] == messages
        assert given == before


# ---------------------------------------------------------------------------
# Range geometry validation (Phase 1 review issue 10)
# ---------------------------------------------------------------------------


def test_post_init_rejects_inverted_end_line():
    """end_line < line is invalid LSP geometry; must raise ValueError."""
    with pytest.raises(ValueError, match="end_line.*must be >= line"):
        IvyDiagnostic(
            code="ivy.syntax.missingLangHeader",
            message="Missing #lang header",
            line=10,
            end_line=5,  # inverted
        )


def test_post_init_rejects_negative_character():
    """Character < 0 is invalid LSP geometry; must raise ValueError."""
    with pytest.raises(ValueError, match="character must be >= 0"):
        IvyDiagnostic(
            code="ivy.syntax.missingLangHeader",
            message="Missing #lang header",
            line=10,
            character=-1,
        )


def test_post_init_rejects_inverted_end_character_same_line():
    """end_character < character on the same line is invalid; must raise ValueError."""
    with pytest.raises(ValueError, match="end_character.*must be >= "):
        IvyDiagnostic(
            code="ivy.syntax.missingLangHeader",
            message="Missing #lang header",
            line=10,
            character=20,
            end_character=5,  # inverted on same line
        )


def test_post_init_allows_inverted_end_character_across_lines():
    """Across lines, end_character may legitimately precede character.

    A multi-line span is an example. Negative case for the same-line guard:
    across-lines inversions must NOT raise.
    """
    # Should succeed — no raise.
    d = IvyDiagnostic(
        code="ivy.syntax.missingLangHeader",
        message="Missing #lang header",
        line=10,
        end_line=15,
        character=20,
        end_character=5,  # legitimately less, but on a different line
    )
    assert d.end_line == 15
    assert d.end_character == 5
