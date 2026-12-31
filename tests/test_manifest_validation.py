"""Tests for manifest validation (Step 1.5)."""

import pytest

from ivy_lsp.core.semantic.rfc_annotations import (
    load_requirement_manifest,
    validate_manifest,
)

MISSING_LEVEL = "rfc9000:4.1: missing or empty 'level' field"


def _one_requirement(**fields) -> dict:
    """A manifest whose one requirement, ``rfc9000:4.1``, carries *fields*."""
    requirement = {"text": "something", "section": "4.1", **fields}
    return {"rfc": "RFC9000", "requirements": {"rfc9000:4.1": requirement}}


def _loaded_level(tmp_path, data: dict) -> str:
    """Write *data* as YAML; return ``rfc9000:4.1``'s level as the loader stores it."""
    import yaml

    path = tmp_path / "x_requirements.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return load_requirement_manifest(str(path))["rfc9000:4.1"].level


class TestValidateManifest:
    def test_valid_manifest_no_warnings(self):
        data = {
            "rfc": "RFC9000",
            "requirements": {
                "rfc9000:4.1": {
                    "text": "senders MUST NOT send data",
                    "section": "4.1",
                    "level": "MUST",
                },
            },
        }
        warnings = validate_manifest(data)
        assert warnings == []

    def test_missing_rfc_field(self):
        data = {"requirements": {"a": {"text": "t", "section": "1", "level": "MUST"}}}
        warnings = validate_manifest(data)
        assert any("rfc" in w.lower() for w in warnings)

    def test_missing_requirements_field(self):
        data = {"rfc": "RFC9000"}
        warnings = validate_manifest(data)
        assert any("requirements" in w.lower() for w in warnings)

    def test_requirements_not_dict(self):
        data = {"rfc": "RFC9000", "requirements": [1, 2, 3]}
        warnings = validate_manifest(data)
        assert any("not a mapping" in w for w in warnings)

    def test_missing_text_field(self):
        data = {
            "rfc": "RFC9000",
            "requirements": {
                "rfc9000:4.1": {"section": "4.1", "level": "MUST"},
            },
        }
        warnings = validate_manifest(data)
        assert any("text" in w for w in warnings)

    def test_missing_section_field(self):
        data = {
            "rfc": "RFC9000",
            "requirements": {
                "rfc9000:4.1": {"text": "something", "level": "MUST"},
            },
        }
        warnings = validate_manifest(data)
        assert any("section" in w for w in warnings)

    def test_invalid_level(self):
        data = {
            "rfc": "RFC9000",
            "requirements": {
                "rfc9000:4.1": {
                    "text": "something",
                    "section": "4.1",
                    "level": "CRITICAL",
                },
            },
        }
        warnings = validate_manifest(data)
        assert warnings == [
            "rfc9000:4.1: invalid level 'CRITICAL'. Valid levels: "
            "['MAY', 'MUST', 'MUST NOT', 'NONE', 'SHOULD', 'SHOULD NOT']"
        ]

    def test_a_null_level_is_a_missing_level(self, tmp_path):
        """A YAML null level (``level:``, ``~``) is a missing level, never ``NONE``.

        It draws the missing-level warning, and the loader reads it as MUST.
        """
        data = _one_requirement(level=None)
        assert validate_manifest(data) == [MISSING_LEVEL]
        assert _loaded_level(tmp_path, data) == "MUST"

    @pytest.mark.parametrize("fields", [{}, {"level": ""}], ids=["missing", "empty"])
    def test_a_missing_or_empty_level_is_a_warning(self, tmp_path, fields):
        data = _one_requirement(**fields)
        assert validate_manifest(data) == [MISSING_LEVEL]
        assert _loaded_level(tmp_path, data) == "MUST"

    def test_level_synonym_normalized(self, tmp_path):
        """A BCP 14 synonym is information, never a warning.

        The manifest stays valid, and the loader stores the keyword it stands for.
        """
        data = _one_requirement(level="SHALL")
        assert validate_manifest(data) == []
        assert _loaded_level(tmp_path, data) == "MUST"
        from ivy_lsp.core.semantic.rfc_annotations import level_notes

        assert level_notes(data) == [
            "Level normalized: rfc9000:4.1: 'SHALL' reads as 'MUST'"
        ]

    def test_recommended_normalized_to_should(self, tmp_path):
        data = _one_requirement(level="RECOMMENDED")
        assert validate_manifest(data) == []
        assert _loaded_level(tmp_path, data) == "SHOULD"
        from ivy_lsp.core.semantic.rfc_annotations import level_notes

        assert level_notes(data) == [
            "Level normalized: rfc9000:4.1: 'RECOMMENDED' reads as 'SHOULD'"
        ]

    def test_not_recommended_normalized_to_should_not(self, tmp_path):
        """RFC 2119 section 4: NOT RECOMMENDED is SHOULD NOT's synonym."""
        data = _one_requirement(level="NOT RECOMMENDED")
        assert validate_manifest(data) == []
        assert _loaded_level(tmp_path, data) == "SHOULD NOT"
        from ivy_lsp.core.semantic.rfc_annotations import level_notes

        assert level_notes(data) == [
            "Level normalized: rfc9000:4.1: 'NOT RECOMMENDED' reads as 'SHOULD NOT'"
        ]

    def test_a_synonym_in_any_case_reads_as_its_keyword(self, tmp_path):
        data = _one_requirement(level="Shall not")
        assert validate_manifest(data) == []
        assert _loaded_level(tmp_path, data) == "MUST NOT"
        from ivy_lsp.core.semantic.rfc_annotations import level_notes

        assert level_notes(data) == [
            "Level normalized: rfc9000:4.1: 'Shall not' reads as 'MUST NOT'"
        ]

    def test_a_case_only_difference_is_upper_cased_with_no_line(self, tmp_path):
        data = _one_requirement(level="must")
        assert _loaded_level(tmp_path, data) == "MUST"
        assert validate_manifest(data) == []
        from ivy_lsp.core.semantic.rfc_annotations import level_notes

        assert level_notes(data) == []

    def test_not_a_dict_root(self):
        warnings = validate_manifest("not a dict")
        assert any("not a mapping" in w for w in warnings)

    def test_requirement_entry_not_dict(self):
        data = {
            "rfc": "RFC9000",
            "requirements": {"rfc9000:4.1": "just a string"},
        }
        warnings = validate_manifest(data)
        assert any("not a mapping" in w for w in warnings)

    def test_valid_levels_accepted(self):
        """All six levels produce no warnings, NONE (no BCP 14 keyword) included."""
        for level in ("MUST", "MUST NOT", "SHOULD", "SHOULD NOT", "MAY", "NONE"):
            data = {
                "rfc": "RFC9000",
                "requirements": {
                    "rfc9000:4.1": {
                        "text": "something",
                        "section": "4.1",
                        "level": level,
                    },
                },
            }
            warnings = validate_manifest(data)
            assert warnings == [], f"Unexpected warning for level {level}: {warnings}"
