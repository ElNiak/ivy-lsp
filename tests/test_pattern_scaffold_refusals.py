"""Scaffold's refusals, read through the registered ``ivy_patterns`` tool.

Each refusal names its cause: the argument and the values it accepts, a pattern
whose catalog entry names no pattern template, or the corpus path and what is
wrong with it. ``available`` and ``did_you_mean`` draw only from the patterns
scaffold can fill, read from the catalog. A pattern template the call needs that
the catalog does not name, or that cannot be read, refuses the whole call, with no
``files``. A caller's mistake is ERROR ``invalid_argument``; the corpus side is the
server's own fault, ERROR ``internal_error``.
"""

import os
from unittest.mock import patch

import pytest
import yaml

from ivy_lsp.infra.config import reset_config
from ivy_lsp.mcp.outcome import parse_reply_header
from tests.helpers.mcp_helpers import get_mcp_app
from tests.helpers.pattern_fixtures import rendered_text, write_pattern_catalog
from tests.helpers.unreadable_yaml import UNREADABLE_VALUES, kind_said

# The corpus catalog's patterns that name a pattern template, in catalog order.
_CORPUS_FILLS = ["serdes", "variants", "monitors", "shim", "module", "entity"]
_FILLS_TEXT = "Scaffold fills: serdes, variants, monitors, shim, module, entity."
_CATALOG = "protocol-testing/patterns/pattern_catalog.yaml"

_TEMPLATE = "#lang ivy1.7\nobject {prot}_part = {}\n"

# A catalog of its own: a third serdes wire format, one entity role, a pattern
# whose templates are empty, one with no templates key, and one scaffold has no
# reading for, so what scaffold fills and accepts can only have been read from it.
_SCRATCH_CATALOG = """patterns:
  foo:
    templates:
      main: foo/main.ivy
  serdes:
    templates:
      binary_ser: serdes/binary_ser.ivy
      binary_deser: serdes/binary_deser.ivy
      cbor_ser: serdes/cbor_ser.ivy
      cbor_deser: serdes/cbor_deser.ivy
      json_ser: serdes/json_ser.ivy
      json_deser: serdes/json_deser.ivy
  include_chain:
    templates: {}
  variants:
    templates:
      frame: variants/frame.ivy
  monitors:
    description: "names no templates"
  entity:
    templates:
      symmetric: entities/symmetric.ivy
"""
_SCRATCH_TEMPLATES = {
    path: _TEMPLATE
    for path in [
        "serdes/binary_ser.ivy",
        "serdes/binary_deser.ivy",
        "serdes/cbor_ser.ivy",
        "serdes/cbor_deser.ivy",
        "serdes/json_ser.ivy",
        "serdes/json_deser.ivy",
        "variants/frame.ivy",
        "entities/symmetric.ivy",
        "foo/main.ivy",
    ]
}
_SCRATCH_FILLS = ["serdes", "variants", "entity"]


def _serdes_catalog(*keys: str) -> str:
    """A catalog whose serdes pattern names one template per key, in this order."""
    lines = [f"      {key}: serdes/{key}.ivy" for key in keys]
    return "patterns:\n  serdes:\n    templates:\n" + "\n".join(lines) + "\n"


@pytest.fixture
def corpus_workspace(tmp_path, patterns_corpus_dir):
    """A workspace whose patterns folder is a link to the corpus's own.

    The test app loads its root's stored indexes before it answers, so a root
    holding only the linked patterns folder loads none and can rename no index
    file in the corpus.
    """
    (tmp_path / "protocol-testing").mkdir()
    (tmp_path / "protocol-testing" / "patterns").symlink_to(patterns_corpus_dir)
    return tmp_path


@pytest.fixture(autouse=True)
def _replies_as_a_client_gets_them(_raw_json_for_legacy_tests, monkeypatch):
    """Read every reply on the formatted path, where its outcome is attached.

    The suite's conftest turns formatting off for a module that parses replies
    as JSON. The reply dict, with its outcome, rides the delegated HTTP hop;
    a stdio client reads the same outcome in the text's reply header.
    """
    monkeypatch.delenv("IVY_LSP_RAW_JSON", raising=False)
    reset_config()


async def _scaffold(root, **options) -> dict:
    """The reply dict of one scaffold call, answered as on the delegated hop.

    Also checks that the reply header a stdio client reads states the same
    outcome as the dict.
    """
    mcp = get_mcp_app(workspace_root=str(root))
    with patch(
        "ivy_lsp.mcp.tools.full_output.arrived_from_another_process",
        return_value=True,
    ):
        result = await mcp.call_tool(
            "ivy_patterns", {"protocol": "demo", "mode": "scaffold", **options}
        )
    data = result.structuredContent
    header = parse_reply_header(rendered_text(result))
    assert header is not None
    for key in ("status", "reason", "detail"):
        assert header["outcome"][key] == data["outcome"][key]
    return data


def _assert_refused(data: dict, message: str, reason: str = "invalid_argument") -> None:
    assert data["success"] is False, data
    assert data["message"] == message
    assert "files" not in data
    assert data["outcome"]["status"] == "ERROR"
    assert data["outcome"]["reason"] == reason
    assert data["outcome"]["detail"] == message


def _assert_corpus_fault(data: dict, message: str) -> None:
    _assert_refused(data, message, reason="internal_error")


def _template_line(template: str, pattern: str, what: str) -> str:
    return (
        f"The pattern catalog names {template} for {pattern}, but "
        f"protocol-testing/patterns/{template} {what}."
    )


def _unnamed_line(key: str, pattern: str) -> str:
    return (
        f"The pattern catalog {_CATALOG} names no {key} pattern template for {pattern}."
    )


class TestCorpusPatternRefusals:
    @pytest.mark.asyncio
    async def test_a_pattern_with_no_template_is_refused(self, corpus_workspace):
        data = await _scaffold(corpus_workspace, pattern="include_chain")

        _assert_refused(
            data,
            "include_chain has no pattern template: analyze and validate detect "
            f"it, but scaffold has nothing to fill. {_FILLS_TEXT}",
        )
        assert data["available"] == _CORPUS_FILLS
        assert data["did_you_mean"] is None

    @pytest.mark.asyncio
    async def test_the_plural_of_a_pattern_with_no_template_reads_as_it(
        self, corpus_workspace
    ):
        data = await _scaffold(corpus_workspace, pattern="include_chains")

        assert data["message"].startswith("include_chain has no pattern template:")
        assert data["available"] == _CORPUS_FILLS

    @pytest.mark.asyncio
    async def test_an_unknown_pattern_lists_what_scaffold_fills(self, corpus_workspace):
        data = await _scaffold(corpus_workspace, pattern="nosuch")

        _assert_refused(data, f"Unknown pattern: nosuch. {_FILLS_TEXT}")
        assert data["available"] == _CORPUS_FILLS
        assert data["did_you_mean"] is None

    @pytest.mark.asyncio
    async def test_a_near_miss_suggests_a_pattern_scaffold_fills(
        self, corpus_workspace
    ):
        data = await _scaffold(corpus_workspace, pattern="varaints")

        _assert_refused(data, f"Unknown pattern: varaints. {_FILLS_TEXT}")
        assert data["available"] == _CORPUS_FILLS
        assert data["did_you_mean"] == ["variants"]

    @pytest.mark.asyncio
    async def test_a_near_miss_never_suggests_a_pattern_with_no_template(
        self, corpus_workspace
    ):
        data = await _scaffold(corpus_workspace, pattern="include_chan")

        _assert_refused(data, f"Unknown pattern: include_chan. {_FILLS_TEXT}")
        assert data["did_you_mean"] is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("wire_format", ["xml", "udp"])
    async def test_a_wire_format_naming_no_serdes_template_names_the_accepted_ones(
        self, corpus_workspace, wire_format
    ):
        data = await _scaffold(
            corpus_workspace, pattern="serdes", wire_format=wire_format
        )

        _assert_refused(
            data,
            f"wire_format '{wire_format}' names no serdes pattern template: serdes "
            "takes wire_format 'binary' or 'json'.",
        )
        assert "available" not in data

    @pytest.mark.asyncio
    async def test_a_role_type_naming_no_entity_template_names_the_accepted_ones(
        self, corpus_workspace
    ):
        data = await _scaffold(corpus_workspace, pattern="entity", role_type="foo")

        _assert_refused(
            data,
            "role_type 'foo' names no entity pattern template: entity takes "
            "role_type 'asymmetric' or 'symmetric'.",
        )

    @pytest.mark.asyncio
    async def test_a_singular_name_still_scaffolds_its_pattern(self, corpus_workspace):
        data = await _scaffold(corpus_workspace, pattern="serde")

        assert data["success"] is True, data
        assert data["pattern"] == "serdes"
        assert [f["template"] for f in data["files"]] == [
            "serdes/binary_ser_template.ivy.template",
            "serdes/binary_deser_template.ivy.template",
        ]

    @pytest.mark.asyncio
    async def test_shim_still_reads_binary_as_udp(self, corpus_workspace):
        data = await _scaffold(corpus_workspace, pattern="shim", wire_format="binary")

        assert data["success"] is True, data
        assert [f["template"] for f in data["files"]] == [
            "shims/shim_udp_template.ivy.template"
        ]


class TestValuesAreReadFromTheCatalog:
    @pytest.mark.asyncio
    async def test_an_unknown_pattern_lists_this_catalogs_fillable_patterns(
        self, tmp_path
    ):
        write_pattern_catalog(tmp_path, _SCRATCH_CATALOG, _SCRATCH_TEMPLATES)

        data = await _scaffold(tmp_path, pattern="nosuch")

        _assert_refused(
            data, "Unknown pattern: nosuch. Scaffold fills: serdes, variants, entity."
        )
        assert data["available"] == _SCRATCH_FILLS

    @pytest.mark.asyncio
    async def test_a_pattern_with_no_templates_key_has_no_pattern_template(
        self, tmp_path
    ):
        write_pattern_catalog(tmp_path, _SCRATCH_CATALOG, _SCRATCH_TEMPLATES)

        data = await _scaffold(tmp_path, pattern="monitors")

        _assert_refused(
            data,
            "monitors has no pattern template: analyze and validate detect it, but "
            "scaffold has nothing to fill. Scaffold fills: serdes, variants, entity.",
        )
        assert data["available"] == _SCRATCH_FILLS

    @pytest.mark.asyncio
    async def test_a_pattern_scaffold_has_no_reading_for_is_refused(self, tmp_path):
        write_pattern_catalog(tmp_path, _SCRATCH_CATALOG, _SCRATCH_TEMPLATES)

        data = await _scaffold(tmp_path, pattern="foo")

        _assert_refused(
            data,
            "scaffold has no reading for foo's pattern templates. Scaffold fills: "
            "serdes, variants, entity.",
        )
        assert data["available"] == _SCRATCH_FILLS
        assert data["did_you_mean"] is None

    @pytest.mark.asyncio
    async def test_the_wire_formats_are_the_catalogs(self, tmp_path):
        write_pattern_catalog(tmp_path, _SCRATCH_CATALOG, _SCRATCH_TEMPLATES)

        data = await _scaffold(tmp_path, pattern="serdes", wire_format="xml")

        _assert_refused(
            data,
            "wire_format 'xml' names no serdes pattern template: serdes takes "
            "wire_format 'binary', 'cbor' or 'json'.",
        )

    @pytest.mark.asyncio
    async def test_a_wire_format_the_catalog_names_scaffolds(self, tmp_path):
        write_pattern_catalog(tmp_path, _SCRATCH_CATALOG, _SCRATCH_TEMPLATES)

        data = await _scaffold(tmp_path, pattern="serdes", wire_format="cbor")

        assert data["success"] is True, data
        assert [f["template"] for f in data["files"]] == [
            "serdes/cbor_ser.ivy",
            "serdes/cbor_deser.ivy",
        ]

    @pytest.mark.asyncio
    async def test_the_role_types_are_the_catalogs(self, tmp_path):
        write_pattern_catalog(tmp_path, _SCRATCH_CATALOG, _SCRATCH_TEMPLATES)

        data = await _scaffold(tmp_path, pattern="entity", role_type="asymmetric")

        _assert_refused(
            data,
            "role_type 'asymmetric' names no entity pattern template: entity takes "
            "role_type 'symmetric'.",
        )


class TestABadPatternTemplateRefusesTheCall:
    @pytest.mark.asyncio
    async def test_a_missing_template_is_refused_by_its_path(self, tmp_path):
        write_pattern_catalog(
            tmp_path,
            _serdes_catalog("binary_ser", "binary_deser"),
            {"serdes/binary_ser.ivy": _TEMPLATE},
        )

        data = await _scaffold(tmp_path, pattern="serdes")

        _assert_corpus_fault(
            data, _template_line("serdes/binary_deser.ivy", "serdes", "does not exist")
        )

    @pytest.mark.asyncio
    async def test_an_empty_template_is_refused(self, tmp_path):
        write_pattern_catalog(
            tmp_path,
            _serdes_catalog("binary_ser", "binary_deser"),
            {"serdes/binary_ser.ivy": _TEMPLATE, "serdes/binary_deser.ivy": ""},
        )

        data = await _scaffold(tmp_path, pattern="serdes")

        _assert_corpus_fault(
            data, _template_line("serdes/binary_deser.ivy", "serdes", "is empty")
        )

    @pytest.mark.asyncio
    async def test_a_directory_is_refused(self, tmp_path):
        patterns = write_pattern_catalog(
            tmp_path,
            _serdes_catalog("binary_ser", "binary_deser"),
            {"serdes/binary_ser.ivy": _TEMPLATE},
        )
        (patterns / "serdes" / "binary_deser.ivy").mkdir()

        data = await _scaffold(tmp_path, pattern="serdes")

        _assert_corpus_fault(
            data, _template_line("serdes/binary_deser.ivy", "serdes", "is a directory")
        )

    @pytest.mark.asyncio
    async def test_a_fifo_is_refused_without_being_opened(self, tmp_path):
        patterns = write_pattern_catalog(
            tmp_path,
            _serdes_catalog("binary_ser", "binary_deser"),
            {"serdes/binary_ser.ivy": _TEMPLATE},
        )
        os.mkfifo(patterns / "serdes" / "binary_deser.ivy")

        data = await _scaffold(tmp_path, pattern="serdes")

        _assert_corpus_fault(
            data,
            _template_line(
                "serdes/binary_deser.ivy", "serdes", "is not a regular file"
            ),
        )

    @pytest.mark.asyncio
    async def test_a_template_that_is_not_utf8_is_unreadable(self, tmp_path):
        write_pattern_catalog(
            tmp_path,
            _serdes_catalog("binary_ser", "binary_deser"),
            {
                "serdes/binary_ser.ivy": _TEMPLATE,
                "serdes/binary_deser.ivy": b"#lang ivy1.7\n\xff\xfe\n",
            },
        )

        data = await _scaffold(tmp_path, pattern="serdes")

        _assert_corpus_fault(
            data, _template_line("serdes/binary_deser.ivy", "serdes", "is unreadable")
        )

    @pytest.mark.asyncio
    async def test_bad_templates_are_listed_one_a_line_in_catalog_order(self, tmp_path):
        write_pattern_catalog(
            tmp_path, _serdes_catalog("binary_deser", "binary_ser"), {}
        )

        data = await _scaffold(tmp_path, pattern="serdes")

        _assert_corpus_fault(
            data,
            "\n".join(
                [
                    _template_line(
                        "serdes/binary_deser.ivy", "serdes", "does not exist"
                    ),
                    _template_line("serdes/binary_ser.ivy", "serdes", "does not exist"),
                ]
            ),
        )


class TestAKeyTheCatalogDoesNotNameRefusesTheCall:
    @pytest.mark.asyncio
    async def test_a_variants_entry_without_frame(self, tmp_path):
        write_pattern_catalog(
            tmp_path,
            "patterns:\n  variants:\n    templates:\n      other: variants/other.ivy\n",
            {"variants/other.ivy": _TEMPLATE},
        )

        data = await _scaffold(tmp_path, pattern="variants")

        _assert_corpus_fault(data, _unnamed_line("frame", "variants"))

    @pytest.mark.asyncio
    async def test_a_serdes_pair_with_one_half_named(self, tmp_path):
        write_pattern_catalog(
            tmp_path,
            _serdes_catalog("binary_ser", "binary_deser", "json_ser"),
            {
                "serdes/binary_ser.ivy": _TEMPLATE,
                "serdes/binary_deser.ivy": _TEMPLATE,
                "serdes/json_ser.ivy": _TEMPLATE,
            },
        )

        data = await _scaffold(tmp_path, pattern="serdes", wire_format="json")

        _assert_corpus_fault(data, _unnamed_line("json_deser", "serdes"))

    @pytest.mark.asyncio
    async def test_each_unnamed_key_gets_its_own_line(self, tmp_path):
        write_pattern_catalog(
            tmp_path,
            "patterns:\n  monitors:\n    templates:\n"
            "      before_after: monitors/before_after.ivy\n",
            {"monitors/before_after.ivy": _TEMPLATE},
        )

        data = await _scaffold(tmp_path, pattern="monitors")

        _assert_corpus_fault(
            data,
            _unnamed_line("finalize", "monitors")
            + "\n"
            + _unnamed_line("export_weight", "monitors"),
        )


class TestTheCorpusSide:
    @pytest.mark.asyncio
    async def test_no_patterns_folder(self, tmp_path):
        data = await _scaffold(tmp_path, pattern="serdes")

        _assert_corpus_fault(
            data,
            "No pattern templates: protocol-testing/patterns/ does not exist under "
            f"the workspace root {tmp_path}.",
        )

    @pytest.mark.asyncio
    async def test_a_patterns_path_that_is_not_a_directory(self, tmp_path):
        (tmp_path / "protocol-testing").mkdir()
        (tmp_path / "protocol-testing" / "patterns").write_text("not a folder\n")

        data = await _scaffold(tmp_path, pattern="serdes")

        _assert_corpus_fault(
            data,
            "No pattern templates: protocol-testing/patterns/ is not a directory "
            f"under the workspace root {tmp_path}.",
        )

    @pytest.mark.asyncio
    async def test_no_catalog(self, tmp_path):
        (tmp_path / "protocol-testing" / "patterns").mkdir(parents=True)

        data = await _scaffold(tmp_path, pattern="serdes")

        _assert_corpus_fault(data, f"No pattern catalog: {_CATALOG} does not exist.")

    @pytest.mark.asyncio
    async def test_a_catalog_that_is_a_directory(self, tmp_path):
        (tmp_path / "protocol-testing" / "patterns" / "pattern_catalog.yaml").mkdir(
            parents=True
        )

        data = await _scaffold(tmp_path, pattern="serdes")

        _assert_corpus_fault(
            data, f"No pattern catalog: {_CATALOG} is not a regular file."
        )

    @pytest.mark.asyncio
    async def test_a_catalog_yaml_cannot_parse_names_the_parsers_first_line(
        self, tmp_path
    ):
        patterns = write_pattern_catalog(tmp_path, "patterns: [serdes\n", {})
        with open(patterns / "pattern_catalog.yaml", encoding="utf-8") as fh:
            with pytest.raises(yaml.YAMLError) as raised:
                yaml.safe_load(fh)
        first_line = str(raised.value).splitlines()[0]
        assert len(str(raised.value).splitlines()) > 1

        data = await _scaffold(tmp_path, pattern="serdes")

        _assert_corpus_fault(
            data,
            f"No pattern catalog: {_CATALOG} cannot be read as YAML: {first_line}.",
        )

    @UNREADABLE_VALUES
    @pytest.mark.asyncio
    async def test_a_catalog_yaml_cannot_build(self, tmp_path, value):
        patterns = write_pattern_catalog(tmp_path, "", {})
        (patterns / "pattern_catalog.yaml").write_bytes(b"patterns: " + value)

        data = await _scaffold(tmp_path, pattern="serdes")

        _assert_corpus_fault(data, data["message"])
        assert data["message"].startswith(
            f"No pattern catalog: {_CATALOG} cannot be read as YAML: {kind_said(value)}"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "catalog",
        ["", "- serdes\n- variants\n", "patterns: {}\n", "patterns: [serdes]\n"],
        ids=["empty", "a-list", "no-pattern", "patterns-a-list"],
    )
    async def test_a_catalog_naming_no_pattern(self, tmp_path, catalog):
        write_pattern_catalog(tmp_path, catalog, {})

        data = await _scaffold(tmp_path, pattern="serdes")

        _assert_corpus_fault(data, f"No pattern catalog: {_CATALOG} names no pattern.")
