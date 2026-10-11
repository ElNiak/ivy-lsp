"""The record schemas: determinations, tickets and efforts.

The plugin mirrors this module; ``tests/test_record_schema_parity.py`` in the
plugin holds the two equal. These tests pin what the engine copy says on its own.
"""

from __future__ import annotations

import re

import pytest

from ivy_lsp.mcp.tools import record_schema as rs

pytestmark = pytest.mark.unit


def test_each_kind_has_its_prefix_and_directory():
    assert rs.RECORD_KINDS == {
        "determination": ("d-", "determinations"),
        "ticket": ("t-", "tickets"),
        "effort": ("e-", "efforts"),
    }


@pytest.mark.parametrize("kind", ["determination", "ticket", "effort"])
def test_a_minted_id_is_its_kinds_prefix_and_twelve_hex(kind):
    minted = rs.new_record_id(kind)
    assert re.fullmatch(r"[dte]-[0-9a-f]{12}", minted)
    assert minted.startswith(rs.RECORD_KINDS[kind][0])
    assert rs.RECORD_ID_RE.fullmatch(minted)


def test_two_minted_ids_differ():
    assert len({rs.new_record_id("ticket") for _ in range(50)}) == 50


def test_an_unknown_kind_mints_nothing():
    with pytest.raises(ValueError, match="unknown record kind"):
        rs.new_record_id("decision")


@pytest.mark.parametrize(
    ("name", "taken"),
    [
        ("d-0123456789ab.yaml", True),
        ("t-abcdefabcdef.yaml", True),
        ("e-000000000000.yaml", True),
        ("d-0123456789ab.yaml.tmp", False),
        (".d-0123456789ab.yaml.x1y2.tmp", False),
        ("d-0123456789AB.yaml", False),
        ("d-0123456789a.yaml", False),
        ("x-0123456789ab.yaml", False),
        ("d-0123456789ab.yml", False),
        ("records.lock", False),
    ],
)
def test_a_directory_read_takes_only_id_shaped_yaml_names(name, taken):
    assert rs.is_record_file_name(name) is taken


def test_the_lock_sidecar_has_one_fixed_name():
    assert rs.RECORD_LOCK_NAME == "records.lock"


def test_every_shape_names_its_required_and_optional_fields_once():
    for shape, fields in rs.RECORD_SCHEMA.items():
        assert set(fields) == {"required", "optional"}, shape
        both = fields["required"] + fields["optional"]
        assert len(both) == len(set(both)), shape


def test_every_closed_vocabulary_names_a_field_of_a_shape():
    for key, values in rs.RECORD_VALUE_ENUMS.items():
        shape, field = key.split(".")
        fields = rs.RECORD_SCHEMA[shape]
        assert field in fields["required"] + fields["optional"], key
        assert values and len(values) == len(set(values)), key


def test_the_closed_vocabularies_keep_the_spec_spelling():
    enums = rs.RECORD_VALUE_ENUMS
    assert enums["determination.decider"] == ("user", "gate", "model", "tool")
    assert enums["close.word"] == ("done", "out of scope", "abandoned")
    assert enums["ticket.kind"] == ("question", "research", "work")
    assert "certification_check" in enums["citation.kind"]


@pytest.mark.parametrize(
    "derived",
    ["standing", "contribution", "unblocked", "frontier", "basis", "status"],
)
def test_no_shape_stores_a_derived_value(derived):
    for shape, fields in rs.RECORD_SCHEMA.items():
        assert derived not in fields["required"] + fields["optional"], shape
