"""A tagged assertion that asserts nothing must not earn coverage credit.

The corpus currently holds no ``require true`` at all -- bgp's nine were
deleted -- so nothing on disk exercises this. These tests are the only thing
keeping the coverage surfaces (the requirement graph and ``compute_coverage``
over annotations) in agreement when one reappears.
"""

import sys
from pathlib import Path

import pytest

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))

from ivy_lsp.core.analysis.requirement_graph import RequirementGraph, RequirementNode
from ivy_lsp.core.semantic.nodes import RfcRequirement
from ivy_lsp.core.semantic.rfc_annotations import (
    compute_coverage,
    is_trivial_assertion,
    is_trivial_formula,
    parse_file_rfc_annotations,
)

REQ_ID = "rfc9000:4.1"


def _rfc_requirement(req_id: str = REQ_ID) -> RfcRequirement:
    return RfcRequirement(
        id=req_id, rfc="RFC9000", section="4.1", text="...", level="MUST"
    )


def _node(formula: str, line: int = 8, kind: str = "require") -> RequirementNode:
    return RequirementNode(
        id=f"/test/file.ivy:{line}",
        kind=kind,
        formula_text=formula,
        line=line,
        col=0,
        file="/test/file.ivy",
        monitor_action="act",
        mixin_kind="before",
        bracket_tags=[REQ_ID],
    )


@pytest.mark.parametrize(
    "kind,formula,expected",
    [
        ("require", "true", True),
        ("assert", "true", True),
        ("ensure", "true", True),
        ("require", " true ", True),
        ("require", "true;", True),
        ("require", "c ~= c", False),
        ("require", "true_flag", False),
        ("require", "", False),
        # `assume` constrains generation rather than claiming a check, so a
        # trivial one is not a false coverage credit.
        ("assume", "true", False),
    ],
)
def test_is_trivial_formula(kind, formula, expected):
    assert is_trivial_formula(kind, formula) is expected


@pytest.mark.parametrize(
    "line,expected",
    [
        ("require true", True),
        ("    require true;", True),
        ("assert true ;", True),
        ("require header_length > 0;", False),
        ("require true_flag;", False),
    ],
)
def test_is_trivial_assertion(line, expected):
    assert is_trivial_assertion(line) is expected


def test_graph_demotes_a_requirement_whose_only_witness_is_trivial():
    graph = RequirementGraph()
    graph.add_requirement(_node("true"))
    graph.add_rfc_requirement(_rfc_requirement())

    assert graph.get_coverage_stats() == {"total": 1, "covered": 0, "uncovered": 1}
    assert [r.id for r in graph.get_uncovered_requirements()] == [REQ_ID]


def test_graph_keeps_a_requirement_that_also_has_a_real_witness():
    """One real check plus one `require true` stays covered.

    The real check discharges the requirement; the trivial one is noise.
    """
    graph = RequirementGraph()
    graph.add_requirement(_node("true", line=8))
    graph.add_requirement(_node("c ~= c", line=9))
    graph.add_rfc_requirement(_rfc_requirement())

    assert graph.get_coverage_stats() == {"total": 1, "covered": 1, "uncovered": 0}
    assert graph.get_uncovered_requirements() == []


def _annotations(source, tmp_path):
    path = tmp_path / "model.ivy"
    path.write_text(source)
    return parse_file_rfc_annotations(source, str(path))


def test_parse_marks_a_trivial_assertion_on_the_code_line(tmp_path):
    anns = _annotations("#lang ivy1.7\nrequire true; # [rfc9000:4.1]\n", tmp_path)
    assert [a.trivial for a in anns] == [True]


def test_parse_marks_a_real_assertion_as_non_trivial(tmp_path):
    anns = _annotations(
        "#lang ivy1.7\nrequire header_length > 0; # [rfc9000:4.1]\n", tmp_path
    )
    assert [a.trivial for a in anns] == [False]


def test_parse_looks_ahead_when_the_tag_leads_a_comment(tmp_path):
    """The tag may open a comment on the line above the code it describes."""
    anns = _annotations("#lang ivy1.7\n# [rfc9000:4.1] note\nrequire true;\n", tmp_path)
    assert [a.trivial for a in anns] == [True]


def test_compute_coverage_demotes_a_trivially_witnessed_requirement(tmp_path):
    anns = _annotations("#lang ivy1.7\nrequire true; # [rfc9000:4.1]\n", tmp_path)
    stats = compute_coverage(anns, {REQ_ID: _rfc_requirement()})

    assert stats.covered == 0
    assert stats.uncovered == 1


def test_compute_coverage_keeps_a_requirement_with_one_real_witness(tmp_path):
    anns = _annotations(
        "#lang ivy1.7\n"
        "require true; # [rfc9000:4.1]\n"
        "require header_length > 0; # [rfc9000:4.1]\n",
        tmp_path,
    )
    stats = compute_coverage(anns, {REQ_ID: _rfc_requirement()})

    assert stats.covered == 1
    assert stats.uncovered == 0


def test_graph_and_annotation_surfaces_agree(tmp_path):
    """Both surfaces are documented as agreeing on numbers; pin that."""
    anns = _annotations("#lang ivy1.7\nrequire true; # [rfc9000:4.1]\n", tmp_path)
    stats = compute_coverage(anns, {REQ_ID: _rfc_requirement()})

    graph = RequirementGraph()
    graph.add_requirement(_node("true"))
    graph.add_rfc_requirement(_rfc_requirement())
    graph_stats = graph.get_coverage_stats()

    assert stats.covered == graph_stats["covered"]
    assert stats.uncovered == graph_stats["uncovered"]
