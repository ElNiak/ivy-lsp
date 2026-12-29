"""A tagged assertion that asserts nothing must not earn coverage credit.

The corpus currently holds no ``require true`` at all -- bgp's nine were
deleted -- so nothing on disk exercises this. These tests are the only thing
keeping the coverage surfaces in agreement when one reappears.

There are **three** such surfaces, not two: the requirement graph,
``compute_coverage`` over annotations, and ``ivy_coverage``'s own inline
crediting in ``mcp/tools/traceability.py``. The third is the one whose numbers
gate review verdicts, and it is the one a "which counter is canonical" audit
overlooked -- it does not call ``compute_coverage``, it re-implements the rule.
Each surface is a superset in a different direction, so none reduces to another
and all three must be pinned here.
"""

import json

import pytest

from ivy_lsp.core.analysis.requirement_graph import RequirementGraph, RequirementNode
from ivy_lsp.core.semantic.nodes import RfcRequirement
from ivy_lsp.core.semantic.rfc_annotations import (
    compute_coverage,
    is_trivial_assertion,
    is_trivial_formula,
    parse_file_rfc_annotations,
)
from tests.helpers.mcp_helpers import extract_text, get_mcp_app
from tests.helpers.requirement_tiers import TIERS, requirement_rows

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
        start_col=0,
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


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize(
    "statement,expected",
    [
        ("require true", True),
        ("assert true", True),
        ("ensure true", True),
        ("assume true", False),
        ("require flag", False),
        # Vacuous, but not the literal: no tier reads a predicate's meaning.
        ("require flag = flag", False),
    ],
)
def test_every_tier_flags_a_row_whose_predicate_is_the_literal_true(
    statement, expected, tier
):
    source = (
        "#lang ivy1.7\nvar flag : bool\naction act\n"
        f"before act {{\n    {statement};\n}}\n"
    )
    [row] = requirement_rows(source, tier)
    assert row.trivial is expected
    # No tier reduces a predicate to a normal form.
    assert row.assertion_expr is None


@pytest.mark.parametrize("missing", ["trivial", "assertion_expr"])
def test_a_stored_row_without_the_verdict_is_refused(missing):
    row = _node("true")
    row.trivial = True
    row.assertion_expr = "true"
    stored = row.to_dict()
    assert RequirementNode.from_dict(stored) == row
    del stored[missing]
    with pytest.raises(KeyError, match=missing):
        RequirementNode.from_dict(stored)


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
    # Read from the line's text, with no requirement row looked up.
    assert [(a.verdict, a.assertion_expr) for a in anns] == [("lexical", None)]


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


async def _mcp_surface(source: str, tmp_path, mode: str) -> dict:
    """``ivy_coverage``'s own crediting of *source* -- the third surface.

    *mode* is ``stats`` or ``matrix``: each does the subtraction below itself.

    `ivy_coverage` does not call `compute_coverage`. It credits inline
    (`mcp/tools/traceability.py`, the `exact_manifest_id` loop) and then
    subtracts the requirements whose only exact assertions are trivial. It is
    the surface whose numbers gate review verdicts -- it was also the one the
    original "which counter is canonical" framing missed entirely, so parity
    has to be asserted against the tool's own reply.

    The two surfaces reach `is_trivial_assertion` by different routes: this one
    through `mcp/outcome.py`'s byte-vendored copy, `compute_coverage` through
    `rfc_annotations`. That duplication is deliberate -- `outcome.py` must stay
    stdlib-only because the plugin's hooks run where `ivy_lsp` is not importable,
    and its bytes are pinned by `OUTCOME_CONTRACT_SHA256`. Nothing may collapse
    the two copies, so a test is the only thing that can keep them honest.
    """
    root = tmp_path / "workspace"
    folder = root / "protocol-testing" / "quic"
    folder.mkdir(parents=True)
    (folder / "model.ivy").write_text(source)
    (folder / "rfc9000_requirements.yaml").write_text(
        "rfc: RFC9000\n"
        "requirements:\n"
        f"  {REQ_ID}:\n"
        "    text: '...'\n"
        "    section: '4.1'\n"
        "    level: MUST\n"
    )
    reply = await get_mcp_app(workspace_root=str(root)).call_tool(
        "ivy_coverage", {"mode": mode, "protocol": "quic"}
    )
    return json.loads(extract_text(reply))


@pytest.mark.parametrize(
    "formulas,expected_covered",
    [
        (["true"], 0),
        (["header_length > 0"], 1),
        # One real check plus one `require true`: the real check discharges the
        # requirement, so it stays covered on every surface.
        (["true", "header_length > 0"], 1),
        (["true", "true"], 0),
    ],
)
async def test_all_three_coverage_surfaces_agree(formulas, expected_covered, tmp_path):
    """Graph, annotation and MCP must credit identically.

    The shared *rule* is `exact_manifest_id` plus the trivial-predicate pair;
    each surface then layers its own extras on top (`compute_coverage` adds
    by_level/by_layer, `ivy_coverage` adds trivial_sites with line numbers, the
    graph carries `kind` and `formula_text` and has no source line at all). A
    kernel can single-source the rule but cannot guard the three adapters --
    that is this test's job, and an adapter drifting should fail here rather
    than surface later as a disagreeing review verdict.
    """
    source = "#lang ivy1.7\n" + "".join(
        f"require {formula}; # [{REQ_ID}]\n" for formula in formulas
    )
    anns = _annotations(source, tmp_path)
    manifest = {REQ_ID: _rfc_requirement()}

    annotation_stats = compute_coverage(anns, manifest)
    mcp_stats = await _mcp_surface(source, tmp_path, "stats")

    graph = RequirementGraph()
    for offset, formula in enumerate(formulas):
        graph.add_requirement(_node(formula, line=8 + offset))
    graph.add_rfc_requirement(_rfc_requirement())
    graph_stats = graph.get_coverage_stats()

    assert annotation_stats.covered == expected_covered, "annotation surface"
    assert graph_stats["covered"] == expected_covered, "graph surface"
    assert mcp_stats["covered"] == expected_covered, "MCP surface"

    assert (
        annotation_stats.uncovered == graph_stats["uncovered"] == mcp_stats["uncovered"]
    )
    assert graph_stats["total"] == mcp_stats["total"] == 1


@pytest.mark.parametrize(
    "formulas, covered, trivial_lines",
    [
        (["true"], False, [2]),
        (["header_length > 0"], True, []),
        (["true", "header_length > 0"], True, [2]),
        (["true", "true"], False, [2, 3]),
    ],
)
async def test_the_matrix_subtracts_a_trivially_witnessed_requirement(
    formulas, covered, trivial_lines, tmp_path
):
    """The row keeps every tagged line; only the credit is taken away."""
    source = "#lang ivy1.7\n" + "".join(
        f"require {formula}; # [{REQ_ID}]\n" for formula in formulas
    )
    data = await _mcp_surface(source, tmp_path, "matrix")

    (row,) = data["matrix"]
    assert (row["id"], row["covered"]) == (REQ_ID, covered)
    assert [a["line"] for a in row["assertions"]] == [
        2 + offset for offset in range(len(formulas))
    ]
    assert (data["covered"], data["uncovered"]) == (int(covered), int(not covered))
    assert data["covered_raw"] == 1
    assert [site["line"] for site in data["trivial_assertions"]] == trivial_lines
    assert data["vacuous_requirements"] == ([] if covered else [REQ_ID])
