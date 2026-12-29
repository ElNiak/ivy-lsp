"""The model information's parts: a section's requirements and tagged lines, read once.

The model information is what an active workspace's model holds about one RFC
section's requirements. ``ivy_rfc`` assembles it; these tests read its parts
alone, each from the inputs one coverage call reads:

- a section's requirements are the ones whose ``section`` field is the section, exactly;
- a requirement record is coverage's matrix row plus its manifest entry's facts and the
  test entry points holding its lines; the MCP process joins its read-back and its link
  state and cuts its lists;
- each tagged line adds its trivial flag, assertion kind, declaration and code;
- a line whose tag names the section but no listed requirement is an unlisted line;
- a statement links to each requirement whose text contains it, or is contained in it,
  once whitespace is collapsed, case kept;
- every list is sorted whole before its cut, and every total counts the uncut list.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ivy_lsp.core.analysis.requirement_graph import RequirementGraph
from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
from ivy_lsp.mcp.tools.model_information import (
    cut_items,
    cut_records,
    join_records,
    link_states,
    requirement_records,
    section_requirements,
    statement_links,
    unlisted_lines,
)
from tests.helpers.session_requirements import (
    OPEN_TEXT,
    REQUIREMENTS,
    RFC,
    session_requirement,
    session_workspace,
)

pytestmark = pytest.mark.unit

STATES = {f"{RFC}:6.1:open": "linked", f"{RFC}:6.1:close": "no_match"}


_BUILT = object()


def _records(
    root,
    *,
    graph: object = _BUILT,
    read_back: frozenset[str] | set[str] | None = frozenset(),
    max_items=0,
    section="6.1",
):
    """The section's records on the two files, joined and cut as the MCP process does.

    *read_back* None: no stored index answered.
    """
    _session, _frame, _test, annotations, built = session_workspace(root)
    records = requirement_records(
        REQUIREMENTS,
        RFC,
        section,
        annotations,
        built if graph is _BUILT else graph,
    )
    joined = join_records(
        records,
        read_back=None if read_back is None else set(read_back),
        link_states=STATES,
    )
    return cut_records(joined, max_items)


def _by_id(records):
    return {r["id"]: r for r in records}


def _where(site):
    return (Path(site["file"]).name, site["line"], site["exact"])


class TestTheSectionsRequirements:
    def test_only_the_section_field_exactly_never_a_subsection(self):
        ids = [r.id for r in section_requirements(REQUIREMENTS, RFC, "6.1")]
        assert ids == [f"{RFC}:6.1:open", f"{RFC}:6.1:close"]

    def test_the_rfc_is_matched_however_it_is_spelled(self):
        for rfc in ("rfc4271", "RFC4271", "4271"):
            assert len(section_requirements(REQUIREMENTS, rfc, "6.1")) == 2, rfc
        assert section_requirements(REQUIREMENTS, "rfc9000", "6.1") == []


class TestTheRecords:
    def test_a_record_is_coverages_row_and_the_new_keys(self, tmp_path):
        records = _records(tmp_path)
        assert [r["id"] for r in records] == [f"{RFC}:6.1:open", f"{RFC}:6.1:close"]
        assert list(records[0]) == [
            "id",
            "rfc",
            "section",
            "level",
            "text",
            "covered",
            "assertions",
            "assertions_total",
            "layer",
            "testable",
            "note",
            "witness",
            "tests",
            "tests_total",
            "readback",
            "link_state",
        ]
        for site in records[0]["assertions"]:
            assert list(site) == [
                "file",
                "line",
                "exact",
                "trivial",
                "kind",
                "declaration",
                "code",
            ]

    def test_the_row_is_coverages_text_cut_and_covered(self, tmp_path):
        rows = _by_id(_records(tmp_path))
        assert rows[f"{RFC}:6.1:open"]["text"] == OPEN_TEXT[:120]
        assert rows[f"{RFC}:6.1:open"]["covered"] is True
        assert rows[f"{RFC}:6.1:open"]["rfc"] == "RFC4271"

    def test_the_manifest_facts_come_from_the_requirement_read_for_the_call(
        self, tmp_path
    ):
        *_built, graph = session_workspace(tmp_path)
        # The graph's own copy is older: a stale note must never reach the record.
        graph.rfc_requirements[f"{RFC}:6.1:open"] = session_requirement(
            f"{RFC}:6.1:open", "6.1", OPEN_TEXT, note="a stale note"
        )
        rows = _by_id(_records(tmp_path, graph=graph))
        opened, closed = rows[f"{RFC}:6.1:open"], rows[f"{RFC}:6.1:close"]
        assert (opened["layer"], opened["testable"], opened["note"]) == (
            "session",
            True,
            "opens first",
        )
        assert opened["witness"] == ""
        assert (closed["testable"], closed["witness"], closed["note"]) == (
            False,
            "runtime",
            "",
        )

    def test_assertions_sort_exact_first_then_file_and_line(self, tmp_path):
        rows = _by_id(_records(tmp_path))
        assert [_where(s) for s in rows[f"{RFC}:6.1:open"]["assertions"]] == [
            ("a_session.ivy", 8, True),
            ("b_frame.ivy", 4, True),
            ("a_session.ivy", 9, False),
        ]
        assert rows[f"{RFC}:6.1:open"]["assertions_total"] == 3

    def test_the_cut_keeps_the_first_items_and_the_uncut_totals(self, tmp_path):
        rows = _by_id(_records(tmp_path, max_items=1))
        opened = rows[f"{RFC}:6.1:open"]
        assert [_where(s) for s in opened["assertions"]] == [("a_session.ivy", 8, True)]
        assert opened["assertions_total"] == 3
        assert len(opened["tests"]) == 1 and opened["tests_total"] == 1

    def test_max_items_zero_cuts_nothing_and_each_total_is_its_lists_length(
        self, tmp_path
    ):
        for record in _records(tmp_path, max_items=0):
            assert record["assertions_total"] == len(record["assertions"])
            assert record["tests_total"] == len(record["tests"])

    def test_the_link_state_is_the_one_given(self, tmp_path):
        rows = _by_id(_records(tmp_path))
        assert rows[f"{RFC}:6.1:open"]["link_state"] == "linked"
        assert rows[f"{RFC}:6.1:close"]["link_state"] == "no_match"


class TestALinesFacts:
    def _site(self, records, rid, name, line):
        for site in _by_id(records)[rid]["assertions"]:
            if Path(site["file"]).name == name and site["line"] == line:
                return site
        raise AssertionError((rid, name, line))

    def test_a_tag_on_its_code_line_reads_its_node(self, tmp_path):
        site = self._site(_records(tmp_path), f"{RFC}:6.1:open", "a_session.ivy", 8)
        assert site["kind"] == "require"
        assert site["declaration"] == {"keyword": "before", "name": "open"}
        assert site["code"].strip() == "require s ~= t;"
        assert site["trivial"] is False

    def test_a_tag_above_its_code_reads_the_node_at_the_code_line(self, tmp_path):
        site = self._site(_records(tmp_path), f"{RFC}:6.1:close", "a_session.ivy", 11)
        assert site["kind"] == "require"
        assert site["declaration"] == {"keyword": "before", "name": "open"}
        assert site["code"].strip() == "require s ~= t;"

    def test_an_actions_own_body_reads_action_never_direct(self, tmp_path):
        site = self._site(_records(tmp_path), f"{RFC}:6.1:close", "b_frame.ivy", 2)
        assert site["declaration"] == {"keyword": "action", "name": "close"}

    def test_nodes_that_disagree_on_a_line_read_null(self, tmp_path):
        site = self._site(_records(tmp_path), f"{RFC}:6.1:open", "b_frame.ivy", 4)
        assert site["kind"] is None
        assert site["declaration"] == {"keyword": "before", "name": "open"}

    def test_a_line_with_no_node_reads_null(self, tmp_path):
        rows = _by_id(_records(tmp_path, section="8.1"))
        (site,) = rows[f"{RFC}:8.1"]["assertions"]
        assert (site["kind"], site["declaration"]) == (None, None)
        assert site["code"].strip().startswith("relation seen")

    def test_trivial_is_coverages_verdict_on_the_code(self, tmp_path):
        rows = _by_id(_records(tmp_path, section="6.2"))
        (site,) = rows[f"{RFC}:6.2"]["assertions"]
        assert site["trivial"] is True
        assert rows[f"{RFC}:6.2"]["covered"] is False

    def test_no_graph_reads_null_kind_declaration_and_tests(self, tmp_path):
        rows = _by_id(_records(tmp_path, graph=None))
        opened = rows[f"{RFC}:6.1:open"]
        assert all(s["kind"] is None for s in opened["assertions"])
        assert all(s["declaration"] is None for s in opened["assertions"])
        assert (opened["tests"], opened["tests_total"]) == (None, None)


class TestTheTests:
    def test_only_test_entry_points_never_a_harness(self, tmp_path):
        rows = _by_id(_records(tmp_path))
        assert [Path(p).name for p in rows[f"{RFC}:6.1:open"]["tests"]] == [
            "t_server_test.ivy"
        ]

    def test_a_requirement_with_no_line_reads_an_empty_list(self, tmp_path):
        (record,) = _records(tmp_path, section="9.1")
        assert (record["tests"], record["tests_total"]) == ([], 0)
        assert (record["assertions"], record["covered"]) == ([], False)
        assert record["assertions_total"] == 0

    def test_a_graph_without_test_scopes_reads_null(self, tmp_path):
        for graph in (RequirementGraph(), ScopedRequirementModel()):
            rows = _by_id(_records(tmp_path, graph=graph))
            assert rows[f"{RFC}:6.1:open"]["tests"] is None, type(graph).__name__
            assert rows[f"{RFC}:6.1:open"]["tests_total"] is None


class TestTheReadback:
    def test_true_when_a_record_names_it_false_when_none_does(self, tmp_path):
        rows = _by_id(_records(tmp_path, read_back={f"{RFC}:6.1:open"}))
        assert rows[f"{RFC}:6.1:open"]["readback"] is True
        assert rows[f"{RFC}:6.1:close"]["readback"] is False

    def test_false_when_the_index_answers_and_no_record_names_any(self, tmp_path):
        for record in _records(tmp_path, read_back=set()):
            assert record["readback"] is False, record["id"]

    def test_null_when_no_stored_index_answers(self, tmp_path):
        rows = _by_id(_records(tmp_path, read_back=None))
        assert rows[f"{RFC}:6.1:open"]["readback"] is None


class TestTheUnlistedLines:
    def test_a_tag_naming_the_section_and_no_listed_requirement(self, tmp_path):
        *_files, annotations, graph = session_workspace(tmp_path)
        lines = unlisted_lines(REQUIREMENTS, RFC, "6.1", annotations, graph)
        (line,) = lines
        assert (Path(line["file"]).name, line["line"]) == ("b_frame.ivy", 5)
        assert line["tags"] == [f"{RFC}:6.1:retired"]
        assert list(line) == [
            "file",
            "line",
            "tags",
            "trivial",
            "kind",
            "declaration",
            "code",
        ]

    def test_a_subsections_tag_shows_in_its_own_section_only(self, tmp_path):
        *_files, annotations, graph = session_workspace(tmp_path)
        lines = unlisted_lines(REQUIREMENTS, RFC, "6.1.2", annotations, graph)
        assert [ln["tags"] for ln in lines] == [[f"{RFC}:6.1.2:gone"]]

    def test_another_rfcs_tag_is_never_unlisted_here(self, tmp_path):
        *_files, annotations, graph = session_workspace(tmp_path)
        for section in ("6.1", "6.1.2"):
            lines = unlisted_lines(REQUIREMENTS, RFC, section, annotations, graph)
            assert all("rfc9000" not in t for ln in lines for t in ln["tags"])

    def test_on_a_protocol_listing_none_every_tag_of_the_section_is_unlisted(
        self, tmp_path
    ):
        *_files, annotations, graph = session_workspace(tmp_path)
        lines = unlisted_lines([], RFC, "6.1", annotations, graph)
        assert len(lines) == 6
        assert [(Path(ln["file"]).name, ln["line"]) for ln in cut_items(lines, 2)] == [
            ("a_session.ivy", 8),
            ("a_session.ivy", 9),
        ]


class TestTheLinks:
    LISTED = [
        session_requirement(f"{RFC}:1", "6.1", OPEN_TEXT),
        session_requirement(f"{RFC}:2", "6.1", "A speaker   MUST\nclose the session."),
        session_requirement(f"{RFC}:3", "6.1", "No keyword at all here."),
    ]

    def test_containment_either_way_whitespace_collapsed_case_kept(self):
        links = statement_links(
            [
                "A BGP speaker MUST open the session before it sends any UPDATE"
                " message,",
                "A speaker MUST close the session.",
                "a speaker must close the session.",
                "Before anything, A speaker MUST close the session. Then it stops.",
            ],
            self.LISTED,
        )
        assert links == [[f"{RFC}:1"], [f"{RFC}:2"], [], [f"{RFC}:2"]]

    def test_the_full_text_past_120_characters_is_linked(self):
        tail = "MUST keep it open while routes are exchanged with the peer."
        assert OPEN_TEXT.index(tail) > 60
        assert statement_links([tail], self.LISTED) == [[f"{RFC}:1"]]

    def test_no_link_to_a_requirement_outside_the_call(self):
        assert statement_links(["A speaker MUST close the session."], []) == [[]]

    def test_each_link_state(self):
        links = [[f"{RFC}:1"]]
        assert link_states(self.LISTED, links) == {
            f"{RFC}:1": "linked",
            f"{RFC}:2": "no_match",
            f"{RFC}:3": "no_keyword",
        }

    def test_an_empty_section_reads_no_match_unless_no_keyword(self):
        assert link_states(self.LISTED, []) == {
            f"{RFC}:1": "no_match",
            f"{RFC}:2": "no_match",
            f"{RFC}:3": "no_keyword",
        }
