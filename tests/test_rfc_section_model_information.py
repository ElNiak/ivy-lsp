"""ivy_rfc's section reply carries the model information, read in the MCP process.

With ``analyze`` and an active workspace, a section call adds
``model_information``: the section's requirements as the workspace's model holds
them, read as one ``ivy_coverage`` call reads, with each normative statement's
``links``. These tests call the tool through the MCP app over a temporary tree:

- a group's block lists the section's requirements, cut at ``max_items`` with
  their totals, and names where it was read (``route`` local, the reason no
  Language Server read it, the graph the MCP process read);
- on the light build a group's block has no test entry points, and a test
  workspace's block is withheld;
- the block is withheld for shapes it does not read (several protocol folders,
  several tests) and left out while the model or the requirement graph is not
  ready, the RFC half answering PASS;
- the outcome is INCOMPLETE while the reading's files are not all analysed, PASS
  with the requirements as evidence otherwise, and PASS with an RFC reply's own
  evidence when nothing is covered;
- with no workspace, the reply is the one served before.

What a client reads is the reply's text, its body cut at ``max_result_chars``
after the header: the block comes first, as one table with a reading line above
it; and a section reply whose text leaves part of its result out keeps the whole
result, before ``max_items``, as a preserved output in the home of the protocol
the call names, which the header's Preserved line names.
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from ivy_lsp.core.analysis.requirement_graph import RequirementGraph
from ivy_lsp.core.indexer.workspace_indexer import DeepIndexWindow
from ivy_lsp.core.workspace.active_workspace import ActiveWorkspace
from ivy_lsp.core.workspace.context import StalenessInfo
from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.observability.session import (
    pin_session_id,
    reset_session_logger,
    reset_session_pin,
)
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.model_builder import build_requirement_graph
from ivy_lsp.mcp.tools import DESCRIPTION_BUDGET, preserved
from tests.helpers.bgp_section_tree import (
    BGP,
    CHECK,
    NOTIFY,
    OPTIONAL,
    RFC,
    RULES,
    SILENT,
    SUBCODE,
    TESTS,
    UNSCOPED_TEST,
    UPDATE,
    tagged_source,
)
from tests.helpers.rfc_section_call import (
    app_and_context,
    as_a_client,
    body_of,
    header_of,
    kept_result,
    preserved_store,
    section_result,
    section_text,
    set_workspace,
    stored_section_graph,
    tool_result,
    tool_text,
)

pytestmark = pytest.mark.unit


def _stated(data: dict) -> list:
    """What a section reply states: its warnings, then its outcome's detail.

    The last warning is the outcome's detail, which the reply header states, so
    the result says it there once.
    """
    detail = (data.get("outcome") or {}).get("detail")
    return [*data.get("warnings", []), *([detail] if detail else [])]


# No Language Server is held here, so every block is read in the MCP process,
# and says why (the delegated route is tests/test_rfc_section_split_route.py's).
REASON = "no Language Server on this session's route"

LISTED = [NOTIFY, SUBCODE, SILENT, OPTIONAL, *RULES]
assert len(LISTED) == 14


@pytest.fixture
def root(bgp_section_tree):
    """The bgp tree, under the name the tests here read it by."""
    return bgp_section_tree


@pytest.fixture(autouse=True)
def _config_read_again():
    """Each test reads the configuration from its own environment."""
    yield
    reset_config()


TABLE_HEAD = "| id | level | layer | covered | link | assertions | tests | read-back |"
LEFT_OUT = (
    "Each requirement's text, testable, note and witness, each line's site, kind, "
    "declaration and code, the test lists and the unlisted lines are not shown "
    "here: the Preserved line above names the file that holds them, or else the "
    "reply's closing line does."
)


def _records(data: dict) -> dict[str, dict]:
    return {r["id"]: r for r in data["model_information"]["requirements"]}


def _names(paths) -> list[str]:
    return [Path(p).name for p in paths]


# ---------------------------------------------------------------------------
# A group's block, read from the stored merge
# ---------------------------------------------------------------------------


class TestAGroupsBlock:
    async def test_the_section_lists_every_requirement_cut_at_four_with_totals(
        self, root
    ):
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")
        data = await section_result(app)
        block = data["model_information"]
        assert [r["id"] for r in block["requirements"]] == LISTED
        notify = _records(data)[NOTIFY]
        assert len(notify["assertions"]) == 4
        assert notify["assertions_total"] == 6
        assert len(notify["tests"]) == 4
        assert notify["tests_total"] == 10
        assert _names(notify["tests"]) == [f"bgp_test_{i}.ivy" for i in range(4)]
        assert len(block["unlisted"]) == 4
        assert block["unlisted_total"] == 6

    async def test_max_items_zero_lists_every_item(self, root):
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")
        data = await section_result(app, max_items=0)
        notify = _records(data)[NOTIFY]
        assert len(notify["assertions"]) == 6
        assert len(notify["tests"]) == 10
        assert len(data["model_information"]["unlisted"]) == 6

    async def test_a_negative_max_items_reads_as_zero(self, root):
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")
        notify = _records(await section_result(app, max_items=-1))[NOTIFY]
        assert len(notify["assertions"]) == 6
        assert len(notify["tests"]) == 10

    async def test_the_graph_is_named_by_its_build_not_by_its_test_scopes(self, root):
        app, _ctx = app_and_context(root, stored_section_graph(root, scopes=False))
        await set_workspace(app, group="bgp")
        block = (await section_result(app))["model_information"]
        assert block["graph"] == "stored_indexes"
        assert _records({"model_information": block})[NOTIFY]["tests"] is None

    async def test_the_block_names_where_it_was_read(self, root):
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")
        block = (await section_result(app))["model_information"]
        assert list(block)[:4] == ["route", "reason", "graph", "skipped_protocols"]
        assert block["route"] == "local"
        assert block["reason"] == REASON
        assert block["graph"] == "stored_indexes"
        assert block["skipped_protocols"] == []
        assert block["scope_reading"]["read_as"] == "protocol"
        assert block["scope_reading"]["path"] == BGP
        assert block["selection"] == {
            "active_group": "bgp",
            "active_tests": [],
            "granularity": "protocol",
            "roles": "",
        }
        assert set(block) >= {"analysed", "index_freshness", "model_state"}

    async def test_the_block_is_read_when_the_groups_folder_is_a_link(self, root):
        real = root / "specs/bgp_src"
        real.parent.mkdir()
        (root / BGP).rename(real)
        (root / BGP).symlink_to(real)
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")

        data = await section_result(app)

        assert "model_information" in data, _stated(data)
        block = data["model_information"]
        assert block["scope_reading"]["path"] == BGP
        assert [r["id"] for r in block["requirements"]] == LISTED

    async def test_a_group_linked_out_of_the_workspace_keeps_the_section(self, root):
        """The block reads no folder outside the workspace; the RFC's text stays."""
        real = root.parent / "specs/bgp_src"
        real.parent.mkdir()
        (root / BGP).rename(real)
        (root / BGP).symlink_to(real)
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")

        data = await section_result(app)

        assert data["text"]
        assert "model_information" not in data
        assert _stated(data) == [
            f"The model information is withheld: {BGP} leads out of the workspace, "
            f"to {real}, and this reading of one protocol takes no folder outside it."
        ]

    async def test_a_requirement_carries_its_manifest_entry_and_its_lines_facts(
        self, root
    ):
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")
        notify = _records(await section_result(app))[NOTIFY]
        assert notify["note"] == "Checked on receipt."
        assert notify["witness"] == "runtime"
        assert notify["covered"] is True
        site = notify["assertions"][0]
        assert site["exact"] is True
        assert site["kind"] == "require"
        assert site["declaration"] == {"keyword": "before", "name": "recv"}
        assert site["code"].strip().startswith("require m ~= n;")

    async def test_each_statement_links_the_requirements_it_contains_or_is_in(
        self, root
    ):
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")
        data = await section_result(app)
        assert [s["links"] for s in data["normative_statements"]] == [
            [NOTIFY],
            [SUBCODE],
            [],
        ]
        states = {rid: r["link_state"] for rid, r in _records(data).items()}
        assert states[NOTIFY] == states[SUBCODE] == "linked"
        assert states[SILENT] == "no_match"
        assert states[OPTIONAL] == "no_keyword"

    async def test_the_outcome_is_pass_with_the_requirements_as_evidence(self, root):
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")
        data = await section_result(app)
        covered = sum(r["covered"] for r in data["model_information"]["requirements"])
        assert covered == 2
        outcome = data["outcome"]
        assert outcome["tool"] == "ivy_rfc"
        assert outcome["status"] == _outcome.PASS
        evidence = outcome["evidence"]
        assert evidence["kind"] == "requirements"
        assert evidence["evaluated"] == evidence["discharged"] == 2
        assert evidence["skipped"] == 12

    async def test_a_test_workspace_reads_its_test_scope(self, root):
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, relative_path=TESTS[0])
        block = (await section_result(app))["model_information"]
        assert block["scope_reading"]["read_as"] == "test_scope"
        assert block["selection"]["granularity"] == "test"
        assert block["selection"]["active_tests"] == [TESTS[0]]

    @pytest.mark.parametrize(
        "name",
        [TESTS[0], "bgp/bgp_tests/bgp_test_0.ivy", "./bgp/bgp_tests/bgp_test_0.ivy"],
    )
    async def test_a_test_is_found_from_any_working_directory(
        self, root, tmp_path_factory, monkeypatch, name
    ):
        """A test named from the root sets its scope wherever the server runs."""
        monkeypatch.chdir(tmp_path_factory.mktemp("elsewhere"))
        app, ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, relative_path=name)
        assert ctx.active_workspace.active_layers == {"bgp"}
        assert ctx.active_workspace.active_tests == [name]
        block = (await section_result(app))["model_information"]
        assert block["scope_reading"]["read_as"] == "test_scope"
        assert NOTIFY in {r["id"] for r in block["requirements"]}


# ---------------------------------------------------------------------------
# A deep index that ended early
# ---------------------------------------------------------------------------


def _finished_window(reread: int) -> DeepIndexWindow:
    """The window of a deep index that read *reread* of its two files and ended."""
    files = frozenset(TESTS[:2])
    return DeepIndexWindow(
        run=1, open=False, files=files, attempted=files, reread=reread, of=2
    )


class TestADeepIndexThatEndedEarly:
    """Each requirement's tests, and a test's reading, rest on the files it read."""

    @pytest.mark.parametrize(
        "selection", [{"group": "bgp"}, {"relative_path": TESTS[0]}]
    )
    async def test_the_block_says_so(self, root, selection):
        app, ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, **selection)
        ctx.get_deep_index_window = lambda: _finished_window(1)
        data = await section_result(app)
        block = data["model_information"]
        assert block["deep_index_ended_early"] == {"reread": 1, "of": 2}
        assert "deep_index_ended_early" not in data

    async def test_a_tests_reading_that_lists_no_requirement_says_so(self, root):
        app, ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, relative_path=TESTS[0])
        ctx.get_deep_index_window = lambda: _finished_window(1)
        data = await tool_result(
            app, "ivy_rfc", mode="section", number="4271", section="6"
        )
        block = data["model_information"]
        assert block["requirements"] == []
        assert block["deep_index_ended_early"] == {"reread": 1, "of": 2}

    async def test_a_group_block_that_lists_no_requirement_rests_on_no_test_scope(
        self, root
    ):
        app, ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")
        ctx.get_deep_index_window = lambda: _finished_window(1)
        data = await tool_result(
            app, "ivy_rfc", mode="section", number="4271", section="6"
        )
        assert "deep_index_ended_early" not in data["model_information"]

    @pytest.mark.parametrize("ended", ["before", "after"])
    async def test_an_early_end_is_said_on_either_side_of_the_reading(
        self, root, ended
    ):
        """A Re-index starts, or the run ends, between the graph and the note."""
        graph = stored_section_graph(root)
        app, ctx = app_and_context(root, graph)
        await set_workspace(app, group="bgp")
        early = _finished_window(1)
        running = replace(early, open=True)
        windows = [early, running] if ended == "before" else [running, early]
        ctx.get_deep_index_window = lambda: windows[0]

        async def _graph(timeout: float = 0.0):
            windows[0] = windows[1]
            return graph

        ctx.get_req_graph_or_none = _graph

        block = (await section_result(app))["model_information"]

        assert windows[0] is windows[1]
        assert block["deep_index_ended_early"] == {"reread": 1, "of": 2}

    async def test_a_run_that_read_every_file_carries_no_note(self, root):
        app, ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")
        ctx.get_deep_index_window = lambda: _finished_window(2)
        assert (
            "deep_index_ended_early"
            not in (await section_result(app))["model_information"]
        )

    async def test_the_line_stands_once_under_the_reading_line(self, root, monkeypatch):
        app, ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")
        ctx.get_deep_index_window = lambda: _finished_window(1)
        as_a_client(monkeypatch)
        lines = body_of(await section_text(app)).split("\n")
        line = (
            "**Deep index ended early**: 1 of 2 test entry points and "
            "verification harnesses re-read"
        )
        assert lines[2].startswith("Read as protocol ")
        assert lines[3] == line
        assert lines.count(line) == 1


# ---------------------------------------------------------------------------
# The light build
# ---------------------------------------------------------------------------


class TestTheLightBuild:
    async def test_a_groups_block_carries_no_test_entry_points(self, root):
        app, _ctx = app_and_context(root)
        await set_workspace(app, group="bgp")
        block = (await section_result(app))["model_information"]
        assert block["graph"] == "light_build"
        # No index was ever built here, so no protocol's graph could be taken.
        assert block["skipped_protocols"] == ["bgp", "quic"]
        notify = {r["id"]: r for r in block["requirements"]}[NOTIFY]
        assert notify["tests"] is None
        assert notify["tests_total"] is None
        assert notify["assertions_total"] == 6

    async def test_a_test_workspaces_block_is_withheld_naming_the_reason(self, root):
        app, _ctx = app_and_context(root)
        await set_workspace(app, relative_path=TESTS[0])
        data = await section_result(app)
        assert "model_information" not in data
        assert (
            "The model information is withheld: a test workspace is read through its "
            "test scope, and the MCP process's light build holds none "
            f"({REASON})"
        ) in _stated(data)
        assert all(s["links"] is None for s in data["normative_statements"])
        assert data["outcome"]["status"] == _outcome.PASS
        assert data["outcome"]["evidence"]["kind"] == "none"

    def test_the_fallback_names_the_protocols_the_merge_skipped(self, root):
        index = SimpleNamespace(
            requirement_graph=RequirementGraph(),
            staleness=StalenessInfo("stale_major", 0, 0),
            manifest={},
            index_dir=str(root / BGP / ".ivy-index"),
        )
        context = SimpleNamespace(
            has_index=lambda: True, protocol_indexes={"bgp": index}
        )
        graph = build_requirement_graph(
            str(root),
            [UPDATE, CHECK],
            None,
            [],
            frozenset(),
            workspace_context=context,
        )
        assert graph.built_from == "light_build"
        # bgp's stored index is out of date, and quic has none.
        assert list(graph.skipped_protocols) == ["bgp", "quic"]

    def test_the_stored_merge_names_itself_and_stores_neither_name(self, root):
        graph = stored_section_graph(root)
        assert graph.built_from == "stored_indexes"
        assert list(graph.skipped_protocols) == []
        state = graph.__getstate__()
        assert "built_from" not in state
        assert "skipped_protocols" not in state


# ---------------------------------------------------------------------------
# Withheld and left out
# ---------------------------------------------------------------------------


class TestWithheldAndLeftOut:
    async def test_a_group_over_two_protocol_folders_is_withheld(self, root):
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="both")
        data = await section_result(app)
        assert "model_information" not in data
        assert (
            "The model information is withheld: the active group's files lie under 2 "
            "protocol folders (bgp, quic), and it reads one."
        ) in _stated(data)
        assert all(s["links"] is None for s in data["normative_statements"])

    async def test_a_workspace_of_two_tests_is_withheld(self, root):
        app, ctx = app_and_context(root, stored_section_graph(root))
        ctx.active_workspace = ActiveWorkspace(
            active_group="bgp",
            active_layers={"bgp"},
            active_tests=[TESTS[0], TESTS[1]],
            granularity="test",
            set_by="explicit",
        )
        data = await section_result(app)
        assert "model_information" not in data
        assert (
            "The model information is withheld: the active workspace holds 2 test "
            "files, and it reads one."
        ) in _stated(data)

    async def test_a_test_with_no_scope_on_the_stored_merge_is_withheld(self, root):
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, relative_path=UNSCOPED_TEST)
        data = await section_result(app)
        assert "model_information" not in data
        (warning,) = [w for w in _stated(data) if w.startswith("The model information")]
        assert warning.startswith("The model information is withheld: ")
        assert UNSCOPED_TEST in warning
        assert data["outcome"]["status"] == _outcome.PASS

    async def test_a_model_not_ready_leaves_the_block_out(self, root):
        app, ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")
        ctx.get_model_status = lambda: {"state": "building"}
        data = await section_result(app)
        assert "model_information" not in data
        assert (
            "The model information is left out: the semantic model is not ready "
            "(building)."
        ) in _stated(data)
        assert all(s["links"] is None for s in data["normative_statements"])
        assert data["outcome"]["status"] == _outcome.PASS
        assert data["text"]

    async def test_a_requirement_graph_not_ready_leaves_the_block_out(self, root):
        app, ctx = app_and_context(root)
        await set_workspace(app, group="bgp")

        async def no_graph(timeout: float = 0.0):
            return None

        ctx.get_req_graph_or_none = no_graph
        ctx.get_req_graph_status = lambda: {"state": "building"}
        data = await section_result(app)
        assert "model_information" not in data
        assert (
            "The model information is left out: the requirement graph is not ready "
            "(still building)."
        ) in _stated(data)
        assert all(s["links"] is None for s in data["normative_statements"])
        assert data["outcome"]["status"] == _outcome.PASS


# ---------------------------------------------------------------------------
# The outcome
# ---------------------------------------------------------------------------


class TestTheOutcome:
    async def test_files_not_yet_analysed_answer_incomplete_with_the_rfc_half_whole(
        self, root
    ):
        app, ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")
        read = ctx.read_analysis_record

        def one_file_short(files, tier):
            record = dict(read(files, tier))
            files = list(files)
            record["of"] = len(files)
            record["unanalysed"] = files[:1]
            record.setdefault("phase", "idle")
            return record

        ctx.read_analysis_record = one_file_short
        data = await section_result(app)
        assert data["outcome"]["status"] == _outcome.INCOMPLETE
        assert data["outcome"]["reason"] == "still_computing"
        assert data["outcome"]["partial"] is True
        analysed = data["model_information"]["analysed"]
        assert analysed["files"] == analysed["of"] - 1
        assert len(data["normative_statements"]) == 3
        assert data["text"]

    async def test_nothing_covered_keeps_an_rfc_replys_evidence(self, root):
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")
        data = await tool_result(
            app, "ivy_rfc", mode="section", number="4271", section="6.4"
        )
        assert [r["id"] for r in data["model_information"]["requirements"]] == [
            f"{RFC}:6.4:reply"
        ]
        outcome = data["outcome"]
        assert outcome["status"] == _outcome.PASS
        assert outcome["evidence"]["kind"] == "none"
        assert outcome["evidence"]["evaluated"] == 1

    async def test_the_demotion_log_names_ivy_rfc(self, root, caplog):
        # subcode's one exact site is `require true`, so coverage's rule demotes it.
        (root / CHECK).write_text(tagged_source(["subcode"], trivial_at=0))
        (root / UPDATE).write_text(tagged_source(["notify"]))
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")
        with caplog.at_level(
            logging.INFO, logger="ivy_lsp.core.semantic.rfc_annotations"
        ):
            await section_result(app)
        demotions = [
            r.getMessage() for r in caplog.records if "demoted" in r.getMessage()
        ]
        assert demotions
        assert all(m.startswith("ivy_rfc:") for m in demotions)


# ---------------------------------------------------------------------------
# What does not change, and the description
# ---------------------------------------------------------------------------


class TestWhatStays:
    async def test_with_no_workspace_the_reply_is_todays(self, root):
        app, _ctx = app_and_context(root, stored_section_graph(root))
        data = await section_result(app)
        assert "model_information" not in data
        assert all("links" not in s for s in data["normative_statements"])
        assert "warnings" not in data
        # The handler sets no outcome of its own, so safe_tool's floor answers
        # as before (raw JSON mode returns the handler's dict before the floor).
        assert "outcome" not in data

    async def test_without_analyze_the_reply_is_todays(self, root):
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")
        data = await section_result(app, analyze=False)
        assert "model_information" not in data
        assert "normative_statements" not in data

    async def test_get_mode_is_unchanged_by_a_workspace(self, root):
        app, _ctx = app_and_context(root, stored_section_graph(root))
        before = await tool_result(app, "ivy_rfc", mode="get", number="4271")
        await set_workspace(app, group="bgp")
        after = await tool_result(app, "ivy_rfc", mode="get", number="4271")
        for data in (before, after):
            data.pop("_context", None)
        assert after == before

    async def test_no_raw_json_reply_and_no_get_reply_carries_a_preserved_output(
        self, root
    ):
        # A raw JSON reply is the whole dict, uncut: it leaves nothing out.
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")
        assert "preserved_output" not in await section_result(app, protocol="bgp")
        get = await tool_result(
            app, "ivy_rfc", mode="get", number="4271", protocol="bgp"
        )
        assert "preserved_output" not in get
        assert not preserved_store(root).exists()

    async def test_a_get_reply_reads_as_before_whatever_the_workspace(
        self, root, monkeypatch
    ):
        app, _ctx = app_and_context(root, stored_section_graph(root))
        as_a_client(monkeypatch, cut=300)
        before = await tool_text(
            app, "ivy_rfc", mode="get", number="4271", protocol="bgp"
        )
        monkeypatch.setenv("IVY_LSP_RAW_JSON", "1")
        reset_config()
        await set_workspace(app, group="bgp")
        as_a_client(monkeypatch, cut=300)
        after = await tool_text(
            app, "ivy_rfc", mode="get", number="4271", protocol="bgp"
        )
        assert body_of(after) == body_of(before)
        assert "preserved_output" not in header_of(after)
        assert "Model information" not in after

    async def test_an_error_reply_reads_as_an_error(self, root, monkeypatch):
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")
        as_a_client(monkeypatch)
        text = await tool_text(app, "ivy_rfc", mode="section", number="4271")
        assert "**Error** -- 'section' is required for mode='section'." in text
        assert "Model information" not in text


# ---------------------------------------------------------------------------
# What a client reads: the table first, and the whole result kept
# ---------------------------------------------------------------------------


class TestTheTable:
    async def test_the_block_comes_first_as_one_table(self, root, monkeypatch):
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")
        as_a_client(monkeypatch)
        body = body_of(await section_text(app, protocol="bgp"))
        assert body.startswith("### Model information\n")
        rows = [line for line in body.split("\n") if line.startswith("| rfc4271:6.3:")]
        assert [row.split(" | ")[0][2:] for row in rows] == LISTED
        assert TABLE_HEAD in body
        assert body.index(TABLE_HEAD) < body.index("### text")
        assert body.index(TABLE_HEAD) < body.index("### normative_statements")
        # The call's model build bootstraps bgp's stored index, and the read-back is
        # read from the layout: an index with no record.
        assert f"| {NOTIFY} | MUST | message | yes | linked | 6 | 10 | no |" in rows
        assert f"| {SILENT} | MUST | message | no | no_match | 0 | 0 | no |" in rows
        assert "Unlisted lines: 6" in body

    async def test_no_lines_facts_and_no_manifest_text_reach_the_text(
        self, root, monkeypatch
    ):
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")
        as_a_client(monkeypatch)
        body = body_of(await section_text(app, protocol="bgp"))
        assert "require m ~= n" not in body
        assert "bgp_test_" not in body
        assert "Checked on receipt." not in body
        assert "Rule 0 MUST hold" not in body
        assert body.count(LEFT_OUT) == 1
        assert body.index(LEFT_OUT) < body.index("### text")

    async def test_the_reading_line_names_what_was_read(self, root, monkeypatch):
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")
        block = (await section_result(app))["model_information"]
        as_a_client(monkeypatch)
        body = body_of(await section_text(app))
        reading, analysed = block["scope_reading"], block["analysed"]
        assert body.split("\n")[2] == (
            f"Read as protocol `{BGP}` ({reading['files']} files, "
            f"{analysed['files']} of {analysed['of']} analysed); graph "
            f"stored_indexes; index {block['index_freshness']}; model "
            f"{block['model_state']}; read in the MCP process: {REASON}."
        )

    async def test_the_reading_line_names_the_protocols_the_merge_skipped(
        self, root, monkeypatch
    ):
        index = SimpleNamespace(
            requirement_graph=RequirementGraph(),
            staleness=StalenessInfo("stale_major", 0, 0),
            manifest={},
            index_dir=str(root / BGP / ".ivy-index"),
        )
        context = SimpleNamespace(
            has_index=lambda: True, protocol_indexes={"bgp": index}
        )
        graph = build_requirement_graph(
            str(root), [UPDATE, CHECK], None, [], frozenset(), workspace_context=context
        )
        app, _ctx = app_and_context(root, graph)
        await set_workspace(app, group="bgp")
        as_a_client(monkeypatch)
        body = body_of(await section_text(app))
        assert "; graph light_build (skipped: bgp, quic); " in body.split("\n")[2]

    async def test_a_section_listing_nothing_says_so_and_leaves_nothing_out(
        self, root, monkeypatch
    ):
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")
        as_a_client(monkeypatch)
        text = await section_text(app, section="6", protocol="bgp")
        body = body_of(text)
        assert body.startswith("### Model information\n")
        assert "No requirement of the manifests lists this section." in body
        assert "Unlisted lines: 0" in body
        assert TABLE_HEAD not in body
        assert LEFT_OUT not in body
        assert "preserved_output" not in header_of(text)
        assert not preserved_store(root).exists()


class TestTheWholeResultKept:
    async def test_a_cut_reply_keeps_its_whole_result_before_max_items(
        self, root, monkeypatch
    ):
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")
        as_a_client(monkeypatch, cut=600)
        text = await section_text(app, protocol="bgp")
        assert "\n\n---\n*Cut at 600 of " in text
        assert text.endswith("The whole result is the preserved output named above.*")
        pointer = header_of(text)["preserved_output"]
        assert pointer["path"].endswith(pointer["digest"])
        kept = kept_result(root, pointer)
        assert "preserved_output" not in kept
        block = kept["model_information"]
        notify = {r["id"]: r for r in block["requirements"]}[NOTIFY]
        assert len(notify["assertions"]) == notify["assertions_total"] == 6
        assert len(notify["tests"]) == notify["tests_total"] == 10
        assert notify["note"] == "Checked on receipt."
        assert len(block["unlisted"]) == block["unlisted_total"] == 6
        assert kept["outcome"]["status"] == _outcome.PASS

    async def test_an_uncut_reply_listing_requirements_is_kept_too(
        self, root, monkeypatch
    ):
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")
        as_a_client(monkeypatch)
        text = await section_text(app, protocol="bgp")
        assert "Cut at" not in text
        kept = kept_result(root, header_of(text)["preserved_output"])
        notify = {r["id"]: r for r in kept["model_information"]["requirements"]}
        assert len(notify[NOTIFY]["assertions"]) == 6

    async def test_max_items_zero_keeps_the_same_bytes(self, root, monkeypatch):
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")
        as_a_client(monkeypatch)
        cut = header_of(await section_text(app, protocol="bgp"))["preserved_output"]
        whole = header_of(await section_text(app, protocol="bgp", max_items=0))
        assert whole["preserved_output"]["digest"] == cut["digest"]

    async def test_with_no_protocol_the_preserved_line_says_why(
        self, root, monkeypatch
    ):
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")
        as_a_client(monkeypatch)
        text = await section_text(app)
        assert header_of(text)["preserved_output"] == preserved.REASON_NO_PROTOCOL
        assert LEFT_OUT in body_of(text)
        assert not preserved_store(root).exists()

    async def test_with_no_workspace_a_cut_whole_goes_to_the_session_folder(
        self, root, monkeypatch, tmp_path
    ):
        # With no workspace nothing reaches the
        # preserved store, and a cut reply's whole goes to the Session folder.
        monkeypatch.setenv("IVY_OBSERVABILITY_DIR", str(tmp_path / "obs"))
        app, _ctx = app_and_context(root, stored_section_graph(root))
        as_a_client(monkeypatch, cut=300)
        reset_session_logger()
        reset_session_pin()
        pin_session_id("rfc-no-workspace")
        try:
            text = await section_text(app, protocol="bgp")
        finally:
            reset_session_pin()
            reset_session_logger()
        assert "\n\n---\n*Cut at 300 of " in text
        folder = tmp_path / "obs" / "sessions" / "rfc-no-workspace"
        (whole,) = folder.glob("ivy_rfc-result-*.json")
        assert text.endswith(
            f"The whole result: `{whole}` ({whole.stat().st_size} bytes, JSON).*"
        )
        assert json.loads(whole.read_text())["text"]
        assert "preserved_output" not in header_of(text)
        assert "Model information" not in text
        assert not preserved_store(root).exists()

    async def test_a_reply_left_out_but_cut_is_kept_without_a_block(
        self, root, monkeypatch
    ):
        app, ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")
        ctx.get_model_status = lambda: {"state": "building"}
        as_a_client(monkeypatch, cut=300)
        text = await section_text(app, protocol="bgp")
        kept = kept_result(root, header_of(text)["preserved_output"])
        assert "model_information" not in kept
        assert kept["text"]

    async def test_a_protocol_that_is_no_identifier_is_refused(self, root):
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")
        data = await section_result(app, protocol="../bgp")
        assert data["success"] is False
        assert "protocol" in data["message"]
        assert not preserved_store(root).exists()

    async def test_a_section_of_untagged_requirements_is_kept(self, root, monkeypatch):
        # 6.4 lists one requirement with no tagged line and no test: the table
        # still leaves its text, testable, note and witness out.
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")
        as_a_client(monkeypatch)
        text = await section_text(app, section="6.4", protocol="bgp")
        assert "Cut at" not in text
        kept = kept_result(root, header_of(text)["preserved_output"])
        (record,) = kept["model_information"]["requirements"]
        assert record["assertions_total"] == record["tests_total"] == 0
        assert record["text"] == "A peer MUST NOT reply to a NOTIFICATION."

    def test_ivy_rfc_is_no_preserving_tool(self):
        # PRESERVING_TOOLS means every run is kept, and a delegator stamps a
        # member's reply that lacks the field: ivy_rfc keeps only a reply whose
        # text leaves part of it out, from its own handler.
        assert "ivy_rfc" not in preserved.PRESERVING_TOOLS


class TestTheBodyCut:
    def test_a_body_is_cut_only_past_max_result_chars(self, monkeypatch):
        from ivy_lsp.mcp.tools import body_is_cut

        monkeypatch.setenv("IVY_LSP_MAX_RESULT_CHARS", "10")
        reset_config()
        assert not body_is_cut("x" * 10)
        assert body_is_cut("x" * 11)
        monkeypatch.setenv("IVY_LSP_MAX_RESULT_CHARS", "0")
        reset_config()
        assert not body_is_cut("x" * 100_000)


class TestTheDescription:
    async def test_the_description_holds_the_ruled_texts_within_the_budget(self, root):
        app, _ctx = app_and_context(root)
        (tool,) = [t for t in await app.list_tools() if t.name == "ivy_rfc"]
        description = tool.description
        assert len(description) <= DESCRIPTION_BUDGET
        assert (
            "- section: extract one section with optional normative analysis → {rfc, "
            "section, title, text, normative_statements?: [{keyword, text, tag, "
            "links?}], model_information?}"
        ) in description
        assert (
            description.count(
                "Model information: with analyze and an active "
                "workspace, section mode adds model_information"
            )
            == 1
        )
        assert "Args:" not in description
        props = tool.inputSchema["properties"]
        assert props["max_items"]["default"] == 4
        assert props["max_items"]["description"] == (
            "Section mode: the most items each model_information list carries (a "
            "requirement's assertions and tests, the block's unlisted); default 4, 0 "
            "disables this cut; requirements and normative_statements are never cut."
        )
        assert props["analyze"]["description"].endswith(
            "and, with an active workspace, the model information."
        )

    async def test_protocol_names_only_where_a_whole_result_is_kept(self, root):
        app, _ctx = app_and_context(root)
        (tool,) = [t for t in await app.list_tools() if t.name == "ivy_rfc"]
        protocol = tool.inputSchema["properties"]["protocol"]
        assert protocol.get("default") is None
        assert protocol["description"] == (
            "Section mode, with an active workspace: the protocol whose "
            "preserved-output store keeps this reply's whole result when its text "
            "leaves part of it out (the reply header's Preserved line names the "
            "file). It selects no manifests and no reading; omitted, nothing is "
            "kept and the Preserved line says why."
        )
        assert "protocol" not in tool.description
