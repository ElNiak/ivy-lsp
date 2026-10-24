"""The actions only a compile finds: kept per test, listed, and never put on a line.

A compile of a test entry point names actions no parse of any file finds. The
requirement graph keeps them in a set per test, apart from the actions a parse
finds, and its action list is the union of both: a parsed action of the same
name wins. A test's set belongs to its latest successful compile: rewriting
the test's rows keeps it, a newer compile of the test replaces it, an older
or failed one changes nothing, and forgetting the compile results drops it.
An action several tests' compiles find names the first of them by path. The
sets are never stored with the graph. Readers that answer for one file leave
these actions out, so no hint is put on line 0 of a compiled test.
"""

from __future__ import annotations

import pickle
from types import SimpleNamespace
from typing import Iterable, Optional

from lsprotocol.types import SymbolKind

from ivy_lsp.core.analysis.requirement_graph import (
    ActionNode,
    EdgeType,
    RequirementNode,
    StateVarNode,
    node_id,
)
from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
from ivy_lsp.core.compilation.graph_enrichment import enrich_requirement_graph
from ivy_lsp.core.compilation.ir import ActionIR, CompiledModuleIR
from ivy_lsp.core.coverage_hints import compute_coverage_hints
from ivy_lsp.lsp.visualization import handle_action_requirements
from ivy_lsp.lsp.viz_suggestions import handle_smart_suggestions

TEST_A = "/ws/proto/tests/a_test.ivy"
TEST_B = "/ws/proto/tests/b_test.ivy"
MODULE = "/ws/proto/stack/module.ivy"


def _compile(
    test: str, names: Iterable[str], order: Optional[int], success: bool = True
) -> CompiledModuleIR:
    """A delivered compile result of *test* that found *names*."""
    return CompiledModuleIR(
        actions={n: ActionIR(name=n) for n in names},
        success=success,
        source_file=test,
        submission_order=order,
    )


def _parsed(name: str, file: str = MODULE, line: int = 7) -> ActionNode:
    return ActionNode(
        id=node_id("", name),
        name=name,
        qualified_name=name,
        file=file,
        line=line,
        protocol="",
    )


def _symbol(name: str, file: str = MODULE, line: int = 7) -> SimpleNamespace:
    return SimpleNamespace(
        kind=SymbolKind.Function, name=name, file_path=file, range=(line, 4, line, 9)
    )


def _monitor(action: str, file: str = MODULE, line: int = 12) -> RequirementNode:
    return RequirementNode(
        id=f"{file}:{line}",
        kind="require",
        formula_text="true",
        line=line,
        col=0,
        file=file,
        monitor_action=action,
        mixin_kind="before",
    )


class TestATestsCompileFoundActionsAreKept:
    def test_rewriting_the_tests_rows_keeps_them(self):
        graph = ScopedRequirementModel()
        enrich_requirement_graph(graph, _compile(TEST_A, ["ext:a", "ext:b"], 1))

        graph.add_file_requirements(TEST_A, [])

        assert {"/ext:a", "/ext:b"} <= set(graph.actions)
        assert graph.compile_found_ids() == frozenset({"/ext:a", "/ext:b"})

    def test_removing_the_tests_rows_keeps_them(self):
        graph = ScopedRequirementModel()
        enrich_requirement_graph(graph, _compile(TEST_A, ["ext:a"], 1))

        graph.remove_file(TEST_A)

        assert graph.actions["/ext:a"].file == TEST_A
        assert graph.actions["/ext:a"].line == 0

    def test_removing_the_tests_rows_still_removes_its_parsed_actions(self):
        graph = ScopedRequirementModel()
        graph.add_action(_parsed("own", file=TEST_A))
        enrich_requirement_graph(graph, _compile(TEST_A, ["ext:a"], 1))

        graph.remove_file(TEST_A)

        assert "/own" not in graph.actions
        assert "/ext:a" in graph.actions


class TestANewerCompileReplacesTheSet:
    def test_a_newer_compile_replaces_the_tests_set(self):
        graph = ScopedRequirementModel()
        enrich_requirement_graph(graph, _compile(TEST_A, ["ext:a", "ext:b"], 1))

        enrich_requirement_graph(graph, _compile(TEST_A, ["ext:b", "ext:c"], 2))

        assert graph.compile_found_ids() == frozenset({"/ext:b", "/ext:c"})
        assert "/ext:a" not in graph.actions

    def test_an_older_compile_changes_nothing(self):
        graph = ScopedRequirementModel()
        enrich_requirement_graph(graph, _compile(TEST_A, ["ext:new"], 2))

        enrich_requirement_graph(graph, _compile(TEST_A, ["ext:old"], 1))

        assert graph.compile_found_ids() == frozenset({"/ext:new"})

    def test_a_compile_delivered_without_an_order_replaces_the_set(self):
        graph = ScopedRequirementModel()
        enrich_requirement_graph(graph, _compile(TEST_A, ["ext:ordered"], 2))

        enrich_requirement_graph(graph, _compile(TEST_A, ["ext:unordered"], None))

        assert graph.compile_found_ids() == frozenset({"/ext:unordered"})

    def test_a_failed_compile_keeps_the_last_set(self):
        graph = ScopedRequirementModel()
        enrich_requirement_graph(graph, _compile(TEST_A, ["ext:a"], 1))

        enrich_requirement_graph(graph, _compile(TEST_A, [], 2, success=False))

        assert graph.compile_found_ids() == frozenset({"/ext:a"})

    def test_another_tests_compile_leaves_the_set_alone(self):
        graph = ScopedRequirementModel()
        enrich_requirement_graph(graph, _compile(TEST_A, ["ext:a"], 5))

        enrich_requirement_graph(graph, _compile(TEST_B, ["ext:b"], 1))

        assert graph.compile_found_ids() == frozenset({"/ext:a", "/ext:b"})


class TestAParsedActionOfTheSameNameWins:
    def test_a_parse_that_lands_first_keeps_its_node(self):
        graph = ScopedRequirementModel()
        graph.add_action(_parsed("shared"))

        enrich_requirement_graph(graph, _compile(TEST_A, ["shared"], 1))

        assert graph.actions["/shared"].file == MODULE
        assert "/shared" not in graph.compile_found_ids()

    def test_a_parse_that_lands_second_replaces_the_compile_node(self):
        graph = ScopedRequirementModel()
        enrich_requirement_graph(graph, _compile(TEST_A, ["shared"], 1))

        graph.add_action(_parsed("shared"))

        assert graph.actions["/shared"].file == MODULE
        assert graph.actions["/shared"].line == 7
        assert "/shared" not in graph.compile_found_ids()

    def test_a_symbol_the_wiring_adds_replaces_the_compile_node(self):
        graph = ScopedRequirementModel()
        enrich_requirement_graph(graph, _compile(TEST_A, ["shared"], 1))

        graph.populate_actions_from_symbols([_symbol("shared", line=3)])

        assert graph.actions["/shared"].file == MODULE
        assert graph.actions["/shared"].line == 3

    def test_a_monitors_stand_in_replaces_the_compile_node(self):
        graph = ScopedRequirementModel()
        enrich_requirement_graph(graph, _compile(TEST_A, ["watched"], 1))
        graph.add_file_requirements(MODULE, [_monitor("watched", line=12)])

        graph.populate_actions_from_symbols([])

        assert graph.actions["/watched"].file == MODULE
        assert graph.actions["/watched"].line == 12
        assert "/watched" not in graph.compile_found_ids()

    def test_adding_a_stand_in_if_absent_replaces_the_compile_node(self):
        graph = ScopedRequirementModel()
        enrich_requirement_graph(graph, _compile(TEST_A, ["watched"], 1))

        graph.add_action_if_absent(_parsed("watched", line=12))

        assert graph.actions["/watched"].file == MODULE

    def test_the_compile_node_returns_when_the_parsed_one_goes(self):
        graph = ScopedRequirementModel()
        enrich_requirement_graph(graph, _compile(TEST_A, ["shared"], 1))
        graph.add_action(_parsed("shared"))

        graph.remove_file(MODULE)

        assert graph.actions["/shared"].file == TEST_A
        assert graph.actions["/shared"].line == 0
        assert "/shared" in graph.compile_found_ids()


class TestAnActionSeveralTestsCompilesFind:
    def test_it_stays_while_either_test_holds_it(self):
        graph = ScopedRequirementModel()
        enrich_requirement_graph(graph, _compile(TEST_A, ["ext:shared"], 1))
        enrich_requirement_graph(graph, _compile(TEST_B, ["ext:shared"], 1))

        enrich_requirement_graph(graph, _compile(TEST_A, [], 2))

        assert graph.actions["/ext:shared"].file == TEST_B

    def test_it_names_the_first_test_by_path_whichever_delivered_first(self):
        graph = ScopedRequirementModel()
        enrich_requirement_graph(graph, _compile(TEST_B, ["ext:shared"], 1))

        enrich_requirement_graph(graph, _compile(TEST_A, ["ext:shared"], 1))

        assert graph.actions["/ext:shared"].file == TEST_A

    def test_it_goes_when_no_test_holds_it(self):
        graph = ScopedRequirementModel()
        enrich_requirement_graph(graph, _compile(TEST_A, ["ext:shared"], 1))
        enrich_requirement_graph(graph, _compile(TEST_B, ["ext:shared"], 1))

        enrich_requirement_graph(graph, _compile(TEST_A, [], 2))
        enrich_requirement_graph(graph, _compile(TEST_B, [], 2))

        assert "/ext:shared" not in graph.actions
        assert graph.compile_found_ids() == frozenset()


class TestForgettingTheSets:
    def test_dropping_one_tests_set_keeps_the_others(self):
        graph = ScopedRequirementModel()
        enrich_requirement_graph(graph, _compile(TEST_A, ["ext:a", "ext:shared"], 1))
        enrich_requirement_graph(graph, _compile(TEST_B, ["ext:b", "ext:shared"], 1))

        graph.drop_compile_found(TEST_A)

        assert graph.compile_found_ids() == frozenset({"/ext:b", "/ext:shared"})
        assert graph.actions["/ext:shared"].file == TEST_B

    def test_dropping_every_set_leaves_the_parsed_actions(self):
        graph = ScopedRequirementModel()
        graph.add_action(_parsed("own"))
        enrich_requirement_graph(graph, _compile(TEST_A, ["ext:a"], 1))
        enrich_requirement_graph(graph, _compile(TEST_B, ["ext:b"], 1))

        graph.drop_compile_found()

        assert set(graph.actions) == {"/own"}
        assert graph.compile_found_ids() == frozenset()

    def test_a_compile_after_a_drop_starts_a_new_set_whatever_its_order(self):
        graph = ScopedRequirementModel()
        enrich_requirement_graph(graph, _compile(TEST_A, ["ext:a"], 9))
        graph.drop_compile_found()

        enrich_requirement_graph(graph, _compile(TEST_A, ["ext:b"], 1))

        assert graph.compile_found_ids() == frozenset({"/ext:b"})


class TestAHandOverToTheGraphThatReplacesThisOne:
    def test_the_new_graph_holds_every_set(self):
        old = ScopedRequirementModel()
        enrich_requirement_graph(old, _compile(TEST_A, ["ext:a"], 3))
        enrich_requirement_graph(old, _compile(TEST_B, ["ext:b"], 1))
        new = ScopedRequirementModel()

        old.hand_over_compile_found(new)

        assert new.compile_found_ids() == frozenset({"/ext:a", "/ext:b"})
        enrich_requirement_graph(new, _compile(TEST_A, ["ext:older"], 2))
        assert "/ext:older" not in new.actions

    def test_a_parsed_action_in_the_new_graph_still_wins(self):
        old = ScopedRequirementModel()
        enrich_requirement_graph(old, _compile(TEST_A, ["shared"], 1))
        new = ScopedRequirementModel()
        new.add_action(_parsed("shared"))

        old.hand_over_compile_found(new)

        assert new.actions["/shared"].file == MODULE

    def test_a_compile_recorded_on_the_old_graph_afterwards_reaches_the_new(self):
        old = ScopedRequirementModel()
        new = ScopedRequirementModel()
        old.hand_over_compile_found(new)

        enrich_requirement_graph(old, _compile(TEST_A, ["ext:late"], 1))

        assert new.compile_found_ids() == frozenset({"/ext:late"})

    def test_a_drop_on_the_old_graph_afterwards_reaches_the_new(self):
        old = ScopedRequirementModel()
        enrich_requirement_graph(old, _compile(TEST_A, ["ext:a"], 1))
        new = ScopedRequirementModel()
        old.hand_over_compile_found(new)

        old.drop_compile_found()

        assert new.compile_found_ids() == frozenset()


class TestTheSetsAreNeverStored:
    def test_a_pickled_graph_comes_back_with_its_parsed_actions_only(self):
        graph = ScopedRequirementModel()
        graph.add_action(_parsed("own"))
        enrich_requirement_graph(graph, _compile(TEST_A, ["ext:a"], 1))
        graph.snapshot()  # fills the cached snapshot, which is pickled too

        loaded = pickle.loads(pickle.dumps(graph))

        assert set(loaded.actions) == {"/own"}
        assert loaded.compile_found_ids() == frozenset()
        assert set(loaded.snapshot().actions) == {"/own"}
        assert set(graph.actions) == {"/own", "/ext:a"}

    def test_the_snapshot_names_the_compile_found_actions(self):
        graph = ScopedRequirementModel()
        graph.add_action(_parsed("own"))
        enrich_requirement_graph(graph, _compile(TEST_A, ["ext:a"], 1))

        snap = graph.snapshot()

        assert set(snap.actions) == {"/own", "/ext:a"}
        assert snap.compile_found_ids == frozenset({"/ext:a"})


class _Server:
    def __init__(self, graph: ScopedRequirementModel) -> None:
        self.indexer = SimpleNamespace(requirement_graph=graph)
        self.initializing = False


def _compiled_test_graph() -> ScopedRequirementModel:
    """A test with one parsed action that writes a state var, and a compile."""
    graph = ScopedRequirementModel()
    graph.add_file_requirements(TEST_A, [], [("var_v", TEST_A, 3)])
    graph.add_action(_parsed("own_step", file=TEST_A, line=10))
    graph.add_state_var(
        StateVarNode(
            id="/var_v",
            name="var_v",
            qualified_name="var_v",
            file=TEST_A,
            line=2,
            protocol="",
        )
    )
    enrich_requirement_graph(graph, _compile(TEST_A, ["ext:lib.append"], 1))
    return graph


def _hint_rows(graph, filepath):
    return sorted(
        (h.code, h.line, h.message) for h in compute_coverage_hints(graph, filepath)
    )


class TestPerFileReadersLeaveThemOut:
    def test_a_compiled_test_gets_no_hint_for_a_compile_found_action(self):
        graph = _compiled_test_graph()

        rows = _hint_rows(graph, TEST_A)

        assert not any("append" in message for _code, _line, message in rows)
        assert ("ivy.action.noMonitor", 10, "Action 'own_step' has no monitor "
                "requirements (before/after)") in rows  # fmt: skip

    def test_the_hints_are_those_of_the_parsed_actions_alone(self):
        compiled = _compiled_test_graph()
        parsed_only = _compiled_test_graph()
        parsed_only.drop_compile_found()

        assert _hint_rows(compiled, TEST_A) == _hint_rows(parsed_only, TEST_A)

    def test_a_file_filtered_action_list_leaves_them_out(self):
        graph = _compiled_test_graph()

        result = handle_action_requirements(_Server(graph), {"filePath": TEST_A})

        assert {a["actionName"] for a in result["actions"]} == {"own_step"}

    def test_the_whole_action_list_lists_them(self):
        graph = _compiled_test_graph()

        result = handle_action_requirements(_Server(graph), {})

        assert {a["actionName"] for a in result["actions"]} == {"own_step", "append"}

    def test_a_files_suggestions_never_name_them(self):
        graph = _compiled_test_graph()

        result = handle_smart_suggestions(_Server(graph), {"filePath": TEST_A})

        names = {s.get("name") for s in result["suggestions"]}
        assert "own_step" in names
        assert "append" not in names

    def test_the_workspace_suggestions_still_name_them(self):
        graph = _compiled_test_graph()

        result = handle_smart_suggestions(_Server(graph), {})

        assert "append" in {s.get("name") for s in result["suggestions"]}


def test_a_compile_found_action_carries_no_edge():
    graph = ScopedRequirementModel()

    enrich_requirement_graph(graph, _compile(TEST_A, ["ext:a"], 1))

    assert graph.get_outgoing_edges("ext:a") == []
    assert not any(
        EdgeType.CONSTRAINS == et for _s, et, d in graph.edges if d == "ext:a"
    )
