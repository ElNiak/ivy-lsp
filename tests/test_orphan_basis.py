"""An orphan requirement is judged against the workspace's action declarations.

A requirement is an orphan when its target (its monitor's or implement's
target, or the action whose body holds it) is named by no action declaration
the semantic model holds, by qualified name, in any protocol. The requirement
graph's action nodes never decide it: a node the graph made only because a
requirement named it declares nothing. The same question decides gaps' orphan
list, ``summary.totalActions`` and the ``ivy.monitor.orphanedHook`` hint, on
every route a server takes: the stored indexes, the stdio process's own build,
and a Language Server's model.

Orphans are not judged when there is nothing to judge against: a model with no
action declaration, or a Language Server's model while a file its analysis
passes reach is not analysed yet. The reply then leaves the list, its total and
``summary.orphanReqCount`` out and says why in one warning, and the hint stays
silent.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, List

import pytest

from ivy_lsp.core.adapters.ast_enrichment_adapter import AstEnrichmentAdapter
from ivy_lsp.core.adapters.null_adapter import NullCompilerAdapter
from ivy_lsp.core.analysis.requirement_graph import RequirementNode
from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
from ivy_lsp.core.coverage_hints import compute_coverage_hints
from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.nodes import SymbolNode
from ivy_lsp.core.workspace.detection import WorkspaceConfig
from ivy_lsp.infra.config import reset_config
from ivy_lsp.lsp.index_builder import IndexBuilder
from ivy_lsp.lsp.viz_coverage import handle_coverage_gaps
from tests.helpers.mcp_helpers import extract_text, get_mcp_app
from tests.helpers.reply import reply_text

P = "/ws/protocol-testing/p/p_stack/p.ivy"
P_MORE = "/ws/protocol-testing/p/p_stack/p_more.ivy"
Q = "/ws/protocol-testing/q/q_stack/q.ivy"

ORPHAN_REASON = "No declaration of action '{}' in the workspace's parsed source"
HOOK_MESSAGE = (
    "Monitor targets action '{}', which no declaration in the workspace's "
    "parsed source names."
)


@pytest.fixture(autouse=True)
def _fresh_config():
    reset_config()
    yield
    reset_config()


def _action(file: str, qualified: str, line: int) -> SymbolNode:
    return SymbolNode(
        id=f"{file}:{line}:{qualified}",
        name=qualified.rsplit(".", 1)[-1],
        qualified_name=qualified,
        kind="action",
        file=file,
        line=line,
    )


def _model(*actions: SymbolNode) -> SemanticModel:
    model = SemanticModel()
    by_file: Dict[str, List[SymbolNode]] = {}
    for node in actions:
        by_file.setdefault(node.file, []).append(node)
    for file, nodes in by_file.items():
        model.update_file(file, nodes, [], "tier1")
    return model


def _req(file: str, line: int, target: str, kind: str = "before") -> RequirementNode:
    return RequirementNode(
        id=f"{file}:{line}",
        kind="require",
        formula_text="true",
        line=line,
        start_col=0,
        file=file,
        monitor_action=target,
        mixin_kind=kind,
        extraction_tier="ast",
    )


def _graph(*reqs: RequirementNode) -> ScopedRequirementModel:
    graph = ScopedRequirementModel()
    by_file: Dict[str, List[RequirementNode]] = {}
    for req in reqs:
        by_file.setdefault(req.file, []).append(req)
    for file, file_reqs in by_file.items():
        graph.add_file_requirements(file, file_reqs)
    return graph


class _Pipeline:
    """A pipeline whose model has not analysed *unanalysed*; *failed* failed."""

    def __init__(self, unanalysed: Iterable[str] = (), failed: Iterable[str] = ()):
        self._unanalysed = set(unanalysed)
        self._failed = set(failed)

    def unanalysed_files(self, files: Iterable[str], tier: int) -> List[str]:
        return [f for f in files if f in self._unanalysed]

    def failed_files(self, files: Iterable[str]) -> Dict[str, str]:
        return {f: "parse_error" for f in files if f in self._failed}

    def get_pipeline_state(self) -> dict:
        return {
            "bulkAnalysisRunning": False,
            "bulkAnalysisTotal": 0,
            "bulkAnalysisCompleted": 0,
        }


def _server(graph, model, pipeline=None, covered: Iterable[str] = ()):
    indexer = SimpleNamespace(
        requirement_graph=graph,
        analysis_pipeline=pipeline,
        covered_files=lambda: sorted(covered),
    )
    return SimpleNamespace(indexer=indexer, initializing=False, semantic_model=model)


def _reasons(result: dict) -> List[str]:
    return [o["reason"] for o in result["orphanRequirements"]]


def _assert_not_judged(result: dict, why: str) -> None:
    assert "orphanRequirements" not in result
    assert "orphan_requirements_total" not in result
    assert "orphanReqCount" not in result["summary"]
    (warning,) = [w for w in result.get("warnings", []) if "not judged" in w]
    assert why in warning


# ---------------------------------------------------------------------------
# The basis: the model's declarations, never the graph's nodes
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestTheBasisIsTheWorkspacesDeclarations:
    def test_an_undeclared_target_is_an_orphan_named_by_the_workspace(self):
        graph = _graph(_req(P, 3, "nowhere"), _req(P, 7, "frame.ack.handle"))
        model = _model(_action(P_MORE, "frame.ack.handle", 2))

        result = handle_coverage_gaps(_server(graph, model), {})

        assert _reasons(result) == [ORPHAN_REASON.format("nowhere")]
        assert result["summary"]["orphanReqCount"] == 1

    def test_a_nested_target_the_model_declares_is_no_orphan(self):
        graph = _graph(_req(P, 3, "frame.ack.handle"))
        model = _model(_action(P_MORE, "frame.ack.handle", 2))

        result = handle_coverage_gaps(_server(graph, model), {})

        assert result["orphanRequirements"] == []

    def test_a_graph_node_made_for_a_monitor_declares_nothing(self):
        graph = _graph(_req(P, 3, "nowhere"))
        graph.populate_actions_from_symbols([])
        model = _model(_action(P_MORE, "frame.ack.handle", 2))

        result = handle_coverage_gaps(_server(graph, model), {})

        assert _reasons(result) == [ORPHAN_REASON.format("nowhere")]

    def test_a_target_another_protocol_declares_is_no_orphan(self):
        graph = _graph(_req(P, 3, "remote_act"))
        model = _model(_action(Q, "remote_act", 1))

        result = handle_coverage_gaps(_server(graph, model), {})

        assert result["orphanRequirements"] == []

    def test_total_actions_counts_the_models_declarations_in_the_held_files(self):
        from ivy_lsp.mcp.tools._helpers import ScopeRead

        graph = _graph(_req(P, 3, "a"), _req(P, 4, "b"), _req(P, 5, "c"))
        graph.populate_actions_from_symbols([])
        model = _model(
            _action(P_MORE, "a", 1),
            _action(P_MORE, "b", 2),
            _action(P_MORE, "b[before3]", 5),
            _action(Q, "c", 1),
        )
        holding_p = ScopeRead(
            reading={"path": "p", "read_as": "directory", "files": 2},
            holds=frozenset({P, P_MORE}).__contains__,
        )

        whole = handle_coverage_gaps(_server(graph, model), {})
        narrowed = handle_coverage_gaps(_server(graph, model), {}, read=holding_p)

        assert whole["summary"]["totalActions"] == 3
        assert narrowed["summary"]["totalActions"] == 2


# ---------------------------------------------------------------------------
# Not judged: nothing to judge against, or a model still being filled
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestNothingToJudgeAgainst:
    @pytest.mark.parametrize("model", [None, SemanticModel()], ids=["none", "empty"])
    def test_a_model_with_no_declaration_judges_no_orphan(self, model):
        graph = _graph(_req(P, 3, "nowhere"))

        result = handle_coverage_gaps(_server(graph, model), {})

        _assert_not_judged(result, "no action declaration")

    def test_a_file_a_pass_still_reaches_holds_the_window_open(self):
        graph = _graph(_req(P, 3, "nowhere"))
        model = _model(_action(P_MORE, "a", 1))
        pipeline = _Pipeline(unanalysed=[Q])

        result = handle_coverage_gaps(
            _server(graph, model, pipeline, covered=[P, P_MORE, Q]), {}
        )

        _assert_not_judged(result, "1 ")

    def test_a_failed_or_uncovered_file_leaves_the_window_closed(self):
        outside = "/ws/protocol-testing/r/r.ivy"
        graph = _graph(_req(P, 3, "nowhere"))
        model = _model(_action(P_MORE, "a", 1))
        pipeline = _Pipeline(unanalysed=[Q, outside], failed=[Q])

        result = handle_coverage_gaps(
            _server(graph, model, pipeline, covered=[P, P_MORE, Q]), {}
        )

        assert _reasons(result) == [ORPHAN_REASON.format("nowhere")]

    def test_an_analysis_record_counts_only_files_a_pass_still_reaches(self):
        from ivy_lsp.core.analysis.orphan_basis import pending_in_record

        record = {
            "of": 4,
            "unanalysed": [P, P_MORE, Q],
            "outside": [P],
            "failed": {P_MORE: "parse_error"},
        }

        assert pending_in_record(record) == 1
        assert pending_in_record({**record, "pass_off": True}) == 3

    def test_an_oversized_reply_does_not_regain_a_list_left_out(self, monkeypatch):
        from ivy_lsp.infra.utils import response_cap

        monkeypatch.setattr(response_cap, "MAX_RESPONSE_BYTES", 50)
        graph = _graph(*[_req(P, n, f"nowhere_{n}") for n in range(40)])

        result = handle_coverage_gaps(_server(graph, None), {})

        assert "orphanRequirements" not in result


# ---------------------------------------------------------------------------
# The orphaned-hook hint asks the same question
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestTheOrphanedHookHint:
    def _hooks(self, graph, model, pipeline=None) -> List[str]:
        from ivy_lsp.core.analysis.orphan_basis import orphan_basis_of

        indexer = SimpleNamespace(
            analysis_pipeline=pipeline, covered_files=lambda: [P, P_MORE, Q]
        )
        basis = orphan_basis_of(model, indexer)
        return [
            h.message
            for h in compute_coverage_hints(graph, P, basis=basis)
            if h.code == "ivy.monitor.orphanedHook"
        ]

    def test_names_an_undeclared_target_in_the_workspaces_words(self):
        graph = _graph(_req(P, 3, "nowhere"))

        hooks = self._hooks(graph, _model(_action(P_MORE, "a", 1)))

        assert hooks == [HOOK_MESSAGE.format("nowhere")]

    def test_is_silent_on_a_nested_target_the_model_declares(self):
        graph = _graph(_req(P, 3, "frame.ack.handle"))
        graph.populate_actions_from_symbols([])

        hooks = self._hooks(graph, _model(_action(P_MORE, "frame.ack.handle", 2)))

        assert hooks == []

    def test_is_silent_on_a_requirement_in_an_actions_own_body(self):
        graph = _graph(_req(P, 3, "nowhere", kind="direct"))
        model = _model(_action(P_MORE, "a", 1))

        result = handle_coverage_gaps(_server(graph, model), {})

        assert _reasons(result) == [ORPHAN_REASON.format("nowhere")]
        assert self._hooks(graph, model) == []

    def test_is_silent_when_nothing_is_judged(self):
        graph = _graph(_req(P, 3, "nowhere"))
        model = _model(_action(P_MORE, "a", 1))

        assert self._hooks(graph, None) == []
        assert self._hooks(graph, model, _Pipeline(unanalysed=[Q])) == []
        assert not [
            h
            for h in compute_coverage_hints(graph, P)
            if h.code == "ivy.monitor.orphanedHook"
        ]


# ---------------------------------------------------------------------------
# Every route, on one workspace
# ---------------------------------------------------------------------------

_P_STACK = "protocol-testing/p/p_stack"
FILES = {
    # A nested action, declared plainly.
    f"{_P_STACK}/p_frame.ivy": (
        "#lang ivy1.7\n\nobject frame = {\n    object ack = {\n"
        "        action handle = {}\n    }\n}\n"
    ),
    # An action declared inside a continuation object: Ivy's parse names it
    # ``ext.go``.
    f"{_P_STACK}/p_ext.ivy": (
        "#lang ivy1.7\n\nobject pkt = { ...\n    object ext = { ...\n"
        "        action go = {}\n    }\n}\n"
    ),
    # A file Ivy cannot parse (an ``around`` body holding only a comment), read
    # by the lexer tier: a ``direct`` requirement inside a nested action.
    f"{_P_STACK}/p_broken.ivy": (
        "#lang ivy1.7\n\nobject msg = {\n    action handle = {\n"
        "        require true\n    }\n    around handle {\n        # nothing\n"
        "    }\n}\n"
    ),
    f"{_P_STACK}/p_mon.ivy": (
        "#lang ivy1.7\n\n"
        "before frame.ack.handle {\n    require true\n}\n\n"
        "before pkt.ext.go {\n    require true\n}\n\n"
        "before remote_act {\n    require true\n}\n\n"
        "before nowhere_act {\n    require true\n}\n"
    ),
    # A monitor in a module's body, whose declarations Ivy's parse gives no rows.
    f"{_P_STACK}/p_module.ivy": (
        "#lang ivy1.7\n\nmodule mm = {\n    action go\n    before go {\n"
        "        require true\n    }\n}\n"
        "object ob = {\n    module nn = {\n        action run\n"
        "        before run {\n            require true\n        }\n    }\n}\n"
    ),
    # Monitors whose target a module's parameter names, each instance another action.
    f"{_P_STACK}/p_parameter.ivy": (
        "#lang ivy1.7\n\nmodule par(act, ifc) = {\n    before act {\n"
        "        require true\n    }\n    before ifc.go {\n        require true\n"
        "    }\n}\n"
    ),
    # The same in a text that Ivy's lexer refuses, inside an object.
    f"{_P_STACK}/p_refused_parameter.ivy": (
        "#lang ivy1.7\n`\nobject hold = {\n    module bar(act) = {\n"
        "        before act {\n            require true\n        }\n    }\n}\n"
    ),
    # A text Ivy's lexer refuses (the backquote): its rows, read by pattern, name
    # the action without the object the requirement's target is named by.
    f"{_P_STACK}/p_refused.ivy": (
        "#lang ivy1.7\n`\nobject far = {\n    action hop\n    before hop {\n"
        "        require true\n    }\n}\n"
    ),
    # Declared only in another protocol's folder.
    "protocol-testing/q/q_stack/q_remote.ivy": (
        "#lang ivy1.7\n\naction remote_act = {}\n"
    ),
}
MANIFEST = (
    "rfc: RFC9000\n"
    "requirements:\n"
    "  rfc9000:4.1:\n"
    "    text: Sender MUST open connection before sending.\n"
    "    section: '4.1'\n"
    "    level: MUST\n"
    "    layer: transport\n"
    "    testable: true\n"
)
# frame.ack.handle, pkt.ext.go, msg.handle, hop and remote_act.
DECLARED = 5
ONLY_ORPHAN = [ORPHAN_REASON.format("nowhere_act")]


@pytest.fixture
def workspace(tmp_path) -> Path:
    root = tmp_path.resolve() / "ws"
    for rel, text in FILES.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    (root / "protocol-testing/p/p_requirements.yaml").write_text(MANIFEST)
    return root


async def _gaps(root: Path) -> dict:
    app = get_mcp_app(str(root))
    return json.loads(
        extract_text(await app.call_tool("ivy_coverage", {"mode": "gaps"}))
    )


async def _hook_messages(root: Path) -> List[str]:
    app = get_mcp_app(str(root))
    reply = await app.call_tool(
        "ivy_diagnostics",
        {
            "relative_path": f"{_P_STACK}/p_mon.ivy",
            "mode": "full",
            "layers": ["coverage"],
        },
    )
    data = json.loads(extract_text(reply))
    return [
        d["message"]
        for d in data["diagnostics"]
        if d.get("code") == "ivy.monitor.orphanedHook"
    ]


def _store_indexes(root: Path) -> None:
    config = WorkspaceConfig(workspace_root=str(root), detected_by="test")
    for proto in ("p", "q"):
        summary = IndexBuilder(str(root), config).build_protocol(
            str(root / "protocol-testing" / proto)
        )
        assert summary["status"] == "ok", summary


def _language_server(root: Path) -> SimpleNamespace:
    """A Language Server's indexer, model and pipeline over *root*, nothing analysed."""
    std = root.parent / "std"
    std.mkdir(exist_ok=True)
    resolver = IncludeResolver(str(root), ivy_include_path=str(std))
    indexer = WorkspaceIndexer(str(root), IvyParserWrapper(), resolver)
    indexer.index_workspace()
    model = SemanticModel()
    pipeline = AnalysisPipeline(
        model, IvyParserWrapper(), AstEnrichmentAdapter(), NullCompilerAdapter()
    )
    indexer.set_analysis_pipeline(pipeline)
    return SimpleNamespace(
        indexer=indexer,
        initializing=False,
        semantic_model=model,
        analysis_pipeline=pipeline,
    )


def _analyse(server: SimpleNamespace, paths: Iterable[str]) -> None:
    """Analyse *paths* as an open or the bulk pass does: Tier 1, then Tier 2."""
    for path in paths:
        source = Path(path).read_text()
        server.analysis_pipeline.run_tier1(source, path)
        server.analysis_pipeline.run_tier2(source, path)


@pytest.mark.unit
class TestEveryRouteJudgesAlike:
    async def test_the_stdio_processs_own_build(self, workspace):
        data = await _gaps(workspace)

        assert _reasons(data) == ONLY_ORPHAN
        assert data["summary"]["totalActions"] == DECLARED
        assert await _hook_messages(workspace) == [HOOK_MESSAGE.format("nowhere_act")]

    async def test_the_stored_indexes(self, workspace):
        _store_indexes(workspace)

        data = await _gaps(workspace)

        assert _reasons(data) == ONLY_ORPHAN
        assert data["summary"]["totalActions"] == DECLARED

    def test_a_language_servers_model(self, workspace):
        from ivy_lsp.lsp.diagnostics.compute import compute_diagnostics

        server = _language_server(workspace)
        _analyse(server, server.indexer.covered_files())

        result = handle_coverage_gaps(server, {})
        mon = str(workspace / _P_STACK / "p_mon.ivy")
        hooks = [
            d.message
            for d in compute_diagnostics(
                IvyParserWrapper(),
                Path(mon).read_text(),
                mon,
                server.indexer,
                server.semantic_model,
            )
            if d.code == "ivy.monitor.orphanedHook"
        ]

        assert _reasons(result) == ONLY_ORPHAN
        assert result["summary"]["totalActions"] == DECLARED
        assert hooks == [HOOK_MESSAGE.format("nowhere_act")]

    def test_a_file_tier_two_has_not_read_holds_the_window_open(self, workspace):
        server = _language_server(workspace)
        frame = str(workspace / _P_STACK / "p_frame.ivy")
        _analyse(server, [f for f in server.indexer.covered_files() if f != frame])
        server.analysis_pipeline.run_tier1(Path(frame).read_text(), frame)

        result = handle_coverage_gaps(server, {})

        _assert_not_judged(result, "1 ")

    def test_a_language_server_judges_nothing_while_a_file_is_unanalysed(
        self, workspace
    ):
        server = _language_server(workspace)
        frame = str(workspace / _P_STACK / "p_frame.ivy")
        _analyse(server, [f for f in server.indexer.covered_files() if f != frame])

        result = handle_coverage_gaps(server, {})

        _assert_not_judged(result, "1 ")
        # The window closes as soon as the last file is read, on the same server.
        _analyse(server, [frame])
        assert _reasons(handle_coverage_gaps(server, {})) == ONLY_ORPHAN

    def test_a_language_server_holds_the_rows_of_a_file_ivy_cannot_parse(
        self, workspace
    ):
        server = _language_server(workspace)
        broken = str(workspace / _P_STACK / "p_broken.ivy")

        _analyse(server, [broken])

        declared = {
            n.qualified_name
            for n in server.semantic_model.get_nodes_by_type(SymbolNode)
            if n.kind == "action"
        }
        assert declared == {"msg.handle"}


@pytest.mark.unit
class TestTheReplyAsAClientReadsIt:
    async def test_a_reply_that_judged_nothing_says_so_and_prints_no_count(
        self, workspace, monkeypatch, tmp_path
    ):
        from tests.helpers.kept_wholes import session_folder

        session = session_folder(monkeypatch, tmp_path)
        next(session)
        for rel in list(FILES):
            if "p_mon" not in rel:
                (workspace / rel).unlink()
        try:
            text = reply_text(
                await get_mcp_app(str(workspace)).call_tool(
                    "ivy_coverage", {"mode": "gaps"}
                )
            )
        finally:
            next(session, None)

        assert "Orphan requirements were not judged" in text
        assert "**Orphan requirements**:" not in text
