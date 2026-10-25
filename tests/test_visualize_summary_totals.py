"""Tests for ``summary``'s ``totals``, counted over the scoped set.

Pins engine-landing 42 R4b and 57 Q1, Q2, Q6, Q7, Q8 and Q13, plus the
plan-time ruling P2. The scoped set (57 F8) is the actions left after the
scope and protocol filters, before ``limit`` and ``_cap_response``.

It also pins ticket 59's Q1-Q3 per-row credit: each row credits its own
action's requirements by the totals' exact-match rule, and the rows' union is
the totals' covered set.

The fixture workspace, under ``tmp_path``::

    protocol-testing/p/p_requirements.yaml   p:1 p:2 p:3 p:4
    protocol-testing/q/q_requirements.yaml   q:1 q:2
    protocol-testing/p/p_stack/a.ivy         act_a  reads v1; tags p:1, q:1
    protocol-testing/p/p_stack/b.ivy         act_b  reads v1, writes v2; tags p:2
                                             + an orphan requirement tagged p:3
                                               that constrains no action
    protocol-testing/q/q_stack/c.ivy         act_c  reads v3; tags q:2

The graph has loaded ``p:1 p:2 p:3 q:1 q:2`` (not ``p:4``), so the graph's
denominator (5) differs from protocol p's manifest on disk (4).
"""

from __future__ import annotations

import logging

from ivy_lsp.core.analysis.requirement_graph import (
    ActionNode,
    EdgeType,
    RequirementNode,
    StateVarNode,
    node_id,
)
from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
from ivy_lsp.core.semantic.nodes import RfcRequirement
from ivy_lsp.lsp.visualization import handle_model_summary_table
from tests.test_visualization import _FakeServer

_P_IDS = ("p:1", "p:2", "p:3", "p:4")
_Q_IDS = ("q:1", "q:2")
_LOADED_IDS = ("p:1", "p:2", "p:3", "q:1", "q:2")

# ---------------------------------------------------------------------------
# Fixture workspace
# ---------------------------------------------------------------------------


def _write_manifest(root, protocol: str, ids) -> None:
    lines = ["rfc: RFC0000", "requirements:"]
    for req_id in ids:
        section = req_id.split(":", 1)[1]
        lines += [
            f"  '{req_id}':",
            f"    text: Requirement {req_id} MUST hold.",
            f"    section: '{section}'",
            "    level: MUST",
            "    layer: core",
            "    testable: true",
        ]
    proto_dir = root / "protocol-testing" / protocol
    proto_dir.mkdir(parents=True, exist_ok=True)
    (proto_dir / f"{protocol}_requirements.yaml").write_text("\n".join(lines) + "\n")


def _req(
    file: str,
    line: int,
    action: str,
    tags,
    kind: str = "require",
    formula_text: str | None = None,
):
    return RequirementNode(
        id=f"{file}:{line}",
        kind=kind,
        formula_text=(
            formula_text if formula_text is not None else f"{action}_holds({line})"
        ),
        line=line,
        col=0,
        file=file,
        monitor_action=action,
        mixin_kind="before",
        bracket_tags=list(tags),
    )


def _paths(root) -> dict:
    base = str(root / "protocol-testing")
    return {
        "a": f"{base}/p/p_stack/a.ivy",
        "b": f"{base}/p/p_stack/b.ivy",
        "c": f"{base}/q/q_stack/c.ivy",
        "test": f"{base}/p/p_tests/p_test.ivy",
    }


def _build_workspace(root) -> ScopedRequirementModel:
    """Write both manifests under *root* and return the matching graph."""
    _write_manifest(root, "p", _P_IDS)
    _write_manifest(root, "q", _Q_IDS)
    paths = _paths(root)

    r_a1 = _req(paths["a"], 10, "act_a", ["p:1"])
    r_a2 = _req(paths["a"], 11, "act_a", ["q:1"], kind="ensure")
    r_b1 = _req(paths["b"], 20, "act_b", ["p:2"])
    r_orphan = _req(paths["b"], 21, "ghost", ["p:3"])
    r_c1 = _req(paths["c"], 30, "act_c", ["q:2"])

    graph = ScopedRequirementModel()
    graph.add_file_requirements(paths["a"], [r_a1, r_a2])
    graph.add_file_requirements(
        paths["b"], [r_b1, r_orphan], writes=[("v2", paths["b"], 22)]
    )
    graph.add_file_requirements(paths["c"], [r_c1])
    for action, key, line in (
        ("act_a", "a", 9),
        ("act_b", "b", 19),
        ("act_c", "c", 29),
    ):
        graph.add_action(
            ActionNode(
                id=node_id("", action),
                name=action,
                qualified_name=f"m.{action}",
                file=paths[key],
                line=line,
                protocol="",
            )
        )
    for var, key in (("v1", "a"), ("v2", "b"), ("v3", "c"), ("v4", "c")):
        graph.add_state_var(
            StateVarNode(
                id=node_id("", var),
                name=var,
                qualified_name=f"m.{var}",
                file=paths[key],
                line=1,
                is_relation=False,
                protocol="",
            )
        )
    graph.add_edge(r_a1.id, EdgeType.READS, "/v1")
    graph.add_edge(r_b1.id, EdgeType.READS, "/v1")
    graph.add_edge(r_c1.id, EdgeType.READS, "/v3")
    for req_id in _LOADED_IDS:
        graph.add_rfc_requirement(
            RfcRequirement(
                id=req_id,
                rfc="RFC0000",
                section=req_id.split(":", 1)[1],
                text=f"Requirement {req_id} MUST hold.",
                level="MUST",
            )
        )
    return graph


def _server(tmp_path, *, root=True):
    server = _FakeServer(_build_workspace(tmp_path))
    if root:
        server.workspace_root = str(tmp_path)
    return server


def _p_scope(tmp_path, closure_keys):
    # Imported here: a module-level ``TestScope`` would be a pytest candidate.
    from ivy_lsp.core.analysis.test_scope import TestScope

    paths = _paths(tmp_path)
    return TestScope(
        test_file=paths["test"],
        include_closure=frozenset(paths[k] for k in closure_keys),
        exported_actions=frozenset(),
        imported_actions=frozenset(),
        tester_role="unknown",
        kind="entry_point",
    )


# ---------------------------------------------------------------------------
# Q1/R4b: actions and requirements over the scoped set
# ---------------------------------------------------------------------------


class TestScopedCounts:
    def test_actions_is_the_scoped_row_count(self, tmp_path):
        """A test scope covering a.ivy and b.ivy: 2 actions, not the graph's 3."""
        server = _server(tmp_path)
        graph = server.indexer.requirement_graph
        graph.register_test_scope(_p_scope(tmp_path, ("test", "a", "b")))
        result = handle_model_summary_table(
            server, {"testFile": _paths(tmp_path)["test"]}
        )
        assert {r["actionName"] for r in result["rows"]} == {"act_a", "act_b"}
        assert result["totals"]["actions"] == 2

    def test_requirements_is_the_sum_over_rows(self, tmp_path):
        """act_a has 2 requirements and act_b 1: requirements totals 3."""
        server = _server(tmp_path)
        result = handle_model_summary_table(
            server, {"protocolFilter": "protocol-testing/p/"}
        )
        assert sum(r["totalRequirements"] for r in result["rows"]) == 3
        assert result["totals"]["requirements"] == 3


# ---------------------------------------------------------------------------
# Q2: stateVars is the union of the scoped actions' variable ids
# ---------------------------------------------------------------------------


class TestScopedStateVars:
    def test_state_vars_is_the_id_union(self, tmp_path):
        """act_a reads v1; act_b reads v1 and writes v2: {v1, v2} counts 2."""
        server = _server(tmp_path)
        result = handle_model_summary_table(
            server, {"protocolFilter": "protocol-testing/p/"}
        )
        rows = {r["actionName"]: r for r in result["rows"]}
        # Per-row counts sum to 3; the shared v1 must count once.
        assert rows["act_a"]["stateVarsRead"] == 1
        assert rows["act_b"]["stateVarsRead"] == 1
        assert rows["act_b"]["stateVarsWritten"] == 1
        assert result["totals"]["stateVars"] == 2


# ---------------------------------------------------------------------------
# Q6/Q7: the RFC pair is the protocol's exact credit from the scoped actions
# ---------------------------------------------------------------------------


class TestScopedRfcPair:
    def test_protocol_filter_route(self, tmp_path):
        """Scope p credits p:1 and p:2 (not q:1, not the orphan's p:3) of p's 4."""
        server = _server(tmp_path)
        result = handle_model_summary_table(
            server, {"protocolFilter": "protocol-testing/p/"}
        )
        assert result["totals"]["rfcTagsCovered"] == 2
        assert result["totals"]["rfcTagsTotal"] == 4

    def test_test_file_inference_route(self, tmp_path):
        """No filter, testFile under protocol-testing/p/: p's manifest, all actions."""
        server = _server(tmp_path)
        result = handle_model_summary_table(
            server, {"testFile": _paths(tmp_path)["test"]}
        )
        assert result["totals"]["actions"] == 3
        assert result["totals"]["rfcTagsCovered"] == 2
        assert result["totals"]["rfcTagsTotal"] == 4

    def test_root_from_the_indexer(self, tmp_path):
        """With no server.workspace_root, the indexer's _workspace_root is used."""
        server = _server(tmp_path, root=False)
        server.indexer._workspace_root = str(tmp_path)
        result = handle_model_summary_table(
            server, {"protocolFilter": "protocol-testing/p/"}
        )
        assert result["totals"]["rfcTagsTotal"] == 4

    def test_requirement_on_no_scoped_action_does_not_credit(self, tmp_path):
        """No protocol: the orphan's p:3 is not credited; 4 of the 5 loaded ids."""
        server = _server(tmp_path)
        result = handle_model_summary_table(server, {})
        assert result["totals"]["actions"] == 3
        assert result["totals"]["rfcTagsCovered"] == 4
        assert result["totals"]["rfcTagsTotal"] == 5

    def test_no_protocol_takes_the_loaded_denominator(self, tmp_path):
        """No protocol: rfcTagsTotal is the graph's 5 loaded ids, not the 6 on disk."""
        server = _server(tmp_path)
        result = handle_model_summary_table(server, {})
        assert result["totals"]["rfcTagsTotal"] == len(_LOADED_IDS)


# ---------------------------------------------------------------------------
# Q8/Q13: an empty scoped set reads 0/0, whichever filter emptied it
# ---------------------------------------------------------------------------


class TestEmptyScope:
    def test_scope_route(self, tmp_path):
        """A test scope naming no action file: 0 actions, RFC pair 0/0."""
        server = _server(tmp_path)
        graph = server.indexer.requirement_graph
        graph.register_test_scope(_p_scope(tmp_path, ("test",)))
        result = handle_model_summary_table(
            server, {"testFile": _paths(tmp_path)["test"]}
        )
        assert result["rows"] == []
        assert result["totals"]["actions"] == 0
        assert result["totals"]["rfcTagsCovered"] == 0
        assert result["totals"]["rfcTagsTotal"] == 0

    def test_protocol_route(self, tmp_path):
        """A protocol with no directory: 0/0, not every manifest's ids."""
        server = _server(tmp_path)
        result = handle_model_summary_table(
            server, {"protocolFilter": "protocol-testing/zz/"}
        )
        assert result["rows"] == []
        assert result["totals"]["rfcTagsCovered"] == 0
        assert result["totals"]["rfcTagsTotal"] == 0


# ---------------------------------------------------------------------------
# P2: a protocol but no workspace root
# ---------------------------------------------------------------------------


class TestNoWorkspaceRoot:
    def test_falls_back_to_the_loaded_ids_and_warns(self, tmp_path, caplog):
        """No root: the 5 loaded ids, scoped credit p:1 q:1 p:2, and a WARNING."""
        server = _server(tmp_path, root=False)
        with caplog.at_level(logging.WARNING, logger="ivy_lsp.lsp.visualization"):
            result = handle_model_summary_table(
                server, {"protocolFilter": "protocol-testing/p/"}
            )
        assert result["totals"]["rfcTagsTotal"] == 5
        assert result["totals"]["rfcTagsCovered"] == 3
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "workspace root" in warnings[0].getMessage()
        assert "'p'" in warnings[0].getMessage()


# ---------------------------------------------------------------------------
# 63 / 59 Q1-Q3: each row credits by the totals' rule
# ---------------------------------------------------------------------------

_P_PARAMS = {"protocolFilter": "protocol-testing/p/"}


def _small_server(tmp_path, actions) -> _FakeServer:
    """Return a server over a one-protocol graph built from *actions*.

    Args:
        tmp_path: The workspace root; also the server's ``workspace_root``.
        actions: ``(name, [(tags, kind, formula_text), ...])`` pairs; each
            action lives in ``protocol-testing/p/p_stack/<name>.ivy``.
    """
    graph = ScopedRequirementModel()
    base = tmp_path / "protocol-testing" / "p" / "p_stack"
    base.mkdir(parents=True, exist_ok=True)
    for name, reqs in actions:
        path = str(base / f"{name}.ivy")
        nodes = [
            _req(path, 10 + i, name, tags, kind=kind, formula_text=text)
            for i, (tags, kind, text) in enumerate(reqs)
        ]
        graph.add_file_requirements(path, nodes)
        graph.add_action(
            ActionNode(
                id=node_id("", name),
                name=name,
                qualified_name=f"m.{name}",
                file=path,
                line=9,
                protocol="",
            )
        )
    server = _FakeServer(graph)
    server.workspace_root = str(tmp_path)
    return server


def _rows(result) -> dict:
    return {r["actionName"]: r for r in result["rows"]}


def _union(result) -> set:
    return {tag for row in result["rows"] for tag in row["rfcTagsCovered"]}


class TestRowCreditsByTheTotalsRule:
    def test_coarse_tag_is_not_credited(self, tmp_path):
        """A tag that only prefixes manifest ids (p:6) is absent; p:6.1 stays."""
        _write_manifest(tmp_path, "p", ("p:6.1", "p:6.2"))
        server = _small_server(
            tmp_path, [("act_x", [(["p:6", "p:6.1"], "require", None)])]
        )
        row = _rows(handle_model_summary_table(server, _P_PARAMS))["act_x"]
        assert row["rfcTagsCovered"] == ["p:6.1"]
        assert row["rfcCoverageCount"] == 1

    def test_require_true_only_witness_is_demoted_per_row(self, tmp_path):
        """X's only witness for p:1 is `require true`; Y checks it for real."""
        _write_manifest(tmp_path, "p", ("p:1", "p:2"))
        server = _small_server(
            tmp_path,
            [
                ("act_x", [(["p:1"], "require", "true")]),
                ("act_y", [(["p:1"], "require", None)]),
            ],
        )
        result = handle_model_summary_table(server, _P_PARAMS)
        rows = _rows(result)
        assert rows["act_x"]["rfcTagsCovered"] == []
        assert rows["act_x"]["rfcCoverageCount"] == 0
        assert rows["act_y"]["rfcTagsCovered"] == ["p:1"]
        assert result["totals"]["rfcTagsCovered"] == 1

    def test_a_local_requirement_label_credits_nothing(self, tmp_path):
        """One document in scope: hand-built tags `6` and `8` credit no id."""
        _write_manifest(tmp_path, "p", ("rfc9000:6", "rfc9000:8"))
        server = _small_server(
            tmp_path,
            [
                ("act_x", [(["6"], "require", None)]),
                ("act_y", [(["8"], "require", None)]),
            ],
        )
        result = handle_model_summary_table(server, _P_PARAMS)
        rows = _rows(result)
        assert rows["act_x"]["rfcTagsCovered"] == []
        assert rows["act_y"]["rfcCoverageCount"] == 0
        assert result["totals"]["rfcTagsCovered"] == 0
        assert result["totals"]["rfcTagsTotal"] == 2

    def test_no_manifest_found_credits_nothing(self, tmp_path):
        """protocol-testing/p/ exists with no *_requirements.yaml: 0 everywhere."""
        server = _small_server(tmp_path, [("act_x", [(["p:1"], "require", None)])])
        result = handle_model_summary_table(server, _P_PARAMS)
        row = _rows(result)["act_x"]
        assert row["rfcTagsCovered"] == []
        assert row["rfcCoverageCount"] == 0
        assert result["totals"]["rfcTagsCovered"] == 0
        assert result["totals"]["rfcTagsTotal"] == 0


class TestRowUnionIsTheTotalsCoveredSet:
    def _check(self, result, expected):
        assert _union(result) == expected
        assert len(_union(result)) == result["totals"]["rfcTagsCovered"]
        for row in result["rows"]:
            assert row["rfcCoverageCount"] == len(row["rfcTagsCovered"])

    def test_scope_p(self, tmp_path):
        """Scope p: the rows' union is {p:1, p:2}, the totals' covered set."""
        server = _server(tmp_path)
        result = handle_model_summary_table(server, _P_PARAMS)
        self._check(result, {"p:1", "p:2"})

    def test_no_protocol(self, tmp_path):
        """No protocol: the union is the four exact ids the rows tag."""
        server = _server(tmp_path)
        result = handle_model_summary_table(server, {})
        self._check(result, {"p:1", "q:1", "p:2", "q:2"})

    def test_no_workspace_root(self, tmp_path):
        """No root: the loaded ids stand in, and the union is {p:1, q:1, p:2}."""
        server = _server(tmp_path, root=False)
        result = handle_model_summary_table(server, _P_PARAMS)
        self._check(result, {"p:1", "q:1", "p:2"})
