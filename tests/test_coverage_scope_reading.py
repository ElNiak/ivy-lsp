"""Every ``ivy_coverage`` reply names its scope reading; a test with no test scope is refused.

``relative_path`` is read one of three ways -- a test's test scope, a directory, or
one file -- or, when it is omitted, as the whole model. Each mode's reply says which
under ``scope_reading {path, read_as, files}``, with counts and outcome unchanged.
A path placed and named as a test that holds no test scope is refused, ERROR
``no_test_scope``, naming the cause: no requirement graph, a graph that holds no
test scopes at all, or a graph that does not hold this test. The context banner's
Scope line is read from ``scope_reading``.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))

from ivy_lsp.core.analysis.requirement_graph import (  # noqa: E402
    ActionNode,
    EdgeType,
    RequirementGraph,
    RequirementNode,
    StateVarNode,
)
from ivy_lsp.core.analysis.test_scope import (  # noqa: E402
    ScopedRequirementModel,
    TestScope,
)
from ivy_lsp.mcp import outcome as _outcome  # noqa: E402
from tests.helpers.mcp_helpers import extract_text  # noqa: E402

QUIC = "protocol-testing/quic"
HELD = f"{QUIC}/quic_tests/client_tests/quic_client_test_held.ivy"
UNHELD = f"{QUIC}/quic_tests/client_tests/quic_client_test_unheld.ivy"
FRAME = f"{QUIC}/quic_stack/quic_frame.ivy"
TYPES = f"{QUIC}/quic_stack/quic_types.ivy"
STACK = f"{QUIC}/quic_stack"
# Beneath the stack directory, outside the held test's scope; not on disk.
OTHER = f"{QUIC}/quic_stack/quic_other.ivy"
COVERAGE_MODES = ["matrix", "stats", "gaps", "diff"]


@pytest.fixture
def quic_workspace(tmp_path):
    """A quic protocol directory: two stack files, a held test, an unheld one.

    ``quic_frame.ivy`` carries ``[rfc9000:4.1]`` and the held test ``[rfc9000:8.1]``;
    the unheld test is placed and named as a test and carries nothing.
    """
    root = tmp_path.resolve()
    quic = root / QUIC
    (quic / "quic_stack").mkdir(parents=True)
    (quic / "quic_tests" / "client_tests").mkdir(parents=True)
    (quic / "quic_requirements.yaml").write_text(
        "rfc: RFC9000\n"
        "requirements:\n"
        "  rfc9000:4.1:\n"
        "    text: Sender MUST open connection before sending.\n"
        "    section: '4.1'\n"
        "    level: MUST\n"
        "    layer: transport\n"
        "    testable: true\n"
        "  rfc9000:8.1:\n"
        "    text: Receiver SHOULD validate address.\n"
        "    section: '8.1'\n"
        "    level: SHOULD\n"
        "    layer: transport\n"
        "    testable: true\n"
    )
    (root / TYPES).write_text("#lang ivy1.7\n\ntype cid\n")
    (root / FRAME).write_text(
        "#lang ivy1.7\n"
        "\n"
        "include quic_types\n"
        "\n"
        "action send(src:cid, dst:cid)\n"
        "\n"
        "before send {\n"
        "    require src ~= dst; # [rfc9000:4.1]\n"
        "}\n"
    )
    (root / HELD).write_text(
        "#lang ivy1.7\n"
        "\n"
        "include quic_frame\n"
        "\n"
        "action recv(src:cid, dst:cid)\n"
        "\n"
        "before recv {\n"
        "    require src ~= dst; # [rfc9000:8.1]\n"
        "}\n"
        "\n"
        "export send\n"
    )
    (root / UNHELD).write_text("#lang ivy1.7\n")
    return root


def _scope(root, test, closure, kind="entry_point"):
    """A test scope over *closure*, every path absolute under *root*."""
    return TestScope(
        test_file=str(root / test),
        include_closure=frozenset(str(root / f) for f in closure),
        exported_actions=frozenset({"send"}),
        imported_actions=frozenset(),
        tester_role="client",
        kind=kind,
    )


def _graph_holding(*scopes):
    graph = ScopedRequirementModel()
    for scope in scopes:
        graph.register_test_scope(scope)
    return graph


def _held_graph(root):
    return _graph_holding(_scope(root, HELD, [HELD, FRAME, TYPES]))


def _returning(graph):
    async def get_req_graph():
        return graph

    return get_req_graph


def _app_with_graph(root, graph):
    """Run ``start_mcp`` over *root*, its tool context's graph set to *graph*.

    Returns:
        ``(app, ctx)``, so a test can hand the context another graph later.
    """
    from ivy_lsp.mcp import startup

    seen = []
    real = startup.create_mcp_app

    def capture(ctx):
        seen.append(ctx)
        return real(ctx)

    with patch.object(startup, "create_mcp_app", side_effect=capture):
        app = startup.start_mcp(workspace_root=str(root), _return_app=True)
    (ctx,) = seen
    ctx.get_req_graph = _returning(graph)
    return app, ctx


async def _call(app, **args) -> dict:
    return json.loads(extract_text(await app.call_tool("ivy_coverage", args)))


async def _mode(app, mode, path=None) -> dict:
    """Call *mode* at *path*; a diff first takes its stats baseline there."""
    args = {"mode": mode} if path is None else {"mode": mode, "relative_path": path}
    if mode == "diff":
        await _call(app, **{**args, "mode": "stats"})
    return await _call(app, **args)


def _assert_refused(data, path, cause):
    assert data["success"] is False
    assert "scope_reading" not in data
    outcome = data["outcome"]
    assert outcome["status"] == _outcome.ERROR
    assert outcome["reason"] == "no_test_scope"
    assert _outcome.next_action(outcome["status"]) == "fix_environment"
    for text in (data["message"], outcome["detail"]):
        assert path in text
        assert cause in text


# ---------------------------------------------------------------------------
# The reading, by kind and by mode
# ---------------------------------------------------------------------------


class TestTheReadingByKind:
    @pytest.mark.asyncio
    async def test_a_held_test_reads_as_its_test_scope(self, quic_workspace):
        app, _ = _app_with_graph(quic_workspace, _held_graph(quic_workspace))

        data = await _mode(app, "stats", HELD)

        assert data["scope_reading"] == {
            "path": HELD,
            "read_as": "test_scope",
            "files": 3,
        }
        assert data["covered"] == 2

    @pytest.mark.asyncio
    async def test_a_directory_reads_as_the_discovered_files_beneath_it(
        self, quic_workspace
    ):
        app, _ = _app_with_graph(quic_workspace, _held_graph(quic_workspace))

        data = await _mode(app, "stats", STACK)

        assert data["scope_reading"] == {
            "path": STACK,
            "read_as": "directory",
            "files": 2,
        }
        assert data["covered"] == 1

    @pytest.mark.asyncio
    async def test_a_stack_file_reads_as_one_file(self, quic_workspace):
        app, _ = _app_with_graph(quic_workspace, _held_graph(quic_workspace))

        data = await _mode(app, "stats", FRAME)

        assert data["scope_reading"] == {"path": FRAME, "read_as": "file", "files": 1}
        assert data["covered"] == 1

    @pytest.mark.asyncio
    async def test_no_path_reads_as_the_whole_model(self, quic_workspace):
        app, _ = _app_with_graph(quic_workspace, _held_graph(quic_workspace))

        data = await _mode(app, "stats")

        assert data["scope_reading"] == {
            "path": None,
            "read_as": "whole_model",
            "files": 4,
        }

    @pytest.mark.asyncio
    async def test_an_empty_scope_names_its_reading_and_no_scope_key(
        self, quic_workspace
    ):
        app, _ = _app_with_graph(quic_workspace, _held_graph(quic_workspace))

        data = await _mode(app, "stats", TYPES)

        assert data["empty_scope"] is True
        assert data["scope_reading"] == {"path": TYPES, "read_as": "file", "files": 1}
        assert "scope" not in data


class TestTheReadingByMode:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["matrix", "stats", "gaps"])
    async def test_every_mode_names_the_reading(self, quic_workspace, mode):
        app, _ = _app_with_graph(quic_workspace, _held_graph(quic_workspace))

        data = await _mode(app, mode, HELD)

        assert data["scope_reading"] == {
            "path": HELD,
            "read_as": "test_scope",
            "files": 3,
        }

    @pytest.mark.asyncio
    async def test_diff_names_both_readings_and_no_warning_when_they_agree(
        self, quic_workspace
    ):
        app, _ = _app_with_graph(quic_workspace, _held_graph(quic_workspace))

        data = await _mode(app, "diff", HELD)

        reading = {"path": HELD, "read_as": "test_scope", "files": 3}
        assert data["baseline_scope_reading"] == reading
        assert data["current_scope_reading"] == reading
        assert not any("scope reading" in w for w in data.get("warnings", []))

    @pytest.mark.asyncio
    async def test_diff_warns_when_the_baseline_was_read_another_way(
        self, quic_workspace
    ):
        """A harness reads as its test scope, then as one file once the graph drops it."""
        harness = _graph_holding(
            _scope(quic_workspace, FRAME, [FRAME, TYPES], kind="harness")
        )
        app, ctx = _app_with_graph(quic_workspace, harness)
        await _call(app, mode="stats", relative_path=FRAME)

        ctx.get_req_graph = _returning(RequirementGraph())
        data = await _call(app, mode="diff", relative_path=FRAME)

        assert data["baseline_scope_reading"] == {
            "path": FRAME,
            "read_as": "test_scope",
            "files": 2,
        }
        assert data["current_scope_reading"] == {
            "path": FRAME,
            "read_as": "file",
            "files": 1,
        }
        (warning,) = [w for w in data["warnings"] if "scope reading" in w]
        assert "test_scope" in warning
        assert "file" in warning


# ---------------------------------------------------------------------------
# The reading on its own, as ``read_scope`` returns it
# ---------------------------------------------------------------------------


async def _read(ctx, path):
    from ivy_lsp.mcp.tools._helpers import read_scope

    return await read_scope(path, ctx=ctx, tool="ivy_coverage")


def _item(file):
    return SimpleNamespace(file=file)


class TestReadScope:
    @pytest.mark.asyncio
    async def test_no_path_keeps_every_item_even_one_with_no_file(self, quic_workspace):
        _, ctx = _app_with_graph(quic_workspace, _held_graph(quic_workspace))
        items = [_item(str(quic_workspace / FRAME)), _item("")]

        read = await _read(ctx, None)

        assert read.holds is None
        assert read.reading["read_as"] == "whole_model"
        assert read.is_test_scope is False
        assert read.keep(items) == items
        assert read.keep(items) is not items

    @pytest.mark.asyncio
    async def test_a_directory_holds_the_files_beneath_it_only(self, quic_workspace):
        _, ctx = _app_with_graph(quic_workspace, _held_graph(quic_workspace))

        read = await _read(ctx, STACK)

        assert read.holds(str(quic_workspace / FRAME))
        assert not read.holds(str(quic_workspace / HELD))
        assert read.is_test_scope is False

    @pytest.mark.asyncio
    async def test_a_held_test_holds_its_closure_only(self, quic_workspace):
        _, ctx = _app_with_graph(quic_workspace, _held_graph(quic_workspace))

        read = await _read(ctx, HELD)

        assert read.is_test_scope is True
        for rel in (HELD, FRAME, TYPES):
            assert read.holds(str(quic_workspace / rel))
        assert not read.holds(str(quic_workspace / UNHELD))

    @pytest.mark.asyncio
    async def test_a_stack_file_holds_itself_only(self, quic_workspace):
        _, ctx = _app_with_graph(quic_workspace, _held_graph(quic_workspace))

        read = await _read(ctx, FRAME)

        assert read.holds(str(quic_workspace / FRAME))
        assert not read.holds(str(quic_workspace / TYPES))
        assert not read.holds(str(quic_workspace / HELD))
        assert read.is_test_scope is False

    @pytest.mark.asyncio
    async def test_a_placed_test_with_no_test_scope_is_refused(self, quic_workspace):
        _, ctx = _app_with_graph(quic_workspace, _held_graph(quic_workspace))

        read = await _read(ctx, UNHELD)

        assert isinstance(read, dict)
        assert read["success"] is False
        assert read["outcome"]["reason"] == "no_test_scope"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("path", [None, STACK, HELD, FRAME])
    async def test_the_reading_is_the_one_stats_names(self, quic_workspace, path):
        app, ctx = _app_with_graph(quic_workspace, _held_graph(quic_workspace))

        read = await _read(ctx, path)

        assert read.reading == (await _mode(app, "stats", path))["scope_reading"]


# ---------------------------------------------------------------------------
# Every list of a gaps reply reads the reply's reading
# ---------------------------------------------------------------------------

# (relative path, requirement's line, state variable's line) of each file the
# gaps graph puts nodes in; every file also declares an action on line 1, and
# quic_types.ivy holds no requirement.
_GAPS_NODES = {
    "held": (HELD, 7, 3),
    "frame": (FRAME, 8, 4),
    "types": (TYPES, None, 3),
    "other": (OTHER, 6, 2),
}


def _gaps_graph(root, *, state_vars=True):
    """The held test's graph, with gap items in its files and in one beside them.

    Every file in ``_GAPS_NODES`` declares an action and a state variable, and
    all but ``quic_types.ivy`` an orphan requirement. Each requirement monitors
    an action the graph does not hold, and its ``formulaText`` is its file's
    key. The state variable ``v_<key>`` is read by nothing, except ``v_types``,
    read only by the requirement in ``quic_other.ivy``, outside the held test's
    scope.
    """
    graph = _held_graph(root)
    for key, (rel, req_line, _) in _GAPS_NODES.items():
        if req_line is None:
            continue
        path = str(root / rel)
        graph.add_file_requirements(
            path,
            [
                RequirementNode(
                    id=f"{path}:{req_line}",
                    kind="require",
                    formula_text=key,
                    line=req_line,
                    col=0,
                    file=path,
                    monitor_action=f"absent_{key}",
                    mixin_kind="before",
                )
            ],
        )
    # Actions and state variables after the requirements: add_file_requirements
    # removes a file's nodes first.
    for key, (rel, _, _) in _GAPS_NODES.items():
        graph.add_action(
            ActionNode(
                id=f"a_{key}",
                name=f"a_{key}",
                qualified_name=f"quic.a_{key}",
                file=str(root / rel),
                line=1,
                protocol="",
            )
        )
    if state_vars:
        for key, (rel, _, var_line) in _GAPS_NODES.items():
            graph.add_state_var(
                StateVarNode(
                    id=f"v_{key}",
                    name=f"v_{key}",
                    qualified_name=f"quic.v_{key}",
                    file=str(root / rel),
                    line=var_line,
                    is_relation=False,
                    protocol="",
                )
            )
        other = str(root / OTHER)
        graph.add_edge(f"{other}:{_GAPS_NODES['other'][1]}", EdgeType.READS, "v_types")
    return graph


def _gaps_app(root, graph):
    """``_app_with_graph``, its handler reading *graph* as the overlay does.

    ``ctx.make_viz_server_proxy`` is the server's own method and reads the
    server's graph, not the patched ``ctx.get_req_graph``. The handler reads
    only ``server.indexer.requirement_graph`` (and ``initializing`` when there
    is no indexer), so a plain object stands in for the server.
    """
    app, ctx = _app_with_graph(root, graph)

    async def make_viz_server_proxy():
        return SimpleNamespace(
            indexer=SimpleNamespace(requirement_graph=graph),
            initializing=False,
            workspace_root=str(root),
        )

    ctx.make_viz_server_proxy = make_viz_server_proxy
    return app, ctx


def _gap_lists(data):
    return (
        {v["name"] for v in data["unguardedStateVars"]},
        {o["formulaText"] for o in data["orphanRequirements"]},
    )


def _held_totals(data):
    summary = data["summary"]
    return (
        summary["totalActions"],
        summary["totalRequirements"],
        summary["totalStateVars"],
    )


# Each reading's read_as, its unguarded variables, its orphans' keys, and its
# summary's (totalActions, totalRequirements, totalStateVars).
_READINGS = {
    HELD: (
        "test_scope",
        {"v_held", "v_frame", "v_types"},
        {"held", "frame"},
        (3, 2, 3),
    ),
    STACK: ("directory", {"v_frame", "v_other"}, {"frame", "other"}, (3, 2, 3)),
    FRAME: ("file", {"v_frame"}, {"frame"}, (1, 1, 1)),
    None: (
        "whole_model",
        {"v_held", "v_frame", "v_other"},
        {"held", "frame", "other"},
        (4, 3, 4),
    ),
}


class TestGapsReadsTheRepliesReading:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("path", list(_READINGS), ids=list(map(str, _READINGS)))
    async def test_every_list_holds_the_items_of_the_files_read(
        self, quic_workspace, path
    ):
        read_as, unguarded, orphans, totals = _READINGS[path]
        app, _ = _gaps_app(quic_workspace, _gaps_graph(quic_workspace))

        data = await _mode(app, "gaps", path)

        assert data["scope_reading"]["read_as"] == read_as
        assert _gap_lists(data) == (unguarded, orphans)
        assert _held_totals(data) == totals

    @pytest.mark.asyncio
    async def test_a_test_scope_counts_only_its_own_requirements_as_guards(
        self, quic_workspace
    ):
        app, _ = _gaps_app(quic_workspace, _gaps_graph(quic_workspace))

        at_test, _ = _gap_lists(await _mode(app, "gaps", HELD))
        in_stack, _ = _gap_lists(await _mode(app, "gaps", STACK))
        whole, _ = _gap_lists(await _mode(app, "gaps"))

        assert "v_types" in at_test
        assert "v_types" not in in_stack
        assert "v_types" not in whole
        assert at_test != whole

    @pytest.mark.asyncio
    @pytest.mark.parametrize("path", list(_READINGS), ids=list(map(str, _READINGS)))
    async def test_no_reply_carries_scope_info_pattern_coverage_or_the_edges_note(
        self, quic_workspace, path
    ):
        app, _ = _gaps_app(quic_workspace, _gaps_graph(quic_workspace))

        data = await _mode(app, "gaps", path)

        assert "scopeInfo" not in data
        assert "patternCoverage" not in data
        assert not any(
            "No cross-reference edges" in note for note in data.get("notes", [])
        )

    @pytest.mark.asyncio
    async def test_a_directory_is_read_as_one_whatever_the_active_test(
        self, quic_workspace
    ):
        graph = _gaps_graph(quic_workspace)
        graph.set_active_test(str(quic_workspace / HELD))
        assert graph.get_active_scope() is not None
        app, _ = _gaps_app(quic_workspace, graph)

        data = await _mode(app, "gaps", STACK)

        assert _gap_lists(data) == _READINGS[STACK][1:3]

    @pytest.mark.asyncio
    async def test_a_graph_with_no_state_variable_says_so_and_still_passes(
        self, quic_workspace
    ):
        graph = _gaps_graph(quic_workspace, state_vars=False)
        app, _ = _gaps_app(quic_workspace, graph)

        data = await _mode(app, "gaps")

        assert data["unguardedStateVars"] == []
        (warning,) = data["warnings"]
        assert "no state variables" in warning
        # A reply with no outcome of its own gets the default one on the
        # formatted path, which the suite's raw replies leave out.
        outcome = data.get("outcome") or _outcome.default_outcome("ivy_coverage", data)
        assert outcome["status"] == _outcome.PASS


# ---------------------------------------------------------------------------
# The refusal
# ---------------------------------------------------------------------------


class TestAPlacedTestWithNoTestScopeIsRefused:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("graph", "cause"),
        [
            (None, "no requirement graph"),
            (RequirementGraph(), "holds no test scopes at all"),
            (ScopedRequirementModel(), "holds no test scopes at all"),
            ("held", "does not hold this test"),
        ],
        ids=["no-graph", "plain-graph", "graph-with-no-scopes", "graph-without-it"],
    )
    async def test_each_cause_is_named(self, quic_workspace, graph, cause):
        if graph == "held":
            graph = _held_graph(quic_workspace)
        app, _ = _app_with_graph(quic_workspace, graph)

        _assert_refused(await _mode(app, "stats", UNHELD), UNHELD, cause)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", COVERAGE_MODES)
    async def test_every_mode_refuses(self, quic_workspace, mode):
        """Every mode refuses where it would otherwise mask the refusal.

        Stats would read the test as an empty one-file scope, gaps would read keys
        off the refusal, and diff would say no baseline was cached.
        """
        app, _ = _app_with_graph(quic_workspace, _held_graph(quic_workspace))

        _assert_refused(
            await _mode(app, mode, UNHELD), UNHELD, "does not hold this test"
        )

    @pytest.mark.asyncio
    async def test_diff_refuses_before_looking_for_a_baseline(self, quic_workspace):
        app, _ = _app_with_graph(quic_workspace, _held_graph(quic_workspace))

        data = await _call(app, mode="diff", relative_path=UNHELD)

        _assert_refused(data, UNHELD, "does not hold this test")

    @pytest.mark.asyncio
    async def test_an_unplaced_file_reads_as_one_file_against_a_plain_graph(
        self, quic_workspace
    ):
        """A stack file reads as itself against the MCP process's fallback graph.

        That graph has no ``get_test_scope``; nothing raises.
        """
        app, _ = _app_with_graph(quic_workspace, RequirementGraph())

        data = await _mode(app, "stats", FRAME)

        assert data["scope_reading"] == {"path": FRAME, "read_as": "file", "files": 1}
        assert data["covered"] == 1


# ---------------------------------------------------------------------------
# The placement read the refusal shares with the scope manager
# ---------------------------------------------------------------------------


class TestThePlacementReadIsTheScopeManagers:
    @pytest.mark.parametrize(
        "rel",
        [
            "protocol-testing/quic/quic_tests/server_tests/quic_server_test_new.ivy",
            "protocol-testing/apt/apt_protocols/quic/quic_tests/client_tests/x_test.ivy",
            "protocol-testing/quic/quic_stack/frame.ivy",
            "protocol-testing/quic/quic_stack/x_test.ivy",
            "scratch_tests/probe_test.ivy",
        ],
    )
    def test_the_module_read_agrees_with_the_indexers(self, tmp_path, rel):
        from unittest.mock import MagicMock

        from ivy_lsp.core.indexer.scope_manager import placed_as_test_in_workspace
        from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer

        root = tmp_path.resolve()
        (root / "protocol-testing" / "quic").mkdir(parents=True)
        (root / "protocol-testing" / "apt").mkdir(parents=True)
        indexer = WorkspaceIndexer(str(root), MagicMock(), MagicMock())

        path = str(root / rel)
        assert placed_as_test_in_workspace(str(root), path) == (
            indexer.is_file_placed_as_test(path)
        )


# ---------------------------------------------------------------------------
# The banner's Scope line
# ---------------------------------------------------------------------------


class TestTheBannersScopeLine:
    @staticmethod
    def _banner(data):
        from ivy_lsp.mcp.tools.formatters.primitives import _format_context_banner

        return _format_context_banner(data)

    def test_a_test_scope_reading_is_named_with_its_file_count(self):
        banner = self._banner(
            {
                "_context": {"workspace": "quic", "layers": ["quic"]},
                "scope_reading": {"path": HELD, "read_as": "test_scope", "files": 66},
            }
        )

        assert f"**Scope**: {HELD} (test scope, 66 files)" in banner
        assert "Mirror" not in banner

    def test_one_file_is_counted_in_the_singular(self):
        banner = self._banner(
            {"scope_reading": {"path": FRAME, "read_as": "file", "files": 1}}
        )

        assert f"**Scope**: {FRAME} (file, 1 file)" in banner

    def test_the_whole_model_is_named_without_a_path(self):
        banner = self._banner(
            {
                "_context": {"workspace": "quic", "layers": ["quic"]},
                "scope_reading": {"path": None, "read_as": "whole_model", "files": 4},
            }
        )

        assert "**Scope**: whole model (4 files)" in banner

    def test_an_old_mirror_key_renders_no_mirror_line(self):
        banner = self._banner(
            {
                "_context": {
                    "workspace": "quic",
                    "layers": ["quic"],
                    "mirror": HELD,
                    "closure_size": 3,
                }
            }
        )

        assert "Mirror" not in banner
