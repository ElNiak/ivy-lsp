"""Every ``ivy_coverage`` reply names its scope reading; a test with no test scope is refused.

``relative_path`` is read one of three ways -- a test's test scope, a directory, or
one file -- or, when it is omitted, as the whole model. Each mode's reply says which
under ``scope_reading {path, read_as, files}``, with counts and outcome unchanged.
A path placed and named as a test that holds no test scope is refused, ERROR
``no_test_scope``, naming the cause: a graph that holds no test scopes at all, or a
graph that does not hold this test (with no graph yet, the reply is the graph's
not-ready answer, ``test_graph_build_status.py``). The context banner's Scope line is
read from ``scope_reading``.
"""

import json
import os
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
    async def get_req_graph_or_none(timeout: float = 0.0):
        return graph

    return get_req_graph_or_none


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
    ctx.get_req_graph_or_none = _returning(graph)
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

        ctx.get_req_graph_or_none = _returning(RequirementGraph())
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
    async def test_no_path_credits_the_counted_files_items_only(self, quic_workspace):
        """Credit follows the count: an item from no counted file is never kept."""
        _, ctx = _app_with_graph(quic_workspace, _held_graph(quic_workspace))
        counted = _item(str(quic_workspace / FRAME))
        excluded = quic_workspace / QUIC / "build" / "loose.ivy"
        excluded.parent.mkdir()
        excluded.write_text("#lang ivy1.7\n")
        items = [counted, _item(str(excluded)), _item("")]

        read = await _read(ctx, None)

        assert read.holds is None
        assert read.reading["read_as"] == "whole_model"
        assert read.is_test_scope is False
        assert read.keep(items) == [counted]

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
# The workspace files a reading holds
# ---------------------------------------------------------------------------

WORKSPACE = [TYPES, FRAME, HELD, UNHELD]


def _absolute(root, rels):
    return {str(root / rel) for rel in rels}


def _assert_absolute_and_distinct(files):
    assert all(os.path.isabs(f) and ".." not in Path(f).parts for f in files)
    assert len(set(files)) == len(files)


@pytest.fixture
def stdlib_file(tmp_path_factory):
    """A standard-library file: included by a test, outside the workspace."""
    path = tmp_path_factory.mktemp("include") / "collections.ivy"
    path.write_text("#lang ivy1.7\n")
    return path


class TestTheWorkspaceFilesAReadingHolds:
    @pytest.mark.asyncio
    async def test_the_whole_model_holds_every_discovered_file(self, quic_workspace):
        _, ctx = _app_with_graph(quic_workspace, _held_graph(quic_workspace))

        read = await _read(ctx, None)

        _assert_absolute_and_distinct(read.workspace_files)
        assert set(read.workspace_files) == _absolute(quic_workspace, WORKSPACE)
        assert read.reading["files"] == len(read.workspace_files)

    @pytest.mark.asyncio
    async def test_the_whole_model_leaves_out_the_excluded_paths(self, quic_workspace):
        _, ctx = _app_with_graph(quic_workspace, _held_graph(quic_workspace))
        ctx.get_exclude_paths = lambda: (f"{QUIC}/quic_tests",)

        read = await _read(ctx, None)

        assert set(read.workspace_files) == _absolute(quic_workspace, [TYPES, FRAME])
        assert read.reading["files"] == 2

    @pytest.mark.asyncio
    async def test_a_directory_holds_the_discovered_files_beneath_it(
        self, quic_workspace
    ):
        _, ctx = _app_with_graph(quic_workspace, _held_graph(quic_workspace))

        read = await _read(ctx, STACK)

        _assert_absolute_and_distinct(read.workspace_files)
        assert set(read.workspace_files) == _absolute(quic_workspace, [TYPES, FRAME])
        assert read.reading["files"] == 2

    @pytest.mark.asyncio
    async def test_a_test_scope_holds_its_closures_workspace_files_only(
        self, quic_workspace, stdlib_file
    ):
        scope = _scope(quic_workspace, HELD, [HELD, FRAME, TYPES])
        closure = scope.include_closure | {str(stdlib_file)}
        graph = _graph_holding(
            TestScope(
                test_file=scope.test_file,
                include_closure=frozenset(closure),
                exported_actions=scope.exported_actions,
                imported_actions=scope.imported_actions,
                tester_role=scope.tester_role,
                kind=scope.kind,
            )
        )
        _, ctx = _app_with_graph(quic_workspace, graph)

        read = await _read(ctx, HELD)

        _assert_absolute_and_distinct(read.workspace_files)
        assert set(read.workspace_files) == _absolute(
            quic_workspace, [HELD, FRAME, TYPES]
        )
        assert str(stdlib_file) not in read.workspace_files
        # The reading still counts every file of the test scope.
        assert read.reading["files"] == 4

    @pytest.mark.asyncio
    async def test_a_workspace_file_holds_itself(self, quic_workspace):
        _, ctx = _app_with_graph(quic_workspace, _held_graph(quic_workspace))

        read = await _read(ctx, FRAME)

        assert read.workspace_files == (str(quic_workspace / FRAME),)

    @pytest.mark.asyncio
    async def test_a_file_that_is_no_workspace_file_is_refused(self, quic_workspace):
        """Read as one file it would credit nothing and count nothing: vacuous."""
        _, ctx = _app_with_graph(quic_workspace, _held_graph(quic_workspace))
        path = f"{QUIC}/quic_requirements.yaml"

        refused = await _read(ctx, path)

        outcome = refused["outcome"]
        assert (outcome["status"], outcome["reason"]) == (
            _outcome.ERROR,
            "no_files_matched",
        )
        assert outcome["detail"] == (
            f"{path} is not an .ivy file, so no workspace file, so a coverage "
            "reading of it would pass vacuously."
        )

    def test_a_reading_built_without_them_holds_none(self):
        from ivy_lsp.mcp.tools._helpers import ScopeRead

        assert ScopeRead({"path": None}, None).workspace_files == ()


class TestWorkspaceMembers:
    def test_the_resolvers_files_are_members_by_real_path_in_input_order(
        self, quic_workspace, tmp_path_factory
    ):
        from ivy_lsp.mcp.tools._helpers import workspace_members

        link = tmp_path_factory.mktemp("links") / "quic"
        link.symlink_to(quic_workspace / QUIC, target_is_directory=True)
        _, ctx = _app_with_graph(quic_workspace, _held_graph(quic_workspace))
        through_link = str(link / "quic_stack" / "quic_frame.ivy")
        given = [
            str(quic_workspace / HELD),
            "/elsewhere/collections.ivy",
            through_link,
            str(quic_workspace / TYPES),
        ]

        members = workspace_members(ctx, given)

        assert members == (given[0], through_link, given[3])

    def test_with_no_resolver_the_contexts_discovery_is_read(self, quic_workspace):
        from ivy_lsp.mcp.context import ToolContext
        from ivy_lsp.mcp.tools._helpers import workspace_members

        ctx = ToolContext(root=str(quic_workspace), staging_dir=None)
        # Standalone discovery returns root-relative paths.
        ctx.find_ivy_files = lambda _root: [FRAME, TYPES]

        members = workspace_members(
            ctx, iter([str(quic_workspace / HELD), str(quic_workspace / TYPES)])
        )

        assert members == (str(quic_workspace / TYPES),)

    def test_a_bare_context_has_no_workspace_files(self, quic_workspace):
        """A context whose discovery was never wired finds nothing, and says so."""
        from ivy_lsp.mcp.context import ToolContext
        from ivy_lsp.mcp.tools._helpers import workspace_members

        ctx = ToolContext(root=str(quic_workspace), staging_dir=None)

        assert workspace_members(ctx, [str(quic_workspace / TYPES)]) == ()


@pytest.fixture(scope="module")
def real_workspace_indexer(bgp_protocol_dir):
    """The real workspace, indexed as a Language Server indexes it, no workspace set.

    The root is the one holding the ``protocol-testing`` the bgp fixture sits in;
    the resolver is built from its ``.ivyworkspace`` as the server builds it. The
    lexer-only parser scans every file and computes the test scopes, and starts
    no deep index.
    """
    from ivy_lsp.core.indexer.include_resolver import IncludeResolver
    from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
    from ivy_lsp.core.parsing.fallback_parser import FallbackOnlyParser
    from ivy_lsp.core.workspace.detection import detect_ivy_workspace

    root = os.path.realpath(os.path.join(bgp_protocol_dir, os.pardir, os.pardir))
    config = detect_ivy_workspace(start_dir=root)
    if config.workspace_root != root or not config.workspace_layers:
        pytest.skip(f"no layered .ivyworkspace at {root}")
    resolver = IncludeResolver(
        root,
        ivy_include_path=os.path.join(root, config.standard_library),
        exclude_paths=config.exclude_paths,
        include_paths=config.include_paths,
        workspace_layers=config.workspace_layers,
    )
    resolver.create_staging_directory()
    resolver.build_layered_staging()
    indexer = WorkspaceIndexer(root, FallbackOnlyParser(), resolver)
    indexer.index_workspace()
    yield indexer
    resolver.cleanup_staging()


@pytest.mark.real_spec
class TestTheRealWorkspaceIsCompletable:
    """Every workspace file a reading holds is one the start-up passes analyse.

    Otherwise a reading could never be complete: it would wait on a file that
    no pass analyses.
    """

    @staticmethod
    def _sidecar(indexer):
        from unittest.mock import MagicMock

        from ivy_lsp.mcp.context import ToolContext

        server = MagicMock()
        server._indexer = indexer
        server._initializing = False
        server.analysis_pipeline = None
        return ToolContext.from_lsp_server(server)

    @pytest.mark.asyncio
    async def test_the_whole_model_and_a_bgp_test_scope(self, real_workspace_indexer):
        indexer = real_workspace_indexer
        covered = {os.path.realpath(f) for f in indexer.covered_files()}
        ctx = self._sidecar(indexer)
        bgp_tests = [
            t for t in indexer.requirement_graph.list_test_files() if "/bgp/" in t
        ]
        assert covered and bgp_tests

        whole = await _read(ctx, None)
        test = await _read(ctx, os.path.relpath(bgp_tests[0], ctx.root))

        assert test.is_test_scope
        for read in (whole, test):
            assert read.workspace_files
            _assert_absolute_and_distinct(read.workspace_files)
            assert {os.path.realpath(f) for f in read.workspace_files} <= covered
        # The test scope's include closure also holds standard-library files,
        # which the reading counts and no start-up pass analyses.
        assert test.reading["files"] > len(test.workspace_files)
        assert len(whole.workspace_files) == whole.reading["files"]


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
    server's graph, not the patched ``ctx.get_req_graph_or_none``. The handler reads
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
            (RequirementGraph(), "holds no test scopes at all"),
            (ScopedRequirementModel(), "holds no test scopes at all"),
            ("held", "does not hold this test"),
        ],
        ids=["plain-graph", "graph-with-no-scopes", "graph-without-it"],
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


# ---------------------------------------------------------------------------
# A reply reads only the files the semantic model has analysed
# ---------------------------------------------------------------------------

from ivy_lsp.core.adapters.null_adapter import (  # noqa: E402
    NullAstEnrichmentAdapter,
    NullCompilerAdapter,
)
from ivy_lsp.core.indexer.include_resolver import IncludeResolver  # noqa: E402
from ivy_lsp.core.indexer.workspace_indexer import DeepIndexWindow  # noqa: E402
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline  # noqa: E402
from ivy_lsp.core.semantic.model import SemanticModel  # noqa: E402
from tests.helpers.null_parser import NullParserAdapter  # noqa: E402

#: The deep index's run once it has finished, as the indexer reports it.
_DEEP_INDEX_FINISHED = DeepIndexWindow(
    run=1,
    open=False,
    files=frozenset(),
    attempted=frozenset(),
    reread=1,
    of=1,
)


def _idle_advice(n, m):
    return (
        f"{m - n} of {m} files in this scope are not analysed, and the counts "
        "read the analysed files only. The server analyses a file when it is "
        "opened, or at its next start."
    )


def _indexing_advice(n, m):
    return (
        "This server is still indexing the workspace, and its analysis pass "
        f"follows: {n} of {m} files in this scope are analysed, and the counts "
        "read those only. Retry once the analysis ends."
    )


def _analysing_advice(k, total, n, m):
    return (
        f"This server is still analysing its files ({k} of {total} done): {n} of "
        f"{m} files in this scope are analysed, and the counts read those only. "
        "Retry once the analysis ends."
    )


def _empty_model(server):
    """Give *server* an empty semantic model and a pipeline that fills it."""
    model = SemanticModel()
    server._semantic_model = model
    server.analysis_pipeline = AnalysisPipeline(
        model=model,
        parser_adapter=NullParserAdapter(),
        enrichment_adapter=NullAstEnrichmentAdapter(),
        compiler_adapter=NullCompilerAdapter(),
    )


def _sidecar_app(root, graph):
    """A Language Server's sidecar over *root*: an empty model, a finished deep index.

    Returns:
        ``(app, server)``; the server's pipeline analyses files with
        :func:`_analyse`, and :func:`_empty_model` starts it empty again.
    """
    from ivy_lsp.mcp.server import create_mcp_app

    ctx, server = _sidecar_context(root, graph)
    return create_mcp_app(ctx), server


def _sidecar_context(root, graph):
    """The tool context of :func:`_sidecar_app`, and its server."""
    from unittest.mock import MagicMock

    from ivy_lsp.mcp.context import ToolContext

    server = MagicMock()
    server._indexer = SimpleNamespace(
        resolver=IncludeResolver(str(root)),
        _workspace_root=str(root),
        requirement_graph=graph,
        deep_index_window=lambda: _DEEP_INDEX_FINISHED,
    )
    server._initializing = False
    server._workspace_context = None
    _empty_model(server)
    return ToolContext.from_lsp_server(server), server


def _analyse(server, root, *rels):
    """Analyse *rels* through Tier 1, as an open or the bulk pass does."""
    for rel in rels:
        path = str(root / rel)
        server.analysis_pipeline.run_tier1(Path(path).read_text(), path)


def _stub_record(analysed, phase="idle", bulk_pass=None):
    """A ``read_analysis_record`` whose model has analysed *analysed* only."""

    def read(files, tier):
        files = list(files)
        return {
            "of": len(files),
            "unanalysed": [f for f in files if f not in analysed],
            "phase": phase,
            "bulk_pass": bulk_pass,
        }

    return read


def _assert_in_the_window(data, n, m, advice):
    outcome = data["outcome"]
    assert (outcome["status"], outcome["reason"]) == (
        _outcome.INCOMPLETE,
        "still_computing",
    )
    assert data["analysed"] == {"files": n, "of": m}
    assert data["warnings"].count(advice) == 1
    # The one warning that may name ivy_index is the judged-coverage reader's,
    # which reads its own index; no warning of this reading names it.
    naming_ivy_index = [w for w in data["warnings"] if "ivy_index" in w]
    assert all(
        w.startswith("Judged coverage was not computed:") for w in naming_ivy_index
    ), naming_ivy_index


def _assert_complete(data, m):
    assert data["analysed"] == {"files": m, "of": m}
    assert data["outcome"]["reason"] != "still_computing"
    assert not any("analys" in w for w in data.get("warnings", []))


class TestTheSidecarCountsTheAnalysedFilesOnly:
    """A sidecar's model fills one analysed file at a time; a reply says how far.

    Until every workspace file of the scope is analysed, the reply is
    INCOMPLETE ``still_computing`` and its counts read the analysed files only.
    """

    @pytest.mark.asyncio
    async def test_with_no_file_analysed_stats_credits_nothing_and_is_incomplete(
        self, quic_workspace
    ):
        app, _ = _sidecar_app(quic_workspace, _held_graph(quic_workspace))

        data = await _call(app, mode="stats")

        assert data["covered"] == 0
        _assert_in_the_window(data, 0, 4, _idle_advice(0, 4))
        assert not any("ivy_index" in w for w in data["warnings"]), data["warnings"]

    @pytest.mark.asyncio
    async def test_with_one_file_analysed_only_its_tags_are_credited(
        self, quic_workspace
    ):
        app, server = _sidecar_app(quic_workspace, _held_graph(quic_workspace))
        _analyse(server, quic_workspace, FRAME)

        data = await _call(app, mode="stats")

        assert (data["covered"], data["uncovered_ids"]) == (1, ["rfc9000:8.1"])
        assert data["outcome"]["status"] != _outcome.PASS
        _assert_in_the_window(data, 1, 4, _idle_advice(1, 4))

    @pytest.mark.asyncio
    async def test_with_every_file_analysed_the_reply_is_the_whole_models(
        self, quic_workspace
    ):
        app, server = _sidecar_app(quic_workspace, _held_graph(quic_workspace))
        _analyse(server, quic_workspace, *WORKSPACE)
        whole, _ = _app_with_graph(quic_workspace, _held_graph(quic_workspace))

        data = await _call(app, mode="stats")
        built_whole = await _call(whole, mode="stats")

        assert data["covered"] == built_whole["covered"] == 2
        assert data["outcome"] == built_whole["outcome"]
        _assert_complete(data, 4)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "rels, covered",
        [((), 0), ((FRAME,), 1), (tuple(WORKSPACE), 2)],
        ids=["none", "one", "all"],
    )
    async def test_matrix_credits_the_analysed_files_tags(
        self, quic_workspace, rels, covered
    ):
        app, server = _sidecar_app(quic_workspace, _held_graph(quic_workspace))
        _analyse(server, quic_workspace, *rels)

        data = await _call(app, mode="matrix", max_items=0)

        assert data["covered"] == covered
        if len(rels) < len(WORKSPACE):
            _assert_in_the_window(data, len(rels), 4, _idle_advice(len(rels), 4))
        else:
            assert data["outcome"]["status"] == _outcome.PASS
            _assert_complete(data, 4)

    @pytest.mark.asyncio
    async def test_a_test_scope_is_complete_once_its_workspace_files_are(
        self, quic_workspace, stdlib_file
    ):
        """A standard-library file no pass analyses never holds a reading open."""
        scope = _scope(quic_workspace, HELD, [HELD, FRAME, TYPES])
        graph = _graph_holding(
            TestScope(
                test_file=scope.test_file,
                include_closure=scope.include_closure | {str(stdlib_file)},
                exported_actions=scope.exported_actions,
                imported_actions=scope.imported_actions,
                tester_role=scope.tester_role,
                kind=scope.kind,
            )
        )
        app, server = _sidecar_app(quic_workspace, graph)
        _analyse(server, quic_workspace, HELD, FRAME)

        before = await _call(app, mode="stats", relative_path=HELD)
        _analyse(server, quic_workspace, TYPES)
        after = await _call(app, mode="stats", relative_path=HELD)

        _assert_in_the_window(before, 2, 3, _idle_advice(2, 3))
        assert after["scope_reading"]["files"] == 4
        assert after["covered"] == 2
        _assert_complete(after, 3)


class TestABaselineIsNeverTakenInTheWindow:
    @pytest.mark.asyncio
    async def test_a_diff_in_the_window_compares_nothing(self, quic_workspace):
        from ivy_lsp.mcp.tools.formatters import format_tool_result

        app, server = _sidecar_app(quic_workspace, _held_graph(quic_workspace))
        _analyse(server, quic_workspace, *WORKSPACE)
        await _call(app, mode="stats")
        _empty_model(server)
        _analyse(server, quic_workspace, FRAME)

        diff = await _call(app, mode="diff", max_items=0)

        assert (diff["new_gaps"], diff["recovered"]) == ([], [])
        assert diff["summary"] == (
            "Coverage not compared: 1 of 4 files in this scope are analysed"
        )
        assert diff["warnings"] == [_idle_advice(1, 4)]
        assert diff["current_coverage_percent"] == 50.0
        assert diff["current_scope_reading"]["read_as"] == "whole_model"
        assert "current_extraction_tiers" in diff
        assert not any(k.startswith("baseline") for k in diff)
        assert "delta_percent" not in diff
        _assert_in_the_window(diff, 1, 4, _idle_advice(1, 4))
        text = format_tool_result("ivy_coverage", diff)
        assert "## Coverage Diff: not compared" in text
        assert "**Analysed files**: 1 of 4" in text
        assert "**Current**: 50.0%" in text
        assert "Baseline" not in text and "Delta" not in text

    @pytest.mark.asyncio
    async def test_a_stats_in_the_window_leaves_the_complete_baseline(
        self, quic_workspace
    ):
        app, server = _sidecar_app(quic_workspace, _held_graph(quic_workspace))
        _analyse(server, quic_workspace, *WORKSPACE)
        first = await _call(app, mode="stats")
        _empty_model(server)
        _analyse(server, quic_workspace, FRAME)
        windowed = await _call(app, mode="stats")
        _empty_model(server)
        _analyse(server, quic_workspace, *WORKSPACE)

        diff = await _call(app, mode="diff", max_items=0)

        assert (first["covered"], windowed["covered"]) == (2, 1)
        assert windowed["analysed"] == {"files": 1, "of": 4}
        assert diff["delta_direction"] == "unchanged"
        assert (diff["new_gaps"], diff["recovered"]) == ([], [])
        assert diff["baseline_coverage_percent"] == first["coverage_percent"]
        assert diff["analysed"] == {"files": 4, "of": 4}


class TestTheAdviceNamesWhatTheServerIsDoing:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "phase, bulk_pass, advice",
        [
            ("indexing", None, _indexing_advice(1, 4)),
            ("analysing", {"completed": 7, "total": 9}, _analysing_advice(7, 9, 1, 4)),
            ("idle", None, _idle_advice(1, 4)),
        ],
        ids=["indexing", "analysing", "idle"],
    )
    async def test_one_advice_per_phase(self, quic_workspace, phase, bulk_pass, advice):
        app, ctx = _app_with_graph(quic_workspace, _held_graph(quic_workspace))
        ctx.read_analysis_record = _stub_record(
            {str(quic_workspace / FRAME)}, phase, bulk_pass
        )

        data = await _call(app, mode="stats")

        _assert_in_the_window(data, 1, 4, advice)
        every_advice = {
            _indexing_advice(1, 4),
            _analysing_advice(7, 9, 1, 4),
            _idle_advice(1, 4),
        }
        assert [w for w in data["warnings"] if w in every_advice] == [advice]


# Where no analysis pass will reach some of a scope's unanalysed files, the
# advice says why for each cause and promises only what will work.


def _pass_off_advice(n, m):
    return (
        "This server's analysis pass is turned off (IVY_LSP_BULK_ANALYSIS=0): "
        f"{n} of {m} files in this scope are analysed, and the counts read those "
        "only. The server analyses a file when it is opened."
    )


def _count_lead(n, m):
    return (
        f"{m - n} of {m} files in this scope are not analysed, and the counts "
        "read the analysed files only."
    )


def _outside_clause(k, where="the active workspace 'quic'"):
    return (
        f"{k} of them lie outside {where}, which no analysis pass covers: the "
        "server analyses such a file when it is opened, or at a start with a "
        "workspace that covers it."
    )


def _failed_clause(f, names):
    return (
        f"{f} of them failed their analysis ({names}): the next start fails the "
        "same way unless the file changes."
    )


def _record_naming_why(root, analysed, phase="idle", bulk_pass=None, **why):
    """A :func:`_stub_record` that also names why, its paths relative to *root*.

    *why* takes ``pass_off``, ``outside`` (relative paths), ``workspace`` and
    ``failed`` (relative path to cause), as a Language Server's record gives them.
    """
    read_analysed = _stub_record(
        {str(root / rel) for rel in analysed}, phase, bulk_pass
    )
    named = dict(why)
    if "outside" in named:
        named["outside"] = [str(root / rel) for rel in named["outside"]]
    if "failed" in named:
        named["failed"] = {str(root / rel): c for rel, c in named["failed"].items()}

    def read(files, tier):
        return {**read_analysed(files, tier), **named}

    return read


async def _stats_naming_why(root, analysed, **why) -> dict:
    app, ctx = _app_with_graph(root, _held_graph(root))
    ctx.read_analysis_record = _record_naming_why(root, analysed, **why)
    return await _call(app, mode="stats")


class TestTheAdviceNamesWhyNoPassReachesAFile:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "phase, bulk_pass",
        [
            ("indexing", None),
            ("analysing", {"completed": 7, "total": 9}),
            ("idle", None),
        ],
        ids=["indexing", "analysing", "idle"],
    )
    async def test_a_pass_turned_off_replaces_the_advice_in_every_phase(
        self, quic_workspace, phase, bulk_pass
    ):
        data = await _stats_naming_why(
            quic_workspace, [FRAME], phase=phase, bulk_pass=bulk_pass, pass_off=True
        )

        _assert_in_the_window(data, 1, 4, _pass_off_advice(1, 4))
        assert not any("Retry" in w or "next start" in w for w in data["warnings"])

    @pytest.mark.asyncio
    async def test_files_outside_the_active_workspace_follow_the_idle_lead(
        self, quic_workspace
    ):
        data = await _stats_naming_why(
            quic_workspace, [FRAME], outside=[TYPES, UNHELD], workspace="quic"
        )

        _assert_in_the_window(data, 1, 4, f"{_idle_advice(1, 4)} {_outside_clause(2)}")

    @pytest.mark.asyncio
    async def test_a_workspace_with_no_group_name_is_the_active_workspace(
        self, quic_workspace
    ):
        data = await _stats_naming_why(
            quic_workspace, [FRAME], outside=[TYPES, UNHELD], workspace=None
        )

        clause = _outside_clause(2, "the active workspace")
        _assert_in_the_window(data, 1, 4, f"{_idle_advice(1, 4)} {clause}")

    @pytest.mark.asyncio
    async def test_the_analysing_lead_keeps_its_counts_before_the_clause(
        self, quic_workspace
    ):
        data = await _stats_naming_why(
            quic_workspace,
            [FRAME],
            phase="analysing",
            bulk_pass={"completed": 7, "total": 9},
            outside=[TYPES],
            workspace="quic",
        )

        lead = _analysing_advice(7, 9, 1, 4)
        _assert_in_the_window(data, 1, 4, f"{lead} {_outside_clause(1)}")

    @pytest.mark.asyncio
    async def test_one_failed_file_is_named_with_its_cause(self, quic_workspace):
        data = await _stats_naming_why(
            quic_workspace, [FRAME], failed={HELD: "unreadable"}
        )

        clause = _failed_clause(1, f"unreadable: {HELD}")
        _assert_in_the_window(data, 1, 4, f"{_idle_advice(1, 4)} {clause}")

    @pytest.mark.asyncio
    async def test_more_than_three_failed_files_name_the_first_three_and_count_the_rest(
        self, quic_workspace
    ):
        extra = [f"{STACK}/x{i}.ivy" for i in range(1, 5)]
        for rel in extra:
            (quic_workspace / rel).write_text("#lang ivy1.7\n")
        failed = [UNHELD, HELD, extra[1], TYPES, extra[0]]

        data = await _stats_naming_why(
            quic_workspace, [FRAME], failed={rel: "unreadable" for rel in failed}
        )

        names = f"unreadable: {TYPES}, {extra[0]}, {extra[1]} and 2 more"
        lead = _idle_advice(1, 8)
        _assert_in_the_window(data, 1, 8, f"{lead} {_failed_clause(5, names)}")

    @pytest.mark.asyncio
    async def test_named_files_are_grouped_by_cause(self, quic_workspace):
        data = await _stats_naming_why(
            quic_workspace,
            [FRAME],
            failed={UNHELD: "unreadable", TYPES: "parse_error", HELD: "unreadable"},
        )

        names = f"parse_error: {TYPES}; unreadable: {HELD}, {UNHELD}"
        _assert_in_the_window(
            data, 1, 4, f"{_count_lead(1, 4)} {_failed_clause(3, names)}"
        )

    @pytest.mark.asyncio
    async def test_with_every_unanalysed_file_under_a_clause_the_lead_promises_nothing(
        self, quic_workspace
    ):
        """No file is left for a pass to reach, so the lead is the count alone."""
        data = await _stats_naming_why(
            quic_workspace,
            [FRAME],
            phase="analysing",
            bulk_pass={"completed": 7, "total": 9},
            outside=[TYPES, UNHELD],
            workspace="quic",
            failed={HELD: "unreadable"},
        )

        advice = " ".join(
            [
                _count_lead(1, 4),
                _outside_clause(2),
                _failed_clause(1, f"unreadable: {HELD}"),
            ]
        )
        _assert_in_the_window(data, 1, 4, advice)


def _sidecar_in_a_workspace(root, covered, group="quic"):
    """:func:`_sidecar_context` for a server started with workspace *group*.

    Its passes cover *covered* (paths relative to *root*).
    """
    from ivy_lsp.mcp.server import create_mcp_app

    ctx, server = _sidecar_context(root, _held_graph(root))
    server._indexer.covered_files = lambda: [str(root / rel) for rel in covered]
    server._workspace_context = SimpleNamespace(
        active_workspace=SimpleNamespace(active_group=group)
    )
    ctx.discovery_filtered_to_active = lambda: True
    return create_mcp_app(ctx), server


class TestTheSidecarNamesWhyNoPassReachesAFile:
    @pytest.mark.asyncio
    async def test_files_outside_the_covered_set_are_named_by_the_live_record(
        self, quic_workspace
    ):
        app, server = _sidecar_in_a_workspace(quic_workspace, [FRAME, HELD])
        _analyse(server, quic_workspace, FRAME)

        data = await _call(app, mode="stats")

        _assert_in_the_window(data, 1, 4, f"{_idle_advice(1, 4)} {_outside_clause(2)}")

    @pytest.mark.asyncio
    async def test_while_the_deep_index_runs_no_file_is_called_outside(
        self, quic_workspace
    ):
        """The test scopes are not built again yet, so the indexing lead stands alone."""
        from dataclasses import replace

        app, server = _sidecar_in_a_workspace(quic_workspace, [FRAME, HELD])
        server._indexer.deep_index_window = lambda: replace(
            _DEEP_INDEX_FINISHED, open=True, reread=0
        )
        _analyse(server, quic_workspace, FRAME)

        data = await _call(app, mode="stats")

        _assert_in_the_window(data, 1, 4, _indexing_advice(1, 4))

    @pytest.mark.asyncio
    async def test_a_file_a_real_bulk_pass_failed_is_named(self, quic_workspace):
        app, server = _sidecar_app(quic_workspace, _held_graph(quic_workspace))
        (quic_workspace / UNHELD).write_bytes(b"\xff\xfe\x00bad")

        server.analysis_pipeline.run_bulk_t1_t2(
            [str(quic_workspace / rel) for rel in WORKSPACE]
        )
        data = await _call(app, mode="stats")

        clause = _failed_clause(1, f"unreadable: {UNHELD}")
        _assert_in_the_window(data, 3, 4, f"{_count_lead(3, 4)} {clause}")


class TestGapsInTheWindow:
    @pytest.mark.asyncio
    async def test_gaps_keeps_its_lists_and_answers_stats_outcome(self, quic_workspace):
        app, ctx = _gaps_app(quic_workspace, _gaps_graph(quic_workspace))
        complete = await _call(app, mode="gaps", relative_path=HELD)
        ctx.read_analysis_record = _stub_record({str(quic_workspace / HELD)})

        data = await _call(app, mode="gaps", relative_path=HELD)
        stats = await _call(app, mode="stats", relative_path=HELD)

        assert _gap_lists(data) == _gap_lists(complete)
        assert data["uncoveredRfcRequirements"] == complete["uncoveredRfcRequirements"]
        assert data["outcome"] == stats["outcome"]
        _assert_in_the_window(data, 1, 3, _idle_advice(1, 3))

    @pytest.mark.asyncio
    async def test_out_of_the_window_gaps_answers_no_outcome_of_its_own(
        self, quic_workspace
    ):
        app, _ = _gaps_app(quic_workspace, _gaps_graph(quic_workspace))

        data = await _call(app, mode="gaps", relative_path=HELD)

        assert data["analysed"] == {"files": 3, "of": 3}
        # The handler's reply carries none; safe_tool stamps its default later.
        assert "outcome" not in data
        assert not any("analys" in w for w in data.get("warnings", []))


class TestTheRecordIsReadBeforeTheTags:
    """A file Tier 1 finishes during a call is never counted complete without its tags.

    Tier 1 adds a file's tags to the model before it records the file, so a
    reading that reads the record first and the tags after holds every tag of
    every file the record names analysed.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["stats", "matrix"])
    async def test_the_last_file_finishing_as_the_record_is_read(
        self, quic_workspace, mode
    ):
        from ivy_lsp.mcp.server import create_mcp_app

        ctx, server = _sidecar_context(quic_workspace, _held_graph(quic_workspace))
        _analyse(server, quic_workspace, TYPES, HELD, UNHELD)
        read_record = ctx.read_analysis_record

        def the_last_file_finishes_now(files, tier):
            _analyse(server, quic_workspace, FRAME)
            return read_record(files, tier)

        ctx.read_analysis_record = the_last_file_finishes_now

        data = await _call(create_mcp_app(ctx), mode=mode, max_items=0)

        assert data["analysed"] == {"files": 4, "of": 4}
        assert data["covered"] == 2


class TestEdgesOfTheWindow:
    @pytest.mark.asyncio
    async def test_a_diff_in_the_window_with_no_baseline_compares_nothing(
        self, quic_workspace
    ):
        app, server = _sidecar_app(quic_workspace, _held_graph(quic_workspace))
        _analyse(server, quic_workspace, FRAME)

        diff = await _call(app, mode="diff", max_items=0)

        assert diff.get("success", True), diff
        assert (diff["new_gaps"], diff["recovered"]) == ([], [])
        assert not any("baseline" in w for w in diff["warnings"])
        _assert_in_the_window(diff, 1, 4, _idle_advice(1, 4))

    @pytest.mark.asyncio
    async def test_a_scope_holding_no_workspace_file_is_complete(self, quic_workspace):
        """A directory holding no workspace file leaves nothing to analyse."""
        (quic_workspace / QUIC / "quic_docs").mkdir()
        app, _ = _sidecar_app(quic_workspace, _held_graph(quic_workspace))

        data = await _call(app, mode="stats", relative_path=f"{QUIC}/quic_docs")

        assert data["scope_reading"]["read_as"] == "directory"
        assert data["empty_scope"] is True
        _assert_complete(data, 0)


# ---------------------------------------------------------------------------
# A path that names no file, or no workspace file, is refused
# ---------------------------------------------------------------------------


class TestAPathThatNamesNoWorkspaceFile:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", COVERAGE_MODES)
    async def test_a_path_naming_no_file_is_refused_naming_each_place(
        self, quic_workspace, mode
    ):
        app, _ = _app_with_graph(quic_workspace, _held_graph(quic_workspace))

        data = await _mode(app, mode, OTHER)

        outcome = data["outcome"]
        assert (outcome["status"], outcome["reason"]) == (
            _outcome.ERROR,
            "file_not_found",
        )
        assert "scope_reading" not in data
        assert str(quic_workspace / OTHER) in outcome["detail"]
        assert str(quic_workspace / "protocol-testing" / OTHER) in outcome["detail"]

    @pytest.mark.asyncio
    async def test_a_listed_file_deleted_since_is_refused_the_same_way(
        self, quic_workspace
    ):
        app, _ = _sidecar_app(quic_workspace, _held_graph(quic_workspace))
        assert (await _call(app, mode="stats", relative_path=FRAME))["scope_reading"]
        (quic_workspace / FRAME).unlink()

        data = await _call(app, mode="stats", relative_path=FRAME)

        assert data["outcome"]["reason"] == "file_not_found"

    @pytest.mark.asyncio
    async def test_a_non_ivy_file_is_refused_on_the_sidecar_too(self, quic_workspace):
        app, _ = _sidecar_app(quic_workspace, _held_graph(quic_workspace))

        data = await _call(
            app, mode="stats", relative_path=f"{QUIC}/quic_requirements.yaml"
        )

        assert data["outcome"]["reason"] == "no_files_matched"
        assert "is not an .ivy file" in data["outcome"]["detail"]


# ---------------------------------------------------------------------------
# The stdio process lists what the disk holds; its model stays as built
# ---------------------------------------------------------------------------


class TestTheStdioProcessAfterAnAdd:
    @pytest.mark.asyncio
    async def test_it_counts_a_new_file_its_kept_model_never_read(self, quic_workspace):
        """Pinned as shipped: a file added after the stdio model's build is counted.

        The stdio process builds its model whole and keeps it until an
        ``ivy_index`` rebuild, while its list follows the disk: a file added since
        is counted and taken as analysed, and its tags are not in the model, so
        the reading credits none of them.
        """
        app, ctx = _app_with_graph(quic_workspace, _held_graph(quic_workspace))
        before = await _call(app, mode="stats")
        new = quic_workspace / QUIC / "quic_stack" / "quic_late.ivy"
        new.write_text(
            "#lang ivy1.7\n\naction late(x:cid)\n\nbefore late {\n"
            "    require x ~= x; # [rfc9000:8.1]\n}\n"
        )

        after = await _call(app, mode="stats")

        of = before["analysed"]["of"]
        assert after["analysed"] == {"files": of + 1, "of": of + 1}
        model = await ctx.get_model_or_none()
        assert model is not None
        assert model.get_nodes_in_file(str(new)) == []


# ---------------------------------------------------------------------------
# Judged coverage where no stored index is read
# ---------------------------------------------------------------------------

_NOT_CONSULTED = (
    " Tag coverage above is unaffected; 'judged' reads 0 because no read-back "
    "index was consulted, not because nothing is judged."
)


def _sidecar_app_before_the_handshake(root, graph):
    """:func:`_sidecar_app`, its tool context built before the server had an indexer.

    That is when a Language Server builds it: the context sees no root, loads no
    stored index, and holds no stored-index context for the server's whole life.
    :func:`_sidecar_context` sets the indexer first, so its context loads an empty
    workspace context instead.
    """
    from unittest.mock import MagicMock

    from ivy_lsp.mcp.context import ToolContext
    from ivy_lsp.mcp.server import create_mcp_app

    server = MagicMock()
    server._indexer = None
    server._initializing = False
    server._workspace_context = None
    _empty_model(server)
    ctx = ToolContext.from_lsp_server(server)
    server._indexer = SimpleNamespace(
        resolver=IncludeResolver(str(root)),
        _workspace_root=str(root),
        requirement_graph=graph,
        deep_index_window=lambda: _DEEP_INDEX_FINISHED,
    )
    ctx.root = str(root)
    assert ctx.workspace_context is None
    assert ctx._lsp_server_ref is server
    return create_mcp_app(ctx), server


class TestJudgedCoverageWhereNoStoredIndexIsRead:
    """The judged warning says why no read-back index was consulted, and advises nothing."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("protocol", [None, "quic"], ids=["inferred", "named"])
    async def test_a_sidecar_says_its_tools_do_not_read_the_stored_indexes(
        self, quic_workspace, protocol
    ):
        app, server = _sidecar_app_before_the_handshake(
            quic_workspace, _held_graph(quic_workspace)
        )
        _analyse(server, quic_workspace, *WORKSPACE)
        whole, _ = _app_with_graph(quic_workspace, _held_graph(quic_workspace))
        args = {"mode": "stats"}
        if protocol is not None:
            args["protocol"] = protocol

        data = await _call(app, **args)
        built_whole = await _call(whole, **args)

        warning = (
            "Judged coverage was not computed: This Language Server's tools do not "
            "read its stored indexes, so no read-back index can be consulted on "
            "this route." + _NOT_CONSULTED
        )
        assert data["warnings"].count(warning) == 1, data["warnings"]
        assert (data["covered"], data["judged"], data["unjudged"]) == (2, 0, 2)
        assert not any("ivy_index" in w for w in data["warnings"]), data["warnings"]
        # Judged coverage sits beside the tag figures: the outcome is theirs.
        assert data["outcome"] == built_whole["outcome"]
        _assert_complete(data, 4)

    @pytest.mark.asyncio
    async def test_an_mcp_process_whose_load_failed_names_the_error_and_the_restart(
        self, quic_workspace
    ):
        from ivy_lsp.core.workspace.context import WorkspaceContext

        with patch.object(WorkspaceContext, "load", side_effect=RuntimeError("boom")):
            app, _ = _app_with_graph(quic_workspace, _held_graph(quic_workspace))

        data = await _call(app, mode="stats")

        warning = (
            "Judged coverage was not computed: This server's stored-index load "
            "failed (RuntimeError: boom), so no read-back index can be consulted. "
            "Restart the MCP server to load the stored indexes again." + _NOT_CONSULTED
        )
        assert data["warnings"].count(warning) == 1, data["warnings"]
        assert not any("ivy_index" in w for w in data["warnings"]), data["warnings"]
        assert (data["judged"], data["unjudged"]) == (0, data["covered"])


# ---------------------------------------------------------------------------
# A protocol and no path: the protocol's own folder
# ---------------------------------------------------------------------------

BGP_SEND = "protocol-testing/bgp/bgp_stack/bgp_send.ivy"
QUIC_READING = {"path": QUIC, "read_as": "protocol", "files": 4}


@pytest.fixture
def two_protocols(quic_workspace):
    """``quic_workspace`` beside a bgp folder whose one file carries ``[rfc4271:4.2]``.

    bgp's own manifest lists that tag: it is bgp's requirement and names
    nothing of quic's.
    """
    root = quic_workspace
    bgp = root / "protocol-testing" / "bgp"
    (bgp / "bgp_stack").mkdir(parents=True)
    (bgp / "bgp_requirements.yaml").write_text(
        "rfc: RFC4271\n"
        "requirements:\n"
        "  rfc4271:4.2:\n"
        "    text: A speaker MUST send an OPEN first.\n"
        "    section: '4.2'\n"
        "    level: MUST\n"
        "    layer: transport\n"
        "    testable: true\n"
    )
    (root / BGP_SEND).write_text(
        "#lang ivy1.7\n"
        "\n"
        "type peer\n"
        "\n"
        "action open(src:peer, dst:peer)\n"
        "\n"
        "before open {\n"
        "    require src ~= dst; # [rfc4271:4.2]\n"
        "}\n"
    )
    return root


def _same_figures(one, other):
    """Assert two stats replies agree on everything their scope readings do not name."""
    for key in ("total", "covered", "uncovered_ids", "coarse_matches", "analysed"):
        assert one[key] == other[key], key
    assert one.get("warnings", []) == other.get("warnings", [])
    assert (one["outcome"]["status"], one["outcome"]["reason"]) == (
        other["outcome"]["status"],
        other["outcome"]["reason"],
    )


class TestAProtocolWithNoPathReadsItsFolder:
    """A call with a protocol and no path reads ``protocol-testing/<p>/`` alone.

    Another protocol's tags are neither counted nor warned about, the reading is
    named ``protocol``, and it is the reading of that folder's path in all else.
    """

    @pytest.mark.asyncio
    async def test_stats_reads_the_protocols_folder_only(self, two_protocols):
        app, _ = _app_with_graph(two_protocols, _held_graph(two_protocols))

        data = await _call(app, mode="stats", protocol="quic")

        assert data["scope_reading"] == QUIC_READING
        assert (data["total"], data["covered"]) == (2, 2)
        assert data["coarse_matches"] == 0
        assert not any("rfc4271" in w for w in data.get("warnings", []))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["matrix", "stats", "gaps"])
    async def test_every_mode_names_the_protocol_reading(self, two_protocols, mode):
        app, _ = _app_with_graph(two_protocols, _held_graph(two_protocols))

        data = await _call(app, mode=mode, protocol="quic")

        assert data["scope_reading"] == QUIC_READING
        assert not any("rfc4271" in w for w in data.get("warnings", []))

    @pytest.mark.asyncio
    async def test_diff_names_the_protocol_reading_on_both_sides(self, two_protocols):
        app, _ = _app_with_graph(two_protocols, _held_graph(two_protocols))
        await _call(app, mode="stats", protocol="quic")

        data = await _call(app, mode="diff", protocol="quic")

        assert data["baseline_scope_reading"] == QUIC_READING
        assert data["current_scope_reading"] == QUIC_READING
        assert not any("scope reading" in w for w in data.get("warnings", []))

    @pytest.mark.asyncio
    async def test_diff_warns_when_the_baseline_read_the_whole_model(
        self, quic_workspace
    ):
        """A folder that appears after a stats run named its protocol changes the reading."""
        app, _ = _app_with_graph(quic_workspace, _held_graph(quic_workspace))
        await _call(app, mode="stats", protocol="newp")
        newp = quic_workspace / "protocol-testing" / "newp"
        newp.mkdir()
        (newp / "newp_requirements.yaml").write_text(
            "rfc: RFC9000\n"
            "requirements:\n"
            "  rfc9000:4.1:\n"
            "    text: Sender MUST open connection before sending.\n"
            "    section: '4.1'\n"
            "    level: MUST\n"
            "    layer: transport\n"
            "    testable: true\n"
        )
        (newp / "newp_send.ivy").write_text("#lang ivy1.7\n")

        data = await _call(app, mode="diff", protocol="newp")

        assert data["baseline_scope_reading"] == {
            "path": None,
            "read_as": "whole_model",
            "files": 4,
        }
        assert data["current_scope_reading"] == {
            "path": "protocol-testing/newp",
            "read_as": "protocol",
            "files": 1,
        }
        (warning,) = [w for w in data["warnings"] if "scope reading" in w]
        assert "(whole_model with 4 files)" in warning
        assert "(protocol with 1 file)" in warning

    @pytest.mark.asyncio
    @pytest.mark.parametrize("route", ["stdio", "sidecar"])
    async def test_it_is_the_folders_own_reading(self, two_protocols, route):
        if route == "stdio":
            app, _ = _app_with_graph(two_protocols, _held_graph(two_protocols))
        else:
            app, server = _sidecar_app(two_protocols, _held_graph(two_protocols))
            _analyse(server, two_protocols, *WORKSPACE, BGP_SEND)

        by_protocol = await _call(app, mode="stats", protocol="quic")
        by_path = await _call(app, mode="stats", protocol="quic", relative_path=QUIC)

        assert by_protocol["scope_reading"] == QUIC_READING
        assert by_path["scope_reading"] == {**QUIC_READING, "read_as": "directory"}
        _same_figures(by_protocol, by_path)

    @pytest.mark.asyncio
    async def test_a_server_scoped_to_another_protocol_reads_it_as_its_path(
        self, two_protocols
    ):
        app, server = _sidecar_in_a_workspace(two_protocols, [BGP_SEND], group="bgp")
        _analyse(server, two_protocols, BGP_SEND, FRAME)

        by_protocol = await _call(app, mode="stats", protocol="quic")
        by_path = await _call(app, mode="stats", protocol="quic", relative_path=QUIC)

        assert by_protocol["scope_reading"]["read_as"] == "protocol"
        assert (
            by_protocol["scope_reading"]["files"] == by_path["scope_reading"]["files"]
        )
        _same_figures(by_protocol, by_path)

    @pytest.mark.asyncio
    async def test_an_inferred_protocol_narrows_as_a_named_one(self, two_protocols):
        """A workspace context that indexes one protocol names it for the call."""
        app, ctx = _app_with_graph(two_protocols, _held_graph(two_protocols))
        ctx.workspace_context = SimpleNamespace(protocol_indexes={"quic": None})

        data = await _call(app, mode="stats")

        assert data["scope_reading"] == QUIC_READING
        assert not any("rfc4271" in w for w in data.get("warnings", []))

    @pytest.mark.asyncio
    async def test_a_protocol_naming_no_folder_reads_the_whole_model(
        self, two_protocols
    ):
        app, _ = _app_with_graph(two_protocols, _held_graph(two_protocols))

        data = await _call(app, mode="stats", protocol="nosuch")

        assert data["scope_reading"] == {
            "path": None,
            "read_as": "whole_model",
            "files": 5,
        }

    @pytest.mark.asyncio
    async def test_a_path_decides_the_files_alone(self, two_protocols):
        app, _ = _app_with_graph(two_protocols, _held_graph(two_protocols))

        data = await _call(app, mode="stats", protocol="quic", relative_path=STACK)

        assert data["scope_reading"] == {
            "path": STACK,
            "read_as": "directory",
            "files": 2,
        }

    @pytest.mark.asyncio
    async def test_read_scope_holds_the_folders_files(self, two_protocols):
        from ivy_lsp.mcp.tools._helpers import read_scope

        _, ctx = _app_with_graph(two_protocols, _held_graph(two_protocols))

        read = await read_scope(None, ctx=ctx, tool="ivy_coverage", protocol="quic")

        assert read.reading == QUIC_READING
        assert (read.is_protocol, read.is_whole_model) == (True, False)
        assert read.holds(str(two_protocols / FRAME))
        assert not read.holds(str(two_protocols / BGP_SEND))
        assert set(read.workspace_files) == _absolute(two_protocols, WORKSPACE)
        assert read.keep([_item(str(two_protocols / BGP_SEND))]) == []

    @pytest.mark.asyncio
    async def test_read_scope_with_neither_reads_the_whole_model(self, two_protocols):
        from ivy_lsp.mcp.tools._helpers import read_scope

        _, ctx = _app_with_graph(two_protocols, _held_graph(two_protocols))

        read = await read_scope(None, ctx=ctx, tool="ivy_coverage")

        assert (read.is_protocol, read.is_whole_model) == (False, True)
        assert read.reading["files"] == 5

    def test_the_banner_names_the_folder_read(self):
        banner = TestTheBannersScopeLine._banner({"scope_reading": QUIC_READING})

        assert f"**Scope**: {QUIC} (protocol, 4 files)" in banner
