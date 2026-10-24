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
from unittest.mock import patch

import pytest

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))

from ivy_lsp.core.analysis.requirement_graph import RequirementGraph  # noqa: E402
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
