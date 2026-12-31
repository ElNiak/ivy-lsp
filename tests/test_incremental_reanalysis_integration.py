"""Integration test: a start from a stale stored index re-analyzes only what changed.

Each start is a Language Server's own: a client's ``initialize`` and ``initialized``
run over a workspace whose stored index was loaded before the start, and the server's
``incremental_stats`` say what its bulk pass reused of that index.
"""

import asyncio
import json
import logging
import os
from pathlib import Path
from unittest.mock import patch

import pytest
from lsprotocol import types as lsp

from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.nodes import TypeNode
from ivy_lsp.core.workspace.context import WorkspaceContext
from ivy_lsp.core.workspace.detection import detect_ivy_workspace
from ivy_lsp.infra.config import reset_config
from ivy_lsp.lsp import bulk_orchestrator
from ivy_lsp.lsp.index_builder import IndexBuilder
from ivy_lsp.lsp.server import IvyLanguageServer
from tests.helpers.started_threads import wait_for

_WAIT_S = 30.0

# ``p_test`` includes ``conn``, which includes ``base``, and a file of another
# protocol. A stored start is refused once a tenth of the files of any protocol's index
# changed, so the other files are there for the count.
_FILES = {
    "q/q_lib.ivy": "type q_t\n",
    "p/base.ivy": "type cid\n",
    "p/conn.ivy": "include base\ntype conn_t\n",
    "p/p_tests/p_test.ivy": "include conn\ninclude q_lib\naction go\nexport go\n",
    **{f"p/other_{i}.ivy": f"type other_{i}_t\n" for i in range(12)},
    **{f"q/spare_{i}.ivy": f"type spare_{i}_t\n" for i in range(12)},
}
_LAYERS = [
    {"id": "q", "include_paths": ["protocol-testing/q"], "priority": 1},
    {
        "id": "p",
        "include_paths": ["protocol-testing/p"],
        "priority": 2,
        "depends_on": ["q"],
    },
]


class _StoredWorkspace:
    """A workspace on disk and the stored index of each of its two protocols."""

    def __init__(self, root: Path) -> None:
        self.root = root
        marker = {"version": 3, "workspace_layers": _LAYERS}
        (root / ".ivyworkspace").write_text(json.dumps(marker))
        for relative, body in _FILES.items():
            self.path(relative).parent.mkdir(parents=True, exist_ok=True)
            self.path(relative).write_text("#lang ivy1.7\n" + body)
        self.build()

    def build(self) -> None:
        """Store both indexes: a start takes every protocol's, or none."""
        builder = IndexBuilder(str(self.root), detect_ivy_workspace(str(self.root)))
        for protocol in ("p", "q"):
            assert builder.build_protocol(str(self.path(protocol)))["status"] == "ok"

    def path(self, relative: str) -> Path:
        return self.root / "protocol-testing" / relative

    def change(self, relative: str) -> None:
        """Add a declaration to a file the index was built from."""
        path = self.path(relative)
        path.write_text(path.read_text() + "type added_t\n")
        self.touch(relative)

    def touch(self, relative: str) -> None:
        """Give a file another time than the one the index stored."""
        os.utime(self.path(relative), (1, 1))

    def loaded(self) -> WorkspaceContext:
        """Load the stored index, which also reads what changed since the build."""
        context = WorkspaceContext.load(str(self.root))
        assert context.protocol_indexes["p"].staleness.status == "stale_minor"
        return context


async def _initialize(server: IvyLanguageServer, root: Path) -> None:
    """Run the client's ``initialize`` request for a workspace at *root*."""
    params = lsp.InitializeParams(
        capabilities=lsp.ClientCapabilities(),
        workspace_folders=[lsp.WorkspaceFolder(uri=root.as_uri(), name="workspace")],
    )
    handler, args, _ = next(server.protocol.lsp_initialize(params))
    handler(*args)


@pytest.fixture
def workspace(tmp_path):
    return _StoredWorkspace(Path(os.path.realpath(tmp_path)))


@pytest.fixture
def start(monkeypatch):
    """Start a server on a loaded context; return it once its bulk pass has ended."""
    monkeypatch.setenv("IVY_LSP_BULK_COMPILE", "0")
    monkeypatch.setenv("IVY_LSP_PARSE_WORKERS", "1")
    reset_config()
    # A start gives the root logger a handler that writes to the client.
    root_logger = logging.getLogger()
    monkeypatch.setattr(root_logger, "handlers", list(root_logger.handlers))
    servers = []

    def _start(context: WorkspaceContext) -> IvyLanguageServer:
        server = IvyLanguageServer()
        servers.append(server)
        ended = []

        def _note(method, _params=None) -> None:
            # The bulk pass sends it last, once its stats are set.
            if method == "ivy/modelReady" and server.incremental_stats is not None:
                ended.append(method)

        parse = IvyParserWrapper.parse

        def _parse_once_set_up_is_over(parser, *args, **kwargs):
            # A deep index that ends before the pipeline is made starts no bulk pass.
            wait_for(lambda: server.analysis_pipeline is not None, timeout=_WAIT_S)
            return parse(parser, *args, **kwargs)

        monkeypatch.setattr(server.protocol, "notify", _note)
        monkeypatch.setattr(IvyParserWrapper, "parse", _parse_once_set_up_is_over)
        # The server takes the context as loaded: its staleness was read before.
        monkeypatch.setattr(context, "load_indexes", lambda: None)
        monkeypatch.setattr(WorkspaceContext, "detect_only", lambda _start_dir: context)
        asyncio.run(_initialize(server, Path(context.workspace_root)))
        server.protocol.fm.features[lsp.INITIALIZED](lsp.InitializedParams())
        wait_for(lambda: ended, timeout=_WAIT_S)
        return server

    yield _start
    with patch("ivy_lsp.infra.utils.async_subprocess.kill_all_registered"):
        for server in servers:
            server.protocol.fm.features[lsp.SHUTDOWN](None)
    reset_config()


def _reanalyzed(server: IvyLanguageServer) -> tuple:
    """How the pass went, how many files it re-analyzed, how many were includers."""
    stats = server.incremental_stats
    return stats["outcome"], stats["files_reanalyzed"], stats.get("cascade_expanded")


class TestIncrementalPipeline:
    """End-to-end test of the incremental staleness pipeline."""

    def test_single_leaf_change_reanalyzes_only_that_file(self, workspace, start):
        """A changed test that no file includes is the only file re-analyzed."""
        workspace.change("p/p_tests/p_test.ivy")

        server = start(workspace.loaded())

        assert _reanalyzed(server) == ("incremental", 1, 0)

    def test_base_file_change_cascades_to_dependents(self, workspace, start):
        """A changed base file reaches its includer and that one's includer."""
        workspace.change("p/base.ivy")

        server = start(workspace.loaded())

        assert _reanalyzed(server) == ("incremental", 3, 2)

    def test_git_checkout_mtime_noise_skips_reanalysis(self, workspace, start):
        """A file whose stored text is back at the start is not re-analyzed."""
        before = workspace.path("p/base.ivy").read_text()
        workspace.change("p/base.ivy")
        context = workspace.loaded()
        workspace.path("p/base.ivy").write_text(before)

        server = start(context)

        assert _reanalyzed(server) == ("all_hash_clean", 0, None)

    def test_a_removed_file_goes_and_its_includers_are_reanalyzed(
        self, workspace, start
    ):
        """There is no text to compare: the file leaves the model it was stored in."""
        removed = workspace.path("p/conn.ivy")
        removed.unlink()
        context = workspace.loaded()

        server = start(context)

        assert _reanalyzed(server) == ("incremental", 2, 1)
        assert str(removed) not in server.semantic_model.files
        assert str(workspace.path("p/base.ivy")) in server.semantic_model.files

    def test_a_changed_file_of_another_protocol_reaches_its_includers(
        self, workspace, start
    ):
        """The index names it from its own folder; the include graph by its path."""
        workspace.change("q/q_lib.ivy")

        server = start(workspace.loaded())

        assert _reanalyzed(server) == ("incremental", 2, 1)

    @pytest.mark.parametrize("changed", ["p/base.ivy", "q/q_lib.ivy"])
    def test_a_change_is_found_when_the_protocols_folder_is_a_link(
        self, workspace, start, changed
    ):
        """The index names the file from the real folder, not from the link."""
        folder = workspace.root / "specs/a/p_src"
        folder.parent.mkdir(parents=True)
        workspace.path("p").rename(folder)
        workspace.path("p").symlink_to(folder)
        workspace.build()
        workspace.change(changed)

        server = start(workspace.loaded())

        includers = {"p/base.ivy": 2, "q/q_lib.ivy": 1}[changed]
        assert _reanalyzed(server) == ("incremental", includers + 1, includers)

    def test_a_file_stored_without_a_hash_is_reanalyzed(self, workspace, start):
        """An unchanged text cannot be told from a changed one: its includers follow."""
        manifest = workspace.path("p/.ivy-index/manifest.json")
        stored = json.loads(manifest.read_text())
        del stored["files"]["base.ivy"]["sha256"]
        manifest.write_text(json.dumps(stored))
        workspace.touch("p/base.ivy")

        server = start(workspace.loaded())

        assert _reanalyzed(server) == ("incremental", 3, 2)

    def test_a_full_pass_drops_the_stored_rows_of_a_changed_file(
        self, workspace, start, monkeypatch
    ):
        """Outside every test scope it gets Tier 1 alone, which replaces no row."""
        monkeypatch.setattr(bulk_orchestrator, "expand_with_budget", lambda *_a: None)
        changed = workspace.path("p/other_3.ivy")
        changed.write_text("#lang ivy1.7\ntype renamed_t\n")
        workspace.touch("p/other_3.ivy")

        server = start(workspace.loaded())

        assert server.incremental_stats["outcome"] == "fallback"
        assert server.semantic_model.get_nodes_by_name("other_3_t") == []
        # An unchanged file's rows outlive its Tier 1.
        [kept] = server.semantic_model.get_nodes_by_name("other_4_t")
        assert kept.file == str(workspace.path("p/other_4.ivy"))

    def test_tracking_sets_populated_from_cache(self):
        """SemanticModel.files can be used to populate tracking sets."""
        model = SemanticModel()
        model.update_file(
            "/tmp/a.ivy",
            [
                TypeNode(
                    id="t1",
                    name="cid",
                    qualified_name="cid",
                    file="/tmp/a.ivy",
                    line=1,
                    tier="tier1",
                )
            ],
            [],
            "tier1",
        )
        model.update_file(
            "/tmp/b.ivy",
            [
                TypeNode(
                    id="t2",
                    name="aid",
                    qualified_name="aid",
                    file="/tmp/b.ivy",
                    line=1,
                    tier="tier1",
                )
            ],
            [],
            "tier1",
        )

        tier1_files = set()
        tier2_files = set()
        tier1_files.update(model.files)
        tier2_files.update(model.files)
        assert tier1_files == {"/tmp/a.ivy", "/tmp/b.ivy"}
        assert tier2_files == {"/tmp/a.ivy", "/tmp/b.ivy"}

        dirty_file = "/tmp/a.ivy"
        model.remove_file(dirty_file)
        tier1_files.discard(dirty_file)
        tier2_files.discard(dirty_file)

        assert tier1_files == {"/tmp/b.ivy"}
        assert tier2_files == {"/tmp/b.ivy"}
        assert model.files == {"/tmp/b.ivy"}
