"""A Language Server's start-up passes follow the active workspace.

With a workspace set, the first scan, the deep index and the bulk analysis cover
the active test scopes and what they include; the bulk compile, the start-up's
and "Recompile all"'s, takes only the test entry points. A test scope is active
when its file's own layer is active. A test placed in a ``_tests`` folder whose
include closure has exports is an entry point; a file with export lines of its
own that is not one is a verification harness, with a scope but no compile. A
file reached only through an include is covered whichever layer it lives in, and
is never an active scope. With no workspace set, every pass covers every file,
except the start-up bulk compile of a layered workspace, which is skipped and
recorded skipped; "Recompile all" still compiles every test entry point.
"""

import asyncio
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional
from unittest.mock import MagicMock, PropertyMock, patch

import pytest

from ivy_lsp.core.adapters.null_adapter import (
    NullAstEnrichmentAdapter,
    NullCompilerAdapter,
)
from ivy_lsp.core.analysis.test_scope import ExportImportInfo, ScopedRequirementModel
from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
from ivy_lsp.core.parsing.fallback_parser import FallbackOnlyParser
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.workspace.active_workspace import ActiveWorkspace, selection_file_path
from ivy_lsp.core.workspace.context import WorkspaceContext
from ivy_lsp.core.workspace.detection import WorkspaceConfig, WorkspaceLayer
from ivy_lsp.infra.config import reset_config
from ivy_lsp.lsp.commands_extended import register_extended_commands
from ivy_lsp.lsp.offline_index_loader import populate_from_offline_index
from ivy_lsp.lsp.server import IvyLanguageServer
from ivy_lsp.lsp.ui.monitoring import handle_compilation_progress
from tests.helpers.deep_index import index_to_the_end
from tests.helpers.fake_compiler_manager import FakeCompilerManager
from tests.helpers.session_rows import enable_session_rows, read_rows, rows_of
from tests.helpers.started_threads import wait_for

_GROUPS = {"apt": {"apt", "apt_tests"}, "bgp": {"bgp"}}

# Short name -> (path under the workspace root, body). A file in a ``_tests``
# folder whose closure has an ``export`` line is a test entry point; any other
# file with an ``export`` line of its own is a verification harness.
_FILES = {
    "quic_types": (
        "protocol-testing/quic/quic_stack/quic_types.ivy",
        "type quic_type\n",
    ),
    "quic_frame": (
        "protocol-testing/quic/quic_stack/quic_frame.ivy",
        "include quic_types\ntype quic_frame\n",
    ),
    # A library file with an export: included by apt, never apt's entry point.
    "quic_shim": (
        "protocol-testing/quic/quic_stack/quic_shim.ivy",
        "include quic_types\naction shim_send\nexport shim_send\n",
    ),
    # A library file with an export that only apt_probe_test includes.
    "quic_probe": (
        "protocol-testing/quic/quic_stack/quic_probe.ivy",
        "action probe_send\nexport probe_send\n",
    ),
    # Included only by a file no entry point includes.
    "quic_unused": (
        "protocol-testing/quic/quic_stack/quic_unused.ivy",
        "type quic_unused\n",
    ),
    "quic_test": (
        "protocol-testing/quic/quic_tests/quic_server_test.ivy",
        "include quic_frame\naction quic_run\nexport quic_run\n",
    ),
    "apt_model": (
        "protocol-testing/apt/apt_stack/apt_model.ivy",
        "include quic_frame\ninclude quic_shim\ninclude fake_std\ntype apt_model\n",
    ),
    # Not placed as a test, with an export of its own: a verification harness.
    "apt_entry": (
        "protocol-testing/apt/apt_stack/apt_entry.ivy",
        "include apt_model\naction apt_run\nexport apt_run\n",
    ),
    "apt_orphan": (
        "protocol-testing/apt/apt_stack/apt_orphan.ivy",
        "include quic_unused\ntype apt_orphan\n",
    ),
    "apt_test": (
        "protocol-testing/apt/apt_tests/apt_attack_test.ivy",
        "include apt_model\naction apt_attack\nexport apt_attack\n",
    ),
    # A placed test whose only exports sit in a dependency layer.
    "apt_probe_test": (
        "protocol-testing/apt/apt_tests/apt_probe_test.ivy",
        "include quic_probe\ntype apt_probe\n",
    ),
    "bgp_fsm": ("protocol-testing/bgp/bgp_fsm.ivy", "type bgp_state\n"),
    "bgp_test": (
        "protocol-testing/bgp/bgp_tests/bgp_open_test.ivy",
        "include bgp_fsm\naction bgp_run\nexport bgp_run\n",
    ),
}

_APT_COVERED = (
    "apt_entry",
    "apt_model",
    "apt_orphan",
    "apt_probe_test",
    "apt_test",
    "quic_frame",
    "quic_probe",
    "quic_shim",
    "quic_types",
)
_APT_SCOPES = ("apt_entry", "apt_probe_test", "apt_test")
_APT_ENTRY_POINTS = ("apt_probe_test", "apt_test")


@dataclass
class _Workspace:
    root: Path
    resolver: IncludeResolver
    files: Dict[str, str]
    stdlib_file: str

    def paths(self, *names: str) -> List[str]:
        return sorted(self.files[name] for name in names)

    def activate(self, group: str) -> None:
        self.resolver.set_active_workspace(set(_GROUPS[group]))

    def indexer(self) -> WorkspaceIndexer:
        """An indexer after its first scan, with test scopes computed."""
        indexer = WorkspaceIndexer(str(self.root), FallbackOnlyParser(), self.resolver)
        indexer._fast_index_all_files()
        indexer._compute_test_scopes()
        return indexer


@pytest.fixture
def layered(tmp_path):
    """Five layers: apt and apt_tests depend on quic; bgp depends on nothing."""
    root = tmp_path / "workspace"
    files = {}
    for name, (relative, body) in _FILES.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#lang ivy1.7\n" + body)
        files[name] = str(path)
    stdlib = tmp_path / "stdlib"
    stdlib.mkdir()
    (stdlib / "fake_std.ivy").write_text("#lang ivy1.7\ntype std_type\n")
    layers = [
        WorkspaceLayer(
            id="quic", include_paths=["protocol-testing/quic/quic_stack"], priority=1
        ),
        WorkspaceLayer(
            id="quic_tests",
            include_paths=["protocol-testing/quic/quic_tests"],
            priority=2,
            depends_on=["quic"],
        ),
        WorkspaceLayer(
            id="apt",
            include_paths=["protocol-testing/apt/apt_stack"],
            priority=3,
            depends_on=["quic"],
        ),
        WorkspaceLayer(
            id="apt_tests",
            include_paths=["protocol-testing/apt/apt_tests"],
            priority=4,
            depends_on=["apt"],
        ),
        WorkspaceLayer(id="bgp", include_paths=["protocol-testing/bgp"], priority=5),
    ]
    resolver = IncludeResolver(
        str(root), ivy_include_path=str(stdlib), workspace_layers=layers
    )
    resolver.create_staging_directory()
    resolver.build_layered_staging()
    yield _Workspace(root, resolver, files, str(stdlib / "fake_std.ivy"))
    resolver.cleanup_staging()


def _scanned(indexer: WorkspaceIndexer) -> List[str]:
    """Every file the first scan read."""
    return sorted(indexer._file_export_imports)


def _selection(group: str, layers: set) -> ActiveWorkspace:
    return ActiveWorkspace(
        active_group=group,
        active_layers=set(layers),
        active_tests=[],
        granularity="protocol",
        set_by="explicit",
    )


def _context(root: Path, selection: Optional[ActiveWorkspace] = None):
    """A workspace context as the server holds it after restoring *selection*."""
    context = WorkspaceContext(
        workspace_root=str(root),
        project_type="fallback",
        workspace_config=WorkspaceConfig(
            workspace_root=str(root), detected_by="fallback"
        ),
    )
    if selection is not None:
        context.active_workspace = selection
    return context


def _bare_server(indexer: Optional[WorkspaceIndexer] = None) -> IvyLanguageServer:
    server = IvyLanguageServer.__new__(IvyLanguageServer)
    server._indexer = indexer
    server._analysis_pipeline = MagicMock()
    server._compiler_manager = object()
    server._bulk_analysis_cancel = threading.Event()
    server._shutdown_event = threading.Event()
    return server


class _CommandHost:
    """The server surface the extended commands read; it records their handlers."""

    def __init__(self, indexer: WorkspaceIndexer) -> None:
        self.indexer = indexer
        self.analysis_pipeline = MagicMock()
        self.analysis_pipeline.get_pipeline_state.return_value = {}
        self.bulk_analysis_cancel = threading.Event()
        self.shutdown_event = threading.Event()
        self.handlers: Dict[str, object] = {}

    def feature(self, name: str):
        def _register(handler):
            self.handlers[name] = handler
            return handler

        return _register

    def make_progress_callback(self, *_args, **_kwargs):
        return None

    async def recompile_all(self):
        """Send ``ivy/recompileAll``; keep the loop until its compile has ended."""
        reply = await self.handlers["ivy/recompileAll"]()
        await asyncio.wait(asyncio.all_tasks() - {asyncio.current_task()})
        return reply


def _indexer_noting_its_scopes(layered: _Workspace):
    """An indexer, and the active scopes that stood when its deep index first parsed."""
    seen: Dict[str, List[str]] = {}
    parser = MagicMock()
    indexer = WorkspaceIndexer(str(layered.root), parser, layered.resolver)

    def _parse(_source, _filename):
        seen.setdefault("scopes", sorted(indexer.active_test_scopes()))
        seen.setdefault("entry_points", sorted(indexer.active_entry_points()))
        return MagicMock(success=False, ast=None, errors=[])

    parser.parse.side_effect = _parse
    return indexer, seen


# -- Entry points and test scopes ---------------------------------------------


def test_with_a_workspace_set_the_entry_points_are_its_own(layered):
    layered.activate("bgp")
    indexer = layered.indexer()
    assert indexer.active_entry_points() == layered.paths("bgp_test")


def test_an_entry_point_is_chosen_by_its_own_layer(layered):
    """A library file with an export, included from another layer, is not one."""
    layered.activate("apt")
    indexer = layered.indexer()
    assert layered.files["quic_shim"] in _scanned(indexer)
    assert sorted(indexer.active_entry_points()) == layered.paths(*_APT_ENTRY_POINTS)


def test_a_harness_of_an_active_layer_is_a_test_scope_not_an_entry_point(layered):
    layered.activate("apt")
    indexer = layered.indexer()
    assert layered.files["apt_entry"] in indexer.active_test_scopes()
    assert layered.files["apt_entry"] not in indexer.active_entry_points()
    assert sorted(indexer.active_test_scopes()) == layered.paths(*_APT_SCOPES)


def test_a_scope_of_an_inactive_layer_is_neither_active(layered):
    layered.activate("apt")
    indexer = layered.indexer()
    assert indexer.requirement_graph.has_test_scope(layered.files["quic_shim"])
    assert layered.files["quic_shim"] not in indexer.active_test_scopes()
    assert layered.files["quic_shim"] not in indexer.active_entry_points()


def test_with_no_workspace_set_every_test_scope_is_active_and_every_file_covered(
    layered,
):
    indexer = layered.indexer()
    assert sorted(indexer.active_entry_points()) == layered.paths(
        "apt_probe_test", "apt_test", "bgp_test", "quic_test"
    )
    assert sorted(indexer.active_test_scopes()) == layered.paths(
        "apt_entry",
        "apt_probe_test",
        "apt_test",
        "bgp_test",
        "quic_probe",
        "quic_shim",
        "quic_test",
    )
    assert indexer.covered_files() == layered.paths(*_FILES)
    assert _scanned(indexer) == layered.paths(*_FILES)


def test_a_placed_test_whose_exports_all_sit_in_a_dependency_layer_is_an_entry_point(
    layered,
):
    """The scan reaches the dependency before any row says the test has exports."""
    layered.activate("apt")
    indexer = WorkspaceIndexer(
        str(layered.root), FallbackOnlyParser(), layered.resolver
    )

    indexer.index_workspace()

    assert layered.files["quic_probe"] in _scanned(indexer)
    assert layered.files["apt_probe_test"] in indexer.active_entry_points()


# -- The first scan -----------------------------------------------------------


def test_the_first_scan_of_a_self_contained_group_is_its_own_files(layered):
    layered.activate("bgp")
    assert _scanned(layered.indexer()) == layered.paths("bgp_fsm", "bgp_test")


def test_the_first_scan_reaches_what_the_active_tests_include(layered):
    """Two hops into a dependency layer, and nothing no active test includes."""
    layered.activate("apt")
    indexer = layered.indexer()
    closure = indexer._include_graph.get_transitive_includes(layered.files["apt_test"])
    assert layered.files["quic_types"] in closure  # the second hop
    assert layered.stdlib_file in closure  # an edge the scan must not follow
    assert _scanned(indexer) == layered.paths(*_APT_COVERED)


def test_the_first_scan_lists_the_protocol_directories_once(layered):
    """The seeds' placement reads one listing, not one per scanned file."""
    import ivy_lsp.core.workspace.context as context_module

    layered.activate("apt")
    indexer = WorkspaceIndexer(
        str(layered.root), FallbackOnlyParser(), layered.resolver
    )
    listings = []
    real = context_module.protocol_directories

    def _counted(root):
        listings.append(root)
        return real(root)

    with patch.object(context_module, "protocol_directories", _counted):
        indexer._fast_index_all_files()

    assert listings == [str(layered.root)]
    assert _scanned(indexer) == layered.paths(*_APT_COVERED)


def test_the_covered_files_are_the_active_layers_and_the_included_files(layered):
    layered.activate("apt")
    assert layered.indexer().covered_files() == layered.paths(*_APT_COVERED)


# -- The deep index -----------------------------------------------------------


def test_the_deep_index_parses_the_active_test_scopes_only(layered, parse_workers):
    parse_workers(1)
    layered.activate("bgp")
    parser = MagicMock()
    parser.parse.return_value = MagicMock(success=False, ast=None, errors=[])
    indexer = WorkspaceIndexer(str(layered.root), parser, layered.resolver)

    index_to_the_end(indexer)

    assert indexer.get_deep_index_progress()["total_test_files"] == 1
    parsed = [call.args[1] for call in parser.parse.call_args_list]
    assert parsed == layered.paths("bgp_test")


def test_the_deep_index_leaves_out_an_included_file_with_exports(
    layered, parse_workers
):
    """The scan reads a dependency file that has exports; the deep index skips it."""
    parse_workers(1)
    layered.activate("apt")
    parser = MagicMock()
    parser.parse.return_value = MagicMock(success=False, ast=None, errors=[])
    indexer = WorkspaceIndexer(str(layered.root), parser, layered.resolver)

    index_to_the_end(indexer)

    assert layered.files["quic_shim"] in _scanned(indexer)
    parsed = sorted(call.args[1] for call in parser.parse.call_args_list)
    assert parsed == layered.paths(*_APT_SCOPES)
    assert indexer.get_deep_index_progress()["total_test_files"] == 3


def test_the_deep_index_starts_after_the_test_scopes_are_computed(layered):
    layered.activate("apt")
    indexer, seen = _indexer_noting_its_scopes(layered)

    index_to_the_end(indexer)

    assert seen, "the deep index parsed no file"
    assert seen["scopes"] == layered.paths(*_APT_SCOPES)
    assert seen["entry_points"] == layered.paths(*_APT_ENTRY_POINTS)


def test_the_offline_loader_computes_test_scopes_before_its_deep_index(layered):
    layered.activate("apt")
    indexer, seen = _indexer_noting_its_scopes(layered)
    protocol_dir = layered.root / "protocol-testing" / "apt"
    rows = {
        "apt_stack/apt_entry.ivy": ["apt_run"],
        "apt_tests/apt_attack_test.ivy": ["apt_attack"],
    }
    stored = SimpleNamespace(
        index_dir=str(protocol_dir / ".ivy-index"),
        symbols={},
        includes=SimpleNamespace(to_edges=dict),
        exports={
            rel: ExportImportInfo(file=rel, exports=exports)
            for rel, exports in rows.items()
        },
        requirement_graph=None,
        semantic_model=None,
    )

    populate_from_offline_index(
        SimpleNamespace(protocol_indexes={"apt": stored}),
        indexer,
        requirement_graph=ScopedRequirementModel(),
    )

    wait_for(lambda: not indexer.deep_index_window().open)
    assert seen, "the deep index parsed no file"
    assert seen["scopes"] == layered.paths("apt_entry", "apt_test")
    assert seen["entry_points"] == layered.paths("apt_test")


# -- The bulk passes ----------------------------------------------------------


def test_the_bulk_analysis_is_handed_the_covered_files(layered):
    """Files of a dependency layer that an active entry point includes are analysed."""
    layered.activate("apt")
    server = _bare_server(layered.indexer())
    ran = threading.Event()

    def _record(**_kwargs):
        ran.set()
        return MagicMock()

    server._analysis_pipeline.run_bulk_t1_t2.side_effect = _record
    with (
        patch.object(server, "make_progress_callback", return_value=None),
        patch.object(server, "_send_model_ready_notification"),
        patch.object(server, "_start_bulk_compilation_via_pipeline"),
    ):
        server._start_bulk_analysis()
        assert ran.wait(10), "the bulk analysis never ran"
        for thread in threading.enumerate():
            if thread.name == "ivy-bulk-analysis":
                thread.join(10)

    handed = server._analysis_pipeline.run_bulk_t1_t2.call_args.kwargs["filepaths"]
    assert handed == layered.paths(*_APT_COVERED)


def test_the_bulk_compile_takes_the_active_entry_points_only(layered):
    """A harness of the active layers, like an included scope, is not compiled."""
    layered.activate("apt")
    indexer = layered.indexer()
    graph = indexer.requirement_graph
    assert graph.has_test_scope(layered.files["quic_shim"])  # a scope, not a test
    assert graph.has_test_scope(layered.files["apt_entry"])  # a harness
    server = _bare_server(indexer)
    server._workspace_context = _context(
        layered.root, _selection("apt", _GROUPS["apt"])
    )

    with patch.object(server, "make_progress_callback", return_value=None):
        server._start_bulk_compilation_via_pipeline()

    handed = server._analysis_pipeline.run_bulk_tier3.call_args.args[0]
    assert sorted(handed) == layered.paths(*_APT_ENTRY_POINTS)


def test_an_unlayered_workspace_compiles_every_test_entry_point(layered):
    """No selection can exist without layers, so nothing is skipped."""
    resolver = IncludeResolver(
        str(layered.root), ivy_include_path=str(Path(layered.stdlib_file).parent)
    )
    resolver.create_staging_directory()
    try:
        workspace = _Workspace(
            layered.root, resolver, layered.files, layered.stdlib_file
        )
        server = _bare_server(workspace.indexer())
        server._workspace_context = _context(layered.root)  # nothing selected

        with patch.object(server, "make_progress_callback", return_value=None):
            server._start_bulk_compilation_via_pipeline()
    finally:
        resolver.cleanup_staging()

    handed = server._analysis_pipeline.run_bulk_tier3.call_args.args[0]
    assert sorted(handed) == layered.paths(
        "apt_probe_test", "apt_test", "bgp_test", "quic_test"
    )


def test_the_off_switch_keeps_its_line_and_records_no_skip(
    layered, monkeypatch, tmp_path, caplog
):
    """``IVY_LSP_BULK_COMPILE=0`` turns the pass off before any skip is decided."""
    events = enable_session_rows(monkeypatch, tmp_path)
    monkeypatch.setenv("IVY_LSP_BULK_COMPILE", "0")
    reset_config()
    server = _bare_server(layered.indexer())
    server._workspace_context = _context(layered.root)  # nothing selected
    server._analysis_pipeline = _pipeline()
    caplog.set_level(logging.INFO)

    with patch.object(server._analysis_pipeline, "run_bulk_tier3") as run:
        server._start_bulk_compilation_via_pipeline()

    run.assert_not_called()
    assert rows_of(read_rows(events), "phase", "run_bulk_tier3") == []
    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "Bulk compilation disabled via IVY_LSP_BULK_COMPILE=0" in m for m in messages
    )
    assert not any("Bulk compilation skipped" in m for m in messages)


def test_a_layered_workspace_with_no_selection_skips_the_bulk_compile(
    layered, monkeypatch, tmp_path, caplog
):
    """It compiles nothing, opens no progress bar, and records the skip."""
    events = enable_session_rows(monkeypatch, tmp_path)
    server = _bare_server(layered.indexer())
    server._workspace_context = _context(layered.root)  # nothing selected
    server._analysis_pipeline = _pipeline()
    caplog.set_level(logging.INFO)

    with (
        patch.object(server._analysis_pipeline, "run_bulk_tier3") as run,
        patch.object(server, "make_progress_callback", return_value=None) as bar,
    ):
        server._start_bulk_compilation_via_pipeline()

    run.assert_not_called()
    bar.assert_not_called()
    rows = rows_of(read_rows(events), "phase", "run_bulk_tier3")
    assert [r["status"] for r in rows] == ["start", "skipped"]
    assert rows[1]["payload"]["files"] == 0
    assert rows[1]["payload"]["reason"] == "no workspace selected"
    lines = [
        record.getMessage()
        for record in caplog.records
        if "Bulk compilation skipped" in record.getMessage()
    ]
    assert len(lines) == 1, lines
    for name in ("starting_workspace", "IVY_STARTING_WORKSPACE", "ivy/recompileAll"):
        assert name in lines[0]


def test_a_skip_sends_no_compilation_progress_and_the_monitor_says_skipped(layered):
    """An editor sees no pending compile: no notification, and a skipped reply."""
    server = _bare_server(layered.indexer())
    server._workspace_context = _context(layered.root)  # nothing selected
    server.protocol = MagicMock()
    server._analysis_pipeline = AnalysisPipeline(
        SemanticModel(),
        _SucceedingParser(),
        NullAstEnrichmentAdapter(),
        NullCompilerAdapter(),
        notification_callback=server._send_compilation_progress,
    )
    assert handle_compilation_progress(server)["skipped"] is None

    with patch.object(server, "make_progress_callback", return_value=None):
        server._start_bulk_compilation_via_pipeline()

    sent = [call.args[0] for call in server.protocol.notify.call_args_list]
    assert "ivy/compilationProgress" not in sent
    assert handle_compilation_progress(server)["skipped"] == "no workspace selected"


def test_recompile_all_compiles_the_test_entry_points_only(layered):
    layered.activate("apt")
    host = _CommandHost(layered.indexer())
    assert host.indexer.requirement_graph.has_test_scope(layered.files["apt_entry"])
    register_extended_commands(host)

    reply = asyncio.run(host.recompile_all())

    assert reply["testFileCount"] == 2
    handed = host.analysis_pipeline.run_bulk_tier3.call_args.args[0]
    assert sorted(handed) == layered.paths(*_APT_ENTRY_POINTS)


def test_recompile_all_on_a_skipped_server_compiles_every_test_and_ends_the_skip(
    layered,
):
    """The editor's override still compiles every layer's test entry points."""
    indexer = layered.indexer()
    manager = FakeCompilerManager()
    pipeline = AnalysisPipeline(
        SemanticModel(),
        _SucceedingParser(),
        NullAstEnrichmentAdapter(),
        NullCompilerAdapter(),
        compiler_manager=manager,
        graph_provider=lambda: indexer.requirement_graph,
    )
    server = _bare_server(indexer)
    server._workspace_context = _context(layered.root)  # nothing selected
    server._analysis_pipeline = pipeline
    with patch.object(server, "make_progress_callback", return_value=None):
        server._start_bulk_compilation_via_pipeline()
    assert manager.compile_calls == []
    assert handle_compilation_progress(server)["skipped"] == "no workspace selected"
    host = _CommandHost(indexer)
    host.analysis_pipeline = pipeline
    register_extended_commands(host)

    reply = asyncio.run(host.recompile_all())

    assert reply["testFileCount"] == 4
    assert sorted(manager.compile_calls) == layered.paths(
        "apt_probe_test", "apt_test", "bgp_test", "quic_test"
    )
    assert handle_compilation_progress(server)["skipped"] is None


class _SucceedingParser:
    """The pipeline's parser: every parse succeeds."""

    def parse(self, source: str, filepath: str) -> SimpleNamespace:
        return SimpleNamespace(success=True, ast=None, errors=[])


def _pipeline(model: Optional[SemanticModel] = None, graph_provider=None):
    return AnalysisPipeline(
        model if model is not None else SemanticModel(),
        _SucceedingParser(),
        NullAstEnrichmentAdapter(),
        NullCompilerAdapter(),
        graph_provider=graph_provider,
    )


@pytest.mark.parametrize("group", [None, "apt"])
def test_the_bulk_analysis_of_the_covered_files_gives_every_one_tier_1(layered, group):
    """A covered file no test scope includes gets Tier 1, and no Tier 2."""
    if group is not None:
        layered.activate(group)
    indexer = layered.indexer()
    pipeline = _pipeline(graph_provider=lambda: indexer.requirement_graph)
    covered = indexer.covered_files()
    graph = indexer.requirement_graph
    unscoped = [f for f in covered if not graph.get_tests_for_file(f)]
    assert layered.files["apt_orphan"] in unscoped

    pipeline.run_bulk_t1_t2(covered)

    assert pipeline.unanalysed_files(covered, 1) == []
    assert pipeline.unanalysed_files(covered, 2) == unscoped


# -- A stored-index start -----------------------------------------------------


_TAGGED = "#lang ivy1.7\nrequire x; # [rfc9000:4.1]\n"


def _stored(protocol_dir: Path, model, own: List[str], foreign: List[str] = ()):
    """A loaded protocol index whose manifest lists *own* and *foreign* files."""
    return SimpleNamespace(
        index_dir=str(protocol_dir / ".ivy-index"),
        manifest={
            "files": {rel: {} for rel in own},
            "foreign_files": {rel: {} for rel in foreign},
        },
        symbols={},
        includes=SimpleNamespace(to_edges=dict),
        exports={},
        requirement_graph=None,
        semantic_model=model,
    )


def _rows_for(*paths: str) -> SemanticModel:
    """A stored semantic model holding one tagged row in each of *paths*."""
    model = SemanticModel()
    builder = _pipeline(model)
    for path in paths:
        builder.run_tier1(_TAGGED, path)
    return model


def test_a_stored_index_start_marks_every_file_its_own_manifest_lists(tmp_path, caplog):
    protocol_dir = tmp_path / "protocol-testing" / "quic"
    tagged = str(protocol_dir / "quic_stack" / "quic_frame.ivy")
    untagged = str(protocol_dir / "quic_stack" / "quic_types.ivy")
    stored = _stored(
        protocol_dir,
        _rows_for(tagged),
        ["quic_stack/quic_frame.ivy", "quic_stack/./quic_types.ivy"],
    )
    assert untagged not in stored.semantic_model.files
    pipeline = _pipeline()
    caplog.set_level(logging.INFO)

    populate_from_offline_index(
        SimpleNamespace(protocol_indexes={"quic": stored}),
        MagicMock(),
        pipeline,
        requirement_graph=ScopedRequirementModel(),
    )

    assert pipeline.unanalysed_files([tagged, untagged], 1) == []
    assert pipeline.unanalysed_files([tagged, untagged], 2) == []
    marked = [
        r.getMessage()
        for r in caplog.records
        if "tracking_sets_prepopulated" in r.getMessage()
    ]
    assert len(marked) == 1
    assert "tracking sets with 2 cached files" in marked[0]
    assert '"cached_files": 2' in marked[0]


def test_a_stored_index_start_marks_no_file_of_its_foreign_files(tmp_path):
    protocol_dir = tmp_path / "protocol-testing" / "apt"
    own = str(protocol_dir / "apt_stack" / "apt_model.ivy")
    foreign = str(tmp_path / "protocol-testing" / "quic" / "quic_types.ivy")
    stored = _stored(
        protocol_dir,
        _rows_for(own),
        ["apt_stack/apt_model.ivy"],
        foreign=["../quic/quic_types.ivy"],
    )
    pipeline = _pipeline()

    populate_from_offline_index(
        SimpleNamespace(protocol_indexes={"apt": stored}),
        MagicMock(),
        pipeline,
        requirement_graph=ScopedRequirementModel(),
    )

    assert pipeline.unanalysed_files([own, foreign], 1) == [foreign]


def test_a_protocol_whose_stored_model_failed_to_merge_marks_nothing(tmp_path):
    quic_dir = tmp_path / "protocol-testing" / "quic"
    apt_dir = tmp_path / "protocol-testing" / "apt"
    quic_file = str(quic_dir / "quic_types.ivy")
    apt_file = str(apt_dir / "apt_model.ivy")
    apt_untagged = str(apt_dir / "apt_entry.ivy")
    # A model a merge cannot read: it holds a file but none of a model's rows.
    unmergeable = SimpleNamespace(files={apt_file})
    indexes = {
        "quic": _stored(quic_dir, _rows_for(quic_file), ["quic_types.ivy"]),
        "apt": _stored(apt_dir, unmergeable, ["apt_model.ivy", "apt_entry.ivy"]),
    }
    pipeline = _pipeline()

    populate_from_offline_index(
        SimpleNamespace(protocol_indexes=indexes),
        MagicMock(),
        pipeline,
        requirement_graph=ScopedRequirementModel(),
    )

    assert pipeline.unanalysed_files([quic_file, apt_file, apt_untagged], 1) == [
        apt_file,
        apt_untagged,
    ]


# -- The selection reaches the resolver ---------------------------------------


def test_the_restored_selection_reaches_the_resolver(layered):
    server = _bare_server()
    server._workspace_context = _context(layered.root, _selection("bgp", {"bgp"}))

    server._apply_restored_workspace(layered.resolver)

    assert layered.resolver.find_all_ivy_files(filter_active=True) == layered.paths(
        "bgp_fsm", "bgp_test"
    )


def test_the_restored_selection_is_named_on_a_start_up_phase_row(
    layered, monkeypatch, tmp_path
):
    # ivy-lsp-performance 04, R4's G16: a start-up row names the selection.
    events = enable_session_rows(monkeypatch, tmp_path)
    server = _bare_server()
    server._workspace_context = _context(layered.root, _selection("bgp", {"bgp"}))

    server._apply_restored_workspace(layered.resolver)

    ends = [
        r
        for r in rows_of(read_rows(events), "phase", "apply_restored_workspace")
        if r["status"] != "start"
    ]
    assert [r["payload"]["active_workspace"] for r in ends] == [
        {"group": "bgp", "layers": ["bgp"]}
    ]


def test_with_nothing_restored_the_resolver_is_left_unfiltered(layered):
    server = _bare_server()
    server._workspace_context = _context(layered.root)

    server._apply_restored_workspace(layered.resolver)

    assert layered.resolver.find_all_ivy_files(filter_active=True) == layered.paths(
        *_FILES
    )


def test_a_selection_matching_no_file_is_honoured_and_warned(layered, caplog):
    server = _bare_server()
    server._workspace_context = _context(
        layered.root, _selection("stale_group", {"renamed_layer"})
    )
    caplog.set_level(logging.INFO)

    server._apply_restored_workspace(layered.resolver)

    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and "stale_group" in record.getMessage()
    ]
    assert len(warnings) == 1, warnings
    assert "renamed_layer" in warnings[0]
    assert str(layered.root) in warnings[0]
    indexer = layered.indexer()
    assert _scanned(indexer) == []
    assert indexer.covered_files() == []


def test_the_selection_is_applied_before_the_first_scan(layered, monkeypatch):
    monkeypatch.delenv("IVY_OBSERVABILITY_DIR", raising=False)
    monkeypatch.setattr("ivy_lsp.lsp.server_setup.pinned_session_id", lambda: "s-start")
    state_file = selection_file_path("s-start", str(layered.root))
    state_file.parent.mkdir(parents=True)
    _selection("bgp", {"bgp"}).save(str(state_file))
    context = _context(layered.root)  # the server restores the selection itself
    server = IvyLanguageServer()
    seen = {}

    def _create_indexer(_ws_root, resolver):
        seen["discovery"] = resolver.find_all_ivy_files(filter_active=True)
        return False

    monkeypatch.chdir(layered.root)
    with (
        patch.object(
            IvyLanguageServer,
            "workspace",
            new_callable=PropertyMock,
            return_value=SimpleNamespace(folders={}),
        ),
        patch.object(WorkspaceContext, "detect_only", return_value=context),
        patch.object(server, "_configure_activity_logging"),
        patch.object(
            server, "_create_resolver", return_value=(layered.resolver, "unused")
        ),
        patch.object(server, "_create_parser"),
        patch.object(server, "_load_offline_indexes_background"),
        patch.object(server, "_create_indexer", side_effect=_create_indexer),
    ):
        server._setup_indexer()

    assert seen["discovery"] == layered.paths("bgp_fsm", "bgp_test")


# -- What the server reports --------------------------------------------------


def test_the_indexing_milestone_counts_the_covered_files(layered, caplog):
    layered.activate("bgp")
    server = IvyLanguageServer()
    server._parser = FallbackOnlyParser()
    server._workspace_context = None
    caplog.set_level(logging.INFO)
    with (
        patch.object(server, "make_progress_callback", return_value=None),
        patch.object(server, "window_log_message"),
        patch.object(server, "window_show_message"),
        patch.object(server, "_send_model_ready_notification"),
    ):
        assert server._create_indexer(str(layered.root), layered.resolver)

    messages = [record.getMessage() for record in caplog.records]
    milestone = [m for m in messages if "Indexed " in m and " files" in m]
    assert milestone, messages
    assert "Indexed 2 of 2 files" in milestone[0], milestone[0]
    assert not [m for m in messages if "below the" in m and "discoverable" in m]


# -- Include resolution is not narrowed ---------------------------------------


def test_an_include_into_a_dependency_layer_resolves_with_the_group_active(layered):
    layered.activate("apt")
    resolved = layered.resolver.resolve("quic_frame", layered.files["apt_model"])
    assert resolved == layered.files["quic_frame"]
    resolved = layered.resolver.resolve("quic_types", layered.files["quic_frame"])
    assert resolved == layered.files["quic_types"]
