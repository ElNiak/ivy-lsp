"""A stored index holds the include graph as the server resolves it.

The offline builder resolves each include through the workspace's layers, the
including file's own folder first, as a server's scan does. So a stored edge or
closure can name another protocol's file or a standard-library file, written
relative to the protocol's own directory. Another protocol's file is read for
its own includes, and its export lines count towards a scope's kind and
actions, but its row is never stored; a standard-library file is a leaf. The
manifest lists every such file under ``foreign_files``, both staleness checks
count it, a Language Server's start from the stored indexes joins its paths to
the keys the other protocol's rows use, and a stored scope, remapped as a
reader remaps the stored graph, holds the canonical paths the tools compare
against.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Dict

import pytest

from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
from ivy_lsp.core.parsing.fallback_parser import FallbackOnlyParser
from ivy_lsp.core.parsing.tiered_extractor import tier1_available
from ivy_lsp.core.workspace.context import WorkspaceContext
from ivy_lsp.core.workspace.detection import WorkspaceConfig, WorkspaceLayer
from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.utils.hashing import file_sha256
from ivy_lsp.lsp.index_builder import INDEX_FORMAT_VERSION, IndexBuilder
from ivy_lsp.lsp.offline_index_loader import populate_from_offline_index
from ivy_lsp.mcp.model_builder import merge_stored_requirement_graphs

STDLIB = "ivy/include/1.7"

# P's layer depends on Q's, as apt's depends on quic's. P's only test reaches
# Q's export two includes away, and Q's exporting file reaches the standard
# library and a file whose name P also has, which resolves from Q's file's own
# folder. The standard library file includes another, which a full parse of
# P's test pulls in but which no scan reaches.
_LAYERS = [
    WorkspaceLayer(id="q", include_paths=["protocol-testing/q"], priority=1),
    WorkspaceLayer(
        id="p", include_paths=["protocol-testing/p"], priority=2, depends_on=["q"]
    ),
]

_FILES = {
    "protocol-testing/q/q_lib.ivy": "include q_dep\ntype q_lib_type\n",
    "protocol-testing/q/q_dep.ivy": (
        "include std_lib\ninclude common\naction q_send\nexport q_send\n"
    ),
    "protocol-testing/q/common.ivy": "type q_common\n",
    "protocol-testing/p/p_stack/p_types.ivy": "type p_type\n",
    "protocol-testing/p/p_stack/common.ivy": "type p_common\n",
    "protocol-testing/p/p_tests/p_cross_test.ivy": "include q_lib\ninclude p_types\n",
    f"{STDLIB}/std_lib.ivy": "include std_dep\ntype std_type\n",
    f"{STDLIB}/std_dep.ivy": "type std_dep_type\n",
}

_TEST = "p_tests/p_cross_test.ivy"
_OWN = {_TEST, "p_stack/p_types.ivy", "p_stack/common.ivy"}
_FOREIGN = {
    "../q/q_lib.ivy",
    "../q/q_dep.ivy",
    "../q/common.ivy",
    f"../../{STDLIB}/std_lib.ivy",
}
_CLOSURE = {_TEST, "p_stack/p_types.ivy"} | _FOREIGN
# The vouch goes on through the library's own includes, past where the graph
# stops: std_dep.ivy, which a full parse of P's test pulls in, is vouched for
# and is in no scope.
_VOUCHED = _FOREIGN | {f"../../{STDLIB}/std_dep.ivy"}


@pytest.fixture(autouse=True)
def _fresh_config():
    reset_config()
    yield
    reset_config()


def _write(root: Path, files: Dict[str, str]) -> None:
    for relative, body in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#lang ivy1.7\n" + body)


def _config(root: Path) -> WorkspaceConfig:
    return WorkspaceConfig(
        workspace_root=str(root),
        detected_by="test",
        exclude_paths=["ivy"],
        workspace_layers=list(_LAYERS),
    )


def _use_stdlib(monkeypatch, stdlib_dir: Path) -> None:
    """Make the builder's resolver find the standard library at *stdlib_dir*."""
    monkeypatch.setattr(
        "ivy_lsp.core.indexer.include_resolver.ivy_stdlib_dir",
        lambda: str(stdlib_dir),
    )


def _build(root: Path, *protocols: str) -> None:
    builder = IndexBuilder(str(root), _config(root))
    for protocol in protocols:
        summary = builder.build_protocol(str(root / "protocol-testing" / protocol))
        assert summary["status"] == "ok", summary


def _stored(root: Path, protocol: str, name: str):
    with open(root / "protocol-testing" / protocol / ".ivy-index" / name) as fh:
        return json.load(fh)


def _context(root: Path) -> WorkspaceContext:
    context = WorkspaceContext(
        workspace_root=str(root),
        project_type="fallback",
        workspace_config=_config(root),
    )
    context.load_indexes()
    return context


def _stored_graph(root: Path, protocol: str):
    graph = _context(root).protocol_indexes[protocol].requirement_graph
    assert graph is not None
    return graph


def _server_resolver(root: Path) -> IncludeResolver:
    resolver = IncludeResolver(
        str(root),
        ivy_include_path=str(root / STDLIB),
        exclude_paths=["ivy"],
        workspace_layers=list(_LAYERS),
    )
    resolver.create_staging_directory()
    resolver.build_layered_staging()
    return resolver


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """P and Q under one root, the standard library inside it; nothing built."""
    root = tmp_path.resolve() / "workspace"
    _write(root, _FILES)
    _use_stdlib(monkeypatch, root / STDLIB)
    return root


@pytest.fixture
def built(workspace):
    """The workspace with both protocols' stored indexes built."""
    _build(workspace, "q", "p")
    return workspace


def _real(root: Path, relative: str) -> str:
    return os.path.realpath(str(root / relative))


# -- The stored graph and scopes ----------------------------------------------


def test_a_placed_test_whose_exports_sit_in_another_protocol_is_a_stored_entry_point(
    built,
):
    scope = _stored_graph(built, "p").get_test_scope(_TEST)

    assert scope is not None
    assert scope.kind == "entry_point"
    assert set(scope.include_closure) == _CLOSURE
    assert "q_send" in scope.exported_actions


def test_the_stored_edges_are_the_walked_graph(built):
    # A file's edges are its own include lines, as a scan reads them, not every
    # module its full parse pulled in; another protocol's files are walked for
    # theirs, resolved from their own folder; a standard-library file is a leaf.
    assert _stored(built, "p", "includes.json") == {
        _TEST: ["../q/q_lib.ivy", "p_stack/p_types.ivy"],
        "../q/q_lib.ivy": ["../q/q_dep.ivy"],
        "../q/q_dep.ivy": [f"../../{STDLIB}/std_lib.ivy", "../q/common.ivy"],
    }


def test_another_protocols_rows_are_never_stored_or_scoped(built):
    assert set(_stored(built, "p", "exports.json")) == _OWN
    assert [test for test, _ in _stored_graph(built, "p").iter_test_scopes()] == [_TEST]


def test_the_manifest_vouches_for_every_foreign_file(built):
    manifest = _stored(built, "p", "manifest.json")

    assert manifest["version"] == INDEX_FORMAT_VERSION
    assert set(manifest["files"]) == _OWN
    assert set(manifest["foreign_files"]) == _VOUCHED
    p_dir = built / "protocol-testing" / "p"
    for relative, entry in manifest["foreign_files"].items():
        path = os.path.normpath(os.path.join(str(p_dir), relative))
        assert entry["sha256"] == file_sha256(path)
        assert entry["size"] == os.path.getsize(path)
        assert entry["mtime"] == pytest.approx(os.path.getmtime(path))


def test_two_files_with_one_basename_resolve_from_the_including_files_folder(
    tmp_path, monkeypatch
):
    root = tmp_path.resolve() / "workspace"
    _write(
        root,
        {
            "protocol-testing/p/p_stack/dir_a/common.ivy": "type a_common\n",
            "protocol-testing/p/p_stack/dir_b/common.ivy": "type b_common\n",
            "protocol-testing/p/p_stack/dir_b/user.ivy": "include common\n",
            f"{STDLIB}/std_lib.ivy": "type std_type\n",
        },
    )
    _use_stdlib(monkeypatch, root / STDLIB)
    _build(root, "p")

    edges = _stored(root, "p", "includes.json")
    assert edges["p_stack/dir_b/user.ivy"] == ["p_stack/dir_b/common.ivy"]


def test_a_target_outside_the_workspace_root_is_left_out_and_logged(
    tmp_path, monkeypatch, caplog
):
    root = tmp_path.resolve() / "workspace"
    _write(root, {k: v for k, v in _FILES.items() if not k.startswith(STDLIB)})
    outside = tmp_path.resolve() / "outside_stdlib"
    _write(outside, {"std_lib.ivy": "type std_type\n"})
    _use_stdlib(monkeypatch, outside)

    with caplog.at_level(logging.WARNING, logger="ivy_lsp.lsp.index_builder"):
        _build(root, "p")

    edges = _stored(root, "p", "includes.json")
    assert edges["../q/q_dep.ivy"] == ["../q/common.ivy"]
    assert not any(
        "std_lib" in target for targets in edges.values() for target in targets
    )
    manifest = _stored(root, "p", "manifest.json")
    assert set(manifest["foreign_files"]) == {
        "../q/q_lib.ivy",
        "../q/q_dep.ivy",
        "../q/common.ivy",
    }
    warnings = [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING
        and "outside the workspace root" in r.getMessage()
    ]
    assert len(warnings) == 1
    assert "std_lib.ivy" in warnings[0]


# -- A start from the stored indexes ------------------------------------------


def _cold_indexer(root: Path) -> WorkspaceIndexer:
    indexer = WorkspaceIndexer(str(root), FallbackOnlyParser(), _server_resolver(root))
    indexer.index_workspace()
    return indexer


def _stored_indexer(root: Path) -> WorkspaceIndexer:
    """An indexer filled as a Language Server's stored start fills it."""
    indexer = WorkspaceIndexer(str(root), FallbackOnlyParser(), _server_resolver(root))
    context = _context(root)
    merge = merge_stored_requirement_graphs(
        context.protocol_indexes, str(root), tier1_available()
    )
    assert merge.graph is not None, merge.skipped
    populate_from_offline_index(context, indexer, requirement_graph=merge.graph)
    return indexer


def _scopes(indexer: WorkspaceIndexer) -> Dict[str, tuple]:
    return {
        os.path.realpath(path): (
            scope.kind,
            frozenset(os.path.realpath(f) for f in scope.include_closure),
        )
        for path, scope in indexer.requirement_graph.iter_test_scopes()
    }


def test_a_stored_start_holds_the_scopes_a_cold_start_holds(built):
    cold = _cold_indexer(built)
    stored = _stored_indexer(built)

    test = _real(built, "protocol-testing/p/" + _TEST)
    assert sorted(
        map(os.path.realpath, stored.requirement_graph.list_test_entry_points())
    ) == [test]
    assert _scopes(stored) == _scopes(cold)
    _kind, closure = _scopes(stored)[test]
    assert {
        _real(built, "protocol-testing/q/q_lib.ivy"),
        _real(built, "protocol-testing/q/q_dep.ivy"),
        _real(built, f"{STDLIB}/std_lib.ivy"),
    } <= closure


def test_a_start_from_one_protocols_index_still_walks_the_other_protocols_files(
    workspace,
):
    _build(workspace, "p")
    stored = _stored_indexer(workspace)
    test = os.path.join(str(workspace), "protocol-testing", "p", _TEST)

    reached = stored.include_graph.get_transitive_includes(test)

    assert {
        os.path.join(str(workspace), "protocol-testing", "q", "q_lib.ivy"),
        os.path.join(str(workspace), "protocol-testing", "q", "q_dep.ivy"),
        os.path.join(str(workspace), STDLIB, "std_lib.ivy"),
    } <= reached


def test_a_stored_edge_joins_to_the_other_protocols_row_key(built):
    stored = _stored_indexer(built)
    test = os.path.join(str(built), "protocol-testing", "p", _TEST)

    reached = stored.include_graph.get_transitive_includes(test)

    assert os.path.join(str(built), "protocol-testing", "q", "q_lib.ivy") in reached
    assert not any(".." in path.split(os.sep) for path in reached)


# -- Staleness ----------------------------------------------------------------


def _staleness(root: Path):
    builder_view = IndexBuilder(str(root), _config(root)).check_status(
        str(root / "protocol-testing" / "p")
    )
    context_view = _context(root).protocol_indexes["p"].staleness
    return builder_view, context_view


def test_unchanged_foreign_files_keep_the_protocol_fresh(built):
    builder_view, context_view = _staleness(built)

    assert builder_view["status"] == "fresh"
    assert builder_view["total_files"] == len(_OWN) + len(_VOUCHED)
    assert context_view.status == "fresh"
    assert context_view.total_files == len(_OWN) + len(_VOUCHED)


def test_a_removed_foreign_file_makes_the_protocol_stale(built):
    os.remove(built / "protocol-testing" / "q" / "q_dep.ivy")

    builder_view, context_view = _staleness(built)

    assert builder_view["status"] != "fresh"
    assert builder_view["changed_files"] == 1
    assert builder_view["total_files"] == len(_OWN) + len(_VOUCHED)
    assert context_view.changed_files == 1
    assert [(c.rel_path, c.reason) for c in context_view.file_changes] == [
        ("../q/q_dep.ivy", "removed")
    ]


def test_a_changed_foreign_file_makes_the_protocol_stale(built):
    path = built / "protocol-testing" / "q" / "q_dep.ivy"
    path.write_text(
        "#lang ivy1.7\ninclude std_lib\ninclude common\naction q_send\nexport q_send\n"
        "type q_dep_changed\n"
    )
    later = os.path.getmtime(path) + 10
    os.utime(path, (later, later))

    builder_view, context_view = _staleness(built)

    assert builder_view["changed_files"] == 1
    assert context_view.changed_files == 1
    assert [(c.rel_path, c.reason) for c in context_view.file_changes] == [
        ("../q/q_dep.ivy", "modified")
    ]


def test_an_index_of_another_format_counts_its_foreign_files_as_changed(built):
    manifest_path = built / "protocol-testing" / "p" / ".ivy-index" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["version"] = INDEX_FORMAT_VERSION - 1
    manifest_path.write_text(json.dumps(manifest))

    builder_view = IndexBuilder(str(built), _config(built)).check_status(
        str(built / "protocol-testing" / "p")
    )

    assert builder_view["status"] == "stale_major"
    assert (
        builder_view["changed_files"]
        == builder_view["total_files"]
        == len(_OWN) + len(_VOUCHED)
    )


# -- A stored scope as a reader remaps it -------------------------------------


def test_a_stored_scope_remaps_to_canonical_paths(built):
    index = _context(built).protocol_indexes["p"]
    assert index.requirement_graph is not None
    index.requirement_graph.remap_paths(os.path.dirname(index.index_dir))
    test = _real(built, "protocol-testing/p/" + _TEST)
    scope = index.requirement_graph.get_test_scope(test)

    assert scope is not None
    assert scope.test_file == test
    p_dir = built / "protocol-testing" / "p"
    assert set(scope.include_closure) == {
        os.path.realpath(os.path.join(str(p_dir), relative)) for relative in _CLOSURE
    }
    assert test in scope.include_closure
