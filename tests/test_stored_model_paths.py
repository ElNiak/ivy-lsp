"""A stored model names its files from the protocol's folder; a reader places them.

The files, the ids and the edge ends of a stored model are relative to the
protocol's folder, and both readers that merge stored models, a Language Server's
start and the MCP process's build, make them absolute under the folder as it is
found now. So a copied or moved workspace reads its own files, and a row's file
reads as the stored symbols' and the stored include graph's files do: by its real
path.
"""

from __future__ import annotations

import gzip
import json
import os
import pickle
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ivy_lsp.core.analysis import light_mode_extractor, requirement_extractor
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
from ivy_lsp.core.parsing.fallback_parser import FallbackOnlyParser
from ivy_lsp.core.parsing.tiered_extractor import tier1_available
from ivy_lsp.core.semantic import model as model_module
from ivy_lsp.core.semantic.edges import SemanticEdgeType
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.nodes import RfcRequirement, SymbolNode
from ivy_lsp.core.workspace.context import WorkspaceContext, read_stored_manifests
from ivy_lsp.lsp.index_builder import IndexBuilder
from ivy_lsp.lsp.offline_index_loader import populate_from_offline_index
from ivy_lsp.mcp.model_builder import (
    build_mcp_model,
    merge_stored_requirement_graphs,
    stored_index_faults,
    write_protocol_models,
)
from tests.helpers.two_protocols import (
    TWO_PROTOCOL_FILES,
    build_indexes,
    loaded_context,
    server_resolver,
    two_protocol_config,
    use_stdlib,
    write_ivy_files,
)

pytestmark = pytest.mark.unit

_CALLS = {
    # Both protocols hold a file of this name: two files, never one.
    "protocol-testing/q/shared.ivy": (
        "action q_low\naction q_top = {\n    call q_low;\n}\n"
    ),
    "protocol-testing/p/shared.ivy": (
        "action p_low\naction p_top = {\n    call p_low;  # [rfc9000:4.1]\n}\n"
    ),
}
_TEST = "protocol-testing/p/p_tests/p_cross_test.ivy"


@pytest.fixture
def workspace(tmp_path, monkeypatch) -> Path:
    """Two protocols with stored indexes, and the library inside the workspace."""
    root = tmp_path.resolve() / "built"
    write_ivy_files(root, {**TWO_PROTOCOL_FILES, **_CALLS})
    use_stdlib(monkeypatch, root / "ivy/include/1.7")
    build_indexes(root, "q", "p")
    return root


def _stored_graph(context: WorkspaceContext) -> Any:
    """The requirement graph a Language Server takes from *context*, or None."""
    return merge_stored_requirement_graphs(
        context.protocol_indexes, context.workspace_root, tier1_available
    ).graph


def _server_start(
    context: WorkspaceContext, pipeline: Any = None
) -> tuple[WorkspaceIndexer, Any]:
    """The indexer and the model a Language Server starts with from *context*."""
    root = Path(context.workspace_root)
    indexer = WorkspaceIndexer(str(root), FallbackOnlyParser(), server_resolver(root))
    graph = _stored_graph(context)
    model = populate_from_offline_index(
        context, indexer, analysis_pipeline=pipeline, requirement_graph=graph
    )
    return indexer, model


def _mcp_start(context: WorkspaceContext) -> Any:
    """The model the MCP process builds from *context*, no protocol rebuilt."""
    return build_mcp_model(context, context.workspace_root, (), None, lambda _root: [])


def _calls(model: Any) -> dict[str, tuple[str, str]]:
    """Each caller's name -> its file and the file of the action it calls."""
    return {
        node.name: (node.file, model.get_node(target).file)
        for node in model.get_nodes_by_type(SymbolNode)
        for _, target in model.get_outgoing(node.id, SemanticEdgeType.CALLS)
    }


def _files(root: Path, *protocols: str) -> set[str]:
    return {
        str(path)
        for protocol in protocols
        for path in (root / "protocol-testing" / protocol).rglob("*.ivy")
    }


def test_the_stored_model_names_every_path_from_the_protocols_folder(workspace):
    """No file, id or edge end of a stored model names the checkout, nor any row."""
    index_dir = workspace / "protocol-testing/p/.ivy-index"
    pickled = gzip.decompress((index_dir / "semantic_model.pickle.gz").read_bytes())
    assert str(workspace).encode() not in pickled
    for artifact in index_dir.glob("*.json"):
        assert str(workspace) not in artifact.read_text(), artifact.name

    stored = loaded_context(workspace).protocol_indexes["p"].semantic_model
    assert "shared.ivy" in stored.files
    assert not any(os.path.isabs(path) for path in stored.files)
    caller = stored.get_node("shared.ivy:3:p_top:symbol")
    assert stored.get_outgoing(caller.id) == [
        (SemanticEdgeType.CALLS, "shared.ivy:2:p_low:symbol")
    ]


@pytest.mark.parametrize("reader", ["language server", "mcp"])
def test_a_moved_workspace_reads_its_own_files(workspace, tmp_path, reader):
    """Rows, ids and calls name the new place, and the old place is not needed."""
    moved = tmp_path.resolve() / "elsewhere" / "moved"
    shutil.copytree(workspace, moved)
    shutil.rmtree(workspace)
    context = loaded_context(moved)

    model = _mcp_start(context) if reader == "mcp" else _server_start(context)[1]

    # One file has no row: a file of include lines alone.
    assert model.files == _files(moved, "p", "q") - {str(moved / _TEST)}
    p, q = (str(moved / f"protocol-testing/{name}/shared.ivy") for name in "pq")
    assert _calls(model) == {"p_top": (p, p), "q_top": (q, q)}
    assert {n.id for n in model.get_nodes_in_file(p)} == {
        f"{p}:2:p_low:symbol",
        f"{p}:3:p_top:symbol",
        # The line of an RFC tag counts from zero.
        f"{p}:3:tags",
    }


def test_a_servers_row_names_its_file_as_the_symbols_and_the_includes_do(workspace):
    """One place for a file: the model, the symbol table and the include graph.

    P's test includes a file of Q, stored as ``../q/q_lib.ivy``.
    """
    indexer, model = _server_start(loaded_context(workspace))
    q_lib = str(workspace / "protocol-testing/q/q_lib.ivy")

    [row] = model.get_nodes_by_name("q_lib_type")
    assert row.file == q_lib
    assert [s.filepath for s in indexer.lookup_symbol("q_lib_type")] == [q_lib]
    assert q_lib in indexer.include_graph.get_transitive_includes(
        str(workspace / _TEST)
    )
    # A later analysis of the file finds the stored rows under its path.
    model.update_file(q_lib, [], [], "tier3")
    assert model.get_nodes_by_name("q_lib_type") == []


def test_a_server_vouches_for_the_files_it_placed(workspace):
    """The files on record as analysed, and those whose text is known, are absolute."""
    marked: list[set[str]] = []
    pipeline = SimpleNamespace(mark_files_analyzed=marked.append)

    _, model = _server_start(loaded_context(workspace), pipeline)

    assert marked == [_files(workspace, "p", "q")]
    assert set(model.row_texts()) == _files(workspace, "p", "q") - {
        str(workspace / _TEST)
    }


def test_a_workspace_opened_through_a_link_reads_the_real_files(workspace, tmp_path):
    """Detection follows the link, so the rows lie under the real folder."""
    (workspace / ".ivyworkspace").write_text(json.dumps({"version": 3}))
    link = tmp_path / "link"
    link.symlink_to(workspace)

    context = WorkspaceContext.load(str(link))

    model = _mcp_start(context)
    assert str(workspace / "protocol-testing/p/shared.ivy") in model.files
    assert not any(str(link) in path for path in model.files)


def test_a_row_of_a_linked_protocol_folder_names_the_real_file(tmp_path):
    """The link is followed, for the stored symbols as for the stored model."""
    root = tmp_path.resolve() / "ws"
    folder = root / "protocol-testing/q"
    write_ivy_files(root, {"protocol-testing/q/shared.ivy": "type linked\n"})
    build_indexes(root, "q")
    outside = tmp_path.resolve() / "specs"
    folder.rename(outside)
    folder.symlink_to(outside)

    indexer, model = _server_start(loaded_context(root))

    real = str(outside / "shared.ivy")
    assert [n.file for n in model.get_nodes_by_name("linked")] == [real]
    assert [s.filepath for s in indexer.lookup_symbol("linked")] == [real]


def test_a_model_the_mcp_process_writes_is_relative_and_the_served_one_is_not(
    workspace,
):
    """The rebuilt model's nodes are shared with the served one: neither moves."""
    folder = workspace / "protocol-testing/p"
    path = str(folder / "shared.ivy")
    model = SemanticModel()
    for name in ("low", "top"):
        model.add_node(
            SymbolNode(
                id=f"{path}:1:{name}:symbol",
                name=name,
                qualified_name=name,
                kind="action",
                file=path,
                line=1,
            )
        )
    model.add_edge(
        f"{path}:1:top:symbol", SemanticEdgeType.CALLS, f"{path}:1:low:symbol"
    )
    served = SemanticModel()
    served.merge_from(model)

    write_protocol_models(str(workspace), {str(folder): model}, lambda _root: [])

    with gzip.open(folder / ".ivy-index/semantic_model.pickle.gz", "rb") as fh:
        stored = pickle.load(fh)  # noqa: S301
    assert stored.files == {"shared.ivy"}
    assert stored.get_outgoing("shared.ivy:1:top:symbol") == [
        (SemanticEdgeType.CALLS, "shared.ivy:1:low:symbol")
    ]
    for kept in (served, model):
        assert {node.file for node in kept.get_nodes_by_type(SymbolNode)} == {path}


def test_only_the_file_part_of_an_id_changes():
    """A tag's id is kept, a file's name may hold a colon, a file may lie outside."""
    model = SemanticModel()
    model.add_node(
        RfcRequirement(
            id="rfc9000:4.1", rfc="RFC9000", section="4.1", text="", level="MUST"
        )
    )
    for path in (
        "/ws/protocol-testing/p/odd:name.ivy",
        "/ws/protocol-testing/q/x.ivy",
    ):
        model.add_node(
            SymbolNode(
                id=f"{path}:3:a.b:symbol",
                name="b",
                qualified_name="a.b",
                kind="action",
                file=path,
                line=3,
            )
        )

    stored = model.relative_to("/ws/protocol-testing/p")
    assert stored.get_node("rfc9000:4.1") is not None
    assert stored.get_node("odd:name.ivy:3:a.b:symbol").file == "odd:name.ivy"
    assert stored.get_node("../q/x.ivy:3:a.b:symbol").file == "../q/x.ivy"

    placed = stored.placed_in("/other/p")
    assert placed.get_node("rfc9000:4.1") is not None
    assert placed.get_node("/other/p/odd:name.ivy:3:a.b:symbol") is not None
    assert placed.get_node("/other/q/x.ivy:3:a.b:symbol").file == "/other/q/x.ivy"


def test_a_failed_export_reading_stores_the_relative_file(workspace, monkeypatch):
    """The empty row stored in place of the exports names the file as the others do."""

    def _raises(*_args, **_kwargs):
        raise RuntimeError("no exports")

    monkeypatch.setattr(requirement_extractor, "extract_exports_imports_full", _raises)
    monkeypatch.setattr(light_mode_extractor, "extract_exports_imports_light", _raises)
    # An index at the current number would lend its rows to the build.
    shutil.rmtree(workspace / "protocol-testing" / "p" / ".ivy-index")
    build_indexes(workspace, "p")

    index_dir = workspace / "protocol-testing" / "p" / ".ivy-index"
    rows = json.loads((index_dir / "exports.json").read_text())
    assert not any(row["exports"] for row in rows.values())
    assert {name: row["file"] for name, row in rows.items()} == {
        name: name for name in rows
    }


def _stored_at(workspace: Path, version: int) -> None:
    """Give each stored index an earlier format, and a row no file has."""
    for name in "pq":
        index_dir = workspace / "protocol-testing" / name / ".ivy-index"
        manifest = json.loads((index_dir / "manifest.json").read_text())
        manifest["version"] = version
        (index_dir / "manifest.json").write_text(json.dumps(manifest))
        rows = json.loads((index_dir / "symbols.json").read_text())
        rows["shared.ivy"][0]["name"] = "only_stored_then"
        (index_dir / "symbols.json").write_text(json.dumps(rows))


# 30 held absolute paths; 31 one id for two requirements on a line; 32 no flag for a
# statement that asserts nothing; 33 a requirement's column under another name; 34 a
# graph of requirements alone; 35 no word on which rows an instance copied.
@pytest.mark.parametrize("version", [30, 31, 32, 33, 34, 35])
def test_an_index_of_an_earlier_format_is_refused_by_every_reader(workspace, version):
    """The load, the check before a start, both starts, the status and a build."""
    _stored_at(workspace, version)
    reason = f"its format version is {version}; this engine reads "

    context = loaded_context(workspace)
    assert not context.has_index()
    assert sorted(context.index_refusals) == ["p", "q"]
    assert all(why.startswith(reason) for why in context.index_refusals.values())
    faults = stored_index_faults(read_stored_manifests(str(workspace)))
    assert all(faults[name].startswith(reason) for name in "pq")
    # A Language Server scans the workspace when no stored graph can be merged.
    assert _stored_graph(context) is None
    # The listing holds no file, so any row would be a stored one.
    assert _mcp_start(context).files == set()

    builder = IndexBuilder(str(workspace), two_protocol_config(workspace))
    folder = workspace / "protocol-testing/p"
    assert builder.check_status(str(folder))["status"] == "stale_major"
    # A build that is not forced reads every file again, and takes no stored row.
    summary = builder.build_protocol(str(folder))
    assert summary["status"] == "ok", summary
    assert builder.check_status(str(folder))["status"] == "fresh"
    rows = (folder / ".ivy-index/symbols.json").read_text()
    assert "p_low" in rows
    assert "only_stored_then" not in rows


def test_a_protocol_folder_copied_under_a_new_name_is_indexed_again(workspace):
    """The graph's ids begin with the old name, so its rows would join that protocol."""
    folder = workspace / "protocol-testing/r"
    shutil.copytree(workspace / "protocol-testing/p", folder)

    context = loaded_context(workspace)
    assert sorted(context.protocol_indexes) == ["p", "q"]
    assert context.index_refusals == {"r": "it was built for the protocol 'p'"}
    faults = stored_index_faults(read_stored_manifests(str(workspace)))
    assert faults["r"] == "it was built for the protocol 'p'"
    # The two loaded graphs lack it, so neither server starts from them.
    assert _stored_graph(context) is None

    builder = IndexBuilder(str(workspace), two_protocol_config(workspace))
    status = builder.check_status(str(folder))
    assert status["status"] == "stale_major"
    assert status["refusal"] == "it was built for the protocol 'p'"
    assert status["rebuild_with"].startswith('ivy_index(protocol="r")')
    assert builder.build_protocol(str(folder))["status"] == "ok"
    assert builder.check_status(str(folder))["status"] == "fresh"
    context = loaded_context(workspace)
    assert not context.index_refusals
    assert _stored_graph(context) is not None
    graph = context.protocol_indexes["r"].requirement_graph
    assert {name.split("/")[0] for name in graph.actions} == {"r"}


# 1 held absolute paths; 2 a line's tags under an id that a requirement now has; 3 no
# word on what a line's verdict was read from.
@pytest.mark.parametrize("stamp", [1, 2, 3])
def test_a_model_of_an_earlier_stamp_is_not_read(workspace, monkeypatch, stamp):
    """The stamp refuses it even beside a manifest of this engine's format."""
    folder = workspace / "protocol-testing/p"
    with monkeypatch.context() as earlier:
        earlier.setattr(model_module, "SEMANTIC_MODEL_FORMAT", stamp)
        write_protocol_models(
            str(workspace), {str(folder): SemanticModel()}, lambda _root: []
        )

    indexes = loaded_context(workspace).protocol_indexes

    assert indexes["p"].semantic_model is None
    assert indexes["q"].semantic_model is not None
    [quarantined] = (folder / ".ivy-index").glob("*.corrupt-*")
    assert quarantined.name.startswith("semantic_model.pickle.gz")
