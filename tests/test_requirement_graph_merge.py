"""Every indexed protocol must reach the workspace requirement graph.

The offline route used to return the first acceptable protocol's graph as if
it were the whole workspace's. With seven indexed protocols that made six of
them invisible, and an invisible requirement answers "absent" exactly as a
genuinely missing one does. Nothing caught it because no test used more than
one protocol.
"""

from __future__ import annotations

import errno
import json
import os
from types import SimpleNamespace

import pytest

from ivy_lsp.core.analysis.requirement_graph import (
    EdgeType,
    RequirementGraph,
    RequirementNode,
)
from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel, TestScope
from ivy_lsp.core.workspace.context import StalenessInfo
from ivy_lsp.lsp.index_builder import INDEX_FORMAT_VERSION

pytestmark = pytest.mark.unit

ACCEPTABLE_MANIFEST = {
    "version": INDEX_FORMAT_VERSION,
    "default_parse_tier": "ast",
    "tier1_available": True,
}


LIVE_SOURCE = """#lang ivy1.7

type t
interpret t -> int

export action send(x:t) = {
    require x > 0;
}
"""


def _requirement(req_id: str, file: str, line: int = 10) -> RequirementNode:
    return RequirementNode(
        id=req_id,
        kind="require",
        formula_text="x > 0",
        line=line,
        start_col=0,
        file=file,
        monitor_action="send",
        mixin_kind="before",
        extraction_tier="ast",
    )


# --- the merge primitive ----------------------------------------------------


def test_merge_from_brings_nodes_from_both_graphs():
    a = RequirementGraph()
    a.add_requirement(_requirement("a.ivy:1", "a.ivy", 1))
    b = RequirementGraph()
    b.add_requirement(_requirement("b.ivy:2", "b.ivy", 2))

    a.merge_from(b)

    assert set(a.requirements) == {"a.ivy:1", "b.ivy:2"}


def test_merge_from_deduplicates_edges_and_stays_idempotent():
    a = RequirementGraph()
    a.add_requirement(_requirement("a.ivy:1", "a.ivy", 1))
    b = RequirementGraph()
    b.add_requirement(_requirement("b.ivy:2", "b.ivy", 2))
    b.add_edge("b.ivy:2", EdgeType.READS, "var")

    a.merge_from(b)
    a.merge_from(b)

    assert a.edges.count(("b.ivy:2", EdgeType.READS, "var")) == 1
    assert a.get_outgoing_edges("b.ivy:2") == [(EdgeType.READS, "var")]


def test_merge_from_carries_the_test_scope_layer():
    """A plain base-class merge would silently drop every scope but the first."""
    a = ScopedRequirementModel()
    b = ScopedRequirementModel()
    b._test_scopes["quic_tests/quic_test.ivy"] = TestScope(
        test_file="quic_tests/quic_test.ivy",
        include_closure=frozenset(),
        exported_actions=frozenset(),
        imported_actions=frozenset(),
        tester_role="client",
        kind="entry_point",
    )

    a.merge_from(b)

    assert a.has_test_scope("quic_tests/quic_test.ivy")


def test_merge_from_tolerates_a_graph_with_no_scope_layer():
    scoped = ScopedRequirementModel()
    plain = RequirementGraph()
    plain.add_requirement(_requirement("p.ivy:1", "p.ivy", 1))

    scoped.merge_from(plain)

    assert "p.ivy:1" in scoped.requirements
    assert scoped.list_test_files() == []


# --- the offline route ------------------------------------------------------


def _protocol(tmp_path, name, req_file, staleness="fresh"):
    """One fake ProtocolIndex whose graph holds a single requirement."""
    proto_dir = tmp_path / "protocol-testing" / name
    proto_dir.mkdir(parents=True)
    graph = ScopedRequirementModel()
    graph.add_requirement(_requirement(f"{req_file}:10", req_file))
    return proto_dir, SimpleNamespace(
        manifest=dict(ACCEPTABLE_MANIFEST),
        requirement_graph=graph,
        index_dir=str(proto_dir / ".ivy-index"),
        staleness=StalenessInfo(staleness, 0, 0),
    )


def test_offline_route_merges_every_protocol(tmp_path, monkeypatch):
    """The regression test for first-wins: both protocols must survive."""
    from ivy_lsp.mcp import model_builder

    monkeypatch.setattr(model_builder, "tier1_available", lambda: True)
    dir_one, one = _protocol(tmp_path, "one", "one.ivy")
    dir_two, two = _protocol(tmp_path, "two", "two.ivy")
    ctx = SimpleNamespace(
        has_index=lambda: True,
        protocol_indexes={"one": one, "two": two},
    )

    graph = model_builder.build_requirement_graph(
        root=str(tmp_path),
        ivy_files=[],
        resolver=None,
        include_paths=[],
        exclude_dirs=frozenset(),
        workspace_context=ctx,
    )

    assert graph is not None
    files = {req.file for req in graph.requirements.values()}
    assert files == {
        os.path.join(str(dir_one), "one.ivy"),
        os.path.join(str(dir_two), "two.ivy"),
    }


def test_offline_route_refuses_a_partial_merge(tmp_path, monkeypatch):
    """One unusable protocol must not yield a graph missing it silently.

    Falling through to the live build is slower but honest; returning the
    other protocols would be indistinguishable from those requirements not
    existing.
    """
    from ivy_lsp.mcp import model_builder

    monkeypatch.setattr(model_builder, "tier1_available", lambda: True)
    _, good = _protocol(tmp_path, "good", "good.ivy")
    _, stale = _protocol(tmp_path, "stale", "stale.ivy", staleness="stale_major")
    ctx = SimpleNamespace(
        has_index=lambda: True,
        protocol_indexes={"good": good, "stale": stale},
    )
    # A real source file, so the fallback produces a graph of its own rather
    # than the empty None an absent file list would give.
    (tmp_path / "live.ivy").write_text(LIVE_SOURCE)

    graph = model_builder.build_requirement_graph(
        root=str(tmp_path),
        ivy_files=["live.ivy"],
        resolver=None,
        include_paths=[],
        exclude_dirs=frozenset(),
        workspace_context=ctx,
    )

    assert graph is not None
    basenames = {os.path.basename(r.file) for r in graph.requirements.values()}
    assert basenames == {"live.ivy"}, "the cached partial must not be served"


def _merge(tmp_path, indexes):
    from ivy_lsp.mcp.model_builder import merge_stored_requirement_graphs

    return merge_stored_requirement_graphs(indexes, str(tmp_path), lambda: True)


def _write_unloaded_protocol(tmp_path, name, manifest=None):
    """A protocol with one source whose stored index no load took."""
    proto_dir = tmp_path / "protocol-testing" / name
    (proto_dir / "deep").mkdir(parents=True)
    (proto_dir / "deep" / f"{name}.ivy").write_text(LIVE_SOURCE)
    if manifest is not None:
        (proto_dir / ".ivy-index").mkdir()
        (proto_dir / ".ivy-index" / "manifest.json").write_text(manifest)
    return proto_dir


@pytest.mark.parametrize(
    ("manifest", "reason"),
    [
        (None, "no stored index"),
        (f'{{"version": {INDEX_FORMAT_VERSION - 1}}}', "stored index not loaded"),
    ],
    ids=["never-built", "refused"],
)
def test_a_protocol_with_no_loaded_index_is_skipped_by_name(tmp_path, manifest, reason):
    """The merge never hears of it from the loaded indexes, so it looks itself."""
    _, one = _protocol(tmp_path, "one", "one.ivy")
    _write_unloaded_protocol(tmp_path, "two", manifest)

    merge = _merge(tmp_path, {"one": one})

    assert merge.graph is None
    assert merge.used == ["one"]
    assert merge.skipped == [
        f'two({reason}; build it with ivy_index(protocol="two"), '
        "or `ivy_lsp index <protocol dir>` in a shell)",
    ]


def test_a_folder_without_sources_is_no_protocol_that_is_missing(tmp_path):
    _, one = _protocol(tmp_path, "one", "one.ivy")
    empty = tmp_path / "protocol-testing" / "empty"
    (empty / ".git").mkdir(parents=True)
    (empty / ".git" / "hidden.ivy").write_text(LIVE_SOURCE)
    (empty / "README.md").write_text("nothing here yet\n")

    merge = _merge(tmp_path, {"one": one})

    assert merge.skipped == []
    assert merge.graph is not None


def test_a_folder_the_tool_cannot_name_is_built_in_a_shell(tmp_path):
    _, one = _protocol(tmp_path, "one", "one.ivy")
    _write_unloaded_protocol(tmp_path, "one.bak")

    merge = _merge(tmp_path, {"one": one})

    assert merge.skipped == [
        "one.bak(no stored index; build it with "
        "`ivy_lsp index <protocol dir>` in a shell)",
    ]


@pytest.mark.parametrize(
    "excluded",
    ["protocol-testing/old", "protocol-testing/old/deep/", None],
    ids=["excluded-whole", "in-an-excluded-folder", "in-a-folder-never-searched"],
)
def test_a_protocol_no_build_finds_a_file_of_is_not_missing(tmp_path, excluded):
    """No call could ever build its index, so it cannot hold the merge back."""
    _, one = _protocol(tmp_path, "one", "one.ivy")
    old = _write_unloaded_protocol(tmp_path, "old")
    _write_unloaded_protocol(tmp_path, "older")
    if excluded is None:
        (old / "deep").rename(old / "build")
    marker = {"version": 3, "exclude_paths": [excluded] if excluded else []}
    (tmp_path / ".ivyworkspace").write_text(json.dumps(marker))

    merge = _merge(tmp_path, {"one": one})

    assert merge.skipped_protocols == ("older",)


def test_a_second_name_of_a_protocols_folder_is_not_missing(tmp_path):
    """It is no protocol, whether the folder's own name is loaded or missing."""
    folder, index = _protocol(tmp_path, "one", "one.ivy")
    (folder / "one.ivy").write_text(LIVE_SOURCE)
    (folder.parent / "alias").symlink_to(folder, target_is_directory=True)
    _write_unloaded_protocol(tmp_path, "two")
    (folder.parent / "again").symlink_to(folder.parent / "two")

    merge = _merge(tmp_path, {"one": index})

    assert merge.used == ["one"]
    assert merge.skipped_protocols == ("two",)


@pytest.mark.parametrize("gone", ["one", "two"])
def test_a_folder_that_goes_after_the_listing_ends_no_merge(
    tmp_path, monkeypatch, gone
):
    from ivy_lsp.core.workspace import context

    _, one = _protocol(tmp_path, "one", "one.ivy")
    _write_unloaded_protocol(tmp_path, "two")
    _write_unloaded_protocol(tmp_path, "zed")
    listed = context.protocol_directories

    def then_one_goes(root):
        folders = listed(root)
        if not (tmp_path / "elsewhere").exists():
            (tmp_path / "protocol-testing" / gone).rename(tmp_path / "elsewhere")
        return folders

    monkeypatch.setattr(context, "protocol_directories", then_one_goes)

    merge = _merge(tmp_path, {"one": one})

    assert merge.used == ["one"]
    assert merge.skipped_protocols == tuple(sorted({"two", "zed"} - {gone}))


def test_a_link_in_another_letter_case_is_a_name_of_the_same_folder(tmp_path):
    """On a disk that tells letter case apart it leads nowhere, and is no name."""
    folder, index = _protocol(tmp_path, "one", "one.ivy")
    (folder / "one.ivy").write_text(LIVE_SOURCE)
    (folder.parent / "alias").symlink_to("ONE", target_is_directory=True)

    assert _merge(tmp_path, {"one": index}).skipped_protocols == ()


@pytest.mark.parametrize(
    ("marker", "faulty_field"),
    [
        ({"version": 3, "exclude_paths": 7}, False),
        ({"version": 3, "workspace_layers": [{"include_paths": ["x"]}]}, True),
        ({"version": "3"}, True),
    ],
    ids=["exclusions-no-list", "layer-without-id", "version-as-text"],
)
@pytest.mark.parametrize("marked_root", [True, False], ids=["own-only", "detected"])
def test_a_protocol_with_a_faulty_marker_is_skipped_by_name(
    tmp_path, caplog, marker, faulty_field, marked_root
):
    """The merge answers, and names the protocol; each warning names the marker.

    With no marker at the root, the detection of the workspace reads the
    protocol's own marker, and looks past the last two. A build fails on them, and
    names the marker itself. The first excludes nothing and stops neither.
    """
    _, one = _protocol(tmp_path, "one", "one.ivy")
    faulty = _write_unloaded_protocol(tmp_path, "two") / ".ivyworkspace"
    faulty.write_text(json.dumps(marker))
    if marked_root:
        (tmp_path / ".ivyworkspace").write_text('{"version": 3}')

    merge = _merge(tmp_path, {"one": one})

    assert merge.graph is None
    [entry] = merge.skipped
    assert entry.startswith('two(no stored index; build it with ivy_index(protocol="')
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert all(str(faulty) in warning for warning in warnings)
    of_the_folders = [w for w in warnings if "excludes no folder" in w]
    of_the_detection = [w for w in warnings if w.startswith("Looking past the marker")]
    assert len(of_the_folders) == ("workspace_layers" not in marker)
    assert len(of_the_detection) == (faulty_field and not marked_root)
    assert len(warnings) == len(of_the_folders) + len(of_the_detection)


def test_a_root_whose_own_marker_is_faulty_names_the_protocol_all_the_same(
    tmp_path, caplog
):
    """The root stays the workspace, so a build of the protocol helps as elsewhere."""
    _, one = _protocol(tmp_path, "one", "one.ivy")
    _write_unloaded_protocol(tmp_path, "two")
    (tmp_path / ".ivyworkspace").write_text('{"version": "3"}')

    merge = _merge(tmp_path, {"one": one})

    [entry] = merge.skipped
    assert entry.startswith('two(no stored index; build it with ivy_index(protocol="')
    [told] = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert told.startswith(f"The marker {tmp_path / '.ivyworkspace'} is faulty: ")


def test_a_detection_that_fails_names_the_protocol_all_the_same(
    tmp_path, caplog, monkeypatch
):
    """No workspace is detected then, so nothing says what a build would find."""
    _, one = _protocol(tmp_path, "one", "one.ivy")
    _write_unloaded_protocol(tmp_path, "two")

    def fails(*_args, **_kwargs):
        raise OSError("the disk is gone")

    monkeypatch.setattr("ivy_lsp.core.workspace.detection.detect_ivy_workspace", fails)
    merge = _merge(tmp_path, {"one": one})

    assert merge.skipped_protocols == ("two",)
    assert f"Cannot detect the workspace at {tmp_path}" in caplog.text


@pytest.mark.parametrize(
    ("closed", "mode"),
    [("two", 0), ("two/deep", 0), ("two", 0o600)],
    ids=["whole", "its-folder", "not-to-be-entered"],
)
@pytest.mark.parametrize("excluded", [False, True])
def test_a_protocol_whose_folder_is_closed_keeps_the_others_graph(
    tmp_path, caplog, closed, mode, excluded
):
    """No other reading could open the folder either; an excluded one is not read.

    A folder that can be listed and not entered is named, not the one below it.
    """
    _, one = _protocol(tmp_path, "one", "one.ivy")
    _write_unloaded_protocol(tmp_path, "two")
    if excluded:
        marker = {"version": 3, "exclude_paths": ["protocol-testing/two"]}
        (tmp_path / ".ivyworkspace").write_text(json.dumps(marker))
    folder = tmp_path / "protocol-testing" / closed
    folder.chmod(mode)
    try:
        merge = _merge(tmp_path, {"one": one})
    finally:
        folder.chmod(0o755)

    named = () if excluded else ("two",)
    assert merge.skipped_protocols == merge.graph.skipped_protocols == named
    assert merge.graph.built_from == "stored_indexes"
    advice = f"{folder} cannot be read or entered. Change its permissions."
    assert merge.skipped == [f"two({advice})" for _ in named]
    told = [r.getMessage() for r in caplog.records if advice in r.getMessage()]
    assert told == [
        f"Protocol two is absent from the requirement graph: {advice}" for _ in named
    ]


def _failing(monkeypatch, folder, number):
    """Make a listing of *folder* end with the system's error of that *number*."""
    scandir = os.scandir

    def listing(path):
        if str(path) == str(folder):
            raise OSError(number, os.strerror(number), str(path))
        return scandir(path)

    monkeypatch.setattr(os, "scandir", listing)


def test_a_folder_that_fails_for_another_reason_is_named_with_that_reason(
    tmp_path, monkeypatch
):
    """Other permissions would not help there, so none are advised."""
    _, one = _protocol(tmp_path, "one", "one.ivy")
    _write_unloaded_protocol(tmp_path, "two")
    folder = tmp_path / "protocol-testing/two"
    _failing(monkeypatch, folder, errno.EIO)

    merge = _merge(tmp_path, {"one": one})

    assert merge.skipped == [f"two({folder} cannot be read: {os.strerror(errno.EIO)})"]


def test_a_folder_that_is_gone_since_it_was_listed_is_no_error(tmp_path, monkeypatch):
    """The rest of the protocol says whether it has sources: here it has none."""
    _, one = _protocol(tmp_path, "one", "one.ivy")
    (tmp_path / "protocol-testing/two/part").mkdir(parents=True)
    _failing(monkeypatch, tmp_path / "protocol-testing/two/part", errno.ENOENT)

    merge = _merge(tmp_path, {"one": one})

    assert merge.skipped == []
    assert merge.graph is not None


def test_a_closed_folder_beside_a_missing_index_is_named_too(tmp_path):
    """The missing index still sends the build to the sources."""
    _, one = _protocol(tmp_path, "one", "one.ivy")
    _write_unloaded_protocol(tmp_path, "two").chmod(0)
    _write_unloaded_protocol(tmp_path, "zed")
    try:
        merge = _merge(tmp_path, {"one": one})
    finally:
        (tmp_path / "protocol-testing/two").chmod(0o755)

    assert merge.graph is None
    assert merge.skipped_protocols == ("two", "zed")


@pytest.mark.parametrize("name", ["two", "two (1)"])
@pytest.mark.parametrize("loaded", [True, False], ids=["beside-one", "alone"])
@pytest.mark.parametrize("refused", [True, False], ids=["refused", "never-built"])
def test_the_light_build_names_the_protocol_with_no_index_to_take(
    tmp_path, monkeypatch, caplog, loaded, name, refused
):
    """It is served from its source, beside a loaded index or with none loaded."""
    from ivy_lsp.mcp import model_builder

    monkeypatch.setattr(model_builder, "tier1_available", lambda: True)
    indexes = {}
    if loaded:
        _, indexes["one"] = _protocol(tmp_path, "one", "one.ivy")
    _write_unloaded_protocol(tmp_path, name, '{"version": 1}' if refused else None)
    ctx = SimpleNamespace(
        has_index=lambda: bool(indexes),
        protocol_indexes=indexes,
        index_refusals={name: "its format version is 1"} if refused else {},
    )
    caplog.set_level("INFO")

    graph = model_builder.build_requirement_graph(
        root=str(tmp_path),
        ivy_files=[f"protocol-testing/{name}/deep/{name}.ivy"],
        resolver=None,
        include_paths=[],
        exclude_dirs=frozenset(),
        workspace_context=ctx,
    )

    assert graph.built_from == model_builder.LIGHT_BUILD
    assert graph.skipped_protocols == (name,)
    reason = "stored index not loaded" if refused else "no stored index"
    assert f"(skipped: {name}({reason}; build it with " in caplog.text
    assert {os.path.basename(r.file) for r in graph.requirements.values()} == {
        f"{name}.ivy"
    }
