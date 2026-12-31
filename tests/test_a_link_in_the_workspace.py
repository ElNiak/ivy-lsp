"""A workspace that holds a link answers as the same workspace without one.

A protocol's folder, or one ``.ivy`` file, may be a link. The index knows each file
by its real path, whichever process read it and whether it was read live or from a
stored index. What is counted or listed by protocol goes by a file's place in the
workspace, below the link.
"""

from __future__ import annotations

import itertools
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from ivy_lsp.core.analysis.requirement_graph import RequirementGraph
from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
from ivy_lsp.core.parsing.fallback_parser import FallbackOnlyParser
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.rfc_annotations import find_manifests
from ivy_lsp.core.workspace.detection import WorkspaceLayer, detect_ivy_workspace
from ivy_lsp.infra.utils.ivy_output import find_ivy_files
from ivy_lsp.infra.utils.linked_folders import (
    linked_folder_of,
    linked_protocol_folders,
    place_in_workspace,
)
from ivy_lsp.lsp.client_address import client_path
from ivy_lsp.lsp.diagnostics.compute import compute_diagnostics
from ivy_lsp.lsp.offline_index_loader import populate_from_offline_index
from ivy_lsp.lsp.workspace_symbols import compute_workspace_symbols
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.model_builder import build_mcp_model, merge_stored_requirement_graphs
from ivy_lsp.mcp.server import McpServerState, create_mcp_app
from ivy_lsp.mcp.tools._helpers import files_honouring_exclude_paths
from tests.helpers.bgp_section_tree import BGP
from tests.helpers.mcp_helpers import get_mcp_app
from tests.helpers.reply import app_payload
from tests.helpers.rfc_section_call import (
    app_and_context,
    section_result,
    set_workspace,
    stored_section_graph,
)
from tests.helpers.two_protocols import (
    STDLIB,
    TWO_PROTOCOL_FILES,
    build_indexes,
    loaded_context,
    server_resolver,
    use_stdlib,
    write_ivy_files,
)

pytestmark = pytest.mark.unit

_PROTOCOLS = "protocol-testing"
_TEST = f"{_PROTOCOLS}/p/p_tests/p_cross_test.ivy"
# Without P's file of a name that Q has too: without layers a server lists one file of
# a name, the first by its real path.
_FILES = {
    **{
        path: text
        for path, text in TWO_PROTOCOL_FILES.items()
        if "p_stack/c" not in path
    },
    f"{_PROTOCOLS}/p/p_stack/p_rule.ivy": (
        "relation r(X:p_type)\naction p_act = {\n    require r(0);  # [rfc1:1]\n}\n"
    ),
}
_MANIFEST = "rfc: RFC1\nrequirements:\n  'rfc1:%s': {text: A MUST., level: MUST}\n"

#: The protocol whose folder is a link, and where the link leads from the root.
_LINKS = [
    *(("p", "specs/p_src"), ("p", "../specs/p_src")),
    *(("q", "specs/a/q_src"), ("q", "../specs/a/q_src")),
]
#: The folder of every protocol, ``protocol-testing/`` itself, as the link.
_EVERY_PROTOCOL = [("", "specs/pt"), ("", "../else/pt")]
_LINKED = pytest.mark.parametrize("protocol, target", _LINKS)


def _workspace(root: Path) -> Path:
    write_ivy_files(root, _FILES)
    (root / _PROTOCOLS / "p/p_requirements.yaml").write_text(_MANIFEST % 1)
    (root / _PROTOCOLS / "q/q_requirements.yaml").write_text(_MANIFEST % 2)
    return root


def _link_folder(root: Path, protocol: str, target: str) -> Path:
    """Move a protocol's folder to *target* and leave a link; return where it is."""
    folder = root / _PROTOCOLS / protocol  # "" for the folder of every protocol
    real = Path(os.path.normpath(root / target))
    real.parent.mkdir(parents=True, exist_ok=True)
    folder.rename(real)
    folder.symlink_to(real)
    return real


@pytest.fixture
def plain(tmp_path, monkeypatch) -> Path:
    """The workspace without a link."""
    root = _workspace(tmp_path.resolve() / "plain/ws")
    use_stdlib(monkeypatch, root / STDLIB)
    return root


@pytest.fixture
def linked(tmp_path, monkeypatch, protocol, target) -> Path:
    """The same workspace, with one protocol's folder a link."""
    root = _workspace(tmp_path.resolve() / "linked/ws")
    use_stdlib(monkeypatch, root / STDLIB)
    _link_folder(root, protocol, target)
    return root


def _resolver(root: Path, layered: bool, *folders: str) -> IncludeResolver:
    """Read *folders*, those of the two protocols by default, when not by layers."""
    if layered:
        return server_resolver(root)
    resolver = IncludeResolver(
        str(root),
        ivy_include_path=str(root / STDLIB),
        exclude_paths=["ivy"],
        include_paths=list(folders) or [f"{_PROTOCOLS}/p", f"{_PROTOCOLS}/q"],
    )
    resolver.create_staging_directory()
    return resolver


def _indexer(root: Path, layered: bool = True) -> WorkspaceIndexer:
    return WorkspaceIndexer(str(root), FallbackOnlyParser(), _resolver(root, layered))


def _live(root: Path, layered: bool = True) -> WorkspaceIndexer:
    indexer = _indexer(root, layered)
    indexer.index_workspace()
    return indexer


def _started_from_the_stored_indexes(root: Path) -> tuple[WorkspaceIndexer, object]:
    """A server's indexer and model, read from the workspace's stored indexes."""
    context = loaded_context(root)
    indexer = _indexer(root)
    graph = merge_stored_requirement_graphs(
        context.protocol_indexes, str(root), lambda: False
    ).graph
    model = populate_from_offline_index(
        context, indexer, requirement_graph=graph or ScopedRequirementModel(str(root))
    )
    return indexer, model


def _places(indexer: WorkspaceIndexer, *names: str) -> dict[str, list[str]]:
    return {
        name: [found.filepath for found in indexer.lookup_symbol(name)]
        for name in names
    }


_SYMBOLS = ("q_lib_type", "q_common", "p_type", "p_act")


@_LINKED
def test_a_stored_start_names_each_file_as_a_live_one_does(linked):
    """An include into another protocol too, wherever that protocol's link leads."""
    build_indexes(linked, "q", "p")
    live = _live(linked)
    test = os.path.realpath(linked / _TEST)
    included = live.include_graph.get_transitive_includes(test)
    assert {os.path.basename(path) for path in included} == {
        *("q_lib.ivy", "q_dep.ivy", "common.ivy", "p_types.ivy", "std_lib.ivy")
    }

    started, model = _started_from_the_stored_indexes(linked)

    assert _places(started, *_SYMBOLS) == _places(live, *_SYMBOLS)
    assert started.include_graph.get_transitive_includes(test) == included
    assert {os.path.realpath(path) for path in model.files} == set(model.files)
    # The manifest vouches for each file whose rows the model holds.
    assert set(model.row_texts()) == set(model.files)
    process = build_mcp_model(
        loaded_context(linked), str(linked), (), None, lambda _root: []
    )
    assert process.files == model.files


@pytest.mark.parametrize("protocol, target", [*_LINKS, *_EVERY_PROTOCOL])
def test_a_stored_index_names_a_protocol_by_its_place(linked, protocol, caplog):
    """In the graph's ids and in the files it vouches for, and leaves none out."""
    build_indexes(linked, "q", "p")
    indexes = loaded_context(linked).protocol_indexes

    ids = {
        name: set(index.requirement_graph.actions) for name, index in indexes.items()
    }
    assert ids == {"q": {"q/q_send"}, "p": {"p/p_act"}}
    assert set(indexes["p"].requirement_graph.state_vars) == {"p/r"}
    folder = os.path.realpath(linked / _PROTOCOLS / "p")
    foreign = indexes["p"].manifest["foreign_files"]
    # From P's own real folder, so the way to Q is longer when P alone is a link.
    q = (
        os.path.relpath(linked / _PROTOCOLS / "q", folder)
        if protocol == "p"
        else "../q"
    )
    assert {path for path in foreign if "/q/" in path} == {
        f"{q}/{name}.ivy" for name in ("q_lib", "q_dep", "common")
    }
    assert {os.path.realpath(os.path.join(folder, path)) for path in foreign} == {
        os.path.realpath(linked / path)
        for path in _FILES
        if path.startswith((f"{_PROTOCOLS}/q", STDLIB))
    }
    assert "outside the workspace root" not in caplog.text


@pytest.mark.parametrize("target", ["specs/a/p_src", "../../p_src"])
def test_the_first_build_after_a_folder_became_a_link_is_fresh(plain, target):
    """The library lies elsewhere from the real folder; the link's place keeps it."""
    build_indexes(plain, "p")
    _link_folder(plain, "p", target)

    build_indexes(plain, "p")

    index = loaded_context(plain).protocol_indexes["p"]
    library = [name for name in index.manifest["foreign_files"] if "1.7" in name]
    real = os.path.realpath(plain / _PROTOCOLS / "p")
    assert library and all(os.path.isfile(os.path.join(real, n)) for n in library)
    assert index.staleness.status == "fresh"


def test_a_link_to_the_library_gives_its_files_no_second_name(plain):
    """The manifest would count one changed library file twice."""
    (plain / _PROTOCOLS / "lib").symlink_to(plain / os.path.dirname(STDLIB))
    build_indexes(plain, "p")

    manifest = loaded_context(plain).protocol_indexes["p"].manifest

    library = {path for path in manifest["foreign_files"] if "/q/" not in path}
    assert library == {f"../../{path}" for path in _FILES if path.startswith(STDLIB)}


@_LINKED
def test_a_symbol_that_a_save_removes_goes_after_a_stored_start(linked, protocol):
    build_indexes(linked, "q", "p")
    indexer, _model = _started_from_the_stored_indexes(linked)
    file, old = {
        "p": ("p_stack/p_types.ivy", "p_type"),
        "q": ("q_lib.ivy", "q_lib_type"),
    }[protocol]
    path = os.path.realpath(linked / _PROTOCOLS / protocol / file)
    Path(path).write_text("#lang ivy1.7\ntype another\n")

    indexer.reindex_file_with_dependents(path, indexer.next_reindex_generation(path))

    assert _places(indexer, old, "another") == {old: [], "another": [path]}


@_LINKED
def test_a_stored_start_puts_the_real_files_on_record_as_analysed(linked):
    """A file whose text gives the model no row too, such as one of includes alone."""
    build_indexes(linked, "q", "p")
    marked: list[set[str]] = []
    populate_from_offline_index(
        loaded_context(linked),
        _indexer(linked),
        SimpleNamespace(mark_files_analyzed=marked.append),
        requirement_graph=ScopedRequirementModel(str(linked)),
    )

    assert marked == [
        {os.path.realpath(linked / path) for path in _FILES if STDLIB not in path}
    ]


def test_a_file_that_is_a_link_is_one_file_after_a_stored_start(plain):
    """Whether its real path is another protocol's, its own, or outside every one."""
    links = {
        f"{_PROTOCOLS}/p/to_q.ivy": f"{_PROTOCOLS}/q/q_lib.ivy",
        f"{_PROTOCOLS}/p/to_own.ivy": f"{_PROTOCOLS}/p/p_stack/p_types.ivy",
        f"{_PROTOCOLS}/p/to_far.ivy": "../far/far_away.ivy",
    }
    write_ivy_files(plain, {"../far/far_away.ivy": "type far_type\n"})
    for link, target in links.items():
        (plain / link).symlink_to(os.path.normpath(plain / target))
    build_indexes(plain, "q", "p")

    started, model = _started_from_the_stored_indexes(plain)

    live = _live(plain)
    names = ("q_lib_type", "p_type", "far_type")
    assert _places(started, *names) == _places(live, *names)
    assert all(len(places) == 1 for places in _places(live, *names).values())
    assert not {str(plain / link) for link in links} & set(model.files)


@_LINKED
def test_the_mcp_process_builds_a_model_of_the_real_files(linked):
    """With no stored index, the process's own walk names a file by its place."""
    walk = McpServerState(root=str(linked), exclude_dirs=["ivy"]).find_ivy_files
    model = build_mcp_model(
        None,
        str(linked),
        (),
        None,
        lambda root: walk(root, [f"{_PROTOCOLS}/p", f"{_PROTOCOLS}/q"]),
    )

    assert str((linked / _PROTOCOLS / "p/p_stack/p_rule.ivy").resolve()) in model.files
    assert {os.path.realpath(path) for path in model.files} == set(model.files)


def test_the_mcp_process_names_a_file_outside_every_protocol_by_its_real_path(plain):
    write_ivy_files(plain, {"far/away.ivy": "type far\n", "loose.ivy": "type loose\n"})
    (plain / "near.ivy").symlink_to(plain / "far/away.ivy")

    model = build_mcp_model(
        None, str(plain), (), None, lambda _root: ["loose.ivy", "near.ivy"]
    )

    assert model.files == {str(plain / "loose.ivy"), str(plain / "far/away.ivy")}


def _language_server(root: Path, layered: bool) -> ToolContext:
    return ToolContext.from_lsp_server(
        SimpleNamespace(
            indexer=_live(root, layered),
            semantic_model=SemanticModel(),
            workspace_context=loaded_context(root),
            initializing=False,
        )
    )


def _mcp_process(root: Path, layered: bool) -> ToolContext:
    state = McpServerState(
        root=str(root),
        resolver=_resolver(root, layered),
        include_paths=[f"{_PROTOCOLS}/p", f"{_PROTOCOLS}/q"],
        exclude_dirs=["ivy"],
    )
    state.workspace_context = loaded_context(root)
    return state.build_tool_context()


async def _answers(ctx: ToolContext, by_path_too: bool = True) -> dict[str, object]:
    """What the tools that ask for a protocol's files say of this workspace."""

    async def call(tool: str, **arguments) -> dict:
        return app_payload(await create_mcp_app(ctx).call_tool(tool, arguments))

    health = await call("ivy_status", mode="health")
    listed = await call("ivy_workspace", action="list")
    gate = await call("ivy_quality", mode="gate", protocol="p")
    summary = await call("ivy_visualize", mode="summary", protocol="p")
    manifests = await call("ivy_manifest", mode="info")
    whole = await call("ivy_coverage", mode="stats")
    found = await call("ivy_search", q="r(0)")
    by_path: dict[str, object] = {}
    if by_path_too:
        includes = await call("ivy_analysis", mode="includes", relative_path=_TEST)
        own = await call("ivy_coverage", mode="stats", protocol="p")
        by_path = {
            "includes": [includes["includes"], includes["transitive_includes"]],
            "own": [own[key] for key in ("total", "covered", "scope_reading")],
        }
    return {
        **by_path,
        "workspace files": health["workspace_files"],
        "each protocol's": {n: p["files"] for n, p in listed["protocols"].items()},
        "gate": [gate.get(key) for key in ("checks", "message")],
        "actions": [row["actionName"] for row in summary["rows"]],
        "requirements": summary["totals"]["rfcTagsTotal"],
        "manifests": [entry["path"] for entry in manifests["manifests"]],
        "without one": manifests["protocols_without_manifests"],
        "total": whole["total"],
        "found": [(hit["file"], hit["protocol"]) for hit in found["results"]],
    }


@pytest.mark.parametrize("server", [_language_server, _mcp_process])
@pytest.mark.parametrize("layered", [True, False], ids=["layers", "include paths"])
@pytest.mark.parametrize("protocol, target", [*_LINKS, *_EVERY_PROTOCOL])
async def test_the_tools_answer_as_without_the_link(
    linked, plain, server, layered, target
):
    for root in (linked, plain):
        build_indexes(root, "q", "p")
    # A tool that is given a path refuses one that leads out of the workspace.
    inside = not target.startswith("..")

    expected = await _answers(server(plain, layered), inside)

    assert expected["each protocol's"] == {"p": 3, "q": 3}
    assert expected["actions"] == ["p_act"]
    assert (expected["requirements"], expected["total"]) == (1, 2)
    if inside:
        # A Language Server's model is still empty here.
        assert expected["own"][:2] == [1, 1 if server is _mcp_process else 0]
    assert await _answers(server(linked, layered), inside) == expected


@pytest.mark.parametrize("server", [_language_server, _mcp_process])
@pytest.mark.parametrize("layered", [True, False], ids=["layers", "include paths"])
@pytest.mark.parametrize(
    "protocol, target, counts",
    [
        ("p", "../specs/p_src", "a_first"),
        ("p", "specs/p_src", "a_first"),
        ("p", f"{_PROTOCOLS}/a_real", "a_real"),
        ("p", f"{_PROTOCOLS}/z_real", "z_real"),
        ("p", f"{_PROTOCOLS}/q/protocols/p", "q/protocols/p"),
    ],
)
async def test_a_folder_with_two_names_is_counted_once(
    linked, target, counts, layered, server
):
    """Its own name counts, else the first link's, though the layers name the other.

    A folder below another protocol's has its files there, and its link stays the
    name of a protocol, which then has none.
    """
    protocol = counts.split("/")[0]
    below_another = protocol == "q"
    if counts == "a_first":
        real = (linked / _PROTOCOLS / "p").resolve()
        (linked / _PROTOCOLS / "a_first").symlink_to(real)

    answers = await _answers(server(linked, layered), by_path_too=False)

    expected = {"p": 0, "q": 6} if below_another else {counts: 3, "q": 3}
    assert answers["each protocol's"] == expected
    assert answers["workspace files"] == 6
    assert answers["manifests"] == sorted(
        [
            f"{_PROTOCOLS}/{counts}/p_requirements.yaml",
            f"{_PROTOCOLS}/q/q_requirements.yaml",
        ]
    )
    assert answers["without one"] == (["p"] if below_another else [])
    if server is _language_server:  # the process's search reads a stored index
        rule = f"{_PROTOCOLS}/{counts}/p_stack/p_rule.ivy"
        assert answers["found"] == [(rule, protocol)]
    # No file is below the name that does not count.
    assert answers["gate"][0] is None and "p" in answers["gate"][1]


@pytest.mark.parametrize("server", [_language_server, _mcp_process])
@pytest.mark.parametrize("protocol, target", [("p", "specs/p_src")])
async def test_the_includes_of_a_file_are_found_by_each_of_its_names(
    linked, target, server
):
    """By where the protocol's link leads, a second link to it, and a file's link."""
    (linked / _PROTOCOLS / "z").symlink_to(linked / target)
    (linked / _PROTOCOLS / "q/named.ivy").symlink_to(linked / _TEST)
    app = create_mcp_app(server(linked, True))

    async def includes(path: str) -> dict:
        call = {"mode": "includes", "relative_path": path}
        return app_payload(await app.call_tool("ivy_analysis", call))

    in_folder = _TEST.removeprefix(f"{_PROTOCOLS}/p/")
    expected = await includes(_TEST)
    assert [row["module"] for row in expected["includes"]] == ["q_lib", "p_types"]
    assert "q_dep" in expected["transitive_includes"]
    for name in (
        f"{target}/{in_folder}",
        f"{_PROTOCOLS}/z/{in_folder}",
        f"{_PROTOCOLS}/q/named.ivy",
    ):
        found = await includes(name)
        assert found["file"] == name
        for key in ("includes", "included_by", "transitive_includes"):
            assert found[key] == expected[key], (name, key)
        assert "warnings" not in found


@pytest.mark.parametrize("server", [_language_server, _mcp_process])
@pytest.mark.parametrize("protocol, target", [("p", "specs/p_src")])
async def test_a_file_is_found_though_the_link_is_written_in_another_letter_case(
    linked, target, server
):
    """On a disk that tells letter case apart such a link leads nowhere."""
    other = "SPECS/P_src" if (linked / "SPECS/P_src").is_dir() else target
    link = linked / _PROTOCOLS / "p"
    link.unlink()
    link.symlink_to(linked / other)
    (linked / _PROTOCOLS / "z").symlink_to(linked / target)
    app = create_mcp_app(server(linked, True))

    async def includes(path: str) -> dict:
        call = {"mode": "includes", "relative_path": path}
        return app_payload(await app.call_tool("ivy_analysis", call))

    in_folder = _TEST.removeprefix(f"{_PROTOCOLS}/p/")
    names = [
        f"{folder}/{in_folder}"
        for folder in (f"{_PROTOCOLS}/P", f"{_PROTOCOLS}/z", target, "SPECS/p_src")
        if (linked / folder).is_dir()
    ]
    expected = await includes(_TEST)
    assert [row["module"] for row in expected["includes"]] == ["q_lib", "p_types"]
    for name in names:
        assert await includes(name) == {**expected, "file": name}

    (linked / _TEST).chmod(0)
    try:
        unread = [(await includes(name))["warnings"] for name in names]
    finally:
        (linked / _TEST).chmod(0o644)
    assert unread == [
        [f"The includes of {name} are not listed: it cannot be read."] for name in names
    ]


@pytest.mark.parametrize("protocol, target", [("p", "specs/p_src")])
async def test_the_include_lists_follow_a_link_no_more_often_for_more_files(
    linked, target, monkeypatch
):
    link, realpath = str(linked / _PROTOCOLS / "p"), os.path.realpath
    followed: list[str] = []

    def follow(path, **kwargs):
        followed.extend([path] if path == link else [])
        return realpath(path, **kwargs)

    monkeypatch.setattr(os.path, "realpath", follow)

    async def times(included: int) -> int:
        app = create_mcp_app(_mcp_process(linked, True))
        followed.clear()
        call = {"mode": "includes", "relative_path": _TEST}
        answer = app_payload(await app.call_tool("ivy_analysis", call))
        assert len(answer["includes"]) == included
        return len(followed)

    few = await times(2)
    assert few > 0
    files = {f"specs/p_src/p_more/m{n}.ivy": f"type m{n}_t\n" for n in range(20)}
    write_ivy_files(linked, files)
    more = "".join(f"include m{n}\n" for n in range(20))
    with open(linked / _TEST, "a") as test:
        test.write(more)

    assert await times(22) == few


@pytest.mark.parametrize("protocol, target", [*_LINKS, *_EVERY_PROTOCOL])
async def test_the_graph_views_hold_the_linked_files_without_a_stored_index(
    linked, plain
):
    """The MCP process then builds the requirement graph from the source itself."""

    async def rows(root: Path, protocol: str) -> dict[str, object]:
        app = create_mcp_app(_mcp_process(root, True))
        answers = {}
        for mode in ("summary", "dependencies", "state_machine", "requirements"):
            call = {"mode": mode, "protocol": protocol}
            answer = app_payload(await app.call_tool("ivy_visualize", call))
            answers[mode] = {
                key: len(value)
                for key, value in answer.items()
                if isinstance(value, list) and key != "warnings"
            }
        return answers

    for name in ("p", "q"):
        expected = await rows(plain, name)
        assert any(expected["summary"].values())
        assert await rows(linked, name) == expected


@pytest.mark.parametrize("protocol, target", [("p", "specs/p_src"), *_EVERY_PROTOCOL])
def test_a_symbol_search_is_kept_to_the_linked_protocol_of_the_document(linked):
    document = os.path.realpath(linked / _TEST)
    found = compute_workspace_symbols(_live(linked), "_type", document)

    assert [symbol.name for symbol in found] == ["p_type"]


@pytest.mark.parametrize("target", ["", *(target for _p, target in _EVERY_PROTOCOL)])
def test_a_symbol_search_from_a_file_of_no_protocol_stays_in_the_file(plain, target):
    """Whether or not the folder that holds the file is a link."""
    write_ivy_files(plain, {f"{_PROTOCOLS}/loose.ivy": "type loose_type\n"})
    if target:
        _link_folder(plain, "", target)
    document = os.path.realpath(plain / _PROTOCOLS / "loose.ivy")
    resolver = _resolver(plain, False, _PROTOCOLS)
    indexer = WorkspaceIndexer(str(plain), FallbackOnlyParser(), resolver)
    indexer.index_workspace()
    found = compute_workspace_symbols(indexer, "_type", document)

    assert [symbol.name for symbol in found] == ["loose_type"]


def test_only_a_declaration_of_the_same_protocol_is_shadowed(tmp_path, monkeypatch):
    """Two protocols whose folders are links are two protocols."""
    root = tmp_path.resolve() / "ws"
    declares = {
        f"{_PROTOCOLS}/p/more.ivy": "action p_act\naction q_send\n",
        f"{_PROTOCOLS}/q/more.ivy": "action p_act\naction q_send\n",
    }
    write_ivy_files(root, {**_FILES, **declares})
    use_stdlib(monkeypatch, root / STDLIB)
    for protocol in ("p", "q"):
        _link_folder(root, protocol, f"specs/{protocol}_src")
    build_indexes(root, "q", "p")
    indexer, model = _started_from_the_stored_indexes(root)

    def shadowed(name: str) -> list[str]:
        path = os.path.realpath(root / name)
        source = Path(path).read_text()
        made = compute_diagnostics(FallbackOnlyParser(), source, path, indexer, model)
        code = "ivy.include.shadowDeclaration"
        return [d.message.split(" (line")[0] for d in made if d.code == code]

    assert shadowed(f"{_PROTOCOLS}/p/more.ivy") == [
        "'p_act' shadows a declaration in 'p_rule.ivy'"
    ]
    assert shadowed(f"{_PROTOCOLS}/q/more.ivy") == [
        "'q_send' shadows a declaration in 'q_dep.ivy'"
    ]


# -- A file that is a link --------------------------------------------------


@pytest.mark.parametrize("layered", [True, False], ids=["layers", "include paths"])
@pytest.mark.parametrize("how", ["start", "refresh"])
def test_an_include_by_a_links_own_name_is_found_from_any_folder(plain, layered, how):
    write_ivy_files(plain, {"far/away.ivy": "type far\n", "far/std_lib.ivy": "\n"})
    write_ivy_files(plain, {f"{STDLIB}/std_too.ivy": "\n"})
    folder = plain / _PROTOCOLS / "p/p_stack"
    resolver = _resolver(plain, layered) if how == "refresh" else None
    (folder / "near.ivy").symlink_to(plain / "far/away.ivy")
    # A file's own name comes before a link's, and a link's before the library's.
    (folder / "sub").mkdir()
    (folder / "sub/p_types.ivy").symlink_to(plain / "far/away.ivy")
    (folder / "std_dep.ivy").symlink_to(plain / "far/away.ivy")
    (plain / _PROTOCOLS / "q/std_too.ivy").symlink_to(plain / "far/away.ivy")

    if resolver is None:
        resolver = _resolver(plain, layered)
    else:
        resolver.refresh_from_disk()

    def included(name: str) -> str:
        return os.path.relpath(resolver.resolve(name, str(plain / _TEST)), plain)

    # A link in Q's folder is included from P's, which is built on Q's.
    assert included("std_too") == "far/away.ivy"
    assert included("near") == included("std_dep") == "far/away.ivy"
    assert included("p_types") == f"{_PROTOCOLS}/p/p_stack/p_types.ivy"
    assert included("std_lib") == f"{STDLIB}/std_lib.ivy"
    assert os.path.realpath(os.path.join(resolver.staging_dir, "near.ivy")) == str(
        plain / "far/away.ivy"
    )
    # The first of the links gives the file its place, written from the root.
    assert dict(resolver.places_of_links) == {
        str(plain / "far/away.ivy"): f"{_PROTOCOLS}/p/p_stack/near.ivy"
    }


def test_a_links_name_is_not_included_from_a_layer_without_the_link(plain):
    """The file is Q's own, and the link to it has a library module's name."""
    protocols = plain / _PROTOCOLS
    (protocols / "p/std_dep.ivy").symlink_to(protocols / "q/q_dep.ivy")
    resolver = _resolver(plain, layered=True)

    def included(from_file: str) -> str:
        return os.path.relpath(
            resolver.resolve("std_dep", str(protocols / from_file)), plain
        )

    assert included("q/q_lib.ivy") == f"{STDLIB}/std_dep.ivy"
    assert included("p/p_tests/p_cross_test.ivy") == f"{_PROTOCOLS}/q/q_dep.ivy"


def test_a_links_name_is_included_in_a_layer_outside_the_workspace(plain):
    """A layer's folder may be written with leading ``..`` parts."""
    write_ivy_files(
        plain.parent, {"far/away.ivy": "type far\n", "ext/deep/d.ivy": "\n"}
    )
    (plain.parent / "ext/near.ivy").symlink_to(plain.parent / "far/away.ivy")
    layers = [WorkspaceLayer(id="ext", include_paths=["../ext"], priority=1)]
    resolver = server_resolver(plain, layers)

    found = resolver.resolve("near", str(plain.parent / "ext/deep/d.ivy"))

    assert found == str(plain.parent / "far/away.ivy")


@pytest.mark.parametrize("server", [_language_server, _mcp_process])
@pytest.mark.parametrize("layered", [True, False], ids=["layers", "include paths"])
async def test_a_linked_file_is_counted_at_its_place(plain, server, layered):
    """The walk reads it, though its real path lies in an excluded folder."""
    before = await _answers(server(plain, layered))
    (plain / _PROTOCOLS / "p/more.ivy").symlink_to(plain / STDLIB / "std_dep.ivy")
    (plain / _PROTOCOLS / "p/again.ivy").symlink_to(plain / _PROTOCOLS / "q/q_dep.ivy")

    after = await _answers(server(plain, layered))

    # A second name of a file that has its own place is counted by a walk of names,
    # not by the server that knows a file by its real path.
    second_name = 1 if server is _mcp_process else 0
    assert after["workspace files"] == before["workspace files"] + 1 + second_name
    counts = dict(before["each protocol's"])
    counts["p"] += 1 + second_name
    assert after["each protocol's"] == counts


def test_an_address_that_leads_to_another_file_is_not_given(plain, tmp_path):
    """A path that is itself a link is written as it is: it is not the file's own."""
    opened = tmp_path.resolve() / "link"
    opened.symlink_to(plain)
    server = SimpleNamespace(
        workspace_root=str(plain),
        workspace=SimpleNamespace(folders={}, root_path=str(opened)),
    )
    own = f"{_PROTOCOLS}/q/q_lib.ivy"
    alias = plain / _PROTOCOLS / "q/alias.ivy"
    alias.symlink_to(plain / own)

    assert client_path(server, str(plain / own)) == str(opened / own)
    assert client_path(server, str(alias)) == str(alias)


# -- A folder that is excluded below the link -------------------------------


class TestAFolderExcludedBelowTheLink:
    """No layer and no include path is given, so the walk starts at the root.

    It meets the protocol's files where the link leads, inside the workspace, and
    the marker names the excluded folder by its place below the link.
    """

    OLD = f"{_PROTOCOLS}/q/old"
    KEPT = [
        "loose.ivy",
        *(f"{_PROTOCOLS}/p/{name}.ivy" for name in ("p_act", "p_type")),
        *(f"{_PROTOCOLS}/q/{name}.ivy" for name in ("q_act", "q_type")),
    ]

    @staticmethod
    def _sets(relation: str, action: str) -> str:
        """Ivy text of an action that sets a relation which no requirement reads."""
        body = f"    require 0 = 0;\n    {relation}(0) := true\n"
        return f"relation {relation}(X:q_t)\naction {action} = {{\n{body}}}\n"

    @pytest.fixture(params=["q", ""], ids=["one protocol", "every protocol"])
    def root(self, tmp_path, request) -> Path:
        root = tmp_path.resolve() / "ws"
        write_ivy_files(
            root,
            {
                **{name: f"type {Path(name).stem}_t\n" for name in self.KEPT},
                f"{_PROTOCOLS}/q/q_act.ivy": self._sets("kept", "q_act"),
                f"{self.OLD}/q_old.ivy": self._sets("gone", "q_old"),
            },
        )
        marker = {"version": 3, "exclude_paths": [self.OLD]}
        (root / ".ivyworkspace").write_text(json.dumps(marker))
        _link_folder(root, request.param, f"specs/{request.param or 'all'}_src")
        return root

    def _sidecar(self, root: Path) -> ToolContext:
        """The tools of a Language Server that has no resolver yet."""
        server = SimpleNamespace(
            indexer=None,
            semantic_model=None,
            workspace_context=None,
            initializing=True,
        )
        ctx = ToolContext.from_lsp_server(server)
        ctx.root = str(root)
        return ctx

    def _server(self, root: Path) -> ToolContext:
        config = detect_ivy_workspace(str(root))
        assert (config.include_paths, config.workspace_layers) == ([], [])
        state = McpServerState(root=str(root), exclude_dirs=config.exclude_paths)
        return state.build_tool_context()

    @pytest.mark.parametrize("reader", ["_server", "_sidecar"])
    async def test_every_reader_lists_the_same_files(self, root, reader):
        ctx = getattr(self, reader)(root)

        assert ctx.find_ivy_files(ctx.root) == self.KEPT
        assert files_honouring_exclude_paths(ctx) == self.KEPT
        app = create_mcp_app(ctx)
        health = app_payload(await app.call_tool("ivy_status", {"mode": "health"}))
        assert health["workspace_files"] == len(self.KEPT)
        call = {"mode": "analyze", "protocol": "q"}
        found = app_payload(await app.call_tool("ivy_patterns", call))
        assert found["success"] is True, found

    def test_an_include_path_to_where_the_link_leads_changes_no_name(self, root):
        """Nor is a file that is met both ways listed twice."""
        paths = [_PROTOCOLS, "specs"]
        if (root / _PROTOCOLS / "q").is_symlink():
            paths.append(f"{_PROTOCOLS}/q")
        state = McpServerState(
            root=str(root), include_paths=paths, exclude_dirs=[self.OLD]
        )

        assert state.find_ivy_files(str(root)) == self.KEPT[1:]

    async def test_the_models_hold_no_file_of_it(self, root):
        app = get_mcp_app(str(root))

        async def call(tool: str, **arguments) -> dict:
            return app_payload(await app.call_tool(tool, arguments))

        found = await call("ivy_search", q="q_")
        assert [(hit["file"], hit["protocol"]) for hit in found["results"]] == [
            (f"{_PROTOCOLS}/q/q_act.ivy", "q")
        ]
        stats = await call("ivy_coverage", mode="stats")
        assert stats["scope_reading"]["files"] == len(self.KEPT)
        gaps = json.dumps(await call("ivy_coverage", mode="gaps"))
        assert "kept" in gaps and "gone" not in gaps

    def test_a_finder_that_names_files_where_they_lie_is_held_to_it(self, root):
        walked = find_ivy_files(str(root))
        assert len(walked) == len(self.KEPT) + 1
        assert not any("/q/old/" in f and f.startswith(_PROTOCOLS) for f in walked)
        ctx = SimpleNamespace(
            root=str(root),
            find_ivy_files=lambda _root: walked,
            get_exclude_paths=lambda: (self.OLD,),
        )

        assert sorted(files_honouring_exclude_paths(ctx)) == self.KEPT


# -- The place itself -------------------------------------------------------


class TestThePlaceOfAPath:
    """Which name a file below a linked protocol folder has in the workspace."""

    @pytest.fixture
    def root(self, tmp_path) -> Path:
        root = tmp_path.resolve() / "ws"
        for folder in ("ws/protocol-testing/own", "far/a/inner", "far/build"):
            (tmp_path.resolve() / folder).mkdir(parents=True)
        return root

    def _link(self, root: Path, name: str, target: str) -> None:
        (root / _PROTOCOLS / name).symlink_to(os.path.normpath(root / target))

    def _place(self, root: Path, path: str) -> str:
        return place_in_workspace(os.path.normpath(root / path), str(root))

    def test_it_is_below_the_link(self, root):
        self._link(root, "p", "../far/a")

        assert self._place(root, "../far/a/x/f.ivy") == "protocol-testing/p/x/f.ivy"
        assert self._place(root, "../far/a") == "protocol-testing/p"
        assert self._place(root, "../far/ab/f.ivy") == "../far/ab/f.ivy"
        assert self._place(root, "protocol-testing/p/f.ivy") == (
            "protocol-testing/p/f.ivy"
        )

    def test_the_inner_folder_and_the_first_name_come_first(self, root):
        self._link(root, "a_outer", "../far/a")
        self._link(root, "z_inner", "../far/a/inner")
        self._link(root, "z_same", "../far/a/inner")

        assert self._place(root, "../far/a/inner/f.ivy") == (
            "protocol-testing/z_inner/f.ivy"
        )
        assert self._place(root, "../far/a/f.ivy") == "protocol-testing/a_outer/f.ivy"

    def test_a_file_keeps_its_own_place(self, root):
        """Also when a second name, or a link above it, would give it another."""
        self._link(root, "alias", "protocol-testing/own")
        self._link(root, "above", ".")
        self._link(root, "build", "../far/build")

        assert linked_protocol_folders(str(root)) == ()
        assert self._place(root, "protocol-testing/own/f.ivy") == (
            "protocol-testing/own/f.ivy"
        )

    def test_a_link_that_is_added_or_taken_away_is_seen(self, root):
        assert linked_protocol_folders(str(root)) == ()
        self._link(root, "p", "../far/a")
        os.utime(root / _PROTOCOLS, (1, 1))  # A clock may be too coarse to move it.
        assert linked_protocol_folders(str(root)) == (
            (str(root.parent / "far/a"), "protocol-testing/p"),
        )
        (root / _PROTOCOLS / "p").unlink()
        os.utime(root / _PROTOCOLS, (2, 2))
        assert linked_protocol_folders(str(root)) == ()

    def test_two_changes_of_links_at_one_time_are_both_seen(self, root, monkeypatch):
        """A coarse file clock gives both the same time."""
        self._link(root, "p", "../far/a")
        now = (root / _PROTOCOLS).stat().st_mtime_ns
        monkeypatch.setattr(time, "time_ns", lambda: now + 1_000_000_000)
        assert len(linked_protocol_folders(str(root))) == 1

        self._link(root, "z", "../far/a/inner")
        os.utime(root / _PROTOCOLS, ns=(now, now))

        assert len(linked_protocol_folders(str(root))) == 2

    def test_another_folder_of_the_same_time_is_read_afresh(self, root):
        """A copy that keeps its times is as old as the folder it was made from."""
        _link_folder(root, "", "../else/pt")
        far, copy = root.parent / "far/a", root.parent / "else/copy"
        copy.mkdir()
        (copy / "p").symlink_to(far)
        for folder in (root / _PROTOCOLS, copy):
            os.utime(folder, (1, 1))
        assert str(far) not in dict(linked_protocol_folders(str(root)))

        (root / _PROTOCOLS).unlink()
        (root / _PROTOCOLS).symlink_to(copy)

        assert linked_protocol_folders(str(root)) == (
            (str(far), "protocol-testing/p"),
            (str(copy), "protocol-testing"),
        )

    @pytest.mark.parametrize("target", ["else/pt", "../else/pt"])
    def test_the_folder_of_every_protocol_can_be_a_link(self, root, target):
        """A protocol's own link in it comes first."""
        self._link(root, "p", "../far/a")
        real = _link_folder(root, "", target)
        far = root.parent / "far/a"

        assert linked_protocol_folders(str(root)) == (
            (str(far), "protocol-testing/p"),
            (str(real), "protocol-testing"),
        )
        assert self._place(root, f"{target}/own/f.ivy") == "protocol-testing/own/f.ivy"
        assert self._place(root, f"{target}/f.ivy") == "protocol-testing/f.ivy"
        assert self._place(root, target) == "protocol-testing"
        assert self._place(root, "../far/a/f.ivy") == "protocol-testing/p/f.ivy"
        # The folder that holds a file is its protocol's, not every protocol's.
        assert linked_folder_of(str(real / "own/x/f.ivy"), str(root)) == (
            str(real / "own"),
            "protocol-testing/own",
        )

    def test_a_link_to_a_folder_above_the_workspace_places_no_file(self, root):
        (root / _PROTOCOLS / "own").rmdir()
        (root / _PROTOCOLS).rmdir()
        (root / _PROTOCOLS).symlink_to(root.parent)

        assert self._place(root, "own/f.ivy") == "own/f.ivy"

    def test_a_link_to_the_workspace_gives_no_other_place(self, root):
        """The root may be named by a link; its folder of protocols is none."""
        named = root.parent / "named"
        named.symlink_to(root)

        assert linked_protocol_folders(str(named)) == ()

    @pytest.mark.parametrize("protocol", [None, "a_outer", "z_inner"])
    def test_a_manifest_is_found_at_its_place_alone(self, root, protocol):
        """One link leads into the folder of the other."""
        far = root.parent / "far/a"
        self._link(root, "a_outer", "../far/a")
        self._link(root, "z_inner", "../far/a/inner")
        (far / "o_requirements.yaml").write_text(_MANIFEST % 1)
        (far / "inner/i_requirements.yaml").write_text(_MANIFEST % 2)
        searched: list[str] = []

        found = find_manifests(str(root), protocol, exclude_paths=(), searched=searched)

        folders = str(root / _PROTOCOLS)
        places = {
            "a_outer": f"{folders}/a_outer/o_requirements.yaml",
            "z_inner": f"{folders}/z_inner/i_requirements.yaml",
        }
        assert found == (
            [places[protocol]] if protocol else [places["a_outer"], places["z_inner"]]
        )
        assert f"{folders}/a_outer/inner" not in searched

    def test_a_second_name_of_a_folder_still_finds_its_manifest(self, root):
        self._link(root, "alias", "protocol-testing/own")
        self._link(root, "first", "../far/a")
        self._link(root, "second", "../far/a")
        for folder in (root / _PROTOCOLS / "own", root.parent / "far/a"):
            (folder / "x_requirements.yaml").write_text(_MANIFEST % 1)

        for name in ("alias", "second"):
            assert find_manifests(str(root), name, exclude_paths=()) == [
                str(root / _PROTOCOLS / name / "x_requirements.yaml")
            ]
        assert len(find_manifests(str(root), exclude_paths=())) == 2

    @pytest.mark.parametrize("target", ["else/pt", "../else/pt"])
    def test_a_manifest_behind_the_link_of_every_protocol_is_found_once(
        self, root, target
    ):
        real = _link_folder(root, "", target)
        (real / "own/x_requirements.yaml").write_text(_MANIFEST % 1)

        assert find_manifests(str(root), exclude_paths=()) == [
            str(root / _PROTOCOLS / "own/x_requirements.yaml")
        ]

    def test_a_list_of_many_files_follows_the_links_once(self, root, monkeypatch):
        self._link(root, "p", "../far/a")
        link, realpath = str(root / _PROTOCOLS / "p"), os.path.realpath
        followed: list[str] = []

        def follow(path, **kwargs):
            followed.extend([path] if path == link else [])
            return realpath(path, **kwargs)

        monkeypatch.setattr(os.path, "realpath", follow)
        files = [str(root.parent / f"far/a/f{n}.ivy") for n in range(20)]
        ctx = SimpleNamespace(root=str(root), find_ivy_files=lambda _root: files)

        placed = files_honouring_exclude_paths(ctx)

        assert placed == [f"{_PROTOCOLS}/p/f{n}.ivy" for n in range(20)]
        assert followed == [link]

    def test_a_graph_follows_the_links_no_more_often_for_more_files(
        self, root, monkeypatch
    ):
        self._link(root, "p", "../far/a")
        link, realpath = str(root / _PROTOCOLS / "p"), os.path.realpath
        followed: list[str] = []

        def follow(path, **kwargs):
            followed.extend([path] if path == link else [])
            return realpath(path, **kwargs)

        def times(files: int) -> int:
            graph = RequirementGraph(str(root))
            followed.clear()
            names = {
                graph.protocol_of(str(root.parent / f"far/a/f{n}.ivy"))
                for n in range(files)
            }
            assert names == {"p"}
            return len(followed)

        monkeypatch.setattr(os.path, "realpath", follow)
        assert 0 < times(20) == times(1)

    def test_a_graph_names_a_file_alike_while_another_call_follows_the_link(
        self, root, monkeypatch
    ):
        """The first call can still be reading the links when a second one comes."""
        self._link(root, "p", "../far/a")
        link, realpath = str(root / _PROTOCOLS / "p"), os.path.realpath
        file, other = (str(root.parent / f"far/a/{name}.ivy") for name in "fg")
        first = threading.current_thread()

        def names(moment: int) -> list[str]:
            """The second thread asks when the first follows the link once more."""
            graph, followed, asked = RequirementGraph(str(root)), itertools.count(), []

            def follow(path, **kwargs):
                if path == link and threading.current_thread() is first:
                    if next(followed) == moment:
                        asked.append(second.submit(graph.protocol_of, other).result())
                return realpath(path, **kwargs)

            with monkeypatch.context() as patched:
                patched.setattr(os.path, "realpath", follow)
                found = graph.protocol_of(file)
            return [*asked, found, graph.protocol_of(other)]

        with ThreadPoolExecutor(1) as second:
            answers = list(
                itertools.takewhile(
                    lambda found: len(found) == 3, map(names, itertools.count())
                )
            )

        assert answers
        assert answers == [["p"] * 3] * len(answers)

    async def test_a_section_follows_its_groups_link_no_more_often_for_more_files(
        self, bgp_section_tree, monkeypatch
    ):
        root = bgp_section_tree
        real = _link_folder(root, "bgp", "specs/bgp_src")
        link, realpath = str(root / BGP), os.path.realpath
        followed: list[str] = []

        def follow(path, **kwargs):
            followed.extend([path] if path == link else [])
            return realpath(path, **kwargs)

        async def times() -> int:
            app, _ctx = app_and_context(root, stored_section_graph(root))
            await set_workspace(app, group="bgp")
            followed.clear()
            with monkeypatch.context() as patched:
                patched.setattr(os.path, "realpath", follow)
                assert "model_information" in await section_result(app)
            return len(followed)

        await times()  # It stores a model, which each new lot of files makes outdated.
        write_ivy_files(real, {f"some{n}.ivy": "\n" for n in range(5)})
        few = await times()
        write_ivy_files(real, {f"more{n}.ivy": "\n" for n in range(20)})

        assert 0 < await times() <= few

    def test_what_a_link_leads_to_is_read_each_time(self, root):
        """It can be made, or be another folder, while the link stays as it is."""
        far = root.parent / "far"
        self._link(root, "late", "../far/late")
        self._link(root, "moved", "../far/current")
        (far / "current").symlink_to(far / "a")
        a, inner, late = str(far / "a"), str(far / "a/inner"), str(far / "late")
        assert dict(linked_protocol_folders(str(root))) == {a: "protocol-testing/moved"}

        (far / "late").mkdir()
        (far / "current").unlink()
        (far / "current").symlink_to(inner)

        assert dict(linked_protocol_folders(str(root))) == {
            late: "protocol-testing/late",
            inner: "protocol-testing/moved",
        }

    def test_no_workspace_has_no_links(self, root, monkeypatch):
        self._link(root, "p", "../far/a")
        monkeypatch.chdir(root)
        assert linked_protocol_folders("") == ()
