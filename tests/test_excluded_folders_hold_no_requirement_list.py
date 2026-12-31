"""A requirement list in a folder the project excludes is read nowhere.

The workspace, under ``tmp_path``, excludes ``protocol-testing/quic/old``::

    protocol-testing/quic/quic_requirements.yaml            rfc9000:4.1 rfc9000:4.2
    protocol-testing/quic/quic_stack/quic_conn.ivy          tags rfc9000:4.1
    protocol-testing/quic/old/old_requirements.yaml         rfc9000:9.9   (excluded)
    protocol-testing/quic/older/older_requirements.yaml     rfc9000:8.8   (a sibling)
    protocol-testing/gone/deep/gone_requirements.yaml       rfc9001:1     (excluded)

``old`` and ``older`` share the first letters of their names, and only ``old`` is
excluded. ``gone`` keeps its one list in an excluded folder, so it has none.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.model_builder import build_semantic_model
from ivy_lsp.core.semantic.nodes import RfcRequirement
from ivy_lsp.core.semantic.rfc_annotations import (
    find_manifests,
    load_requirement_manifest,
)
from ivy_lsp.core.workspace.context import WorkspaceContext
from ivy_lsp.core.workspace.detection import WorkspaceConfig
from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.utils.folder_exclusion import (
    DEFAULT_EXCLUDE_DIRS,
    excluded_folder,
    path_in_workspace,
)
from ivy_lsp.infra.utils.ivy_output import find_ivy_files
from ivy_lsp.lsp.index_builder import INDEX_FORMAT_VERSION, IndexBuilder
from ivy_lsp.lsp.server import IvyLanguageServer
from ivy_lsp.lsp.visualization import handle_model_summary_table
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.model_builder import (
    STORED_INDEXES,
    build_mcp_model,
    build_requirement_graph,
)
from ivy_lsp.mcp.server import McpServerState, create_mcp_app
from ivy_lsp.mcp.tools.recovery import workspace_stamp
from tests.helpers.access_denied import deny_entering, deny_listing, deny_reading
from tests.helpers.bgp_section_tree import BGP
from tests.helpers.mcp_helpers import extract_text
from tests.helpers.null_parser import NullParserAdapter
from tests.helpers.rfc_section_call import (
    app_and_context,
    section_result,
    set_workspace,
    stored_section_graph,
)

pytestmark = pytest.mark.unit

QUIC = "protocol-testing/quic"
OLD = f"{QUIC}/old"
EXCLUDED = (OLD, "protocol-testing/gone/deep")

KEPT = {"rfc9000:4.1", "rfc9000:4.2", "rfc9000:8.8"}
CONN = f"{QUIC}/quic_stack/quic_conn.ivy"


def _write(root, rel, text):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return str(path)


def _manifest(rfc, *ids):
    lines = [f"rfc: {rfc}", "requirements:"]
    for req_id in ids:
        lines += [
            f"  '{req_id}':",
            f"    text: Requirement {req_id} MUST hold.",
            f"    section: '{req_id.split(':', 1)[1]}'",
            "    level: MUST",
            "    layer: core",
        ]
    return "\n".join(lines) + "\n"


@pytest.fixture
def workspace(tmp_path):
    """The workspace the module describes."""
    _write(
        tmp_path,
        f"{QUIC}/quic_requirements.yaml",
        _manifest("RFC9000", "rfc9000:4.1", "rfc9000:4.2"),
    )
    _write(
        tmp_path,
        CONN,
        "#lang ivy1.7\n\n"
        "type cid\n"
        "relation open(C:cid)\n"
        "action send(c:cid)\n"
        "before send {\n"
        "    require open(c);  # [rfc9000:4.1]\n"
        "}\n",
    )
    _write(
        tmp_path, f"{OLD}/old_requirements.yaml", _manifest("RFC9000", "rfc9000:9.9")
    )
    _write(
        tmp_path,
        f"{QUIC}/older/older_requirements.yaml",
        _manifest("RFC9000", "rfc9000:8.8"),
    )
    _write(
        tmp_path,
        "protocol-testing/gone/deep/gone_requirements.yaml",
        _manifest("RFC9001", "rfc9001:1"),
    )
    _write(tmp_path, "protocol-testing/gone/gone_types.ivy", "#lang ivy1.7\ntype t\n")
    return tmp_path


@pytest.fixture
def server_context(workspace):
    """A standalone MCP server's context over the workspace."""
    state = McpServerState(
        root=str(workspace),
        resolver=_resolver(workspace),
        exclude_dirs=frozenset(EXCLUDED),
    )
    ctx = state.build_tool_context()
    yield ctx
    ctx.tool_executor.shutdown(wait=False)


def _resolver(root):
    return IncludeResolver(str(root), exclude_paths=list(EXCLUDED))


def _stems(paths):
    return [os.path.basename(p).removesuffix("_requirements.yaml") for p in paths]


class TestTheSearch:
    def test_nothing_excluded_finds_every_list(self, workspace):
        found = find_manifests(str(workspace), exclude_paths=())
        assert _stems(found) == ["gone", "old", "older", "quic"]

    @pytest.mark.parametrize("ending", ["", os.sep])
    def test_an_excluded_folder_is_left_out_and_its_sibling_is_not(
        self, workspace, ending
    ):
        excluded = [p + ending for p in EXCLUDED]
        found = find_manifests(str(workspace), exclude_paths=excluded)
        assert _stems(found) == ["older", "quic"]

    def test_one_protocols_search_leaves_it_out_too(self, workspace):
        found = find_manifests(str(workspace), "quic", exclude_paths=EXCLUDED)
        assert _stems(found) == ["older", "quic"]

    def test_a_search_from_a_protocols_folder_takes_absolute_folders(self, workspace):
        """A build of one protocol searches its folder, not the workspace root."""
        found = find_manifests(
            str(workspace / QUIC), exclude_paths=[str(workspace / p) for p in EXCLUDED]
        )
        assert _stems(found) == ["older", "quic"]

    def test_a_search_inside_an_excluded_folder_finds_nothing(self, workspace):
        found = find_manifests(
            str(workspace / QUIC), exclude_paths=[str(workspace / "protocol-testing")]
        )
        assert found == []

    def test_an_empty_name_excludes_nothing(self, workspace):
        found = find_manifests(str(workspace), exclude_paths=[""])
        assert len(found) == 4

    def test_the_search_asks_for_the_excluded_folders(self, workspace):
        """A caller that leaves them out fails, rather than reading every list."""
        with pytest.raises(TypeError, match="exclude_paths"):
            find_manifests(str(workspace))  # type: ignore[call-arg]


def _write_both(root, folder):
    """Put a requirement list and an ``.ivy`` file in *folder*."""
    _write(root, f"{folder}/made_requirements.yaml", _manifest("RFC9000", "rfc9000:7"))
    _write(root, f"{folder}/made.ivy", "#lang ivy1.7\ntype t\n")


class TestAFolderSkippedByItsName:
    """A ``build`` folder and its like, which no setting has to name."""

    @pytest.mark.parametrize("name", sorted(DEFAULT_EXCLUDE_DIRS))
    def test_no_search_reads_it_at_any_depth(self, workspace, name):
        """Neither the search for lists nor the two walks for ``.ivy`` files."""
        root = str(workspace)
        for place in ("protocol-testing", QUIC, f"{QUIC}/older/deep"):
            _write_both(workspace, f"{place}/{name}/more")

        found = [
            find_manifests(root, exclude_paths=()),
            find_manifests(root, "quic", exclude_paths=()),
            find_ivy_files(root),
            IncludeResolver(root).find_all_ivy_files(),
        ]
        assert [[p for p in paths if "made" in p] for paths in found] == [[]] * 4

    def test_a_protocols_folder_is_skipped_from_above_and_read_from_within(
        self, workspace
    ):
        """As a walk for ``.ivy`` files does: it never skips the folder it starts in."""
        _write_both(workspace, "protocol-testing/build")
        build = str(workspace / "protocol-testing/build")

        assert find_manifests(str(workspace), "build", exclude_paths=()) == []
        assert "made.ivy" not in _stems(find_ivy_files(str(workspace)))
        assert _stems(find_manifests(build, exclude_paths=())) == ["made"]
        assert find_ivy_files(build) == ["made.ivy"]

    def test_a_name_that_only_the_resolver_skips_is_read(self, workspace):
        """Not every search for ``.ivy`` files skips a ``test`` folder."""
        _write_both(workspace, f"{QUIC}/test")
        found = find_manifests(str(workspace), "quic", exclude_paths=EXCLUDED)
        assert _stems(found) == ["older", "quic", "made"]

    @pytest.mark.parametrize("name", ["builds", "Dist", ".notes", "doc"])
    def test_a_name_that_is_only_like_one_is_read(self, workspace, name):
        _write_both(workspace, f"{QUIC}/{name}")
        assert "made" in _stems(find_manifests(str(workspace), exclude_paths=()))

    @pytest.mark.parametrize("protocol", ["quic", "build", None])
    def test_one_that_is_closed_is_not_reported(self, workspace, monkeypatch, protocol):
        for place in ("protocol-testing/build", f"{QUIC}/build"):
            _write_both(workspace, place)
            deny_listing(monkeypatch, workspace / place)
        unread: list[OSError] = []
        find_manifests(str(workspace), protocol, exclude_paths=(), unread=unread)
        assert unread == []


def _listed(model):
    return {r.id for r in model.get_nodes_by_type(RfcRequirement)}


def _build_index(root, named=None, excluded=EXCLUDED):
    """Index quic, whose folder is given under *named*, another path of *root*.

    The root's marker excludes *excluded*, which is where a build looks.
    """
    marker = {"version": 3, "exclude_paths": list(excluded)}
    (root / ".ivyworkspace").write_text(json.dumps(marker))
    config = WorkspaceConfig(workspace_root=str(root))
    builder = IndexBuilder(str(root), config, fast=True)
    summary = builder.build_protocol(str((named or root) / QUIC))
    assert summary["status"] == "ok", summary


class TestTheBuilds:
    """Each build of a model or of a graph loads the lists it finds."""

    def test_the_shared_model_builder(self, workspace):
        model = build_semantic_model(
            root=str(workspace),
            find_files_fn=lambda _root: [CONN],
            exclude_paths=EXCLUDED,
        )
        assert _listed(model) == KEPT

    async def test_the_mcp_servers_model(self, server_context):
        """Built one protocol folder at a time, from paths of the whole workspace."""
        assert _listed(await server_context.get_model()) == KEPT

    async def test_a_model_with_files_outside_every_protocol(
        self, server_context, workspace
    ):
        """Those files are built from the workspace root, which lists every manifest."""
        _write(workspace, "tools/extra.ivy", "#lang ivy1.7\ntype extra\n")
        assert _listed(await server_context.get_model()) == KEPT

    async def test_the_mcp_servers_builders_read_the_lists_its_tools_list(
        self, workspace
    ):
        """A server opened on one protocol's folder, with a list in ``build/``.

        That is one of the names a walk for ``.ivy`` files leaves out. The builders
        and the tools are given the same folders, so one never counts a requirement
        of a list that the other does not name.
        """
        root = workspace / QUIC
        _write(root, "build/made_requirements.yaml", _manifest("RFC9000", "rfc9000:7"))
        state = McpServerState(
            root=str(root),
            resolver=IncludeResolver(str(root), exclude_paths=["old"]),
            exclude_dirs=frozenset({"old"}),
        )
        ctx = state.build_tool_context()
        try:
            info = await _call(ctx, "ivy_manifest", mode="info")
            model = await ctx.get_model()
            graph = (await ctx.make_viz_server_proxy()).indexer.requirement_graph
        finally:
            ctx.tool_executor.shutdown(wait=False)

        named = [str(root / m["path"]) for m in info["manifests"]]
        read = {rid for path in named for rid in load_requirement_manifest(path)}
        assert read >= KEPT
        assert _listed(model) == set(graph.rfc_requirements) == read

    def test_a_model_of_a_workspace_with_no_protocol_folder(self, workspace):
        """A server opened on one protocol's folder builds its model whole."""
        root = str(workspace / QUIC)
        model = build_mcp_model(
            workspace_context=None,
            root=root,
            exclude_dirs=("old",),
            resolver=IncludeResolver(root),
            find_ivy_files_fn=lambda _root: ["quic_stack/quic_conn.ivy"],
        )
        assert _listed(model) == KEPT

    def test_a_graph_served_from_the_stored_index(self, workspace):
        """The stored graph holds no requirement; the lists are read at the merge."""
        stored = {
            protocol: SimpleNamespace(
                requirement_graph=ScopedRequirementModel(),
                staleness=SimpleNamespace(status="fresh"),
                manifest={
                    "version": INDEX_FORMAT_VERSION,
                    "default_parse_tier": "ast",
                    "tier1_available": True,
                },
                index_dir=str(workspace / "protocol-testing" / protocol / ".ivy-index"),
            )
            for protocol in ("quic", "gone")
        }
        graph = build_requirement_graph(
            root=str(workspace),
            ivy_files=[],
            resolver=None,
            include_paths=[],
            exclude_dirs=EXCLUDED,
            workspace_context=SimpleNamespace(
                has_index=lambda: True, protocol_indexes=stored
            ),
        )
        assert graph.built_from == STORED_INDEXES
        assert set(graph.rfc_requirements) == KEPT

    async def test_the_mcp_servers_graph(self, server_context):
        proxy = await server_context.make_viz_server_proxy()
        graph = proxy.indexer.requirement_graph
        assert set(graph.rfc_requirements) == KEPT

    def test_the_language_servers_graph(self, workspace):
        indexer = WorkspaceIndexer(
            str(workspace), NullParserAdapter(), _resolver(workspace)
        )
        indexer.index_workspace()
        assert set(indexer.requirement_graph.rfc_requirements) == KEPT

    @pytest.mark.parametrize(
        ("root", "named"), [("real", "real"), ("real", "link"), ("link", "real")]
    )
    def test_the_stored_index(self, workspace, root, named):
        """The root and the protocol's folder may be named by different links."""
        link = workspace.parent / f"{workspace.name}_link"
        link.symlink_to(workspace)
        paths = {"real": workspace, "link": link}
        _build_index(paths[root], named=paths[named])

        context = WorkspaceContext.load(str(workspace))
        assert _listed(context.protocol_indexes["quic"].semantic_model) == KEPT

    @pytest.mark.parametrize("linked", [QUIC, "protocol-testing"])
    @pytest.mark.parametrize("named", ["real", "link"])
    def test_the_stored_index_of_a_folder_kept_outside(self, workspace, linked, named):
        """The protocol's folder, or the one above it, is a link that leads away."""
        away = workspace.parent / f"{workspace.name}_away"
        (workspace / linked).rename(away)
        (workspace / linked).symlink_to(away)
        link = workspace.parent / f"{workspace.name}_link"
        link.symlink_to(workspace)
        _build_index(workspace, named={"real": workspace, "link": link}[named])

        context = WorkspaceContext.load(str(workspace))
        assert _listed(context.protocol_indexes["quic"].semantic_model) == KEPT
        assert context.protocol_indexes["quic"].staleness.status == "fresh"

    def test_a_link_is_excluded_by_its_own_place(self, workspace):
        """Naming the place that it leads to leaves out no list and no file."""
        away = "specs/quic"
        (workspace / "specs").mkdir()
        (workspace / QUIC).rename(workspace / away)
        (workspace / QUIC).symlink_to(workspace / away)
        excluded = [f"{away}/old"]
        _write(workspace, f"{OLD}/old_types.ivy", "#lang ivy1.7\ntype t\n")
        _build_index(workspace, excluded=excluded)

        context = WorkspaceContext.load(str(workspace))
        listed = _listed(context.protocol_indexes["quic"].semantic_model)
        assert listed == KEPT | {"rfc9000:9.9"}
        resolver = IncludeResolver(
            str(workspace), exclude_paths=excluded, include_paths=[QUIC]
        )
        assert "old_types.ivy" in _stems(resolver.find_all_ivy_files())


@pytest.mark.parametrize(
    "written",
    [
        "./{old}",
        "{old}/",
        "protocol-testing//quic/./old",
        "protocol-testing/quic/quic_stack/../old",
        "{root}/{old}",
        "{link}/{old}",
        "../{name}/{old}",
    ],
)
class TestOneFolderWrittenInAnotherForm:
    """The folder leaves out its ``.ivy`` files as well as its list."""

    @pytest.fixture
    def excluded(self, workspace, written):
        _write(workspace, f"{OLD}/old_types.ivy", "#lang ivy1.7\ntype t\n")
        link = workspace.parent / f"{workspace.name}_link"
        link.symlink_to(workspace)
        return written.format(old=OLD, root=workspace, link=link, name=workspace.name)

    def test_the_resolver(self, workspace, excluded):
        resolver = IncludeResolver(str(workspace), exclude_paths=[excluded])

        names = {os.path.basename(p) for p in resolver.find_all_ivy_files()}
        assert names == {"quic_conn.ivy", "gone_types.ivy"}
        assert resolver.exclude_paths == (OLD,)
        assert resolver.excluded_by(str(workspace / OLD / "old_types.ivy")) == OLD

    def test_the_stored_index_records_the_folder(self, workspace, excluded):
        """The manifest says which folders the build left out, in the one form."""
        _build_index(workspace, excluded=[excluded])

        manifest = workspace / QUIC / ".ivy-index" / "manifest.json"
        assert json.loads(manifest.read_text())["exclude_paths"] == [OLD]

    def test_a_caller_with_no_resolver(self, workspace, excluded):
        path = str(workspace / OLD / "old_types.ivy")
        assert excluded_folder(path, str(workspace), [QUIC], [excluded]) == OLD

    async def test_the_standalone_server(self, workspace, excluded):
        state = McpServerState(
            root=str(workspace),
            resolver=IncludeResolver(str(workspace), exclude_paths=[excluded]),
            exclude_dirs=frozenset({excluded}),
        )
        ctx = state.build_tool_context()
        try:
            health = await _call(ctx, "ivy_status", mode="health")
            info = await _call(ctx, "ivy_manifest", mode="info", protocol="quic")
        finally:
            ctx.tool_executor.shutdown(wait=False)
        assert health["workspace_files"] == 2
        assert _stems(m["path"] for m in info["manifests"]) == ["older", "quic"]


def test_the_stored_index_names_a_folder_once(workspace):
    """Two spellings of one folder are one; a folder outside is named in full."""
    _build_index(workspace, excluded=[OLD, f"./{OLD}", "/out/side"])

    manifest = workspace / QUIC / ".ivy-index" / "manifest.json"
    stored = json.loads(manifest.read_text())["exclude_paths"]
    assert stored == ["/out/side", OLD]


def test_a_folder_beside_the_workspace_is_excluded_as_it_is_written(workspace):
    """An include path may lead outside, and so may a folder excluded below it."""
    beside = f"../{workspace.name}_lib"
    _write(workspace, f"{beside}/kept.ivy", "#lang ivy1.7\ntype t\n")
    _write(workspace, f"{beside}/old/gone.ivy", "#lang ivy1.7\ntype t\n")
    resolver = IncludeResolver(
        str(workspace), exclude_paths=[f"{beside}/old"], include_paths=[beside]
    )
    assert _stems(resolver.find_all_ivy_files()) == ["kept.ivy"]


def test_a_root_written_from_the_current_folder_is_the_same_root(
    workspace, monkeypatch
):
    monkeypatch.chdir(workspace)
    assert path_in_workspace(f"../{workspace.name}/{OLD}", ".") == OLD


@pytest.mark.parametrize("written", ["vendor", "./vendor", "{root}/vendor"])
def test_the_standalone_servers_own_walk_leaves_out_a_folder_of_one_word(
    workspace, written
):
    """The model and the graph are built from the files of this walk."""
    _write(workspace, "vendor/extra.ivy", "#lang ivy1.7\ntype extra\n")
    state = McpServerState(
        root=str(workspace),
        exclude_dirs=frozenset({written.format(root=workspace)}),
    )
    assert _stems(state.find_ivy_files(str(workspace))) == [
        "gone_types.ivy",
        "quic_conn.ivy",
    ]


@pytest.mark.parametrize("name", ["", os.sep])
class TestANameThatIsEmpty:
    """An empty name, or a separator alone, excludes nothing from any build."""

    async def test_the_mcp_servers_model(self, workspace, name):
        state = McpServerState(
            root=str(workspace),
            resolver=IncludeResolver(str(workspace), exclude_paths=[name]),
            exclude_dirs=frozenset({name}),
        )
        ctx = state.build_tool_context()
        try:
            model = await ctx.get_model()
        finally:
            ctx.tool_executor.shutdown(wait=False)
        assert _listed(model) == KEPT | {"rfc9000:9.9", "rfc9001:1"}

    def test_the_stored_index(self, workspace, name):
        _build_index(workspace, excluded=[name])

        context = WorkspaceContext.load(str(workspace))
        listed = _listed(context.protocol_indexes["quic"].semantic_model)
        assert listed == KEPT | {"rfc9000:9.9"}


async def _call(ctx, tool, **args):
    result = await create_mcp_app(ctx).call_tool(tool, args)
    return json.loads(extract_text(result))


class TestTheTools:
    """What a caller of the standalone MCP server reads."""

    async def test_manifest_info_names_no_excluded_list(self, server_context):
        reply = await _call(server_context, "ivy_manifest", mode="info")
        assert _stems(m["path"] for m in reply["manifests"]) == ["older", "quic"]
        assert reply["protocols_without_manifests"] == ["gone"]

    async def test_manifest_says_nothing_of_an_excluded_folder_that_is_closed(
        self, server_context, workspace, monkeypatch
    ):
        deny_listing(monkeypatch, workspace / OLD)
        reply = await _call(server_context, "ivy_manifest", mode="info")
        assert "warnings" not in reply

    async def test_a_copy_in_a_build_folder_counts_once(
        self, server_context, workspace
    ):
        """The copy also holds a requirement that the list itself has lost since."""
        _write(
            workspace,
            f"{QUIC}/build/quic_requirements.yaml",
            _manifest("RFC9000", "rfc9000:4.1", "rfc9000:4.2", "rfc9000:7"),
        )
        await server_context.get_model()

        info = await _call(server_context, "ivy_manifest", mode="info", protocol="quic")
        assert [m["requirements"] for m in info["manifests"]] == [1, 2]
        assert info["total_manifests"] == 2

        stats = await _call(server_context, "ivy_coverage", mode="stats")
        assert stats["total"] == 3

        gate = await _call(
            server_context,
            "ivy_quality",
            mode="gate",
            protocol="quic",
            gate_level="comprehensive",
        )
        [check] = [c for c in gate["checks"] if c["check"] == "manifest_exists"]
        assert check["detail"].startswith("2 requirements manifests: ")

    @pytest.mark.parametrize("protocol", ["quic", None])
    async def test_coverage_counts_no_requirement_of_an_excluded_list(
        self, server_context, protocol
    ):
        args = {"protocol": protocol} if protocol else {}
        await server_context.get_model()

        stats = await _call(server_context, "ivy_coverage", mode="stats", **args)
        assert (stats["total"], stats["covered"]) == (3, 1)
        assert set(stats["uncovered_ids"]) == KEPT - {"rfc9000:4.1"}
        assert _stems(stats["manifests"]) == ["older", "quic"]

        matrix = await _call(server_context, "ivy_coverage", mode="matrix", **args)
        assert matrix["total_requirements"] == 3

    @pytest.mark.parametrize("mode", ["stats", "matrix"])
    async def test_coverage_of_a_model_with_no_requirement_reads_the_kept_lists(
        self, server_context, mode
    ):
        """With no protocol named, the requirements are those of the lists on disk."""

        async def _empty_model(timeout: float = 0.0):
            return SemanticModel()

        server_context.get_model = _empty_model
        server_context.get_model_or_none = _empty_model

        reply = await _call(server_context, "ivy_coverage", mode=mode)
        assert reply["total" if mode == "stats" else "total_requirements"] == 3

    async def test_coverages_gaps_name_no_requirement_of_an_excluded_list(
        self, server_context
    ):
        gaps = await _call(server_context, "ivy_coverage", mode="gaps", protocol="quic")
        listed = {r["id"] for r in gaps["uncoveredRfcRequirements"]}
        assert listed == KEPT - {"rfc9000:4.1"}

        gaps = await _call(server_context, "ivy_coverage", mode="gaps", protocol="gone")
        assert gaps["summary"]["totalRfcReqs"] == 0

    async def test_a_protocol_whose_one_list_is_excluded_has_none(self, server_context):
        """Coverage, the quality gate and the patterns check answer alike.

        The folder that is not searched may hold one, so this is no fact about the
        protocol.
        """
        none = (
            "No requirements manifest under protocol-testing/gone/. "
            "protocol-testing/gone/deep/ is not searched: the project excludes "
            "protocol-testing/gone/deep"
        )

        stats = await _call(
            server_context, "ivy_coverage", mode="stats", protocol="gone"
        )
        assert stats["outcome"]["reason"] == "no_obligations"
        assert stats["outcome"]["detail"] == (
            f"{none}, so there is no requirement to cover"
        )

        gate = await _call(
            server_context,
            "ivy_quality",
            mode="gate",
            protocol="gone",
            gate_level="comprehensive",
        )
        [check] = [c for c in gate["checks"] if c["check"] == "manifest_exists"]
        assert (check["passed"], check["detail"]) == (False, none)

        layers = await _call(
            server_context, "ivy_patterns", mode="check", protocol="gone"
        )
        assert layers["has_manifest"] is False
        assert "traceability" in {s["layer"] for s in layers["suggestions"]}

    async def test_the_summary_counts_no_requirement_of_an_excluded_list(
        self, server_context
    ):
        summary = await _call(
            server_context, "ivy_visualize", mode="summary", protocol="quic"
        )
        assert summary["totals"]["rfcTagsTotal"] == 3

    async def test_the_readback_report_counts_no_requirement_of_an_excluded_list(
        self, server_context, workspace
    ):
        """Though a source tags it, it is no covered requirement."""
        _write(workspace, f"{QUIC}/more.ivy", "require x;  # [rfc9000:9.9]\n")
        _build_index(workspace)
        server_context.workspace_context = WorkspaceContext.load(str(workspace))

        report = await _call(
            server_context, "ivy_readback", mode="report", protocol="quic"
        )
        assert (report["confirmed"], report["unconfirmed"]) == (0, 1)

    @pytest.mark.parametrize("excluded", [False, True])
    async def test_an_rfc_section_lists_no_requirement_of_an_excluded_list(
        self, bgp_section_tree, excluded
    ):
        root = bgp_section_tree
        _write(
            root,
            f"{BGP}/old/old_requirements.yaml",
            _manifest("RFC4271", "rfc4271:6.3:old").replace("'6.3:old'", "'6.3'", 2),
        )
        app, ctx = app_and_context(root, stored_section_graph(root))
        if excluded:
            ctx.get_exclude_paths = lambda: (f"{BGP}/old",)
        await set_workspace(app, group="bgp")

        block = (await section_result(app))["model_information"]

        listed = {r["id"] for r in block["requirements"]}
        assert ("rfc4271:6.3:old" in listed) is not excluded


class TestAProtocolThatIsNotSearched:
    """A folder left out whole is said to be so, and never to hold no list."""

    @pytest.fixture(params=["excluded", "build"])
    def left_out(self, request, server_context, workspace):
        """The protocol's name and why no search reads its folder."""
        name = request.param
        folder = f"protocol-testing/{name}"
        _write(workspace, f"{folder}/x_requirements.yaml", _manifest("RFC1", "rfc1:1"))
        if name == "build":
            why = "every search skips a folder named build"
        else:
            server_context.get_exclude_paths = lambda: (folder,)
            why = f"the project excludes {folder}"
        return name, f"{folder}/ is not searched: {why}"

    @pytest.mark.parametrize("mode", ["info", "validate", "staleness"])
    async def test_ivy_manifest_says_so(self, server_context, left_out, mode):
        name, why = left_out

        asked = await _call(server_context, "ivy_manifest", mode=mode, protocol=name)
        assert asked["warnings"] == [why]
        if mode != "info":
            detail = f"No requirements manifest is read: {why}"
            assert asked["outcome"]["reason"] == "no_obligations"
            assert asked["outcome"]["detail"] == detail

        everything = await _call(server_context, "ivy_manifest", mode=mode)
        assert "warnings" not in everything

    async def test_it_is_not_called_a_protocol_without_a_manifest(
        self, server_context, left_out
    ):
        reply = await _call(server_context, "ivy_manifest", mode="info")
        # Its one list is in an excluded folder until the fixture excludes another.
        assert set(reply["protocols_without_manifests"]) <= {"gone"}

    async def test_the_tools_that_look_for_a_requirement_say_so(
        self, server_context, left_out
    ):
        name, why = left_out
        none = f"No requirements manifest is read: {why}"

        for mode in ("stats", "matrix"):
            reply = await _call(
                server_context, "ivy_coverage", mode=mode, protocol=name
            )
            assert reply["outcome"]["reason"] == "no_obligations"
            assert reply["outcome"]["detail"] == (
                f"{none}, so there is no requirement to cover"
            )


class TestAFolderThatMayNotBeListed:
    """Its lists are not known, so no reader says that there are none."""

    @pytest.fixture
    def shut(self, workspace, monkeypatch):
        """Close a folder of the workspace; returns what every reply says of it."""

        def close(folder):
            deny_listing(monkeypatch, workspace / folder)
            return (
                f"Folder not searched for manifests: {workspace / folder} cannot be "
                "read or entered. Change its permissions."
            )

        return close

    @pytest.mark.parametrize("mode", ["stats", "matrix"])
    async def test_coverage_is_not_computed_when_no_list_was_read(
        self, server_context, shut, mode
    ):
        await server_context.get_model()
        said = shut("protocol-testing/gone")

        reply = await _call(server_context, "ivy_coverage", mode=mode, protocol="gone")

        outcome = reply["outcome"]
        assert (outcome["status"], outcome["reason"]) == (
            "ERROR",
            "environment_missing",
        )
        assert outcome["detail"] == f"No requirement to cover was read. {said}"
        assert reply["warnings"] == [said]

    @pytest.mark.parametrize("mode", ["stats", "matrix", "gaps"])
    async def test_a_tag_of_that_protocol_is_not_said_to_name_nothing(
        self, server_context, workspace, shut, mode, caplog
    ):
        _write(workspace, "protocol-testing/gone/a.ivy", (workspace / CONN).read_text())
        await server_context.get_model()
        said = shut("protocol-testing/gone")
        caplog.clear()

        reply = await _call(server_context, "ivy_coverage", mode=mode, protocol="gone")

        assert reply["warnings"] == [said]
        # The reply says it; the log has the word of the graph's builder at most.
        assert caplog.text.count("was not searched for") <= 1

    @pytest.mark.parametrize("mode", ["stats", "matrix"])
    async def test_a_model_that_is_not_ready_stays_the_reason(
        self, server_context, shut, mode
    ):
        await server_context.get_model()
        shut("protocol-testing/gone")
        server_context.get_model_status = lambda: {"state": "not_built"}

        reply = await _call(server_context, "ivy_coverage", mode=mode, protocol="gone")

        assert reply["outcome"]["reason"] == "model_not_ready"

    @pytest.mark.parametrize("mode", ["stats", "matrix"])
    async def test_a_list_that_cannot_be_read_is_no_fact_about_the_protocol(
        self, server_context, workspace, mode
    ):
        server_context.get_exclude_paths = lambda: ()
        rel = "protocol-testing/gone/deep/gone_requirements.yaml"
        _write(workspace, rel, "requirements: [")
        await server_context.get_model()

        reply = await _call(server_context, "ivy_coverage", mode=mode, protocol="gone")

        detail = reply["outcome"]["detail"]
        assert f"{rel}: Failed to load: " in detail
        assert detail.endswith(", so there is no requirement to cover")

    @pytest.mark.parametrize("mode", ["stats", "matrix", "gaps"])
    async def test_coverage_of_the_other_lists_names_it(
        self, server_context, shut, mode
    ):
        await server_context.get_model()
        said = shut(f"{QUIC}/older")

        reply = await _call(server_context, "ivy_coverage", mode=mode, protocol="quic")

        assert said in reply["warnings"]
        assert reply.get("outcome", {}).get("reason") != "environment_missing"

    async def test_folders_below_one_closed_folder_are_named_once(
        self, server_context, workspace, monkeypatch
    ):
        older = workspace / QUIC / "older"
        for name in ("a", "b"):
            (older / name).mkdir()
        await server_context.get_model()
        deny_entering(monkeypatch, older)

        reply = await _call(
            server_context, "ivy_coverage", mode="stats", protocol="quic"
        )

        said = [w for w in reply["warnings"] if "not searched" in w]
        assert len(said) == 1 and str(older) in said[0]

    async def test_coverage_of_every_protocol_names_it(self, server_context, shut):
        await server_context.get_model()
        said = shut(f"{QUIC}/older")
        stats = await _call(server_context, "ivy_coverage", mode="stats")
        assert said in stats["warnings"]

    async def test_no_coverage_is_compared_across_it(
        self, server_context, workspace, monkeypatch, shut
    ):
        """Each requirement listed there would read as lost, or as won back."""
        await server_context.get_model()
        app = create_mcp_app(server_context)  # A baseline lives in its own server.

        async def coverage(mode):
            args = {"mode": mode, "protocol": "quic"}
            return json.loads(extract_text(await app.call_tool("ivy_coverage", args)))

        with monkeypatch.context() as closed:
            deny_listing(closed, workspace / QUIC / "older")
            await coverage("stats")
        assert (await coverage("diff"))["outcome"]["reason"] == "no_coverage_baseline"

        await coverage("stats")
        assert (await coverage("diff"))["summary"].startswith("Coverage unchanged")

        said = shut(f"{QUIC}/older")
        os.utime(workspace / CONN, ns=(0, 0))  # Voids the answer kept above.
        outcome = (await coverage("diff"))["outcome"]
        assert outcome["reason"] == "environment_missing"
        assert outcome["detail"] == f"Coverage not compared. {said}"

    async def test_the_quality_gate_and_the_patterns_check_name_it(
        self, server_context, shut
    ):
        said = shut(QUIC + "/older")
        gate = await _call(
            server_context,
            "ivy_quality",
            mode="gate",
            protocol="quic",
            gate_level="comprehensive",
        )
        [check] = [c for c in gate["checks"] if c["check"] == "manifest_exists"]
        assert check["passed"]
        assert check["detail"].endswith(f"(2 requirements). {said.rstrip('.')}")

    async def test_the_patterns_check_advises_no_new_manifest(
        self, server_context, workspace, shut
    ):
        server_context.get_exclude_paths = lambda: ()
        said = shut("protocol-testing/gone/deep")
        layers = await _call(
            server_context, "ivy_patterns", mode="check", protocol="gone"
        )
        assert layers["has_manifest"] is False
        [advice] = [
            s["suggestion"]
            for s in layers["suggestions"]
            if s["layer"] == "traceability"
        ]
        assert advice == (
            f"No requirements manifest under protocol-testing/gone/. {said}"
        )

    async def test_the_summary_and_the_readback_report_name_it(
        self, server_context, workspace, shut
    ):
        _build_index(workspace)
        server_context.workspace_context = WorkspaceContext.load(str(workspace))
        await server_context.get_model()
        said = shut(f"{QUIC}/older")

        summary = await _call(
            server_context, "ivy_visualize", mode="summary", protocol="quic"
        )
        report = await _call(
            server_context, "ivy_readback", mode="report", protocol="quic"
        )

        assert summary["warnings"] == [said]
        # The report also reads the sources, and the folder may hold some.
        assert report["warnings"][0] == said
        assert report["warnings"][1].startswith("Folder not searched for Ivy sources")
        assert report["warnings"][1].endswith("cover no requirement here.")

    @pytest.mark.parametrize(
        "mode", ["requirements", "dependencies", "state_machine", "layers", "summary"]
    )
    @pytest.mark.parametrize(
        "scope", [{}, {"protocol": "quic"}, {"relative_path": CONN}]
    )
    async def test_each_view_names_it(self, server_context, shut, mode, scope):
        """The sources below it may be missing from the view, or changed since."""
        await server_context.get_model()
        said = shut(f"{QUIC}/older")

        view = await _call(server_context, "ivy_visualize", mode=mode, **scope)

        assert view["warnings"] == [said]

    @pytest.mark.parametrize(
        "scope",
        [
            {"protocol": "gone"},
            {"relative_path": "protocol-testing/gone/gone_types.ivy"},
            {"action_file": "protocol-testing/gone/gone_types.ivy"},
        ],
    )
    async def test_a_view_of_another_protocol_does_not_name_it(
        self, server_context, shut, scope
    ):
        await server_context.get_model()
        shut(f"{QUIC}/older")

        view = await _call(
            server_context, "ivy_visualize", mode="requirements", **scope
        )

        assert view["modelReady"]
        assert "warnings" not in view

    async def test_a_view_of_the_actions_of_one_file_names_it(
        self, server_context, shut
    ):
        await server_context.get_model()
        said = shut(f"{QUIC}/older")

        view = await _call(
            server_context, "ivy_visualize", mode="requirements", action_file=CONN
        )

        assert view["warnings"] == [said]

    async def test_an_rfc_section_names_it(self, bgp_section_tree, monkeypatch):
        root = bgp_section_tree
        (root / BGP / "more").mkdir()
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")
        deny_listing(monkeypatch, root / BGP / "more")

        reply = await section_result(app)

        [said] = [w for w in reply["warnings"] if "not searched" in w]
        assert str(root / BGP / "more") in said
        assert reply["model_information"]["requirements"]

    async def test_info_of_a_workspace_whose_protocols_are_closed_and_excluded(
        self, server_context, shut
    ):
        server_context.get_exclude_paths = lambda: ("protocol-testing",)
        shut("protocol-testing")

        reply = await _call(server_context, "ivy_manifest", mode="info")

        assert reply["manifests"] == reply["protocols_without_manifests"] == []

    def test_a_reader_with_no_reply_logs_it(self, workspace, shut, caplog):
        """The model and the graph builders read the lists so."""
        shut(f"{QUIC}/older")

        found = find_manifests(str(workspace), exclude_paths=EXCLUDED)

        assert _stems(found) == ["quic"]
        [record] = [r for r in caplog.records if r.levelname == "WARNING"]
        assert record.getMessage().startswith(
            f"{workspace / QUIC / 'older'} was not searched for requirement manifests"
        )


class TestARepeatedCall:
    """A kept answer is dated by the lists that are read, and by those only."""

    def _touch(self, path):
        stat = os.stat(path)
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))

    def test_an_edit_of_an_excluded_list_voids_no_kept_answer(
        self, server_context, workspace
    ):
        before = workspace_stamp(server_context)
        assert before is not None

        self._touch(workspace / OLD / "old_requirements.yaml")
        assert workspace_stamp(server_context) == before

        self._touch(workspace / QUIC / "quic_requirements.yaml")
        assert workspace_stamp(server_context) != before

    def test_a_list_in_a_build_folder_voids_no_kept_answer(
        self, server_context, workspace
    ):
        _write_both(workspace, f"{QUIC}/build")
        before = workspace_stamp(server_context)

        self._touch(workspace / QUIC / "build/made_requirements.yaml")
        assert workspace_stamp(server_context) == before is not None

    @pytest.mark.parametrize(
        "path, voids",
        [
            (f"{QUIC}/quic_requirements.yaml", True),
            (CONN, True),
            (f"{QUIC}/older", True),
            ("protocol-testing/gone", True),
            (OLD, False),
        ],
        ids=["list", "ivy-file", "folder", "folder-with-no-list", "excluded-folder"],
    )
    def test_a_change_of_permissions_alone_voids_a_kept_answer(
        self, server_context, workspace, path, voids
    ):
        """It moves neither time nor size, and may close or open what was read."""
        before = workspace_stamp(server_context)
        path = workspace / path
        path.chmod(path.stat().st_mode ^ 0o004)

        assert (workspace_stamp(server_context) != before) is voids

    def test_a_file_written_beside_the_lists_voids_no_kept_answer(
        self, server_context, workspace
    ):
        before = workspace_stamp(server_context)
        (workspace / QUIC / "notes.txt").write_text("written by a tool")
        assert workspace_stamp(server_context) == before is not None

    def test_a_folder_excluded_since_is_left_out_at_the_next_look(
        self, server_context, workspace
    ):
        """The lists are looked for again though no ``.ivy`` file came or went."""
        server_context.get_exclude_paths = lambda: ()
        before = workspace_stamp(server_context)

        server_context.get_exclude_paths = lambda: EXCLUDED
        assert workspace_stamp(server_context) != before


_OLDER = f"{QUIC}/older/older_requirements.yaml"
_NOT_READ = {
    "requirements: [": "Failed to load: while parsing a flow node",
    "": "Manifest root is not a mapping",
    "rfc: RFC9000\nrequirements: [a]\n": "'requirements' field is not a mapping",
}


class TestAListThatCannotBeRead:
    """Its requirements are in no count, so every tool that counts names it."""

    @pytest.fixture(params=_NOT_READ, ids=["broken", "empty", "a list"])
    def spoiled(self, request, workspace):
        """Spoil quic's second list; returns what every reply says of it."""
        (workspace / _OLDER).write_text(request.param)
        return f"Requirements manifest not read: {_OLDER}: {_NOT_READ[request.param]}"

    async def test_the_summary_and_the_readback_report_name_it(
        self, server_context, workspace, spoiled
    ):
        _build_index(workspace)
        server_context.workspace_context = WorkspaceContext.load(str(workspace))

        summary = await _call(
            server_context, "ivy_visualize", mode="summary", protocol="quic"
        )
        report = await _call(
            server_context, "ivy_readback", mode="report", protocol="quic"
        )

        assert summary["warnings"] == report["warnings"] == [spoiled]
        assert summary["totals"]["rfcTagsTotal"] == 2
        assert report["unconfirmed"] == 1

    @pytest.mark.parametrize("scope", [{}, {"relative_path": "top.ivy"}])
    async def test_the_summary_of_no_one_protocol_names_it(
        self, server_context, workspace, spoiled, scope
    ):
        """Its total is every protocol's, so any list may be missing from it."""
        _write(workspace, "top.ivy", "#lang ivy1.7\ntype t\n")

        summary = await _call(server_context, "ivy_visualize", mode="summary", **scope)

        assert summary["warnings"] == [spoiled]
        assert summary["totals"]["rfcTagsTotal"] == 2

    async def test_the_summary_of_no_one_protocol_names_a_closed_folder(
        self, server_context, workspace, monkeypatch
    ):
        await server_context.get_model()
        deny_listing(monkeypatch, workspace / QUIC / "older")

        summary = await _call(server_context, "ivy_visualize", mode="summary")

        assert summary["warnings"] == [
            f"Folder not searched for manifests: {workspace / QUIC / 'older'} cannot "
            "be read or entered. Change its permissions."
        ]

    @pytest.mark.parametrize("mode", ["stats", "matrix", "gaps"])
    async def test_coverage_names_it_and_stores_no_baseline(
        self, server_context, spoiled, mode
    ):
        app = create_mcp_app(server_context)  # A baseline lives in its own server.

        async def coverage(mode):
            args = {"mode": mode, "protocol": "quic"}
            return json.loads(extract_text(await app.call_tool("ivy_coverage", args)))

        assert spoiled in (await coverage(mode))["warnings"]

        refused = await coverage("diff")
        assert refused["outcome"]["reason"] == "environment_missing"
        assert refused["message"].startswith(f"Coverage not compared. {spoiled}.")

    async def test_an_rfc_section_names_it(self, bgp_section_tree):
        root = bgp_section_tree
        _write(root, f"{BGP}/old/old_requirements.yaml", "requirements: [")
        app, _ctx = app_and_context(root, stored_section_graph(root))
        await set_workspace(app, group="bgp")

        reply = await section_result(app)

        assert "model_information" in reply
        [said] = [w for w in reply["warnings"] if "manifest" in w]
        assert said == (
            f"Requirements manifest not read: {BGP}/old/old_requirements.yaml: "
            "Failed to load: while parsing a flow node"
        )

    async def test_a_closed_one_says_what_to_change(
        self, server_context, workspace, monkeypatch
    ):
        await server_context.get_model()
        deny_reading(monkeypatch, workspace / _OLDER)

        reply = await _call(
            server_context, "ivy_coverage", mode="stats", protocol="quic"
        )

        assert (
            f"Requirements manifest not read: {_OLDER}: Failed to load: "
            f"{workspace / _OLDER} cannot be read or entered. Change its permissions."
        ) in reply["warnings"]

    @pytest.mark.parametrize("held", ["", "requirements:\n", "requirements: {}\n"])
    async def test_one_that_lists_none_is_read(self, server_context, workspace, held):
        (workspace / _OLDER).write_text("rfc: RFC9000\n" + held)

        reply = await _call(
            server_context, "ivy_coverage", mode="stats", protocol="quic"
        )

        assert reply["total"] == 2
        assert not any("manifest" in w for w in reply.get("warnings", []))


class TestAnEntryThatIsNoMapping:
    """It is left out alone, and said to be."""

    @pytest.fixture
    def with_texts(self, workspace):
        """Add two entries that are only a text; returns what every reply says."""
        with open(workspace / _OLDER, "a") as older:
            older.write("  'rfc9000:8.9': a sentence\n  'rfc9000:8.10':\n")
        return (
            f"Requirement entries not read: {_OLDER}: rfc9000:8.9, rfc9000:8.10 are "
            "not mappings"
        )

    async def test_the_rest_counts_and_is_a_baseline(self, server_context, with_texts):
        app = create_mcp_app(server_context)

        async def coverage(mode):
            args = {"mode": mode, "protocol": "quic"}
            return json.loads(extract_text(await app.call_tool("ivy_coverage", args)))

        stats = await coverage("stats")

        assert stats["total"] == 3
        assert stats["warnings"].count(with_texts) == 1
        for mode in ("matrix", "gaps"):
            assert (await coverage(mode))["warnings"].count(with_texts) == 1
        assert (await coverage("diff"))["summary"].startswith("Coverage unchanged")

    async def test_one_is_named_as_one(self, server_context, workspace):
        with open(workspace / _OLDER, "a") as older:
            older.write("  'rfc9000:8.9': a sentence\n")

        summary = await _call(
            server_context, "ivy_visualize", mode="summary", protocol="quic"
        )

        assert summary["warnings"] == [
            f"Requirement entry not read: {_OLDER}: rfc9000:8.9 is not a mapping"
        ]

    async def test_a_long_list_of_them_is_cut(self, server_context, workspace):
        with open(workspace / _OLDER, "a") as older:
            older.writelines(f"  'x:{n}': a sentence\n" for n in range(9))

        summary = await _call(
            server_context, "ivy_visualize", mode="summary", protocol="quic"
        )

        assert summary["warnings"] == [
            f"Requirement entries not read: {_OLDER}: x:0, x:1, x:2, x:3, x:4 and 4 "
            "more are not mappings"
        ]

    async def test_a_name_of_several_lines_is_told_on_one(
        self, server_context, workspace
    ):
        with open(workspace / _OLDER, "a") as older:
            older.write('  "x\\n:1": a sentence\n')

        summary = await _call(
            server_context, "ivy_visualize", mode="summary", protocol="quic"
        )

        assert summary["warnings"] == [
            f"Requirement entry not read: {_OLDER}: x :1 is not a mapping"
        ]

    async def test_such_a_name_is_told_whole_where_no_requirement_is_listed(
        self, server_context, workspace
    ):
        rel = "protocol-testing/gone/gone_requirements.yaml"
        _write(workspace, rel, 'rfc: R\nrequirements:\n  "x\\n:1": a sentence\n')
        said = f"{rel}: x :1: requirement entry is not a mapping"

        stats = await _call(
            server_context, "ivy_coverage", mode="stats", protocol="gone"
        )
        gate = await _call(
            server_context,
            "ivy_quality",
            mode="gate",
            protocol="gone",
            gate_level="comprehensive",
        )

        assert said in stats["outcome"]["detail"]
        [check] = [c for c in gate["checks"] if c["check"] == "manifest_exists"]
        assert said in check["detail"]


class TestTheLanguageServer:
    """The editor's server and its tools read the folders its resolver excludes."""

    def _indexer(self, workspace):
        indexer = WorkspaceIndexer(
            str(workspace), NullParserAdapter(), _resolver(workspace)
        )
        indexer.index_workspace()
        return indexer

    def test_the_summary_request(self, workspace):
        with patch.object(IvyLanguageServer, "indexer", self._indexer(workspace)):
            summary = handle_model_summary_table(
                IvyLanguageServer(), {"protocolFilter": f"{QUIC}/"}
            )
        assert summary["totals"]["rfcTagsTotal"] == 3

    async def test_its_sidecar_before_the_server_has_a_resolver(self, workspace):
        """The folders are the workspace's from the first call, not none at all."""
        _write(workspace, f"{OLD}/old_types.ivy", "#lang ivy1.7\ntype t\n")
        marker = {"version": 3, "exclude_paths": [f"./{OLD}/"]}
        (workspace / ".ivyworkspace").write_text(json.dumps(marker))
        server = SimpleNamespace(
            indexer=None,
            semantic_model=None,
            workspace_context=None,
            initializing=True,
        )
        ctx = ToolContext.from_lsp_server(server)
        assert ctx.get_exclude_paths() == ()  # no root is known yet
        ctx.root = str(workspace)

        assert ctx.get_exclude_paths() == (OLD,)
        files = ctx.find_ivy_files(ctx.root)
        assert "old_types.ivy" not in _stems(files) and files
        info = await _call(ctx, "ivy_manifest", mode="info", protocol="quic")
        assert _stems(m["path"] for m in info["manifests"]) == ["older", "quic"]

        server.indexer = SimpleNamespace(
            resolver=IncludeResolver(str(workspace), exclude_paths=["other"]),
            workspace_root=str(workspace),
        )
        assert ctx.get_exclude_paths() == ("other",)

    def test_its_sidecar_in_a_checkout_around_the_workspace(self, tmp_path):
        """The launcher's root can be a PANTHER checkout, as the server's can."""
        inner = "panther/plugins/services/testers/panther_ivy"
        _write(tmp_path, f"{inner}/panther_ivy.py", "")
        for name in (f"{QUIC}/kept.ivy", f"{OLD}/gone.ivy"):
            _write(tmp_path, f"{inner}/{name}", "#lang ivy1.7\ntype t\n")
        marker = {"version": 3, "exclude_paths": [OLD]}
        _write(tmp_path, f"{inner}/.ivyworkspace", json.dumps(marker))
        ctx = ToolContext.from_lsp_server(
            SimpleNamespace(indexer=None, workspace_context=None)
        )
        ctx.root = str(tmp_path)

        assert ctx.get_exclude_paths() == (f"{inner}/{OLD}",)
        assert _stems(ctx.find_ivy_files(ctx.root)) == ["kept.ivy"]

    def test_its_sidecar_reads_the_setting_when_no_marker_excludes_a_folder(
        self, workspace, monkeypatch
    ):
        """As the server's set-up does for the resolver that it makes."""
        monkeypatch.setenv("IVY_LSP_EXCLUDE_PATHS", f"{OLD}/")
        reset_config()
        ctx = ToolContext.from_lsp_server(
            SimpleNamespace(indexer=None, workspace_context=None)
        )
        ctx.root = str(workspace)
        try:
            assert ctx.get_exclude_paths() == (OLD,)
        finally:
            monkeypatch.undo()
            reset_config()

    def test_a_server_before_its_set_up_excludes_nothing(self):
        assert IvyLanguageServer().exclude_paths == ()

    async def test_the_summary_tool_of_its_sidecar(self, workspace):
        server = SimpleNamespace(
            indexer=self._indexer(workspace),
            semantic_model=SemanticModel(),
            workspace_context=None,
            initializing=False,
        )
        ctx = ToolContext.from_lsp_server(server)

        summary = await _call(ctx, "ivy_visualize", mode="summary", protocol="quic")

        assert summary["totals"]["rfcTagsTotal"] == 3
