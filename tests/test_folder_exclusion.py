"""Every search of a workspace asks one place which folders it leaves out.

The include resolver's walk, the standalone MCP server's own walk, the search for
requirement manifests, the stored-index build and a caller with no resolver are
each asked about the same folders here, and must give one answer.
"""

from __future__ import annotations

import json
import logging
import os

import pytest

from ivy_lsp.core.compile_folder import prepare_compile_folder
from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.semantic.rfc_annotations import find_manifests
from ivy_lsp.core.workspace.context import WorkspaceContext
from ivy_lsp.core.workspace.detection import WorkspaceLayer, detect_ivy_workspace
from ivy_lsp.infra.utils import folder_exclusion
from ivy_lsp.infra.utils.folder_exclusion import (
    DEFAULT_EXCLUDE_DIRS,
    RESOLVER_EXCLUDE_DIRS,
    excluded_folder,
    resolver_skips,
    why_not_searched,
)
from ivy_lsp.lsp.index_builder import IndexBuilder
from ivy_lsp.mcp.server import McpServerState
from tests.helpers.mcp_helpers import extract_text, get_mcp_app
from tests.helpers.two_protocols import write_ivy_files

pytestmark = pytest.mark.unit

_MANIFEST = "rfc: RFC9000\nrequirements:\n  rfc9000:1: {text: t, level: MUST}\n"


def _relative(root, paths):
    return sorted(os.path.relpath(os.path.join(root, p), root) for p in paths)


def _both_walks(root, excluded, include_paths=()):
    """List the ``.ivy`` files as the resolver and as the standalone server do."""
    resolver = IncludeResolver(
        str(root), exclude_paths=list(excluded), include_paths=list(include_paths)
    )
    server = McpServerState(
        root=str(root),
        include_paths=list(include_paths),
        exclude_dirs=frozenset(excluded),
    )
    return (
        _relative(root, resolver.find_all_ivy_files()),
        _relative(root, server.find_ivy_files(str(root))),
    )


@pytest.fixture
def root(tmp_path):
    """The workspace root; pytest's own folder names are none the resolver skips."""
    return tmp_path.resolve()


@pytest.mark.parametrize("written", ["vendor", "./vendor", "{root}/vendor"])
@pytest.mark.parametrize("include_paths", [[], ["x", "vendor"]])
def test_a_folder_of_one_word_is_left_out_at_its_own_place_only(
    root, written, include_paths
):
    write_ivy_files(
        root,
        {name: "type t\n" for name in ("vendor/a.ivy", "x/vendor/b.ivy", "x/c.ivy")},
    )

    resolver, server = _both_walks(root, [written.format(root=root)], include_paths)

    assert resolver == server == ["x/c.ivy", "x/vendor/b.ivy"]


def test_a_folder_of_several_words_is_left_out_of_the_servers_own_walk(root):
    write_ivy_files(
        root, {name: "type t\n" for name in ("p/old/a.ivy", "p/older/b.ivy")}
    )

    assert _both_walks(root, ["p/old"]) == (["p/older/b.ivy"],) * 2


class TestAFolderThatOneMarkerExcludes:
    """One marker names it, and every reader of every protocol leaves it out."""

    OLD = "protocol-testing/quic/old"

    @pytest.fixture(params=["", "protocol-testing/quic", "protocol-testing/apt"])
    def workspace(self, root, request):
        """A workspace with a layer for quic; one of its markers excludes OLD."""
        layer = {"id": "quic", "include_paths": ["protocol-testing/quic"]}
        for place in ("", "protocol-testing/quic", "protocol-testing/apt"):
            marker = {"version": 3, "workspace_layers": [layer]}
            if place:
                marker["workspace_root_offset"] = "../.."
            if place == request.param:
                marker["exclude_paths"] = [self.OLD]
            (root / place).mkdir(parents=True, exist_ok=True)
            (root / place / ".ivyworkspace").write_text(json.dumps(marker))
        write_ivy_files(
            root,
            {
                f"{self.OLD}/b.ivy": "type t\n",
                "protocol-testing/quic/a.ivy": "type t\n",
                "protocol-testing/apt/c.ivy": "type t\n",
            },
        )
        return root

    def test_the_stored_index_of_the_folders_protocol(self, workspace):
        builder = IndexBuilder(str(workspace), detect_ivy_workspace(str(workspace)))
        summary = builder.build_protocol(str(workspace / "protocol-testing/quic"))
        assert (summary["status"], summary["files"]) == ("ok", 1)

        context = WorkspaceContext.load(str(workspace))
        index = context.protocol_indexes["quic"]
        assert index.manifest["exclude_paths"] == [self.OLD]
        assert index.staleness.status == "fresh"
        assert context.workspace_config.exclude_paths == [self.OLD]

    def test_a_protocol_excluded_whole_is_not_built(self, workspace):
        for marker in workspace.rglob(".ivyworkspace"):
            marker.write_text(marker.read_text().replace(self.OLD, "protocol-testing"))
        builder = IndexBuilder(str(workspace), detect_ivy_workspace(str(workspace)))
        quic = str(workspace / "protocol-testing/quic")
        assert not builder.finds_sources(quic)
        assert builder.build_protocol(quic)["status"] == "empty"

    def test_the_compile_folder(self, workspace):
        """Only a file that no marker excludes is in the layer, and needs its folder."""

        def failure(name):
            path = str(workspace / "protocol-testing/quic" / name)
            folder = prepare_compile_folder(path, path, "source_dir", None, None)
            folder.remove()
            return folder.failure

        assert "is in layer quic" in failure("a.ivy")
        assert failure("old/b.ivy") is None

    async def test_the_mcp_server_that_no_one_gave_a_configuration(self, workspace):
        app = get_mcp_app(str(workspace))
        reply = await app.call_tool("ivy_status", {"mode": "health"})
        assert json.loads(extract_text(reply))["workspace_files"] == 2


class TestAFolderInAnotherLetterCase:
    """The comparison is exact, on every disk; one warning says what was missed."""

    @pytest.fixture
    def workspace(self, root):
        write_ivy_files(root, {"p/old/a.ivy": "type t\n", "p/b.ivy": "type t\n"})
        return root

    def _warnings(self, caplog):
        return [r.getMessage() for r in caplog.records if "letter case" in r.message]

    @pytest.mark.parametrize("written", ["p/Old", "./P/old/", "{root}/p/OLD"])
    def test_it_is_searched_and_named_once(self, workspace, caplog, written):
        written = written.format(root=workspace)
        for _ in range(2):
            walks = _both_walks(workspace, [written, f"./{written}"])
        assert walks == (["p/b.ivy", "p/old/a.ivy"],) * 2

        [warning] = self._warnings(caplog)
        assert f"the folder {workspace / 'p/old'}," in warning

    @pytest.mark.parametrize("written", ["p/old", "p/ol", "Q", "p/B.ivy", "../P"])
    def test_no_warning_without_a_folder_that_was_missed(
        self, workspace, caplog, written
    ):
        """There as written, no such folder, a file's name, outside the workspace."""
        (workspace.parent / "p").mkdir(exist_ok=True)
        _both_walks(workspace, [written])
        assert self._warnings(caplog) == []

    def test_a_folder_made_later_is_named_then(self, workspace, caplog):
        """A server runs for days: the look is not kept, only the warning is."""
        _both_walks(workspace, ["q/Old"])
        assert self._warnings(caplog) == []
        (workspace / "q" / "old").mkdir(parents=True)
        for _ in range(2):
            _both_walks(workspace, ["q/Old"])
        assert len(self._warnings(caplog)) == 1

    def test_a_folder_that_is_there_as_written_needs_no_warning(
        self, workspace, caplog, monkeypatch
    ):
        """On a disk that tells letter case apart both can be there."""
        listdir = os.listdir

        def lists_both(folder="."):
            names = listdir(folder)
            return names + ["Old"] if "old" in names and "Old" not in names else names

        monkeypatch.setattr(os, "listdir", lists_both)
        _both_walks(workspace, ["p/Old"])
        assert self._warnings(caplog) == []


class TestAnExcludeThatNamesTheWorkspace:
    """The workspace itself, or a folder above it, is refused with one warning."""

    @pytest.fixture
    def workspace(self, root):
        write_ivy_files(root, {"p/a.ivy": "type t\n"})
        (root / "p" / "p_requirements.yaml").write_text(_MANIFEST)
        return root

    @pytest.mark.parametrize("include_paths", [[], ["p"]])
    @pytest.mark.parametrize("written", [".", "./", "..", "../..", "{root}", "{up}"])
    def test_it_excludes_nothing_from_any_search(
        self, workspace, caplog, written, include_paths
    ):
        written = written.format(root=workspace, up=workspace.parent)

        with caplog.at_level(logging.WARNING, logger=folder_exclusion.__name__):
            walks = _both_walks(workspace, [written], include_paths)
            resolver = IncludeResolver(str(workspace), exclude_paths=[written])
            by_hand = excluded_folder(
                str(workspace / "p/a.ivy"), str(workspace), [""], [written]
            )

        assert walks == (["p/a.ivy"],) * 2
        assert resolver.exclude_paths == ()
        assert by_hand is None
        assert len(find_manifests(str(workspace), exclude_paths=())) == 1
        [warning] = [r.getMessage() for r in caplog.records]
        assert warning.startswith(f"exclude_paths names {written!r}, which is ")

    def test_a_workspace_named_by_a_link_is_known_too(self, workspace):
        link = workspace.parent / f"{workspace.name}_link"
        link.symlink_to(workspace)

        for named, written in ((link, workspace), (workspace, link)):
            resolver = IncludeResolver(str(named), exclude_paths=[str(written)])
            assert resolver.exclude_paths == ()

    def test_a_folder_that_only_starts_with_dots_is_excluded(self, workspace):
        write_ivy_files(workspace, {"..odd/b.ivy": "type t\n"})

        assert _both_walks(workspace, ["..odd"]) == (["p/a.ivy"],) * 2

    def test_a_link_that_leads_above_is_excluded_by_its_own_place(self, workspace):
        (workspace / "up").symlink_to(workspace.parent)
        resolver = IncludeResolver(str(workspace), exclude_paths=["up"])

        assert resolver.exclude_paths == ("up",)


class TestTheSkippedNames:
    def test_the_resolver_skips_every_name_the_other_searches_skip(self):
        assert RESOLVER_EXCLUDE_DIRS > DEFAULT_EXCLUDE_DIRS
        assert all(resolver_skips(name) for name in RESOLVER_EXCLUDE_DIRS)

    @pytest.mark.parametrize("name", ["pytest-3", "pytest-of-me"])
    def test_the_resolver_skips_the_folders_pytest_makes(self, name):
        assert resolver_skips(name)
        assert not resolver_skips("pytest")

    def test_the_readme_names_them_all(self):
        """The two lists of the README's section on excluded folders."""
        readme = os.path.join(
            os.path.dirname(folder_exclusion.__file__), os.pardir, os.pardir
        )
        with open(os.path.join(readme, "README.md"), encoding="utf-8") as file:
            section = file.read().split("### Two-Layer Directory Exclusion")[1]
        layer_one, rest = section.split("**Layer 2")
        for name in RESOLVER_EXCLUDE_DIRS:
            assert f"`{name}`" in layer_one
        for name in DEFAULT_EXCLUDE_DIRS:
            assert f"`{name}`" in rest


class TestWhyAFolderIsNotSearched:
    @pytest.mark.parametrize(
        ("folder", "why"),
        [
            ("protocol-testing/quic", None),
            ("protocol-testing/buildx", None),
            ("protocol-testing/test", None),
            ("protocol-testing/build", "every search skips a folder named build"),
            ("a/dist/quic", "every search skips a folder named dist"),
            ("protocol-testing/old", "the project excludes protocol-testing/old"),
            ("protocol-testing/old/x", "the project excludes protocol-testing/old"),
            ("protocol-testing/older", None),
        ],
    )
    def test_the_reason_names_the_name_or_the_folder(self, root, folder, why):
        excluded = ["", "protocol-testing/old"]
        assert why_not_searched(folder, str(root), excluded) == why

    def test_an_excluded_folder_may_be_written_in_full(self, root):
        excluded = str(root / "old")
        why = why_not_searched("old", str(root), [excluded])
        assert why == f"the project excludes {excluded}"


class TestALinkedFolder:
    """A folder below a link is left out by its place in the workspace alone."""

    @pytest.fixture
    def workspace(self, root):
        write_ivy_files(
            root,
            {f"specs/quic/{name}": "type t\n" for name in ("a.ivy", "old/b.ivy")},
        )
        (root / "protocol-testing").mkdir()
        (root / "protocol-testing/quic").symlink_to(root / "specs/quic")
        return root

    @pytest.mark.parametrize("layered", [True, False])
    @pytest.mark.parametrize(
        "excluded, named",
        [
            ("protocol-testing/quic/old", "protocol-testing/quic/old"),
            ("specs/quic/old", None),
            ("protocol-testing/quic", "protocol-testing/quic"),
        ],
    )
    def test_the_walk_and_the_reason_for_it_agree(
        self, workspace, excluded, named, layered
    ):
        paths = ["protocol-testing/quic"]
        layers = [WorkspaceLayer(id="quic", include_paths=paths, priority=1)]
        resolver = IncludeResolver(
            str(workspace),
            exclude_paths=[excluded],
            include_paths=None if layered else paths,
            workspace_layers=layers if layered else None,
        )
        resolver.create_staging_directory()
        old = str(workspace / "specs/quic/old/b.ivy")

        assert resolver.excluded_by(old) == named
        assert (old in resolver.find_all_ivy_files()) is (named is None)
        resolver.cleanup_staging()

    def test_a_folder_whose_name_is_skipped_is_named_by_its_place(self, workspace):
        file = workspace / "specs/quic/doc/c.ivy"

        assert (
            excluded_folder(str(file), str(workspace), ["protocol-testing/quic"], [])
            == "protocol-testing/quic/doc"
        )

    def test_a_walk_of_a_folder_named_through_a_link_leaves_it_out(self, root):
        """The caller's names stay; the folder is looked for at its place."""
        workspace, link = root / "ws", root / "link"
        write_ivy_files(
            workspace,
            {name: "type t\n" for name in ("p/a.ivy", "p/old/b.ivy", "q/old/c.ivy")},
        )
        link.symlink_to(workspace)
        for named in (link, workspace):
            resolver = IncludeResolver(str(named), exclude_paths=["p/old"])
            for start in (link, workspace):
                assert resolver.find_all_ivy_files(root=str(start / "p")) == [
                    str(start / "p/a.ivy")
                ]
                assert resolver.find_all_ivy_files(root=str(start / "q")) == [
                    str(start / "q/old/c.ivy")
                ]

    def test_a_requirement_list_is_found_below_a_linked_protocol_folder(
        self, workspace
    ):
        """Once, however many links lead to the folder, and not when it is excluded."""
        for folder in ("specs/quic", "specs/quic/old"):
            (workspace / folder / "q_requirements.yaml").write_text(_MANIFEST)
        (workspace / "protocol-testing/second").symlink_to(workspace / "specs/quic")

        def found(*excluded):
            return _relative(
                workspace, find_manifests(str(workspace), exclude_paths=excluded)
            )

        own = "protocol-testing/quic/q_requirements.yaml"
        old = "protocol-testing/quic/old/q_requirements.yaml"
        assert found() == [old, own]
        assert found("protocol-testing/quic/old") == [own]
        assert found("specs/quic/old") == [old, own]
        assert found("protocol-testing/quic") == []
