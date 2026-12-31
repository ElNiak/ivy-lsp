"""No include finds a file in a folder that is excluded below a protocol's link.

An excluded folder is named by its place below the link, ``protocol-testing/p/old``. A
walk of the workspace can meet it where the link leads, ``specs/p_src/old``.
"""

from __future__ import annotations

import os

import pytest

from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.workspace.detection import WorkspaceLayer
from tests.helpers.two_protocols import write_ivy_files

pytestmark = pytest.mark.unit

OLD = "protocol-testing/p/old"

#: The folders a server is told to search, relative to the root, and whether as a layer.
SEARCHED = {
    "whole-workspace": ([], False),
    "where-the-link-leads": (["specs"], False),
    "the-link": (["protocol-testing/p"], False),
    "layer-where-the-link-leads": (["specs"], True),
}


@pytest.fixture(params=["p", ""], ids=["one-protocol", "every-protocol"])
def workspace(tmp_path, request):
    """A workspace whose protocol ``p``, or every protocol, is a link; and its files."""
    root = tmp_path.resolve() / "ws"
    behind = "specs/p_src" if request.param else "specs/all/p"
    write_ivy_files(
        root,
        {
            f"{behind}/a.ivy": "include x\ninclude y\n",
            f"{behind}/deep/y.ivy": "",
            f"{behind}/old/x.ivy": "",
            f"{behind}/old/deeper/z.ivy": "",
            f"{behind}/older/v.ivy": "",
        },
    )
    if request.param:
        (root / "protocol-testing").mkdir()
        (root / "protocol-testing/p").symlink_to(root / behind)
    else:
        (root / "protocol-testing").symlink_to(root / "specs/all")
    return root, root / behind


@pytest.fixture
def make(workspace):
    """Return a maker of resolvers; each one's staging folder goes at the end."""
    made = []

    def make_one(where=(), layered=False, excluded=OLD):
        paths = list(where)
        layers = [WorkspaceLayer(id="all", include_paths=paths, priority=1)]
        resolver = IncludeResolver(
            str(workspace[0]),
            exclude_paths=[excluded],
            include_paths=None if layered else paths,
            workspace_layers=layers if layered else None,
        )
        made.append(resolver)
        resolver.create_staging_directory()
        if layered:
            resolver.build_layered_staging()
        return resolver

    yield make_one
    for resolver in made:
        resolver.cleanup_staging()


@pytest.mark.parametrize("where, layered", SEARCHED.values(), ids=SEARCHED.keys())
def test_no_include_finds_a_file_in_the_excluded_folder(
    where, layered, workspace, make
):
    _root, behind = workspace
    resolver = make(where, layered)

    kept = [str(behind / name) for name in ("a.ivy", "deep/y.ivy", "older/v.ivy")]
    assert resolver.find_all_ivy_files() == kept
    assert resolver.resolve("y", kept[0]) == kept[1]
    for name in ("x", "z"):
        assert resolver.resolve(name, kept[0]) is None


@pytest.mark.parametrize("where, layered", SEARCHED.values(), ids=SEARCHED.keys())
def test_the_excluded_folder_is_named_as_the_reason(where, layered, workspace, make):
    _root, behind = workspace
    resolver = make(where, layered)

    assert resolver.excluded_by(str(behind / "old/deeper/z.ivy")) == OLD
    assert resolver.excluded_by(str(behind / "older/v.ivy")) is None


def test_no_folder_is_the_reason_for_a_file_outside_the_searched_folders(
    workspace, make
):
    root, behind = workspace
    write_ivy_files(root, {"other/o.ivy": ""})

    resolver = make(["other"])

    assert resolver.excluded_by(str(behind / "old/x.ivy")) is None


def test_a_file_that_arrives_in_the_excluded_folder_moves_no_folder(workspace, make):
    """The walk does not read the folder, so a look finds nothing changed there."""
    _root, behind = workspace
    resolver = make()
    # A folder changed as the walk ran counts as changed: the second is well after.
    for folder, _names, _files in os.walk(behind):
        os.utime(folder, (1, 1))
    resolver.refresh_from_disk()
    assert not resolver.folders_moved()

    (behind / "old/new.ivy").write_text("#lang ivy1.7\n")

    assert not resolver.folders_moved()


def test_a_folder_behind_another_link_is_excluded_by_that_links_place(workspace, make):
    """``alias`` is no protocol's link: the place that it leads to does not count."""
    root, _behind = workspace
    write_ivy_files(root, {"vendor/w.ivy": ""})
    (root / "alias").symlink_to(root / "vendor")

    resolver = make(["alias"], excluded="vendor")

    assert resolver.find_all_ivy_files() == [str(root / "vendor/w.ivy")]
