"""An answer that names many files reads the workspace's links once."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from lsprotocol import types as lsp

from ivy_lsp.lsp.client_address import at_client_addresses
from tests.helpers.two_protocols import write_ivy_files

pytestmark = pytest.mark.unit


@pytest.fixture
def linked(tmp_path):
    """A server on a workspace whose protocol ``p`` is a link; where it leads."""
    root = tmp_path.resolve() / "ws"
    far = root.parent / "far"
    write_ivy_files(far, {f"f{n}.ivy": "" for n in range(20)})
    (root / "protocol-testing").mkdir(parents=True)
    (root / "protocol-testing/p").symlink_to(far)
    workspace = SimpleNamespace(folders={}, root_path=str(root))
    return SimpleNamespace(workspace_root=str(root), workspace=workspace), far


@pytest.fixture
def followed(linked, monkeypatch):
    """Each time that the link was followed to see where it leads."""
    link = os.path.join(linked[0].workspace_root, "protocol-testing/p")
    realpath, times = os.path.realpath, []

    def follow(path, **kwargs):
        times.extend([path] if str(path) == link else [])
        return realpath(path, **kwargs)

    monkeypatch.setattr(os.path, "realpath", follow)
    return times


def _locations(folder: Path, count: int) -> list[lsp.Location]:
    start = lsp.Range(lsp.Position(0, 0), lsp.Position(0, 1))
    files = [folder / f"f{number}.ivy" for number in range(count)]
    return [lsp.Location(file.as_uri(), start) for file in files]


def test_an_answer_of_many_files_follows_the_link_once(linked, followed):
    server, far = linked

    placed = at_client_addresses(server, _locations(far, 20), None)

    below = Path(server.workspace_root) / "protocol-testing/p"
    assert placed == _locations(below, 20)
    assert len(followed) == 1


def test_each_answer_reads_where_the_link_leads_now(linked, followed):
    server, far = linked
    at_client_addresses(server, _locations(far, 1), None)
    link = Path(server.workspace_root) / "protocol-testing/p"
    link.unlink()

    assert at_client_addresses(server, _locations(far, 1), None) == _locations(far, 1)


def test_an_answer_that_names_no_file_follows_no_link(linked, followed):
    server, _far = linked

    for answer in (None, [], lsp.WorkspaceEdit(changes={})):
        assert at_client_addresses(server, answer, None) == answer
    assert followed == []
