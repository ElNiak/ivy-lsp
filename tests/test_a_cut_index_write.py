"""An index whose write was cut or failed is never fresh beside other content."""

from __future__ import annotations

import contextlib
import errno
import gzip
import json
import os
from pathlib import Path

import pytest

from ivy_lsp.core.workspace.context import WorkspaceContext
from ivy_lsp.core.workspace.detection import detect_ivy_workspace
from ivy_lsp.infra.utils import serialization
from ivy_lsp.lsp import index_builder
from ivy_lsp.lsp.index_builder import INDEX_FORMAT_VERSION, IndexBuilder, cli_index

pytestmark = pytest.mark.unit

OLD, NEW = "#lang ivy1.7\ntype old_t\n", "#lang ivy1.7\ntype new_t\n"
KEPT = "The stored index from before is kept, if there was one."


class _Cut(BaseException):
    """The end of the process: no handler of an error sees it."""


def _builder(root, force=False) -> IndexBuilder:
    return IndexBuilder(str(root), detect_ivy_workspace(str(root)), force=force)


def _status(root) -> str:
    folder = root / "protocol-testing/p"
    return _builder(root).check_status(str(folder))["status"]


def _types(root) -> set[str]:
    """The types that the rows and the model of ``p``'s stored index name."""
    index = root / "protocol-testing/p/.ivy-index"
    found = set()
    for stored in (
        (index / "symbols.json").read_bytes(),
        gzip.decompress((index / "semantic_model.pickle.gz").read_bytes()),
    ):
        found |= {name for name in ("old_t", "new_t") if name.encode() in stored}
    return found


def _files(root) -> dict[str, bytes]:
    index = root / "protocol-testing/p/.ivy-index"
    return {
        str(path.relative_to(index)): path.read_bytes()
        for path in index.rglob("*")
        if path.is_file()
    }


def _source(root, text: str, back: bool = False) -> Path:
    source = root / "protocol-testing/p/p.ivy"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(text)
    if back:
        os.utime(source, (1_000_000_000,) * 2)
    return source


def _build_cut_after(root, renames: int, force: bool, monkeypatch) -> bool:
    """Build ``p``, and cut the build after *renames* files got their name.

    Each file is renamed when it is whole, and again when it takes its place.
    """
    rename, left = os.replace, [renames]

    def rename_or_cut(*args, **kwargs):
        if not left[0]:
            raise _Cut
        left[0] -= 1
        rename(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", rename_or_cut)
        try:
            _builder(root, force).build_protocol(str(root / "protocol-testing/p"))
        except _Cut:
            return True
    return False


@pytest.mark.parametrize(
    "case", ["changed", "changed-and-back", "forced", "first", "of-an-older-format"]
)
def test_an_index_cut_at_any_file_is_never_fresh_beside_other_content(
    case, tmp_path, monkeypatch
):
    kept = lost = 0
    for renames in range(50):
        root = tmp_path.resolve() / f"cut_after_{renames}"
        _source(root, OLD, back=True)
        folder = root / "protocol-testing/p"
        if case != "first":
            _builder(root).build_protocol(str(folder))
        manifest = folder / ".ivy-index/manifest.json"
        if case.startswith("changed"):
            _source(root, NEW)
        elif case == "of-an-older-format":
            stored = json.loads(manifest.read_text())
            assert stored["version"] == INDEX_FORMAT_VERSION
            manifest.write_text(
                json.dumps({**stored, "version": INDEX_FORMAT_VERSION - 1})
            )

        if not _build_cut_after(root, renames, case == "forced", monkeypatch):
            break
        if case == "changed-and-back":
            _source(root, OLD, back=True)

        where = f"cut after {renames} files"
        if manifest.exists():
            kept += 1
            assert _types(root) == {"old_t"}, where
        else:
            lost += 1
            assert WorkspaceContext.load(str(root)).protocol_indexes == {}, where
        whole = manifest.exists() and case in ("changed-and-back", "forced")
        assert (_status(root) == "fresh") == whole, where

        built = [one["status"] for one in _builder(root).build_all()]
        assert built == ["skipped_fresh" if whole else "ok"], where
        assert _types(root) == {"new_t" if case == "changed" else "old_t"}, where
    assert lost > 5, "the build was cut at each file that takes its place"
    assert kept > 5 or case == "first", "and at each one that was not in its place yet"
    assert _status(root) == "fresh"


# --- a write that fails ---


@pytest.fixture
def full_disk(monkeypatch):
    """Let the writes that *full* chooses by their number and file fail."""

    @contextlib.contextmanager
    def fill(full):
        write, count = serialization.write_atomic_stream, [0]

        def write_or_fail(path, *args, **kwargs):
            count[0] += 1
            if full(count[0], os.path.basename(path)):
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
            write(path, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(serialization, "write_atomic_stream", write_or_fail)
            yield

    return fill


@pytest.fixture
def root(tmp_path):
    """A workspace whose protocol ``p`` has an index and a source that changed."""
    root = tmp_path.resolve()
    _source(root, OLD, back=True)
    _builder(root).build_protocol(str(root / "protocol-testing/p"))
    _source(root, NEW)
    return root


_FULL = {
    "each": lambda number, _file: True,
    "the-first-four": lambda number, _file: number <= 4,
    "all-after-the-sixth": lambda number, _file: number > 6,
    "a-model-alone": lambda _number, file: file == "requirement_graph.pickle.gz",
    "the-manifest-alone": lambda _number, file: file == "manifest.json",
}
_FIRST_LOST = {
    "each": "symbols.json",
    "the-first-four": "symbols.json",
    "all-after-the-sixth": "library_contributions.json",
    "a-model-alone": "requirement_graph.pickle.gz",
    "the-manifest-alone": "manifest.json",
}


@pytest.mark.parametrize("full", _FULL)
def test_a_build_on_a_full_disk_fails_and_keeps_the_index(full, root, full_disk):
    folder = str(root / "protocol-testing/p")
    before = _files(root)
    with full_disk(_FULL[full]):
        summary = _builder(root).build_protocol(folder)

    assert summary["status"] == "failed"
    assert summary["errors"] == [
        f"The index was not written. {_FIRST_LOST[full]}: No space left on device. "
        f"{KEPT}"
    ]
    assert (summary["files"], summary["files_available"]) == (0, 1)
    assert _files(root) == before
    assert _status(root) == "stale_major"
    assert _types(root) == {"old_t"}

    assert _builder(root).build_protocol(folder)["status"] == "ok"
    assert (_status(root), _types(root)) == ("fresh", {"new_t"})


def test_a_first_build_on_a_full_disk_leaves_no_file(tmp_path, full_disk):
    root = tmp_path.resolve()
    _source(root, OLD)
    with full_disk(_FULL["the-manifest-alone"]):
        [summary] = _builder(root).build_all()
    assert summary["status"] == "failed"
    assert list((root / "protocol-testing/p/.ivy-index").iterdir()) == []
    assert _status(root) == "stale_major"


@pytest.mark.parametrize("lost", ["requirements.json", "manifest.json"])
def test_an_index_that_is_not_put_in_place_is_gone_and_said_to_be(
    lost, root, monkeypatch
):
    index = root / "protocol-testing/p/.ivy-index"
    rename = os.replace

    def rename_or_fail(source, target):
        if str(target) == str(index / lost):
            raise PermissionError(errno.EPERM, os.strerror(errno.EPERM))
        rename(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", rename_or_fail)
        summary = _builder(root).build_protocol(str(index.parent))
    assert summary["status"] == "failed"
    assert summary["errors"] == [
        f"The index was not written. {lost}: Operation not permitted. No index is "
        "stored now."
    ]
    assert not (index / "manifest.json").exists()
    assert not [path for path in index.iterdir() if path.is_dir()]
    assert _status(root) == "stale_major"
    assert _builder(root).build_protocol(str(index.parent))["status"] == "ok"
    assert (_status(root), _types(root)) == ("fresh", {"new_t"})


def test_a_model_that_was_not_built_leaves_no_older_one(root, monkeypatch):
    """A build goes on without its model; the one from before is of other sources."""
    from ivy_lsp.core.semantic import model_builder

    def refuse(*_args, **_kwargs):
        raise ValueError("no model")

    with monkeypatch.context() as patch:
        patch.setattr(model_builder, "build_semantic_model", refuse)
        summary = _builder(root).build_protocol(str(root / "protocol-testing/p"))
    assert summary["status"] == "ok"
    assert _status(root) == "fresh"
    stored = WorkspaceContext.load(str(root)).protocol_indexes["p"]
    assert stored.semantic_model is None
    assert stored.requirement_graph is not None


@pytest.mark.parametrize("asked", ["one", "all"])
def test_the_command_ends_with_an_error_code(
    asked, root, full_disk, monkeypatch, capsys
):
    monkeypatch.chdir(root)
    monkeypatch.setattr(index_builder, "default_workers", lambda: 1)
    folder = str(root / "protocol-testing/p")
    with full_disk(_FULL["each"]):
        assert cli_index(["--all"] if asked == "all" else [folder]) == 1
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "failed"
    assert "symbols.json: No space left on device" in summary["errors"][0]
