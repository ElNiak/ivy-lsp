"""Engine Landing ticket 13 (map #9 ticket 03 ruling 1): one shared atomic writer.

A cache artifact used to be opened at its final path and truncated, so a killed
process or a concurrent reader saw a partial file. The shared writer writes a
temp file in the target's directory and ``os.replace``-es it into place. These
tests pin the same two properties ``tests/test_readback_record.py`` pins for its
own private helper: a failed write leaves the previous file byte-identical, and
leaves no temp residue.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import pickle
import stat
import subprocess
import sys
import tempfile

import pytest

from ivy_lsp.infra.utils import serialization
from tests.helpers.mcp_child import ivy_lsp_root

pytestmark = pytest.mark.unit

LOCK_NAME = ".build.lock"
_WRITER_LOGGER = "ivy_lsp.infra.utils.serialization"


def _boom(*_args, **_kwargs):
    raise OSError("disk full")


def _write_atomic():
    writer = getattr(serialization, "write_atomic", None)
    assert writer is not None, "serialization.write_atomic does not exist yet"
    return writer


def _mode(path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _names(directory) -> set[str]:
    return {p.name for p in directory.iterdir()}


class TestWriteAtomicBytes:
    def test_success_leaves_only_the_target(self, tmp_path):
        target = tmp_path / "data.bin"
        _write_atomic()(str(target), b"\x00\x01payload")

        assert target.read_bytes() == b"\x00\x01payload"
        assert _names(tmp_path) == {"data.bin"}

    def test_str_data_is_encoded(self, tmp_path):
        target = tmp_path / "data.txt"
        _write_atomic()(str(target), "héllo")

        assert target.read_bytes() == "héllo".encode("utf-8")

    def test_a_failed_write_leaves_the_old_bytes_intact(self, tmp_path, monkeypatch):
        target = tmp_path / "data.bin"
        target.write_bytes(b"old contents")
        writer = _write_atomic()

        monkeypatch.setattr("ivy_lsp.infra.utils.serialization.os.replace", _boom)
        with pytest.raises(OSError, match="disk full"):
            writer(str(target), b"new contents")

        assert target.read_bytes() == b"old contents"

    def test_a_failed_write_leaves_no_temp_file_behind(self, tmp_path, monkeypatch):
        target = tmp_path / "data.bin"
        target.write_bytes(b"old contents")
        writer = _write_atomic()

        monkeypatch.setattr("ivy_lsp.infra.utils.serialization.os.replace", _boom)
        with pytest.raises(OSError):
            writer(str(target), b"new contents")

        assert _names(tmp_path) == {"data.bin"}

    def test_a_failed_first_write_leaves_the_directory_empty(
        self, tmp_path, monkeypatch
    ):
        writer = _write_atomic()

        monkeypatch.setattr("ivy_lsp.infra.utils.serialization.os.replace", _boom)
        with pytest.raises(OSError):
            writer(str(tmp_path / "data.bin"), b"new contents")

        assert list(tmp_path.iterdir()) == []


class TestWriteAtomicEdges:
    def test_the_file_gets_the_mode_a_plain_open_would(self, tmp_path):
        plain = tmp_path / "plain.bin"
        plain.write_bytes(b"x")
        target = tmp_path / "data.bin"

        _write_atomic()(str(target), b"x")

        assert _mode(target) == _mode(plain)

    @pytest.mark.parametrize(
        "umask, mode", [(0o027, 0o640), (0o002, 0o664)], ids=["027", "002"]
    )
    def test_the_mode_is_set_explicitly_not_inherited_from_mkstemp(
        self, tmp_path, umask, mode
    ):
        """``mkstemp`` gives 0600 whatever the umask; the writer follows the umask."""
        target = tmp_path / "data.bin"
        script = (
            "import os, sys\n"
            f"os.umask({umask})\n"
            "from ivy_lsp.infra.utils.serialization import write_atomic\n"
            "write_atomic(sys.argv[1], b'x')\n"
        )

        subprocess.run(
            [sys.executable, "-c", script, str(target)],
            env={**os.environ, "PYTHONPATH": ivy_lsp_root()},
            check=True,
            timeout=60,
        )

        assert _mode(target) == mode

    def test_a_failed_directory_fsync_after_the_rename_only_warns(
        self, tmp_path, monkeypatch, caplog
    ):
        target = tmp_path / "data.bin"
        target.write_bytes(b"old")
        real_open = os.open

        def _fail_on_the_directory(path, flags, *args, **kwargs):
            if str(path) == str(tmp_path):
                raise OSError("directory fsync refused")
            return real_open(path, flags, *args, **kwargs)

        monkeypatch.setattr(
            "ivy_lsp.infra.utils.serialization.os.open", _fail_on_the_directory
        )
        with caplog.at_level(logging.WARNING, logger=_WRITER_LOGGER):
            _write_atomic()(str(target), b"new")

        assert target.read_bytes() == b"new"
        assert _names(tmp_path) == {"data.bin"}
        assert any(
            str(tmp_path) in r.getMessage() and "refused" in r.getMessage()
            for r in caplog.records
        )

    def test_a_failing_fdopen_closes_the_fd_and_leaves_no_temp_file(
        self, tmp_path, monkeypatch
    ):
        opened = []
        real_mkstemp = tempfile.mkstemp

        def _record(*args, **kwargs):
            fd, name = real_mkstemp(*args, **kwargs)
            opened.append(fd)
            return fd, name

        monkeypatch.setattr(
            "ivy_lsp.infra.utils.serialization.tempfile.mkstemp", _record
        )
        monkeypatch.setattr("ivy_lsp.infra.utils.serialization.os.fdopen", _boom)

        with pytest.raises(OSError, match="disk full"):
            _write_atomic()(str(tmp_path / "data.bin"), b"x")

        assert list(tmp_path.iterdir()) == []
        with pytest.raises(OSError):
            os.fstat(opened[0])  # EBADF: the fd was closed


class TestWriteLockedPickleIsAtomic:
    """``write_locked_pickle`` serialises the gzip pickle through the writer."""

    def test_success_leaves_the_target_and_the_lock_only(self, tmp_path):
        logger = logging.getLogger("test_atomic_pickle")

        wrote = serialization.write_locked_pickle(
            str(tmp_path), "model.pickle.gz", {"k": [1, 2, 3]}, logger
        )

        assert wrote is True
        assert _names(tmp_path) == {"model.pickle.gz", LOCK_NAME}
        with gzip.open(str(tmp_path / "model.pickle.gz"), "rb") as f:
            assert pickle.load(f) == {"k": [1, 2, 3]}  # noqa: S301

    def test_a_failed_write_leaves_the_old_pickle_byte_identical(
        self, tmp_path, monkeypatch
    ):
        target = tmp_path / "model.pickle.gz"
        with gzip.open(str(target), "wb") as f:
            pickle.dump({"old": True}, f)
        old_bytes = target.read_bytes()
        logger = logging.getLogger("test_atomic_pickle")

        monkeypatch.setattr("ivy_lsp.infra.utils.serialization.os.replace", _boom)
        serialization.write_locked_pickle(
            str(tmp_path), "model.pickle.gz", {"new": True}, logger
        )

        assert target.read_bytes() == old_bytes

    def test_a_failed_write_leaves_no_temp_file_behind(self, tmp_path, monkeypatch):
        target = tmp_path / "model.pickle.gz"
        target.write_bytes(b"old")
        logger = logging.getLogger("test_atomic_pickle")

        monkeypatch.setattr("ivy_lsp.infra.utils.serialization.os.replace", _boom)
        serialization.write_locked_pickle(
            str(tmp_path), "model.pickle.gz", {"new": True}, logger
        )

        assert _names(tmp_path) <= {"model.pickle.gz", LOCK_NAME}


def _write_index(index_dir, name):
    from ivy_lsp.lsp.index_writer import write_index_artifacts

    write_index_artifacts(
        index_dir=str(index_dir),
        manifest={"protocol": name},
        symbols_map={name: []},
        includes_map={},
        includes_raw={},
        exports_map={},
        requirements_map={},
    )


class TestRoutedWritersAreAtomic:
    """The JSON index files and the workspace state go through the same writer."""

    def test_a_stored_index_keeps_every_old_file_and_says_why(
        self, tmp_path, monkeypatch
    ):
        from ivy_lsp.lsp import index_writer

        _write_index(tmp_path, "old")
        before = {name: (tmp_path / name).read_bytes() for name in _names(tmp_path)}

        monkeypatch.setattr("ivy_lsp.infra.utils.serialization.os.replace", _boom)
        with pytest.raises(index_writer.IndexNotWritten, match="symbols.json: "):
            _write_index(tmp_path, "new")

        assert _names(tmp_path) == set(before)
        assert {name: (tmp_path / name).read_bytes() for name in before} == before

    def test_a_stored_index_leaves_only_its_files(self, tmp_path):
        _write_index(tmp_path, "a")

        assert json.loads((tmp_path / "symbols.json").read_text()) == {"a": []}
        assert _names(tmp_path) == {
            "symbols.json",
            "includes.json",
            "includes_raw.json",
            "exports.json",
            "requirements.json",
            "manifest.json",
        }

    def test_active_workspace_save_raises_and_keeps_the_old_state(
        self, tmp_path, monkeypatch
    ):
        from ivy_lsp.core.workspace.active_workspace import ActiveWorkspace

        target = tmp_path / "workspace.json"
        ActiveWorkspace.cleared().save(str(target))
        old_text = target.read_text()

        monkeypatch.setattr("ivy_lsp.infra.utils.serialization.os.replace", _boom)
        with pytest.raises(OSError):
            ActiveWorkspace.cleared().save(str(target))

        assert target.read_text() == old_text
        assert _names(tmp_path) == {"workspace.json"}
