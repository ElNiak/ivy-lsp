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
import tempfile

import pytest

from ivy_lsp.infra.utils import serialization

pytestmark = pytest.mark.unit

LOCK_NAME = ".build.lock"


def _boom(*_args, **_kwargs):
    raise OSError("disk full")


def _write_atomic():
    writer = getattr(serialization, "write_atomic", None)
    assert writer is not None, "serialization.write_atomic does not exist yet"
    return writer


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
        mask = serialization._UMASK
        target = tmp_path / "data.bin"

        _write_atomic()(str(target), b"x")

        assert stat.S_IMODE(target.stat().st_mode) == 0o666 & ~mask

    def test_the_mode_is_set_explicitly_not_inherited_from_mkstemp(
        self, tmp_path, monkeypatch
    ):
        """Mkstemp gives 0600; only an fchmod can produce a different mode."""
        monkeypatch.setattr(serialization, "_FILE_MODE", 0o640)
        target = tmp_path / "data.bin"

        _write_atomic()(str(target), b"x")

        assert stat.S_IMODE(target.stat().st_mode) == 0o640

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
        with caplog.at_level(logging.WARNING, logger=serialization._log.name):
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


class TestRoutedWritersAreAtomic:
    """The JSON index files and the workspace state go through the same writer."""

    def test_index_json_keeps_the_old_file_and_warns(
        self, tmp_path, monkeypatch, caplog
    ):
        from ivy_lsp.lsp import index_writer

        target = tmp_path / "symbols.json"
        target.write_text(json.dumps({"old": []}))

        monkeypatch.setattr("ivy_lsp.infra.utils.serialization.os.replace", _boom)
        with caplog.at_level(logging.WARNING, logger=index_writer.logger.name):
            index_writer._write_json(str(target), {"new": []})

        assert json.loads(target.read_text()) == {"old": []}
        assert _names(tmp_path) == {"symbols.json"}
        assert any(str(target) in r.getMessage() for r in caplog.records)

    def test_index_json_success_leaves_only_the_target(self, tmp_path):
        from ivy_lsp.lsp import index_writer

        target = tmp_path / "symbols.json"
        index_writer._write_json(str(target), {"a": [1]})

        assert json.loads(target.read_text()) == {"a": [1]}
        assert _names(tmp_path) == {"symbols.json"}

    def test_active_workspace_save_raises_and_keeps_the_old_state(
        self, tmp_path, monkeypatch
    ):
        from ivy_lsp.core.workspace.active_workspace import ActiveWorkspace

        target = tmp_path / ".ivy-workspace-state.json"
        ActiveWorkspace.cleared().save(str(target))
        old_text = target.read_text()

        monkeypatch.setattr("ivy_lsp.infra.utils.serialization.os.replace", _boom)
        with pytest.raises(OSError):
            ActiveWorkspace.cleared().save(str(target))

        assert target.read_text() == old_text
        assert _names(tmp_path) == {".ivy-workspace-state.json"}
