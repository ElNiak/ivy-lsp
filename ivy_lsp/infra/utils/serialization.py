"""Serialization utilities for ivy-lsp."""

import fcntl
import gzip
import logging
import os
import pickle
import tempfile
import time
from typing import IO, Any, Callable, Union

_log = logging.getLogger(__name__)

# How long ``write_locked_pickle`` waits for ``.build.lock`` before it skips
# the write. A module constant so tests can shrink it.
BUILD_LOCK_TIMEOUT_S = 30.0

_LOCK_POLL_S = 0.05


def _process_umask() -> int:
    """Read the process umask (``os.umask`` can only be read by setting it)."""
    mask = os.umask(0)
    os.umask(mask)
    return mask


# Read once at import: os.umask is process-global, so flipping it per write would
# open a window where another thread creates files with umask 0.
_UMASK = _process_umask()

# What a plain ``open(path, "w")`` would give: mkstemp alone would leave 0600.
_FILE_MODE = 0o666 & ~_UMASK


def _fsync_directory(parent: str) -> None:
    """Flush a directory entry after a rename; a failure only warns.

    The file has already landed by the time this runs, so reporting the write
    as failed would be wrong.
    """
    try:
        dir_fd = os.open(parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError as exc:
        _log.warning("Could not fsync directory %s after a rename: %s", parent, exc)


def write_atomic_stream(
    path: str,
    write_fn: Callable[[IO[Any]], object],
    *,
    mode: str = "wb",
    encoding: Union[str, None] = None,
) -> None:
    """Write *path* through a same-directory temp file and an atomic rename.

    ``open(path, "w")`` truncates before the bytes land, so a killed process,
    a full disk or a serialisation error left a partial file, and a concurrent
    reader could see one. Placing the temp file in the target's directory
    keeps the rename on one filesystem, which is what makes it atomic.

    Args:
        path: Destination file. Its directory must already exist.
        write_fn: Called once with the open temp file; writes the content.
        mode: ``"wb"`` (default) or ``"w"``.
        encoding: Text encoding, used only with ``mode="w"``.

    Raises:
        OSError: If the temp file cannot be written or renamed. Any exception
            from *write_fn* propagates too. The temp file is removed and the
            previous *path* is left untouched in every failure case. A failed
            directory fsync after the rename only logs a WARNING: the file
            has landed.
    """
    parent = os.path.dirname(os.path.abspath(path))
    fd, tmp_name = tempfile.mkstemp(
        dir=parent, prefix="." + os.path.basename(path) + ".", suffix=".tmp"
    )
    try:
        try:
            f = os.fdopen(fd, mode, encoding=encoding)
        except BaseException:
            os.close(fd)
            raise
        with f:
            os.fchmod(f.fileno(), _FILE_MODE)
            write_fn(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    # The rename lives in the directory entry; without this a crash can leave
    # it pointing at the unlinked temp inode.
    _fsync_directory(parent)


def write_atomic(
    path: str, data: Union[bytes, str], *, encoding: str = "utf-8"
) -> None:
    """Atomically replace *path* with *data*; see :func:`write_atomic_stream`.

    Args:
        path: Destination file. Its directory must already exist.
        data: Bytes are written as is; a string is encoded with *encoding*.
        encoding: Encoding for a string *data*.

    Raises:
        OSError: If the write or the rename fails; *path* keeps its old bytes.
    """
    payload = data.encode(encoding) if isinstance(data, str) else data

    def _write(f: IO[Any]) -> None:
        f.write(payload)

    write_atomic_stream(path, _write)


def _read_holder_pid(lock_fd: int) -> str:
    """Return the pid recorded in the lock file, or ``"unknown"``."""
    try:
        recorded = os.pread(lock_fd, 32, 0).decode("ascii", "replace").strip()
    except OSError as exc:
        return f"unknown ({exc})"
    return recorded or "unknown"


def write_locked_pickle(
    index_dir: str,
    filename: str,
    obj: Any,
    logger: logging.Logger,
) -> bool:
    """Write a gzipped pickle to *index_dir*/*filename* under ``.build.lock``.

    Waits up to ``BUILD_LOCK_TIMEOUT_S`` for the lock, polling. The lock file
    is opened without truncation and the writer's pid goes in only after it
    acquires, so a waiter never erases the holder's pid. The pickle is written
    atomically; readers take no lock.

    Args:
        index_dir: The ``.ivy-index/`` directory.
        filename: Target file name inside *index_dir*.
        obj: The object to pickle.
        logger: Logger for the outcome lines.

    Returns:
        True if the file was written; False when the lock stayed held past the
        timeout (a WARNING names the file and the holder's pid) or the write
        failed (a WARNING names the cause).
    """
    out_path = os.path.join(index_dir, filename)
    lock_path = os.path.join(index_dir, ".build.lock")
    try:
        lock_fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
    except OSError as exc:
        logger.warning("Cannot open %s to write %s: %s", lock_path, out_path, exc)
        return False
    acquired = False
    try:
        deadline = time.monotonic() + BUILD_LOCK_TIMEOUT_S
        while True:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    logger.warning(
                        "Skipped writing %s: %s stayed locked for %.1fs "
                        "(held by pid %s)",
                        out_path,
                        lock_path,
                        BUILD_LOCK_TIMEOUT_S,
                        _read_holder_pid(lock_fd),
                    )
                    return False
                time.sleep(_LOCK_POLL_S)
        os.ftruncate(lock_fd, 0)
        os.write(lock_fd, str(os.getpid()).encode("ascii"))

        def _dump(f: IO[Any]) -> None:
            with gzip.GzipFile(fileobj=f, mode="wb") as gz:
                pickle.dump(obj, gz, protocol=pickle.HIGHEST_PROTOCOL)

        write_atomic_stream(out_path, _dump)
        logger.info("Wrote %s to %s", filename, out_path)
        return True
    except OSError as exc:
        logger.warning("Cannot write %s: %s", out_path, exc)
        return False
    finally:
        if acquired:
            # A released lock must not name a past holder. Only the holder
            # truncates; a waiter never does.
            try:
                os.ftruncate(lock_fd, 0)
            except OSError as exc:
                logger.warning("Could not clear the pid in %s: %s", lock_path, exc)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        except OSError as exc:
            logger.warning("Could not release %s: %s", lock_path, exc)
        os.close(lock_fd)
