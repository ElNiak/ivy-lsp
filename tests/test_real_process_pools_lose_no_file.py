"""A real process pool that fails loses no file, in the deep index and the index build.

The pools' workers are real processes, which a sandbox refuses; the tests then skip.
``tests/test_deep_index_window.py`` and ``tests/test_index_outcome.py`` hold the same
with stand-in pools.
"""

from __future__ import annotations

import multiprocessing
import os
import threading
from multiprocessing.context import SpawnProcess

import pytest

from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.core.workspace.detection import WorkspaceConfig
from ivy_lsp.lsp.index_builder import IndexBuilder
from tests.helpers.deep_index import index_to_the_end
from tests.helpers.process_pools import process_pool_refusal

#: The file at which a worker ends, where a test asks for that.
_FATAL = "f2_test.ivy"
#: Run by each Python that starts. A worker of a pool ends itself at ``_FATAL``.
_ENDS_AT_ONE_FILE = f"""
import os, sys

def hook(event, arguments):
    if event == "open" and str(arguments[0]).endswith({_FATAL!r}):
        os._exit(1)

if "--multiprocessing-fork" in sys.orig_argv:
    sys.addaudithook(hook)
"""


@pytest.fixture(autouse=True)
def _a_pool_can_start():
    refusal = process_pool_refusal()
    if refusal is not None:
        pytest.skip(f"no process pool can start here: {refusal!r}")


@pytest.fixture
def folder(tmp_path):
    """Six files, each of them an entry point of a test."""
    folder = tmp_path / "protocol-testing" / "demo"
    folder.mkdir(parents=True)
    for i in range(6):
        (folder / f"f{i}_test.ivy").write_text(
            f"#lang ivy1.7\ntype t{i}\naction step{i}(x:t{i}) = {{ }}\n"
            f"export action step{i}\n"
        )
    return folder


def _deep_index(folder) -> None:
    """Run the deep index, and check that each file was read by Ivy's parser, once."""
    root = str(folder)
    shown = []
    indexer = WorkspaceIndexer(
        root,
        IvyParserWrapper(),
        IncludeResolver(root),
        progress_callback=lambda done, total, _file: shown.append((done, total)),
    )
    index_to_the_end(indexer, timeout=30)
    statuses = indexer.get_deep_index_progress()["file_statuses"]
    assert [s.deep_parse_succeeded for s in statuses.values()] == [True] * 6
    assert shown == [*((done, 6) for done in range(7)), (6, 6)]


def _index_build(folder) -> dict:
    """Build the stored index, and check that each file was read by Ivy's parser."""
    root = str(folder.parent.parent)
    config = WorkspaceConfig(workspace_root=root, detected_by="test")
    builder = IndexBuilder(root, config, workers=2)
    built = []
    build = threading.Thread(
        target=lambda: built.append(builder.build_protocol(str(folder))), daemon=True
    )
    build.start()
    build.join(timeout=30)
    assert built, "the index build did not end"
    (summary,) = built
    assert (summary["files"], summary["parse_tiers"]) == (6, {"ast": 6})
    assert summary["errors"] is None
    return summary


@pytest.fixture
def a_worker_ends_itself(tmp_path, monkeypatch):
    """Have the worker that opens ``_FATAL`` end there; this process reads it."""
    hook = tmp_path / "hook"
    hook.mkdir()
    (hook / "sitecustomize.py").write_text(_ENDS_AT_ONE_FILE)
    path = [str(hook), *filter(None, [os.environ.get("PYTHONPATH")])]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(path))


@pytest.fixture(params=["to-manage-it", "for-its-queue", "for-its-queue-nor-a-worker"])
def no_thread_for_a_pool(monkeypatch, request):
    """Refuse a pool one of its two threads, and check that no worker is left.

    The last case refuses it every worker after the first too.
    """
    start = threading.Thread.start
    start_worker = SpawnProcess.start
    workers = []
    refusals = []

    def refuse(thread) -> None:
        if request.param == "to-manage-it":
            refused = type(thread).__module__ == "concurrent.futures.process"
        else:
            refused = thread.name == "QueueFeederThread"
        if refused:
            refusals.append(thread)
            raise RuntimeError("can't start new thread")
        start(thread)

    def refuse_a_later_one(worker) -> None:
        if workers:
            raise BlockingIOError("no more processes")
        workers.append(worker)
        start_worker(worker)

    before = multiprocessing.active_children()
    monkeypatch.setattr(threading.Thread, "start", refuse)
    if request.param.endswith("worker"):
        monkeypatch.setattr(SpawnProcess, "start", refuse_a_later_one)
    yield
    left = [p for p in multiprocessing.active_children() if p not in before]
    for worker in left:
        worker.kill()  # Python waits for it at its end.
    assert refusals
    assert left == []


def _warnings(caplog, words: str) -> int:
    return sum(words in r.getMessage() for r in caplog.records if r.levelno == 30)


@pytest.mark.usefixtures("a_worker_ends_itself")
def test_a_worker_that_ends_itself_costs_the_deep_index_no_file(
    folder, parse_workers, caplog
):
    parse_workers(2)
    _deep_index(folder)
    assert _warnings(caplog, "Parallel indexer pool broke") == 1
    assert _warnings(caplog, "reading them one by one") == 1


@pytest.mark.usefixtures("a_worker_ends_itself")
def test_a_worker_that_ends_itself_costs_the_index_build_no_file(folder, caplog):
    assert _index_build(folder)["execution_mode"] == "parallel"
    assert _warnings(caplog, "reading them one by one") == 1


@pytest.mark.usefixtures("no_thread_for_a_pool")
def test_a_pool_refused_a_thread_costs_the_deep_index_no_file(
    folder, parse_workers, caplog
):
    parse_workers(2)
    _deep_index(folder)
    # Python 3.13 breaks a pool refused its queue's thread, so the words differ.
    assert _warnings(caplog, "one by one") == 1


@pytest.mark.usefixtures("no_thread_for_a_pool")
def test_a_pool_refused_a_thread_costs_the_index_build_no_file(folder):
    _index_build(folder)
