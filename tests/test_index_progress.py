"""Phase 1 reports its progress by phase, and the milestone counts the files it scanned.

panther-ivy-plugin's LSP readiness writers read the last
``[INDEX-PROGRESS] <phase> k/N`` line of this session's LSP log into the statusline's
``lsp:idx <phase> k/N`` (Statusline Repair map, ticket 21). The line is a
cross-repository contract: its token is pinned by the plugin's
``TestReadinessTokensMatchTheEngine`` and its shape by ``_PROGRESS_LINE`` below,
mirrored by the plugin's ``_PROGRESS_RE``.
"""

from __future__ import annotations

import functools
import logging
import math
import re
from unittest.mock import MagicMock, patch

import pytest

from ivy_lsp.core.indexer import workspace_indexer
from ivy_lsp.core.indexer.file_cache import FileCache
from ivy_lsp.core.indexer.workspace_indexer import (
    INDEX_PROGRESS_TOKEN,
    MERGE_PHASE,
    SCAN_PHASE,
    WorkspaceIndexer,
)
from ivy_lsp.core.parsing.fallback_parser import FallbackOnlyParser
from ivy_lsp.core.parsing.fallback_scanner import fallback_scan

_INDEXER_LOGGER = "ivy_lsp.core.indexer.workspace_indexer"
_PROGRESS_LINE = re.compile(r"^\[INDEX-PROGRESS\] (scan|merge) (\d+)/(\d+)$")


def _workspace(tmp_path, n):
    files = []
    for i in range(n):
        path = tmp_path / f"f{i:03d}.ivy"
        path.write_text(f"#lang ivy1.7\n\ntype t{i}\naction a{i}(x:t{i})\n")
        files.append(str(path))
    resolver = MagicMock()
    resolver.find_all_ivy_files.return_value = files
    resolver.resolve.return_value = None
    return files, resolver


def _progress(caplog):
    """Each ``[INDEX-PROGRESS]`` record as ``(phase, k, n)``; malformed ones fail."""
    out = []
    for record in caplog.records:
        message = record.getMessage()
        if INDEX_PROGRESS_TOKEN not in message:
            continue
        match = _PROGRESS_LINE.match(message)
        assert match, f"malformed progress line: {message!r}"
        assert (
            record.levelno == logging.INFO
        ), "the line must reach a file handler at INFO"
        out.append((match.group(1), int(match.group(2)), int(match.group(3))))
    return out


def _assert_throttled(lines, phase, n):
    step = max(1, math.ceil(n / 20))
    assert lines, f"no {phase} progress was logged"
    assert all(p == phase for p, _, _ in lines), lines
    assert lines[-1] == (phase, n, n), f"{phase} must end on {n}/{n}, got {lines[-1]}"
    assert all(total == n for _, _, total in lines)
    done = [k for _, k, _ in lines]
    assert done == sorted(set(done)), f"progress must rise strictly: {done}"
    assert all(k % step == 0 or k == n for k in done), (step, done)
    assert len(lines) <= 21


def test_the_token_and_phases_are_the_contract():
    assert INDEX_PROGRESS_TOKEN == "[INDEX-PROGRESS]"
    assert (SCAN_PHASE, MERGE_PHASE) == ("scan", "merge")


@pytest.mark.parametrize("n", [1, 7, 20, 21, 45, 646])
def test_the_throttle_logs_at_most_21_lines_and_ends_on_n(caplog, n):
    caplog.set_level(logging.INFO, logger=_INDEXER_LOGGER)
    progress = workspace_indexer._ScanProgress(n, SCAN_PHASE)
    for _ in range(n):
        progress.advance()
    lines = _progress(caplog)
    _assert_throttled(lines, SCAN_PHASE, n)
    if n == 646:
        assert len(lines) == 20  # ceil(646/20) = 33: 33, 66, ..., 627, then 646


def test_an_empty_scan_logs_nothing(caplog):
    caplog.set_level(logging.INFO, logger=_INDEXER_LOGGER)
    workspace_indexer._ScanProgress(0, SCAN_PHASE)
    assert _progress(caplog) == []


def test_the_parallel_path_reports_its_scan_then_its_merge(tmp_path, caplog):
    """The merge loop resolves each include: about half the window, so it counts too."""
    files, resolver = _workspace(tmp_path, 45)
    indexer = WorkspaceIndexer(str(tmp_path), FallbackOnlyParser(), resolver)
    caplog.set_level(logging.INFO, logger=_INDEXER_LOGGER)
    indexer._fast_index_parallel(files, 4, fallback_scan)
    lines = _progress(caplog)
    scan = [line for line in lines if line[0] == SCAN_PHASE]
    merge = [line for line in lines if line[0] == MERGE_PHASE]
    _assert_throttled(scan, SCAN_PHASE, 45)
    _assert_throttled(merge, MERGE_PHASE, 45)
    assert lines == scan + merge, "every scan line comes before the first merge line"


def test_an_unreadable_file_still_counts_through_the_merge(tmp_path, caplog):
    files, resolver = _workspace(tmp_path, 9)
    files.append(str(tmp_path / "missing.ivy"))
    indexer = WorkspaceIndexer(str(tmp_path), FallbackOnlyParser(), resolver)
    caplog.set_level(logging.INFO, logger=_INDEXER_LOGGER)
    indexer._fast_index_parallel(files, 4, fallback_scan)
    merge = [line for line in _progress(caplog) if line[0] == MERGE_PHASE]
    _assert_throttled(merge, MERGE_PHASE, 10)


def test_the_parallel_path_records_the_content_of_every_file_it_reads(tmp_path):
    """A re-index of a file the parallel scan read finds that content on record."""
    files, resolver = _workspace(tmp_path, 9)
    files.append(str(tmp_path / "missing.ivy"))
    indexer = WorkspaceIndexer(str(tmp_path), FallbackOnlyParser(), resolver)
    indexer._fast_index_parallel(files, 4, fallback_scan)

    for path in files[:-1]:
        result = indexer.reindex_own_file(path, indexer.next_reindex_generation(path))
        assert result.unchanged, path


def test_the_sequential_path_reports_one_merge_pass(tmp_path, caplog):
    files, resolver = _workspace(tmp_path, 45)
    indexer = WorkspaceIndexer(str(tmp_path), FallbackOnlyParser(), resolver)
    caplog.set_level(logging.INFO, logger=_INDEXER_LOGGER)
    indexer._fast_index_sequential(files, fallback_scan)
    _assert_throttled(_progress(caplog), MERGE_PHASE, 45)


def test_the_sequential_scan_still_indexes_every_file(tmp_path):
    """Loop body now a method: the symbols, statuses and cache it fills stay put."""
    files, resolver = _workspace(tmp_path, 6)
    indexer = WorkspaceIndexer(str(tmp_path), FallbackOnlyParser(), resolver)
    indexer._fast_index_sequential(files, fallback_scan)
    statuses = indexer.get_deep_index_progress()["file_statuses"]
    assert sorted(statuses) == sorted(files)
    assert all(s.shallow_indexed for s in statuses.values())
    assert {f"a{i}" for i in range(6)} <= {s.name for s in indexer.lookup_all_symbols()}
    # A second pass is served from the cache and still marks every file.
    indexer._fast_index_sequential(files, fallback_scan)
    assert len(indexer.get_deep_index_progress()["file_statuses"]) == 6


def test_a_cached_file_with_requirements_is_not_read_again(tmp_path):
    """The cache-hit branch returns once it has restored the file's requirements.

    It ended in ``continue`` inside the loop until ticket 21 moved the body into
    ``_fast_index_file``; without its ``return`` a cached file would fall through
    to the re-extraction below it and be read from disk on every pass.
    """
    files = []
    for i in range(3):
        path = tmp_path / f"m{i}.ivy"
        path.write_text(
            "#lang ivy1.7\n\ntype cid\naction send(src:cid, dst:cid)\n"
            "before send {\n    require src ~= dst; # [rfc9000:4.1]\n}\n"
        )
        files.append(str(path))
    resolver = MagicMock()
    resolver.find_all_ivy_files.return_value = files
    resolver.resolve.return_value = None
    indexer = WorkspaceIndexer(str(tmp_path), FallbackOnlyParser(), resolver)
    indexer._fast_index_sequential(files, fallback_scan)
    assert all(
        indexer._cache.get(f).requirements for f in files
    ), "fixture lost its tag"
    with patch.object(indexer, "_read_source", wraps=indexer._read_source) as read:
        indexer._fast_index_sequential(files, fallback_scan)
    assert read.call_count == 0


def test_the_milestone_counts_scanned_files_not_the_cache(tmp_path, caplog):
    """``Indexed 500 of 646 files`` was the file cache capacity (500), not the scan."""
    from ivy_lsp.lsp.server import IvyLanguageServer

    files, resolver = _workspace(tmp_path, 8)
    server = IvyLanguageServer()
    server._parser = FallbackOnlyParser()
    server._workspace_context = None
    caplog.set_level(logging.INFO)
    with (
        patch.object(
            workspace_indexer, "FileCache", functools.partial(FileCache, max_size=3)
        ),
        patch.object(server, "make_progress_callback", return_value=None),
        patch.object(server, "window_log_message"),
        patch.object(server, "window_show_message"),
        patch.object(server, "_send_model_ready_notification"),
    ):
        assert server._create_indexer(str(tmp_path), resolver)
    cached = [f for f in files if server._indexer.get_cached_file(f) is not None]
    assert len(cached) == 3  # the cap the old count read
    messages = [r.getMessage() for r in caplog.records]
    milestone = [
        m for m in messages if "Indexed " in m and " files" in m and " of " in m
    ]
    assert milestone, messages
    assert "Indexed 8 of 8 files" in milestone[0], milestone[0]
    assert not [m for m in messages if "below the" in m and "discoverable" in m]
