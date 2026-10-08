"""Tests for the incremental re-index: what one pass may write, and when.

A pass re-indexes the file an event named and then every file that includes
it. Each file is parsed before its old rows are removed, a pass that a newer
event of the same file has overtaken writes nothing, and of two parses of one
file the one that read the disk later is the one the index keeps.
"""

from __future__ import annotations

import os
import threading
from types import SimpleNamespace
from typing import Any

import pytest

from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer


class _ScriptedParser:
    """A parser stand-in whose parse of a chosen file can raise or wait.

    Every parse fails over to the lexer scan, so a file's symbols come from
    its text without the Ivy parser. The disk is read before ``parse`` is
    called, so a gated parse is one that has read the file and not yet
    written it.
    """

    def __init__(self) -> None:
        self.parsed: list[str] = []
        self._raises: dict[str, BaseException] = {}
        self._gates: dict[str, list[tuple[threading.Event, threading.Event]]] = {}

    def raise_on(self, filepath: str, exc: BaseException) -> None:
        """Make every parse of *filepath* raise *exc*."""
        self._raises[filepath] = exc

    def gate(self, filepath: str) -> tuple[threading.Event, threading.Event]:
        """Make the next parse of *filepath* wait.

        Returns:
            The event set when that parse has started, and the event that
            lets it finish.
        """
        pair = (threading.Event(), threading.Event())
        self._gates.setdefault(filepath, []).append(pair)
        return pair

    def parse(self, source: str, filepath: str) -> SimpleNamespace:
        self.parsed.append(filepath)
        gates = self._gates.get(filepath)
        if gates:
            entered, release = gates.pop(0)
            entered.set()
            assert release.wait(5), "the gate was never released"
        exc = self._raises.get(filepath)
        if exc is not None:
            raise exc
        return SimpleNamespace(success=False, ast=None, errors=[])


class _Call(threading.Thread):
    """Run one call on its own thread and keep what it returned or raised."""

    def __init__(self, fn, *args) -> None:
        super().__init__(daemon=True)
        self._fn = fn
        self._args = args
        self._result: Any = None
        self._error: BaseException | None = None
        self.start()

    def run(self) -> None:
        try:
            self._result = self._fn(*self._args)
        except BaseException as exc:  # handed to the test thread by finish()
            self._error = exc

    def finish(self):
        """Wait for the call and return its result, re-raising what it raised."""
        self.join(5)
        assert not self.is_alive(), "the call never finished"
        if self._error is not None:
            raise self._error
        return self._result


def _write(path: str, type_name: str, include: str | None = None) -> None:
    """Write a file that declares one type and optionally includes another file."""
    lines = ["#lang ivy1.7"]
    if include is not None:
        lines.append(f"include {include}")
    lines.append(f"type {type_name}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


@pytest.fixture
def workspace(tmp_path):
    """Three indexed files: ``b`` includes ``a`` and ``c`` includes ``b``.

    Returns:
        The indexer, its scripted parser, and the paths of ``a``, ``b`` and ``c``.
    """
    root = os.path.realpath(tmp_path)
    a = os.path.join(root, "a.ivy")
    b = os.path.join(root, "b.ivy")
    c = os.path.join(root, "c.ivy")
    _write(a, "a_old")
    _write(b, "b_old", include="a")
    _write(c, "c_old", include="b")
    parser = _ScriptedParser()
    indexer = WorkspaceIndexer(root, parser, IncludeResolver(root))
    indexer._fast_index_all_files()
    return indexer, parser, a, b, c


class TestOnePassOverTheDirtySet:
    """The pass is the event's own file, then every file that includes it."""

    def test_the_own_file_step_parses_only_the_events_file(self, workspace):
        indexer, parser, a, _b, _c = workspace

        result = indexer.reindex_own_file(a, indexer.next_reindex_generation(a))

        assert parser.parsed == [a]
        assert result.written == (a,)
        assert not result.superseded

    def test_the_includer_step_parses_each_transitive_includer_once(self, workspace):
        indexer, parser, a, b, c = workspace

        result = indexer.reindex_includers(a, indexer.next_reindex_generation(a))

        assert parser.parsed == [b, c]
        assert result.written == (b, c)

    def test_the_whole_pass_is_the_own_file_then_its_includers(self, workspace):
        indexer, parser, a, b, c = workspace
        _write(a, "a_new")
        _write(b, "b_new", include="a")
        _write(c, "c_new", include="b")

        result = indexer.reindex_file_with_dependents(
            a, indexer.next_reindex_generation(a)
        )

        assert parser.parsed == [a, b, c]
        assert result.written == (a, b, c)
        for name in ("a_new", "b_new", "c_new"):
            assert indexer.lookup_symbol(name)
        for name in ("a_old", "b_old", "c_old"):
            assert not indexer.lookup_symbol(name)

    def test_a_file_that_cannot_be_read_loses_its_symbols(self, workspace):
        indexer, _parser, a, _b, _c = workspace
        os.remove(a)

        indexer.reindex_own_file(a, indexer.next_reindex_generation(a))

        assert not indexer.lookup_symbol("a_old")


class TestALostLockTearsNothing:
    """A file's previous rows stay until its new parse has returned."""

    def test_a_lost_lock_mid_pass_leaves_previous_symbols_in_place(self, workspace):
        indexer, parser, a, b, c = workspace
        _write(a, "a_new")
        _write(b, "b_new", include="a")
        _write(c, "c_new", include="b")
        parser.raise_on(b, TimeoutError("busy"))

        with pytest.raises(TimeoutError):
            indexer.reindex_file_with_dependents(a, indexer.next_reindex_generation(a))

        assert indexer.lookup_symbol("a_new")
        assert indexer.lookup_symbol("b_old"), "the file that lost the lock was torn"
        assert not indexer.lookup_symbol("b_new")
        assert indexer.lookup_symbol("c_old")

    def test_a_requirement_removed_from_a_saved_file_leaves_the_graph(self, workspace):
        indexer, _parser, a, _b, _c = workspace

        def requirements_of_a():
            graph = indexer.requirement_graph
            return [r for r in graph.requirements.values() if r.file == a]

        with open(a, "w") as f:
            f.write(
                "#lang ivy1.7\ntype t\nrelation up(X:t)\naction send(x:t)\n"
                "before send {\n    require up(x);\n}\n"
            )
        indexer.reindex_own_file(a, indexer.next_reindex_generation(a))
        assert len(requirements_of_a()) == 1

        with open(a, "w") as f:
            f.write("#lang ivy1.7\ntype t\nrelation up(X:t)\naction send(x:t)\n")
        indexer.reindex_own_file(a, indexer.next_reindex_generation(a))

        assert requirements_of_a() == []


class TestTheNewestEventWins:
    """A pass that a newer event of its file has overtaken writes nothing."""

    def test_a_generation_is_current_until_a_newer_one_starts(self, workspace):
        indexer, _parser, a, b, _c = workspace

        older = indexer.next_reindex_generation(a)
        assert indexer.is_current_generation(a, older)

        indexer.next_reindex_generation(b)
        assert indexer.is_current_generation(a, older), "another file's event"

        newer = indexer.next_reindex_generation(a)
        assert not indexer.is_current_generation(a, older)
        assert indexer.is_current_generation(a, newer)

    def test_a_superseded_pass_parses_and_writes_nothing(self, workspace):
        indexer, parser, a, _b, _c = workspace
        older = indexer.next_reindex_generation(a)
        indexer.next_reindex_generation(a)
        _write(a, "a_new")

        result = indexer.reindex_file_with_dependents(a, older)

        assert result.superseded
        assert result.written == ()
        assert parser.parsed == []
        assert indexer.lookup_symbol("a_old")
        assert not indexer.lookup_symbol("a_new")

    def test_an_orphaned_parse_that_finishes_late_does_not_change_the_index(
        self, workspace
    ):
        indexer, parser, a, _b, _c = workspace
        older = indexer.next_reindex_generation(a)
        _write(a, "a_mid")
        entered, release = parser.gate(a)
        late = _Call(indexer.reindex_own_file, a, older)
        assert entered.wait(5)

        _write(a, "a_new")
        newer = indexer.next_reindex_generation(a)
        assert indexer.reindex_own_file(a, newer).written == (a,)
        release.set()
        result = late.finish()

        assert result.superseded
        assert result.written == ()
        assert indexer.lookup_symbol("a_new")
        assert not indexer.lookup_symbol("a_mid")

    def test_a_pass_overtaken_between_two_includers_stops_there(self, workspace):
        indexer, parser, a, b, c = workspace
        generation = indexer.next_reindex_generation(a)
        _write(b, "b_new", include="a")
        _write(c, "c_new", include="b")
        entered, release = parser.gate(b)
        running = _Call(indexer.reindex_includers, a, generation)
        assert entered.wait(5)

        indexer.next_reindex_generation(a)
        release.set()
        result = running.finish()

        assert result.superseded
        assert result.written == ()
        assert c not in parser.parsed
        assert indexer.lookup_symbol("b_old")
        assert indexer.lookup_symbol("c_old")


class TestTheLaterReadOfAFileIsKept:
    """Two passes can parse one file; the index keeps the later read."""

    def test_a_pass_does_not_put_its_older_parse_over_an_includers_own_save(
        self, workspace
    ):
        indexer, parser, a, b, c = workspace
        generation = indexer.next_reindex_generation(a)
        _write(b, "b_mid", include="a")
        entered, release = parser.gate(b)
        pass_for_a = _Call(indexer.reindex_includers, a, generation)
        assert entered.wait(5)

        _write(b, "b_new", include="a")
        own = indexer.reindex_own_file(b, indexer.next_reindex_generation(b))
        assert own.written == (b,)
        release.set()
        result = pass_for_a.finish()

        assert not result.superseded
        assert b not in result.written
        assert c in result.written
        assert indexer.lookup_symbol("b_new")
        assert not indexer.lookup_symbol("b_mid")

    def test_the_later_read_lands_when_the_older_read_is_written_first(self, workspace):
        indexer, parser, a, b, _c = workspace
        generation = indexer.next_reindex_generation(a)
        _write(b, "b_mid", include="a")
        entered_old, release_old = parser.gate(b)
        pass_for_a = _Call(indexer.reindex_includers, a, generation)
        assert entered_old.wait(5)

        _write(b, "b_new", include="a")
        entered_new, release_new = parser.gate(b)
        own = _Call(indexer.reindex_own_file, b, indexer.next_reindex_generation(b))
        assert entered_new.wait(5)

        release_old.set()
        assert b in pass_for_a.finish().written
        release_new.set()
        assert own.finish().written == (b,)

        assert indexer.lookup_symbol("b_new")
        assert not indexer.lookup_symbol("b_mid")


class TestTheIndexedContentIsRecorded:
    """A re-index records which content it indexed, by hash."""

    def test_a_reindex_records_the_content_it_indexed(self, workspace):
        indexer, _parser, a, _b, _c = workspace
        with open(a) as f:
            text = f.read()
        assert not indexer.matches_indexed_content(a, text), "never re-indexed"

        indexer.reindex_own_file(a, indexer.next_reindex_generation(a))

        assert indexer.matches_indexed_content(a, text)
        assert not indexer.matches_indexed_content(a, text + "\n")

    def test_a_full_rebuild_forgets_the_recorded_content(self, workspace):
        indexer, _parser, a, _b, _c = workspace
        with open(a) as f:
            text = f.read()
        indexer.reindex_own_file(a, indexer.next_reindex_generation(a))

        indexer.index_workspace()

        assert not indexer.matches_indexed_content(a, text)

    def test_the_cached_parse_is_served_for_the_content_it_was_made_from(
        self, workspace
    ):
        indexer, _parser, a, b, _c = workspace
        with open(a) as f:
            text = f.read()
        indexer.reindex_own_file(a, indexer.next_reindex_generation(a))

        parse = indexer.indexed_parse(a, text)

        assert parse is not None and parse.success is False
        assert indexer.indexed_parse(a, text + "\n") is None, "another content"
        with open(b) as f:
            assert indexer.indexed_parse(b, f.read()) is None, "only lexer-scanned"


class TestTheContentLastReadIsTold:
    """A re-index of a file's own event says whether the index read that content last.

    The fast index and every re-index record the content they read from disk.
    A re-index that wrote the file reports its content unchanged when it equals
    that record; anything else, including no record at all, reports a change.
    """

    @staticmethod
    def _reindex(indexer, path: str):
        return indexer.reindex_own_file(path, indexer.next_reindex_generation(path))

    def test_the_content_the_fast_index_read_is_unchanged(self, workspace):
        indexer, _parser, _a, b, _c = workspace

        assert self._reindex(indexer, b).unchanged

    def test_content_changed_on_disk_since_the_fast_index_is_changed(self, workspace):
        indexer, _parser, _a, b, _c = workspace
        _write(b, "b_new", include="a")

        assert not self._reindex(indexer, b).unchanged

    def test_a_reindex_records_the_content_it_read(self, workspace):
        indexer, _parser, _a, b, _c = workspace
        _write(b, "b_new", include="a")
        self._reindex(indexer, b)

        assert self._reindex(indexer, b).unchanged

    def test_a_file_the_fast_index_never_read_is_changed(self, workspace):
        indexer, _parser, a, _b, _c = workspace
        d = os.path.join(os.path.dirname(a), "d.ivy")
        _write(d, "d_old")

        assert not self._reindex(indexer, d).unchanged

    def test_an_unreadable_file_is_changed_and_its_record_goes(self, workspace):
        indexer, _parser, _a, b, _c = workspace
        with open(b) as f:
            text = f.read()
        os.remove(b)
        assert not self._reindex(indexer, b).unchanged

        with open(b, "w") as f:
            f.write(text)
        assert not self._reindex(indexer, b).unchanged

    def test_a_superseded_reindex_leaves_the_record_as_it_was(self, workspace):
        indexer, parser, a, _b, _c = workspace
        older = indexer.next_reindex_generation(a)
        _write(a, "a_mid")
        entered, release = parser.gate(a)
        late = _Call(indexer.reindex_own_file, a, older)
        assert entered.wait(5)
        newer = indexer.next_reindex_generation(a)
        release.set()
        assert late.finish().superseded

        result = indexer.reindex_own_file(a, newer)

        assert not result.unchanged, "the superseded pass's read was not recorded"

    def test_a_reindex_that_keeps_a_later_read_is_changed(self, workspace):
        indexer, parser, a, b, _c = workspace
        entered, release = parser.gate(b)
        own = _Call(indexer.reindex_own_file, b, indexer.next_reindex_generation(b))
        assert entered.wait(5)
        assert (
            b
            in indexer.reindex_includers(a, indexer.next_reindex_generation(a)).written
        )
        release.set()
        result = own.finish()

        assert result.written == ()
        assert not result.unchanged

    def test_the_fast_index_records_nothing_a_parse_is_made_from(self, workspace):
        indexer, _parser, _a, b, _c = workspace
        with open(b) as f:
            text = f.read()

        assert not indexer.matches_indexed_content(b, text)
        assert indexer.indexed_parse(b, text) is None

    def test_a_full_rebuild_records_only_the_files_it_reads(self, workspace):
        indexer, _parser, a, b, _c = workspace
        tagged = os.path.join(os.path.dirname(a), "tagged.ivy")
        with open(tagged, "w") as f:
            f.write(
                "#lang ivy1.7\n\ntype cid\naction send(src:cid, dst:cid)\n"
                "before send {\n    require src ~= dst; # [rfc9000:4.1]\n}\n"
            )
        indexer.index_workspace()
        assert indexer.get_cached_file(tagged).requirements, "fixture lost its tag"

        indexer.index_workspace()

        assert not self._reindex(indexer, tagged).unchanged, "served from the cache"
        assert self._reindex(indexer, b).unchanged, "read again: no requirements"


class TestAnUnchangedOpenIsRecognised:
    """An open may publish from the index only when four conditions hold.

    The file is indexed with a parse in the cache; its disk content is the
    content it was indexed from; the buffer is the disk content; and neither
    the file nor anything it includes was re-indexed after its last analysis.
    """

    @staticmethod
    def _reindex_then_analyse(indexer, path: str) -> int:
        """Re-index *path* as an event does and return the reading its analysis follows."""
        indexer.reindex_own_file(path, indexer.next_reindex_generation(path))
        return indexer.reindex_clock()

    @staticmethod
    def _text(path: str) -> str:
        with open(path) as f:
            return f.read()

    def test_all_four_conditions_hold(self, workspace):
        indexer, parser, _a, b, _c = workspace
        analysed_at = self._reindex_then_analyse(indexer, b)
        parsed_so_far = list(parser.parsed)

        check = indexer.check_unchanged_open(b, self._text(b), analysed_at)

        assert check.parse is not None
        assert check.failed == ""
        assert parser.parsed == parsed_so_far, "the check itself parsed"

    def test_a_file_no_event_has_reindexed_is_not_indexed(self, workspace):
        indexer, _parser, _a, b, _c = workspace

        check = indexer.check_unchanged_open(b, self._text(b), indexer.reindex_clock())

        assert check.parse is None
        assert check.failed == "not indexed"

    def test_a_file_whose_modification_time_moved_is_not_indexed(self, workspace):
        indexer, _parser, _a, b, _c = workspace
        analysed_at = self._reindex_then_analyse(indexer, b)
        kept = os.stat(b)
        os.utime(b, ns=(kept.st_atime_ns, kept.st_mtime_ns + 10**9))

        check = indexer.check_unchanged_open(b, self._text(b), analysed_at)

        assert check.parse is None
        assert check.failed == "not indexed", "the cached parse outlived the touch"

    def test_a_changed_disk_is_told_by_its_content_not_its_time(self, workspace):
        indexer, _parser, _a, b, _c = workspace
        analysed_at = self._reindex_then_analyse(indexer, b)
        kept = os.stat(b)
        _write(b, "b_new", include="a")
        os.utime(b, ns=(kept.st_atime_ns, kept.st_mtime_ns))

        check = indexer.check_unchanged_open(b, self._text(b), analysed_at)

        assert check.parse is None
        assert check.failed == "disk changed"

    def test_a_buffer_that_differs_from_disk_fails(self, workspace):
        indexer, _parser, _a, b, _c = workspace
        analysed_at = self._reindex_then_analyse(indexer, b)

        check = indexer.check_unchanged_open(b, self._text(b) + "\n", analysed_at)

        assert check.parse is None
        assert check.failed == "buffer differs from disk"

    def test_a_file_with_no_analysis_on_record_fails(self, workspace):
        indexer, _parser, _a, b, _c = workspace
        self._reindex_then_analyse(indexer, b)

        check = indexer.check_unchanged_open(b, self._text(b), None)

        assert check.parse is None
        assert check.failed == "not analysed"

    def test_an_include_reindexed_since_the_analysis_fails(self, workspace):
        indexer, _parser, a, b, _c = workspace
        analysed_at = self._reindex_then_analyse(indexer, b)
        indexer.reindex_own_file(a, indexer.next_reindex_generation(a))

        check = indexer.check_unchanged_open(b, self._text(b), analysed_at)

        assert check.parse is None
        assert check.failed == "re-indexed since its analysis"

    def test_the_file_itself_reindexed_since_the_analysis_fails(self, workspace):
        indexer, _parser, _a, b, _c = workspace
        analysed_at = self._reindex_then_analyse(indexer, b)
        indexer.reindex_own_file(b, indexer.next_reindex_generation(b))

        check = indexer.check_unchanged_open(b, self._text(b), analysed_at)

        assert check.parse is None
        assert check.failed == "re-indexed since its analysis"

    def test_an_includer_reindexed_since_the_analysis_does_not_matter(self, workspace):
        indexer, _parser, _a, b, c = workspace
        analysed_at = self._reindex_then_analyse(indexer, b)
        indexer.reindex_own_file(c, indexer.next_reindex_generation(c))

        check = indexer.check_unchanged_open(b, self._text(b), analysed_at)

        assert check.parse is not None
