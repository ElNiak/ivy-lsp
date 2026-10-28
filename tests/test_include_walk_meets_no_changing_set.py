"""A walk of the include graph never meets a set a writer is changing.

Readers walk the include graph's per-file sets with no lock. So its writers
replace a file's set with a new one instead of changing it, and a walk meets
the old set or the new one, never one changing under it. The writers hold a
lock of their own, which no reader takes, so two writers on one file never
lose each other's edge. A file whose set empties loses its entry, as in a
graph built fresh.
"""

from __future__ import annotations

import sys
import threading
from typing import Any, Callable, Dict, Iterator, List, Optional, Set, Tuple

import pytest

from ivy_lsp.core.parsing.symbols import IncludeGraph

pytestmark = pytest.mark.unit

# Seconds a thread may take before the test reads it as hung.
WAIT = 60.0
# Writes per writer thread in the races: enough that, at a 1 µs switch
# interval, a copy-and-assign without the writers' lock loses an edge.
ROUNDS = 4000


class _WritesOnFirstHash(str):
    """A file name whose hash, once armed, makes one write to the graph.

    A walk tests each neighbour it meets against the files it has visited
    while it iterates a file's set, which hashes the neighbour; the write
    therefore lands inside that iteration.
    """

    write: Optional[Callable[[], None]]

    def __new__(cls, value: str) -> "_WritesOnFirstHash":
        name = super().__new__(cls, value)
        name.write = None
        return name

    def __hash__(self) -> int:
        write, self.write = self.write, None
        if write is not None:
            write()
        return str.__hash__(self)


Walk = Tuple[_WritesOnFirstHash, Callable[[], Set[str]], Callable[[], None]]


def _forward_walk(edge: str) -> Walk:
    """A walk from a.ivy, iterating b.ivy's includes, which hold the armed name."""
    graph = IncludeGraph()
    armed = _WritesOnFirstHash("/w/c.ivy")
    graph.add_edge("/w/a.ivy", "/w/b.ivy")
    graph.add_edge("/w/b.ivy", armed)
    graph.add_edge("/w/b.ivy", "/w/d.ivy")
    if edge == "added":
        write = lambda: graph.add_edge("/w/b.ivy", "/w/e.ivy")  # noqa: E731
    else:
        # d.ivy gone: its includer b.ivy loses it from the set being walked.
        write = lambda: graph.remove_file("/w/d.ivy")  # noqa: E731
    return armed, lambda: graph.get_transitive_includes("/w/a.ivy"), write


def _reverse_walk(edge: str) -> Walk:
    """A walk from z.ivy, iterating y.ivy's includers, which hold the armed name."""
    graph = IncludeGraph()
    armed = _WritesOnFirstHash("/w/p.ivy")
    graph.add_edge("/w/y.ivy", "/w/z.ivy")
    graph.add_edge(armed, "/w/y.ivy")
    graph.add_edge("/w/q.ivy", "/w/y.ivy")
    if edge == "added":
        write = lambda: graph.add_edge("/w/r.ivy", "/w/y.ivy")  # noqa: E731
    else:
        # q.ivy gone: the file it included, y.ivy, loses it from the set being walked.
        write = lambda: graph.remove_file("/w/q.ivy")  # noqa: E731
    return armed, lambda: graph.get_transitive_included_by("/w/z.ivy"), write


def _in_a_thread(work: Callable[[], Set[str]]) -> Set[str]:
    """Run *work* on a thread of its own and return what it returned.

    Raises:
        AssertionError: The thread did not finish within ``WAIT``.
        BaseException: Whatever *work* raised.
    """
    outcome: Dict[str, Any] = {}

    def run() -> None:
        try:
            outcome["result"] = work()
        except BaseException as exc:  # handed back to the test below
            outcome["error"] = exc

    thread = threading.Thread(target=run, daemon=True, name="include-walk")
    thread.start()
    thread.join(WAIT)
    assert not thread.is_alive(), "the walk hung"
    if "error" in outcome:
        raise outcome["error"]
    return outcome["result"]


@pytest.mark.parametrize(
    "build, edge",
    [
        (_forward_walk, "added"),
        (_forward_walk, "removed"),
        (_reverse_walk, "added"),
        (_reverse_walk, "removed"),
    ],
    ids=[
        "includes, an edge added",
        "includes, an edge removed",
        "included by, an edge added",
        "included by, an edge removed",
    ],
)
def test_a_walk_during_a_write_never_raises(
    build: Callable[[str], Walk], edge: str
) -> None:
    armed, walk, write = build(edge)
    before = walk()
    armed.write = write
    during = _in_a_thread(walk)
    assert armed.write is None, "the write never ran inside the walk"
    after = walk()
    assert before != after
    assert during in (before, after)


def _together(*writers: Callable[[], None]) -> None:
    """Run each writer on a thread of its own, all at once, and wait for them.

    Raises:
        AssertionError: A writer did not finish within ``WAIT``, or raised.
    """
    errors: List[BaseException] = []

    def run(writer: Callable[[], None]) -> None:
        try:
            writer()
        except BaseException as exc:  # reported below
            errors.append(exc)

    threads = [
        threading.Thread(target=run, args=(w,), daemon=True, name=f"writer-{i}")
        for i, w in enumerate(writers)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(WAIT)
    assert not any(t.is_alive() for t in threads), "a writer hung"
    assert errors == []


class TestTwoWritersOnOneFile:
    @pytest.fixture(autouse=True)
    def _switch_often(self) -> Iterator[None]:
        """Hand the interpreter between threads far more often than every 5 ms.

        A write's copy and assign take a few bytecodes, so at the default
        interval a second writer rarely runs between them; this makes it run
        there.
        """
        interval = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)
        yield
        sys.setswitchinterval(interval)

    def test_an_edge_added_beside_a_live_reindex_is_kept(self) -> None:
        graph = IncludeGraph()
        header = "/w/header.ivy"
        scanned = [f"/w/s{i}.ivy" for i in range(ROUNDS)]
        reindexed = [f"/w/r{i}.ivy" for i in range(ROUNDS)]

        def scan() -> None:
            for source in scanned:
                graph.add_edge(source, header)

        def reindex() -> None:
            for source in reindexed:
                graph.replace_includes(source, [header])

        _together(scan, reindex)

        assert graph.get_included_by(header) == set(scanned) | set(reindexed)
        for source in scanned + reindexed:
            assert graph.get_transitive_includes(source) == {header}

    def test_two_scans_adding_to_one_file_keep_every_edge(self) -> None:
        graph = IncludeGraph()
        root, header = "/w/root.ivy", "/w/header.ivy"
        left = [f"/w/a{i}.ivy" for i in range(ROUNDS)]
        right = [f"/w/b{i}.ivy" for i in range(ROUNDS)]

        def scan(files: List[str]) -> None:
            for target in files:
                graph.add_edge(root, target)
                graph.add_edge(target, header)

        _together(lambda: scan(left), lambda: scan(right))

        assert graph.get_transitive_includes(root) == set(left) | set(right) | {header}
        assert graph.get_included_by(header) == set(left) | set(right)


def test_a_file_whose_includes_all_go_has_no_entry() -> None:
    graph = IncludeGraph()
    graph.add_edge("/w/a.ivy", "/w/gone.ivy")
    graph.add_edge("/w/b.ivy", "/w/gone.ivy")
    graph.add_edge("/w/b.ivy", "/w/kept.ivy")

    graph.remove_file("/w/gone.ivy")

    assert graph.to_edges() == {"/w/b.ivy": ["/w/kept.ivy"]}
    assert graph.get_included_by("/w/kept.ivy") == {"/w/b.ivy"}
