"""Indexed Ivy files whose requirement graph is known row by row.

``DeepIndexed`` holds test entry points whose every index runs a deep index, and
``two_monitor_entries`` makes them with Ivy's own parser. ``WiredModule`` holds a
module and a test that includes it, read by the lexer and wired.
"""

from __future__ import annotations

import os
import threading
from typing import Any, Callable, List, Set

from ivy_lsp.core.analysis.requirement_graph import EdgeType, PropertyNode
from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
from ivy_lsp.core.coverage_hints import compute_coverage_hints
from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
from ivy_lsp.core.parsing.fallback_parser import FallbackOnlyParser
from ivy_lsp.core.semantic.nodes import RfcRequirement

WAIT = 10.0
WIRING = frozenset({EdgeType.READS, EdgeType.DEPENDS_ON, EdgeType.PROPAGATED_FROM})
UNUSED_STATE_VAR = "ivy.state.unusedStateVar"

# A test entry point with one requirement row, valid for Ivy's own parser.
_ENTRY_TEXT = """#lang ivy1.7

relation ready

action go = {
    ready := true
}

before go {
    require ~ready;
}

export go
"""

# A module whose requirement reads two state variables. ``ready`` is read and
# never written, so only its READS edge keeps the unused-state-variable hint
# away; it is an individual, so its node carries its file and the hint visits it.
_MODULE_TEXT = """#lang ivy1.7

type cid
relation seen(C:cid)
individual ready : bool

action recv(c:cid) = {
    seen(c) := true
}

after recv {
    require ready & seen(c);
}
"""
_INCLUDING_TEST_TEXT = "#lang ivy1.7\n\ninclude p_mod\nexport recv\n"
_SPARE_TEXT = "#lang ivy1.7\n\naction spare_step\n"

# A test entry point with two requirement rows, valid for Ivy's own parser: one
# monitors an imported action (the scoped counts read it), and one is a dead
# guard on an exported action (the coverage hints report it).
TWO_MONITORS_TEXT = """#lang ivy1.7

relation ready

action go = {
    ready := true
}

action recv

before recv {
    require ~ready;
}

before go {
    require false;
}

export go
import recv
"""
# A document beside the second entry point that includes it, so the include
# lens and the inherited-requirements diagnostic count that entry point's rows.
OPENER_TEXT = "#lang ivy1.7\n\ninclude t1_test\n"
# One requirement manifest, so ivy_coverage's matrix reaches its reply.
MANIFEST_TEXT = (
    "rfc: RFCTEST\n"
    "requirements:\n"
    "  testproto:1.1:\n"
    "    text: Sender MUST do the thing.\n"
    "    section: '1.1'\n"
    "    level: MUST\n"
    "    layer: transport\n"
    "    testable: true\n"
)


def write_file(root: str, rel: str, text: str) -> str:
    """Write *text* to a file under *root*, making its folders.

    Args:
        root: The workspace root.
        rel: The file's path from *root*.
        text: Its whole text.

    Returns:
        The file's path.
    """
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    return path


class DeepIndexed:
    """Test entry points whose every index runs a deep index; waits for each."""

    def __init__(self, root, parser, count: int, text: str = _ENTRY_TEXT) -> None:
        self.root = os.path.realpath(root)
        self.tests = [
            write_file(self.root, f"p_tests/t{i}_test.ivy", text) for i in range(count)
        ]
        self.done = threading.Event()
        self.indexer = WorkspaceIndexer(
            self.root, parser, IncludeResolver(self.root), done_callback=self.done.set
        )
        self.index(self.indexer.index_workspace)

    def index(self, start: Callable[[], object]) -> None:
        self.done.clear()
        start()
        assert self.done.wait(WAIT * 3), "the deep index never ended"

    def rows(self, filepath: str) -> int:
        """Count *filepath*'s requirement rows, read under the graph's lock."""
        snap = self.indexer.requirement_graph.snapshot()
        return sum(1 for r in snap.requirements.values() if r.file == filepath)


def two_monitor_entries(tmp_path, parse_workers, count: int = 2) -> DeepIndexed:
    """Make entry points of ``TWO_MONITORS_TEXT``, deep-indexed serially by Ivy.

    Args:
        tmp_path: The workspace root.
        parse_workers: The fixture of that name.
        count: How many entry points to write.

    Returns:
        The indexed entry points.
    """
    from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

    parse_workers(1)
    return DeepIndexed(tmp_path, IvyParserWrapper(), count, TWO_MONITORS_TEXT)


def probe_requirement(rid: str) -> RfcRequirement:
    """Return an RFC requirement whose id is *rid*, such as ``probe:9.9``."""
    return RfcRequirement(
        id=rid,
        rfc="RFCPROBE",
        section=rid.split(":")[1],
        text=f"text of {rid}",
        level="MUST",
    )


class WiredModule:
    """A module, a test including it and two properties, lexer-read and wired.

    The re-wire and the scope recompute run through ``forget_files`` on a spare
    file, one of their callers.
    """

    def __init__(self, root) -> None:
        self.root = os.path.realpath(root)
        self.module = write_file(self.root, "p_stack/p_mod.ivy", _MODULE_TEXT)
        self.test = write_file(
            self.root, "p_tests/p_server_test.ivy", _INCLUDING_TEST_TEXT
        )
        self._spares = [
            write_file(self.root, f"p_stack/spare{i}.ivy", _SPARE_TEXT)
            for i in range(3)
        ]
        self.indexer = WorkspaceIndexer(
            self.root, FallbackOnlyParser(), IncludeResolver(self.root)
        )
        self.indexer.index_workspace()
        # This resolver does not resolve the include by name; add the edge it
        # would give, so the module's requirement propagates to the test.
        self.indexer.include_graph.add_edge(self.test, self.module)
        for line, kind in ((20, "axiom"), (21, "invariant")):
            self.graph.add_property(
                PropertyNode(
                    id=f"{self.module}:{line}",
                    kind=kind,
                    name=f"{kind}_seen",
                    formula_text="seen(X) | ~seen(X)",
                    file=self.module,
                    line=line,
                )
            )
        self.rebuild()
        assert WIRING <= self.edge_types()
        assert self.mirrors() == [self.test]

    @property
    def graph(self) -> ScopedRequirementModel:
        return self.indexer.requirement_graph

    def rebuild(self) -> None:
        """Re-wire the graph and recompute the scopes, as forgetting a file does."""
        self.indexer.forget_files([self._spares.pop()])

    def edge_types(self, _subject: Any = None) -> Set[EdgeType]:
        """The graph's edge types, read under its lock."""
        return {etype for _s, etype, _d in self.graph.snapshot().edges}

    def mirrors(self, _subject: Any = None) -> List[str]:
        return sorted(m.entry_file for m in self.indexer.mirror_registry.all_mirrors())

    def unused_hints(self) -> List[str]:
        return [
            h.message
            for h in compute_coverage_hints(self.graph, self.module)
            if h.code == UNUSED_STATE_VAR
        ]
