"""One workspace layout for the save path's two targets, and an index over it.

The layout holds a test entry point that includes a module, a verification
harness that includes the same module and sorts before the entry point, and a
second harness that includes another module, all with an export/import row.
Three more files have no row yet: one placed as a test, one not, and a plain
module.

Each case names a file, the text saved, and what the tester target (compiling to
a tester) and the check target (the deep check) are for it.
"""

from __future__ import annotations

from typing import FrozenSet, Iterable, NamedTuple, Optional

from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel, TestScope

ENTRY = "/p/quic_tests/e_test.ivy"
MODULE = "/p/stack/frame.ivy"
#: A harness that also includes the entry point's module, and sorts before it.
EARLY_HARNESS = "/p/a_stack/verify.ivy"
HARNESS = "/p/stack/check.ivy"
HARNESS_MODULE = "/p/stack/check_lib.ivy"
NEW_PLACED = "/p/quic_tests/new_test.ivy"
NEW_UNPLACED = "/p/stack/new_check.ivy"
NEW_MODULE = "/p/stack/new_mod.ivy"
#: A file the index holds a row for, though no scope: its row has no exports.
ROW_WITHOUT_SCOPE = "/p/stack/stale.ivy"

EXPORT_TEXT = "#lang ivy1.7\nexport action send\n"
PLAIN_TEXT = "#lang ivy1.7\ntype cid\n"


def scope(test_file: str, closure: Iterable[str], kind: str) -> TestScope:
    """Return a scope of *kind* for *test_file* that includes *closure*."""
    return TestScope(
        test_file=test_file,
        include_closure=frozenset({test_file, *closure}),
        exported_actions=frozenset({"quic.send"}),
        imported_actions=frozenset(),
        tester_role="unknown",
        kind=kind,
    )


def target_graph() -> ScopedRequirementModel:
    """Return the layout's requirement graph: one entry point, two harnesses."""
    graph = ScopedRequirementModel()
    graph.register_test_scope(scope(ENTRY, {MODULE}, "entry_point"))
    graph.register_test_scope(scope(EARLY_HARNESS, {MODULE}, "harness"))
    graph.register_test_scope(scope(HARNESS, {HARNESS_MODULE}, "harness"))
    return graph


class SaveIndex:
    """An indexer that answers the two questions the save targets ask of it.

    Attributes:
        requirement_graph: The graph the targets read.
        rows: The files the index holds an export/import row for.
        placed: The files whose path is placed as a test.
    """

    def __init__(
        self,
        requirement_graph: ScopedRequirementModel,
        rows: FrozenSet[str],
        placed: FrozenSet[str],
    ) -> None:
        self.requirement_graph = requirement_graph
        self.rows = rows
        self.placed = placed

    def holds_export_row(self, filepath: str) -> bool:
        return filepath in self.rows

    def is_file_placed_as_test(self, filepath: str) -> bool:
        return filepath in self.placed


def save_index() -> SaveIndex:
    """Return an index over the layout."""
    return SaveIndex(
        target_graph(),
        rows=frozenset(
            {ENTRY, MODULE, EARLY_HARNESS, HARNESS, HARNESS_MODULE, ROW_WITHOUT_SCOPE}
        ),
        placed=frozenset({ENTRY, NEW_PLACED}),
    )


class TargetCase(NamedTuple):
    """A saved file, its text, and its two targets."""

    name: str
    filepath: str
    text: str
    tester: Optional[str]
    check: Optional[str]


CASES = (
    TargetCase("entry point", ENTRY, EXPORT_TEXT, ENTRY, ENTRY),
    TargetCase("module under an entry point", MODULE, PLAIN_TEXT, ENTRY, ENTRY),
    TargetCase(
        "module under a harness only", HARNESS_MODULE, PLAIN_TEXT, None, HARNESS
    ),
    TargetCase("harness", HARNESS, EXPORT_TEXT, None, HARNESS),
    TargetCase(
        "placed file with no row and export text",
        NEW_PLACED,
        EXPORT_TEXT,
        NEW_PLACED,
        NEW_PLACED,
    ),
    TargetCase(
        "placed file with no row and no export text",
        NEW_PLACED,
        PLAIN_TEXT,
        None,
        None,
    ),
    TargetCase(
        "unplaced file with no row and export text",
        NEW_UNPLACED,
        EXPORT_TEXT,
        None,
        NEW_UNPLACED,
    ),
    TargetCase(
        "module with no row and no export text", NEW_MODULE, PLAIN_TEXT, None, None
    ),
    TargetCase(
        "file with a row but no scope, and export text in its buffer",
        ROW_WITHOUT_SCOPE,
        EXPORT_TEXT,
        None,
        None,
    ),
)

CASE_IDS = [case.name for case in CASES]
