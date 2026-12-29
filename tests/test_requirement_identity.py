"""One written requirement statement is one row, with one id, whoever reads it.

A requirement is a ``require``, ``ensure``, ``assume`` or ``assert`` statement as
written: it is counted once, in the file and on the line that hold it, whether or not a
module's body holds it, and however many ``instance`` lines expand that module. Its id
is ``file:line:n``, where ``n`` counts, from 0, the requirement statements that start on
the line. Ivy's parser, its lexer and the pattern tokens must give a file the same ids,
targets and kinds.

A graph keeps the first of two rows with one id and says so.
"""

from __future__ import annotations

import gzip
import logging
import os
import pickle

import ivy  # noqa: F401
import pytest

from ivy_lsp.core.analysis import requirement_graph as requirement_graph_module
from ivy_lsp.core.analysis.requirement_extractor import extract_requirements_full
from ivy_lsp.core.analysis.requirement_graph import (
    RequirementGraph,
    RequirementNode,
    StateWrite,
)
from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.core.semantic.rfc_annotations import parse_file_rfc_annotations
from tests.helpers.requirement_tiers import FILENAME, TIERS, requirement_rows

pytestmark = pytest.mark.unit

HEAD = "#lang ivy1.7\ntype t\naction step(x:t)\naction halt(x:t)\nvar flag : bool\n"

# Each source, below HEAD's five lines, and the rows every tier gives it: the 0-based
# line under HEAD, the place on that line, the kind, the monitor's kind and the target.
WRITTEN = {
    "a statement on each line, blank lines and comments between": (
        "before step {\n\n    # require false;\n    require x = x;\n\n"
        "    ensure x = x\n}\n",
        [(3, 0, "require", "before", "step"), (5, 0, "ensure", "before", "step")],
    ),
    "two statements on one line": (
        "before step {\n    require x = x; assert flag;\n}\n",
        [(1, 0, "require", "before", "step"), (1, 1, "assert", "before", "step")],
    ),
    "a one-line if and else, no semicolon": (
        "after step {\n    if flag { ensure flag } else { ensure x = x }\n}\n",
        [(1, 0, "ensure", "after", "step"), (1, 1, "ensure", "after", "step")],
    ),
    "two monitors on one line": (
        "before step { require flag } after step { ensure flag }\n",
        [(0, 0, "require", "before", "step"), (0, 1, "ensure", "after", "step")],
    ),
    "both halves of an around": (
        "around step {\n    require flag; ...\n    ensure flag;\n}\n",
        [(1, 0, "require", "before", "step"), (2, 0, "ensure", "after", "step")],
    ),
    "a while loop's invariant, which is no statement": (
        "action spin = {\n    while flag invariant flag {\n        assume flag;\n"
        "        flag := false\n    }\n}\n",
        [(2, 0, "assume", "direct", "spin")],
    ),
    "a module nothing instantiates": (
        "module mm = {\n    action go = {\n        assert flag\n    }\n"
        "    before go {\n        require flag;\n    }\n}\n",
        [(2, 0, "assert", "direct", "mm.go"), (5, 0, "require", "before", "mm.go")],
    ),
    "a module instantiated twice": (
        "module mm(p) = {\n    action go(x:t)\n    before go {\n        require p;\n"
        "    }\n}\ninstance one : mm(flag)\ninstance two : mm(flag)\n",
        [(3, 0, "require", "before", "mm.go")],
    ),
    "a module in an object, an object and a module in the module": (
        "object o = {\n    module mm = {\n        action go(x:t)\n"
        "        object inner = {\n            action deep\n"
        "            before deep { require flag; }\n"
        "            before go { require flag; }\n        }\n"
        "        module nn = {\n            action low\n"
        "            before low { require flag; }\n"
        "            before go { require flag; }\n        }\n"
        "        instance sub : nn\n    }\n    instance bar : mm\n}\n",
        [
            (5, 0, "require", "before", "o.mm.inner.deep"),
            (6, 0, "require", "before", "o.mm.go"),
            (10, 0, "require", "before", "o.mm.nn.low"),
            (11, 0, "require", "before", "o.mm.go"),
        ],
    ),
    "a monitor in a module on an action declared outside it": (
        "object o = {\n    action near\n    module mm = {\n"
        "        before near { require flag; }\n"
        "        before step { require flag; }\n    }\n    instance bar : mm\n}\n",
        [
            (3, 0, "require", "before", "o.near"),
            (4, 0, "require", "before", "step"),
        ],
    ),
}


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("shape", list(WRITTEN))
def test_every_tier_gives_a_statement_one_id_target_and_kind(shape, tier):
    body, want = WRITTEN[shape]
    rows = requirement_rows(HEAD + body, tier)
    first = HEAD.count("\n")
    assert sorted(
        (r.line, r.id, r.kind, r.mixin_kind, r.monitor_action) for r in rows
    ) == [
        (first + line, f"{FILENAME}:{first + line}:{n}", kind, mixin, target)
        for line, n, kind, mixin, target in want
    ]


def test_a_modules_assignments_are_read_where_it_is_instantiated():
    """The requirement is on the module's line, the assignment on the instance's."""
    source = HEAD + (
        "module mm = {\n    action go = {\n        assume flag;\n"
        "        flag := false\n    }\n}\ninstance bar : mm\n"
    )
    result = IvyParserWrapper().parse(source, FILENAME)
    assert result.success, result.errors

    rows, writes = extract_requirements_full(result.ast, FILENAME, source)
    assert [r.line for r in rows] == [7]
    assert writes == [StateWrite("flag", FILENAME, 11, "bar.go")]


LIBRARY = (
    "#lang ivy1.7\nmodule lib_mm = {\n    action go\n    before go {\n"
    "        require true;\n    }\n    action run = {\n        assert true\n    }\n}\n"
)


def test_a_modules_statements_belong_to_the_file_that_writes_them(tmp_path):
    """None is counted on another file's ``instance`` line; its writes still are."""
    (tmp_path / "lib_file.ivy").write_text(
        LIBRARY.replace(
            "action run = {", "var b : bool\n    action run = {\n b := true;"
        )
    )
    user = tmp_path / "user.ivy"
    source = "#lang ivy1.7\ninclude lib_file\ninstance one : lib_mm\n"
    user.write_text(source)

    def beside(name, _from_file):
        return str(tmp_path / f"{name}.ivy")

    result = IvyParserWrapper(resolve_callback=beside).parse(source, str(user))
    assert result.success, result.errors

    rows, writes = extract_requirements_full(result.ast, str(user), source)
    assert rows == []
    assert [(os.path.basename(w.file), w.line, w.action) for w in writes] == [
        ("user.ivy", 2, "one.run")
    ]


def test_a_requirement_and_the_tags_on_its_line_are_two_nodes():
    """The model holds both by id, so neither may take the other's place."""
    source = HEAD + "before step {\n    require flag; # [rfc9000:4.1]\n}\n"
    rows = requirement_rows(source, "ast")
    tags = parse_file_rfc_annotations(source, FILENAME)
    assert [(n.file, n.line) for n in rows] == [(n.file, n.line) for n in tags]
    assert {n.id for n in rows}.isdisjoint(n.id for n in tags)


def _row(rid: str, text: str) -> RequirementNode:
    return RequirementNode(
        id=rid,
        kind="require",
        formula_text=text,
        line=1,
        start_col=0,
        file="/f.ivy",
        monitor_action="act",
        mixin_kind="before",
        extraction_tier="ast",
    )


class TestAGraphKeepsTheFirstRowOfAnId:
    def test_a_second_row_is_left_out_with_a_warning(self, caplog):
        graph = RequirementGraph()
        with caplog.at_level(logging.WARNING, logger=requirement_graph_module.__name__):
            graph.add_requirement(_row("/f.ivy:1:0", "first"))
            assert caplog.records == []
            graph.add_requirement(_row("/f.ivy:1:0", "second"))
        assert graph.requirements["/f.ivy:1:0"].formula_text == "first"
        assert "/f.ivy:1:0" in caplog.text

    def test_a_merge_does_alike_and_is_quiet_on_the_same_row(self, caplog):
        graph, same, other = (RequirementGraph() for _ in range(3))
        graph.add_requirement(_row("/f.ivy:1:0", "first"))
        same.add_requirement(_row("/f.ivy:1:0", "first"))
        other.add_requirement(_row("/f.ivy:1:0", "second"))
        with caplog.at_level(logging.WARNING, logger=requirement_graph_module.__name__):
            graph.merge_from(same)
            assert caplog.records == []
            graph.merge_from(other)
        assert graph.requirements["/f.ivy:1:0"].formula_text == "first"
        assert "/f.ivy:1:0" in caplog.text

    def test_a_file_read_again_replaces_its_rows_quietly(self, caplog):
        graph = RequirementGraph()
        graph.add_requirement(_row("/f.ivy:1:0", "first"))
        with caplog.at_level(logging.WARNING, logger=requirement_graph_module.__name__):
            graph.add_file_requirements("/f.ivy", [_row("/f.ivy:1:0", "second")])
        assert graph.requirements["/f.ivy:1:0"].formula_text == "second"
        assert caplog.records == []


def test_a_graph_of_an_earlier_format_is_stale(tmp_path, monkeypatch):
    """2 held ids ``file:line``, 3 no ``trivial``, 4 ``col``, 5 requirements alone.

    6 did not say which actions and state variables an instance copied, 7 named the
    assignments of the light tiers as they are written.
    """
    from ivy_lsp.core.workspace.context import _load_pickle

    path = tmp_path / "requirement_graph.pickle.gz"
    for stamp, loads in (
        (2, False),
        (3, False),
        (4, False),
        (5, False),
        (6, False),
        (7, False),
        (None, True),
    ):
        with monkeypatch.context() as m:
            if stamp is not None:
                m.setattr(requirement_graph_module, "REQUIREMENT_GRAPH_FORMAT", stamp)
            graph = ScopedRequirementModel()
            graph.add_requirement(_row("/f.ivy:1", "first"))
            with gzip.open(path, "wb") as stored:
                pickle.dump(graph, stored)
        assert (_load_pickle(str(path), "requirement_graph", "p") is not None) is loads
