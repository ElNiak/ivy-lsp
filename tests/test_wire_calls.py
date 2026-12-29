"""One CALLS resolver for every build (engine-landing 393).

``wire_calls`` adds one ``CALLS`` edge from each source of a call to each holder of
its target. The holders of a name from a file are the symbol nodes of exactly that
qualified name in the file itself, else those in the file's File scope. A call in an
action's body comes from the node on its row's line; a call credited to a monitored
or implemented action comes from each holder of that action's name. A build that
has no test scopes reads a file's own include closure as its File scope.
"""

from __future__ import annotations

import os
from typing import Callable, Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

import ivy.ivy_ast  # noqa: F401
import pytest

from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.parsing.symbols import SymbolReference
from ivy_lsp.core.semantic.edges import SemanticEdgeType
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.model_builder import (
    PrecomputedFileData,
    build_semantic_model,
    wire_calls,
)
from ivy_lsp.core.semantic.nodes import SymbolNode, TypeNode
from ivy_lsp.infra.config import reset_config
from tests.helpers.call_edges import write_texts

pytestmark = [pytest.mark.unit]

A, B, C, D = "/w/a.ivy", "/w/b.ivy", "/w/c.ivy", "/w/d.ivy"


@pytest.fixture(autouse=True)
def _fresh_config():
    reset_config()
    yield
    reset_config()


def _symbol(qualified_name: str, file: str, line: int) -> SymbolNode:
    """An action node on a 1-based line, as the model converter makes one."""
    return SymbolNode(
        id=f"{file}:{line}:{qualified_name}:symbol",
        name=qualified_name.rsplit(".", 1)[-1],
        qualified_name=qualified_name,
        kind="action",
        file=file,
        line=line,
    )


def _model(*nodes) -> SemanticModel:
    model = SemanticModel()
    for node in nodes:
        model.add_node(node)
    return model


def _call(
    source: str, target: str, file: str, line: int, source_line: Optional[int] = None
) -> SymbolReference:
    """A call reference; ``line`` and ``source_line`` are 0-based."""
    return SymbolReference(
        source_name=source,
        target_name=target,
        kind="call",
        line=line,
        file_path=file,
        source_line=source_line,
    )


def _scopes(table: Dict[str, Set[str]]) -> Callable[[str], FrozenSet[str]]:
    return lambda path: frozenset(table.get(path, {path}))


def _calls(model: SemanticModel) -> Set[Tuple[str, str]]:
    out = set()
    for node in model.get_nodes_by_type(SymbolNode):
        for etype, target in model.get_outgoing(node.id):
            assert etype == SemanticEdgeType.CALLS
            out.add((node.id, target))
    return out


class TestTheHoldersOfAName:
    def test_a_holder_in_the_callers_own_file_is_the_only_one(self):
        go, own, other = _symbol("go", A, 5), _symbol("bar", A, 2), _symbol("bar", B, 1)
        model = _model(go, own, other)
        wire_calls(model, [_call("go", "bar", A, 5, 4)], _scopes({A: {A, B}}))
        assert _calls(model) == {(go.id, own.id)}

    def test_else_each_holder_in_the_file_scope_and_none_outside(self):
        go = _symbol("go", A, 5)
        in_b, in_c, in_d = (
            _symbol("bar", B, 1),
            _symbol("bar", C, 1),
            _symbol("bar", D, 1),
        )
        model = _model(go, in_b, in_c, in_d)
        wire_calls(model, [_call("go", "bar", A, 5, 4)], _scopes({A: {A, B, C}}))
        assert _calls(model) == {(go.id, in_b.id), (go.id, in_c.id)}

    def test_a_type_node_is_never_a_holder(self):
        go, in_b = _symbol("go", A, 5), _symbol("bar", B, 1)
        type_in_a = TypeNode(
            id=f"{A}:1:bar:type", name="bar", qualified_name="bar", file=A, line=1
        )
        model = _model(go, type_in_a, in_b)
        wire_calls(model, [_call("go", "bar", A, 5, 4)], _scopes({A: {A, B}}))
        assert _calls(model) == {(go.id, in_b.id)}

    def test_a_name_matches_by_its_whole_qualified_name_never_its_leaf(self):
        go, nested, top = (
            _symbol("go", A, 5),
            _symbol("frame.log", A, 2),
            _symbol("send", A, 3),
        )
        model = _model(go, nested, top)
        refs = [_call("go", "log", A, 5, 4), _call("go", "x.send", A, 6, 4)]
        assert wire_calls(model, refs, _scopes({})) == 0
        assert _calls(model) == set()

    def test_each_source_gets_an_edge_to_each_target(self):
        handle_b, handle_c = _symbol("handle", B, 1), _symbol("handle", C, 1)
        log_b, log_c = _symbol("log", B, 2), _symbol("log", C, 2)
        model = _model(handle_b, handle_c, log_b, log_c)
        wire_calls(model, [_call("handle", "log", A, 3)], _scopes({A: {A, B, C}}))
        assert _calls(model) == {
            (handle_b.id, log_b.id),
            (handle_b.id, log_c.id),
            (handle_c.id, log_b.id),
            (handle_c.id, log_c.id),
        }


class TestTheSource:
    def test_an_actions_call_comes_from_the_node_on_its_row_line(self):
        # A row's 0-based line 9 is its node's 1-based line 10, not the node on 11.
        on_row, next_line, bar = (
            _symbol("go", A, 10),
            _symbol("go", A, 11),
            _symbol("bar", A, 1),
        )
        model = _model(on_row, next_line, bar)
        wire_calls(model, [_call("go", "bar", A, 12, 9)], _scopes({}))
        assert _calls(model) == {(on_row.id, bar.id)}

    def test_with_no_node_on_the_row_line_the_nearest_one_above_the_call(self):
        far, near, below, bar = (
            _symbol("go", A, 2),
            _symbol("go", A, 5),
            _symbol("go", A, 20),
            _symbol("bar", A, 1),
        )
        model = _model(far, near, below, bar)
        wire_calls(model, [_call("go", "bar", A, 8, 6)], _scopes({}))
        assert _calls(model) == {(near.id, bar.id)}

    def test_the_call_line_itself_counts_as_above(self):
        on_call, bar = _symbol("go", A, 9), _symbol("bar", A, 1)
        model = _model(on_call, bar)
        wire_calls(model, [_call("go", "bar", A, 8, 6)], _scopes({}))
        assert _calls(model) == {(on_call.id, bar.id)}

    def test_with_every_node_below_the_call_there_is_no_source(self):
        model = _model(_symbol("go", A, 20), _symbol("bar", A, 1))
        assert wire_calls(model, [_call("go", "bar", A, 8, 6)], _scopes({})) == 0

    def test_an_actions_call_never_comes_from_another_file(self):
        in_b, bar = _symbol("go", B, 5), _symbol("bar", A, 1)
        model = _model(in_b, bar)
        assert (
            wire_calls(model, [_call("go", "bar", A, 5, 4)], _scopes({A: {A, B}})) == 0
        )

    def test_a_credited_call_comes_from_each_holder_of_the_action(self):
        handle_b, handle_c, log = (
            _symbol("handle", B, 1),
            _symbol("handle", C, 1),
            _symbol("log", A, 1),
        )
        model = _model(handle_b, handle_c, log)
        wire_calls(model, [_call("handle", "log", A, 4)], _scopes({A: {A, B, C}}))
        assert _calls(model) == {(handle_b.id, log.id), (handle_c.id, log.id)}

    def test_a_credited_call_prefers_the_action_in_its_own_file(self):
        own, in_b, log = (
            _symbol("handle", A, 2),
            _symbol("handle", B, 1),
            _symbol("log", A, 1),
        )
        model = _model(own, in_b, log)
        wire_calls(model, [_call("handle", "log", A, 4)], _scopes({A: {A, B}}))
        assert _calls(model) == {(own.id, log.id)}


class TestTheEdges:
    def test_an_action_calling_itself_gets_a_self_edge(self):
        rec = _symbol("rec", A, 1)
        model = _model(rec)
        wire_calls(model, [_call("rec", "rec", A, 1, 0)], _scopes({}))
        assert _calls(model) == {(rec.id, rec.id)}

    def test_no_source_or_no_target_gives_no_edge(self):
        model = _model(_symbol("go", A, 5), _symbol("bar", A, 1))
        refs = [_call("nobody", "bar", A, 5, 4), _call("go", "nothing", A, 5, 4)]
        assert wire_calls(model, refs, _scopes({})) == 0
        assert model.edge_count() == 0

    def test_it_returns_the_number_of_edges_it_added(self):
        go, bar_b, bar_c = (
            _symbol("go", A, 5),
            _symbol("bar", B, 1),
            _symbol("bar", C, 1),
        )
        model = _model(go, bar_b, bar_c)
        refs = [_call("go", "bar", A, 5, 4), _call("go", "bar", A, 6, 4)]
        scope = _scopes({A: {A, B, C}})
        assert wire_calls(model, refs, scope) == 2
        assert wire_calls(model, refs, scope) == 0

    def test_paths_compare_normalized(self):
        go, bar = _symbol("go", "/w/./a.ivy", 5), _symbol("bar", "/w/x/../b.ivy", 1)
        model = _model(go, bar)
        scope = _scopes({A: {"/w/sub/../b.ivy"}})
        wire_calls(model, [_call("go", "bar", "/w/q/../a.ivy", 5, 4)], scope)
        assert _calls(model) == {(go.id, bar.id)}

    def test_a_reference_with_no_file_gives_no_edge(self):
        model = _model(_symbol("go", A, 5), _symbol("bar", A, 1))
        ref = SymbolReference(source_name="go", target_name="bar", kind="call", line=5)
        assert wire_calls(model, [ref], _scopes({})) == 0

    def test_a_files_scope_is_asked_for_once(self):
        asked: List[str] = []

        def scope_of(path: str) -> Iterable[str]:
            asked.append(path)
            return {A, B}

        model = _model(_symbol("go", A, 5), _symbol("bar", B, 1), _symbol("baz", B, 2))
        refs = [
            _call("go", "bar", A, 5, 4),
            _call("go", "baz", A, 6, 4),
            _call("go", "bar", A, 7, 4),
        ]
        assert wire_calls(model, refs, scope_of) == 2
        assert asked == [A]


# -- A build with no test scopes: the file's own include closure ------------


def _resolver(root: str) -> Callable[[str, str], Optional[str]]:
    def resolve(name: str, _from_file: str) -> Optional[str]:
        path = os.path.join(root, name + ".ivy")
        return path if os.path.isfile(path) else None

    return resolve


def _build(root: str, resolver) -> SemanticModel:
    """A build from parser-free rows; the builder reads each file's include lines."""
    from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor

    names = sorted(f for f in os.listdir(root) if f.endswith(".ivy"))
    extractor = TieredExtractor(skip_tier1=True)
    rows: Dict[str, PrecomputedFileData] = {}
    for name in names:
        path = os.path.join(root, name)
        with open(path) as fh:
            result = extractor.extract(fh.read(), path)
        rows[path] = PrecomputedFileData(
            symbols=[s.to_dict() for s in result.symbols],
            tier_used=result.tier_used,
        )
    model = build_semantic_model(
        root=root,
        find_files_fn=lambda _root: names,
        include_resolver=resolver,
        precomputed_extractions=rows,
    )
    assert model is not None
    return model


def _named_calls(model: SemanticModel) -> Set[Tuple[str, str]]:
    return {
        (model.get_node(s).qualified_name, os.path.basename(model.get_node(t).file))
        for s, t in _calls(model)
    }


GO = "#lang ivy1.7\n\n{includes}\naction go(c:cid) = {{\n    call bar(c)\n}}\n"
BAR = "#lang ivy1.7\n\n{includes}\naction bar(c:cid)\n"


def _inc(*names: str) -> str:
    return "".join(f"include {n}\n" for n in names)


class TestABuildWithoutTestScopes:
    def test_the_closure_is_transitive_and_reaches_no_other_file(self, tmp_path):
        root = write_texts(
            tmp_path,
            {
                "a.ivy": GO.format(includes=_inc("b")),
                "b.ivy": "#lang ivy1.7\n\ninclude c\n",
                "c.ivy": BAR.format(includes=""),
                "d.ivy": BAR.format(includes=""),
            },
        )
        assert _named_calls(_build(root, _resolver(root))) == {("go", "c.ivy")}

    def test_an_include_cycle_ends(self, tmp_path):
        root = write_texts(
            tmp_path,
            {
                "a.ivy": GO.format(includes=_inc("b")),
                "b.ivy": "#lang ivy1.7\n\ninclude a\ninclude c\n",
                "c.ivy": BAR.format(includes=_inc("b")),
            },
        )
        assert _named_calls(_build(root, _resolver(root))) == {("go", "c.ivy")}

    def test_an_unresolved_include_is_skipped(self, tmp_path):
        root = write_texts(
            tmp_path,
            {
                "a.ivy": GO.format(includes=_inc("missing", "b")),
                "b.ivy": BAR.format(includes=""),
            },
        )
        assert _named_calls(_build(root, _resolver(root))) == {("go", "b.ivy")}

    def test_with_no_include_resolver_the_scope_is_the_file_alone(self, tmp_path):
        root = write_texts(
            tmp_path,
            {
                "a.ivy": GO.format(includes=_inc("b")),
                "b.ivy": BAR.format(includes=""),
                "own.ivy": (
                    "#lang ivy1.7\n\naction bar(c:cid)\n"
                    "action go2(c:cid) = {\n    call bar(c)\n}\n"
                ),
            },
        )
        assert _named_calls(_build(root, None)) == {("go2", "own.ivy")}

    def test_a_parsed_files_closure_is_its_own_include_lines(self, tmp_path):
        # Ivy's parse of top.ivy lists frame among its includes (pulled in through
        # shared.ivy). Resolved from top.ivy's own folder, frame would be the decoy
        # t/frame.ivy, which no include chain from top.ivy reaches.
        files = {
            "types.ivy": "#lang ivy1.7\n\ntype cid\n",
            "frame.ivy": "#lang ivy1.7\n\ninclude types\naction bar(c:cid)\n",
            "shared.ivy": "#lang ivy1.7\n\ninclude frame\n",
            "t/top.ivy": (
                "#lang ivy1.7\n\ninclude shared\n"
                "action go(c:cid) = {\n    call bar(c)\n}\n"
            ),
            "t/frame.ivy": "#lang ivy1.7\n\ntype cid\naction bar(c:cid)\n",
        }
        root = os.path.realpath(tmp_path)
        for rel, text in files.items():
            os.makedirs(os.path.dirname(os.path.join(root, rel)), exist_ok=True)
            with open(os.path.join(root, rel), "w") as fh:
                fh.write(text)
        records: list = []
        model = build_semantic_model(
            root=root,
            find_files_fn=lambda _root: sorted(files),
            include_resolver=IncludeResolver(root).resolve,
            file_records=records,
        )
        assert model is not None
        assert {r.file: r.tier for r in records} == dict.fromkeys(files, 1)
        assert {
            (
                model.get_node(s).qualified_name,
                os.path.relpath(model.get_node(t).file, root),
            )
            for s, t in _calls(model)
        } == {("go", "frame.ivy")}

    def test_under_a_symlinked_root_the_closure_reads_real_paths(self, tmp_path):
        real = tmp_path / "real"
        real.mkdir()
        linked = tmp_path / "linked"
        os.symlink(real, linked)
        root = write_texts(
            linked,
            {
                "a.ivy": GO.format(includes=_inc("b")),
                "b.ivy": "#lang ivy1.7\n\ninclude c\n",
                "c.ivy": BAR.format(includes=""),
            },
        )
        resolver = IncludeResolver(root)
        # The resolver answers with the real path, never the build's own form.
        assert resolver.resolve("b", os.path.join(root, "a.ivy")) == str(real / "b.ivy")
        assert _named_calls(_build(root, resolver.resolve)) == {("go", "c.ivy")}
