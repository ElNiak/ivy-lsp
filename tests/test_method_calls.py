"""The member a method call through a value names (engine-landing 412, 414).

``method_members`` finds the member ``m`` of a call ``v.m`` as Ivy's compiler does
(``compile_field_reference_rec``, ``ivy/ivy_compiler.py:162-200``): ``S.m`` when
Ivy finds it as a symbol or an action, else ``parent(S).m``, with no member at all
when neither is found; then each variant's own ``V.m``. Ivy looks a member up in
``sig.symbols`` and ``top_context.actions`` only, so an object named ``S.m`` does
not stop the search. ``wire_calls`` reads the model through that rule.

A receiver written through fields (``v.f.g.m``) takes one step per field, each
found by the same rule (``S.f`` before ``parent(S).f``) and each a struct field or
a destructor of one argument; the step's sort is the next one's ``S``
(engine-landing 414). With no receiver, the holder is the name's longest declared
prefix. Field and destructor rows make no model node, so ``wire_calls`` reads them
from its field table, scoped as a name's nodes are.

A local initialised by a bare field read (``var w := p.f``, ``var w := S.f(p)``)
takes the sort the field steps to when it is a dotted name, as a call's declared
return sort types one. A local initialised by a read of a state variable
(``var q := sv``, ``var w := p.sv``) takes the variable's sort the same way.
"""

from __future__ import annotations

from typing import Callable, Dict, FrozenSet, Optional, Sequence, Set, Tuple, Union

import pytest

from ivy_lsp.core.parsing.symbols import SymbolReference
from ivy_lsp.core.semantic.method_calls import (
    MissingMember,
    Receiver,
    chain_sort,
    method_members,
    missing_member,
)
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.model_builder import wire_calls
from ivy_lsp.core.semantic.nodes import SymbolNode
from ivy_lsp.infra.config import reset_config

pytestmark = [pytest.mark.unit]

A = "/w/a.ivy"
B = "/w/b.ivy"

# A field table as ``wire_calls`` takes it: each field's or destructor's rows, by
# qualified name, as (file, member kind, the sort a field chain steps to).
Fields = Dict[str, Sequence[Tuple[str, str, Optional[str]]]]


@pytest.fixture(autouse=True)
def _fresh_config():
    reset_config()
    yield
    reset_config()


def _node(qualified_name: str, kind: str, line: int) -> SymbolNode:
    """A node of *kind* in ``A`` on a 1-based line, as the model converter makes one."""
    return SymbolNode(
        id=f"{A}:{line}:{qualified_name}:symbol",
        name=qualified_name.rsplit(".", 1)[-1],
        qualified_name=qualified_name,
        kind=kind,
        file=A,
        line=line,
    )


def _wired(
    nodes: Sequence[SymbolNode],
    written: str,
    sort: Union[str, Receiver],
    variants: Dict[str, Sequence[str]],
    also: Sequence[Tuple[str, str, Union[str, Receiver]]] = (),
    fields: Optional[Fields] = None,
    scope: Optional[Callable[[str], FrozenSet[str]]] = None,
) -> Set[Tuple[str, str]]:
    """The ``CALLS`` edges of ``user.go`` calling *written* on a value of *sort*.

    *sort* is the value's written sort, or how its sort is known (a
    :class:`Receiver`); *also* adds a call of each ``(source, written, sort)`` from
    another action; *fields* is the build's field table, None for none; *scope* is
    ``A``'s File scope, ``A`` alone by default. Every call is written in ``A``.
    """
    model = SemanticModel()
    calls_made = [("user.go", written, sort), *also]
    for number, (source, _, _) in enumerate(calls_made):
        model.add_node(_node(source, "action", 10 + 10 * number))
    for node in nodes:
        model.add_node(node)
    calls = [
        SymbolReference(
            source_name=source,
            target_name=name,
            kind="call",
            line=10 + 10 * number,
            file_path=A,
            source_line=9 + 10 * number,
            receiver=(
                of_sort if isinstance(of_sort, Receiver) else Receiver(sort=of_sort)
            ),
        )
        for number, (source, name, of_sort) in enumerate(calls_made)
    ]
    scope_of = scope or (lambda path: frozenset({path}))
    if fields is None:
        wire_calls(model, calls, scope_of, variants=variants)
    else:
        wire_calls(model, calls, scope_of, variants=variants, fields=fields)
    return {
        (source.qualified_name, model.get_node(target).qualified_name)
        for source in model.get_nodes_by_type(SymbolNode)
        for _, target in model.get_outgoing(source.id)
    }


class _Names:
    """A lookup that declares exactly *names*, with *variants*.

    *fields* are the field steps (a member's name and the sort it steps to, as
    written), *states* the state variables (a name and its sort) and *returns*
    the declared return sorts (a member's name and its sort), none by default;
    each of them is declared too.
    """

    def __init__(
        self,
        names: Set[str],
        variants: Dict[str, Sequence[str]],
        fields: Optional[Dict[str, str]] = None,
        states: Optional[Dict[str, str]] = None,
        returns: Optional[Dict[str, str]] = None,
    ) -> None:
        self._names = names
        self._variants = variants
        self._fields = fields or {}
        self._states = states or {}
        self._returns = returns or {}

    def declared(self, name: str) -> bool:
        return any(
            name in table
            for table in (self._names, self._fields, self._states, self._returns)
        )

    def state_sort(self, name: str) -> Optional[str]:
        return self._states.get(name)

    def return_sort(self, name: str) -> Optional[str]:
        return self._returns.get(name)

    def variants(self, sort: str) -> Sequence[str]:
        return self._variants.get(sort, ())

    def field_sort(self, name: str) -> Optional[str]:
        return self._fields.get(name)


class TestTheMemberIsWhatIvyFinds:
    @pytest.mark.parametrize("kind", ["destructor", "constructor"])
    def test_a_destructor_or_constructor_named_as_the_sorts_member_is_declared(
        self, kind
    ):
        # `o.t.m` is a destructor or a constructor: Ivy finds it in `sig.symbols`
        # (`ivy_compiler.py:177-180`), so the search stops there and `o.m`, an
        # action, is not the member.
        declared = [_node("o.t.m", kind, 3), _node("o.m", "action", 6)]
        assert _wired(declared, "x.m", "o.t", {}) == set()
        # Positive control: without the `o.t.m` node, the same call is `o.m`.
        assert _wired([_node("o.m", "action", 6)], "x.m", "o.t", {}) == {
            ("user.go", "o.m")
        }

    def test_an_object_named_as_the_sorts_member_does_not_stop_the_search(self):
        # `x:o.t`, `object o.t.m` nested in `o.t`, `action o.m`: Ivy's lookup of
        # `o.t.m` finds no symbol and no action, so the call is `o.m`.
        nodes = [_node("o.t.m", "object", 3), _node("o.m", "action", 6)]
        assert _wired(nodes, "x.m", "o.t", {}) == {("user.go", "o.m")}

    def test_an_action_named_as_the_sorts_member_is_the_member(self):
        nodes = [_node("o.t.m", "action", 3), _node("o.m", "action", 6)]
        assert _wired(nodes, "x.m", "o.t", {}) == {("user.go", "o.t.m")}


class TestNoBaseMemberMeansNoMember:
    def test_a_variants_member_alone_is_no_member(self):
        # Neither `frame.handle` nor `handle` is declared: Ivy rejects the call,
        # so `frame.ack.handle` is no member either.
        lookup = _Names({"frame.ack.handle"}, {"frame": ["frame.ack"]})
        assert method_members("f.handle", Receiver(sort="frame"), lookup) == []

    def test_a_variants_member_alone_gives_no_edge(self):
        # `user.go` calls `f.handle`, which only `frame.ack` declares: no edge.
        # `user.other` calls `f.show`, which `frame` declares: its edge and the
        # variant's are present.
        nodes = [
            _node("frame.ack.handle", "action", 5),
            _node("frame.show", "action", 6),
            _node("frame.ack.show", "action", 7),
        ]
        edges = _wired(
            nodes,
            "f.handle",
            "frame",
            {"frame": ["frame.ack"]},
            also=[("user.other", "f.show", "frame")],
        )
        assert {edge for edge in edges if edge[0] == "user.go"} == set()
        assert {edge for edge in edges if edge[0] == "user.other"} == {
            ("user.other", "frame.show"),
            ("user.other", "frame.ack.show"),
        }

    def test_a_base_found_by_the_parent_step_keeps_the_variants(self):
        lookup = _Names({"handle", "frame.ack.handle"}, {"frame": ["frame.ack"]})
        assert method_members("f.handle", Receiver(sort="frame"), lookup) == [
            "handle",
            "frame.ack.handle",
        ]


class TestAFieldStep:
    """Each field of a receiver's chain is one step, found as a member is (414's R4).

    Red on the base: a written name of three parts or more with a receiver had no
    member at all, and a state variable's holder was the name without its last part.
    """

    def test_the_sorts_own_field_comes_before_the_parents(self):
        # `x:o.s`, `x.f.m`: `o.s.f` (sort `t`) is the step, never `o.f` (sort `u`),
        # though both are fields and both sorts declare `m`.
        lookup = _Names({"t.m", "u.m"}, {}, fields={"o.s.f": "t", "o.f": "u"})
        assert method_members("x.f.m", Receiver(sort="o.s"), lookup) == ["t.m"]

    def test_with_no_own_field_the_parents_field_is_the_step(self):
        # No `o.s.f`: the step is `o.f`, the field beside the sort (a top-level
        # struct's fields, and a named struct's in an object, are named so).
        lookup = _Names({"t.m", "u.m"}, {}, fields={"o.f": "u"})
        assert method_members("x.f.m", Receiver(sort="o.s"), lookup) == ["u.m"]

    def test_a_declared_own_member_that_is_no_field_ends_the_walk(self):
        # `o.s.f` is declared (a function, an action) yet steps nowhere: Ivy takes
        # it before `o.f`, so the field beside the sort is never the step.
        lookup = _Names({"o.s.f", "t.m", "u.m"}, {}, fields={"o.f": "u"})
        assert method_members("x.f.m", Receiver(sort="o.s"), lookup) == []
        # Positive control: without `o.s.f` the same walk reaches `u.m`.
        lookup = _Names({"t.m", "u.m"}, {}, fields={"o.f": "u"})
        assert method_members("x.f.m", Receiver(sort="o.s"), lookup) == ["u.m"]

    def test_fields_chain_to_any_depth(self):
        lookup = _Names({"cs.m"}, {}, fields={"a.b": "bs", "bs.c": "cs"})
        assert method_members("x.b.c.m", Receiver(sort="a"), lookup) == ["cs.m"]

    def test_a_field_of_a_bracketed_sort_ends_the_walk(self):
        # `items : vector[t]` (R5): the member is a library declaration's.
        lookup = _Names({"vector[t].m"}, {}, fields={"s.items": "vector[t]"})
        assert method_members("x.items.m", Receiver(sort="s"), lookup) == []
        # Positive control: a dotted sort's member is found by the same walk.
        lookup = _Names({"vt.m"}, {}, fields={"s.items": "vt"})
        assert method_members("x.items.m", Receiver(sort="s"), lookup) == ["vt.m"]

    def test_the_last_sorts_variants_follow_its_member(self):
        lookup = _Names(
            {"frame.handle", "frame.ack.handle"},
            {"frame": ["frame.ack"]},
            fields={"p.f": "frame"},
        )
        assert method_members("x.f.handle", Receiver(sort="p"), lookup) == [
            "frame.handle",
            "frame.ack.handle",
        ]

    def test_a_state_variables_chain_starts_at_its_longest_declared_prefix(self):
        # `st.p.b.m`, no receiver: Ivy tries the whole name first, so the holder is
        # `st.p` (sort `top`, field `top.b` of sort `leaf`), never `st` (sort
        # `outer`, whose field `outer.p` leads to `wrong.m`).
        lookup = _Names(
            {"leaf.m", "wrong.m"},
            {},
            fields={"top.b": "leaf", "outer.p": "os", "os.b": "wrong"},
            states={"st": "outer", "st.p": "top"},
        )
        assert method_members("st.p.b.m", None, lookup) == ["leaf.m"]


# The two forms of a local read from the field ``rec.<f>``, each as both
# extractors record it: the method form ``var w := p.f``, through ``p`` of the
# written sort ``rec`` (a formal's, or a ``var p : rec`` local's), kept as written
# with ``p``'s receiver; and the function form ``var w := rec.f(p)``, Ivy's resolved
# name alone.
READ_FORMS = [
    pytest.param("method", id="method_form"),
    pytest.param("function", id="function_form"),
]


def _read(form: str, field: str) -> Receiver:
    """Return the receiver of ``w`` in ``var w := …``, a read of ``rec.<field>``.

    Args:
        form: ``method`` (``p.<field>``, with ``p:rec``) or ``function``
            (``rec.<field>(p)``).
        field: The field's last part.

    Returns:
        The local's receiver, as both extractors record it.
    """
    if form == "method":
        return Receiver(
            returned_by=f"p.{field}", returned_receiver=Receiver(sort="rec")
        )
    return Receiver(returned_by=f"rec.{field}")


class TestALocalReadFromAField:
    """A local initialised by a bare field read takes the field's sort.

    Ivy types ``var w := p.f`` by the sort of the field ``f``, so a call through
    ``w`` names that sort's member. A field declares no return sort, so the
    local's sort is the one the field table steps to; each guard carries a
    positive control on the same local.
    """

    @pytest.mark.parametrize("form", READ_FORMS)
    def test_the_local_takes_the_fields_sort(self, form):
        # `var w := p.g` or `var w := rec.g(p)`, `g : leaf`; `call w.poke`.
        # `rec.poke` is declared too: a local typed by its receiver's sort would
        # reach it.
        lookup = _Names({"leaf.poke", "rec.poke"}, {}, fields={"rec.g": "leaf"})
        assert method_members("w.poke", _read(form, "g"), lookup) == ["leaf.poke"]

    def test_a_state_variables_field_read_types_the_local(self):
        # `var w := sv.g`, `individual sv : rec`: with no receiver, `sv` is the
        # name's longest declared prefix and `rec.g` the member read.
        lookup = _Names(
            {"leaf.poke"}, {}, fields={"rec.g": "leaf"}, states={"sv": "rec"}
        )
        assert method_members("w.poke", Receiver(returned_by="sv.g"), lookup) == [
            "leaf.poke"
        ]

    def test_a_read_through_two_fields_types_the_local(self):
        # `var w := p.a.g`, `p:rec`, `rec.a : mid`, `mid.g : leaf`: the last
        # field's sort, never the first's.
        lookup = _Names(
            {"leaf.poke", "mid.poke"}, {}, fields={"rec.a": "mid", "mid.g": "leaf"}
        )
        receiver = Receiver(returned_by="p.a.g", returned_receiver=Receiver(sort="rec"))
        assert method_members("w.poke", receiver, lookup) == ["leaf.poke"]

    @pytest.mark.parametrize("form", READ_FORMS)
    def test_a_destructor_of_one_argument_types_the_local(self, form):
        # `destructor rec.d(X:rec) : leaf`, read as `var w := p.d` or
        # `var w := rec.d(p)`: the field table's row steps to `leaf`.
        nodes = [_node("leaf.poke", "action", 6)]
        one: Fields = {"rec.d": [(A, "destructor", "leaf")]}
        assert _wired(nodes, "w.poke", _read(form, "d"), {}, fields=one) == {
            ("user.go", "leaf.poke")
        }

    @pytest.mark.parametrize("form", READ_FORMS)
    def test_a_destructor_of_two_arguments_leaves_the_local_untyped(self, form):
        # `destructor rec.d(X:rec, I:idx) : leaf`, read as `var w := p.d(i)` or
        # `var w := rec.d(p, i)`: its row is declared with no step sort
        # (`fields_from_rows`), and a destructor declares no return sort.
        nodes = [_node("leaf.poke", "action", 6)]
        two: Fields = {"rec.d": [(A, "destructor", None)]}
        assert _wired(nodes, "w.poke", _read(form, "d"), {}, fields=two) == set()
        # Positive control: a destructor of one argument types the same local.
        one: Fields = {"rec.d": [(A, "destructor", "leaf")]}
        assert _wired(nodes, "w.poke", _read(form, "d"), {}, fields=one) == {
            ("user.go", "leaf.poke")
        }

    @pytest.mark.parametrize("form", READ_FORMS)
    def test_a_field_of_a_bracketed_sort_leaves_the_local_untyped(self, form):
        # `items : vector[t]`, a bracketed sort: the local's sort stays unknown, so the
        # walk navigation reads raw (`chain_sort`, read by `_instantiated_member`)
        # gives no sort, and no member is named. `method_members` alone refuses
        # the sort whether the local is typed or not.
        lookup = _Names({"vector[t].append"}, {}, fields={"rec.items": "vector[t]"})
        receiver = _read(form, "items")
        assert chain_sort("w.append", receiver, lookup) is None
        assert method_members("w.append", receiver, lookup) == []
        # Positive control: a field of a dotted sort types the same local.
        lookup = _Names({"vt.append"}, {}, fields={"rec.items": "vt"})
        assert chain_sort("w.append", receiver, lookup) == "vt"
        assert method_members("w.append", receiver, lookup) == ["vt.append"]

    def test_a_read_through_an_inferred_local_leaves_it_untyped(self):
        # `var a := p.g; var b := a.h; call b.poke` (a local is typed one step only):
        # `b`'s right side reads through `a`, itself inferred. Neither extractor
        # records such a receiver; `receiver_sort` refuses it all the same.
        lookup = _Names(
            {"leaf.poke", "mid.poke"}, {}, fields={"rec.g": "mid", "mid.h": "leaf"}
        )
        through = Receiver(returned_by="a.h", returned_receiver=_read("method", "g"))
        assert method_members("b.poke", through, lookup) == []
        # Positive control: `a`, one step from the formal, is typed.
        assert method_members("a.poke", _read("method", "g"), lookup) == ["mid.poke"]

    @pytest.mark.parametrize("form", READ_FORMS)
    def test_a_declared_return_sort_comes_before_the_field_sort(self, form):
        # `rec.g` declares a return sort `s` (an action's or a function's) and has
        # a field row stepping to `leaf` too: the return sort is the local's. Ivy
        # rejects a field and a function of one name; the lookup holds both only to
        # show which the walk reads first.
        lookup = _Names(
            {"s.poke", "leaf.poke"},
            {},
            fields={"rec.g": "leaf"},
            returns={"rec.g": "s"},
        )
        assert method_members("w.poke", _read(form, "g"), lookup) == ["s.poke"]
        # Positive control: with no return sort, the field's.
        lookup = _Names({"s.poke", "leaf.poke"}, {}, fields={"rec.g": "leaf"})
        assert method_members("w.poke", _read(form, "g"), lookup) == ["leaf.poke"]


class TestALocalReadFromAStateVariable:
    """A local initialised by a read of a state variable takes the variable's sort.

    Ivy types ``var q := sv`` by the sort of ``sv``, so a call through ``q`` names
    that sort's member. A state variable declares no return sort and is no field,
    so the local's sort is the variable's own. Read through a value (``var w :=
    p.sv``), the variable is the member Ivy finds for the value's sort: the sort's
    own, else its parent's. Each guard carries a positive control on the same local.
    """

    def test_the_local_takes_the_variables_sort(self):
        # `var q := sv`, `individual sv : leaf`; `call q.poke`.
        lookup = _Names({"leaf.poke"}, {}, states={"sv": "leaf"})
        assert method_members("q.poke", Receiver(returned_by="sv"), lookup) == [
            "leaf.poke"
        ]

    def test_a_variable_inside_an_object_types_the_local(self):
        # `var q := o.sv`, the name as Ivy resolves it from where it is written.
        lookup = _Names({"leaf.poke"}, {}, states={"o.sv": "leaf"})
        assert method_members("q.poke", Receiver(returned_by="o.sv"), lookup) == [
            "leaf.poke"
        ]

    def test_a_variable_read_through_a_value_types_the_local(self):
        # `var w := p.sv`, `p:rec`, `individual sv : leaf` at top level: `rec.sv`
        # is not declared, so the member is the parent's `sv`. `rec.poke` is
        # declared too: a local typed by its receiver's sort would reach it.
        lookup = _Names({"leaf.poke", "rec.poke"}, {}, states={"sv": "leaf"})
        receiver = Receiver(returned_by="p.sv", returned_receiver=Receiver(sort="rec"))
        assert method_members("w.poke", receiver, lookup) == ["leaf.poke"]

    def test_the_values_sorts_own_variable_comes_before_its_parents(self):
        # `var w := p.sv`, `p:holder`, with `holder.sv : leaf` and a top-level
        # `sv : other`: the sort's own member is the one read.
        lookup = _Names(
            {"leaf.poke", "other.poke", "holder.poke"},
            {},
            states={"holder.sv": "leaf", "sv": "other"},
        )
        receiver = Receiver(
            returned_by="p.sv", returned_receiver=Receiver(sort="holder")
        )
        assert method_members("w.poke", receiver, lookup) == ["leaf.poke"]
        # Positive control: with no `holder.sv`, the parent's `sv`.
        lookup = _Names(
            {"leaf.poke", "other.poke", "holder.poke"}, {}, states={"sv": "other"}
        )
        assert method_members("w.poke", receiver, lookup) == ["other.poke"]

    def test_a_state_variables_member_types_the_local(self):
        # `var w := st.own`, `individual st : holder`, `individual holder.own :
        # leaf`: with no receiver, `st` is the name's longest declared prefix and
        # `holder.own` the member read. `holder.poke` is declared too: a local
        # typed by the variable `st`'s sort would reach it.
        lookup = _Names(
            {"leaf.poke", "holder.poke"},
            {},
            states={"st": "holder", "holder.own": "leaf"},
        )
        assert method_members("w.poke", Receiver(returned_by="st.own"), lookup) == [
            "leaf.poke"
        ]

    def test_a_variable_of_a_bracketed_sort_leaves_the_local_untyped(self):
        # `individual bag : vector[t]`, a bracketed sort: the local's sort stays
        # unknown, so the walk navigation reads raw (`chain_sort`) gives no sort,
        # and no member is named.
        lookup = _Names({"vector[t].append"}, {}, states={"bag": "vector[t]"})
        receiver = Receiver(returned_by="bag")
        assert chain_sort("z.append", receiver, lookup) is None
        assert method_members("z.append", receiver, lookup) == []
        # Positive control: a variable of a dotted sort types the same local.
        lookup = _Names({"vt.append"}, {}, states={"bag": "vt"})
        assert chain_sort("z.append", receiver, lookup) == "vt"
        assert method_members("z.append", receiver, lookup) == ["vt.append"]

    def test_a_read_through_an_inferred_local_leaves_it_untyped(self):
        # `var a := sv; var b := a.g; call b.poke` (a local is typed one step
        # only): `b`'s right side reads through `a`, itself inferred.
        lookup = _Names(
            {"leaf.poke", "rec.poke"},
            {},
            fields={"rec.g": "leaf"},
            states={"sv": "rec"},
        )
        through = Receiver(
            returned_by="a.g", returned_receiver=Receiver(returned_by="sv")
        )
        assert method_members("b.poke", through, lookup) == []
        # Positive control: `a`, one step from the state variable, is typed.
        assert method_members("a.poke", Receiver(returned_by="sv"), lookup) == [
            "rec.poke"
        ]

    def test_a_declared_return_sort_comes_before_the_variables_sort(self):
        # `sv` declares a return sort `s` and is a state variable of sort `leaf`
        # too: the return sort is the local's. Ivy rejects two such declarations
        # of one name; the lookup holds both only to show which the walk reads
        # first.
        lookup = _Names(
            {"s.poke", "leaf.poke"}, {}, states={"sv": "leaf"}, returns={"sv": "s"}
        )
        receiver = Receiver(returned_by="sv")
        assert method_members("q.poke", receiver, lookup) == ["s.poke"]
        # Positive control: with no return sort, the variable's.
        lookup = _Names({"s.poke", "leaf.poke"}, {}, states={"sv": "leaf"})
        assert method_members("q.poke", receiver, lookup) == ["leaf.poke"]

    def test_a_field_sort_comes_before_the_variables_sort(self):
        # `sv` has a field row stepping to `f` and is a state variable of sort
        # `leaf` too: the field's sort is the local's. Ivy rejects two such
        # declarations of one name; the lookup holds both only to show which the
        # walk reads first.
        lookup = _Names(
            {"f.poke", "leaf.poke"}, {}, states={"sv": "leaf"}, fields={"sv": "f"}
        )
        receiver = Receiver(returned_by="sv")
        assert method_members("q.poke", receiver, lookup) == ["f.poke"]
        # Positive control: with no field row, the variable's.
        lookup = _Names({"f.poke", "leaf.poke"}, {}, states={"sv": "leaf"})
        assert method_members("q.poke", receiver, lookup) == ["leaf.poke"]


class TestTheFieldTable:
    """``wire_calls``' field table: a field is declared, and scoped as a node is.

    Field and destructor rows make no node (414's P2), so the table holds them.
    """

    def test_a_field_named_as_the_sorts_member_stops_the_search(self):
        # `x:o.t`, `x.m`, a field `o.t.m` and an action `o.m`: Ivy finds the field
        # (a destructor in `sig.symbols`) first, so `o.m` is never the member. This
        # is what `field` in `MEMBER_KINDS` changes.
        nodes = [_node("o.m", "action", 6)]
        fields: Fields = {"o.t.m": [(A, "field", "x")]}
        assert _wired(nodes, "x.m", "o.t", {}, fields=fields) == set()
        # Positive control: with no field row the call is `o.m`.
        assert _wired(nodes, "x.m", "o.t", {}, fields={}) == {("user.go", "o.m")}

    def test_a_field_outside_the_file_scope_never_resolves(self):
        # `p:pkt`, `p.payload.append`; the field `pkt.payload` is written in `B`.
        nodes = [_node("s.append", "action", 6)]
        fields: Fields = {"pkt.payload": [(B, "field", "s")]}
        alone = _wired(nodes, "p.payload.append", "pkt", {}, fields=fields)
        assert alone == set()
        # Positive control: with `B` in `A`'s File scope, the field is reached.
        both = _wired(
            nodes,
            "p.payload.append",
            "pkt",
            {},
            fields=fields,
            scope=lambda path: frozenset({A, B}),
        )
        assert both == {("user.go", "s.append")}

    def test_the_callers_own_files_field_comes_before_the_scopes(self):
        nodes = [_node("s1.append", "action", 6), _node("s2.append", "action", 7)]
        fields: Fields = {
            "pkt.payload": [(A, "field", "s1"), (B, "field", "s2")],
        }
        edges = _wired(
            nodes,
            "p.payload.append",
            "pkt",
            {},
            fields=fields,
            scope=lambda path: frozenset({A, B}),
        )
        assert edges == {("user.go", "s1.append")}

    def test_a_row_with_no_step_sort_is_declared_and_ends_the_walk(self):
        # A destructor row stepping to `s` is a step; one whose table entry has no
        # step sort (a destructor of two arguments: `fields_from_rows`) is declared,
        # so the walk ends at it rather than trying the field beside the sort.
        nodes = [_node("s.append", "action", 6), _node("u.append", "action", 7)]
        one: Fields = {"pkt.payload": [(A, "destructor", "s")]}
        assert _wired(nodes, "p.payload.append", "pkt", {}, fields=one) == {
            ("user.go", "s.append")
        }
        none: Fields = {
            "pkt.payload": [(A, "destructor", None)],
            "payload": [(A, "field", "u")],
        }
        assert _wired(nodes, "p.payload.append", "pkt", {}, fields=none) == set()
        # Positive control: without `pkt.payload` the step is the field beside it.
        beside: Fields = {"payload": [(A, "field", "u")]}
        assert _wired(nodes, "p.payload.append", "pkt", {}, fields=beside) == {
            ("user.go", "u.append")
        }


class TestWhereTheWalkStops:
    """``missing_member``: the sort the walk reached and the name nothing declares.

    A stop is a known sort asked for a name that neither it nor its parent
    declares, a field of the chain or the call's member. A declared step that is no
    field, a sort that is no dotted name and an unknown receiver are no stop: the
    walk ends there with nothing to look for.
    """

    def test_an_undeclared_member_stops_at_the_receivers_sort(self):
        lookup = _Names({"other.m"}, {})
        receiver = Receiver(sort="o.t")
        assert missing_member("x.m", receiver, lookup) == MissingMember("o.t", "m")
        assert method_members("x.m", receiver, lookup) == []

    def test_a_member_beside_the_sort_is_no_stop(self):
        # `o.t.m` is undeclared and `o.m` is declared: Ivy finds the member.
        lookup = _Names({"o.m"}, {})
        receiver = Receiver(sort="o.t")
        assert missing_member("x.m", receiver, lookup) is None
        assert method_members("x.m", receiver, lookup) == ["o.m"]

    def test_an_undeclared_field_stops_at_the_sort_it_was_asked_of(self):
        lookup = _Names({"t.m"}, {})
        assert missing_member("x.f.m", Receiver(sort="o.s"), lookup) == (
            MissingMember("o.s", "f")
        )

    def test_a_later_step_stops_at_the_sort_reached_so_far(self):
        receiver = Receiver(sort="a")
        lookup = _Names({"cs.m"}, {}, fields={"a.b": "bs"})
        assert missing_member("x.b.c.m", receiver, lookup) == MissingMember("bs", "c")
        # Every field found: the stop is the call's member, on the last sort.
        lookup = _Names(set(), {}, fields={"a.b": "bs", "bs.c": "cs"})
        assert missing_member("x.b.c.m", receiver, lookup) == MissingMember("cs", "m")

    def test_a_declared_step_that_is_no_field_is_no_stop(self):
        # `o.s.f` is declared and steps nowhere: the walk ends on a row.
        lookup = _Names({"o.s.f", "t.m"}, {}, fields={"o.f": "u"})
        assert missing_member("x.f.m", Receiver(sort="o.s"), lookup) is None
        # Positive control: without `o.s.f` and `o.f`, the same step is the stop.
        assert missing_member("x.f.m", Receiver(sort="o.s"), _Names({"t.m"}, {})) == (
            MissingMember("o.s", "f")
        )

    def test_a_sort_that_is_no_dotted_name_is_no_stop(self):
        # `items : vector[t]`: its member is a library declaration's.
        lookup = _Names(set(), {}, fields={"s.items": "vector[t]"})
        assert missing_member("x.items.m", Receiver(sort="s"), lookup) is None
        assert missing_member("x.items.c.m", Receiver(sort="s"), lookup) is None
        # Positive control: a dotted sort with no such member is the stop.
        lookup = _Names(set(), {}, fields={"s.items": "vt"})
        assert missing_member("x.items.m", Receiver(sort="s"), lookup) == (
            MissingMember("vt", "m")
        )

    def test_an_unknown_receiver_is_no_stop(self):
        lookup = _Names(set(), {})
        assert missing_member("x.m", Receiver(), lookup) is None
        # A local typed by an initialiser whose own member is undeclared has no
        # sort: the initialiser's walk is not the call's.
        inferred = Receiver(returned_by="u.n", returned_receiver=Receiver(sort="o.t"))
        assert missing_member("x.m", inferred, lookup) is None
        # Positive control: the same call through a written sort stops there.
        assert missing_member("x.m", Receiver(sort="o.t"), lookup) == (
            MissingMember("o.t", "m")
        )

    def test_a_state_variables_chain_stops_after_its_longest_declared_prefix(self):
        lookup = _Names(set(), {}, states={"st": "outer", "st.p": "top"})
        assert missing_member("st.p.b.m", None, lookup) == MissingMember("top", "b")
        # No declared prefix: no holder, so no sort and no stop.
        assert missing_member("un.known.m", None, _Names(set(), {})) is None

    def test_a_found_member_is_no_stop(self):
        lookup = _Names({"t.m"}, {}, fields={"o.s.f": "t"})
        receiver = Receiver(sort="o.s")
        assert missing_member("x.f.m", receiver, lookup) is None
        assert method_members("x.f.m", receiver, lookup) == ["t.m"]
