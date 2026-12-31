"""The member a method call through a value names, as Ivy's compiler finds it.

A call written ``v.m(…)``, with ``v`` a value rather than an object, is Ivy's
method call. ``compile_field_reference_rec`` (``ivy/ivy_compiler.py:162-200``)
compiles ``v`` first and takes its sort ``S``. It then names ``S.m`` when ``S.m``
is declared, and otherwise ``parent(S).m``, where ``parent(S)`` is ``S`` without
its last dotted part (a one-part sort's parent is the top level, so the member is
``m`` alone). The call reaches that member whatever its kind: a ``CALLS`` edge
goes only to an action, while navigation answers a function too.

The receiver's sort is known at the call site in three written ways: a formal's
(a parameter's or a return's), a ``var v : S`` local's and a state variable's. A
fourth way is inferred, one step only: a ``var v := A(…)`` local takes the sort of
``A``, the single call, field read or state-variable read on its right side, found
by the same resolver; a right side read through another inferred local gives none,
while a local copied whole from a formal or a local (``var b := a``) carries its
source's receiver. That sort is ``A``'s declared return sort; else, for a struct
field or a destructor of one argument, read bare (``var v := p.payload``) or
applied as a function (``var v := S.f(p)``), the sort a field chain steps to
through ``A``; else, for a state variable, read by its name (``var v := sv``,
``var v := tbl(i)``) or through a value whose sort's member, or whose sort's
parent's, it is (``var v := p.sv``), the variable's own sort, as Ivy types the
local in each case. A sort that is no dotted name (``vector[t]``) leaves the
local's sort unknown. A ``some`` binder's sort stays unknown.

A receiver written through fields (``p.payload.append``, ``a.b.c.m``) takes one
step per field, as ``compile_field_reference_rec`` compiles the parent first: the
step through ``f`` on a value of sort ``S`` names ``S.f`` when declared, else
``parent(S).f``, and it is a step only when that member is a struct field or a
destructor of one argument (Ivy compiles every struct field to one), whose sort is
the next step's ``S``. Any other member ends the walk with no member, as does a
step whose sort is no dotted name (``vector[t]``): a member of such a sort is a
library declaration's, which no ``CALLS`` edge reaches and navigation reads from
the library (:func:`chain_sort` gives it that sort). An application inside the
receiver (``x.value(i).set``) is never followed: the call read there is its first,
``x.value``. With no receiver the holder is the longest prefix of the name that is
declared, as Ivy tries the whole name before its parent, and the rest of the prefix
is the chain.

On a sort with variants (``variant V of S``), the call also reaches each variant's
own ``V.m``; with a chain, the variants of its last sort. Navigation asks for
``S.m`` alone. Two readings of Ivy's dispatch are
narrower or wider than ``compile_inline_call`` (``ivy_compiler.py:268-287``), with
no corpus call reaching either:

- Ivy also tries each variant's ``parent(V).m`` when ``V.m`` is not declared,
  skipping it only when it is the base call's member; :func:`method_members` tries
  ``V.m`` alone, which differs only where ``parent(V)`` is not ``S``.
- Ivy dispatches to the variants for an action call only (``field_reference_action``
  → ``compile_inline_call(…, methodcall=True)``, ``ivy_compiler.py:183-188``); the
  variants are added here after a base member of any kind, so a function ``S.m``
  with an action ``V.m`` gives the ``CALLS`` edge to ``V.m``, which Ivy never
  compiles.

One resolver, :func:`method_members` with its walk :func:`chain_sort`, serves the
``CALLS`` wiring and navigation. Each reads the declarations through its own
:class:`MethodLookup`. Where the walk names no member because a sort it reached
declares no such name, :func:`missing_member` gives that sort and that name: a
reader whose declarations may be incomplete reads the sort's in full and walks
again.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, NamedTuple, Optional, Protocol, Sequence, Tuple

from ivy_lsp.core.parsing.statements import parse_params

# The node kinds Ivy's compiler finds as a symbol or an action when it looks a
# method call's member up (``sig.symbols``, ``top_context.actions``): never an
# object, an instance, an isolate or a module. A struct field is one, as Ivy
# compiles it to a destructor. Each :class:`MethodLookup`'s ``declared`` counts
# these: the model's nodes by their kind and its field table's rows by their
# keyword (a field and a destructor make no node), navigation's rows by the kind
# their keyword gives.
MEMBER_KINDS = frozenset(
    {
        "action",
        "function",
        "relation",
        "individual",
        "destructor",
        "constructor",
        "field",
    }
)

# The member kinds a receiver's field chain may step through, each a row that makes
# no model node: a struct field's and a destructor's (:func:`field_step_sort`).
FIELD_KINDS = frozenset({"field", "destructor"})


@dataclass(frozen=True)
class Receiver:
    """How a method call's receiver's sort is known where the call is written.

    Attributes:
        sort: The receiver's written sort, already resolved to Ivy's qualified
            name: a formal's, or a ``var v : S`` local's.
        returned_by: For a local typed by its initialiser (``var v := A(…)``),
            the name of the call, the struct field or the state variable read
            on its right side: Ivy's resolved name (``S.f`` of ``S.f(p)``, a
            state variable's ``sv`` or ``sv.f``), or, when it is written through
            a formal or a local (``u.n(…)``, ``u.f``, ``u.sv``), the name as
            written. A destructor of one argument reads as a field.
        returned_receiver: That formal's or local's own receiver
            (``var v := u.n(…)``, ``var v := u.f``, ``var v := u.sv``); never one
            with ``returned_by`` set.
    """

    sort: Optional[str] = None
    returned_by: Optional[str] = None
    returned_receiver: Optional[Receiver] = None


class MissingMember(NamedTuple):
    """Where a method call's walk stopped for want of a declaration.

    Attributes:
        sort: The sort the walk had reached, a dotted name.
        name: The next name the call asks of that sort, a field of the chain or
            the call's member, which neither ``sort.name`` nor the name beside the
            sort declares.
    """

    sort: str
    name: str


class MethodLookup(Protocol):
    """The declarations a method call is resolved against, from where it is written."""

    def declared(self, name: str) -> bool:
        """Whether Ivy's compiler finds *name* as a symbol or an action.

        It checks ``sig.symbols`` and ``top_context.actions``
        (``ivy/ivy_compiler.py:177-180``): an action, a function, a relation, an
        individual, a destructor, a constructor or a struct field counts. An
        object, an instance, an isolate, a module or a type does not, so one
        named ``S.m`` never stops the search for the member.

        Args:
            name: A qualified name, as Ivy resolves it from where the call is
                written.

        Returns:
            True when a declaration of a member kind holds *name*.
        """
        ...

    def state_sort(self, name: str) -> Optional[str]:
        """The sort of the state variable *name*, or None when it is none.

        Args:
            name: A qualified name: an individual's, with or without arguments,
                or a 0-ary function's.

        Returns:
            The sort its declarations agree on, or None.
        """
        ...

    def return_sort(self, name: str) -> Optional[str]:
        """The one declared return sort of the action or function *name*, or None.

        Args:
            name: An action's or a function's qualified name.

        Returns:
            The sort when its declarations agree on a single return, else None.
        """
        ...

    def variants(self, sort: str) -> Sequence[str]:
        """The variants of *sort* (``variant V of sort``), in a stable order.

        Args:
            sort: A sort's qualified name, as Ivy names it.

        Returns:
            Each variant's qualified name; empty when it has none.
        """
        ...

    def field_sort(self, name: str) -> Optional[str]:
        """The sort a field chain steps to through the member *name*, or None.

        A step reads a struct field (``S.f : t``) or a destructor of one argument
        (``S.f(X:S) : t``), as :func:`field_step_sort` reads a row; Ivy applies
        either to the value alone (``ivy/ivy_compiler.py:187-193``).

        Args:
            name: The member's qualified name, as a step names it (``S.f`` or
                ``parent(S).f``).

        Returns:
            The sort as its declarations write it (``vector[t]`` too) when they
            agree; None when none is a step, or they disagree.
        """
        ...


def field_step_sort(kind: str, arity: int, sort: Optional[str]) -> Optional[str]:
    """The sort a field chain steps to through a member, as written, or None.

    Ivy compiles every struct field to a destructor and applies the step's member
    to the value alone (``compile_field_reference_rec``,
    ``ivy/ivy_compiler.py:187-193``), so a struct field and a destructor of one
    argument are steps. A destructor of more arguments takes the call's own
    arguments, and any other member is no step.

    Args:
        kind: The member's kind, its row's keyword (``field``, ``destructor``).
        arity: The number of its arguments.
        sort: Its sort, as its declaration writes it.

    Returns:
        *sort* for a step; None for any other member.
    """
    if kind == "field" or (kind == "destructor" and arity == 1):
        return sort
    return None


def as_sort(text: Optional[str]) -> Optional[str]:
    """*text* stripped when it names a sort, a dotted name; else None.

    Args:
        text: A sort as a declaration writes it.

    Returns:
        The sort, or None for a blank text or one that is not a dotted name
        (``array(a`` from a comma split, ``vector[t]``).
    """
    sort = (text or "").strip()
    if sort and all(part.isidentifier() for part in sort.split(".")):
        return sort
    return None


def single_return_sort(returns: Optional[str]) -> Optional[str]:
    """The one sort a declaration's return text names, or None.

    Args:
        returns: An action's return list as :func:`parse_params` gives it
            (``a:stream_data``, ``a:cid, b:cid``), or a function's range sort
            (``byte``).

    Returns:
        The sort when the text declares exactly one; None for no text, a
        multi-return, or a sort :func:`parse_params` splits on a comma
        (``array(a,b)``).
    """
    if not returns:
        return None
    entries, _ = parse_params(f"({returns})")
    if len(entries) != 1:
        return None
    return as_sort(entries[0].split(":", 1)[-1])


def agreed_sort(sorts: Iterable[Optional[str]]) -> Optional[str]:
    """The one sort a name's declarations agree on, as each lookup reads them.

    Args:
        sorts: The sort each declaration of one name gives, None where its sort is
            unknown.

    Returns:
        The sort when every declaration gives the same one; None for none, for
        several, or when one gives None.
    """
    found = set(sorts)
    return found.pop() if len(found) == 1 else None


def receiver_sort(receiver: Receiver, lookup: MethodLookup) -> Optional[str]:
    """The sort of a method call's receiver, or None when it is unknown.

    A written sort is the receiver's. A local typed by its initialiser takes the
    sort of the member on its right side: the name itself when it is declared
    and is no method call, else the member :func:`method_members` finds, without
    variants, through a field chain too (``var f := p.payload.value(i)``). That
    sort is the member's declared return sort, else, for a struct field or a
    destructor of one argument read bare (``var w := p.payload``) or applied as a
    function (``var w := S.f(p)``), the sort a field chain steps to through it,
    else, for a state variable (``var q := sv``, ``var w := p.sv``), the
    variable's own, each when it is a dotted name (:func:`_initialiser_sort`). A
    right side whose own receiver is an inferred local gives none.

    Args:
        receiver: How the receiver's sort is known.
        lookup: The declarations, from where the call is written.

    Returns:
        The sort, or None.
    """
    if receiver.sort is not None:
        return receiver.sort
    if receiver.returned_by is None:
        return None
    inner = receiver.returned_receiver
    if inner is not None and inner.returned_by is not None:
        return None
    if inner is None and lookup.declared(receiver.returned_by):
        return _initialiser_sort(receiver.returned_by, lookup)
    called = method_members(receiver.returned_by, inner, lookup, variants=False)
    return _initialiser_sort(called[0], lookup) if called else None


def _initialiser_sort(member: str, lookup: MethodLookup) -> Optional[str]:
    """The sort a local takes from the member its initialiser names, or None.

    The member's declared return sort comes first. A struct field or a
    destructor of one argument declares none: read bare (``var w := p.payload``)
    or applied as a function (``var w := S.f(p)``), it gives the local the sort a
    field chain steps to through it, as Ivy types the local, when that sort is a
    dotted name. A state variable that declares no return sort, an individual,
    is neither: read by its name (``var q := sv``, ``var q := tbl(i)``) or as
    the member Ivy finds for a value (``var w := p.sv``, which Ivy applies to
    the value only when it takes an argument), it gives the local its own sort
    (:meth:`MethodLookup.state_sort`), when that is a dotted name. A sort Ivy
    instantiates from the library (``vector[t]``) stays unknown
    (:func:`as_sort`), so a call through the local names no member, and
    navigation no library declaration.

    Args:
        member: The member's qualified name, as :func:`receiver_sort` finds it.
        lookup: The declarations, from where the call is written.

    Returns:
        The sort, or None.
    """
    returned = lookup.return_sort(member)
    if returned is not None:
        return returned
    stepped = as_sort(lookup.field_sort(member))
    if stepped is not None:
        return stepped
    return as_sort(lookup.state_sort(member))


def method_members(
    written: str,
    receiver: Optional[Receiver],
    lookup: MethodLookup,
    *,
    variants: bool = True,
) -> List[str]:
    """The members a method call ``v.m`` names, as Ivy's compiler finds them.

    With a *receiver* (``v`` a formal or a local), the parts between ``v`` and
    ``m`` are a field chain. With none, ``v`` is the name's longest declared
    prefix, which must be a state variable, and the parts after it up to ``m``
    are the chain. Each field ``f`` of the chain is a step on the sort ``S``
    reached so far: the member of ``S`` named ``f`` (found as ``m`` is, below)
    must be a struct field or a destructor of one argument, whose sort, a dotted
    name, is the next ``S``; any other member, or none, means no member at all.
    The member of the last sort ``S`` is ``S.m`` when declared, else
    ``parent(S).m`` when declared (``m`` alone for a one-part sort); with neither
    there is none, and no variant's either, as Ivy rejects the call. After a
    member found by either step come, with *variants*, each variant ``V`` of
    ``S`` whose own ``V.m`` is declared.

    Args:
        written: The call's name: as written for a formal's or a local's call,
            Ivy's resolved name for a state variable's.
        receiver: How ``v``'s sort is known, or None for a state variable.
        lookup: The declarations, from where the call is written.
        variants: Whether the variants' own members are included.

    Returns:
        The members' qualified names, in that order and without repeats; empty
        when the receiver's sort is unknown, a step of its chain is no field, the
        last sort is no dotted name (:func:`chain_sort`), or neither ``S.m`` nor
        ``parent(S).m`` is declared.
    """
    sort = as_sort(chain_sort(written, receiver, lookup))
    if not sort:
        return []
    member = written.rpartition(".")[2]
    base = _member_of(sort, member, lookup)
    if base is None:
        return []
    found = [base]
    if variants:
        for variant in lookup.variants(sort):
            name = f"{variant}.{member}"
            if name not in found and lookup.declared(name):
                found.append(name)
    return found


def chain_sort(
    written: str, receiver: Optional[Receiver], lookup: MethodLookup
) -> Optional[str]:
    """The sort ``S`` whose member a method call ``v.m`` names, as written.

    This is :func:`method_members`' walk: ``v``'s sort (the receiver's, or with
    none the state variable's that is the name's longest declared prefix), then
    one step per field of the chain between ``v`` and ``m``, each from a sort that
    is a dotted name. The last step's sort is returned as its declarations write
    it, so a sort Ivy instantiates from the library (``vector[t]``) is returned
    too: :func:`method_members` names no member of it, while navigation reads its
    member's library declaration (engine-landing 414).
    A local read from a field or a state variable of such a sort has no sort
    (:func:`receiver_sort`), so only a chain's last step reaches the library.

    Args:
        written: The call's name, as :func:`method_members` takes it.
        receiver: How ``v``'s sort is known, or None for a state variable.
        lookup: The declarations, from where the call is written.

    Returns:
        The sort, or None when ``v``'s sort is unknown or a step fails: its
        member is no field, or the sort it steps from is no dotted name.
    """
    return _walk(written, receiver, lookup)[0]


def missing_member(
    written: str, receiver: Optional[Receiver], lookup: MethodLookup
) -> Optional[MissingMember]:
    """Where the walk of a method call ``v.m`` stopped for want of a declaration.

    :func:`method_members` names no member for several causes alike. This tells
    one of them apart: the walk reached a sort ``S``, a dotted name, and the next
    name ``n``, a field of the chain or the call's member, is declared neither as
    ``S.n`` nor as ``parent(S).n`` (:func:`_member_of`). A reader whose
    declarations may be incomplete, as a lexer scan's rows are, can then read that
    sort's declarations in full and walk again.

    Args:
        written: The call's name, as :func:`method_members` takes it.
        receiver: How ``v``'s sort is known, or None for a state variable.
        lookup: The declarations, from where the call is written.

    Returns:
        The sort and the undeclared name; None when the call names a member, when
        ``v``'s sort is unknown, when a step's member is declared and is no field,
        or when the sort reached is no dotted name.
    """
    sort, stop = _walk(written, receiver, lookup)
    if stop is not None:
        return stop
    known = as_sort(sort)
    member = written.rpartition(".")[2]
    if known is None or _member_of(known, member, lookup) is not None:
        return None
    return MissingMember(known, member)


def _walk(
    written: str, receiver: Optional[Receiver], lookup: MethodLookup
) -> Tuple[Optional[str], Optional[MissingMember]]:
    """:func:`chain_sort`'s walk, and the field it stopped at for want of a declaration.

    Args:
        written: The call's name, as :func:`method_members` takes it.
        receiver: How ``v``'s sort is known, or None for a state variable.
        lookup: The declarations, from where the call is written.

    Returns:
        The sort :func:`chain_sort` gives, and no stop; or no sort and, when a
        field of the chain is declared neither by the sort reached nor beside it,
        that sort and the field's name.
    """
    parts = written.split(".")
    if len(parts) < 2:
        return None, None
    if receiver is None:
        # Ivy compiles the whole name first, then its parent: the holder is the
        # longest declared prefix.
        held = next(
            (
                end
                for end in range(len(parts) - 1, 0, -1)
                if lookup.declared(".".join(parts[:end]))
            ),
            None,
        )
        if held is None:
            return None, None
        sort = lookup.state_sort(".".join(parts[:held]))
    else:
        held = 1
        sort = receiver_sort(receiver, lookup)
    for field in parts[held:-1]:
        known = as_sort(sort)
        if known is None:
            return None, None
        step = _member_of(known, field, lookup)
        if step is None:
            return None, MissingMember(known, field)
        sort = lookup.field_sort(step)
    return sort, None


def _member_of(sort: str, member: str, lookup: MethodLookup) -> Optional[str]:
    """The member named *member* of a value of *sort*, as Ivy's compiler finds it.

    ``S.m`` when declared, else ``parent(S).m`` when declared (``m`` alone for a
    one-part sort), as ``compile_field_reference_rec`` tries the sort's child
    before its sibling (``ivy/ivy_compiler.py:174-179``).

    Args:
        sort: The value's sort ``S``.
        member: The member's name ``m``.
        lookup: The declarations, from where the call is written.

    Returns:
        The member's qualified name, or None when neither is declared.
    """
    own = f"{sort}.{member}"
    if lookup.declared(own):
        return own
    parent = sort.rpartition(".")[0]
    sibling = f"{parent}.{member}" if parent else member
    return sibling if lookup.declared(sibling) else None
