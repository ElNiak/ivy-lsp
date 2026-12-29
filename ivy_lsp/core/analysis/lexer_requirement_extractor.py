"""Lexer-based requirement extraction (medium fidelity).

Walks PLY lexer tokens to extract requirements, assignments, and
export/import declarations.  Replaces regex-based extraction when
the PLY lexer is available (requires only PLY, not Z3).

RFC tags remain regex-based since comments are stripped by the lexer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, List, Optional, Set, Tuple

from ivy_lsp.core.analysis.generating_sense import (
    antecedent_of_words,
    conjuncts_of_words,
    demand_of,
    demand_of_else,
    demanded_sense,
)
from ivy_lsp.core.analysis.requirement_graph import (
    RequirementNode,
    StateWrite,
    number_requirements,
)
from ivy_lsp.core.parsing.fallback_scanner import declares_names, listed_names
from ivy_lsp.core.parsing.object_scopes import (
    Scope,
    enclosing_path,
    innermost_declared,
    module_parameters,
    token_scopes,
)
from ivy_lsp.core.parsing.source_scan import mask_comments_and_native
from ivy_lsp.core.parsing.token_stream import TokenStream, closing_bracket, tokenize_ivy
from ivy_lsp.core.semantic.rfc_annotations import is_trivial_formula, parse_rfc_tags
from ivy_lsp.infra.observability import get_logger

if TYPE_CHECKING:
    from ivy_lsp.core.analysis.test_scope import ExportImportInfo

logger = get_logger(__name__)

_MONITOR_TOKENS = frozenset({"BEFORE", "AFTER", "AROUND", "IMPLEMENT"})
# Statements whose block runs under a test.
_TESTING_TOKENS = frozenset({"IF", "WHILE"})
_AFTER_LOOP_TEST = frozenset({"invariant", "decreases"})
# The word that opens a statement's proof, which is no part of its formula.
_PROOF = frozenset({"proof"})
_ACTION_TOKENS = frozenset({"ACTION", "METHOD"})
_REQUIREMENT_TOKENS = frozenset({"REQUIRE", "ENSURE", "ASSUME", "ASSERT"})
_REQ_KIND_MAP = {
    "REQUIRE": "require",
    "ENSURE": "ensure",
    "ASSUME": "assume",
    "ASSERT": "assert",
}


def extract_requirements_lexer(
    source: str,
    filepath: str,
    token_stream: Optional[TokenStream] = None,
) -> Tuple[List[RequirementNode], List[StateWrite]]:
    """Token-based requirement extraction.

    Args:
        source: The Ivy source text.
        filepath: The file the text comes from, as each result names it.
        token_stream: The text's tokens, if already made; None to make them here.

    Returns:
        Same as extract_requirements_light: (requirements, writes).
    """
    if not source or not source.strip():
        return [], []

    if token_stream is None:
        token_stream = tokenize_ivy(source, filepath)

    return requirements_from_tokens(token_stream, filepath, "lexer")


def requirements_from_tokens(
    stream: TokenStream, filepath: str, tier: str
) -> Tuple[List[RequirementNode], List[StateWrite]]:
    """Read the requirements and assignments of every action and monitor body.

    The one reader of both light tiers, so a statement has one row, target and kind
    whichever tokens it is read from. An assignment is made by the action that a
    requirement beside it is for; one outside every body, as in a body that nothing
    closes, is made by none.

    Args:
        stream: The file's tokens, Ivy's lexer's or those read by pattern.
        filepath: The file the text comes from, as each row names it.
        tier: The rows' ``extraction_tier``.

    Returns:
        The rows and the assignments, both in source order.
    """
    tokens = stream.tokens
    scopes = token_scopes(tokens)
    blocks = _find_blocks(tokens, scopes)
    reader = _BodyReader(stream, filepath, tier)
    written = _WriteReader(tokens, scopes, blocks, filepath)
    outside = 0
    for block in blocks:
        reader.read(block)
        written.read(outside, block.start)
        written.read(block.start, block.end, block)
        outside = block.end
    written.read(outside, len(tokens))
    return number_requirements(reader.requirements), written.writes


def _read_dotted_name(tokens: list, start: int) -> Tuple[Optional[str], int]:
    """Read a potentially dot-separated name starting at *start*.

    Returns (name, next_index) or (None, start).
    Accepts PRESYMBOL and reserved-word tokens that are valid identifiers
    (same logic as fallback_scanner._is_name_token).
    """
    if start >= len(tokens):
        return None, start

    tok = tokens[start]
    if tok.type != "PRESYMBOL" and not (tok.value and tok.value.isidentifier()):
        return None, start

    parts = [tok.value]
    i = start + 1
    while i + 1 < len(tokens) and tokens[i].type == "DOT":
        nxt = tokens[i + 1]
        if nxt.type == "PRESYMBOL" or (nxt.value and nxt.value.isidentifier()):
            parts.append(nxt.value)
            i += 2
        else:
            break

    return ".".join(parts), i


# A header's parameters and its returned values, by name.
_Formals = Tuple[Tuple[str, ...], Tuple[str, ...]]


def _declared_actions(
    tokens: list, scopes: List[Tuple[Scope, ...]]
) -> Dict[str, _Formals]:
    """Name every action the file declares, by the objects and modules around it."""
    declared: Dict[str, _Formals] = {}
    for i, tok in enumerate(tokens):
        if tok.type not in _ACTION_TOKENS:
            continue
        name, after = _read_dotted_name(tokens, i + 1)
        path = enclosing_path(scopes[i])
        if name is not None and path is not None:
            declared[".".join([*path, name])] = _formals(tokens, after)
    return declared


def _formals(tokens: list, i: int) -> _Formals:
    """Read the names a header gives its action's values, *i* after its own name."""
    parameters = _parameter_names(tokens, i)
    i = _after_parameters(tokens, i)
    if _type_at(tokens, i) != "RETURNS":
        return parameters, ()
    return parameters, _parameter_names(tokens, i + 1)


def _parameter_names(tokens: list, i: int) -> Tuple[str, ...]:
    if _type_at(tokens, i) != "LPAREN":
        return ()
    # ``^x:t`` marks a parameter that is a key.
    listed = [t for t in tokens[i + 1 : _after_parameters(tokens, i)] if t.value != "^"]
    return tuple(_names_from(listed, 0))


def _names_from(tokens: list, start: int) -> List[str]:
    return [name for name, _, _ in listed_names(tokens, start)]


def _monitor_target(
    name: str,
    path: Optional[Tuple[str, ...]],
    declared: Dict[str, _Formals],
    parameters: Set[str],
) -> str:
    """Resolve a monitor's target as Ivy does: the innermost body declaring it.

    The name is looked up in the object or module the monitor is written in, then
    in each one around it, then at the top level; a name none of them declares in
    this file is left as written.
    """
    if path is None:
        return name
    return innermost_declared(name, path, declared.keys(), parameters)


@dataclass(frozen=True)
class _Block:
    """An action's or a monitor's body, or one half of an ``around``'s.

    Attributes:
        action: The action the body is written for, by its declared name.
        mixin_kind: ``before``, ``after``, ``around``, ``implement`` or ``direct``.
        start: The index of the body's first token.
        end: The index after its last one.
        formals: The names of the action's parameters and returned values in it.
    """

    action: str
    mixin_kind: str
    start: int
    end: int
    formals: FrozenSet[str]


def _body_brace(tokens: list, i: int, defines: bool) -> Optional[int]:
    """Find the ``{`` of the body a header opens, the header read as Ivy reads it.

    Args:
        tokens: The file's tokens.
        i: The index after the header's name.
        defines: Whether an ``=`` stands before the body, as an action's does.

    Returns:
        The brace's index, or None for a header with no body of its own: a body-less
        action's header ends where the next declaration starts.
    """
    i = _after_parameters(tokens, i)
    if _type_at(tokens, i) == "RETURNS":
        i = _after_parameters(tokens, i + 1)
    if defines:
        if _type_at(tokens, i) != "EQ":
            return None
        i += 1
    return i if _type_at(tokens, i) == "LCB" else None


def _find_blocks(tokens: list, scopes: List[Tuple[Scope, ...]]) -> List[_Block]:
    """Find monitor blocks and action body blocks from the token stream.

    An action body's requirements are the action's own: the action is named by
    every named object and module around it. A monitor's target is the innermost
    body's action of that name the file declares (:func:`_monitor_target`). An
    ``around`` is a ``before`` up to its ``...`` and an ``after`` from there, as
    Ivy's parser reads it; one with no ``...`` stays an ``around``. A monitor names
    its action's parameters and returned values again, or takes the names of the
    action's own, where the file declares it.
    """
    blocks: List[_Block] = []
    declared = _declared_actions(tokens, scopes)
    parameters = module_parameters(tokens, scopes)
    i = 0

    while i < len(tokens):
        tok = tokens[i]
        monitors = tok.type in _MONITOR_TOKENS
        if not monitors and tok.type not in _ACTION_TOKENS:
            i += 1
            continue
        name, after = _read_dotted_name(tokens, i + 1)
        brace = None if name is None else _body_brace(tokens, after, not monitors)
        if name is None or brace is None:
            i += 1
            continue
        end = closing_bracket(tokens, brace)
        if end is None:
            # An unterminated body claims nothing: what it holds is read by itself.
            i += 1
            continue
        path = enclosing_path(scopes[i])
        if monitors:
            action = _monitor_target(name, path, declared, parameters)
        else:
            action = name if path is None else ".".join([*path, name])
        own = _formals(tokens, after)
        formals = frozenset(
            formal
            for named, all_of_them in zip(own, declared.get(action, own))
            for formal in (*named, *all_of_them[len(named) :])
        )
        halves = [("direct" if not monitors else tok.type.lower(), brace + 1, end)]
        if tok.type == "AROUND":
            halfway = _halfway(tokens, brace + 1, end)
            if halfway is not None:
                halves = [("before", brace + 1, halfway), ("after", halfway + 1, end)]
        blocks += [_Block(action, *half, formals) for half in halves]
        i = end + 1

    return blocks


def _after_parameters(tokens: list, i: int) -> int:
    if _type_at(tokens, i) != "LPAREN":
        return i
    closing = closing_bracket(tokens, i)
    return len(tokens) if closing is None else closing + 1


def _type_at(tokens: list, i: int) -> Optional[str]:
    return tokens[i].type if i < len(tokens) else None


def _halfway(tokens: list, start: int, end: int) -> Optional[int]:
    """The ``...`` between an ``around`` body's two halves, or None."""
    depth = 0
    for i in range(start, end):
        kind = tokens[i].type
        if kind == "LCB":
            depth += 1
        elif kind == "RCB":
            depth -= 1
        elif kind == "DOTDOTDOT" and depth == 0:
            return i
    return None


@dataclass(frozen=True)
class _Place:
    """The tests around a statement, outermost first.

    Attributes:
        conditions: Each test, as a row stores it.
        demands: What each demands of ``_generating``.
    """

    conditions: Tuple[Dict[str, str], ...] = ()
    demands: Tuple[FrozenSet[str], ...] = ()


class _BodyReader:
    """Reads the requirement statements of a file's bodies, one block at a time."""

    def __init__(self, stream: TokenStream, filepath: str, tier: str) -> None:
        self._stream = stream
        self._tokens = stream.tokens
        # Comments are no part of a formula's text; the lexer gives them no token.
        self._code = mask_comments_and_native(stream.source)
        self._filepath = filepath
        self._tier = tier
        self.requirements: List[RequirementNode] = []

    def read(self, block: _Block) -> None:
        """Add the requirement statements of a single block's token range."""
        self._walk(block, block.start, block.end, _Place())

    def _walk(self, block: _Block, start: int, end: int, place: _Place) -> None:
        tokens = self._tokens
        i = start
        while i < end:
            kind = tokens[i].type
            if kind in _REQUIREMENT_TOKENS:
                stop = _statement_end(tokens, i + 1, end)
                self._add(block, i, stop, place)
                i = stop
            elif kind in _TESTING_TOKENS and _starts_statement(tokens, i, start):
                i = self._walk_tested(block, i, end, place)
            elif kind == "LCB":
                closing = _last_brace(tokens, i, end)
                self._walk(block, i + 1, closing, place)
                i = closing
            i += 1

    def _walk_tested(self, block: _Block, i: int, end: int, place: _Place) -> int:
        """Read an ``if`` or a ``while``; return its last token's index."""
        tokens = self._tokens
        kind = "if" if tokens[i].type == "IF" else "while"
        brace = _next_brace(tokens, i + 1, end)
        if brace is None:
            return i
        # A loop's invariants and its ranking stand between its test and its body.
        test = (i + 1, _first_word(tokens, i + 1, brace, _AFTER_LOOP_TEST))
        closing = _last_brace(tokens, brace, end)
        self._walk(block, brace + 1, closing, self._inside(place, kind, test))
        if closing + 1 >= end or tokens[closing + 1].type != "ELSE":
            return closing
        place = self._inside(place, "else", test)
        branch = closing + 2
        if _type_at(tokens, branch) in _TESTING_TOKENS:
            return self._walk_tested(block, branch, end, place)
        if _type_at(tokens, branch) == "LCB":
            stop = _last_brace(tokens, branch, end)
        else:
            stop = _statement_end(tokens, branch, end)
        self._walk(block, branch, stop, place)
        return stop

    def _inside(self, place: _Place, kind: str, test: Tuple[int, int]) -> _Place:
        demand = demand_of_else if kind == "else" else demand_of
        conjuncts = conjuncts_of_words(self._words(*test))
        return _Place(
            (*place.conditions, {"kind": kind, "text": self._text(*test)}),
            (*place.demands, demand(conjuncts)),
        )

    def _words(self, start: int, end: int) -> List[str]:
        return [str(tok.value) for tok in self._tokens[start:end]]

    def _text(self, start: int, end: int) -> str:
        """The source's text of the tokens, comments left out, on one line."""
        if start >= end:
            return ""
        first, last = self._tokens[start], self._tokens[end - 1]
        text = self._code[first.lexpos : last.lexpos + len(str(last.value))]
        return " ".join(text.split())

    def _add(self, block: _Block, i: int, stop: int, place: _Place) -> None:
        tok = self._tokens[i]
        line_0based = tok.lineno - 1

        # RFC tags from source line (comments invisible to lexer)
        bracket_tags: List[str] = []
        if 0 <= line_0based < len(self._stream.lines):
            bracket_tags = parse_rfc_tags(self._stream.lines[line_0based])

        formula = (i + 1, _first_word(self._tokens, i + 1, stop, _PROOF))
        antecedent = demand_of(antecedent_of_words(self._words(*formula)))
        conditions: Optional[List[Dict[str, str]]] = list(place.conditions)
        sense: Optional[str] = demanded_sense([*place.demands, antecedent])
        if self._tier == "regex":
            # This tier records no conditions, so only a sense the formula itself
            # demands is known.
            conditions = None
            sense = demanded_sense([antecedent]) if antecedent else None
        requirement_kind = _REQ_KIND_MAP[tok.type]
        formula_text = self._text(*formula)

        self.requirements.append(
            RequirementNode(
                id="",
                kind=requirement_kind,
                formula_text=formula_text,
                line=line_0based,
                start_col=0,
                file=self._filepath,
                monitor_action=block.action,
                mixin_kind=block.mixin_kind,
                bracket_tags=bracket_tags,
                extraction_tier=self._tier,
                conditions=conditions,
                generating_sense=sense,
                trivial=is_trivial_formula(requirement_kind, formula_text),
            )
        )


def _starts_statement(tokens: list, i: int, start: int) -> bool:
    """Tell a statement's ``if`` from an expression's (``a if p else b``)."""
    return i == start or tokens[i - 1].type in ("LCB", "RCB", "SEMI")


def _first_word(tokens: list, start: int, end: int, words: FrozenSet[str]) -> int:
    """The index of the first token that is one of *words*, else *end*."""
    return next((j for j in range(start, end) if tokens[j].value in words), end)


def _next_brace(tokens: list, i: int, end: int) -> Optional[int]:
    return next((j for j in range(i, end) if tokens[j].type == "LCB"), None)


def _last_brace(tokens: list, opening: int, end: int) -> int:
    closing = closing_bracket(tokens, opening)
    return end if closing is None else min(closing, end)


def _statement_end(tokens: list, start: int, end: int) -> int:
    """The index after a statement's last token: its own ``;``, or its block's end.

    A block's last statement needs no ``;``: *end* is where its block closes. The
    braces a statement opens are inside it.
    """
    depth = 0
    for i in range(start, end):
        kind = tokens[i].type
        if kind == "LCB":
            depth += 1
        elif kind == "RCB":
            depth -= 1
        elif depth == 0 and kind == "SEMI":
            return i
    return end


# The words, beside those that can list several names, whose declaration can hold
# state or be the start of a state variable's name.
_HOLDING_WORDS = frozenset("parameter object isolate class module extract".split())

# Each dotted name in an assignment's target: the variable's and those in the brackets
# of a map's element (``m[t.u].fld``), whose fields are no names of their own.
_TARGET_NAME_RE = re.compile(r"(?<![\w.\]])[^\W\d][\w.]*")


def _declared_names(
    tokens: list, scopes: List[Tuple[Scope, ...]], blocks: List[_Block]
) -> Set[str]:
    """Name what the file declares outside its bodies of statements, by whole name.

    The words are compared by their text: a token read by pattern has no type for
    most of them.
    """
    inside = {i for block in blocks for i in range(block.start, block.end)}
    declared: Set[str] = set()
    for i, tok in enumerate(tokens):
        if i in inside:
            continue
        names: List[str] = []
        if declares_names(tokens, i):
            names = _names_from(tokens, i + 1)
        elif tok.value in _HOLDING_WORDS:
            name, _ = _read_dotted_name(tokens, i + 1)
            names = [name] if name else []
        path = enclosing_path(scopes[i])
        if path is not None:
            declared.update(".".join([*path, name]) for name in names)
    return declared


class _WriteReader:
    """Reads the assignments of a file's bodies, each target named as Ivy names it.

    A local is ``loc:x`` and a parameter or a returned value ``fml:x``. Any other name
    is given that of the innermost body around it that declares its first part, as a
    module's is where the assignment is written. A name the file does not declare, an
    included file's, stays as written.
    """

    def __init__(
        self,
        tokens: list,
        scopes: List[Tuple[Scope, ...]],
        blocks: List[_Block],
        filepath: str,
    ) -> None:
        self._tokens = tokens
        self._scopes = scopes
        self._filepath = filepath
        self._declared = _declared_names(tokens, scopes, blocks)
        self._declared |= module_parameters(tokens, scopes)
        self.writes: List[StateWrite] = []

    def read(self, start: int, end: int, block: Optional[_Block] = None) -> None:
        """Add the assignments of one token range, each made by *block*'s action.

        A name that the statement itself declares is no assignment: ``var x := y``,
        ``if x : t := y``, ``while x : t := y`` and the header of a ``thunk``, whose
        body follows its ``:=``.

        Args:
            start: The index of the range's first token.
            end: The index after its last one.
            block: The body the range is; None outside every body.
        """
        tokens = self._tokens
        # The locals of each open brace, outermost first, and those a statement has
        # bound for the brace it opens next.
        locals_: List[Set[str]] = [set()]
        bound: Set[str] = set()
        for i in range(start, end):
            tok = tokens[i]
            if tok.type == "LCB":
                locals_.append(bound)
                bound = set()
            elif tok.type == "RCB" and len(locals_) > 1:
                locals_.pop()
            elif tok.type == "ASSIGN":
                names, first = _targets_before(tokens, start, i)
                word = tokens[first - 1].value if first > start else None
                if not names or word == "var" or _type_at(tokens, i + 1) == "LCB":
                    continue
                if word in ("if", "while"):
                    bound.update(names)
                    continue
                # Ivy puts a ``call`` on the line of its word.
                line = tokens[first - 1 if word == "call" else i].lineno - 1
                self._add(names, i, line, block, set().union(*locals_))
            elif block is not None:
                word = tokens[i - 1].value if i > start else None
                if tok.value == "var":
                    locals_[-1].update(_names_from(tokens, i + 1))
                elif tok.value == "local":
                    bound.update(_names_from(tokens, i + 1))
                elif tok.value == "some" and word in ("if", "while"):
                    opens = _type_at(tokens, i + 1) == "LPAREN"
                    bound.update(_names_from(tokens, i + 2 if opens else i + 1))

    def _add(
        self,
        names: List[str],
        i: int,
        line: int,
        block: Optional[_Block],
        locals_: Set[str],
    ) -> None:
        path = enclosing_path(self._scopes[i]) or ()
        formals = block.formals if block is not None else frozenset()

        def whole(match: "re.Match[str]") -> str:
            name = match.group()
            first = name.partition(".")[0]
            if first in locals_:
                return f"loc:{name}"
            if first in formals:
                return f"fml:{name}"
            # The first part decides, as it does for a module's parameter.
            return innermost_declared(name, path, frozenset(), self._declared)

        action = block.action if block is not None else ""
        self.writes += [
            StateWrite(_TARGET_NAME_RE.sub(whole, name), self._filepath, line, action)
            for name in names
        ]


def _targets_before(tokens: list, start: int, end: int) -> Tuple[List[str], int]:
    """Read each target of the ``:=`` at *end*, back to *start*.

    A call's targets may be several: ``call x, y := f`` and ``(x, y) := f``.

    Returns:
        The names in source order, none when no target stands there, and the index
        where the first one starts.
    """
    names: List[str] = []
    name, first = _target_before(tokens, start, end)
    while name:
        names.insert(0, name)
        if first == start or tokens[first - 1].type != "COMMA":
            return names, first
        name, first = _target_before(tokens, start, first - 1)
    if not names and end > start and tokens[end - 1].type == "RPAREN":
        opening = _opening_bracket(tokens, start, end - 1, "LPAREN")
        names, first = _targets_before(tokens, opening + 1, end - 1)
        if first == opening + 1:
            return names, opening
    return [], start


def _target_before(tokens: list, start: int, end: int) -> Tuple[str, int]:
    """Read the dotted name that ends before *end*, back to *start*, as Ivy names it.

    Arguments are no part of it and brackets are: ``f(i).g`` is ``f.g`` and
    ``m[t].g`` is ``m[t].g``. Neither is the type a target may name (``x : t``), nor
    parentheses around the start of a name: ``(f(i)).g`` is ``f.g``.

    Returns:
        The name and the index of its first token; ``""`` when no name stands there.
    """
    name = ""
    i = end - 1
    while i >= start:
        if tokens[i].type == "RPAREN":
            opening = _opening_bracket(tokens, start, i, "LPAREN")
            if opening == start or not _ends_a_name(tokens[opening - 1]):
                inner, first = _target_before(tokens, opening + 1, i)
                whole = inner and first == opening + 1
                return (inner + name, opening) if whole else ("", start)
            i = opening - 1
        last = i
        if i >= start and tokens[i].type == "RB":
            i = _opening_bracket(tokens, start, i, "LB") - 1
        if i < start:
            break
        word = tokens[i]
        if word.type != "PRESYMBOL" and not str(word.value).isidentifier():
            break
        name = "".join(str(tok.value) for tok in tokens[i : last + 1]) + name
        if i > start and tokens[i - 1].type == "COLON":
            # What was read is the target's type.
            return _target_before(tokens, start, i - 1)
        if i == start or tokens[i - 1].type != "DOT":
            return name, i
        name = "." + name
        i -= 2
    return "", start


def _ends_a_name(tok: Any) -> bool:
    """Tell a name's arguments ``f(i)`` from a statement's own bracket ``(x)``."""
    if tok.type in ("RB", "PRESYMBOL"):
        return True
    return tok.type != "ELSE" and str(tok.value).isidentifier()


def _opening_bracket(tokens: list, start: int, closing: int, kind: str) -> int:
    """The index of the *kind* token that *closing* closes, else *start*."""
    depth = 0
    for i in range(closing, start, -1):
        if tokens[i].type == tokens[closing].type:
            depth += 1
        elif tokens[i].type == kind:
            depth -= 1
            if depth == 0:
                return i
    return start


@dataclass
class _ExportImportRow:
    """One export or import line, its name relative to the body it is in."""

    order: int
    kind: str
    name: str
    line: int
    prefixed: bool = False


@dataclass
class _ScopeRows:
    """What an object-like body holds until it closes: its rows and its names."""

    declared: Set[str] = field(default_factory=set)
    held: List[_ExportImportRow] = field(default_factory=list)


def _innermost_object(scopes: Tuple[Scope, ...]) -> Optional[Scope]:
    for scope in reversed(scopes):
        if scope.kind == "object":
            return scope
    return None


def _close_scope(
    scope: Scope,
    outer: Tuple[Scope, ...],
    bodies: Dict[Scope, _ScopeRows],
    rows: List[_ExportImportRow],
) -> None:
    """Prefix the rows a closing scope holds and hand them to the next scope out.

    A row is prefixed with the scope's name when the scope's body declares the
    name, or when an inner scope already prefixed it, which is how the parser
    qualifies a name it instantiates. The scope's declarations reach the next
    scope out under the same prefix.
    """
    if scope.kind != "object":
        return
    body = bodies.pop(scope, None)
    if body is None:
        return
    if scope.name:
        for row in body.held:
            if row.prefixed or row.name in body.declared:
                row.name = f"{scope.name}.{row.name}"
                row.prefixed = True
    parent = _innermost_object(outer)
    if parent is None:
        rows.extend(body.held)
        return
    parent_body = bodies.setdefault(parent, _ScopeRows())
    parent_body.held.extend(body.held)
    if scope.name:
        parent_body.declared.update(f"{scope.name}.{name}" for name in body.declared)


def extract_exports_imports_lexer(
    source: str,
    filepath: str,
    token_stream: Optional[TokenStream] = None,
) -> "ExportImportInfo":
    """Token-based export/import extraction.

    Same return type as extract_exports_imports_light. The rows follow the
    parser's reading of a single file: nothing inside a ``module`` body, and a
    name inside an ``object``, ``isolate``, ``class`` or ``extract`` body
    prefixed with the enclosing names when that body declares it. The regex
    fallback, ``_extract_exports_imports_regex``, still reads every line flat.

    Args:
        source: The file's text.
        filepath: The path recorded on the returned rows.
        token_stream: The file's tokens, when the caller already has them.

    Returns:
        The file's exported and imported action names, each with its 0-based
        line; for a name on several lines, the last one.
    """
    from ivy_lsp.core.analysis.test_scope import ExportImportInfo

    if not source or not source.strip():
        return ExportImportInfo(file=filepath)

    if token_stream is None:
        token_stream = tokenize_ivy(source, filepath)

    tokens = token_stream.tokens
    scopes_at = token_scopes(tokens)
    rows: List[_ExportImportRow] = []
    bodies: Dict[Scope, _ScopeRows] = {}
    # The scopes around the last token read; a scope closes when it leaves them.
    open_scopes: Tuple[Scope, ...] = ()
    order = 0

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        scopes = scopes_at[i]
        if len(scopes) < len(open_scopes):
            _close_scope(open_scopes[-1], scopes, bodies, rows)
        open_scopes = scopes

        in_module = any(scope.kind == "module" for scope in scopes)
        if tok.type in ("EXPORT", "IMPORT"):
            # `export action NAME` declares and exports NAME: read the name
            # after `action`, never the keyword itself.
            start = i + 1
            declares = start < len(tokens) and tokens[start].type == "ACTION"
            if declares:
                start += 1
            name, next_i = _read_dotted_name(tokens, start)
            if name:
                if not in_module:
                    row = _ExportImportRow(order, tok.type, name, tok.lineno - 1)
                    order += 1
                    owner = _innermost_object(scopes)
                    if owner is None:
                        rows.append(row)
                    else:
                        body = bodies.setdefault(owner, _ScopeRows())
                        body.held.append(row)
                        if declares:
                            body.declared.add(name)
                i = next_i
                continue
        if tok.type == "ACTION" and not in_module:
            name, _ = _read_dotted_name(tokens, i + 1)
            owner = _innermost_object(scopes)
            if name and owner is not None:
                bodies.setdefault(owner, _ScopeRows()).declared.add(name)
        i += 1

    for depth in range(len(open_scopes), 0, -1):
        _close_scope(open_scopes[depth - 1], open_scopes[: depth - 1], bodies, rows)

    exports: List[str] = []
    imports: List[str] = []
    export_lines: Dict[str, int] = {}
    import_lines: Dict[str, int] = {}
    for row in sorted(rows, key=lambda r: r.order):
        if row.kind == "EXPORT":
            exports.append(row.name)
            export_lines[row.name] = row.line
        else:
            imports.append(row.name)
            import_lines[row.name] = row.line

    return ExportImportInfo(
        file=filepath,
        exports=exports,
        imports=imports,
        export_lines=export_lines,
        import_lines=import_lines,
    )
