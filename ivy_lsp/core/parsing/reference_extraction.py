"""Shared regex-based extraction of call references.

Used by ``TieredExtractor._try_lexer()`` (Tier 2) and ``._try_regex()`` (Tier 3),
and by every stored model build, which reads the rows its file's tier gave. No row
carries an end line, so each body's extent is read from the text: the ``{ ... }``
that opens on its row's declaration.

Ivy compiles every action a body names as a call: a ``call`` statement's callee
and every inline call (an assignment's right side, a ``var`` initialiser, a nested
application, a condition, a requirement, a bare ``f(y);``, an action named without
parentheses). The text cannot tell an action from a function, an individual or a
sort, so every dotted name a body holds is a candidate reference, and the semantic
model keeps only those that name an action. Never a candidate, as Ivy's parser
reads the body: a reserved word; a capitalised name, which Ivy's lexer reads as a
variable; anything in a comment, in native code or in a string literal; a
requirement's ``[label]``; a ``while`` condition with its invariants; a ``var``
local's written sort (``var v : S``); and a name whose first part Ivy renames, the
body's parameters and returns, a ``var`` local after its declaring statement, and
a ``some`` binder (an ``if some`` condition's through the ``if``'s then-block, a
``while some`` condition's through the loop's body, any other's to the end of its
statement), unless it is a method call through that value (``s.append(c)``) whose
sort is known: a formal's, a ``var v : S`` local's, a ``var v := A(…)`` local's from
the single call on its right side, or a ``var v := u`` local's, a formal or a local
copied whole, from ``u``'s own. Such a reference keeps the name as written and
carries its receiver (``ivy_lsp.core.semantic.method_calls``), which the model
resolves to the member of the receiver's sort. Two bracketed forms are read as
Ivy's parser reads them: a name whose first part stands in brackets of its own is
one name with the name after its dot (``(s).append(c)`` is ``s.append(c)``,
:func:`written_names`), and an initialiser wrapped whole in brackets is what the
brackets hold (``var q := (p)``, :func:`_single_call`). A bracketed name so reads
as the same name without brackets, with that name's limits: ``(s.m).n(c)``, ``m`` an
action taking only its receiver, gives no edge, as ``s.m.n(c)`` gives none, since a
middle part of a dotted name is walked as a field. What the two paths still read
differently is listed below.

A sort named in any other annotation (``forall Y:cid.``) stays a candidate,
which is harmless: a sort never holds an action. So the two paths give the same
candidates on the test fixtures, not on every body. On the same files' text they
give the same ``CALLS`` edges on every protocol form the corpus holds.
A stored build also hands the copy step the library files (``ivy/include/1.7``)
it stores declarations from, read for their ``module`` declarations only, so a
protocol file's copy of a library module is read from the library file's text.
On these library forms the paths differ, or the regex path skips the copy:

- a module name declared by a protocol file and by a library file: the protocol
  file's declaration is read, whichever the instance file's includes reach;
- one module name declared by two library files, both or neither of them in the
  instance file's File scope: the copy is skipped;
- a library file with no stored rows (library rows come only from the protocol
  files parsed at Tier 1) or whose text cannot be read: its modules are not read;
- a copy Ivy makes with no ``instance`` or ``instantiate`` line, such as a
  ``vector[t]`` type's: never read.

They differ on these forms, which the corpus does not use:

- a ``module`` declared inside a module's body, which the regex path never reads;
- a module name declared once, outside the instance file's File scope, which the
  regex path still reads as the instance's module;
- a module member written on the line of the module's ``{``, or a second
  declaration on one line;
- a module argument holding a ``)`` or a comma;
- a stored build's copy of a module whose file the build read live, which it
  never reads;
- a binder written with no ``some`` (``if x:t := e``, ``while x:t := e``, which
  Ivy's parse reads as a ``some`` binder): the regex path never registers one, so
  a use of it in the then-block or the loop's body stays a candidate here, a
  method call through it, or through a local copied from it, taking the receiver
  of an outer local or formal of its name; the parser path hides the binder
  there, so that call is none there;
- a key binder (``some (^x:t) …``, after ``if`` or ``while``): the regex path
  reads no ``^``, so it registers none of a ``some``'s binders from the first
  ``^`` on, and a use of one stays a candidate here in the same way; the parser
  path hides every binder;
- a ``local`` block's names (Ivy renames them ``loc:``,
  ``ivy_parser.py:2749-2756``; the regex path does not, so a method call through
  one, or through a local copied from one, carries its receiver on the parser
  path alone);
- the names Ivy's ``for`` loop desugaring makes (``begin``, ``end``, ``value``
  and ``next``, on the parser path only), and its method calls through the
  loop's collection and iterator, which carry receivers on the parser path
  alone; neither arises while the parser refuses a ``for`` loop at Tier 1;
- a name with a blank beside one of its dots (``s .next(c)``, ``s. next(c)``,
  and after a bracketed first part, ``(s) .next(c)``): Ivy's parse joins it into
  one name, so the parser path reads the call. The regex path reads a name whose
  parts touch their dots: with the blank before the dot, ``s`` alone, and no
  edge; with it after the dot, ``next`` too, as a name of its own, which is an
  edge when an action of that name is in scope;
- a ``some`` outside an ``if``'s or a ``while``'s condition whose statement uses a
  binder's name after the ``some`` term: the parser path hides its binders over
  that term alone, the regex path to the end of the statement;
- a ``type o`` declared in ``object o``: the regex path reads a sort written
  ``o`` there as ``o`` (:func:`_sort_members`), the parser path as Ivy's
  ``o.o``;
- a capitalised or reserved initialiser (``var w := X``): the regex path types
  no ``w``, the parser path gives ``w`` the return sort of a call named ``X``;
  no row is named so, so neither gives an edge;
- a chained method call written across lines (``s.m(x)`` then ``.n(y)`` on the
  next line; or a bracketed first part closed on the next line, ``(s`` then
  ``).m(x).n(y)``): Ivy's parse joins it into one name, located on its last
  dot's line, so the parser path keeps the name whole (no edge), while the regex
  path reads ``s.m``;
- a chained method call through a state variable or an object
  (``sv.m(x).n(y)``): the parser path's name is Ivy's resolved one, prefixed by
  its scopes, which the written text does not match, so it keeps it whole (no
  edge), while the regex path reads ``sv.m``;
- a monitor with no header (``around X {``) in a module's body whose mixee
  another file than the instance's declares: the copy step reads a copy's
  monitor formals from its header and the instance file's mixee rows, never
  from the rows Ivy's parser generates for the body (as one file's reading
  does, :func:`_owner_formals`), so a call through such a formal carries its
  receiver on the parser path alone;
- a second monitor body written on one line (``after a { … } after b { … }``):
  the regex path finds each row's body from the first ``{`` of its line
  (:func:`_bodies`), so only the first body has an owner, and the second's
  calls are references on the parser path alone;
- a ``...`` continuation object in a module's body whose members the text does
  not decide (:func:`_continuation_region`): one in a level holding an
  ``include`` line, or another header naming its object (``instance y``,
  ``class y``, ``extract y``, ``isolate y``, ``module y``); one after an
  ``instantiate`` there of a module no file declares, or whose object the text
  does not decide; one whose body, or a body of its object it inherits from,
  holds a declaration the copy step does not name (any but an action, a plain
  object, isolate or module, an ``instance``, an ``instantiate``, a monitor or
  an ``implement``), or one written on that body's own ``{`` line (a one-line
  body); one whose object a scope around its level declares while the copy's
  module does not; one where no row of the copy's line is under its object's
  name; one in a level holding a section block inside a section block, or a
  ``global { ... }`` block when the engine's lexer reserves ``global`` (Ivy 1.8's,
  never modelled; the engine reads every file at 1.7, where it reserves none; a
  continuation inside one is never read); and one
  inside a continuation that takes a plain declaration's dictionary, of a name
  that dictionary holds: the regex path gives its body no reference, nor
  anything inside it. A section block is read as Ivy's parser reads it, a
  dictionary of its own that it hands to no declaration outside it. A
  ``subclass y`` header, which the lexer does not read as a header, is not
  accounted for, as for a continuation outside a module;
- a plain object's or isolate's body in a module's body whose own names the text
  does not decide (:func:`_level_names`: a declaration there the copy step does
  not name, or names with a dot; text after one on its line; a nested object
  whose ``{`` is not on its header's line; a one-line body; an ``instantiate``
  of a module no file declares, several declare, or whose own names are
  undecided). Beside a ``...`` continuation of its object declared at its level,
  the regex path gives such a body no reference, nor anything inside it, as the
  continuation's names are among its row's children. With no such declaration
  at its level it is read from its row's children, each a member: where its
  object is continued elsewhere (outside the module, by a copied module, in the
  body of an object around it, or after another declaration's body on one
  line), a call there to a name only that continuation declares is the
  continuation's member's on the regex path and the outer name's on the parser
  path. A body the text decides is read by the names it declares
  (:func:`_level_members`);
- a copy inside a ``...`` continuation of an object that its module's own body
  continues too (``object y = { ... instantiate arr }``, ``arr`` holding
  ``object y = { ...``): the module's header leaves the outer continuation's
  names undecided (:func:`_unaccounted`), so the regex path reads no such copy;
  the copy's rows ``y.<name>`` lie in that continuation's body, where they
  would read as its members, though Ivy's parser declares them outside its
  dictionary of names.

The reserved words are Ivy's lexer's (``token_stream.reserved_words()``), so this
module needs the ``ivy`` package.

A candidate belongs to the innermost action, monitor or ``implement`` body that
holds it. In an action's body it is that action's: the action's qualified name and
its row's line. In a monitor (``before``, ``after`` or ``around X``) or in
``implement X`` it is X's, with no line. Its target is the name Ivy resolves from
where it is written: the innermost enclosing object or isolate whose direct
members include the written name's first part supplies the prefix, else the name
stands as written.

A ``module``'s body is the exception: its members have no rows of their own, and
Ivy compiles it only as each copy an ``instance`` or ``instantiate`` line makes of
it, whose rows sit on that line, in the module's own file as in another. So no
body inside a module's body has an owner in one file's reading, on every tier: a
Tier 2 or Tier 3 file, whose ``instance`` rows have no children, gives a module's
body no reference at all. A candidate there belongs to each copy's member (the
copy's qualified name and its row's line), or, in a monitor or an ``implement``, to
its mixee as read in the copy, whatever holds that action. Its target is the name
Ivy resolves in the copy: a module parameter is the instance's argument, and any
other name resolves from the ``instance`` line, never from where the module is
declared.

This module exposes five public helpers: ``extract_references_regex``, which reads
one file's bodies; ``extract_copy_references``, which reads every module copy of a
build's files, once, after all of them are read; ``variants_from_rows``, which reads
one file's ``variant`` rows, on every tier and both builds, for the method calls on a
sort with variants; ``fields_from_rows``, which reads one file's struct field and
destructor rows, on both builds, for the method calls through a field chain; and
``method_call_written_at``, which reads the one method call written at a position
and the text its name is written as, by the same scan as
``extract_references_regex``, for navigation. It also exposes ``written_names``, which
reads each name a text writes as a ``WrittenName``, a bracketed first part joined with
its tail, and with which the parser path reads the names of a chained call's line
(``ast_to_symbols._first_call``).
"""

from __future__ import annotations

import dataclasses
import os
import re
from bisect import bisect_left, bisect_right
from functools import partial
from typing import (
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    Iterator,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Set,
    Tuple,
    Union,
)

from lsprotocol.types import SymbolKind

# Four private names, read so that ``_lexed_objects`` reads a header exactly as
# ``object_scopes.token_scopes`` opens a body: its scope keywords
# (``_PREFIX_SCOPE_TOKENS``), the tokens between a keyword and its ``{``
# (``_SCOPE_HEADER_TOKENS``) and its dotted name (``_read_dotted_name``), with
# ``fallback_scanner``'s parameter skip (``_after_parentheses``). A change to how
# ``token_scopes`` reads a header changes the headers the copy step accounts for.
from ivy_lsp.core.parsing.fallback_scanner import _after_parentheses, _read_dotted_name
from ivy_lsp.core.parsing.object_scopes import (
    _PREFIX_SCOPE_TOKENS,
    _SCOPE_HEADER_TOKENS,
    object_path,
    token_scopes,
)
from ivy_lsp.core.parsing.source_scan import (
    find_matching_brace,
    mask_comments_and_native,
)
from ivy_lsp.core.parsing.statements import parse_params
from ivy_lsp.core.parsing.symbol_to_model import (
    KEYWORD_KINDS,
    _tier_label,
    parser_shape_parts,
)
from ivy_lsp.core.parsing.symbols import (
    MONITOR_KEYWORDS,
    STATEMENT_KEYWORDS,
    IvySymbol,
    SymbolReference,
    iter_qualified_rows,
)
from ivy_lsp.core.parsing.token_stream import reserved_words, tokenize_ivy
from ivy_lsp.core.patterns import (
    ACTION_BLOCK_RE,
    ACTION_SIG_RE,
    CONTAINER_DECL_RE,
    IMPLEMENT_BLOCK_RE,
    INCLUDE_RE,
    INSTANCE_RE,
    INSTANTIATE_RE,
    MIXER_NAME_RE,
    MODULE_DECL_RE,
    MONITOR_BLOCK_RE,
)
from ivy_lsp.core.semantic.method_calls import (
    FIELD_KINDS,
    Receiver,
    as_sort,
    field_step_sort,
)

# ---------------------------------------------------------------------------
# Regex patterns for reference extraction
# ---------------------------------------------------------------------------

# A name a body applies or names: dotted identifier parts, ASCII as Ivy's lexer
# reads them, and never the tail of a longer name, a numeral or a dotted path. So a
# chained call ``v.m(x).n(y)`` reads as ``v.m``, its first call. ``written_names``
# reads a text's names with it, and joins a bracketed first part with its tail.
CALL_NAME_RE = re.compile(
    r"(?<![A-Za-z0-9_.])[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*"
)
# A string literal: Ivy's lexer reads ``"…"`` on one line as a symbol.
_STRING_RE = re.compile(r'"[^"\n]*"')
# A requirement's label: ``require [lbl] fmla``.
_LABEL_RE = re.compile(r"\[\s*[A-Za-z_][A-Za-z0-9_.]*\s*\]")
# A ``while`` condition, its invariants and ``decreases`` clauses included: from
# the keyword to the ``{`` that opens the loop's body.
_WHILE_CONDITION_RE = re.compile(r"(?<![A-Za-z0-9_.])while(?![A-Za-z0-9_])[^{]*")
# The binders after ``some``: ``some x:t``, ``some(cf:packet.p)``,
# ``some (a:t, b:t)``; each is a name and, after a ``:``, its sort.
_BINDER = r"[A-Za-z_][A-Za-z0-9_]*(?:\s*:\s*[A-Za-z0-9_.]+)?"
_SOME_BINDERS_RE = re.compile(rf"\s*\(?\s*({_BINDER}(?:\s*,\s*{_BINDER})*)")
# What ends a statement, or changes the depth a ``;`` must be at to end it.
_STATEMENT_END_RE = re.compile(r"[;(){}\[\]]")
# What follows a ``var`` local's name: its written sort's ``:`` (``var v : S``), or
# its initialiser's ``:=`` (``var v := A(…)``).
_LOCAL_SORT_RE = re.compile(r"\s*:(?!=)\s*")
_INITIALISER_RE = re.compile(r"\s*:=")
# What makes a bracketed name one name with what follows it: the brackets that close
# it, then at once a dot and the dotted name Ivy's parser joins it with (``).next``,
# ``)).payload.append``).
_JOINED_TAIL_RE = re.compile(
    r"((?:\s*\))+)\.([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)"
)

# Where the action a monitor attaches to ends in its detail's second word:
# ``implement net.recv(host:…``, ``after init{``.
_MONITORED_END_RE = re.compile(r"[({]")

# The keywords of a row whose body is an action's.
_ACTION_KEYWORDS = frozenset({"action", "import action", "export action"})
# The keywords of a row whose body prefixes its members' names, as Ivy's parser
# does for an object's and an isolate's declarations.
_SCOPE_KEYWORDS = frozenset({"object", "isolate"})
# The words that open a section block (``specification { ... }``): a grouping of
# declarations, never a declaration's body, and with no row of its own.
_SECTION_WORDS = frozenset({"specification", "implementation", "private", "common"})


class _Owner(NamedTuple):
    """An action's, a monitor's or an ``implement``'s body, and whose calls it holds.

    ``row`` is the row the body was found from; a copy's monitor, read from a
    module's text, has none.
    """

    open: int
    close: int
    source_name: Optional[str]
    source_line: Optional[int]
    row: Optional[IvySymbol]


class _Scope(NamedTuple):
    """An object's or an isolate's body, or a ``...`` continuation's.

    A continuation's (:func:`_continuation_scope`) has no row of Tier 1's: its
    ``row`` stands for the continuation, and only its children, the rows the
    body holds, are read; its members are read where it is made.
    """

    open: int
    close: int
    qualified_name: str
    row: IvySymbol


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _keyword(row: IvySymbol) -> Optional[str]:
    """The row's declaration keyword; for a row with none, its detail's first word."""
    if row.decl_keyword:
        return row.decl_keyword
    words = (row.detail or "").split(None, 1)
    return words[0] if words else None


def _monitored(row: IvySymbol) -> Optional[str]:
    """The action a monitor's or an ``implement``'s row attaches to.

    It is the detail's second word, cut at the first ``(`` or ``{``:
    ``before frame.ack.handle``, ``implement net.recv(host:…``, ``after init {``.
    """
    words = (row.detail or "").split()
    if len(words) < 2:
        return None
    return _MONITORED_END_RE.split(words[1], 1)[0] or None


def _opens_section(code: str, brace: int) -> bool:
    """Whether the ``{`` at *brace* opens a section block, by the word before it."""
    end = brace
    while end > 0 and code[end - 1].isspace():
        end -= 1
    start = end
    while start > 0 and (code[start - 1].isalnum() or code[start - 1] == "_"):
        start -= 1
    return code[start:end] in _SECTION_WORDS


def _opening_brace(source: str, code: str, start: int, stop: int) -> Optional[int]:
    """The first ``{`` of code in ``[start, stop)`` that opens no section block.

    A section block is skipped whole, so neither its ``{`` nor any ``{`` inside it
    opens the body searched for.

    Args:
        source: The Ivy source text.
        code: *source* with its comments and native code masked.
        start: Where the search starts: a row's line start.
        stop: Where it ends: the next row's line start.

    Returns:
        The brace's offset, or None.
    """
    opening = code.find("{", start, stop)
    while opening != -1 and _opens_section(code, opening):
        closing = find_matching_brace(source, opening)
        if closing is None:
            return None
        opening = code.find("{", closing + 1, stop)
    return None if opening == -1 else opening


def _bodies(
    source: str,
    code: str,
    line_starts: List[int],
    rows: List[Tuple[str, IvySymbol]],
) -> Tuple[List[_Owner], List[_Scope]]:
    """Find the body of every action, monitor, ``implement``, object and isolate row.

    A row's body is the ``{ ... }`` whose ``{`` is the first one of code from the
    start of the row's line, before the start of the next row's line: a bodiless
    ``action handle`` followed by ``around handle {`` has none, and neither has one
    followed by a section block (:func:`_opening_brace`), nor a row on a line that
    opens with an ``instance`` or ``instantiate`` statement (:func:`_row_body`). A
    synthetic row is never an owner: an ``around`` gives two monitor rows on one
    body, which holds one owner.

    Args:
        source: The Ivy source text.
        code: *source* with its comments and native code masked.
        line_starts: The offset of each line's start.
        rows: Every row with its qualified name.

    Returns:
        The owners' bodies and the scopes' bodies.
    """
    row_lines = sorted({row.range[0] for _, row in rows})
    owners: Dict[int, _Owner] = {}
    scopes: List[_Scope] = []
    for qname, row in rows:
        keyword = _keyword(row)
        is_scope = keyword in _SCOPE_KEYWORDS
        is_action = not row.synthetic and keyword in _ACTION_KEYWORDS
        is_monitor = not row.synthetic and keyword in MONITOR_KEYWORDS
        if not (is_scope or is_action or is_monitor):
            continue
        body = _row_body(source, code, line_starts, row_lines, row)
        if body is None:
            continue
        opening, closing = body
        if is_scope:
            scopes.append(_Scope(opening, closing, qname, row))
        elif opening not in owners:
            owners[opening] = (
                _Owner(opening, closing, qname, row.range[0], row)
                if is_action
                else _Owner(opening, closing, _monitored(row), None, row)
            )
    return list(owners.values()), scopes


def _row_body(
    source: str,
    code: str,
    line_starts: List[int],
    row_lines: List[int],
    row: IvySymbol,
) -> Optional[Tuple[int, int]]:
    """The ``{ ... }`` of *row*, as :func:`_bodies` reads every row's body.

    It is the first ``{`` of code from the start of the row's line, before the
    start of the next row's line, that opens no section block
    (:func:`_opening_brace`). A row on a line that opens with an ``instance`` or
    ``instantiate`` statement (``INSTANCE_RE``, ``INSTANTIATE_RE``) has none:
    that statement opens no body, and the rows Ivy places on it are a module
    copy's, whose bodies are the module's, read by
    :func:`extract_copy_references`. So a ``{`` after it that no row owns (a
    ``proof`` block's: Tier 1 gives a ``ProofDecl`` no row) is never one.

    Args:
        source: The Ivy source text.
        code: *source* with its comments and native code masked.
        line_starts: The offset of each line's start.
        row_lines: Every row's line, sorted.
        row: The row.

    Returns:
        The body's ``{`` and ``}`` offsets, or None.
    """
    line = row.range[0]
    if line >= len(line_starts):
        return None
    start = line_starts[line]
    if INSTANCE_RE.match(code, start) or INSTANTIATE_RE.match(code, start):
        return None
    later = bisect_right(row_lines, line)
    if later < len(row_lines) and row_lines[later] < len(line_starts):
        stop = line_starts[row_lines[later]]
    else:
        stop = len(source)
    opening = _opening_brace(source, code, line_starts[line], stop)
    if opening is None:
        return None
    closing = find_matching_brace(source, opening)
    return None if closing is None else (opening, closing)


def _module_bodies(
    source: str,
    code: str,
    line_starts: List[int],
    rows: List[Tuple[str, IvySymbol]],
) -> List[Tuple[int, int]]:
    """The ``{ ... }`` of every ``module`` row.

    Ivy compiles a module's body only as its copies, which
    :func:`extract_copy_references` reads; a body inside one has no owner here,
    whatever row sits on its line.
    """
    module_rows = [row for _, row in rows if _keyword(row) == "module"]
    if not module_rows:
        return []
    row_lines = sorted({row.range[0] for _, row in rows})
    found = (
        _row_body(source, code, line_starts, row_lines, row) for row in module_rows
    )
    return [body for body in found if body is not None]


def _direct_members(
    scope: _Scope,
    scopes: List[_Scope],
    rows: List[Tuple[str, IvySymbol]],
    line_starts: List[int],
) -> FrozenSet[str]:
    """The names *scope* declares itself, by which Ivy prefixes a written name.

    They are its row's children when it has any; else the rows whose line starts
    in its body and in no nested scope's body (the lexer leaves an isolate's
    members flat, and Tier 3 every row). A statement row (``before X``,
    ``export X``) names a declaration made elsewhere and is never a member.
    """

    def lies_in(row: IvySymbol, body: _Scope) -> bool:
        line = row.range[0]
        return line < len(line_starts) and body.open < line_starts[line] < body.close

    if scope.row.children:
        members = scope.row.children
    else:
        nested = [s for s in scopes if scope.open < s.open and s.close < scope.close]
        members = [
            row
            for _, row in rows
            if lies_in(row, scope) and not any(lies_in(row, s) for s in nested)
        ]
    return frozenset(
        row.name for row in members if _keyword(row) not in STATEMENT_KEYWORDS
    )


def _resolve(
    written: str,
    enclosing: List[_Scope],
    members_of: Callable[[_Scope], FrozenSet[str]],
) -> str:
    """Resolve a called name as Ivy does, from where it is written.

    The innermost enclosing scope whose direct members include the name's first
    part prefixes it with its qualified name; a first part ``this`` is the
    innermost enclosing scope. Otherwise the name stands as written.

    Args:
        written: The name as the body writes it.
        enclosing: The scopes whose bodies hold the name, innermost first.
        members_of: A scope's direct member names.

    Returns:
        The resolved name.
    """
    first = written.split(".", 1)[0]
    if first == "this":
        if not enclosing:
            return written
        return enclosing[0].qualified_name + written[len("this") :]
    for scope in enclosing:
        if first in members_of(scope):
            return f"{scope.qualified_name}.{written}"
    return written


def _own_sort_row(scope_name: str) -> str:
    """The name, under a scope's row, of the row of the sort the scope names.

    It is the scope's own last name part: a stored row of an object's or a copy's
    ``type this`` (or ``variant this``) is nested under it with that name
    (``frame``'s is ``frame``, ``frame.ack``'s is ``ack``), while Ivy names that
    sort after the scope itself.

    Args:
        scope_name: The scope's qualified name.

    Returns:
        The row's name.
    """
    return scope_name.rsplit(".", 1)[-1]


def _sort_members(
    members_of: Callable[[_Scope], FrozenSet[str]],
) -> Callable[[_Scope], FrozenSet[str]]:
    """A scope's direct members as a written sort resolves through them.

    They are *members_of*'s, less the row of the scope's own sort
    (:func:`_own_sort_row`). A ``type o`` declared in ``object o`` (Ivy's ``o.o``)
    reads as ``o`` too.
    """

    def members(scope: _Scope) -> FrozenSet[str]:
        return members_of(scope) - {_own_sort_row(scope.qualified_name)}

    return members


def _resolve_sort(
    written: str,
    enclosing: List[_Scope],
    members_of: Callable[[_Scope], FrozenSet[str]],
) -> str:
    """Resolve a sort as written in the text, as Ivy does, from where it is written.

    As :func:`_resolve` resolves a called name, through :func:`_sort_members`:
    inside ``object o``, ``t`` is ``o.t``; ``this`` is the innermost enclosing
    scope.

    Args:
        written: The sort as the text writes it.
        enclosing: The scopes whose bodies hold it, innermost first.
        members_of: A scope's direct member names.

    Returns:
        The resolved sort.
    """
    return _resolve(written, enclosing, _sort_members(members_of))


def _blank(match: re.Match[str]) -> str:
    """The matched text with every character but a newline made a space."""
    return "".join("\n" if ch == "\n" else " " for ch in match.group())


def _masked_code(source: str) -> str:
    """*source* with its comments, native code and string literals blanked.

    Every offset and line of the result is the source's own.
    """
    return _STRING_RE.sub(_blank, mask_comments_and_native(source))


def _formals(
    detail: Optional[str], resolve_sort: Optional[Callable[[str], str]] = None
) -> Dict[str, Optional[str]]:
    """The parameter and return names a row's detail declares, with their sorts.

    Each name is an entry's text before its ``:``, its sort the text after it, as
    :func:`parse_params` reads the detail: ``(c:cid) returns (a:cid, b:cid)``
    gives ``c``, ``a`` and ``b``, each of sort ``cid``. A parsed action row's
    detail holds Ivy's resolved sorts (``(x:o.t)`` for ``action m(x:t)`` in
    ``object o``; a copy's arguments substituted); a sort written in the text, as
    a monitor's header writes it, resolves through *resolve_sort*. A lexer-tier
    (Tier 2) action row's sort is taken as written, unresolved (D13): ``t``, not
    ``o.t``, inside ``object o``, which may then reach a top-level ``m`` through
    the parent step. An entry with no sort, or one that is no dotted name, has
    the sort None.

    Args:
        detail: The row's detail, or a monitor's header after its name.
        resolve_sort: Resolves a sort written in the text; None for a detail
            whose sorts are already Ivy's.

    Returns:
        Each name's sort, by name; the first entry of a repeated name wins.
    """
    params, returns = parse_params(detail)
    entries = params + (returns.split(",") if returns else [])
    formals: Dict[str, Optional[str]] = {}
    for entry in entries:
        name, _, written = entry.partition(":")
        name = name.strip()
        if not name:
            continue
        sort = as_sort(written)
        if sort is not None and resolve_sort is not None:
            sort = resolve_sort(sort)
        formals.setdefault(name, sort)
    return formals


def _owner_formals(
    owner: _Owner,
    attached: str,
    actions: Dict[str, List[IvySymbol]],
    resolve_sort: Callable[[str], str],
    generated: Mapping[int, List[Tuple[str, IvySymbol]]],
) -> Dict[str, Optional[str]]:
    """The names Ivy renames ``fml:`` throughout *owner*'s body, with their sorts.

    An action's are its row's. A monitor's or an ``implement``'s are its own
    row's (``implement net.recv(s:sock) {``), its sorts as written; then those
    of the rows Ivy's parser generates for the body (``after X[after12]``,
    Tier 1), which hold the formals the parser path reads, the header's or, with
    no header, the mixee's, in Ivy's sorts, wherever the mixee is declared; then
    those of this file's action rows named as the action it attaches to:
    *attached*, resolved from where the monitor is written, else the name as
    written (a parsed row's detail already gives the qualified name). An action
    row's sort wins over the monitor's own of the same name.

    A generated row is the body's when it is on the monitor's line and its name
    before the bracket is the monitored name, ``.`` and ``_`` read alike: Ivy
    writes ``net_recv[implement7]`` for ``implement net.recv`` and
    ``packet.forward_to_client[after6]`` for an ``after forward_to_client`` in
    ``object packet``. So of two monitors on one line each reads its own.

    Args:
        owner: An owner's body.
        attached: *owner*'s ``source_name`` resolved as Ivy resolves a name
            written where the monitor is (:func:`_resolve`).
        actions: This file's action rows by qualified name.
        resolve_sort: Resolves a sort written where the monitor is
            (:func:`_resolve_sort`).
        generated: This file's generated monitor-body rows with their qualified
            names, by their line.

    Returns:
        Each name's sort (None when unknown), by name.
    """
    if owner.row is None:
        return {}
    if _keyword(owner.row) not in MONITOR_KEYWORDS:
        return _formals(owner.row.detail)
    formals = _formals(owner.row.detail, resolve_sort)
    monitored = (owner.source_name or "").replace(".", "_")
    for qname, row in generated.get(owner.row.range[0], ()):
        mixer = MIXER_NAME_RE.match(qname)
        if mixer is None or mixer.group(1).replace(".", "_") != monitored:
            continue
        for name, sort in _formals(row.detail).items():
            formals.setdefault(name, sort)
    if owner.source_name is not None:
        for row in actions.get(attached) or actions.get(owner.source_name, ()):
            formals.update(_formals(row.detail))
    return formals


def _own_spans(
    owner: _Owner, owners: List[_Owner], opens: List[int]
) -> Iterator[Tuple[int, int]]:
    """The spans of *owner*'s body that no body nested in it covers.

    Args:
        owner: An owner's body.
        owners: Every owner's body, by its ``{``'s offset.
        opens: Each of *owners*' ``{`` offsets, in the same order.

    Yields:
        Each span's start and end offsets.
    """
    start = owner.open + 1
    for nested in owners[
        bisect_right(opens, owner.open) : bisect_left(opens, owner.close)
    ]:
        if nested.open > start:
            yield start, nested.open
        start = max(start, nested.close + 1)
    if start < owner.close:
        yield start, owner.close


def _blocks(code: str, owner: _Owner) -> List[Tuple[int, int]]:
    """Every ``{ ... }`` block of *owner*'s body, the body itself included."""
    blocks = [(owner.open, owner.close)]
    opening = code.find("{", owner.open + 1, owner.close)
    while opening != -1:
        closing = find_matching_brace(code, opening)
        if closing is not None:
            blocks.append((opening, closing))
        opening = code.find("{", opening + 1, owner.close)
    return blocks


def _block_close(blocks: List[Tuple[int, int]], at: int) -> int:
    """The ``}`` of the innermost of *blocks* that holds offset *at*."""
    return max((b for b in blocks if b[0] < at < b[1]), key=lambda b: b[0])[1]


def _statement_end(code: str, start: int, stop: int) -> int:
    """Where the statement going on at *start* ends.

    Args:
        code: The masked source.
        start: An offset inside the statement.
        stop: The ``}`` of the innermost block holding the statement.

    Returns:
        The first ``;`` from *start* at the statement's own bracket depth, else
        *stop*.
    """
    depth = 0
    for match in _STATEMENT_END_RE.finditer(code, start, stop):
        mark = match.group()
        if mark == ";":
            if depth == 0:
                return match.start()
        elif mark in "([{":
            depth += 1
        elif depth == 0:
            break
        else:
            depth -= 1
    return stop


def _then_block_close(code: str, start: int, stop: int) -> int:
    """The ``}`` of the then-block of the ``if`` whose condition goes on at *start*.

    Args:
        code: The masked source.
        start: An offset inside the ``if``'s condition.
        stop: The ``}`` of the innermost block holding the ``if``.

    Returns:
        The close of the first ``{ ... }`` from *start*, else *stop*.
    """
    opening = code.find("{", start, stop)
    if opening == -1:
        return stop
    closing = find_matching_brace(code, opening)
    return stop if closing is None else closing


class WrittenName(NamedTuple):
    """A name as a body's text writes it, read as Ivy's parser joins it.

    Attributes:
        name: The name (``s.next`` for ``(s).next``).
        start: Where its first part starts.
        end: Where its last part ends.
        opening: Where its text opens: *start*, or the outermost ``(`` of a
            bracketed first part.
    """

    name: str
    start: int
    end: int
    opening: int


def _joined_tail(
    text: str, opening: int, last: int, start: int, end: int, reserved: FrozenSet[str]
) -> Optional[Tuple[int, re.Match[str]]]:
    """The tail Ivy's parser joins a bracketed name with, if it joins one.

    Args:
        text: The text the name is written in.
        opening: Where the name's text opens.
        last: Where the name's text ends.
        start: Where the read text starts; an opening bracket before it is none.
        end: Where the read text ends.
        reserved: The words Ivy's lexer reserves.

    Returns:
        The outermost opening bracket's offset and the :data:`_JOINED_TAIL_RE`
        match, or None when the name stands in no brackets of its own, the
        brackets are an argument list, or no dotted name follows their close at
        once.
    """
    tail = _JOINED_TAIL_RE.match(text, last, end)
    if tail is None:
        return None
    for _ in range(tail.group(1).count(")")):
        opening -= 1
        while opening >= start and text[opening].isspace():
            opening -= 1
        if opening < start or text[opening] != "(":
            return None
    # Ivy applies a symbol alone, its subscripts with it (``bfe[0][3](x)``): right
    # after a word that is no reserved word, the bracket is that symbol's argument
    # list. A ``[…]`` before the bracket is passed over as blanks are, a subscript
    # and a label alike, so the word before it decides.
    at = opening - 1
    while at >= 0 and (text[at].isspace() or text[at] == "]"):
        at = text.rfind("[", 0, at) - 1 if text[at] == "]" else at - 1
    if at >= 0 and (text[at].isalnum() or text[at] == "_"):
        word_end = at + 1
        while at >= 0 and (text[at].isalnum() or text[at] in "_."):
            at -= 1
        if text[at + 1 : word_end] not in reserved:
            return None
    return opening, tail


def written_names(
    text: str, start: int, end: int, reserved: FrozenSet[str]
) -> Iterator[WrittenName]:
    """Each name the text from *start* to *end* writes, as Ivy's parser joins it.

    A name is :data:`CALL_NAME_RE`'s match. One written alone inside one or more
    pairs of brackets whose close is followed at once by a dot and a dotted name is
    that one name with it (``(s).next`` is ``s.next``, ``((p)).g`` is ``p.g``), and
    a name so joined is joined again when it stands in brackets of its own
    (``((p).q).next`` is ``p.q.next``): Ivy's parser drops the brackets round a
    term and joins the term with the name after its dot. The brackets must be the
    name's own. Right after a word that is no reserved word they are that symbol's
    argument list, so ``other(s).next`` is the chain ``other(s)`` then ``.next``,
    read as its first name; a bracket holding an application
    (``(other(s)).next``) is that chain too. A ``[…]`` between the word and the
    brackets is passed over, a symbol's subscripts (``bfe[0][3](s).next``) and a
    requirement's label alike. Nothing is joined across a blank beside the dot.

    Args:
        text: The masked text, or a line of code.
        start: Where to read from.
        end: Where to stop.
        reserved: The words Ivy's lexer reserves.

    Yields:
        Each name, in the order written; a joined name's tail is no name of its
        own.
    """
    for head in CALL_NAME_RE.finditer(text, start, end):
        name, opening, last = head.group(), head.start(), head.end()
        while True:
            joined = _joined_tail(text, opening, last, start, end, reserved)
            if joined is None:
                break
            opening, tail = joined
            name, last = f"{name}.{tail.group(2)}", tail.end()
        yield WrittenName(name, head.start(), last, opening)


def _closing_bracket(text: str, opening: int, end: int) -> Optional[int]:
    """Where the bracket opened at *opening* closes, when its close ends the text.

    Args:
        text: The masked text.
        opening: The offset of a ``(``.
        end: Where the text ends.

    Returns:
        The offset of the ``)`` that closes it, or None when it closes nowhere
        before *end* or anything but blanks stands from its close to *end*.
    """
    depth = 0
    for index in range(opening, end):
        mark = text[index]
        if mark == "(":
            depth += 1
        elif mark == ")":
            depth -= 1
            if depth == 0:
                return None if text[index + 1 : end].strip() else index
    return None


def _single_call(
    names_text: str, start: int, end: int, reserved: FrozenSet[str]
) -> Optional[Tuple[WrittenName, int]]:
    """The one call the text from *start* to *end* is, when it is one.

    Every pair of brackets that wraps the text whole is dropped first, as Ivy's
    parser drops it (``(p)``, ``((s.append(c)))``). It is one call when what is
    left is, past blanks, a name alone or a name followed by one bracketed
    argument list that ends it (``stream_data.empty``, ``s.append(c)``, the
    joined ``(s).append(c)``); anything else (``x + 1``, ``f(a) + g(b)``,
    ``(a) + (b)``, ``0``) is none.

    Args:
        names_text: The masked text (:func:`_candidates`' *names_text*).
        start: Where an initialiser's right side starts, past its ``:=``.
        end: Where its statement ends.
        reserved: The words Ivy's lexer reserves.

    Returns:
        The name (:func:`written_names`) and where the text ends inside the
        brackets that wrap it, or None.
    """
    while True:
        opening = end - len(names_text[start:end].lstrip())
        closing = (
            _closing_bracket(names_text, opening, end)
            if names_text.startswith("(", opening, end)
            else None
        )
        if closing is None:
            break
        start, end = opening + 1, closing
    name = next(written_names(names_text, start, end, reserved), None)
    if name is None or names_text[start : name.opening].strip():
        return None
    applied = end - len(names_text[name.end : end].lstrip())
    if applied == end or (
        names_text[applied] == "("
        and _closing_bracket(names_text, applied, end) is not None
    ):
        return name, end
    return None


def _binder_names(binders: re.Match[str]) -> List[str]:
    """The names a ``some``'s binders declare, from a :data:`_SOME_BINDERS_RE` match."""
    return [binder.split(":", 1)[0].strip() for binder in binders.group(1).split(",")]


def _while_binders(code: str, start: int, stop: int) -> Iterator[Tuple[str, int, int]]:
    """Each binder a ``while some`` condition from *start* to *stop* declares.

    Ivy's parser binds such a binder in the loop's body, as it binds an ``if
    some``'s in the then-block: never past the body's close, and never in the
    loop's invariants or ``decreases`` clauses. A condition whose first word is
    not ``some`` gives none here, though Ivy binds one written ``x:t := e`` too;
    the module docstring lists that difference, and a key binder's.

    Args:
        code: The masked source, its ``while`` conditions still written.
        start: Where to look from.
        stop: Where to stop looking.

    Yields:
        Each binder's name, with the ``{`` and the ``}`` of its loop's body.
    """
    if code.find("while", start, stop) == -1:
        return
    for condition in _WHILE_CONDITION_RE.finditer(code, start, stop):
        written, opening = condition.start() + len("while"), condition.end()
        first = CALL_NAME_RE.search(code, written, opening)
        if (
            first is None
            or first.group() != "some"
            or code[written : first.start()].strip()
        ):
            continue
        binders = _SOME_BINDERS_RE.match(code, first.end(), opening)
        if binders is None or not code.startswith("{", opening, stop):
            continue
        closing = find_matching_brace(code, opening)
        if closing is None:
            continue
        for binder_name in _binder_names(binders):
            yield binder_name, opening, closing


def _candidates(
    owner: _Owner,
    spans: Iterator[Tuple[int, int]],
    code: str,
    names_text: str,
    formals: Mapping[str, Optional[str]],
    reserved: FrozenSet[str],
    resolve: Callable[[str], str],
    resolve_sort: Callable[[str], str],
) -> Iterator[Tuple[str, int, int, Optional[Receiver]]]:
    """Every name *owner*'s own body holds that Ivy may compile as a call.

    A name is read as :func:`written_names` reads it, a bracketed first part
    joined with the name after its dot.

    Skipped: a reserved word; a capitalised name (Ivy's lexer reads
    ``[A-Z][_a-zA-Z0-9]*`` as a variable, never a symbol); a ``var NAME``
    declaration's NAME, and the sort it is written with (``var NAME : S``); and a
    name whose first part Ivy renames, unless it is a method call through a value
    whose sort is known. Ivy renames one of *formals*; NAME from the end of the
    declaring statement to the close of the innermost block holding it (the
    statement's own right side is read before NAME is bound); and a ``some``
    binder: an ``if some`` condition's from the binder to the close of the
    ``if``'s then-block, a ``while some`` condition's over the loop's body
    (:func:`_while_binders`), any other's from the binder to the end of its
    statement.

    Such a name is a candidate when it is dotted (``s.append``) and its first
    part's sort is known (:class:`Receiver`): a formal's from *formals*; a ``var
    NAME : S`` local's S, resolved by *resolve_sort*; a ``var NAME := A(…)``
    local's the single call, field read or state-variable read on its right side
    (:func:`_single_call`), A resolved by *resolve*, or, for a method call ``u.n``
    through a formal or a local whose receiver is a sort (written, or carried
    over by a copy), ``u.n`` with ``u``'s receiver; and a ``var NAME := u``
    local's, a formal or a local copied whole, ``u``'s own receiver, whatever
    gives it, as Ivy gives the copy its source's sort. A ``some`` binder's sort,
    and a local's initialised in any other way or by a member read through a
    local whose sort is inferred, are unknown. A local in scope hides a formal of
    its name.

    Args:
        owner: An owner's body.
        spans: The spans of the body that are its own (:func:`_own_spans`).
        code: The masked source (:func:`_masked_code`).
        names_text: *code* with its labels and ``while`` conditions blanked too.
        formals: The names Ivy renames ``fml:`` in the body, each with its sort
            (None when unknown).
        reserved: The words Ivy's lexer reserves.
        resolve: Resolves a name written in the body as Ivy does.
        resolve_sort: Resolves a sort written in the body as Ivy does.

    Yields:
        Each candidate's name as :func:`written_names` reads it, where its first
        part starts and its last part ends and, for a method call through a
        formal or a local, its receiver (None for any other name).
    """
    blocks: List[Tuple[int, int]] = []
    # Each local's scopes, each with its receiver: None for a ``some`` binder and
    # for a ``var`` whose sort is unknown.
    locals_: Dict[str, List[Tuple[int, int, Optional[Receiver]]]] = {}
    declaring = False
    # A ``var`` local whose written sort is the next name: its name, its scope
    # and where that sort starts.
    typed: Optional[Tuple[str, Tuple[int, int], int]] = None
    previous = None

    def block_close(at: int) -> int:
        if not blocks:
            blocks.extend(_blocks(code, owner))
        return _block_close(blocks, at)

    def renamed(first: str, at: int) -> Tuple[bool, Optional[Receiver]]:
        """Whether Ivy renames *first* at *at*, and then its receiver, if known."""
        held = [scope for scope in locals_.get(first, ()) if scope[0] < at < scope[1]]
        if held:
            return True, max(held, key=lambda scope: scope[0])[2]
        if first in formals:
            sort = formals[first]
            return True, None if sort is None else Receiver(sort=sort)
        return False, None

    def initialised(call: WrittenName, end: int) -> Optional[Receiver]:
        """The receiver of a local whose initialiser is the one call *call*.

        *end* is where the initialiser's text ends inside the brackets that wrap
        it (:func:`_single_call`). A formal or a local copied whole (``var q :=
        p``, or ``p()`` applied to nothing, which Ivy reads as ``p``) gives its
        own receiver.
        """
        written = call.name
        if written in reserved or written[0].isupper():
            return None
        local, receiver = renamed(written.split(".", 1)[0], call.start)
        if not local:
            return Receiver(returned_by=resolve(written))
        if "." not in written:
            applied = "".join(names_text[call.end : end].split())
            return receiver if applied in ("", "()") else None
        if receiver is None or receiver.returned_by is not None:
            return None
        return Receiver(returned_by=written, returned_receiver=receiver)

    for start, end in spans:
        # A ``while`` condition is blanked in *names_text*, so its ``some`` is read
        # from *code*.
        for binder_name, opening, closing in _while_binders(code, start, end):
            locals_.setdefault(binder_name, []).append((opening, closing, None))
        for word in written_names(names_text, start, end, reserved):
            name, at = word.name, word.start
            if typed is not None:
                local, scope, sort_at = typed
                typed = None
                if at == sort_at:
                    # The written sort, never a candidate; one followed by more
                    # than an initialiser (``vector[t]``) is unknown.
                    rest = names_text[word.end : scope[0]].strip()
                    receiver = (
                        Receiver(sort=resolve_sort(name))
                        if not rest or rest.startswith(":=")
                        else None
                    )
                    locals_.setdefault(local, []).append((*scope, receiver))
                    continue
                locals_.setdefault(local, []).append((*scope, None))
            prior, previous = previous, name
            if declaring:
                declaring = False
                close = block_close(at)
                scope = (_statement_end(code, word.end, close), close)
                sort_colon = _LOCAL_SORT_RE.match(names_text, word.end)
                if sort_colon:
                    typed = (name, scope, sort_colon.end())
                    continue
                initialiser = _INITIALISER_RE.match(names_text, word.end)
                single = (
                    _single_call(names_text, initialiser.end(), scope[0], reserved)
                    if initialiser
                    else None
                )
                receiver = None if single is None else initialised(*single)
                locals_.setdefault(name, []).append((*scope, receiver))
                continue
            if name in reserved:
                declaring = name == "var"
                binders = (
                    _SOME_BINDERS_RE.match(names_text, word.end)
                    if name == "some"
                    else None
                )
                if binders:
                    close = block_close(at)
                    scope_end = (
                        _then_block_close(code, binders.end(), close)
                        if prior == "if"
                        else _statement_end(code, binders.end(), close)
                    )
                    for binder_name in _binder_names(binders):
                        locals_.setdefault(binder_name, []).append(
                            (at, scope_end, None)
                        )
                continue
            if name[0].isupper():
                continue
            local, receiver = renamed(name.split(".", 1)[0], at)
            if not local:
                yield name, at, word.end, None
            elif receiver is not None and "." in name:
                yield name, at, word.end, receiver


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def extract_references_regex(
    source: str,
    filepath: str,
    declaration_symbols: List[IvySymbol],
) -> List[SymbolReference]:
    """Extract the candidate call references of *source* using regex.

    Every name a body applies or names that Ivy may compile as a call is a
    candidate: a ``call`` statement's callee, an inline call in any form, and
    an action named without parentheses. Each is a candidate whatever the name
    holds; the semantic model keeps only those that name an action. Never a
    candidate: a reserved word; a capitalised name (an Ivy variable); anything in
    a comment, native code (``<<< ... >>>``) or a string literal; a requirement's
    ``[label]``; a ``while`` condition with its invariants and ``decreases``
    clauses; a ``var`` local's written sort; a name whose first part is the
    body's parameter or return (an action's from its row's detail; a monitor's or
    an ``implement``'s from its own row's detail, from the rows Ivy's parser
    generates for its body, and from this file's row of the action it attaches
    to: :func:`_owner_formals`), a ``var`` local after its declaring statement, or a
    ``some`` binder within its scope (:func:`_candidates`), unless it is a method
    call through that value with its sort known. Such a call's reference carries
    the name as written and its ``receiver``; every other reference's target is
    the name Ivy resolves, with no receiver. A name written twice gives two
    candidates.

    A body inside a ``module`` row's body has no owner here, whatever row sits on
    its line: Ivy compiles a module's body only as its copies, which
    :func:`extract_copy_references` reads. This holds for Tier 2's
    and Tier 3's own references too, where nothing reads the copies instead.

    Args:
        source: The full Ivy source text.
        filepath: Path to the source file (attached to each ``SymbolReference``).
        declaration_symbols: The file's rows, as any extraction tier gives them:
            nested under their objects (Tier 1, and Tier 2 for an object) or flat.
            They place each body, name its owner and declare its parameters.

    Returns:
        One ``call`` reference for each candidate in a body that has an owner,
        outside every module's body.
    """
    return [
        reference for _, _, reference in _scan(source, filepath, declaration_symbols)
    ]


def method_call_written_at(
    source: str,
    filepath: str,
    declaration_symbols: List[IvySymbol],
    line: int,
    character: int,
) -> Optional[Tuple[SymbolReference, str, int]]:
    """The method call written at a position of *source*, with its name's text.

    It is the dotted candidate :func:`extract_references_regex` makes there,
    found by the same scan of the innermost body holding the position, whose
    written name's span holds the position (``v.m``, the cursor on ``v`` or on
    ``m``; ``(v).m``, on ``v``, on ``m`` or between them). So navigation and the
    stored ``CALLS`` edges read one receiver: the reference's ``receiver`` says
    how ``v``'s sort is known when ``v`` is a formal or a local, and its
    ``target_name`` is then the name as :func:`written_names` reads it; with
    none, ``target_name`` is Ivy's resolved name, a state variable's call among
    them. :func:`~ivy_lsp.core.semantic.method_calls.method_members` reads
    either.

    Args:
        source: The file's text.
        filepath: The file's path, attached to the reference.
        declaration_symbols: The file's rows, as :func:`extract_references_regex`
            takes them.
        line: The position's 0-based line.
        character: The position's 0-based column, as an index into the line's
            Python string (code points, not LSP's UTF-16 units), and not clamped
            to the line: a column past the line's end lands on the next line
            (D24). Navigation calls it only where ``word_at_position`` finds a
            word, so its column is inside the line.

    Returns:
        The reference, the text its name is written as, from its first part's
        first letter to its last part's end (a bracketed first part's closing
        brackets, and a line break between them, are in it), and the position's
        offset in that text; or None where no dotted candidate is written:
        outside every body that has an owner (a module's body included), or on
        a name that is no candidate (a reserved word, a ``var`` local's sort, a
        call through a formal or a local whose sort is unknown).
    """
    starts = [0] + [m.end() for m in re.finditer("\n", source)]
    if not 0 <= line < len(starts) or character < 0:
        return None
    at = starts[line] + character
    for start, end, reference in _scan(source, filepath, declaration_symbols, at):
        if start <= at < end and "." in source[start:end]:
            return reference, source[start:end], at - start
    return None


def _written_sorts(
    source: str, rows: List[Tuple[str, IvySymbol]]
) -> Callable[[str, int], Optional[str]]:
    """Resolve a sort written on a line, as Ivy does, from the scopes that hold it.

    The scopes are the bodies of *rows*' objects and isolates (:func:`_bodies`)
    that hold the line's start, innermost first, and the sort resolves through
    their members (:func:`_resolve_sort`). A line in a ``module``'s body resolves
    nothing: Ivy reads that body only as each copy.

    Args:
        source: The file's text.
        rows: Every row of the file with its qualified name.

    Returns:
        A function from a written sort and its 0-based line to its resolved
        name, or None in a module's body or past the end of *source*.
    """
    code = _masked_code(source)
    line_starts = [0] + [m.end() for m in re.finditer("\n", source)]
    scopes = _bodies(source, code, line_starts, rows)[1]
    modules = _module_bodies(source, code, line_starts, rows)
    members: Dict[int, FrozenSet[str]] = {}

    def members_of(scope: _Scope) -> FrozenSet[str]:
        if scope.open not in members:
            members[scope.open] = _direct_members(scope, scopes, rows, line_starts)
        return members[scope.open]

    def resolve(written: str, line: int) -> Optional[str]:
        if line >= len(line_starts):
            return None
        at = line_starts[line]
        if any(start < at < end for start, end in modules):
            return None
        enclosing = sorted(
            (scope for scope in scopes if scope.open < at < scope.close),
            key=lambda s: s.close - s.open,
        )
        return _resolve_sort(written, enclosing, members_of)

    return resolve


def variants_from_rows(
    source: str, declaration_symbols: List[IvySymbol], tier_used: int
) -> Dict[str, List[str]]:
    """The variants a file's rows declare, each sort's in the order they are written.

    A ``variant`` row is the row of the type a ``variant V of B`` declares, its
    detail ``of B`` (Ivy's parser's rows; the lexer scan's, ``fallback_scan``).
    It gives ``B → V``. ``V`` is the sort the row declares, by its qualified
    name: a row named by its scope's last name part (:func:`_own_sort_row`)
    declares the scope's sort, so ``frame.ack.ack``, the row of ``variant this of
    frame`` inside ``object ack`` in ``object frame``, gives ``frame.ack``; any
    other row the sort of its own qualified name. ``B`` is read from the detail
    by :func:`parser_shape_parts`.

    At Tier 1 ``B`` is Ivy's own name, a module copy's arguments substituted, and
    a module copy's variant, whose row sits on its ``instance`` line, is read as
    any other. Below it ``B`` is as written, resolved from the row's line
    (:func:`_written_sorts`), and a row in a ``module``'s body gives none: Ivy
    compiles that body only as each copy, which a lexer-tier ``instance`` row
    does not hold. A line in a comment or native code has no row.

    Args:
        source: The file's text; below Tier 1 it places each object's body.
        declaration_symbols: The file's rows, as an extraction tier gives them.
        tier_used: The tier that made the rows.

    Returns:
        Each base sort's variants, by the base sort.
    """
    rows = list(iter_qualified_rows(declaration_symbols))
    # A row's line orders the variants as written; the rows' own order nests a
    # declaration under an object written before it.
    written = sorted(
        ((qname, row) for qname, row in rows if row.decl_keyword == "variant"),
        key=lambda item: item[1].range[0],
    )
    if not written:
        return {}
    tier = _tier_label(tier_used)
    resolve_written = None if tier_used == 1 else _written_sorts(source, rows)
    variants: Dict[str, List[str]] = {}
    for qname, row in written:
        base = parser_shape_parts(KEYWORD_KINDS["variant"], row.detail, tier).base_sort
        if base is not None and resolve_written is not None:
            base = resolve_written(base, row.range[0])
        if base is None:
            continue
        scope, _, leaf = qname.rpartition(".")
        variant = scope if scope and leaf == _own_sort_row(scope) else qname
        found = variants.setdefault(base, [])
        if variant not in found:
            found.append(variant)
    return variants


def fields_from_rows(
    declaration_symbols: List[IvySymbol], tier_used: int
) -> Dict[str, List[Tuple[str, Optional[str]]]]:
    """Each struct field and destructor row of one file, as a method call reads it.

    A ``field`` row (a struct field, named as Ivy names it) and a ``destructor``
    row make no model node, yet Ivy finds either as a member, and a receiver's
    field chain steps through it (engine-landing 414). Each row's detail is read
    by :func:`parser_shape_parts` at the reading's tier (``: t``, ``(X:S) : t``),
    and :func:`~ivy_lsp.core.semantic.method_calls.field_step_sort` says the sort
    a step through it reaches.

    Args:
        declaration_symbols: The file's rows, as an extraction tier gives them.
        tier_used: The tier that made the rows.

    Returns:
        By qualified name, each such row's kind (its keyword) and its step sort as
        written (``vector[t]`` too), None for a row that is no step: a destructor
        of more arguments, or a detail that names no sort.
    """
    tier = _tier_label(tier_used)
    fields: Dict[str, List[Tuple[str, Optional[str]]]] = {}
    for qname, row in iter_qualified_rows(declaration_symbols):
        kind = row.decl_keyword
        if kind not in FIELD_KINDS:
            continue
        parts = parser_shape_parts(kind, row.detail, tier)
        fields.setdefault(qname, []).append(
            (kind, field_step_sort(kind, len(parts.params), parts.sort))
        )
    return fields


def _scan(
    source: str,
    filepath: str,
    declaration_symbols: List[IvySymbol],
    at: Optional[int] = None,
) -> Iterator[Tuple[int, int, SymbolReference]]:
    """Each candidate of *source*'s bodies, as :func:`extract_references_regex` reads.

    Args:
        source: The full Ivy source text.
        filepath: Path to the source file (attached to each reference).
        declaration_symbols: The file's rows.
        at: An offset: when given, only the innermost body holding it is read.

    Yields:
        Each candidate's written name's start and end offsets, and its reference.
    """
    code = _masked_code(source)
    line_starts = [0] + [m.end() for m in re.finditer("\n", source)]
    rows = list(iter_qualified_rows(declaration_symbols))
    owners, scopes = _bodies(source, code, line_starts, rows)
    modules = _module_bodies(source, code, line_starts, rows)
    owners = [
        owner
        for owner in owners
        if not any(start < owner.open < end for start, end in modules)
    ]
    if not owners:
        return
    owners.sort(key=lambda o: o.open)
    opens = [owner.open for owner in owners]
    # Sorted by their ``{``, a body nested in another comes after it.
    read = (
        owners
        if at is None
        else [owner for owner in owners if owner.open < at < owner.close][-1:]
    )
    names_text = _LABEL_RE.sub(_blank, _WHILE_CONDITION_RE.sub(_blank, code))
    actions: Dict[str, List[IvySymbol]] = {}
    generated: Dict[int, List[Tuple[str, IvySymbol]]] = {}
    for qname, row in rows:
        if _keyword(row) in _ACTION_KEYWORDS:
            actions.setdefault(qname, []).append(row)
        elif row.synthetic and _keyword(row) in MONITOR_KEYWORDS:
            generated.setdefault(row.range[0], []).append((qname, row))
    reserved = reserved_words()
    members: Dict[int, FrozenSet[str]] = {}

    def members_of(scope: _Scope) -> FrozenSet[str]:
        if scope.open not in members:
            members[scope.open] = _direct_members(scope, scopes, rows, line_starts)
        return members[scope.open]

    for owner in read:
        if owner.source_name is None:
            continue
        enclosing = sorted(
            (scope for scope in scopes if scope.open < owner.open < scope.close),
            key=lambda s: s.close - s.open,
        )
        resolve = partial(_resolve, enclosing=enclosing, members_of=members_of)
        resolve_sort = partial(
            _resolve_sort, enclosing=enclosing, members_of=members_of
        )
        candidates = _candidates(
            owner,
            _own_spans(owner, owners, opens),
            code,
            names_text,
            _owner_formals(
                owner, resolve(owner.source_name), actions, resolve_sort, generated
            ),
            reserved,
            resolve,
            resolve_sort,
        )
        for name, start, end, receiver in candidates:
            yield start, end, SymbolReference(
                source_name=owner.source_name,
                target_name=name if receiver is not None else resolve(name),
                kind="call",
                line=bisect_right(line_starts, start) - 1,
                file_path=filepath,
                source_line=owner.source_line,
                receiver=receiver,
            )


# ---------------------------------------------------------------------------
# Module copies
# ---------------------------------------------------------------------------


class _FileText(NamedTuple):
    """One file's text as the copy step reads it, masked once."""

    source: str
    code: str
    names_text: str
    line_starts: List[int]
    top_rows: List[IvySymbol]
    rows: List[Tuple[str, IvySymbol]]


class _Module(NamedTuple):
    """A module's declaration: its file, its body's braces and its parameters."""

    path: str
    open: int
    close: int
    params: List[str]


class _Copy(NamedTuple):
    """One copy of a module's body, and how Ivy reads the names written in it.

    ``path`` and ``line`` are the outermost ``instance`` or ``instantiate``
    line's file and line, which every reference of the copy carries. ``rows``
    are the copy's member rows, ``chain`` the scopes a written name resolves
    through (innermost first) and ``params`` each module parameter's argument,
    resolved where the argument is written. ``declared_only`` holds inside a dotted
    copy read under the name it resolves to (:func:`_dotted_copy`), in the copy and
    every copy and object nested in it. Each of those scopes is read by the names
    its own body declares (a copy's, its module's; :func:`_declared_scope`): its
    members are those names, wherever Tier 1 placed their rows, so a name it
    declares never resolves past it; its rows, whose bodies are read, are only the
    children so named, and for the dotted copy itself only those on the copy's line
    (:func:`_level_members`).
    """

    path: str
    line: int
    prefix: str
    rows: List[IvySymbol]
    chain: List[_Scope]
    params: Dict[str, str]
    members_of: Callable[[_Scope], FrozenSet[str]]
    declared_only: bool = False


class _Region(NamedTuple):
    """A nested object's or continuation's body in a module's body, in a copy.

    ``inherited`` is, for a continuation's body that takes a plain declaration's
    dictionary of names (:func:`_object_names`), the names that dictionary held
    before it; empty otherwise. Ivy's parser hands the body that dictionary
    itself, so it holds each of those objects' own dictionaries too.
    """

    copy: _Copy
    open: int
    close: int
    inherited: FrozenSet[str] = frozenset()


class _Written(NamedTuple):
    """An ``instance`` or ``instantiate`` line as written, not yet bound.

    ``copy`` resolves the line's own names (its parameters are the enclosing
    copy's, if any); ``own`` is the new copy's own scope, None for an
    ``instantiate``, whose members join the enclosing scope.
    """

    copy: _Copy
    own: Optional[_Scope]
    module: str
    args: List[str]


# The keywords of a nested copy's row under its outer copy's: Ivy's expansion
# makes an ``object`` row of an instance written in a module's body.
_NESTED_COPY_KEYWORDS = frozenset({"object", "instance"})


def _file_text(source: str, top_rows: List[IvySymbol]) -> _FileText:
    """Mask *source* and index its lines and rows."""
    code = _masked_code(source)
    return _FileText(
        source=source,
        code=code,
        names_text=_LABEL_RE.sub(_blank, _WHILE_CONDITION_RE.sub(_blank, code)),
        line_starts=[0] + [m.end() for m in re.finditer("\n", source)],
        top_rows=top_rows,
        rows=list(iter_qualified_rows(top_rows)),
    )


def _qualified(prefix: str, name: str) -> str:
    """Join *name* under *prefix*, or give *name* alone when there is none."""
    return f"{prefix}.{name}" if prefix else name


def _copy_scope(prefix: str, row: IvySymbol) -> _Scope:
    """A copy's own scope, whose members are its row's children.

    It has no body in any file: its ``open`` is -1, which no ``{`` is.
    """
    return _Scope(-1, -1, prefix, row)


def _entries(text: Optional[str]) -> List[str]:
    """A parameter or argument list's entries in order, each cut at its ``:``."""
    if not text or not text.strip():
        return []
    return [entry.split(":", 1)[0].strip() for entry in text.split(",")]


def _resolve_in(copy: _Copy, written: str) -> str:
    """Resolve a name written in *copy*'s module body as Ivy reads it in the copy.

    A first part that is a module parameter becomes the copy's argument; else the
    name resolves through the copy's scopes (:func:`_resolve`).
    """
    first, dot, rest = written.partition(".")
    if first in copy.params:
        return copy.params[first] + dot + rest
    return _resolve(written, copy.chain, copy.members_of)


def _resolve_sort_in(copy: _Copy, written: str) -> str:
    """Resolve a sort written in *copy*'s module body as Ivy reads it in the copy.

    As :func:`_resolve_in` resolves a name, through :func:`_sort_members`: a module
    parameter is the copy's argument, ``this`` the copy, a module member type the
    copy's member (``t`` in ``tdata``'s copy of ``arr_t`` is ``tdata.t``).
    """
    return _resolve_in(
        copy._replace(members_of=_sort_members(copy.members_of)), written
    )


def _bound(written: _Written, module: _Module) -> _Copy:
    """The copy *written* makes of *module*: its scopes and its arguments bound."""
    copy = written.copy
    args = [_resolve_in(copy, arg) for arg in written.args]
    chain = copy.chain if written.own is None else [written.own] + copy.chain
    return copy._replace(chain=chain, params=dict(zip(module.params, args)))


def _body_at(text: _FileText, brace: Optional[int]) -> Optional[Tuple[int, int]]:
    """The ``{ ... }`` that opens at *brace*, or None."""
    if brace is None:
        return None
    closing = find_matching_brace(text.source, brace)
    return None if closing is None else (brace, closing)


def _module_of(
    text: _FileText, path: str, row: IvySymbol, row_lines: List[int]
) -> Optional[_Module]:
    """The body and parameters of *row*, a ``module`` row of *text*'s file.

    The body is found as :func:`_bodies` finds a row's (:func:`_row_body`); the
    parameters are ``MODULE_DECL_RE``'s, read from the row's line.
    """
    body = _row_body(text.source, text.code, text.line_starts, row_lines, row)
    if body is None:
        return None
    declared = MODULE_DECL_RE.match(text.code, text.line_starts[row.range[0]])
    params = _entries(declared.group(2)) if declared else []
    return _Module(path, body[0], body[1], params)


def _named_row(
    rows: List[IvySymbol], name: str, keywords: FrozenSet[str]
) -> Optional[IvySymbol]:
    """The first of *rows*, not synthetic, named *name* with one of *keywords*."""
    for row in rows:
        if not row.synthetic and row.name == name and _keyword(row) in keywords:
            return row
    return None


def _level_blocks(text: _FileText, open_: int, close: int) -> List[Tuple[int, int]]:
    """Each block ``{ ... }`` at the own level of the body ``{ ... }`` at *open_*.

    A ``{ ... }`` at the body's own level is a block unless it opens a section
    (``specification { ... }``), whose text stays at the body's level.
    """
    blocks: List[Tuple[int, int]] = []
    at = text.code.find("{", open_ + 1, close)
    while at != -1:
        if _opens_section(text.code, at):
            at = text.code.find("{", at + 1, close)
            continue
        closing = find_matching_brace(text.source, at)
        if closing is None or closing > close:
            break
        blocks.append((at, closing))
        at = text.code.find("{", closing + 1, close)
    return blocks


def _level_sections(text: _FileText, open_: int, close: int) -> List[Tuple[int, int]]:
    """Each section block at the own level of the body ``{ ... }`` at *open_*.

    A section block (``specification { ... }``, :data:`_SECTION_WORDS`) is read as
    :func:`_level_blocks` reads the level, its text at the body's level, so a
    section inside a section is one of them too. Ivy's parser reads a section as a
    nested ``top`` with a dictionary of its own, then declares its declarations in
    the level, without their objects' dictionaries (``ivy_parser.py``'s
    ``p_top_specification_lcb_top_rcb``).
    """
    sections: List[Tuple[int, int]] = []
    at = text.code.find("{", open_ + 1, close)
    while at != -1:
        closing = find_matching_brace(text.source, at)
        if closing is None or closing > close:
            break
        if _opens_section(text.code, at):
            sections.append((at, closing))
            at = text.code.find("{", at + 1, close)
        else:
            at = text.code.find("{", closing + 1, close)
    return sections


def _word_before(code: str, brace: int) -> str:
    """The word that ends just before the ``{`` at *brace*, past blanks (``global``)."""
    end = brace
    while end > 0 and code[end - 1].isspace():
        end -= 1
    start = end
    while start > 0 and (code[start - 1].isalnum() or code[start - 1] == "_"):
        start -= 1
    return code[start:end]


def _section_at(sections: List[Tuple[int, int]], at: int) -> Optional[Tuple[int, int]]:
    """The innermost of *sections* holding offset *at*, None for none."""
    holding = [s for s in sections if s[0] < at < s[1]]
    return min(holding, key=lambda s: s[1] - s[0]) if holding else None


def _held(blocks: List[Tuple[int, int]], opens: List[int], at: int) -> bool:
    """Whether a block of *blocks* (whose ``{`` offsets are *opens*) holds *at*."""
    held = bisect_left(opens, at) - 1
    return held >= 0 and blocks[held][1] >= at


def _level_lines(text: _FileText, open_: int, close: int) -> Iterator[int]:
    """The start of each line of the body ``{ ... }`` at *open_* that no block holds.

    The blocks are :func:`_level_blocks`': a section's lines stay at the body's
    level.
    """
    blocks = _level_blocks(text, open_, close)
    opens = [block[0] for block in blocks]
    first = bisect_right(text.line_starts, open_)
    last = bisect_left(text.line_starts, close)
    for start in text.line_starts[first:last]:
        if not _held(blocks, opens, start):
            yield start


class _Decl(NamedTuple):
    """A declaration starting a line at a module body's own level.

    ``kind`` names the pattern that matched it: ``container`` (an ``object``,
    ``isolate`` or ``module``), ``action``, ``monitor`` (``before``, ``after``,
    ``around`` or ``implement``), ``instance`` or ``instantiate``. ``body`` is
    its ``{ ... }``, for the kinds that have one.
    """

    kind: str
    match: "re.Match[str]"
    body: Optional[Tuple[int, int]]


# The declarations a module body's own level is read for, in the order they are
# tried on a line: a container's pattern also matches what no other one does.
_DECL_PATTERNS: Tuple[Tuple[str, "re.Pattern[str]"], ...] = (
    ("container", CONTAINER_DECL_RE),
    ("action", ACTION_BLOCK_RE),
    ("monitor", MONITOR_BLOCK_RE),
    ("monitor", IMPLEMENT_BLOCK_RE),
    ("instance", INSTANCE_RE),
    ("instantiate", INSTANTIATE_RE),
)


def _level_declarations(text: _FileText, open_: int, close: int) -> List[_Decl]:
    """Every declaration at the own level of the body ``{ ... }`` at *open_*.

    Each line at that level (:func:`_level_lines`) is matched by the canonical
    patterns (``ivy_lsp.core.patterns``). An action's, a monitor's or an
    ``implement``'s body opens where its pattern ends; a container's is the first
    ``{`` that opens no section from its line up to the next declaration at
    the same level, so a body-less one never takes a later member's body.
    """
    found: List[Tuple[str, "re.Match[str]", int]] = []
    for start in _level_lines(text, open_, close):
        for kind, pattern in _DECL_PATTERNS:
            match = pattern.match(text.code, start)
            if match:
                found.append((kind, match, start))
                break
    declarations: List[_Decl] = []
    for index, (kind, match, start) in enumerate(found):
        stop = found[index + 1][2] if index + 1 < len(found) else close
        if kind == "container":
            brace = _opening_brace(text.source, text.code, start, stop)
            body = _body_at(text, brace)
        elif kind in ("action", "monitor"):
            body = _body_at(text, match.end() - 1)
        else:
            body = None
        declarations.append(_Decl(kind, match, body))
    return declarations


def _line_end(text: _FileText, at: int, close: int) -> int:
    """Where the line holding offset *at* ends: the next line's start, or *close*."""
    following = bisect_right(text.line_starts, at)
    if following < len(text.line_starts):
        return min(text.line_starts[following], close)
    return close


def _level_names(
    text: _FileText,
    open_: int,
    close: int,
    declarations: List[_Decl],
    continued: FrozenSet[int],
    copied: Callable[[_Decl], Optional[FrozenSet[str]]],
) -> Optional[FrozenSet[str]]:
    """The names the body ``{ ... }`` at *open_* declares at its own level, read whole.

    They are the names Ivy's parser defines in the body's dictionary, by which it
    prefixes a name written there (``Ivy.__init__``, ``create_object``): an
    ``action``'s, with a body or none; a plain ``object``'s, an ``isolate``'s or a
    ``module``'s; an ``instance``'s; and those an ``instantiate`` line's module
    declares at its own level (*copied*). A ``...`` continuation ``object N = {
    ...`` in the body defines only names dotted under ``N``, none a member, and a
    monitor or an ``implement`` defines none (``MixinDecl.defines``). Every line at
    the body's own level (:func:`_level_lines`) must be one of those declarations,
    with nothing after it on its line (after its body's ``}``, for one with a
    body), a section's opening or closing line, ``...``, or blank; and nothing but
    ``...`` may follow the body's own ``{`` on its line.

    Args:
        text: The body's file.
        open_: The body's ``{``.
        close: The body's ``}``.
        declarations: The body's own level (:func:`_level_declarations`).
        continued: The ``{`` of each continuation's body in the file.
        copied: The names an ``instantiate`` line's module declares at its own
            level, None when they cannot be decided.

    Returns:
        The names, or None when a line holds anything else, a declaration names
        a dotted name, or an ``instantiate``'s names cannot be decided.
    """
    if text.code[open_ + 1 : _line_end(text, open_, close)].strip() not in ("", "..."):
        return None
    at_start = {decl.match.start(): decl for decl in declarations}
    names: Set[str] = set()
    for start in _level_lines(text, open_, close):
        end = _line_end(text, start, close)
        decl = at_start.get(start)
        if decl is None:
            line = text.code[start:end].strip()
            # A line holding only a section word and its ``{``: ``specification {``.
            brace = text.code.rfind("{", start, end)
            if line in ("", "...", "}") or (
                line.endswith("{")
                and _opens_section(text.code, brace)
                and len(text.code[start:brace].split()) == 1
            ):
                continue
            # An action declared with no body: ``action create(x:t) returns (y:t)``.
            bodiless = ACTION_SIG_RE.match(text.code, start)
            if bodiless is None or text.code[bodiless.end() : end].strip():
                return None
            if "." in bodiless.group(1):
                return None
            names.add(bodiless.group(1))
            continue
        tail = decl.match.end() if decl.body is None else decl.body[1] + 1
        if text.code[tail : _line_end(text, tail, close)].strip():
            return None
        if decl.kind == "monitor":
            continue
        if decl.kind == "instantiate":
            brought = copied(decl)
            if brought is None:
                return None
            names |= brought
            continue
        written = decl.match.group(2 if decl.kind == "container" else 1)
        if "." in written:
            return None
        if decl.kind == "container":
            # Its ``{`` on its own line: a body found further on is another's.
            if decl.body is None or decl.body[0] >= end:
                return None
            # Only an ``object`` is continued: Ivy's grammar has no ``...`` for an
            # isolate or a module.
            if decl.body[0] in continued:
                continue
        names.add(written)
    return frozenset(names)


class _Event(NamedTuple):
    """A declaration at a level that may give an object its names, as written.

    ``kind`` is ``plain`` for an ``object N = {`` body, ``continued`` for a ``...``
    continuation's (``object N = { ...``) and ``copy`` for an ``instantiate`` line,
    whose module may declare N. ``section`` is the section block at the level
    that holds it (:func:`_level_sections`), None for the level's own text.
    """

    kind: str
    decl: _Decl
    section: Optional[Tuple[int, int]]


def _object_events(
    text: _FileText,
    open_: int,
    close: int,
    name: str,
    declarations: List[_Decl],
    continued: FrozenSet[int],
    objects: Optional[_Objects],
) -> Optional[List[_Event]]:
    """The declarations of object *name* at the own level of the body at *open_*.

    They are its ``object name = {`` bodies, plain or continued, and every
    ``instantiate`` line there, in the text's order, when nothing else at the level
    may declare *name* unseen. An ``include`` line in the body, at any depth, may;
    so may any other header there naming *name* or a name under it: an ``instance
    name``, an ``isolate``, ``class``, ``extract`` or ``module`` of the name, an
    ``object name.x``. In a file whose code holds a ``...``, the headers are the
    lexer's (*objects*, :func:`_lexed_objects`), each a body's or another's; a file
    holding none is never lexed, and every mention of *name* at the level must then
    be one of its ``object name = {`` headers. Each declaration carries the section
    block holding it (:func:`_level_sections`), a dictionary of its own: a level
    holding a section inside a section is undecided. So is a level holding a
    ``global { ... }`` block when the engine's lexer reserves the word
    (:func:`reserved_words`, at ``ENGINE_LANGUAGE_VERSION``, every file's version
    whatever its ``#lang``; Ivy's ``specimpl : GLOBAL``, from ``ivy1.8``): at the
    engine's 1.7, ``global`` is an ordinary name (``after global {``). Such a block
    this step reads as no section (:data:`_SECTION_WORDS` holds no ``global``):
    how Ivy's parser names its declarations is not modelled. A continuation
    inside such a block is no declaration of any level read here, so it is
    never read.

    Args:
        text: The body's file.
        open_: The body's ``{``.
        close: The body's ``}``.
        name: The object's name, undotted.
        declarations: The body's own level (:func:`_level_declarations`).
        continued: The ``{`` of each continuation's body in the file.
        objects: The file's bodies and headers, or None for a file whose code
            holds no ``...``.

    Returns:
        The declarations, or None when another header may declare the object,
        sections nest, or a ``global`` block stands at the level.
    """
    if next(INCLUDE_RE.finditer(text.code, open_ + 1, close), None) is not None:
        return None
    sections = _level_sections(text, open_, close)
    if any(_section_at(sections, section[0]) for section in sections):
        return None
    blocks = _level_blocks(text, open_, close)
    if "global" in reserved_words() and any(
        _word_before(text.code, at) == "global" for at, _ in blocks + sections
    ):
        return None
    events: List[_Event] = []
    # Each body's header: its keyword's offset, by its ``{``; its name's offset.
    keywords: Dict[int, int] = {}
    named: Set[int] = set()
    for decl in declarations:
        match = decl.match
        if decl.kind == "instantiate":
            events.append(_Event("copy", decl, _section_at(sections, match.start())))
            continue
        if decl.kind not in ("container", "instance"):
            continue
        written = match.group(2 if decl.kind == "container" else 1)
        if written.split(".", 1)[0] != name:
            continue
        if (
            decl.kind != "container"
            or match.group(1) != "object"
            or written != name
            or decl.body is None
        ):
            return None
        events.append(
            _Event(
                "continued" if decl.body[0] in continued else "plain",
                decl,
                _section_at(sections, match.start()),
            )
        )
        keywords[match.start(1)] = decl.body[0]
        named.add(match.start(2))
    opens = [block[0] for block in blocks]
    if objects is not None:
        for header in objects.headers:
            if not open_ < header.at < close or _held(blocks, opens, header.at):
                continue
            if header.name.split(".", 1)[0] != name:
                continue
            if header.at not in keywords or keywords[header.at] != header.opens:
                return None
    else:
        mention = re.compile(rf"(?<![\w.]){re.escape(name)}(?!\w)")
        for found in mention.finditer(text.code, open_ + 1, close):
            if not _held(blocks, opens, found.start()) and found.start() not in named:
                return None
    return events


def _members_with(
    scope: _Scope,
    names: FrozenSet[str],
    members_of: Callable[[_Scope], FrozenSet[str]],
) -> Callable[[_Scope], FrozenSet[str]]:
    """*members_of*, except that *scope*'s members are *names*."""

    def members(of: _Scope) -> FrozenSet[str]:
        return names if of is scope else members_of(of)

    return members


class _Body(NamedTuple):
    """A copy's member body, with each name Ivy renames ``fml:`` in it and its sort."""

    owner: _Owner
    formals: Dict[str, Optional[str]]


def _dotted_copy(
    copy: _Copy,
    decl: _Decl,
    rows_named: Callable[[str, str], List[IvySymbol]],
    declared: Callable[[_Copy, _Decl], Optional[FrozenSet[str]]],
    beside: Callable[[_Copy, str], bool],
) -> Iterator[_Written]:
    """The copy of a dotted nested ``instance`` whose row *copy* does not hold.

    Ivy expands ``instance w.d : inner(rng)`` under the object ``w.d`` resolves to
    in the copy (:func:`_resolve_in`), and Tier 1 gives its members as children of
    that name's rows, beside the object's other members and those of any other copy
    written under the name: an action on the copy's line, an object or a copy
    merged under an existing row of its name, which may sit on another line. The
    copy's rows, whose bodies are read, are the children on its line whose names
    its module declares at its own level; with none, the copy is read with no rows
    when its line holds a dotted row beside the name, as :func:`_copies_of` makes
    an outermost copy. Its members are the names its module declares, wherever
    their rows sit (:func:`_members_with`), so a name it declares never resolves
    past it. The copy is read by declared names at every level (``declared_only``,
    :class:`_Copy`).

    Args:
        copy: The copy holding the ``instance`` line.
        decl: The ``instance`` line.
        rows_named: A file's ``object`` and ``instance`` rows of a qualified name.
        declared: The names the module declares (see :func:`_level_members`).
        beside: Whether a copy's line holds a dotted row that is not the given
            qualified name's nor under it.

    Yields:
        The copy, as written, when the name is dotted and its rows are read.
    """
    match = decl.match
    if "." not in match.group(1):
        return
    qualified = _resolve_in(copy, match.group(1))
    held = rows_named(copy.path, qualified)
    if not held:
        return
    names = declared(copy, decl)
    if names is None:
        return
    rows = [
        child
        for holder in held
        for child in holder.children
        if child.range[0] == copy.line and child.name in names
    ]
    if rows or beside(copy, qualified):
        # The rows on the copy's line, read as any scope inside the copy is.
        on_line = dataclasses.replace(held[0], children=rows)
        nested, scope = _declared_scope(copy, qualified, on_line, names)
        yield _Written(
            nested._replace(declared_only=True),
            scope,
            match.group(2),
            _entries(match.group(3)),
        )


def _declared_scope(
    copy: _Copy, prefix: str, row: IvySymbol, names: FrozenSet[str]
) -> Tuple[_Copy, _Scope]:
    """A scope nested in *copy*, read by the names its own body declares.

    Its rows are *row*'s children named in *names*; its own scope's members are
    *names*, wherever Tier 1 placed their rows (:func:`_members_with`).

    Args:
        copy: The copy holding the scope.
        prefix: The scope's qualified name.
        row: The scope's row.
        names: The names its body, or a nested copy's module, declares at its own
            level.

    Returns:
        The copy that reads the scope, its chain not yet holding the scope, and the
        scope.
    """
    held = dataclasses.replace(
        row, children=[child for child in row.children if child.name in names]
    )
    scope = _copy_scope(prefix, held)
    nested = copy._replace(
        prefix=prefix,
        rows=held.children,
        members_of=_members_with(scope, names, copy.members_of),
    )
    return nested, scope


def _named_rows(
    rows: List[IvySymbol], name: str, keywords: FrozenSet[str]
) -> List[IvySymbol]:
    """Every one of *rows*, not synthetic, named *name* with one of *keywords*."""
    return [
        row
        for row in rows
        if not row.synthetic and row.name == name and _keyword(row) in keywords
    ]


def _formals_agree(rows: List[IvySymbol]) -> bool:
    """Whether *rows*, the rows of one action, all declare the same formals.

    Two modules copied under one name may each declare an action of one name: Tier
    1 gives both their rows under the name, and one module's formals (a sort a
    method call's receiver is read by) are not the other's.

    Args:
        rows: The action's rows.

    Returns:
        True when no two rows' formals (:func:`_formals`) differ.
    """
    return len({tuple(_formals(row.detail).items()) for row in rows}) <= 1


def _continued_at(
    declarations: List[_Decl], continued: FrozenSet[int], name: str
) -> bool:
    """Whether a level declares a ``...`` continuation of the object *name*.

    Only an object is continued: Ivy's grammar has no ``...`` for an isolate or a
    module. A continuation whose header starts no line of the level (one written
    after another declaration's body on its line) is no declaration of the level,
    and is not seen here.

    Args:
        declarations: The level (:func:`_level_declarations`).
        continued: The ``{`` of each continuation's body inside the level's body.
        name: The object's name, as its header writes it.

    Returns:
        True when a container the level declares under *name* opens a
        continuation's body: ``object name = { ...``.
    """
    return any(
        decl.kind == "container"
        and decl.match.group(2) == name
        and decl.body is not None
        and decl.body[0] in continued
        for decl in declarations
    )


def _level_members(
    copy: _Copy,
    declarations: List[_Decl],
    actions_named: Callable[[str], List[IvySymbol]],
    continued: FrozenSet[int],
    continuation: Callable[[_Copy, _Decl], Optional[_Region]],
    beside: Callable[[_Copy, str], bool],
    rows_named: Callable[[str, str], List[IvySymbol]],
    declared: Callable[[_Copy, _Decl], Optional[FrozenSet[str]]],
) -> Iterator[Union[_Body, _Region, _Written]]:
    """The members of a module body's own level, as *copy* reads them.

    An action is read when the copy holds a row of its name; a nested object or
    isolate, or a nested ``instance``, when the copy holds its row: a nested
    ``instance``'s with children, or with none when the copy's line holds any
    other dotted row, one that is not its own nor under it (*beside*), as
    :func:`_copies_of` makes an outermost copy (a sibling member's row counts:
    such a copy may read nothing). A nested object's or isolate's plain body is
    read by the names it declares at its own level (*declared*) where the text
    decides them, in every copy: its rows are its row's children so named and its
    members those names, wherever Tier 1 placed their rows
    (:func:`_declared_scope`), as Ivy's parser hands a plain body the dictionary
    of its own names, to which a ``...`` continuation of the object adds only
    afterwards. One whose names are undecided is not read inside a
    ``declared_only`` copy; outside one it is read from its row's children, each
    a member, unless its level declares a ``...`` continuation of its name
    (:func:`_continued_at`), whose names are among those children: it is then
    not read. An undecided body read from its row's children takes for a member
    a name only a continuation written elsewhere declares (outside its level, or
    after another declaration's body on a line of it). A nested ``instance``
    whose row the copy does not hold is read when its name is dotted
    (``instance w.d : inner(rng)``),
    under the qualified name it resolves to in the copy: its rows are the
    children, on the copy's line, of that name's rows (*rows_named*) whose names
    its module declares at its own level (*declared*), or none when the line holds
    a dotted row beside the name, and its members those declared names; it is not
    read when the name has no row or its module's names are undecided
    (:func:`_dotted_copy`). Inside such a copy (``declared_only``,
    :class:`_Copy`), a nested ``instance``'s row too keeps only the children
    whose names its module declares, and those names are its members
    (:func:`_declared_scope`), as Tier 1 gives one row the members of every copy
    written under a name; a nested object, isolate or ``instance`` whose names
    are undecided is not read. There, an
    action, or a monitor's or an ``implement``'s mixee, whose rows disagree in
    their formals (two modules declaring one name, :func:`_formals_agree`) gives
    no body. A ``...``
    continuation (``object y = { ...``) is never read as the object its level
    declares plainly: its region is *continuation*'s, which reads it as Ivy's
    parser does (:func:`_continuation_region`), or none. A monitor or an
    ``implement`` is always read, credited to its mixee as read in the copy,
    whatever holds that action (a copy member, a module parameter's argument, a
    free action); a module's ``after init`` gives no edge only because no action
    is named ``init``. A nested ``module`` is skipped.

    Args:
        copy: The copy.
        declarations: The body's own level (:func:`_level_declarations`).
        actions_named: The action rows of a qualified name in the instance's
            file.
        continued: The ``{`` of each continuation's body inside the level's body.
        continuation: A continuation's region in a copy, None when its members
            cannot be decided.
        beside: Whether a copy's line holds a dotted row that is not the given
            qualified name's nor under it.
        rows_named: A file's ``object`` and ``instance`` rows of a qualified name,
            whatever their line.
        declared: The names a nested object's or isolate's body declares at its
            own level, or a nested ``instance``'s module, read in the given copy
            (:func:`_body_names`); None when they are undecided, or the module is
            not declared or is being read.

    Yields:
        A :class:`_Body` for an action with a body (the copy's member of its
        name, its formals its row's, whose sorts are Ivy's, the copy's arguments
        substituted) and for a monitor or an ``implement`` (its mixee's, its
        formals its own header's, sorts as written resolved in the copy
        (:func:`_resolve_sort_in`), and its mixee's, whose sort wins); a
        :class:`_Region` for a nested object, isolate or continuation; a
        :class:`_Written` for a nested ``instance`` or ``instantiate``.
    """
    for decl in declarations:
        match, body = decl.match, decl.body
        if decl.kind == "container":
            if match.group(1) == "module" or body is None:
                continue
            if body[0] in continued:
                region = continuation(copy, decl)
                if region is not None:
                    yield region
                continue
            row = _named_row(copy.rows, match.group(2), _SCOPE_KEYWORDS)
            if row is None:
                continue
            names = declared(copy, decl)
            prefix = _qualified(copy.prefix, row.name)
            if names is not None:
                nested, scope = _declared_scope(copy, prefix, row, names)
                nested = nested._replace(chain=[scope] + copy.chain)
                yield _Region(nested, body[0], body[1])
            elif not copy.declared_only and not _continued_at(
                declarations, continued, match.group(2)
            ):
                # Its names undecided and no continuation of it at this level: its
                # row's children are its members.
                nested = copy._replace(
                    prefix=prefix,
                    rows=row.children,
                    chain=[_copy_scope(prefix, row)] + copy.chain,
                )
                yield _Region(nested, body[0], body[1])
        elif decl.kind == "action":
            row = _named_row(copy.rows, match.group(1), _ACTION_KEYWORDS)
            if copy.declared_only and not _formals_agree(
                _named_rows(copy.rows, match.group(1), _ACTION_KEYWORDS)
            ):
                continue
            if row is not None and body is not None:
                name = _qualified(copy.prefix, row.name)
                owner = _Owner(body[0], body[1], name, row.range[0], row)
                yield _Body(owner, _formals(row.detail))
        elif decl.kind == "monitor":
            if body is None:
                continue
            mixee = _resolve_in(copy, match.group(2))
            if copy.declared_only and not _formals_agree(actions_named(mixee)):
                continue
            # The header after the mixee's name: ``implement recv(s:sock) {``.
            formals = _formals(
                match.string[match.end(2) : match.end() - 1],
                partial(_resolve_sort_in, copy),
            )
            for row in actions_named(mixee):
                formals.update(_formals(row.detail))
            yield _Body(_Owner(body[0], body[1], mixee, None, None), formals)
        elif decl.kind == "instance":
            row = _named_row(copy.rows, match.group(1), _NESTED_COPY_KEYWORDS)
            if row is None:
                yield from _dotted_copy(copy, decl, rows_named, declared, beside)
                continue
            if copy.declared_only:
                names = declared(copy, decl)
                if names is None:
                    continue
                prefix = _qualified(copy.prefix, row.name)
                nested, scope = _declared_scope(copy, prefix, row, names)
                if nested.rows or beside(copy, prefix):
                    yield _Written(
                        nested, scope, match.group(2), _entries(match.group(3))
                    )
                continue
            prefix = _qualified(copy.prefix, row.name)
            if row.children or beside(copy, prefix):
                yield _Written(
                    copy._replace(prefix=prefix, rows=row.children),
                    _copy_scope(prefix, row),
                    match.group(2),
                    _entries(match.group(3)),
                )
        else:
            yield _Written(copy, None, match.group(1), _entries(match.group(2)))


class _ObjectBody(NamedTuple):
    """An object-like body of a file, as the lexer reads it.

    ``name`` is its object's name as its header writes it (``""`` for none);
    ``around`` the names of the objects around the body and its own, dotted
    (:func:`object_path`; ``""`` inside a ``module``'s body or an object whose
    header names none), the qualified name Tier 1 gives the object's rows
    (``a.frame.idle``, ``DeclarationScopes`` putting ``a`` back); ``open`` and
    ``close`` the offsets of its ``{`` and ``}``; ``continued`` whether it is a
    ``...`` continuation's.
    """

    name: str
    around: str
    open: int
    close: int
    continued: bool


class _ObjectHeader(NamedTuple):
    """A header that declares an object-like name, as the lexer reads it.

    ``keyword`` is its keyword's token type (``OBJECT``, ``EXTRACT``,
    ``INSTANTIATE`` for ``instance``); ``name`` the dotted name it writes;
    ``object`` its full name, the objects around the header and that name
    (:func:`object_path`), None inside a ``module``'s body or an object whose
    header names none, where the object it declares cannot be named; ``at`` the
    offset of its keyword; ``opens`` the offset of the ``{`` it opens, None for
    none (an ``instance``'s).
    """

    keyword: str
    name: str
    object: Optional[str]
    at: int
    opens: Optional[int]


class _Objects(NamedTuple):
    """A file's object-like bodies and its headers, as the lexer reads them."""

    bodies: List[_ObjectBody]
    headers: List[_ObjectHeader]


# The keywords a header declares a name with: ``token_scopes``' scope keywords,
# a ``module``'s and an ``instance``'s (the lexer's ``INSTANTIATE``).
_HEADER_KEYWORDS = _PREFIX_SCOPE_TOKENS | {"MODULE", "INSTANTIATE"}


def _lexed_objects(source: str, path: str) -> _Objects:
    """Every non-empty object-like body of *source*, and every header in it.

    Ivy's parser declares no object for a continuation (``object frame = {
    ...``): the names declared in its body carry its name (``frame.idle``), and
    no object around it prefixes them. The bodies are :func:`token_scopes`'
    over the lexer's tokens, each found at its first token; a continuation's
    first token is its ``...``. A header is a keyword of ``_HEADER_KEYWORDS``
    and the dotted name after it, read as ``token_scopes`` reads one
    (``_read_dotted_name``, ``module object NAME`` included); it opens the
    ``{`` that follows it past the tokens a header may hold, whether or not a
    body is found in it (``object frame = {}`` opens one, empty). The lexer
    reads ``instance`` and ``instantiate`` as one keyword, whose name declares
    an object only when a ``:`` follows it, past its parameters if any
    (``instance frame : m``, ``instance frame(X:t) : m``, which open no ``{``);
    ``instantiate m(a)`` names the module it copies, and is none.

    Args:
        source: A file's text.
        path: The file's path, for the lexer's messages.

    Returns:
        The bodies and the headers, each in the text's order. A body the text
        never closes ends at the text's end.

    Raises:
        ImportError: When Ivy's lexer cannot be imported (:func:`tokenize_ivy`).
    """
    tokens = tokenize_ivy(source, path).tokens
    scopes = token_scopes(tokens)
    bodies: List[_ObjectBody] = []
    for i in range(1, len(tokens)):
        # A body's first token is the first whose scopes hold it; an
        # ``around``'s ``...`` opens no body.
        if len(scopes[i]) <= len(scopes[i - 1]):
            continue
        body = scopes[i][-1]
        close = next(
            (tokens[j].lexpos for j in range(i, len(tokens)) if body not in scopes[j]),
            len(source),
        )
        around = ".".join(object_path(scopes[i]) or ())
        continued = tokens[i].type == "DOTDOTDOT"
        bodies.append(
            _ObjectBody(body.name or "", around, tokens[i - 1].lexpos, close, continued)
        )
    headers: List[_ObjectHeader] = []
    for i, token in enumerate(tokens):
        if token.type not in _HEADER_KEYWORDS:
            continue
        start = i + 1
        if (
            token.type == "MODULE"
            and start < len(tokens)
            and tokens[start].type in ("OBJECT", "ISOLATE")
        ):
            start += 1
        name, after = _read_dotted_name(tokens, start)
        if name is None:
            continue
        opens: Optional[int] = None
        if token.type == "INSTANTIATE":
            if after < len(tokens) and tokens[after].type == "LPAREN":
                after = _after_parentheses(tokens, after)
            if after >= len(tokens) or tokens[after].type != "COLON":
                continue
        else:
            while after < len(tokens) and tokens[after].type in _SCOPE_HEADER_TOKENS:
                after += 1
            if after < len(tokens) and tokens[after].type == "LCB":
                opens = tokens[after].lexpos
        around_header = object_path(scopes[i])
        full = None if around_header is None else ".".join([*around_header, name])
        headers.append(_ObjectHeader(token.type, name, full, token.lexpos, opens))
    return _Objects(bodies, headers)


class _Merged(NamedTuple):
    """A file Ivy merges with another when it parses it, each part read when called.

    ``text`` is the file as the build read it, masked on its first call; None
    for a file the build did not read. ``source`` is its raw text, read from
    the disk for an unread file; None when it cannot be read. ``objects`` are
    its bodies and headers, lexed on their first call (:func:`_lexed_objects`).
    """

    text: Callable[[], Optional[_FileText]]
    source: Callable[[], Optional[str]]
    objects: Callable[[], _Objects]


def _declared_bodies(objects: _Objects, around: str) -> List[_ObjectBody]:
    """The bodies of *objects* that declare the object *around*, as Ivy reads them.

    A body under the object's name is one, an ``object``'s, an ``isolate``'s or
    a ``class``'s, except an ``extract``'s: Ivy's parser adds its names to the
    object's without starting them afresh, as a plain declaration does, and
    this step reads none that way. A ``module``'s body is a template's, under
    no object's name.

    Args:
        objects: A file's bodies and headers.
        around: The object's qualified name.

    Returns:
        The bodies, in the text's order.
    """
    extracts = {h.opens for h in objects.headers if h.keyword == "EXTRACT"}
    return [b for b in objects.bodies if b.around == around and b.open not in extracts]


def _unaccounted(objects: _Objects, around: str, before: int) -> bool:
    """Whether a header before offset *before* may declare *around* unseen.

    A header of the object (its full name is *around*) that opens no body
    declaring it (:func:`_declared_bodies`), such as ``object frame = {}``,
    ``instance frame : m``, ``extract frame = {...}`` or ``module frame =
    {...}``, and a header whose object cannot be named (inside a ``module``'s
    body) whose name ends with the object's last name both may: the
    continuation's inherited names then cannot be decided. A header of another
    object is none.

    Args:
        objects: A file's bodies and headers.
        around: The object's qualified name.
        before: The first offset not read.

    Returns:
        Whether such a header stands before *before*.
    """
    opened = {body.open for body in _declared_bodies(objects, around)}
    last = around.rsplit(".", 1)[-1]
    for header in objects.headers:
        if header.at >= before:
            continue
        if header.object is None:
            if header.name.rsplit(".", 1)[-1] == last:
                return True
        elif header.object == around and header.opens not in opened:
            return True
    return False


def _inheritance(
    text: _FileText,
    objects: _Objects,
    body: _ObjectBody,
    merged: Callable[[], List[_Merged]],
) -> Optional[FrozenSet[str]]:
    """The names a ``...`` continuation's body inherits, when they can be decided.

    Ivy's parser hands a continuation's body the names its object's latest plain
    declaration (``object frame = { ... }`` with no ``...``) read before the
    body defined, with those every continuation of the object read since then
    declared: one dictionary, which each plain declaration starts afresh and
    each body adds to (``Ivy.__init__``'s ``get_object_defined``;
    ``create_object``'s ``set_object_defined``). Ivy reads a file it merges
    where its ``include`` line stands, an order this step does not keep, so the
    names are decided only when that order cannot matter. Every header naming
    the object in a file read here (this file before the body, every other file
    of the include closure whose text names the object) is accounted for: one
    that opens no body declaring the object (:func:`_declared_bodies`), or one
    inside a ``module``'s body, leaves the names undecided
    (:func:`_unaccounted`). They stay undecided too
    when an ``include`` line follows the body; when the object's other bodies,
    plain or continued, lie in more than one file, this one (before the body)
    counting as one; when a file of the closure the build did not read holds a
    body of the object, or cannot be read. Otherwise they are the one file's
    rows of the object from its latest plain body on, before the body in this
    file; none without a plain body. An object's row is one whose qualified
    name is under the object's, read under the rest of it; Tier 1 names a
    statement in the object's body (``export``, ``implement``, ``after`` an
    action of another) at the top level, or under the object with a generated
    name, so none is read as a member of another's name.

    Args:
        text: The body's file.
        objects: That file's bodies and headers.
        body: The continuation's body.
        merged: The other files Ivy merges with this one, read when called.

    Returns:
        The names, or None when they cannot be decided: then no name written in
        a copy inside the body is decided either (:func:`_copies_of`).
    """
    if any(match.start() > body.open for match in INCLUDE_RE.finditer(text.code)):
        return None
    if _unaccounted(objects, body.around, body.open):
        return None
    prefix = body.around + "."
    last = body.around.rsplit(".", 1)[-1]
    own = [b for b in _declared_bodies(objects, body.around) if b.open < body.open]
    others: List[Tuple[_FileText, List[_ObjectBody]]] = []
    for other in merged():
        source = other.source()
        if source is None:
            return None
        # Only a file whose text names the object is lexed.
        if last not in source:
            continue
        lexed = other.objects()
        if _unaccounted(lexed, body.around, len(source)):
            return None
        found = _declared_bodies(lexed, body.around)
        if not found:
            continue
        read = other.text()
        if read is None:
            return None
        others.append((read, found))
    if len(others) > 1 or (own and others):
        return None
    if others:
        holder, decls = others[0]
        limit = len(holder.line_starts)
    else:
        holder, decls = text, own
        limit = bisect_right(text.line_starts, body.open) - 1
    starts = [decl.open for decl in decls if not decl.continued]
    if not starts:
        return frozenset()
    first = bisect_right(holder.line_starts, max(starts)) - 1
    return frozenset(
        qname[len(prefix) :]
        for qname, row in holder.rows
        if first <= row.range[0] < limit and qname.startswith(prefix)
    )


def _continuation_scope(
    text: _FileText, body: _ObjectBody, inherited: FrozenSet[str]
) -> Tuple[_Scope, FrozenSet[str]]:
    """A ``...`` continuation's body as a scope a written name resolves through.

    The rows it holds are those in the body whose qualified name is under the
    continuation's (``frame.idle``) or, for a declaration of the file's own
    inside an object, under the objects' names around it too
    (``a.frame.idle``), each under the rest of that name: an object's row and
    its own rows, at the top level or under the continued object's plain row.
    Its members are those rows' names and the ones it inherits.

    Args:
        text: The body's file.
        body: The continuation's body.
        inherited: The names it inherits (:func:`_inheritance`).

    Returns:
        The scope and its members.
    """
    held: List[IvySymbol] = []
    for qname, row in text.rows:
        if not body.open < text.line_starts[row.range[0]] < body.close:
            continue
        # ``around`` is ``""`` inside a ``module``'s body or a nameless object's,
        # ``name`` for a nameless header: no row is under either.
        for prefix in filter(None, (body.around, body.name)):
            if qname.startswith(prefix + "."):
                held.append(dataclasses.replace(row, name=qname[len(prefix) + 1 :]))
                break
    names = inherited | frozenset(row.name for row in held)
    line = bisect_right(text.line_starts, body.open) - 1
    # The row Tier 1 does not give a continuation: only its children are read.
    stand_in = IvySymbol(
        body.name, SymbolKind.Object, (line, 0, line, 0), held, decl_keyword="object"
    )
    return _Scope(body.open, body.close, body.name, stand_in), names


class _Levels(NamedTuple):
    """How the copy step reads a level of a module's text, from its build.

    ``text`` is a file's text; ``declarations`` a body's own level
    (:func:`_level_declarations`); ``continued`` the ``{`` of each continuation's
    body inside a body, lexed only when that body's code holds ``...``;
    ``objects`` a file's bodies and headers, None for a file whose code holds no
    ``...``, which is never lexed; ``module`` the copy an ``instantiate`` line
    written in a copy makes, with its module, None for a module the build does not
    declare.
    """

    text: Callable[[str], _FileText]
    declarations: Callable[[str, int, int], List[_Decl]]
    continued: Callable[[str, int, int], FrozenSet[int]]
    objects: Callable[[str], Optional[_Objects]]
    module: Callable[[_Copy, str, _Decl], Optional[Tuple[_Copy, _Module]]]


def _body_names(
    levels: _Levels,
    copy: _Copy,
    path: str,
    body: Tuple[int, int],
    stack: FrozenSet[Tuple[str, int]],
) -> Optional[FrozenSet[str]]:
    """The names a body of *path*'s file declares at its own level, in *copy*.

    They are :func:`_level_names`', an ``instantiate`` line's those its module's
    body declares, read the same way in the copy that line makes.

    Args:
        levels: How the build's text is read.
        copy: The copy the body is read in.
        path: The body's file.
        body: Its ``{`` and ``}``.
        stack: The modules being read, by file and ``{``: one read again is
            undecided.

    Returns:
        The names, or None when they cannot be decided.
    """

    def copied(decl: _Decl) -> Optional[FrozenSet[str]]:
        return _copy_names(levels, levels.module(copy, path, decl), stack)

    open_, close = body
    return _level_names(
        levels.text(path),
        open_,
        close,
        levels.declarations(path, open_, close),
        levels.continued(path, open_, close),
        copied,
    )


def _copy_names(
    levels: _Levels,
    found: Optional[Tuple[_Copy, _Module]],
    stack: FrozenSet[Tuple[str, int]],
) -> Optional[FrozenSet[str]]:
    """The names a copy's module declares at its own level, read in that copy.

    Args:
        levels: How the build's text is read.
        found: The copy and its module, None for a module the build does not
            declare.
        stack: The modules being read, by file and ``{``: one read again is
            undecided.

    Returns:
        The names, or None when they cannot be decided.
    """
    if found is None or (found[1].path, found[1].open) in stack:
        return None
    inner, module = found
    return _body_names(
        levels,
        inner,
        module.path,
        (module.open, module.close),
        stack | {(module.path, module.open)},
    )


def _object_names(
    levels: _Levels,
    copy: _Copy,
    path: str,
    level: Tuple[int, int],
    name: str,
    before: int,
    stack: FrozenSet[Tuple[str, int]],
) -> Optional[Tuple[bool, FrozenSet[str]]]:
    """The names object *name* holds at offset *before* of a level, as Ivy's parser.

    Ivy's parser keeps, at each level, one dictionary of each object's names: a
    plain declaration (``object name = {`` with no ``...``, or a copy whose module
    declares *name* plainly, handing over that module's dictionary for it) starts
    it afresh, and each continuation read after one adds its body's names
    (``create_object``, ``inst_mod``'s ``set_object_defined``, ``Ivy.__init__``'s
    ``get_object_defined``). A continuation read before any plain declaration has
    a dictionary of its own, which nothing after it reads. A section block
    (``specification { ... }``) keeps a dictionary of its own and hands none to
    the level (:func:`_level_sections`), so only the declarations in the section
    holding *before*, or in the level's own text when none does, count. So those
    declarations (:func:`_object_events`) are read in the text's order up to
    *before*, a copy's module read in the copy its line makes, to its end, where
    only its own text, outside its sections, counts.

    Args:
        levels: How the build's text is read.
        copy: The copy the level is read in.
        path: The level's file.
        level: The level's body, its ``{`` and ``}``.
        name: The object's name, undotted.
        before: The first offset not read.
        stack: The modules being read, by file and ``{``: one read again is
            undecided.

    Returns:
        Whether a plain declaration of *name* is read by then, and the names; None
        when they cannot be decided: another header may declare the object, a
        copy's module is one the build does not declare, or a body's names cannot
        be decided (:func:`_level_names`).
    """
    open_, close = level
    events = _object_events(
        levels.text(path),
        open_,
        close,
        name,
        levels.declarations(path, open_, close),
        levels.continued(path, open_, close),
        levels.objects(path),
    )
    if events is None:
        return None
    within = _section_at(_level_sections(levels.text(path), open_, close), before)
    declared = False
    names: FrozenSet[str] = frozenset()
    for event in events:
        if event.decl.match.start() >= before:
            break
        if event.section != within:
            continue
        if event.kind == "copy":
            found = levels.module(copy, path, event.decl)
            if found is None or (found[1].path, found[1].open) in stack:
                return None
            inner, module = found
            held = _object_names(
                levels,
                inner,
                module.path,
                (module.open, module.close),
                name,
                module.close,
                stack | {(module.path, module.open)},
            )
            if held is None:
                return None
            if held[0]:
                declared, names = held
            continue
        if event.kind == "continued" and not declared:
            continue
        body = event.decl.body
        # Every body event has one: :func:`_object_events` refuses one without.
        assert body is not None
        own = _body_names(levels, copy, path, body, stack)
        if own is None:
            return None
        names = own if event.kind == "plain" else names | own
        declared = True
    return declared, names


def _continuation_region(
    levels: _Levels,
    copy: _Copy,
    path: str,
    level: Tuple[int, int],
    decl: _Decl,
    stack: FrozenSet[Tuple[str, int]],
    inherited: FrozenSet[str],
) -> Optional[_Region]:
    """A ``...`` continuation's region at a level of a module's body, in *copy*.

    Ivy's parser declares no object for ``object y = { ...`` and names its body's
    declarations ``y.<name>``; a copy's name prefixes them only when the copy's
    module declares ``y`` plainly at that level, wherever (``AstRewriteSubstPrefix
    .rewrite_atom`` prefixes a name whose first part the module defines). So the
    continuation's rows are the children of the copy's ``y`` row when the copy has
    one, read under the copy's name; else the rows on the copy's line whose
    qualified name is under ``y``, read under ``y`` alone, never the copy's name
    or an object's around it, as Tier 1 names them (at the top level, or under an
    unrelated ``y`` row of the file). Its members are the names its own body
    declares and those ``y`` holds before it at its level (:func:`_object_names`);
    a later body or copy adding to ``y`` adds none. A name that is not a member
    resolves outward through the copy's scopes, as any name written in the copy.
    When the level is itself the body of a continuation that takes a plain
    declaration's dictionary (*inherited*, :class:`_Region`), that dictionary is
    the level's from its start, by alias (``Ivy.__init__``): it holds the
    dictionaries of the objects it names, which the level's text does not show.

    The members are exact or the continuation gives no region: none when they
    cannot be decided; when its header writes a dotted name; when its name is
    one the inherited dictionary holds (the continued object's names may then
    come from a body or copy of another level); when the copy has no ``y`` row
    and a scope around the level declares ``y`` (whose prefix Ivy's parser may
    give the rows); or when no row of the copy's line is under ``y``. A
    continuation with no region gives nothing inside it either: its body is
    never read.

    Args:
        levels: How the build's text is read.
        copy: The copy the level is read in.
        path: The module's file.
        level: The level's body, its ``{`` and ``}``.
        decl: The continuation's declaration at that level.
        stack: The modules being read, by file and ``{``.
        inherited: The names the level's own dictionary inherits, when the level
            is an inheriting continuation's body (:class:`_Region`).

    Returns:
        The region, or None.
    """
    match, body = decl.match, decl.body
    name = match.group(2)
    # Every container :func:`_level_members` hands over has a body.
    assert body is not None
    if "." in name or name in inherited:
        return None
    held = _object_names(levels, copy, path, level, name, match.start(), stack)
    own = None if held is None else _body_names(levels, copy, path, body, stack)
    if held is None or own is None:
        return None
    row = _named_row(copy.rows, name, _SCOPE_KEYWORDS)
    if row is not None:
        prefix, rows = _qualified(copy.prefix, name), row.children
    else:
        if _resolve(name, copy.chain, copy.members_of) != name:
            return None
        under = name + "."
        rows = [
            dataclasses.replace(found, name=qname[len(under) :])
            for qname, found in levels.text(copy.path).rows
            if found.range[0] == copy.line and qname.startswith(under)
        ]
        if not rows:
            return None
        # The row Tier 1 does not give a continuation: only its children are read.
        row = IvySymbol(
            name,
            SymbolKind.Object,
            (copy.line, 0, copy.line, 0),
            rows,
            decl_keyword="object",
        )
        prefix = name
    scope = _copy_scope(prefix, row)
    nested = copy._replace(
        prefix=prefix,
        rows=rows,
        chain=[scope] + copy.chain,
        members_of=_members_with(scope, held[1] | own, copy.members_of),
    )
    return _Region(nested, body[0], body[1], held[1] if held[0] else frozenset())


def _copies_of(
    path: str,
    text: _FileText,
    merged: Callable[[], List[_Merged]],
    lexed: Callable[[], _Objects],
) -> Iterator[_Written]:
    """Each copy an ``instance`` or ``instantiate`` line of *text*'s file makes.

    An ``instance N : M(args)`` line's copy is the ``instance`` row on that line
    named N or ending with ``.N``, which must have children; its prefix is the
    row's qualified name. An ``instantiate M(args)`` line's copy is the innermost
    enclosing scope's children on that line (the file's top-level rows there, at
    top level), which must be some; its prefix is that scope's qualified name.
    A copy whose rows are none there is still made when its line holds a row of
    a dotted qualified name, not the ``instance`` row's own: Ivy's parser names
    a ``...`` continuation's members in a module's body ``y.<name>``, under no
    copy's name unless the module declares ``y`` plainly, and Tier 1 gives them
    such rows on the copy's line, which the continuation is read from
    (:func:`_continuation_region`); a lower tier's ``instance`` row, with no
    children, has none beside it. The line's own names, the module and the
    arguments, resolve from where it is written: the scopes enclosing it.

    An enclosing scope is an object's or an isolate's body, or a ``...``
    continuation's (:func:`_lexed_objects`, :func:`_continuation_scope`).
    Ivy's parser declares no object for a continuation, so Tier 1 gives one no
    row and names what its body declares with its name, dotted, even inside a
    plain object: ``frame.tdata`` for ``instance tdata``, ``frame.push`` for an
    ``instantiate`` copy's ``push``. An ``instance`` row is found by its name's
    last part, and a continuation's members are its body's rows under the rest
    of their names and those it inherits from the object's plain declaration
    (:func:`_inheritance`), so its copies' rows and the names written in them
    read as an object's do. A line inside a continuation whose inherited names
    cannot be decided makes no copy: any name written in it might be one.

    Args:
        path: The file's absolute path.
        text: The file's text.
        merged: The other files Ivy merges with this one when it parses it,
            read when called.
        lexed: The file's bodies and headers (:func:`_lexed_objects`), lexed
            once for the build, shared with the reading of the modules in it.

    Yields:
        Each copy as written.
    """
    scopes: List[_Scope] = []
    members: Dict[int, FrozenSet[str]] = {}
    found_scopes = False

    def file_scopes() -> List[_Scope]:
        nonlocal found_scopes
        if not found_scopes:
            found_scopes = True
            scopes.extend(
                _bodies(text.source, text.code, text.line_starts, text.rows)[1]
            )
        return scopes

    # The file's object-like bodies and headers, lexed on first use; a file with
    # no ``...`` holds no continuation and is never lexed here.
    def file_objects() -> _Objects:
        return lexed() if "..." in text.source else _Objects([], [])

    # Each continuation body's scope, its members and whether they are decided,
    # by its brace, built when a line inside it is first read. Its members are
    # read by the scope's identity: a scope of a row's may open at that brace.
    continued: Dict[int, Tuple[_Scope, FrozenSet[str], bool]] = {}

    def continuations(at: int) -> List[Tuple[_Scope, FrozenSet[str], bool]]:
        objects = file_objects()
        around = []
        for body in objects.bodies:
            if body.continued and body.open < at < body.close:
                if body.open not in continued:
                    inherited = _inheritance(text, objects, body, merged)
                    scope, names = _continuation_scope(
                        text, body, inherited or frozenset()
                    )
                    continued[body.open] = (scope, names, inherited is not None)
                around.append(continued[body.open])
        return around

    def members_of(scope: _Scope) -> FrozenSet[str]:
        for known, names, _ in continued.values():
            if known is scope:
                return names
        if scope.open < 0:
            return frozenset(
                row.name
                for row in scope.row.children
                if _keyword(row) not in STATEMENT_KEYWORDS
            )
        if scope.open not in members:
            members[scope.open] = _direct_members(
                scope, file_scopes(), text.rows, text.line_starts
            )
        return members[scope.open]

    def enclosing(at: int) -> List[_Scope]:
        return sorted(
            [scope for scope in file_scopes() if scope.open < at < scope.close]
            + [scope for scope, _, _ in continuations(at)],
            key=lambda s: s.close - s.open,
        )

    def undecided(at: int) -> bool:
        return not all(decided for _, _, decided in continuations(at))

    # The qualified names of each line's dotted rows: a continuation's members in
    # a copied module's body, named ``y.<name>``, on the copy's line.
    dotted: Dict[int, List[str]] = {}
    for qname, row in text.rows:
        if "." in qname:
            dotted.setdefault(row.range[0], []).append(qname)

    def beside(line: int, own: str) -> bool:
        """Whether *line* holds a dotted row that is not *own* nor under it."""
        return any(
            qname != own and not qname.startswith(own + ".")
            for qname in dotted.get(line, ())
        )

    instances: Dict[Tuple[int, str], List[Tuple[str, IvySymbol]]] = {}
    for qname, row in text.rows:
        if _keyword(row) == "instance" and (
            row.children or beside(row.range[0], qname)
        ):
            key = (row.range[0], row.name.rsplit(".", 1)[-1])
            instances.setdefault(key, []).append((qname, row))

    for match in INSTANCE_RE.finditer(text.code):
        line = bisect_right(text.line_starts, match.start(1)) - 1
        # A row is found by its name's last part: a dotted written name
        # (``instance w.d : ep``) is its last part's row, under w, and a copy
        # inside a ``...`` continuation a top-level row named with the
        # continuation's name (``frame.tdata``).
        written = match.group(1)
        found = next(
            (
                entry
                for entry in instances.get((line, written.rsplit(".", 1)[-1]), ())
                if entry[0] == written or entry[0].endswith("." + written)
            ),
            None,
        )
        if found is None or undecided(match.start(1)):
            continue
        qname, row = found
        copy = _Copy(
            path, line, qname, row.children, enclosing(match.start(1)), {}, members_of
        )
        yield _Written(
            copy, _copy_scope(qname, row), match.group(2), _entries(match.group(3))
        )

    for match in INSTANTIATE_RE.finditer(text.code):
        line = bisect_right(text.line_starts, match.start(1)) - 1
        if undecided(match.start(1)):
            continue
        chain = enclosing(match.start(1))
        held = chain[0].row.children if chain else text.top_rows
        rows = [row for row in held if row.range[0] == line]
        if not rows and line not in dotted:
            continue
        prefix = chain[0].qualified_name if chain else ""
        copy = _Copy(path, line, prefix, rows, chain, {}, members_of)
        yield _Written(copy, None, match.group(1), _entries(match.group(2)))


def _may_copy(source: str, module_tails: FrozenSet[str]) -> bool:
    """Whether a file's text may hold a copy of a module the build declares.

    It may when an ``instance`` or ``instantiate`` line names a module whose
    last name part is one the build's ``module`` rows end with. A prefilter on
    the unmasked text: a line in a comment admits a file, never a copy.
    """
    written = [m.group(2) for m in INSTANCE_RE.finditer(source)]
    written += [m.group(1) for m in INSTANTIATE_RE.finditer(source)]
    return any(name.rsplit(".", 1)[-1] in module_tails for name in written)


def _declared_modules(
    files: Mapping[str, Tuple[str, List[IvySymbol]]],
) -> Dict[str, List[Tuple[str, IvySymbol]]]:
    """Each ``module`` row of *files* that declares a module, by qualified name.

    A ``module`` row of a copy is Ivy's expansion of a module declared in a
    module's body, not a declaration in that file, and is left out: one under an
    ``instance`` row, and one whose line declares no module (an ``instantiate``
    copy's, on its ``instantiate`` line).
    """
    declared: Dict[str, List[Tuple[str, IvySymbol]]] = {}

    for path, (source, rows) in files.items():
        starts: List[int] = []

        def declares(line: int) -> bool:
            if not starts:
                starts.extend([0] + [m.end() for m in re.finditer("\n", source)])
            return line < len(starts) and bool(
                MODULE_DECL_RE.match(source, starts[line])
            )

        def walk(syms: List[IvySymbol], prefix: str, in_copy: bool) -> None:
            for row in syms:
                qname = _qualified(prefix, row.name)
                keyword = _keyword(row)
                if keyword == "module" and not in_copy and declares(row.range[0]):
                    declared.setdefault(qname, []).append((path, row))
                walk(row.children, qname, in_copy or keyword == "instance")

        walk(rows, "", False)
    return declared


def extract_copy_references(
    files: Mapping[str, Tuple[str, List[IvySymbol]]],
    scope_of: Optional[Callable[[str], Iterable[str]]] = None,
    library_files: Optional[Mapping[str, Tuple[str, List[IvySymbol]]]] = None,
    include_closure_of: Optional[Callable[[str], Iterable[str]]] = None,
) -> List[SymbolReference]:
    """Extract the candidate call references of every module copy in *files*.

    Ivy compiles a ``module``'s body only as each copy an ``instance`` or an
    ``instantiate`` line makes of it, expanded where that line is written; the
    module's members have no rows, and a copy's rows sit on that line, often in
    another file. So this step reads across files, once per build, while
    :func:`extract_references_regex` reads one file. For each ``instance`` and
    ``instantiate`` line (``INSTANCE_RE``, ``INSTANTIATE_RE``) of *files* (a
    line of *library_files* is never read as a copy):

    - the copy is its rows on that line (:func:`_copies_of`); a line inside a
      ``...`` continuation has them named with the continuation's name,
      dotted, as Ivy's parser declares no object for a continuation, and the
      continuation's members include those it inherits from the object's plain
      declaration, read in the files Ivy merges with the line's
      (*include_closure_of*); a line whose inherited names cannot be decided
      is skipped, as is a line with no rows, where Ivy made no copy (a line in
      a module's own body, a lower tier's file); a copy whose own rows are none
      is made when its line holds a dotted row that is not its own nor under it
      (a continuation's member in its module, ``y.push``, :func:`_copies_of`);
    - its module is the name the line writes, resolved from there
      (:func:`_resolve`), among the ``module`` rows of *files*, or, for a
      qualified name no file of *files* declares, those of *library_files* (a
      protocol's declaration is always read before a library's of its name):
      the instance's own file's (for a nested line, then the file holding it),
      else the one file's that declares it, else, of several, the one
      declaration whose file is in the instance file's File scope. None (a
      module no file given declares), or several in or out of that scope, skips
      the copy;
    - each member body at the module body's own level, sections included, is
      read (:func:`_level_members`): an action with a body, when the copy holds
      its row, is the copy's member of its name; a monitor (``before``,
      ``after`` or ``around X``) or ``implement X`` is always its mixee's, X as
      read in the copy, whatever holds that action (a copy member, a parameter's
      argument, a free action). A module's ``after init`` gives no edge only
      because no action is named ``init``. A nested ``object N`` is read as the
      copy's ``N``: where the text decides the names its own body declares, they
      are its members, and no name only a ``...`` continuation of ``N`` declares
      is; where it does not, ``N`` is not read when its level continues it, and
      otherwise its row's children are its members, a continuation's written
      elsewhere among them (:func:`_level_members`). A nested ``instance N :
      M2(args)`` or ``instantiate M2(args)`` is read as a copy too, its names
      written in the outer copy. A
      dotted ``instance w.d : M2(args)`` whose row the copy does not hold is
      read under the name it resolves to in the copy, its rows the children on
      the copy's line of that name's rows whose names ``M2`` declares at its own
      level, its members those names wherever Tier 1 placed their rows, and
      inside it each nested object or copy keeps only the children its own body
      (a copy's module) declares, its members those names; where those names are
      undecided it is not read, and an action there whose rows disagree in their
      formals gives no body. A nested ``module`` is never read;
    - a ``...`` continuation ``object y = { ...`` at a level of the module's
      body (the body, or a nested object's) is read as Ivy's parser reads it
      (:func:`_continuation_region`): its rows the copy's ``y`` row's children
      when the copy has one, read under the copy's name, else the copy line's
      rows under ``y``, read under ``y`` alone; a name written in it its member
      when its own body declares it or a plain declaration of ``y`` read before
      it at its level does (an ``object y = {`` body, or an ``instantiate``
      whose module declares ``y`` plainly, :func:`_object_names`), with the
      continuations of ``y`` between them, never a later body's, and only those
      in the same section block (``specification { ... }``) or outside every
      one. Where the text does not decide those names (an ``include`` line in
      the level, another header there naming ``y``, an ``instantiate`` there of
      a module no file declares, a declaration the copy step does not name, a
      level that is an inheriting continuation's body whose dictionary holds
      ``y``), the continuation gives no reference.

    A body's candidates are :func:`extract_references_regex`'s. An action's
    formals are its copy row's; a monitor's are its own header's and those of its
    mixee's action rows in the instance's file (none for a mixee declared only in
    another file, as Ivy's parser reads it). A written name resolves as
    Ivy reads it in the copy: a first part that is a module parameter becomes the
    instance's argument; else the innermost of the copy's nested objects, the
    copy and the scopes enclosing its ``instance`` line whose direct members
    include the first part supplies the prefix (``this`` is the innermost); a
    ``...`` continuation's body is such a scope, its members the names declared
    in that body. Else the name stands as written. The module's declaring object
    is never one of them. A sort written in the module's text (a ``var v : S``
    local's, a monitor header's) resolves the same way
    (:func:`_resolve_sort_in`); a copy row's formals already hold Ivy's sorts. A
    method call through a formal or a local keeps its written name and its
    receiver, as in :func:`extract_references_regex`.

    Args:
        files: The files a stored build read, by absolute path: each one's
            source text and rows, as :func:`extract_references_regex` gets them.
        scope_of: A file's File scope from its normalized absolute path, the one
            ``wire_calls`` is given; it picks among a module name's declarations
            in several files. ``None`` picks none of them.
        library_files: The standard-library files whose declarations the build
            stores, by absolute path in the File scope's form, as *files* holds
            them: read only for their ``module`` declarations, so a copy in
            *files* of a library module is expanded from the library file's
            text. ``None`` reads none.
        include_closure_of: A file's own include closure from its normalized
            absolute path: the files Ivy merges with it when it parses it,
            whatever the File scope, which a continued object's other bodies
            are read in. A file of *files* or *library_files*, matched by name
            or by real path, is read from its rows and text; another is read
            from the disk, only for a continuation around a copy, and holding
            a body of the object, or not opening, leaves the continuation's
            names undecided, as a header of the object that no file's body
            accounts for does (:func:`_inheritance`). ``None`` reads the file
            alone.

    Returns:
        One ``call`` reference for each candidate of each copy, carrying the
        ``instance`` line's file and line (the outermost line, for a nested
        copy). An action member's ``source_name`` is the copy's qualified name
        of it and its ``source_line`` the line of the copy's row; a monitor's or
        an ``implement``'s ``source_name`` is its mixee, with no
        ``source_line``.
    """
    library = library_files or {}
    declared = _declared_modules(files)
    for name, found in _declared_modules(library).items():
        # A protocol's declaration of the name is read, never the library's.
        declared.setdefault(name, found)
    if not declared:
        return []
    module_tails = frozenset(name.rsplit(".", 1)[-1] for name in declared)

    texts: Dict[str, _FileText] = {}

    def text_of(path: str) -> _FileText:
        if path not in texts:
            texts[path] = _file_text(*(files[path] if path in files else library[path]))
        return texts[path]

    readable = {os.path.normpath(path): path for path in [*files, *library]}
    # The closure names a file by the resolver's real path, which the build's own
    # name for it need not be (a protocol folder reached through a link).
    by_real: Dict[str, str] = {}

    def read_as(closure_path: str) -> Optional[str]:
        """The build's name of a closure file it read, by name or by real path."""
        if closure_path in readable:
            return readable[closure_path]
        if not by_real:
            by_real.update((os.path.realpath(p), p) for p in readable.values())
        return by_real.get(os.path.realpath(closure_path))

    unread: Dict[str, Optional[str]] = {}

    def source_of(path: str) -> Optional[str]:
        """A file's raw text: the build's, else the disk's; None if it won't open."""
        if path in files or path in library:
            return (files[path] if path in files else library[path])[0]
        if path not in unread:
            try:
                with open(path, encoding="utf-8", errors="replace") as handle:
                    unread[path] = handle.read()
            except OSError:
                unread[path] = None
        return unread[path]

    lexed: Dict[str, _Objects] = {}

    def objects_of(path: str) -> _Objects:
        if path not in lexed:
            lexed[path] = _lexed_objects(source_of(path) or "", path)
        return lexed[path]

    def merged_with(path: str) -> List[_Merged]:
        """The other files of *path*'s include closure, read or not."""
        if include_closure_of is None:
            return []
        merged = []
        for other in sorted(include_closure_of(os.path.normpath(path))):
            name = read_as(other)
            if name == path:
                continue
            if name is None:
                merged.append(
                    _Merged(
                        lambda: None,
                        partial(source_of, other),
                        partial(objects_of, other),
                    )
                )
            else:
                merged.append(
                    _Merged(
                        partial(text_of, name),
                        partial(source_of, name),
                        partial(objects_of, name),
                    )
                )
        return merged

    modules: Dict[Tuple[str, int], Optional[_Module]] = {}

    scopes: Dict[str, FrozenSet[str]] = {}

    def in_scope(path: str) -> FrozenSet[str]:
        if scope_of is None:
            return frozenset()
        if path not in scopes:
            scopes[path] = frozenset(
                os.path.normpath(p) for p in scope_of(os.path.normpath(path))
            )
        return scopes[path]

    def module_named(
        name: str, prefer: Tuple[str, ...], instance_file: str
    ) -> Optional[_Module]:
        found = declared.get(name, [])
        chosen = next(
            (entry for path in prefer for entry in found if entry[0] == path), None
        )
        if chosen is None and len(found) == 1:
            chosen = found[0]
        if chosen is None and len(found) > 1:
            scope = in_scope(instance_file)
            held = [entry for entry in found if os.path.normpath(entry[0]) in scope]
            if len(held) == 1:
                chosen = held[0]
        if chosen is None:
            return None
        path, row = chosen
        key = (path, row.range[0])
        if key not in modules:
            text = text_of(path)
            row_lines = sorted({r.range[0] for _, r in text.rows})
            modules[key] = _module_of(text, path, row, row_lines)
        return modules[key]

    actions_in: Dict[str, Dict[str, List[IvySymbol]]] = {}

    def actions_of(path: str) -> Dict[str, List[IvySymbol]]:
        """One file's action rows by qualified name."""
        if path not in actions_in:
            actions: Dict[str, List[IvySymbol]] = {}
            for qname, row in iter_qualified_rows(files[path][1]):
                if _keyword(row) in _ACTION_KEYWORDS:
                    actions.setdefault(qname, []).append(row)
            actions_in[path] = actions
        return actions_in[path]

    level_declarations: Dict[Tuple[str, int], List[_Decl]] = {}

    def level_of(path: str, open_: int, close: int) -> List[_Decl]:
        if (path, open_) not in level_declarations:
            level_declarations[(path, open_)] = _level_declarations(
                text_of(path), open_, close
            )
        return level_declarations[(path, open_)]

    def continued_in(path: str, open_: int, close: int) -> FrozenSet[int]:
        """The ``{`` of each continuation's body in a body holding ``...``."""
        if text_of(path).code.find("...", open_, close) == -1:
            return frozenset()
        return frozenset(
            body.open
            for body in objects_of(path).bodies
            if body.continued and open_ < body.open < close
        )

    def lexed_in(path: str) -> Optional[_Objects]:
        """A file's bodies and headers, None for one whose code holds no ``...``."""
        return objects_of(path) if "..." in text_of(path).code else None

    def copy_of(
        copy: _Copy, path: str, module: str, args: Optional[str]
    ) -> Optional[Tuple[_Copy, _Module]]:
        """The copy a line of *path*'s module text writing *module* makes in *copy*.

        The module is found as :func:`expand` finds it; *args* is the line's
        argument text. None for a module the build does not declare.
        """
        written = _Written(copy, None, module, _entries(args))
        found = module_named(
            _resolve_in(copy, written.module), (copy.path, path), copy.path
        )
        return None if found is None else (_bound(written, found), found)

    def copied_module(
        copy: _Copy, path: str, decl: _Decl
    ) -> Optional[Tuple[_Copy, _Module]]:
        """The copy an ``instantiate`` line of *path*'s module text makes in *copy*."""
        return copy_of(copy, path, decl.match.group(1), decl.match.group(2))

    levels = _Levels(text_of, level_of, continued_in, lexed_in, copied_module)

    line_dotted: Dict[Tuple[str, int], List[str]] = {}

    def beside(copy: _Copy, own: str) -> bool:
        """Whether *copy*'s line holds a dotted row that is not *own* nor under it."""
        key = (copy.path, copy.line)
        if key not in line_dotted:
            line_dotted[key] = [
                qname
                for qname, row in text_of(copy.path).rows
                if row.range[0] == copy.line and "." in qname
            ]
        return any(
            qname != own and not qname.startswith(own + ".")
            for qname in line_dotted[key]
        )

    copy_rows: Dict[str, Dict[str, List[IvySymbol]]] = {}

    def copy_rows_named(path: str, qname: str) -> List[IvySymbol]:
        """A file's ``object`` and ``instance`` rows of *qname*, on any line."""
        if path not in copy_rows:
            rows: Dict[str, List[IvySymbol]] = {}
            for name, row in text_of(path).rows:
                if not row.synthetic and _keyword(row) in _NESTED_COPY_KEYWORDS:
                    rows.setdefault(name, []).append(row)
            copy_rows[path] = rows
        return copy_rows[path].get(qname, [])

    reserved = reserved_words()
    references: List[SymbolReference] = []

    def expand(
        written: _Written, prefer: Tuple[str, ...], stack: FrozenSet[Tuple[str, int]]
    ) -> None:
        module = module_named(
            _resolve_in(written.copy, written.module), prefer, written.copy.path
        )
        if module is None or (module.path, module.open) in stack:
            return
        read(
            _bound(written, module),
            module.path,
            module.open,
            module.close,
            stack | {(module.path, module.open)},
        )

    def read(
        copy: _Copy,
        path: str,
        open_: int,
        close: int,
        stack: FrozenSet[Tuple[str, int]],
        inherited: FrozenSet[str] = frozenset(),
    ) -> None:
        text = text_of(path)

        def actions_named(name: str) -> List[IvySymbol]:
            # The instance file's rows only: Ivy's parser renames no formal of a
            # mixee declared only in another file (``after recv_x`` keeps ``n``).
            return actions_of(copy.path).get(name, [])

        def continuation(at: _Copy, decl: _Decl) -> Optional[_Region]:
            return _continuation_region(
                levels, at, path, (open_, close), decl, stack, inherited
            )

        def declared(at: _Copy, decl: _Decl) -> Optional[FrozenSet[str]]:
            if decl.kind == "container":
                # Every container :func:`_level_members` asks about has a body.
                assert decl.body is not None
                return _body_names(levels, at, path, decl.body, stack)
            found = copy_of(at, path, decl.match.group(2), decl.match.group(3))
            return _copy_names(levels, found, stack)

        bodies: List[_Body] = []
        for member in _level_members(
            copy,
            level_of(path, open_, close),
            actions_named,
            continued_in(path, open_, close),
            continuation,
            beside,
            copy_rows_named,
            declared,
        ):
            if isinstance(member, _Body):
                bodies.append(member)
            elif isinstance(member, _Region):
                read(
                    member.copy,
                    path,
                    member.open,
                    member.close,
                    stack,
                    member.inherited,
                )
            else:
                expand(member, (copy.path, path), stack)
        bodies.sort(key=lambda b: b.owner.open)
        owners = [body.owner for body in bodies]
        opens = [owner.open for owner in owners]
        for body in bodies:
            owner = body.owner
            source_name = owner.source_name
            if source_name is None:
                raise ValueError("a module copy's body has no source name")
            candidates = _candidates(
                owner,
                _own_spans(owner, owners, opens),
                text.code,
                text.names_text,
                body.formals,
                reserved,
                partial(_resolve_in, copy),
                partial(_resolve_sort_in, copy),
            )
            for name, _at, _end, receiver in candidates:
                references.append(
                    SymbolReference(
                        source_name=source_name,
                        target_name=(
                            name if receiver is not None else _resolve_in(copy, name)
                        ),
                        kind="call",
                        line=copy.line,
                        file_path=copy.path,
                        source_line=owner.source_line,
                        receiver=receiver,
                    )
                )

    for path in sorted(files):
        if not _may_copy(files[path][0], module_tails):
            continue
        for written in _copies_of(
            path, text_of(path), partial(merged_with, path), partial(objects_of, path)
        ):
            expand(written, (path,), frozenset())

    return references
