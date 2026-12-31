"""The rows of the member a method call at the cursor names, for hover and definition.

A call written ``v.m(…)`` through a value ``v`` names the member ``m`` of ``v``'s
sort, as Ivy's compiler finds it; written ``(v).m(…)``, it is the same call.
Navigation finds it with the ``CALLS`` edges' own two steps: the stored build's scan
reads the call at the cursor, the text its name is written as and how ``v``'s sort
is known (:func:`~ivy_lsp.core.parsing.reference_extraction.method_call_written_at`),
and the one resolver names the member
(:func:`~ivy_lsp.core.semantic.method_calls.method_members`). The resolver reads the
indexer's rows here, where ``wire_calls`` reads the model's nodes: a name's holders
are its rows of exactly that qualified name, the cursor's file's own, else those in
the file scope, each read with the stored build's converter's own keyword table and
detail reader (``symbol_to_model``). Each row's own name is read whole, as the stored
build reads it, so a member declared where a file continues another file's object is
a row of its qualified name (:meth:`_FileScopeRows._rows_read_whole`). Any
member answers, a function too; on a sort with variants, the sort's own member alone.

A receiver written through struct fields (``p.payload.value(i)``) is walked as the
edges walk it, one step per field (engine-landing 414). The cursor on a field of the
chain, or on the state variable it starts from, answers that part's row, the name
read up to it; on the call's member or on its receiver, the call's member. A member
of a sort Ivy instantiates from the library (``tp.items.append``, ``items :
vector[t]``) is no edge's, yet navigation answers it by its full name
(``vector[t].append``): the protocol's own row of it in the file scope, else the
library's declaration of it
(:class:`~ivy_lsp.lsp.navigation.library_lookup.LibraryLookup`), read whole.

A lexer scan gives an instance its own row and none of its module's members, and a
struct's fields no row. So where the walk knows the sort it has reached and no member
row holds the next name, a field of the chain or the call's member
(:func:`~ivy_lsp.core.semantic.method_calls.missing_member`), a file that declares
that sort is parsed on demand, the request waiting for it, and the walk is taken
again. That parse is for this walk alone (``parse_for_navigation``): its rows are
kept apart from the index, which goes on holding the file's lexer scan, so no other
reader of the index (the requirement graph, the coverage hints, the workspace
search, a lookup by a word) reads them, and the walk reads them in the place of the
file's own rows in the index. A sort several files of the file scope declare (an
object one file declares and others continue, an instance two files make) has them
asked for in the order their rows of the sort's name rank, each once in a request,
until a member row holds the name or none is left; a sort with no row of its own
(``tdata.t``) is read through the nearest enclosing name that has one (``tdata``).
When no row of any kind in the file scope holds the name even then, as the sort's
own or beside the sort, the sort's own rows answer, and hover says that no
declaration of the member was found. A file that does not parse, a module its file
reaches only through an includer and a member that does not exist all end there.

Where nothing is resolved (an object's member, a step of a chain that is no field, a
receiver of unknown sort) nothing answers here, and the word's own lookup answers as
before. So does a call with no receiver whose name a member row holds as written, of
any member kind: the edges, as Ivy, take that name before a state variable's sort
(``wire_calls``), and the word's own lookup answers it. Where such a row is one
parsed for the walk alone, which that lookup cannot give, the rows answer here.

A call written in a module's body answers nothing here either, a stated limitation
(D33): ``method_call_written_at`` reads no module body, as the stored edges resolve
such a call once per copy, each copy giving the receiver its own sort, so one cursor
there may stand for several answers. Hover and definition rank by the word's own rows
there, as before 412, while the edges hold each copy's member.
"""

from __future__ import annotations

import re
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from lsprotocol import types as lsp

from ivy_lsp.core.indexer.workspace_indexer import SymbolLocation
from ivy_lsp.core.parsing.reference_extraction import method_call_written_at
from ivy_lsp.core.parsing.symbol_to_model import KEYWORD_KINDS, parser_shape_parts
from ivy_lsp.core.parsing.symbols import iter_qualified_rows
from ivy_lsp.core.semantic.method_calls import (
    FIELD_KINDS,
    MEMBER_KINDS,
    MissingMember,
    Receiver,
    agreed_sort,
    as_sort,
    chain_sort,
    field_step_sort,
    method_members,
    missing_member,
    single_return_sort,
)
from ivy_lsp.infra.utils.position_utils import word_span_at_position
from ivy_lsp.infra.utils.scope_ranking import FileScope, rank_label_rows

if TYPE_CHECKING:
    from ivy_lsp.lsp.navigation.library_lookup import LibraryLookup

# The tier label every row's detail is read at: Ivy's parser's shape, a deep-parsed
# row's. No row records the reading that made it (an ``IvySymbol`` has no tier, and
# the persistent cache reloads a deep parse's rows with no parse result), so a
# lexer-scan row is read in that shape too.
_ROW_TIER = "tier1"

# What follows a bracketed first part of a dotted name: the brackets that close it,
# then at once a dot and the first letter of the name Ivy's parser joins it with.
_CLOSE_THEN_DOT_RE = re.compile(r"(?:\s*\))+\.[A-Za-z_]")


class MemberRows(NamedTuple):
    """The rows a method call at the cursor answers.

    Attributes:
        rows: The rows, best first, each with ``symbol``, ``filepath`` and
            ``range``; empty when nothing answers here.
        library: Whether they are library declarations, as a member of a sort Ivy
            instantiates from the library is.
        missing: The name no declaration was found for, when the rows are those
            of the sort that was asked for it; None otherwise.
    """

    rows: List[Any]
    library: bool = False
    missing: Optional[str] = None


def _member_kind(row: Any) -> Optional[str]:
    """The member kind a row's keyword gives (``MEMBER_KINDS``), or None.

    The kind is the one the stored build's converter gives the keyword
    (``KEYWORD_KINDS``); a keyword it makes no node of is its own kind, so a
    ``destructor``, a ``constructor`` or a struct ``field`` row is a member.

    Args:
        row: A row as the indexer's lookup gives it, with ``symbol``.

    Returns:
        The kind, or None for a row that declares no member, one whose reading
        recorded no keyword included.
    """
    keyword = row.symbol.decl_keyword
    kind = KEYWORD_KINDS.get(keyword, keyword)
    return kind if kind in MEMBER_KINDS else None


def _node_fields(row: Any, kind: str) -> Tuple[int, Optional[str]]:
    """The arity and the sort the stored build's converter gives a member row's node.

    The converter's own reader reads the detail (``parser_shape_parts``), and its
    parts go to the node's fields as the converter assigns them. A struct field's
    or a destructor's row makes no node, and the stored build's field table reads
    its detail the same way (``fields_from_rows``).

    Args:
        row: A member row.
        kind: Its member kind: an action, a function, an individual, a struct
            field or a destructor.

    Returns:
        The node's ``arity``, and its ``return_sort`` for an action (the return
        list) or a function (the range sort), or its ``sort_name`` for an
        individual; for a struct field or a destructor, its sort.
    """
    parts = parser_shape_parts(kind, row.symbol.detail, _ROW_TIER)
    return len(parts.params), parts.returns if kind == "action" else parts.sort


class _FileScopeRows:
    """The indexer's rows as a method call written in one file reaches them.

    A :class:`~ivy_lsp.core.semantic.method_calls.MethodLookup` over rows, read as
    the model-backed one in ``wire_calls`` reads nodes: a name's holders are its
    member rows (:func:`_member_kind`) of exactly that qualified name, the cursor's
    file's own, else those in the file scope. A file parsed for the walk alone
    (``parse_for_navigation``) is read by that parse's rows, never by the rows
    the index holds for it.
    """

    def __init__(self, indexer: Any, scope: FileScope) -> None:
        """Read *indexer*'s rows from the file of *scope*, in *scope*."""
        self._rows_named = indexer.lookup_symbol
        self._file_rows = indexer.get_symbols
        self._kept_rows = getattr(indexer, "navigation_rows", None)
        self._file_scope = scope
        self._holders_of: Dict[str, List[Any]] = {}
        self._whole: Optional[Dict[str, List[Any]]] = None
        self._kept_files: Set[str] = set()

    def holders(self, name: str) -> List[Any]:
        """The member rows of *name* a call in the scope's file reaches.

        Args:
            name: A qualified name.

        Returns:
            The file's own rows of *name*, or, when it has none, those in the file
            scope.
        """
        found = self._holders_of.get(name)
        if found is None:
            scope = self._file_scope
            rows = [row for row in self._named(name) if _member_kind(row)]
            own = [
                row for row in rows if scope.normalize(row.filepath) == scope.current
            ]
            found = own or [row for row in rows if scope.contains(row.filepath)]
            self._holders_of[name] = found
        return found

    def _named(self, name: str) -> List[Any]:
        """The rows whose qualified name is *name*, each row's own name read whole.

        The rows the indexer's lookup gives, less those of a file of the file
        scope parsed for the walk alone, and the rows that lookup does not give
        (:meth:`_rows_read_whole`), the latter of the file scope's files only. A
        plain name's top-level rows alone: the indexer's lookup of one falls back
        to the nested rows of that last part (``o.m`` for ``m``) when no
        top-level row has it; those are no row of *name*.
        """
        whole = self._rows_read_whole()
        rows = list(self._rows_named(name) or [])
        if self._kept_files:
            # The index holds such a file's lexer scan: its rows there give way,
            # by file, to the parse's rows.
            normalize = self._file_scope.normalize
            rows = [
                row for row in rows if normalize(row.filepath) not in self._kept_files
            ]
        if "." not in name:
            rows = [row for row in rows if row.symbol in self._file_rows(row.filepath)]
        return rows + whole.get(name, [])

    def kept(self, rows: List[Any]) -> bool:
        """Whether one of *rows* is of a file parsed for the walk alone."""
        self._rows_read_whole()
        normalize = self._file_scope.normalize
        return any(normalize(row.filepath) in self._kept_files for row in rows)

    def named(self, name: str) -> List[Any]:
        """The rows of *name* in the file scope, of any kind.

        Args:
            name: A qualified name.

        Returns:
            Every row whose qualified name is *name* and whose file lies in the
            file scope: a sort's own rows, a member's rows, and a row that holds
            a member's name while declaring no member (an object, an instance, a
            type).
        """
        scope = self._file_scope
        return [row for row in self._named(name) if scope.contains(row.filepath)]

    def _rows_read_whole(self) -> Dict[str, List[Any]]:
        """The file scope's rows the indexer's lookup does not give, by qualified name.

        Two kinds, each row's own name read whole, as the stored build reads it
        (``iter_qualified_rows``):

        - Every row of a file parsed for the walk alone
          (``parse_for_navigation``). The index holds that file's lexer scan; the
          parse's rows are kept apart from it and stand here in their place.
        - Of any other file, the rows at or under a top-level row whose own name
          is dotted. Ivy's parser names a declaration whose enclosing object
          another file declares by its whole dotted name: an object continued in
          a second file (``object packet = { ... object quic_packet = {…} }``)
          gives that file a top-level row ``packet.quic_packet``, with its fields
          and actions nested under it. The indexer's lookup of a qualified name
          walks from the top-level rows named by the name's first part, so it
          reaches neither such a row nor any row under it.

        Returns:
            Those rows by qualified name, each located as the indexer's lookup
            locates a row; none of a file outside the file scope.
        """
        if self._whole is None:
            scope = self._file_scope
            found: Dict[str, List[Any]] = {}
            for path in sorted({scope.current, *scope.scope_files}):
                tops = self._kept_rows(path) if self._kept_rows else None
                if tops is not None:
                    self._kept_files.add(scope.normalize(path))
                else:
                    tops = [top for top in self._file_rows(path) if "." in top.name]
                for qualified, symbol in iter_qualified_rows(tops):
                    found.setdefault(qualified, []).append(
                        SymbolLocation(symbol=symbol, filepath=path, range=symbol.range)
                    )
            self._whole = found
        return self._whole

    def declared(self, name: str) -> bool:
        """Whether a member row holds *name* (``MEMBER_KINDS``)."""
        return bool(self.holders(name))

    def state_sort(self, name: str) -> Optional[str]:
        """The sort of the individual or 0-ary function *name*, if its rows agree."""
        sorts = []
        for row in self.holders(name):
            kind = _member_kind(row)
            if kind == "individual":
                sorts.append(as_sort(_node_fields(row, kind)[1]))
            elif kind == "function":
                arity, sort = _node_fields(row, kind)
                if arity == 0:
                    sorts.append(single_return_sort(sort))
        return agreed_sort(sorts)

    def return_sort(self, name: str) -> Optional[str]:
        """The one return sort of action or function *name*, if its rows agree."""
        sorts = []
        for row in self.holders(name):
            kind = _member_kind(row)
            if kind in ("action", "function"):
                sorts.append(single_return_sort(_node_fields(row, kind)[1]))
        return agreed_sort(sorts)

    def variants(self, sort: str) -> Sequence[str]:
        """No variants: navigation shows a sort's own member alone.

        The rows' variant table (``variants_from_rows``) is not read here (412's P2),
        so the sort's own member alone is asked for twice: here, and by the
        resolver's call with ``variants=False``.
        """
        return ()

    def field_sort(self, name: str) -> Optional[str]:
        """The sort a field chain steps to through *name*, if its rows agree.

        The struct field and destructor rows of *name* (``FIELD_KINDS``) in reach,
        each read as the stored build's field table reads it
        (``fields_from_rows``): the converter's detail reader, then
        :func:`~ivy_lsp.core.semantic.method_calls.field_step_sort`. It applies "the
        file's own, else the scope's" over all of the name's member rows before
        keeping the field kinds, while the model applies it to the field table
        alone; the two differ only for a name that is a field in one file and
        another member in another, which Ivy is expected to reject.
        """
        sorts = []
        for row in self.holders(name):
            kind = _member_kind(row)
            if kind is not None and kind in FIELD_KINDS:
                arity, sort = _node_fields(row, kind)
                sorts.append(field_step_sort(kind, arity, sort))
        return agreed_sort(sorts)


def _through_cursor(name: str, text: str, character: int) -> str:
    """The name a call asks for at the cursor: up to the written part under it.

    The scan reads the whole call wherever the cursor is in it
    (``p.payload.value``). The cursor on a written part after the first and before
    the call's member (a field of the chain, ``payload``; a state variable's last
    written part, ``p`` of ``st.p.m``; a middle part of its object path) asks for
    the name up to and including that part: the parts written after it are dropped
    from the end, as a call with no receiver is named as Ivy resolves it, which may
    hold more leading parts than the text. The cursor on the first written part (a
    receiver; ``st`` of ``st.p.m``; ``p`` of ``p.m`` written unqualified inside
    ``st``) or on the call's member asks for the whole call, as 412's navigation
    answers its member there; a cursor on a dot is on the part before it.

    Args:
        name: The call's name, as the scan gives it.
        text: The name's own text, as the scan reads it
            (``method_call_written_at``), a bracketed first part's closing
            brackets and any line break between its parts included.
        character: The cursor's offset in it.

    Returns:
        The name to resolve.
    """
    before = text[:character].count(".")
    after = text[character:].count(".")
    if before == 0 or after == 0:
        return name
    return name.rsplit(".", after)[0]


def _in_a_bracketed_name(line: str, word: Tuple[int, int]) -> bool:
    """Whether a word with no dot may be a part of a name with a bracketed first part.

    In ``(s).next`` the word ``s`` is followed by the brackets' close and a dot,
    and the word ``next`` follows that close and dot. The scan decides what the
    name is; this only keeps a plain word from paying for a scan.

    Args:
        line: The cursor's line.
        word: The columns of the word at the cursor (``word_span_at_position``).

    Returns:
        True when a closing bracket and a dot stand right before the word, or
        closing brackets, a dot and a name's first letter right after it.
    """
    start, end = word
    return (
        line.startswith(").", max(start - 2, 0), start)
        or _CLOSE_THEN_DOT_RE.match(line, end) is not None
    )


def _instantiated_member(
    name: str, receiver: Optional[Receiver], lookup: _FileScopeRows
) -> Optional[str]:
    """The full name of a call's member when the walk ends on a sort no dotted name.

    Such a sort (``vector[t]``) is one Ivy instantiates from the library, and the
    member is named as Ivy names it there (``vector[t].append``); the edges reach
    none.

    Args:
        name: The call's name.
        receiver: How its receiver's sort is known, or None.
        lookup: The rows, from the cursor's file.

    Returns:
        The member's full name, or None when the walk ends on a dotted name or on
        none.
    """
    sort = (chain_sort(name, receiver, lookup) or "").strip()
    if not sort or as_sort(sort) is not None:
        return None
    return f"{sort}.{name.rpartition('.')[2]}"


def _sort_rows(lookup: _FileScopeRows, sort: str) -> List[Any]:
    """The rows that declare *sort*, or those of its nearest enclosing name with any.

    A lexer scan gives the type an instance's module declares no row
    (``tdata.t``), so the name is shortened from its end until a row in the file
    scope holds it (``tdata``).

    Args:
        lookup: The rows, from the cursor's file.
        sort: A sort's qualified name.

    Returns:
        The rows, of any kind; empty when neither the sort nor a name enclosing it
        has a row in the file scope.
    """
    name = sort
    while name:
        rows = lookup.named(name)
        if rows:
            return rows
        name = name.rpartition(".")[0]
    return []


def _sorts_own_rows(lookup: _FileScopeRows, stop: MissingMember) -> List[Any]:
    """The rows that answer where no row declares the name a sort was asked for.

    They are the sort's own (:func:`_sort_rows`), and they answer only when no row
    of any kind in the file scope holds the name, as the sort's own or beside the
    sort. A row that holds it while declaring no member (an object ``S.m``) leaves
    the answer to the word's own lookup.

    Args:
        lookup: The rows, from the cursor's file, as they stand after the
            request's on-demand parses, if any.
        stop: Where the walk stopped.

    Returns:
        The sort's rows; empty when a row holds the name, or the sort has none.
    """
    if _rows_holding(lookup, stop):
        return []
    return _sort_rows(lookup, stop.sort)


def _rows_holding(lookup: _FileScopeRows, stop: MissingMember) -> List[Any]:
    """The rows, of any kind, that hold the name a walk stopped on.

    Args:
        lookup: The rows, from the cursor's file.
        stop: Where the walk stopped.

    Returns:
        The file scope's rows of the name as the sort's own (``S.n``) and beside
        the sort (``parent(S).n``), each row's own name read whole.
    """
    parent = stop.sort.rpartition(".")[0]
    beside = f"{parent}.{stop.name}" if parent else stop.name
    return lookup.named(f"{stop.sort}.{stop.name}") + lookup.named(beside)


def _members_reading_sorts(
    indexer: Any,
    scope: FileScope,
    name: str,
    receiver: Optional[Receiver],
    rank: Callable[[List[Any]], List[Any]],
    lookup: _FileScopeRows,
) -> Tuple[List[str], _FileScopeRows, Optional[MissingMember]]:
    """The members a call names, each sort's file parsed on demand where a row lacks.

    The resolver walks the rows. Where it stops on a sort that declares no row of
    the next name, a file that declares the sort is asked for, parsed for this
    walk alone (``parse_for_navigation``), the rows are read afresh, and the walk
    is taken again. The rows are read afresh whatever the parse answers: another
    request may have parsed the file while this one waited for it. A sort several
    files of the scope declare (an object one file declares and others continue)
    has its files asked for best-ranked first, each once in a request, until a
    member row holds the name or none is left, so the walk ends.

    Args:
        indexer: The workspace indexer; one without a parse for navigation reads
            its rows as they are.
        scope: The request's file scope.
        name: The call's name, up to the written part under the cursor.
        receiver: How its receiver's sort is known, or None.
        rank: Ranks rows as a word's rows are ranked for this request.
        lookup: The rows as they stand, from the cursor's file.

    Returns:
        The members' qualified names, the rows they were read from, and where the
        walk still stops when it names none.
    """
    parse = getattr(indexer, "parse_for_navigation", None)
    asked: Set[str] = set()
    while True:
        names = method_members(name, receiver, lookup, variants=False)
        stop = None if names else missing_member(name, receiver, lookup)
        if stop is None or parse is None:
            return names, lookup, stop
        declaring = [
            row.filepath
            for row in rank(_sort_rows(lookup, stop.sort))
            if scope.normalize(row.filepath) not in asked
        ]
        if not declaring:
            return names, lookup, stop
        asked.add(scope.normalize(declaring[0]))
        parse(declaring[0])
        lookup = _FileScopeRows(indexer, scope)


def method_call_rows(
    indexer: Any,
    filepath: str,
    position: lsp.Position,
    source_lines: List[str],
    scope: FileScope,
    library: Optional["LibraryLookup"] = None,
) -> MemberRows:
    """The rows of the member a method call at the cursor names, best first.

    The cursor on the member or on the receiver (``s.append``, either part)
    answers the member; on a field of the receiver's chain, that field. A call with
    no receiver through a state variable written with its object path (``st.p.m``)
    answers the variable at its last written part (``p``) and the member at its
    first (``st``); a part in between (``b`` of ``a.b.p.m``) answers nothing here,
    so the word's rows answer; written unqualified (``p.m`` inside ``st``), its one
    part answers the member (:func:`_through_cursor`). The call is read at the
    cursor's word, a dotted word or a part of a name whose first part stands in
    brackets (``(s).append``, which the scan reads as ``s.append``), and the part
    under the cursor is counted in the scan's own span of the name. Its member is
    resolved without variants. A call with no receiver whose name a member row
    holds as written answers nothing here, as the edges take that name before a
    state variable's sort (its rows answer here where one is of a file parsed for
    the walk alone, which the word's lookup cannot give); a prefix of such a call
    held as written (the state variable ``st.p`` of ``st.p.b.m``, the cursor on
    ``p``) answers its own rows. A member of a sort Ivy instantiates from the
    library answers the protocol's own row of its full name, else the library's
    declaration of it.

    Where the walk knows the sort it has reached and no member row holds the next
    name, the files that declare the sort are parsed on demand for this walk
    alone, one after another until a member row holds the name, and the walk is
    taken again after each (:func:`_members_reading_sorts`). When no row of any
    kind in the file scope holds the name even then, the sort's own rows answer,
    with the name in ``missing`` (:func:`_sorts_own_rows`).

    Args:
        indexer: The workspace indexer, after the cursor's file's deep parse; one
            without ``get_symbols`` answers nothing.
        filepath: The cursor's file.
        position: The cursor (0-based line and character).
        source_lines: The file's text split on its newlines.
        scope: The request's file scope.
        library: The library declarations; None reads none.

    Returns:
        The member's rows, ranked as a word's rows are; or the library's
        declarations of it, one per ``file:line``; or the rows of the sort that
        declares no such name, with ``missing`` set. No rows when the cursor is on
        no method call, when the walk names no member and stops on no sort (a
        receiver of unknown sort, a step that is no field), when a row that
        declares no member holds the name, or when a library member has no row in
        the file scope nor in the library.
    """
    # A method call is written as a dotted name, or as a name whose first part
    # stands in brackets (``(s).next``), where no one word holds a dot; a word
    # found at the cursor also puts its column inside the line, which the scan
    # does not check.
    word = word_span_at_position(source_lines, position)
    line = source_lines[position.line] if word is not None else ""
    if word is None or not (
        "." in line[word[0] : word[1]] or _in_a_bracketed_name(line, word)
    ):
        return MemberRows([])
    if not hasattr(indexer, "get_symbols"):
        return MemberRows([])
    written = method_call_written_at(
        "\n".join(source_lines),
        filepath,
        indexer.get_symbols(filepath),
        position.line,
        position.character,
    )
    if written is None:
        return MemberRows([])
    # The name's own text as the scan reads it, never the word's: a bracket splits
    # a joined name into several words (``(p).payload.append``), and its close may
    # stand on the next line.
    reference, text, offset = written
    name = _through_cursor(reference.target_name, text, offset)

    def rank(rows: List[Any]) -> List[Any]:
        return rank_label_rows(
            rows,
            filepath,
            scope.scope_files,
            resolver=scope.resolver,
            cursor=(filepath, position.line),
            scope=scope,
        )

    def held_as_written(rows: _FileScopeRows) -> Optional[MemberRows]:
        # The exact name first, as the edges take it. For the whole call, today's
        # lookup by the word answers; for a prefix of it (``st.p`` in ``st.p.b.m``),
        # the word is the whole call, so the prefix's own rows answer. A row of a
        # file parsed for the walk alone is none the word's lookup can give, so
        # the whole call's rows answer too where one of them is such a row.
        held = rows.holders(name) if reference.receiver is None else []
        if held and name == reference.target_name and not rows.kept(held):
            return MemberRows([])
        return MemberRows(rank(held)) if held else None

    scanned = _FileScopeRows(indexer, scope)
    answer = held_as_written(scanned)
    if answer is not None:
        return answer
    names, lookup, stop = _members_reading_sorts(
        indexer, scope, name, reference.receiver, rank, scanned
    )
    if lookup is not scanned:
        # A file was asked for: a member row may hold the exact name since.
        answer = held_as_written(lookup)
        if answer is not None:
            return answer
    instantiated = None
    if not names:
        instantiated = _instantiated_member(name, reference.receiver, lookup)
        names = [instantiated] if instantiated else []
    rows = [row for each in names for row in lookup.holders(each)]
    if rows:
        return MemberRows(rank(rows))
    if instantiated is not None:
        if library is None:
            return MemberRows([])
        return MemberRows(
            library.find(instantiated, filepath, suffixes=False), library=True
        )
    if stop is None:
        return MemberRows([])
    # No member and no library declaration of one, and the walk stopped on a sort
    # that declares no row of the name: the sort's own rows answer.
    own = _sorts_own_rows(lookup, stop)
    return MemberRows(rank(own), missing=stop.name) if own else MemberRows([])
