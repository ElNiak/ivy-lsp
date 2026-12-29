"""The object-like bodies around each token, and the names they give a declaration.

A body is the ``{ ... }`` after an ``object``, ``isolate``, ``class`` or
``extract`` header, which Ivy's parser instantiates under the header's name
(``create_object``), or after a ``module`` header, a template expanded only at an
``instance`` line.

Ivy's parser declares no object for a ``...`` continuation, so the module around
a continuation never defines the inner object's name and the outer instantiation
leaves its members unprefixed: in a file that never defines ``frame`` and
``frame.ack`` plainly, ``object frame = { ... object ack = { ... action handle``
parses as ``ack.handle``. :class:`DeclarationScopes` puts back the enclosing
objects' names from the lexer's bodies, for every reader of Ivy's syntax tree.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from typing import AbstractSet, Any, Dict, List, Optional, Sequence, Set, Tuple

from ivy_lsp.core.parsing.fallback_scanner import _read_dotted_name
from ivy_lsp.core.parsing.token_stream import closing_bracket, tokenize_ivy
from ivy_lsp.core.patterns import MIXER_NAME_RE
from ivy_lsp.infra.utils.name_utils import get_last_component

# Keywords whose ``NAME ... = { ... }`` body the parser instantiates under the
# prefix NAME (its ``create_object``): a name the body declares reads as
# ``NAME.<name>``. A ``module`` body is a template, expanded only at an
# ``instance`` line, so its exports and imports belong to no file's own row.
_PREFIX_SCOPE_TOKENS = frozenset({"OBJECT", "ISOLATE", "CLASS", "EXTRACT"})
# Tokens that may stand between a scope keyword and the ``{`` of its body: the
# name, its parameters, ``of``, ``with`` and ``=``.
_SCOPE_HEADER_TOKENS = frozenset(
    {"PRESYMBOL", "LPAREN", "RPAREN", "COLON", "COMMA", "DOT", "LB", "RB"}
    | {"OF", "WITH", "EQ"}
)
# Keywords followed by the name of the action they declare or watch.
_ACTION_KEYWORDS = frozenset(
    {"ACTION", "METHOD", "BEFORE", "AFTER", "AROUND", "IMPLEMENT"}
)


@dataclass(frozen=True, eq=False)
class Scope:
    """An ``object``-like or ``module`` body around a token.

    Two bodies are two scopes even when they share a name, as a re-opened
    ``object frame`` does: a scope compares and hashes by identity.

    Attributes:
        kind: ``"object"`` for an ``object``, ``isolate``, ``class`` or
            ``extract`` body; ``"module"`` for a ``module`` body.
        name: The name its header gives, dotted as written; ``None`` when the
            header names none.
    """

    kind: str
    name: Optional[str]


def token_scopes(tokens: list) -> List[Tuple[Scope, ...]]:
    """Give each token the object-like and module bodies it is inside.

    A body is the ``{ ... }`` after a scope header: ``object``, ``isolate``,
    ``class`` or ``extract`` and its name, or ``module`` (``module object`` and
    ``module isolate`` included) and its name, with any parameters, ``of``,
    ``with`` and ``=`` before the brace. Any other brace (an action's body, a
    ``struct``) opens no scope. The braces that open and close a body are
    outside it.

    Args:
        tokens: A file's tokens, as ``tokenize_ivy`` gives them.

    Returns:
        One tuple per token, in token order: the scopes around it, outermost
        first. The tokens of one body share its ``Scope`` object.
    """
    result: List[Tuple[Scope, ...]] = []
    # One entry per open brace: the scope it opened, or None for a plain block.
    opened: List[Optional[Scope]] = []
    current: Tuple[Scope, ...] = ()
    # The header being read: its scope's kind and the name after its keyword.
    pending: Optional[Tuple[str, Optional[str]]] = None

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.type == "LCB":
            result.append(current)
            scope = Scope(*pending) if pending is not None else None
            opened.append(scope)
            if scope is not None:
                current = current + (scope,)
            pending = None
            i += 1
            continue
        if tok.type == "RCB":
            pending = None
            if opened and opened.pop() is not None:
                current = current[:-1]
            result.append(current)
            i += 1
            continue
        if tok.type == "MODULE" or tok.type in _PREFIX_SCOPE_TOKENS:
            kind = "module" if tok.type == "MODULE" else "object"
            name, after = _header_name(tokens, i)
            pending = (kind, name)
            result.extend([current] * (after - i))
            i = after
            continue
        if tok.type not in _SCOPE_HEADER_TOKENS:
            pending = None
        result.append(current)
        i += 1

    return result


def _header_name(tokens: list, i: int) -> Tuple[Optional[str], int]:
    """Read the name after the scope keyword at *i*, and the index after the name."""
    start = i + 1
    if (
        tokens[i].type == "MODULE"
        and start < len(tokens)
        and tokens[start].type in ("OBJECT", "ISOLATE")
    ):
        # ``module object NAME`` / ``module isolate NAME``: the category.
        start += 1
    return _read_dotted_name(tokens, start)


def module_parameters(tokens: list, scopes: List[Tuple[Scope, ...]]) -> Set[str]:
    """Name every parameter of the file's modules, by the module and the bodies around.

    Args:
        tokens: A file's tokens.
        scopes: What :func:`token_scopes` gives them.

    Returns:
        The names, such as ``mm.act`` for ``module mm(act)``.
    """
    found: Set[str] = set()
    for i, tok in enumerate(tokens):
        if tok.type != "MODULE":
            continue
        name, opening = _header_name(tokens, i)
        path = enclosing_path(scopes[i])
        if name is None or path is None or opening >= len(tokens):
            continue
        if tokens[opening].type != "LPAREN":
            continue
        end = closing_bracket(tokens, opening) or len(tokens)
        for j in range(opening + 1, end):
            if tokens[j - 1].type in ("LPAREN", "COMMA"):
                found.add(".".join([*path, name, str(tokens[j].value)]))
    return found


def enclosing_path(scopes: Sequence[Scope]) -> Optional[Tuple[str, ...]]:
    """Name every body around a token, a ``module``'s among them, outermost first.

    Args:
        scopes: The scopes :func:`token_scopes` gives one token.

    Returns:
        The names' dotted parts, in order; ``()`` at the top level. ``None``
        inside a body whose header names none.
    """
    parts: List[str] = []
    for scope in scopes:
        if not scope.name:
            return None
        parts.extend(scope.name.split("."))
    return tuple(parts)


def object_path(scopes: Sequence[Scope]) -> Optional[Tuple[str, ...]]:
    """Name the object-like bodies around a token, outermost first.

    Args:
        scopes: The scopes :func:`token_scopes` gives one token.

    Returns:
        The names' dotted parts, in order; ``()`` at the top level. ``None``
        inside a ``module`` body, whose names are a template's, or inside an
        object-like body whose header names none.
    """
    if any(scope.kind == "module" for scope in scopes):
        return None
    return enclosing_path(scopes)


def innermost_declared(
    name: str,
    path: Sequence[str],
    declared: AbstractSet[str],
    parameters: AbstractSet[str],
) -> str:
    """Name a monitor's or an assignment's target by the innermost body declaring it.

    Ivy looks a target up in the body the statement is written in, then in each body
    around it, then at the top level. A module's parameter stands for whatever each
    ``instance`` passes, so a target that is one, or that starts with one, is named by
    the module.

    Args:
        name: The target as written, or as named from the body it is read in.
        path: The bodies around the statement, as :func:`enclosing_path` names them.
        declared: The whole dotted names a target can be.
        parameters: Those it can start with: the modules' parameters, and for an
            assignment every declared name, as what follows is a field or a member.

    Returns:
        The first name found, or *name* when no body declares it.
    """
    first = name.partition(".")[0]
    for depth in range(len(path), -1, -1):
        candidate = ".".join([*path[:depth], name])
        if candidate in declared or ".".join([*path[:depth], first]) in parameters:
            return candidate
    return name


def with_enclosing_objects(name: str, path: Sequence[str]) -> str:
    """Put back the enclosing objects' names a continuation's parse left off.

    The names are put back only when the objects around the declaration end
    with the parsed name's own prefix and are more than it: a name whose prefix
    the parse kept, a single object's member, a bare name and a name of another
    object's are left as they are.

    Args:
        name: The name Ivy's parser gave, dotted.
        path: The objects around its declaration, as :func:`object_path` names
            them.

    Returns:
        *name* with the missing outer objects' names put before it, or *name*.
    """
    parts = name.split(".")
    prefix = tuple(parts[:-1])
    if not prefix or len(path) <= len(prefix):
        return name
    if tuple(path[len(path) - len(prefix) :]) != prefix:
        return name
    return ".".join([*path[: len(path) - len(prefix)], *parts])


class DeclarationScopes:
    """The objects around each action's and module's keyword, read on first use.

    A file with no ``...`` holds no continuation, so every name Ivy's parser
    gives it is whole and the file is never lexed here.
    """

    def __init__(self, source: str, filename: str) -> None:
        """Keep one file's text, to lex when a name first needs it.

        Args:
            source: The file's text.
            filename: Its path, for the lexer's messages.
        """
        self._source = source
        self._filename = filename
        self._by_leaf: Optional[
            Dict[str, Tuple[List[int], List[Optional[Tuple[str, ...]]]]]
        ] = None

    def qualified(self, name: str, line: int) -> str:
        """Give *name* the enclosing objects' names its parse left off.

        Args:
            name: An action's or a module's name as Ivy's parser gives it: a
                declaration's, a monitor's target, or the action Ivy makes of a
                monitor's body (``ack.handle[before3]``).
            line: A 1-based line at or below the keyword that declares or
                watches it.

        Returns:
            The qualified name, or *name* when nothing was left off.
        """
        if "..." not in self._source or "." not in name:
            return name
        mixer = MIXER_NAME_RE.match(name)
        leaf = get_last_component(mixer.group(1) if mixer else name)
        path = self._path_at(leaf, line)
        if path is None:
            return name
        return with_enclosing_objects(name, path)

    def qualified_declaration(self, name: str, decl: Any) -> str:
        """Give the name of one of Ivy's declarations the objects' names left off.

        The keyword is looked for at or above the declaration's own line, else
        its definition's. A declaration with neither, or one an ``instance``
        expanded (its location names the module's body), keeps its name.

        Args:
            name: The name the declaration defines, or the target its monitor
                watches.
            decl: The declaration in Ivy's syntax tree.

        Returns:
            The qualified name, or *name*.
        """
        line = _declaration_start(decl)
        return name if line is None else self.qualified(name, line)

    def _path_at(self, leaf: str, line: int) -> Optional[Tuple[str, ...]]:
        if self._by_leaf is None:
            self._by_leaf = self._read()
        lines, paths = self._by_leaf.get(leaf, ([], []))
        i = bisect_right(lines, line)
        return paths[i - 1] if i else None

    def _read(self) -> Dict[str, Tuple[List[int], List[Optional[Tuple[str, ...]]]]]:
        tokens = tokenize_ivy(self._source, self._filename).tokens
        scopes = token_scopes(tokens)
        by_leaf: Dict[str, Tuple[List[int], List[Optional[Tuple[str, ...]]]]] = {}
        for i, tok in enumerate(tokens):
            if tok.type == "MODULE":
                name, _ = _header_name(tokens, i)
            elif tok.type in _ACTION_KEYWORDS:
                name, _ = _read_dotted_name(tokens, i + 1)
            else:
                continue
            if name is None:
                continue
            lines, paths = by_leaf.setdefault(get_last_component(name), ([], []))
            lines.append(tok.lineno)
            paths.append(object_path(scopes[i]))
        return by_leaf


def _declaration_start(decl: Any) -> Optional[int]:
    """The 1-based line of an Ivy declaration, or None.

    The declaration's own line, else its definition's, else the first line
    inside it (Ivy gives the action it makes of a monitor's body no line of its
    own; its statements have theirs). A location naming a module's body, an
    ``instance`` expansion's, gives none.
    """
    lineno = getattr(decl, "lineno", None)
    if lineno is None:
        defines = decl.defines() if hasattr(decl, "defines") else []
        if defines and isinstance(defines[0], tuple) and len(defines[0]) >= 2:
            lineno = defines[0][1]
    if lineno is None:
        return _first_line_inside(decl)
    return _own_line(lineno)


def _own_line(lineno: Any) -> Optional[int]:
    if getattr(lineno, "reference", None) is not None:
        return None
    line = getattr(lineno, "line", None)
    return line if isinstance(line, int) and line > 0 else None


def _first_line_inside(node: Any, depth: int = 8) -> Optional[int]:
    """The first located line among *node*'s arguments, breadth first."""
    level = list(getattr(node, "args", None) or ())
    for _ in range(depth):
        following = []
        for child in level:
            lineno = getattr(child, "lineno", None)
            if lineno is not None:
                return _own_line(lineno)
            following.extend(getattr(child, "args", None) or ())
        if not following:
            return None
        level = following
    return None
