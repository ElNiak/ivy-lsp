"""AST-based detector for silent broad ``except`` handlers.

Ticket 16 ruling 1 (map #14): whenever a task touches a file, every *silent*
broad ``except`` in that file must become a WARNING-or-above log call or a
re-raise.

Definitions (verbatim from the ruling):

- **broad** = a bare ``except:``, ``except Exception``, or
  ``except BaseException``, alone or within a tuple of caught types.
- **silent** = the handler body neither logs at WARNING level or above nor
  raises: a ``pass``, a bare ``continue``/``return``, or a silent fallback
  all count as silent.
- **DEBUG-only handlers are not "silent" for this rule and stay** — a
  handler that logs at DEBUG level (and does nothing else) is deliberately
  exempted, even though it does not meet the "logs at WARNING+" bar on its
  own.

``tests/test_silent_handlers.py`` holds every engine source file to this check,
through ``broad_handler_sites_in_source``. That function names each broad handler
by its enclosing function and by its place among that function's broad handlers,
so a set of named handlers survives an edit that only moves lines. The same test
module holds every test file to a weaker check, through
``broad_handlers_that_do_nothing_in_source``, and both to
``broad_suppressions_in_source``.
"""

from __future__ import annotations

import ast
from typing import Collection, Dict, List, NamedTuple, Tuple

_BROAD_NAMES = {"Exception", "BaseException"}
_WARNING_PLUS_METHODS = {"warning", "error", "exception", "critical"}
_LOGGING_LEVEL_NAMES_WARNING_PLUS = {"WARNING", "ERROR", "CRITICAL", "FATAL"}
_DEBUG_LEVEL_VALUE = 10  # logging.DEBUG


def _handler_type_names(handler: ast.ExceptHandler) -> List[str]:
    """Return the dotted/simple names of every type an ``except`` clause catches."""
    if handler.type is None:
        return []
    nodes = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
    names = []
    for node in nodes:
        if isinstance(node, ast.Name):
            names.append(node.id)
        elif isinstance(node, ast.Attribute):
            names.append(node.attr)
    return names


def _is_broad_handler(handler: ast.ExceptHandler) -> bool:
    """Return True for a bare ``except:`` or one catching Exception/BaseException."""
    if handler.type is None:
        return True
    return any(name in _BROAD_NAMES for name in _handler_type_names(handler))


def _log_call_level(call: ast.Call) -> str | None:
    """Return "warning_plus", "debug", or None for a logging-shaped call.

    Only these two levels are meaningful to the silent-handler check: a
    WARNING+ log makes a handler not-silent outright, and DEBUG is the one
    level the ruling exempts even when nothing else saves the handler.
    Every other level -- INFO chief among them -- must behave exactly like
    "no log at all": recognized here as neither, so it does not by itself
    save a handler from being flagged silent. A dynamic (non-literal,
    non-``logging.LEVEL``-attribute) level this check cannot resolve is
    likewise treated as not logging at all.
    """
    func = call.func
    if not isinstance(func, ast.Attribute):
        return None
    if func.attr in _WARNING_PLUS_METHODS:
        return "warning_plus"
    if func.attr == "debug":
        return "debug"
    if func.attr == "log" and call.args:
        first = call.args[0]
        if isinstance(first, ast.Attribute):
            if first.attr in _LOGGING_LEVEL_NAMES_WARNING_PLUS:
                return "warning_plus"
            if first.attr == "DEBUG":
                return "debug"
        elif isinstance(first, ast.Constant) and isinstance(first.value, int):
            if first.value >= 30:
                return "warning_plus"
            if first.value == _DEBUG_LEVEL_VALUE:
                return "debug"
    return None


def _first_string_arg(call: ast.Call) -> List[str]:
    """Return the call's first positional argument when it is a string literal.

    For ``.log(level, msg, ...)`` the message is the second positional argument.
    """
    index = 1 if call.func.attr == "log" else 0  # type: ignore[union-attr]
    if len(call.args) > index:
        node = call.args[index]
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return [node.value]
    return []


class _HandlerBodyVisitor(ast.NodeVisitor):
    """Walks a handler body for logging calls and raises.

    It does not descend into nested function/class definitions: their bodies
    are not part of *this* handler's control flow.
    """

    def __init__(self) -> None:
        self.logs_warning_plus = False
        self.logs_debug = False
        self.debug_messages: List[str] = []
        self.raises = False

    def visit_Call(self, node: ast.Call) -> None:
        level = _log_call_level(node)
        if level == "warning_plus":
            self.logs_warning_plus = True
        elif level == "debug":
            self.logs_debug = True
            self.debug_messages.extend(_first_string_arg(node))
        self.generic_visit(node)

    def visit_Raise(self, node: ast.Raise) -> None:
        self.raises = True
        self.generic_visit(node)

    def visit_FunctionDef(
        self, node: ast.FunctionDef
    ) -> None:  # pragma: no cover - defensive
        pass

    def visit_AsyncFunctionDef(
        self, node: ast.AsyncFunctionDef
    ) -> None:  # pragma: no cover
        pass

    def visit_ClassDef(
        self, node: ast.ClassDef
    ) -> None:  # pragma: no cover - defensive
        pass


def _handler_reason_if_silent(
    handler: ast.ExceptHandler,
    strict_debug: bool = False,
    exempt_debug_messages: Collection[str] = (),
) -> str | None:
    """Return a reason string if *handler* is silent, else None.

    Args:
        handler: The ``except`` clause to classify.
        strict_debug: When True, a DEBUG-only handler counts as silent unless
            one of its DEBUG calls logs an exempt message.
        exempt_debug_messages: First string arguments that exempt a DEBUG-only
            handler under *strict_debug*.
    """
    visitor = _HandlerBodyVisitor()
    for stmt in handler.body:
        visitor.visit(stmt)
    if visitor.raises or visitor.logs_warning_plus:
        return None
    if visitor.logs_debug:
        if not strict_debug:
            return None  # DEBUG-only handler — exempted by the ruling.
        if any(m in exempt_debug_messages for m in visitor.debug_messages):
            return None
    type_desc = (
        "bare except"
        if handler.type is None
        else "/".join(_handler_type_names(handler))
    )
    return f"silent broad handler ({type_desc}): neither logs WARNING+ nor raises"


def find_silent_broad_handlers_in_source(
    source: str,
    filename: str = "<string>",
    *,
    strict_debug: bool = False,
    exempt_debug_messages: Collection[str] = (),
) -> List[Tuple[int, str]]:
    """Find silent broad ``except`` handlers in a source text.

    Args:
        source: Python source text to scan.
        filename: Name attached to AST parse errors, for diagnostics only.
        strict_debug: Opt-in. When True, a DEBUG-only broad handler is also
            reported, except those exempted below.
        exempt_debug_messages: Under *strict_debug*, handlers one of whose
            DEBUG calls has a first string argument equal to one of these
            messages are not reported.

    Returns:
        A list of ``(lineno, reason)`` pairs, one per silent broad handler
        found, empty when the text has none.
    """
    tree = ast.parse(source, filename=filename)
    findings: List[Tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and _is_broad_handler(node):
            reason = _handler_reason_if_silent(
                node, strict_debug, exempt_debug_messages
            )
            if reason is not None:
                findings.append((node.lineno, reason))
    return findings


def broad_handlers_that_do_nothing_in_source(
    source: str, filename: str = "<string>"
) -> List[int]:
    """Find the broad ``except`` handlers whose whole body does nothing.

    The body holds only ``pass``, ``continue``, ``break``, a ``return`` with no value,
    ``...`` or a string. Such a handler hands the exception to nobody: no name is bound
    to it, nothing is counted, returned or logged.

    Args:
        source: Python source text to scan.
        filename: Name attached to AST parse errors, for diagnostics only.

    Returns:
        The line of each one, in no promised order.
    """
    return [
        node.lineno
        for node in ast.walk(ast.parse(source, filename=filename))
        if isinstance(node, ast.ExceptHandler)
        and _is_broad_handler(node)
        and all(map(_does_nothing, node.body))
    ]


def _does_nothing(stmt: ast.stmt) -> bool:
    if isinstance(stmt, ast.Return):
        return stmt.value is None
    if isinstance(stmt, ast.Expr):
        return isinstance(stmt.value, ast.Constant)
    return isinstance(stmt, (ast.Pass, ast.Continue, ast.Break))


def broad_suppressions_in_source(source: str, filename: str = "<string>") -> List[int]:
    """Find the calls of ``suppress`` that swallow every exception.

    ``contextlib.suppress(Exception)`` hides an error as an empty broad handler does.
    A call is known by the name ``suppress``, bare or behind a dot.

    Args:
        source: Python source text to scan.
        filename: Name attached to AST parse errors, for diagnostics only.

    Returns:
        The line of each call that names ``Exception`` or ``BaseException``, in no
        promised order.
    """
    found = []
    for node in ast.walk(ast.parse(source, filename=filename)):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "attr", getattr(node.func, "id", None))
        caught = {getattr(arg, "attr", getattr(arg, "id", None)) for arg in node.args}
        if name == "suppress" and caught & _BROAD_NAMES:
            found.append(node.lineno)
    return found


class HandlerSite(NamedTuple):
    """One broad handler, located by the function that holds it rather than by line.

    A line moves whenever code above it changes; the function and the handler's
    place among that function's broad handlers do not.
    """

    #: The dotted names of the enclosing ``def`` and ``class`` statements,
    #: innermost last (``Recorder.end``, ``outer.inner``), or ``<module>``.
    function: str
    #: The handler's position, from 1, among the broad handlers of ``function``
    #: in source order, silent or not, so a handler that starts to warn does
    #: not renumber the ones after it.
    ordinal: int
    line: int
    silent: bool


class _ScopeWalker(ast.NodeVisitor):
    """Collects every broad handler with the qualified name of its scope."""

    def __init__(self) -> None:
        self.scope: List[str] = []
        self.found: List[Tuple[str, ast.ExceptHandler]] = []

    def _visit_scope(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
    ) -> None:
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    visit_FunctionDef = _visit_scope
    visit_AsyncFunctionDef = _visit_scope
    visit_ClassDef = _visit_scope

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if _is_broad_handler(node):
            self.found.append((".".join(self.scope) or "<module>", node))
        self.generic_visit(node)


def broad_handler_sites_in_source(
    source: str,
    filename: str = "<string>",
    *,
    strict_debug: bool = False,
    exempt_debug_messages: Collection[str] = (),
) -> List[HandlerSite]:
    """Locate every broad ``except`` handler in a source text by function and ordinal.

    Args:
        source: Python source text to scan.
        filename: Name attached to AST parse errors, for diagnostics only.
        strict_debug: As for :func:`find_silent_broad_handlers_in_source`.
        exempt_debug_messages: As for :func:`find_silent_broad_handlers_in_source`.

    Returns:
        One :class:`HandlerSite` per broad handler, silent or not, in source order.
    """
    walker = _ScopeWalker()
    walker.visit(ast.parse(source, filename=filename))
    counted: Dict[str, int] = {}
    sites = []
    # The walk reaches a handler before the ones nested in it, and the handlers of
    # a ``try`` before its ``else``, so it is in source order already.
    for function, node in walker.found:
        counted[function] = counted.get(function, 0) + 1
        reason = _handler_reason_if_silent(node, strict_debug, exempt_debug_messages)
        sites.append(
            HandlerSite(function, counted[function], node.lineno, reason is not None)
        )
    return sites
