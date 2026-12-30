"""Ivy's text for the syntax nodes that the installed Ivy does not print.

The engine stores a formula's text as Ivy prints it. The ``panther_ms_ivy`` 1.10.1
on PyPI prints a quantifier, a named binder, an ``isa``, a field read and a ``this``
as Python's default, ``<ivy.ivy_ast.Forall object at 0x…>``, an address that changes
on every parse. Not every Ivy prints them, so each class is asked for its printer
and the version is never read.
"""

from types import ModuleType
from typing import Any, Callable, Dict

from ivy_lsp.infra.observability import get_logger

logger = get_logger(__name__)


def _quantifier(keyword: str) -> Callable[[Any], str]:
    """Return the printer of a quantifier written with *keyword*."""
    return lambda node: f"({keyword} {_bounds(node)}. {node.args[0]!r})"


def _bounds(node: Any) -> str:
    """Join the texts of the variables that *node* binds."""
    return ",".join(map(repr, node.bounds))


# The texts of ``ivy/ivy_ast.py`` in PANTHER-Ivy, by class and method.
_PRINTERS: Dict[str, Dict[str, Callable[[Any], str]]] = {
    "Forall": {"__repr__": _quantifier("forall")},
    "Exists": {"__repr__": _quantifier("exists")},
    "NamedBinder": {
        "__repr__": lambda node: f"(${node.name} {_bounds(node)}. {node.args[0]!r})"
    },
    "Isa": {"__repr__": lambda node: f"({node.args[0]!r} isa {node.args[1]!r})"},
    "MethodCall": {"__repr__": lambda node: f"{node.args[0]!r}.{node.args[1]!r}"},
    # As a name prints: bare under ``str()``, quoted under ``repr()``.
    "This": {"__str__": lambda node: node.rep, "__repr__": lambda node: repr(node.rep)},
}


def add_missing_printers(ivy_ast: ModuleType) -> None:
    """Give each class of *ivy_ast* that prints an address the text Ivy gives it.

    A class with a printer of its own keeps it, so this changes nothing in an Ivy
    that prints them all, and nothing on a second call.

    Args:
        ivy_ast: The imported ``ivy.ivy_ast``.
    """
    added = []
    for name, printers in _PRINTERS.items():
        cls = getattr(ivy_ast, name)
        for method, printer in printers.items():
            if getattr(cls, method) is getattr(object, method):
                setattr(cls, method, printer)
                added.append(f"{name}.{method}")
    if added:
        logger.info(
            "The installed Ivy has no text for some formulas; added %s",
            ", ".join(added),
        )
