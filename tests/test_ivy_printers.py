"""Formula nodes print Ivy's text under an Ivy that lacks the printers.

``tests/test_requirement_extraction_determinism.py`` holds the texts themselves,
through Ivy's real parse. Here a copy of Ivy's syntax module without the printers
stands in for the Ivy on PyPI, so both cases are tested whichever Ivy is installed.
"""

from __future__ import annotations

import importlib.util
from types import ModuleType

import ivy.ivy_ast
import pytest

from ivy_lsp.core.parsing.ivy_printers import add_missing_printers

pytestmark = pytest.mark.unit


@pytest.fixture
def printerless_ast() -> ModuleType:
    """A second ``ivy_ast`` whose five kinds of node print an address."""
    spec = importlib.util.spec_from_file_location("ivy.ast_copy", ivy.ivy_ast.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("Quantifier", "NamedBinder", "Isa", "MethodCall", "This"):
        cls = getattr(module, name)
        for method in {"__repr__", "__str__"} & vars(cls).keys():
            delattr(cls, method)
    return module


def _nodes(ast: ModuleType) -> dict[str, object]:
    """One node of each kind, by the text Ivy gives it."""
    x, y = ast.Variable("X", "t"), ast.Variable("Y", "t")
    body = ast.Atom("p", x)
    return {
        "(forall X:t,Y:t. p(X:t))": ast.Forall([x, y], body),
        "(exists X:t. p(X:t))": ast.Exists([x], body),
        "($foo X:t. p(X:t))": ast.NamedBinder("foo", [x], body),
        "(X:t isa Y:t)": ast.Isa(x, y),
        "X:t.Y:t": ast.MethodCall(x, y),
        "'this'": ast.This(),
    }


def test_a_node_without_a_printer_gets_ivys_text(printerless_ast: ModuleType) -> None:
    nodes = _nodes(printerless_ast)
    assert all(" object at 0x" in repr(node) for node in nodes.values())

    add_missing_printers(printerless_ast)

    assert [repr(node) for node in nodes.values()] == list(nodes)
    assert str(printerless_ast.This()) == "this"


def test_a_printer_of_ivys_own_stays(printerless_ast: ModuleType) -> None:
    setattr(printerless_ast.Quantifier, "__repr__", lambda node: "ivy's own")

    add_missing_printers(printerless_ast)

    x = printerless_ast.Variable("X", "t")
    assert repr(printerless_ast.Forall([x], x)) == "ivy's own"
    assert repr(printerless_ast.Isa(x, x)) == "(X:t isa X:t)"
