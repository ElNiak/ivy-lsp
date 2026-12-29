"""A handler of the compiler manager that only passes is at shutdown or for no file.

Each ``except`` whose body is ``pass`` alone stands inside ``shutdown`` or catches
``FileNotFoundError`` and nothing else.
"""

from __future__ import annotations

import ast
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _is_pass_only(handler: ast.ExceptHandler) -> bool:
    return all(isinstance(stmt, ast.Pass) for stmt in handler.body)


def _catches_only_file_not_found(handler: ast.ExceptHandler) -> bool:
    t = handler.type
    return isinstance(t, ast.Name) and t.id == "FileNotFoundError"


def test_compiler_manager_pass_handlers_are_shutdown_or_missing_file():
    path = os.path.join(_ROOT, "ivy_lsp/core/compilation/compiler_manager.py")
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read())

    offenders = []

    def visit(node: ast.AST, in_shutdown: bool) -> None:
        for child in ast.iter_child_nodes(node):
            inside = in_shutdown
            if isinstance(child, ast.FunctionDef) and child.name == "shutdown":
                inside = True
            if (
                isinstance(child, ast.ExceptHandler)
                and _is_pass_only(child)
                and not inside
                and not _catches_only_file_not_found(child)
            ):
                offenders.append(child.lineno)
            visit(child, inside)

    visit(tree, False)
    assert offenders == []
