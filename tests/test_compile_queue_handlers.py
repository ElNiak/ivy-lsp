"""Engine Landing 27: the standing silent-handler rule over every file 27 touches.

Ticket 16 ruling 1 (every silent broad ``except`` in a touched file becomes a
WARNING with context or a re-raise), read for 27 the way 68 Q10 read it: a
DEBUG-only broad handler counts as silent (``strict_debug=True``).
"""

from __future__ import annotations

import ast
import os

import pytest
from _silent_handlers import find_silent_broad_handlers

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 20 r3 ("a DEBUG per-file line, a WARNING breakdown by cause") and the user's
# U2 ruling: the four bulk T1/T2 per-file record lines stay DEBUG (two handlers
# share one message).
_EXEMPT_DEBUG_MESSAGES = (
    "Bulk T1/T2 failed for %s: parse_error (T1: %s)",
    "Bulk T1/T2 failed for %s: parse_error (T2-parse: %s)",
    "Bulk T1/T2 failed for %s: parse_error (T2: %s)",
)

_PIPELINE = "ivy_lsp/core/semantic/analysis_pipeline.py"

_TOUCHED_FILES = [
    "ivy_lsp/core/compilation/compiler_manager.py",
    "ivy_lsp/core/compilation/ir.py",
    "ivy_lsp/core/adapters/protocols.py",
    "ivy_lsp/core/adapters/compiler_adapter.py",
    _PIPELINE,
    "ivy_lsp/lsp/bulk_orchestrator.py",
    "ivy_lsp/lsp/server_setup.py",
]


@pytest.mark.parametrize("relpath", _TOUCHED_FILES)
def test_no_silent_broad_handler_in_touched_file(relpath):
    findings = find_silent_broad_handlers(
        os.path.join(_ROOT, relpath),
        strict_debug=True,
        exempt_debug_messages=_EXEMPT_DEBUG_MESSAGES,
    )
    assert findings == []


def test_exemptions_are_not_stale():
    """Without exemptions the pipeline has exactly the four T1/T2 DEBUG handlers."""
    findings = find_silent_broad_handlers(
        os.path.join(_ROOT, _PIPELINE), strict_debug=True
    )
    assert len(findings) == 4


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
