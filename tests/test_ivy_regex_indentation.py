r"""A multiline regex over Ivy source never lets its indentation cross a line.

Under ``re.MULTILINE`` a pattern that opens with ``^\s*`` can start its match
on a blank line: ``^`` matches at the start of the blank line and ``\s*`` then
consumes the newline on the way to the keyword. Every position computed from
such a match -- ``source[:m.start()].count("\n")``, ``offset_to_position(
m.start(), source)``, a symbol range, a code lens -- lands on the first of the
blank lines before the declaration instead of on the declaration. A body scan
that starts right after ``{`` has the same shape: ``^`` matches at the start of
the body and the first statement takes the line of the brace.

The indentation of an Ivy-source pattern is spelled ``^[^\S\n]*`` (any
whitespace but a newline), as ``ASSERTION_RE`` in ``core/patterns.py`` spells
it. This guard scans every module of ``ivy_lsp`` for a multiline pattern that
opens ``^\s*`` and fails with the list.

Covered shapes: ``re.compile`` and the direct ``re.search`` / ``match`` /
``fullmatch`` / ``findall`` / ``finditer`` / ``split`` / ``sub`` / ``subn``
calls; the flag spelled ``re.MULTILINE``, ``re.M`` or an inline ``(?m)``; a
literal, an f-string or a ``+`` concatenation whose leading part is a literal.
Not covered: a pattern passed by variable name, or built at run time.

Regexes that parse **tool output** (``ivy_check`` stdout, a result line) are
not Ivy source; the few that open ``^\s*`` are listed in ``_TOOL_OUTPUT``
with the reason.
"""

import ast
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

IVY_ROOT = Path(__file__).resolve().parent.parent
PACKAGE_ROOT = IVY_ROOT / "ivy_lsp"

_SKIP_PARTS = {"__pycache__", ".venv", "site-packages"}

# Modules whose `^\s*` multiline patterns read tool output, not `.ivy` text.
# A line of that output is never turned into a line of an `.ivy` file.
_TOOL_OUTPUT = {
    # Splits `ivy_check` stdout into counterexample steps and actions.
    "ivy_lsp/infra/utils/counterexample_parser.py",
    # Reads `isolate <name>: PASS|FAIL` result lines from `ivy_check` stdout.
    "ivy_lsp/mcp/tools/verification_cache.py",
}

# Position of the `flags` argument for each `re` function that takes one.
_FLAGS_POSITION = {
    "compile": 1,
    "search": 2,
    "match": 2,
    "fullmatch": 2,
    "findall": 2,
    "finditer": 2,
    "split": 3,
    "sub": 4,
    "subn": 4,
}

_INLINE_FLAGS_RE = re.compile(r"^\(\?([aiLmsux]+)\)")


def _leading_literal(node: ast.AST) -> str | None:
    """The literal text a pattern expression starts with, if it starts with one."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        text = ""
        for part in node.values:
            if not (isinstance(part, ast.Constant) and isinstance(part.value, str)):
                break
            text += part.value
        return text
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _leading_literal(node.left)
    return None


def _flags_expr(call: ast.Call, func: str) -> ast.AST | None:
    for kw in call.keywords:
        if kw.arg == "flags":
            return kw.value
    position = _FLAGS_POSITION[func]
    if len(call.args) > position:
        return call.args[position]
    return None


def _is_multiline(pattern: str, flags: ast.AST | None) -> bool:
    inline = _INLINE_FLAGS_RE.match(pattern)
    if inline and "m" in inline.group(1):
        return True
    if flags is None:
        return False
    spelled = ast.unparse(flags)
    return "MULTILINE" in spelled or re.search(r"\bre\.M\b", spelled) is not None


def _opens_with_line_crossing_indent(pattern: str) -> bool:
    return _INLINE_FLAGS_RE.sub("", pattern, count=1).startswith(r"^\s*")


def line_crossing_patterns(source: str) -> list[tuple[int, str]]:
    r"""``(line, pattern)`` for every multiline pattern opening ``^\s*`` in *source*."""
    findings = []
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        func = node.func.attr
        owner = node.func.value
        if func not in _FLAGS_POSITION or not isinstance(owner, ast.Name):
            continue
        if owner.id not in ("re", "_re") or not node.args:
            continue
        pattern = _leading_literal(node.args[0])
        if pattern is None or not _opens_with_line_crossing_indent(pattern):
            continue
        if _is_multiline(pattern, _flags_expr(node, func)):
            findings.append((node.lineno, pattern))
    return findings


def _python_sources():
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        if any(part in _SKIP_PARTS for part in path.parts):
            continue
        yield path


def test_no_ivy_source_pattern_lets_its_indentation_cross_a_line():
    findings = []
    for path in _python_sources():
        relative = path.relative_to(IVY_ROOT).as_posix()
        if relative in _TOOL_OUTPUT:
            continue
        for line, pattern in line_crossing_patterns(path.read_text()):
            findings.append(f"{relative}:{line}: {pattern[:60]}")
    assert findings == [], (
        "These multiline patterns open with `^\\s*`, so a match can start on the "
        "blank line before its declaration; spell the indentation `^[^\\S\\n]*`:\n"
        + "\n".join(findings)
    )


def test_the_tool_output_exemptions_still_exist():
    """An exemption naming a moved or deleted module would exempt nothing."""
    for relative in _TOOL_OUTPUT:
        assert (IVY_ROOT / relative).is_file(), relative


@pytest.mark.parametrize(
    "snippet",
    [
        'X = re.compile(r"^\\s*object\\s+(\\w+)", re.MULTILINE)',
        'X = re.compile(r"^\\s*object\\s+(\\w+)", re.M)',
        'X = re.compile(r"^\\s*object\\s+(\\w+)", flags=re.MULTILINE | re.DOTALL)',
        'X = re.compile(r"(?m)^\\s*object\\s+(\\w+)")',
        'X = re.compile(rf"^\\s*({KW})\\s+(\\w+)", re.MULTILINE)',
        'X = re.compile(r"^\\s*" + KW + r"\\s+", re.MULTILINE)',
        'm = re.search(r"^\\s*export\\s", source, re.MULTILINE)',
        'ms = re.finditer(r"^\\s*export\\s", source, flags=re.M)',
        'out = re.sub(r"^\\s*#.*", "", source, 0, re.MULTILINE)',
    ],
)
def test_the_scan_sees_each_shape(snippet):
    assert len(line_crossing_patterns(snippet)) == 1


@pytest.mark.parametrize(
    "snippet",
    [
        # The safe spelling.
        'X = re.compile(r"^[^\\S\\n]*object\\s+(\\w+)", re.MULTILINE)',
        # No multiline flag: `^` is the start of the text, which is one line.
        'X = re.compile(r"^\\s*include\\s+(\\w*)$")',
        # A tab-and-space class is safe too.
        'X = re.compile(r"^[ \\t]*relation\\s+(\\w+)", re.MULTILINE)',
        # Not anchored with `^\\s*`.
        'X = re.compile(r"after\\s+init\\s*\\{", re.MULTILINE)',
    ],
)
def test_the_scan_passes_a_safe_pattern(snippet):
    assert line_crossing_patterns(snippet) == []
