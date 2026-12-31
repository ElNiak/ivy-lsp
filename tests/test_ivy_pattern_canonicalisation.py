"""Ivy declaration regexes belong in `core/patterns.py`, not scattered.

`core/patterns.py` is the canonical home for every regex that matches an Ivy
**source declaration**. This lint guards against re-duplication after the
migration: a new `re.compile` naming a declaration keyword anywhere else is
either something that should import from canonical, or a deliberate exception
that should say why.

**Advisory today.** `_ENFORCING = False` makes findings a warning rather than a
failure, because the migration has not finished -- the sites this reports are the
work-in-progress list, not regressions. Flip `_ENFORCING` to `True` in the wave
that finishes the migration; the finding list at that point is the completion
checklist.

Charter -- what this lint does and does not cover:

* **Source declarations only.** Regexes that parse *tool output* (`ivy_check`
  stdout, a `PASS`/`FAIL` result line, a parser error string) are a different
  family and are structurally incompatible: a counterexample line from stdout
  carries no trailing semicolon while a statement in source ends with one.
  Those sites take a marker, not a migration.
* **Declaration keywords only.** `require`, `ensure`, `assume` and `assert` are
  *statements* and are deliberately absent from `_DECLARATION_KEYWORDS`. That
  exclusion is load-bearing rather than cosmetic: the vacuity detector in
  `mcp/outcome.py` matches those words, that file is byte-vendored into
  panther-ivy-plugin and its bytes are pinned by `OUTCOME_CONTRACT_SHA256`, so
  adding a marker comment to silence a finding there would itself break the
  contract the exemption exists to protect. Excluding the keywords means the
  finding never arises.

To exempt a site, put ``# ivy-pattern-exempt: <reason>`` on the statement or the
line above it. Give a real reason -- the marker is the record of why a second
copy is correct.
"""

import ast
import sys
import warnings
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

IVY_ROOT = Path(__file__).resolve().parent.parent
PACKAGE_ROOT = IVY_ROOT / "ivy_lsp"

# Flipped to True on 2026-09-10, when ticket 02's Wave 3 brought the
# compile-scoped finding list to zero (19 -> 0: four sites migrated to canonical
# constants, eleven marked exempt with the reason at the site).
#
# This guards against re-duplication, which is why it is enforced only now: an
# enforcing lint over a non-empty backlog is a lint everyone learns to ignore.
# Note what it does NOT cover -- `_inline_findings` below reports the declaration
# regexes passed straight to `re.search`/`re.match`/`re.findall`, which D6 scoped
# out. That test stays advisory deliberately; see its docstring.
_ENFORCING = True

CANONICAL_HOME = PACKAGE_ROOT / "core" / "patterns.py"

_SKIP_PARTS = {"__pycache__", ".venv", "site-packages"}

# Ivy *declaration* keywords. Statement keywords are excluded on purpose -- see
# the module docstring; that exclusion is what keeps this lint away from the
# SHA-pinned `mcp/outcome.py`.
_DECLARATION_KEYWORDS = (
    "object",
    "module",
    "isolate",
    "action",
    "export",
    "import",
    "before",
    "after",
    "around",
    "implement",
    "include",
    "relation",
    "function",
    "type",
    "individual",
    "instance",
    "variant",
)

_EXEMPT_MARKER = "ivy-pattern-exempt:"


def _python_sources():
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        if any(part in _SKIP_PARTS for part in path.parts):
            continue
        if path.resolve() == CANONICAL_HOME.resolve():
            continue
        yield path


def _string_literals(node: ast.AST):
    """Every string constant inside a call, including f-string literal parts."""
    for child in ast.walk(node):
        if isinstance(child, ast.Constant) and isinstance(child.value, str):
            yield child.value


def _names_a_declaration_keyword(literal: str) -> str | None:
    """The declaration keyword this regex literal names, if any.

    Matched on word boundaries so that `_action` or `subtype` -- where the
    keyword is part of a longer identifier -- do not count. A regex that merely
    *contains* the letters is not one that matches the declaration.
    """
    import re as _re

    for keyword in _DECLARATION_KEYWORDS:
        if _re.search(rf"\b{keyword}\b", literal):
            return keyword
    return None


def _is_exempt(lines: list[str], node: ast.AST) -> bool:
    """True when the marker sits on the statement or in the comment above it.

    The upward scan walks the whole contiguous comment block, not a single line.
    A one-line lookback was tried first and silently failed every real marker:
    a marker worth writing explains *why* the duplication is correct, and that
    reason rarely fits on one line, so the markers that mattered most were
    exactly the ones missed.
    """
    start = getattr(node, "lineno", 1) - 1
    end = getattr(node, "end_lineno", getattr(node, "lineno", 1))
    if any(_EXEMPT_MARKER in line for line in lines[start:end]):
        return True

    index = start - 1
    while index >= 0:
        stripped = lines[index].strip()
        if not stripped.startswith("#"):
            break
        if _EXEMPT_MARKER in stripped:
            return True
        index -= 1
    return False


def _findings() -> list[str]:
    findings: list[str] = []
    for path in _python_sources():
        text = path.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        lines = text.splitlines()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            is_re_compile = (
                isinstance(func, ast.Attribute)
                and func.attr == "compile"
                and isinstance(func.value, ast.Name)
                and func.value.id == "re"
            )
            if not is_re_compile:
                continue
            if _is_exempt(lines, node):
                continue
            for literal in _string_literals(node):
                keyword = _names_a_declaration_keyword(literal)
                if keyword is not None:
                    findings.append(
                        f"{path.relative_to(IVY_ROOT)}:{node.lineno} "
                        f"re.compile naming Ivy declaration '{keyword}' "
                        f"-- import from core/patterns.py, or add "
                        f"'# {_EXEMPT_MARKER} <reason>'"
                    )
                    break
    return sorted(set(findings))


def test_no_ivy_declaration_regex_outside_the_canonical_home():
    findings = _findings()
    message = (
        f"{len(findings)} Ivy declaration regex(es) compiled outside "
        f"core/patterns.py:\n  " + "\n  ".join(findings)
    )
    if _ENFORCING:
        assert not findings, message
    elif findings:
        warnings.warn(f"[advisory] {message}", stacklevel=2)


_INLINE_ATTRS = {"search", "match", "fullmatch", "findall", "finditer", "sub", "split"}


def _inline_findings() -> list[str]:
    """Declaration regexes passed inline to `re.search` and friends."""
    findings: list[str] = []
    for path in _python_sources():
        text = path.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        lines = text.splitlines()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id == "re"
                and func.attr in _INLINE_ATTRS
            ):
                continue
            if _is_exempt(lines, node):
                continue
            for literal in _string_literals(node):
                keyword = _names_a_declaration_keyword(literal)
                if keyword is not None:
                    findings.append(
                        f"{path.relative_to(IVY_ROOT)}:{node.lineno} "
                        f"re.{func.attr} naming Ivy declaration '{keyword}'"
                    )
                    break
    return sorted(set(findings))


def test_inline_declaration_regexes_are_reported_but_not_yet_ruled_on():
    r"""Advisory-only, and deliberately outside the enforced scope above.

    The anti-re-duplication rule was written against `re.compile`. That scope has
    a blind spot a reader should know about rather than discover: a declaration
    pattern passed straight to `re.search(r"^\s*export\s+action", ...)` is
    exactly the duplication the rule exists to prevent, and the enforced check
    cannot see it -- so the rule can be satisfied by inlining.

    Measured 2026-09-10: **8 sites across 3 files** -- `lsp/completion.py` (6),
    `core/indexer/scope_manager.py`, `core/semantic/analysis_pipeline.py`. The
    figure was 16 when this docstring was written and 13 after Wave 3; the
    migration of `diagnostics_tool.py` and then of `lsp/diagnostics/compute.py`
    removed the rest. **Do not trust a count in prose over a run of this test** --
    it prints the current list every time.

    The two non-`completion.py` sites were checked rather than assumed, because
    an earlier version of this note dismissed them as editor affordances and they
    are not:

    * `analysis_pipeline.py` gates whether **tier-3 analysis runs at all**. Its
      pattern is `^\\s*export\\s`, already permissive, so it carries none of the
      F1 blind spot -- no fix needed.
    * `scope_manager.py` is the indexer's **include resolution**, column-zero
      anchored where canonical `INCLUDE_RE` allows indentation. Measured across
      the corpus: **2,639 column-zero includes and zero indented ones**, so the
      stricter anchor loses nothing.

    This test never fails. It exists so the number is on the record and the
    decision -- widen the enforced scope, or exempt these deliberately -- is made
    knowingly rather than by omission.
    """
    findings = _inline_findings()
    if findings:
        warnings.warn(
            f"[advisory, outside ruled scope] {len(findings)} inline declaration "
            "regex(es):\n  " + "\n  ".join(findings),
            stacklevel=2,
        )


def test_the_lint_machinery_actually_detects_and_exempts(tmp_path, monkeypatch):
    """A lint that silently finds nothing is worse than no lint.

    This pins the two halves that could rot independently: that a declaration
    regex is detected at all, and that the marker suppresses it. Without this,
    `_ENFORCING = False` plus a broken scanner would look exactly like a clean
    tree.
    """
    sample = tmp_path / "ivy_lsp" / "sample.py"
    sample.parent.mkdir(parents=True)
    sample.write_text(
        "import re\n"
        'FLAGGED = re.compile(r"^\\s*object\\s+(\\w+)")\n'
        "# ivy-pattern-exempt: parses ivy_check stdout, not source\n"
        'EXEMPTED = re.compile(r"^\\s*action\\s+(\\w+)")\n'
        # A marker whose reason needs two lines, above a call spanning three.
        # This is the shape every real marker takes, and a one-line lookback
        # silently missed all of them.
        "# ivy-pattern-exempt: captures the struct BODY, which the canonical\n"
        "# pattern deliberately does not -- not a duplicate.\n"
        "MULTILINE_EXEMPTED = re.compile(\n"
        '    r"^\\s*variant\\s+(\\w+)",\n'
        "    re.MULTILINE,\n"
        ")\n"
        'IGNORED = re.compile(r"^\\s*require\\s+")\n'
        'UNRELATED = re.compile(r"(\\w+)_action_id")\n',
        encoding="utf-8",
    )
    this_module = sys.modules[__name__]
    monkeypatch.setattr(this_module, "PACKAGE_ROOT", sample.parent)
    monkeypatch.setattr(this_module, "IVY_ROOT", tmp_path)

    findings = _findings()

    assert len(findings) == 1, findings
    assert "sample.py:2" in findings[0]
    assert "'object'" in findings[0]
    # `require` is a statement keyword and never flagged; `_action_id` embeds the
    # keyword in a longer identifier and is not a declaration match.


def test_the_assertion_and_bare_bracket_patterns_are_gone():
    """No reader looks for a bracket on an assertion line any more.

    The orphaned-tag span still reads ``BRACKET_BLOCK_RE``, so it stays.
    """
    from ivy_lsp.core import patterns

    assert not hasattr(patterns, "ASSERTION_RE")
    assert not hasattr(patterns, "BRACKET_TAG_RE")
    assert hasattr(patterns, "BRACKET_BLOCK_RE")
