"""Shared structural lint checks for Ivy source files.

All public helpers return ``List[IvyDiagnostic]``; boundary consumers
convert via ``d.to_lsp()`` (LSP) or ``d.to_mcp_dict()`` (MCP).
"""

from __future__ import annotations

import functools
import re
from typing import Callable, Collection, Dict, Iterable, List, Optional, Tuple

from lsprotocol import types as lsp

from ivy_lsp.core.diagnostics.rich_diagnostic import IvyDiagnostic
from ivy_lsp.core.patterns import INCLUDE_RE
from ivy_lsp.infra.utils.position_utils import offset_to_position
from ivy_lsp.infra.utils.source_masking import blank_quoted_symbols, mask_non_code

# A name as written: one word, or words joined by dots (`a.r`), never with a
# leading or trailing dot. Ivy's parser accepts a declaration's own name written
# this way after `relation` and `function`, so the checks below read it whole.
_NAME = r"\w+(?:\.\w+)*"

# An assignment in an `after init` body: a name, an optional argument list that
# ends at its own closing parenthesis (one level of nesting inside it), then
# `:=`. The argument list cannot run on into a later term, so in
# `if r(X) then { s(X) := true }` only `s` is assigned. The lookbehind keeps a
# match from starting inside another name.
_INIT_ASSIGN_RE = re.compile(rf"(?<![\w.])({_NAME})(?:\((?:[^()]|\([^()]*\))*\))?\s*:=")

# What follows a `relation` or `function` declaration's name when an `=` body
# defines it: an optional parameter list (one level of nesting inside it, as
# above), an optional `: sort`, then `=`. A sort is a name, each part optionally
# subscripted, its parts joined by dots (`bv[8]`, `ip.addr`). The whitespace may
# hold line breaks, so the `=` may begin a later line; two names in a row are
# never one sort, so the `=` of a declaration that follows is not read. The
# lexer scan reads a signature the same way on tokens (`_has_definition` in
# `core/parsing/fallback_scanner.py`), except that it takes a parameter list
# nested to any depth.
_SORT = r"\w+(?:\s*\[[^\]]*\])?(?:\s*\.\s*\w+(?:\s*\[[^\]]*\])?)*"
_DEFINED_BY_BODY_RE = re.compile(
    rf"\s*(?:\((?:[^()]|\([^()]*\))*\))?\s*(?::\s*{_SORT})?\s*="
)


def _dot_tails(name: str) -> set[str]:
    """Return a name and each of its tails that starts after a dot.

    Args:
        name: A name, possibly written with dots.

    Returns:
        ``{"o.a.r", "a.r", "r"}`` for ``o.a.r``, and ``{"r"}`` for ``r``.
    """
    parts = name.split(".")
    return {".".join(parts[i:]) for i in range(len(parts))}


def check_structural_issues(
    source: str,
    _filepath: str,
) -> List[IvyDiagnostic]:
    """Fast structural checks without full parsing.

    Returns a list of validated ``IvyDiagnostic`` objects with canonical
    namespaced codes.  Callers that need LSP ``Diagnostic`` objects call
    ``[d.to_lsp() for d in diags]``; MCP callers use ``d.to_mcp_dict()``.

    Args:
        source: Ivy source text to check.
        filepath: Absolute path to the source file (used for context only).

    Returns:
        List of ``IvyDiagnostic`` instances, one per structural issue found.
    """
    diags: List[IvyDiagnostic] = []
    lines = source.split("\n")
    # Comments and `<<< ... >>>` native blocks blanked, offsets preserved. The
    # token scans below read this rather than `source`: the embedded C++ in a
    # native block carries its own braces, `//` comments and string literals,
    # and reading those as Ivy is what made the brace counters below report
    # failures that were not there. Only the `#lang` header's check and the test
    # that an `after init` block holds nothing read the raw text.
    # `masked` keeps quoted symbols; the three brace counts and the two searches
    # for an `after init` header read `brace_text`, the same text with those
    # blanked too, so a brace or a header inside one is not counted.
    masked = mask_non_code(source)
    masked_lines = masked.split("\n")
    brace_text = blank_quoted_symbols(masked)
    brace_lines = brace_text.split("\n")

    # 1. Missing #lang header
    # Line-only by design: the diagnostic flags the *absence* of a token at
    # the file start, so there is no source span to point at — the squiggle
    # falls back to _DEFAULT_END_COLUMN at to_lsp() time.
    stripped = source.lstrip()
    if not stripped.startswith("#lang"):
        diags.append(
            IvyDiagnostic(
                code="ivy.syntax.missingLangHeader",
                message="Missing '#lang ivy1.7' header",
                line=0,
                severity=lsp.DiagnosticSeverity.Warning,
                source="ivy-lint",
            )
        )

    # 2. Unmatched braces
    # Records the offending column of each `}` that triggers a depth
    # imbalance, plus the unclosed `{` count at EOF; both flow through
    # IvyDiagnostic.data so the corresponding code-action quickfix can
    # locate the offending token without re-scanning the source.
    depth = 0
    for i, code_text in enumerate(brace_lines):
        for col, ch in enumerate(code_text):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            if depth < 0:
                diags.append(
                    IvyDiagnostic(
                        code="ivy.syntax.unmatchedBrace",
                        message="Unmatched closing brace",
                        line=i,
                        character=col,
                        end_line=i,
                        end_character=col + 1,
                        severity=lsp.DiagnosticSeverity.Error,
                        source="ivy-lint",
                        data={"offending_col": col},
                    )
                )
                depth = 0
    if depth > 0:
        diags.append(
            IvyDiagnostic(
                code="ivy.syntax.unmatchedBrace",
                message=f"Unmatched opening brace ({depth} unclosed)",
                line=max(0, len(lines) - 1),
                severity=lsp.DiagnosticSeverity.Error,
                source="ivy-lint",
                data={"unclosed_count": depth},
            )
        )

    # 3. Missing after init — heuristic for an uninitialized state variable
    # ivy-pattern-exempt: the anchor is the check. Leading whitespace is allowed
    # here because a relation declared inside an object is still a state variable
    # and still needs initialising, and anchoring at column zero hid 13 such
    # declarations across the corpus. Unlike the duplicate-decl check below, name
    # scope does not matter — the question is only whether some `after init`
    # assigns the name. A name written with dots (`relation a.r`) is read whole.
    # Having no scope to go by, the check matches an assignment to a declaration
    # by whole dot-separated segments, either way round: `o.r(X) := …` counts for
    # a `relation r` declared inside `object o`, and a bare `r(X) := …` in
    # `object a`'s `after init` counts for a top-level `relation a.r`. Canonical
    # RELATION_RE/FUNCTION_RE are separate patterns with different capture
    # shapes, so neither is a drop-in. A relation or function defined by an `=`
    # body computes its value from other names and is no state variable, so it
    # is left out: the check reads its signature after the name, across line
    # breaks (`_DEFINED_BY_BODY_RE`).
    _MUTABLE_RE = re.compile(rf"^[ \t]*(?:relation|function)\s+({_NAME})", re.MULTILINE)
    mutable_names: set[str] = set()
    mutable_lines: dict[str, int] = {}
    for m in _MUTABLE_RE.finditer(masked):
        if _DEFINED_BY_BODY_RE.match(masked, m.end(1)):
            continue
        line_no = offset_to_position(m.start(), source).line
        name = m.group(1)
        mutable_names.add(name)
        mutable_lines[name] = line_no

    assigned: set[str] = set()
    in_init = False
    init_depth = 0
    for masked_line, brace_line in zip(masked_lines, brace_lines):
        stripped_line = masked_line.strip()
        if "after init" in brace_line:
            in_init = True
            init_depth = 0
        if in_init:
            for ch in brace_line:
                if ch == "{":
                    init_depth += 1
                elif ch == "}":
                    init_depth -= 1
                    if init_depth <= 0:
                        in_init = False
            # Every assignment on the line counts, not only one at its start:
            # a one-line `after init { r(X) := false }` assigns `r`.
            for assign_match in _INIT_ASSIGN_RE.finditer(stripped_line):
                assigned.add(assign_match.group(1))

    # A declared name is initialised when an assignment's name equals it, ends
    # with it at a dot (`o.a.r` for `a.r`), or is one of its tails after a dot
    # (`r` for `a.r`).
    assigned_tails: set[str] = set()
    for assigned_name in assigned:
        assigned_tails |= _dot_tails(assigned_name)
    initialized = {
        name
        for name in mutable_names
        if name in assigned_tails or not assigned.isdisjoint(_dot_tails(name))
    }

    # Line-only by design: the diagnostic flags an *uninitialized* decl, so
    # there is no 'after init' source span to point at — the decl line itself
    # is the most useful anchor; column information for the decl-name token
    # would require re-scanning, which is not worth the LOC.
    for name in mutable_names - initialized:
        diags.append(
            IvyDiagnostic(
                code="ivy.state.missingInit",
                message=(
                    f"'{name}' is never initialized in an 'after init' block "
                    f"— it will start with arbitrary values."
                ),
                line=mutable_lines[name],
                severity=lsp.DiagnosticSeverity.Warning,
                source="ivy-lint",
            )
        )

    # 4. Empty after init blocks
    # ivy-pattern-exempt: `after init` is a fixed idiom, not a monitor
    # declaration — there is no action name to capture, and this needs the block
    # body. Canonical MONITOR_BLOCK_RE captures keyword and name and requires a
    # name between them, so it cannot match `after init` at all.
    # The block is found in the text without comments, native code and quoted
    # symbols, but its body is read raw: one that holds only a comment is not
    # empty.
    _INIT_BLOCK_RE = re.compile(r"after\s+init\s*\{([^}]*)\}", re.MULTILINE | re.DOTALL)
    for m in _INIT_BLOCK_RE.finditer(brace_text):
        body = source[m.start(1) : m.end(1)].strip()
        if not body:
            start = offset_to_position(m.start(), source)
            # Span "after init {" on the starting line. The block can span
            # multiple lines via re.DOTALL; cap end at the first newline.
            first_newline = source.find("\n", m.start())
            block_end = m.end() if first_newline == -1 else min(m.end(), first_newline)
            end = offset_to_position(block_end, source)
            diags.append(
                IvyDiagnostic(
                    code="ivy.state.emptyInit",
                    message="Empty 'after init' block — no state is initialized.",
                    line=start.line,
                    character=start.character,
                    end_line=end.line,
                    end_character=end.character,
                    severity=lsp.DiagnosticSeverity.Warning,
                    source="ivy-lint",
                )
            )

    # 5. Duplicate top-level declarations (same file)
    # ivy-pattern-exempt: the column-zero anchor IS the scope test, not an
    # oversight. `seen_decls` compares names as written, with no scope, so the
    # check is only sound where names share one namespace. Allowing leading
    # whitespace takes this from 4 findings to 111 across 25 files — `type this`
    # declared inside six sibling objects is idiomatic Ivy, not a redeclaration.
    # Every canonical declaration constant allows indentation, so importing one
    # would silently convert this into a 111-finding check. A repeat in a nested
    # scope is left to Ivy's parser, which rejects a redeclaration within one
    # scope as "redefining". The server's own parse leaves that error out, so
    # only an Ivy run after a save or a verify shows it. A name written with dots
    # is compared whole, so `relation a.r` and `relation a.s` are two names, and
    # neither repeats a `type a`.
    _TOP_DECL_RE = re.compile(
        rf"^(relation|function|type|individual)\s+({_NAME})", re.MULTILINE
    )
    seen_decls: dict[str, int] = {}
    for m in _TOP_DECL_RE.finditer(masked):
        line_no = offset_to_position(m.start(), source).line
        name = m.group(2)
        if name in seen_decls:
            start = offset_to_position(m.start(2), source)
            end = offset_to_position(m.end(2), source)
            diags.append(
                IvyDiagnostic(
                    code="ivy.naming.duplicateDecl",
                    message=(
                        f"Duplicate declaration of '{name}' "
                        f"(first declared at line {seen_decls[name] + 1})."
                    ),
                    line=start.line,
                    character=start.character,
                    end_line=start.line,
                    end_character=end.character,
                    severity=lsp.DiagnosticSeverity.Error,
                    source="ivy-lint",
                )
            )
        else:
            seen_decls[name] = line_no

    # 6. Action without require (unguarded state modification)
    # ivy-pattern-exempt: this needs the *body*, not the name. Group 1 captures
    # the indentation, which the brace-matching below uses to find where the
    # action ends, and the `=\s*\{` tail restricts the match to definitions with
    # a body — a bare `action foo` declaration has no statements to guard.
    # Canonical ACTION_RE captures the name and neither of those.
    _ACTION_RE = re.compile(r"^(\s*)action\s+\w+[^=]*=\s*\{", re.MULTILINE)
    for m in _ACTION_RE.finditer(masked):
        action_start = m.end()
        depth = 1
        pos = action_start
        while pos < len(masked) and depth > 0:
            if brace_text[pos] == "{":
                depth += 1
            elif brace_text[pos] == "}":
                depth -= 1
            pos += 1
        action_body = masked[action_start : pos - 1] if pos > action_start else ""
        has_require = "require " in action_body or "require(" in action_body
        has_assignment = ":=" in action_body
        if has_assignment and not has_require:
            # Span the "action <name>...= {" header from after leading
            # whitespace up to (but not including) the opening `{`. Cap at
            # the first newline if the header spans multiple lines.
            header_start = m.start() + len(m.group(1))
            header_end = m.end() - 1  # m ends just past `{`; back up by one
            first_newline = source.find("\n", header_start)
            if first_newline != -1 and first_newline < header_end:
                header_end = first_newline
            start = offset_to_position(header_start, source)
            end = offset_to_position(header_end, source)
            diags.append(
                IvyDiagnostic(
                    code="ivy.action.unguardedWrite",
                    message=(
                        "Action modifies state but has no 'require' precondition "
                        "— consider adding guards."
                    ),
                    line=start.line,
                    character=start.character,
                    end_line=start.line,
                    end_character=end.character,
                    severity=lsp.DiagnosticSeverity.Hint,
                    source="ivy-semantic",
                )
            )

    return diags


def _levenshtein(s1: str, s2: str) -> int:
    if len(s1) < len(s2):
        return _levenshtein(s2, s1)
    if len(s2) == 0:
        return len(s1)
    prev_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = prev_row[j + 1] + 1
            deletions = curr_row[j] + 1
            substitutions = prev_row[j] + (c1 != c2)
            curr_row.append(min(insertions, deletions, substitutions))
        prev_row = curr_row
    return prev_row[-1]


def _closest_name(name: str, known: Iterable[str]) -> Optional[str]:
    """Name the module an unresolved include most likely misspells.

    A module of the same words in another order comes first. Module names can be
    short (``ip``, ``tcp``), so another counts as close only when at most two
    edits, and fewer than half as many as *name* has letters, turn one into the
    other; anything else is another word.

    Args:
        name: The include name that does not resolve.
        known: The names of the modules there are.

    Returns:
        The closest module, the first by name among equals; None when none is
        close, or when *name* is a module itself, which is no misspelling.
    """
    names = set(known)
    if name in names:
        return None
    words = set(name.split("_"))
    reordered = [other for other in names if set(other.split("_")) == words]
    if reordered:
        return min(reordered)
    edits, closest = min(((_levenshtein(name, n), n) for n in names), default=(0, None))
    return closest if edits <= 2 and 2 * edits < len(name) else None


def check_unresolved_includes_raw(
    source: str,
    filepath: str,
    resolve_callback: Callable[[str, str], Optional[str]],
    workspace_modules: Callable[[], Collection[str]] = frozenset,
    library_modules: Callable[[], Iterable[str]] = frozenset,
) -> List[IvyDiagnostic]:
    """Check for unresolved include directives.

    Args:
        source: The Ivy source text to scan for include directives.
        filepath: Absolute path to the source file being checked.
        resolve_callback: Required callable(name, from_file) -> Optional[str],
            in practice ``IncludeResolver.resolve``. A ``None`` answer means
            the include does not resolve; there is no directory guess behind
            it, and a caller with no resolver skips this check instead of
            passing a stand-in.
        workspace_modules: Gives the names of the workspace's modules, used
            only to suggest a near-miss correction once ``resolve_callback``
            has answered ``None``; it never resolves an include itself. Asked
            once at most.
        library_modules: Gives the names of Ivy's library modules. Asked only
            for an unresolved include that the workspace's modules have no
            suggestion for and do not hold, and only to suggest one.

    Returns:
        List of ``IvyDiagnostic`` instances, one per unresolved include. Each is
        an error, with a suggestion or without: Ivy refuses the file.
    """
    diags: List[IvyDiagnostic] = []
    workspace_modules = functools.cache(workspace_modules)

    for match in INCLUDE_RE.finditer(source):
        inc_name = match.group(1)
        resolved = resolve_callback(inc_name, filepath)

        if resolved is None:
            # Span the include name token (group 1 of INCLUDE_RE).
            name_start = offset_to_position(match.start(1), source)
            name_end = offset_to_position(match.end(1), source)
            files = workspace_modules()
            suggestion = _closest_name(inc_name, files)
            if suggestion is None and inc_name not in files:
                suggestion = _closest_name(inc_name, library_modules())
            if suggestion:
                diags.append(
                    IvyDiagnostic(
                        code="ivy.include.nearMiss",
                        message=(
                            f"Cannot resolve include '{inc_name}'. Did you mean "
                            f"'{suggestion}'?"
                        ),
                        line=name_start.line,
                        character=name_start.character,
                        end_line=name_start.line,
                        end_character=name_end.character,
                        severity=lsp.DiagnosticSeverity.Error,
                        source="ivy-lint",
                        data={"suggestion": suggestion},
                    )
                )
            else:
                diags.append(
                    IvyDiagnostic(
                        code="ivy.module.unresolvedInclude",
                        message=f"Unresolved include: {inc_name}",
                        line=name_start.line,
                        character=name_start.character,
                        end_line=name_start.line,
                        end_character=name_end.character,
                        severity=lsp.DiagnosticSeverity.Error,
                        source="ivy-lint",
                    )
                )

    return diags


def check_duplicate_includes(
    source: str,
    _filepath: str,
) -> List[IvyDiagnostic]:
    """Flag an ``include`` of a module the same file already includes.

    Ivy's parser skips a module already present anywhere in the include stack
    (``ivy_parser.p_top_include_symbol``), so the repeat is inert rather than an
    error -- which is exactly why it is worth reporting: nothing else will ever
    tell the author the line does nothing.

    Args:
        source: The Ivy source text.
        _filepath: Absolute path to the source file, unused.

    Returns:
        One ``IvyDiagnostic`` per repeat, anchored on the redundant occurrence
        rather than the first, since the first is the one doing the work.
    """
    diags: List[IvyDiagnostic] = []
    masked = mask_non_code(source)
    first_line: Dict[str, int] = {}

    for match in INCLUDE_RE.finditer(masked):
        name = match.group(1)
        start = offset_to_position(match.start(1), source)
        if name not in first_line:
            first_line[name] = start.line
            continue
        end = offset_to_position(match.end(1), source)
        diags.append(
            IvyDiagnostic(
                code="ivy.module.duplicateInclude",
                message=(
                    f"'{name}' is already included at line "
                    f"{first_line[name] + 1}; this line has no effect."
                ),
                line=start.line,
                character=start.character,
                end_line=start.line,
                end_character=end.character,
                severity=lsp.DiagnosticSeverity.Warning,
                source="ivy-lint",
            )
        )
    return diags


_TAG_COMMENT_RE = re.compile(r"#\s*tag\s*=\s*(\w+)")


def check_duplicate_tags(
    source: str,
    _filepath: str,
) -> List[IvyDiagnostic]:
    """Detect duplicate or placeholder variant tag comments.

    Args:
        source: The Ivy source text.
        filepath: Absolute path to the source file.

    Returns:
        List of ``IvyDiagnostic`` instances for tag issues found.
    """
    diags: List[IvyDiagnostic] = []
    # Tag entry: (tag_val, line_no, char_start, char_end) — char offsets are
    # within-line because _TAG_COMMENT_RE is searched against each line.
    tags: List[Tuple[str, int, int, int]] = []

    for i, line in enumerate(source.splitlines()):
        m = _TAG_COMMENT_RE.search(line)
        if m:
            tag_val = m.group(1)
            line_no = i  # 0-based
            char_start = m.start(1)
            char_end = m.end(1)
            if not tag_val.isdigit():
                diags.append(
                    IvyDiagnostic(
                        code="ivy.type.placeholderTag",
                        message=f"Tag value '{tag_val}' is not numeric — placeholder?",
                        line=line_no,
                        character=char_start,
                        end_line=line_no,
                        end_character=char_end,
                        severity=lsp.DiagnosticSeverity.Information,
                        source="ivy-lint",
                    )
                )
            else:
                tags.append((tag_val, line_no, char_start, char_end))

    seen: Dict[str, int] = {}
    for tag_val, line_no, char_start, char_end in tags:
        if tag_val in seen:
            diags.append(
                IvyDiagnostic(
                    code="ivy.type.duplicateTag",
                    message=(
                        f"Duplicate tag value {tag_val}"
                        f" — also used at line {seen[tag_val] + 1}."
                    ),
                    line=line_no,
                    character=char_start,
                    end_line=line_no,
                    end_character=char_end,
                    severity=lsp.DiagnosticSeverity.Warning,
                    source="ivy-lint",
                )
            )
        else:
            seen[tag_val] = line_no

    return diags


# ivy-pattern-exempt: the check is about the parameter list, so a *non-empty*
# `(...)` is required rather than optional, and the keyword is captured to name
# it in the diagnostic. Canonical RELATION_RE and FUNCTION_RE make the parameter
# list optional and drop the keyword, so either would report parameterless
# declarations as having lowercase parameters.
_DECL_PARAM_RE = re.compile(
    r"^[^\S\n]*(relation|function)\s+([\w.]+)\s*\(([^)]+)\)", re.MULTILINE
)


def check_lowercase_params(
    source: str,
    _filepath: str,
) -> List[IvyDiagnostic]:
    """Check for lowercase-initial parameters in relation/function declarations.

    In Ivy, uppercase-initial names are logical variables (universally
    quantified). Lowercase-initial names are treated as constant references
    and will cause 'unknown symbol' errors at compile time.

    Only checks ``relation`` and ``function`` declarations. ``action``
    parameters are concrete and legitimately use lowercase names.

    Returns:
        List of ``IvyDiagnostic`` instances for lowercase parameter issues.
    """
    diags: List[IvyDiagnostic] = []
    lines = source.split("\n")

    for match in _DECL_PARAM_RE.finditer(source):
        kind = match.group(1)
        params_str = match.group(3)
        params_offset_in_source = match.start(3)
        line_no = offset_to_position(match.start(), source).line  # 0-based
        line_text = lines[line_no].lstrip() if line_no < len(lines) else ""
        if line_text.startswith("#"):
            continue

        # Walk the param list while tracking each segment's offset within
        # `params_str`. A param list can span multiple lines via the
        # `[^)]+` pattern, so we recompute (line, col) per offending name
        # instead of reusing the decl line.
        for param_match in re.finditer(r"[^,]+", params_str):
            raw_param = param_match.group(0)
            raw_param_start_in_str = param_match.start()
            param = raw_param.strip()
            if not param:
                continue
            name = param.split(":")[0].strip()
            if not name:
                continue
            if name[0].islower():
                # Bound the search to the segment before `:` to avoid matching
                # a substring that also appears inside a type annotation.
                name_search_region = raw_param.split(":")[0]
                name_offset_in_raw = name_search_region.find(name)
                if name_offset_in_raw < 0:
                    continue
                name_abs_offset = (
                    params_offset_in_source
                    + raw_param_start_in_str
                    + name_offset_in_raw
                )
                name_pos = offset_to_position(name_abs_offset, source)
                diags.append(
                    IvyDiagnostic(
                        code="ivy.declaration.lowercaseParam",
                        message=(
                            f"Parameter '{name}' in {kind} declaration must"
                            f" start with uppercase (Ivy treats lowercase"
                            f" as constant references)"
                        ),
                        line=name_pos.line,
                        character=name_pos.character,
                        end_line=name_pos.line,
                        end_character=name_pos.character + len(name),
                        severity=lsp.DiagnosticSeverity.Error,
                        source="ivy-lint",
                    )
                )

    return diags


_REQUIREMENT_KEYWORDS = frozenset({"require", "ensure", "assume", "assert"})
_SUPPRESS_KEYWORDS = frozenset({"todo", "fixme", "disabled", "skip", "intentional"})


def check_commented_out_requires(
    source: str,
    _filepath: str,
) -> List[IvyDiagnostic]:
    """Detect commented-out require/ensure/assume/assert statements.

    Args:
        source: The Ivy source text.
        filepath: Absolute path to the source file.

    Returns:
        List of ``IvyDiagnostic`` instances for commented-out requirements.
    """
    diags: List[IvyDiagnostic] = []
    lines = source.splitlines()

    for i, line in enumerate(lines):
        stripped = line.lstrip()
        if not stripped.startswith("#"):
            continue
        hash_stripped = stripped.lstrip("#")
        content = hash_stripped.strip()
        words = content.split()
        first_word = words[0].lower() if words else ""
        if first_word not in _REQUIREMENT_KEYWORDS:
            continue

        severity = lsp.DiagnosticSeverity.Hint
        for offset in (-1, -2, 1):
            adj_idx = i + offset
            if 0 <= adj_idx < len(lines):
                adj_lower = lines[adj_idx].lower()
                if any(kw in adj_lower for kw in _SUPPRESS_KEYWORDS):
                    severity = lsp.DiagnosticSeverity.Information
                    break

        # Span the require/ensure/assume/assert keyword inside the comment.
        # Offset = leading-ws + leading-hashes + post-hash-leading-ws.
        indent = len(line) - len(stripped)
        hashes_count = len(stripped) - len(hash_stripped)
        post_hash_ws = len(hash_stripped) - len(hash_stripped.lstrip())
        keyword_start = indent + hashes_count + post_hash_ws
        keyword_text = words[0]
        diags.append(
            IvyDiagnostic(
                code="ivy.require.commentedOut",
                message=(
                    "Commented-out require statement."
                    " Consider removing or re-enabling."
                ),
                line=i,  # 0-based
                character=keyword_start,
                end_line=i,
                end_character=keyword_start + len(keyword_text),
                severity=severity,
                source="ivy-lint",
            )
        )

    return diags


# `relation R(X:T, Y:T)` -- a binary relation whose two argument sorts are named.
# Its name is read whole when written with dots (`relation a.lt`), as its axiom's
# applications are below, so the two meet.
# ivy-pattern-exempt: arity two is the check. This must capture both argument
# sorts to decide whether the relation is over the same sort twice; canonical
# RELATION_RE captures the parameter list as one opaque string, which would make
# the arity and sort test impossible without re-parsing it here.
_BINARY_RELATION_DECL_RE = re.compile(
    rf"^[^\S\n]*relation\s+({_NAME})\s*\(\s*\w+\s*:\s*(\w+)\s*,\s*\w+\s*:\s*(\w+)\s*\)",
    re.MULTILINE,
)
# `type T` with nothing after it -- an uninterpreted sort unless a later
# `interpret T -> ...` gives it a representation.
# ivy-pattern-exempt: the trailing `\s*$` is the check. Canonical TYPE_RE
# deliberately allows an `= {...}` enum body, and matching those here would
# report every enumerated type as an uninterpreted sort.
_BARE_TYPE_DECL_RE = re.compile(r"^[^\S\n]*type\s+(\w+)\s*$", re.MULTILINE)
_INTERPRET_RE = re.compile(r"^[^\S\n]*interpret\s+(\w+)\s*->", re.MULTILINE)
# An application `R(A, B)` in an axiom, its relation's name read whole
# (`a.lt(X,Y)`); the lookbehind keeps a match from starting inside a name.
_APPLICATION_RE = re.compile(rf"(?<![\w.])({_NAME})\s*\(\s*(\w+)\s*,\s*(\w+)\s*\)")


def check_totality_over_uninterpreted_sort(
    source: str,
    _filepath: str,
) -> List[IvyDiagnostic]:
    """Flag a totality axiom over a sort this file leaves uninterpreted.

    ``ivy_check`` reasons over a finite abstraction, so such an axiom verifies
    cleanly, but the generated tester registers the sort with ``mk_int`` -- an
    infinite Z3 ``Int`` -- and totality then forces MBQI into unbounded
    instantiation, so no generator ever converges. Compilation, verification and
    the requirement manifest are all blind to it. Irreflexivity and transitivity
    over the same relation are harmless (Z3 satisfies them with the empty
    relation); only totality diverges.

    Deliberately conservative: it fires only when the relation, its argument
    sort, and the axiom are all declared in this one file and no ``interpret``
    for that sort appears here either. A sort interpreted in an included file
    would otherwise be a false positive, and a noisy lint on every edit is worse
    than a narrow one. ``ivy_assumptions(mode="audit")`` is the sound check --
    it reads the compiled signature rather than the text.

    Args:
        source: The Ivy source text.
        _filepath: Absolute path to the source file (unused).

    Returns:
        List of ``IvyDiagnostic`` instances, one per offending axiom line.
    """
    interpreted = set(_INTERPRET_RE.findall(source))
    bare_types = {t for t in _BARE_TYPE_DECL_RE.findall(source) if t not in interpreted}
    if not bare_types:
        return []

    relation_sorts: Dict[str, Tuple[str, str]] = {
        m.group(1): (m.group(2), m.group(3))
        for m in _BINARY_RELATION_DECL_RE.finditer(source)
    }
    if not relation_sorts:
        return []

    diags: List[IvyDiagnostic] = []
    for i, line in enumerate(source.splitlines()):
        stripped = line.lstrip()
        if not stripped.startswith("axiom") or "|" not in line:
            continue

        by_relation: Dict[str, set] = {}
        for name, a, b in _APPLICATION_RE.findall(line):
            by_relation.setdefault(name, set()).add((a, b))

        for name, pairs in by_relation.items():
            if not any((b, a) in pairs for a, b in pairs if a != b):
                continue
            sorts = relation_sorts.get(name)
            if sorts is None:
                continue
            offenders = sorted({s for s in sorts if s in bare_types})
            if not offenders:
                continue
            indent = len(line) - len(stripped)
            diags.append(
                IvyDiagnostic(
                    code="ivy.axiom.totalityOverUninterpretedSort",
                    message=(
                        f"Totality axiom over uninterpreted sort "
                        f"{', '.join(offenders)}. This verifies but makes the "
                        f"generated tester unsolvable: the sort compiles to an "
                        f"infinite Z3 Int, so no generator converges and no test "
                        f"reaches __init. Irreflexivity and transitivity are "
                        f"safe; totality is not. Confirm with "
                        f'ivy_assumptions(mode="audit") [#407].'
                    ),
                    line=i,  # 0-based
                    character=indent,
                    end_line=i,
                    end_character=len(line),
                    severity=lsp.DiagnosticSeverity.Error,
                    source="ivy-lint",
                )
            )
            break  # one finding per axiom line is enough

    return diags
