"""Lexer-based requirement extraction (medium fidelity).

Walks PLY lexer tokens to extract requirements, assignments, and
export/import declarations.  Replaces regex-based extraction when
the PLY lexer is available (requires only PLY, not Z3).

RFC tags remain regex-based since comments are stripped by the lexer.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

from ivy_lsp.core.analysis.requirement_graph import RequirementNode
from ivy_lsp.core.parsing.token_stream import TokenStream, tokenize_ivy
from ivy_lsp.core.semantic.rfc_annotations import parse_rfc_tags

if TYPE_CHECKING:
    from ivy_lsp.core.analysis.test_scope import ExportImportInfo

logger = logging.getLogger(__name__)

_MONITOR_TOKENS = frozenset({"BEFORE", "AFTER", "AROUND", "IMPLEMENT"})
_REQUIREMENT_TOKENS = frozenset({"REQUIRE", "ENSURE", "ASSUME", "ASSERT"})
_REQ_KIND_MAP = {
    "REQUIRE": "require",
    "ENSURE": "ensure",
    "ASSUME": "assume",
    "ASSERT": "assert",
}


def extract_requirements_lexer(
    source: str,
    filepath: str,
    known_state_vars: Optional[Set[str]] = None,
    token_stream: Optional[TokenStream] = None,
) -> Tuple[List[RequirementNode], List[Tuple[str, str, int]]]:
    """Token-based requirement extraction.

    Same return signature as extract_requirements_light:
    (requirements, writes) where writes are (var_name, filepath, line).
    """
    if not source or not source.strip():
        return [], []

    if token_stream is None:
        token_stream = tokenize_ivy(source, filepath)

    tokens = token_stream.tokens
    lines = token_stream.lines
    requirements: List[RequirementNode] = []
    writes: List[Tuple[str, str, int]] = []

    blocks = _find_blocks(tokens, source)
    for block in blocks:
        _extract_from_block(
            block, tokens, source, lines, filepath, requirements, writes
        )

    return requirements, writes


def _read_dotted_name(tokens: list, start: int) -> Tuple[Optional[str], int]:
    """Read a potentially dot-separated name starting at *start*.

    Returns (name, next_index) or (None, start).
    Accepts PRESYMBOL and reserved-word tokens that are valid identifiers
    (same logic as fallback_scanner._is_name_token).
    """
    if start >= len(tokens):
        return None, start

    tok = tokens[start]
    if tok.type != "PRESYMBOL" and not (tok.value and tok.value.isidentifier()):
        return None, start

    parts = [tok.value]
    i = start + 1
    while i + 1 < len(tokens) and tokens[i].type == "DOT":
        nxt = tokens[i + 1]
        if nxt.type == "PRESYMBOL" or (nxt.value and nxt.value.isidentifier()):
            parts.append(nxt.value)
            i += 2
        else:
            break

    return ".".join(parts), i


def _find_blocks(tokens: list, source: str) -> List[Dict[str, Any]]:
    """Find monitor blocks and action body blocks from the token stream."""
    blocks: List[Dict[str, Any]] = []
    i = 0

    while i < len(tokens):
        tok = tokens[i]

        # Monitor: BEFORE/AFTER/AROUND/IMPLEMENT name ... {
        if tok.type in _MONITOR_TOKENS:
            mixin_kind = tok.type.lower()
            name, next_i = _read_dotted_name(tokens, i + 1)
            if name is None:
                i += 1
                continue
            # Skip past params/etc until opening brace
            j = next_i
            while j < len(tokens) and tokens[j].type != "LCB":
                j += 1
            if j >= len(tokens):
                i += 1
                continue
            body_start = j + 1
            body_end = _find_matching_rcb(tokens, j)
            if body_end is None:
                i += 1
                continue
            blocks.append(
                {
                    "monitor_action": name,
                    "mixin_kind": mixin_kind,
                    "body_start_idx": body_start,
                    "body_end_idx": body_end,
                }
            )
            i = body_end + 1
            continue

        # Action: ACTION name ... = {
        if tok.type == "ACTION":
            name, next_i = _read_dotted_name(tokens, i + 1)
            if name is None:
                i += 1
                continue
            j = next_i
            found_eq = False
            while j < len(tokens):
                if tokens[j].type == "EQ":
                    found_eq = True
                    j += 1
                    # Skip optional whitespace/tokens between = and {
                    while j < len(tokens) and tokens[j].type != "LCB":
                        j += 1
                    break
                if tokens[j].type == "LCB" and not found_eq:
                    # Brace without = means this is not an action body
                    break
                j += 1
            if not found_eq or j >= len(tokens) or tokens[j].type != "LCB":
                i += 1
                continue
            body_start = j + 1
            body_end = _find_matching_rcb(tokens, j)
            if body_end is None:
                i += 1
                continue
            blocks.append(
                {
                    "monitor_action": name,
                    "mixin_kind": "direct",
                    "body_start_idx": body_start,
                    "body_end_idx": body_end,
                }
            )
            i = body_end + 1
            continue

        i += 1

    return blocks


def _find_matching_rcb(tokens: list, open_idx: int) -> Optional[int]:
    """Find the index of the matching RCB for the LCB at open_idx.

    Because the lexer already handles comments and native blocks,
    we simply count LCB/RCB tokens.
    """
    depth = 1
    i = open_idx + 1
    while i < len(tokens) and depth > 0:
        if tokens[i].type == "LCB":
            depth += 1
        elif tokens[i].type == "RCB":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


def _extract_from_block(
    block: Dict[str, Any],
    tokens: list,
    source: str,
    lines: List[str],
    filepath: str,
    requirements: List[RequirementNode],
    writes: List[Tuple[str, str, int]],
) -> None:
    """Extract requirements and writes from a single block's token range."""
    monitor_action = block["monitor_action"]
    mixin_kind = block["mixin_kind"]
    start = block["body_start_idx"]
    end = block["body_end_idx"]

    i = start
    while i < end:
        tok = tokens[i]

        # Requirement: REQUIRE/ENSURE/ASSUME/ASSERT ... SEMI
        if tok.type in _REQUIREMENT_TOKENS:
            kind = _REQ_KIND_MAP[tok.type]
            line_0based = tok.lineno - 1

            # Collect formula: tokens from i+1 until SEMI
            formula_start = i + 1
            j = formula_start
            while j < end and tokens[j].type != "SEMI":
                j += 1

            # Extract formula text from source using token lexpos
            if formula_start < j:
                first_tok = tokens[formula_start]
                last_tok = tokens[j - 1]
                f_start = first_tok.lexpos
                f_end = last_tok.lexpos + len(str(last_tok.value))
                formula_text = source[f_start:f_end].strip()
            else:
                formula_text = ""

            # RFC tags from source line (comments invisible to lexer)
            bracket_tags: List[str] = []
            if 0 <= line_0based < len(lines):
                bracket_tags = parse_rfc_tags(lines[line_0based])

            req_id = f"{filepath}:{line_0based}"
            requirements.append(
                RequirementNode(
                    id=req_id,
                    kind=kind,
                    formula_text=formula_text,
                    line=line_0based,
                    col=0,
                    file=filepath,
                    monitor_action=monitor_action,
                    mixin_kind=mixin_kind,
                    bracket_tags=bracket_tags,
                    extraction_tier="lexer",
                )
            )
            i = j + 1
            continue

        # Assignment: ... ASSIGN (:=)
        if tok.type == "ASSIGN" and i > start:
            # Find the name token before :=, skipping past (params)
            name_idx = i - 1
            if name_idx >= start and tokens[name_idx].type == "RPAREN":
                # Walk backward past parenthesized args
                depth = 1
                name_idx -= 1
                while name_idx >= start and depth > 0:
                    if tokens[name_idx].type == "RPAREN":
                        depth += 1
                    elif tokens[name_idx].type == "LPAREN":
                        depth -= 1
                    name_idx -= 1
                # name_idx now points to the token before LPAREN

            if name_idx >= start:
                lhs_tok = tokens[name_idx]
                var_name = str(lhs_tok.value)
                # Walk backward to collect dotted prefix
                k = name_idx
                parts = [var_name]
                while k >= start + 2 and tokens[k - 1].type == "DOT":
                    parts.insert(0, str(tokens[k - 2].value))
                    k -= 2
                if len(parts) > 1:
                    var_name = ".".join(parts)
                line_0based = tok.lineno - 1
                writes.append((var_name, filepath, line_0based))

        i += 1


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
            start = i + 1
            if (
                kind == "module"
                and start < len(tokens)
                and tokens[start].type in ("OBJECT", "ISOLATE")
            ):
                # ``module object NAME`` / ``module isolate NAME``: the category.
                start += 1
            name, after = _read_dotted_name(tokens, start)
            pending = (kind, name)
            result.extend([current] * (after - i))
            i = after
            continue
        if tok.type not in _SCOPE_HEADER_TOKENS:
            pending = None
        result.append(current)
        i += 1

    return result


@dataclass
class _ExportImportRow:
    """One export or import line, its name relative to the body it is in."""

    order: int
    kind: str
    name: str
    line: int
    prefixed: bool = False


@dataclass
class _ScopeRows:
    """What an object-like body holds until it closes: its rows and its names."""

    declared: Set[str] = field(default_factory=set)
    held: List[_ExportImportRow] = field(default_factory=list)


def _innermost_object(scopes: Tuple[Scope, ...]) -> Optional[Scope]:
    for scope in reversed(scopes):
        if scope.kind == "object":
            return scope
    return None


def _close_scope(
    scope: Scope,
    outer: Tuple[Scope, ...],
    bodies: Dict[Scope, _ScopeRows],
    rows: List[_ExportImportRow],
) -> None:
    """Prefix the rows a closing scope holds and hand them to the next scope out.

    A row is prefixed with the scope's name when the scope's body declares the
    name, or when an inner scope already prefixed it, which is how the parser
    qualifies a name it instantiates. The scope's declarations reach the next
    scope out under the same prefix.
    """
    if scope.kind != "object":
        return
    body = bodies.pop(scope, None)
    if body is None:
        return
    if scope.name:
        for row in body.held:
            if row.prefixed or row.name in body.declared:
                row.name = f"{scope.name}.{row.name}"
                row.prefixed = True
    parent = _innermost_object(outer)
    if parent is None:
        rows.extend(body.held)
        return
    parent_body = bodies.setdefault(parent, _ScopeRows())
    parent_body.held.extend(body.held)
    if scope.name:
        parent_body.declared.update(f"{scope.name}.{name}" for name in body.declared)


def extract_exports_imports_lexer(
    source: str,
    filepath: str,
    token_stream: Optional[TokenStream] = None,
) -> "ExportImportInfo":
    """Token-based export/import extraction.

    Same return type as extract_exports_imports_light. The rows follow the
    parser's reading of a single file: nothing inside a ``module`` body, and a
    name inside an ``object``, ``isolate``, ``class`` or ``extract`` body
    prefixed with the enclosing names when that body declares it. The regex
    fallback, ``_extract_exports_imports_regex``, still reads every line flat.

    Args:
        source: The file's text.
        filepath: The path recorded on the returned rows.
        token_stream: The file's tokens, when the caller already has them.

    Returns:
        The file's exported and imported action names, each with its 0-based
        line; for a name on several lines, the last one.
    """
    from ivy_lsp.core.analysis.test_scope import ExportImportInfo

    if not source or not source.strip():
        return ExportImportInfo(file=filepath)

    if token_stream is None:
        token_stream = tokenize_ivy(source, filepath)

    tokens = token_stream.tokens
    scopes_at = token_scopes(tokens)
    rows: List[_ExportImportRow] = []
    bodies: Dict[Scope, _ScopeRows] = {}
    # The scopes around the last token read; a scope closes when it leaves them.
    open_scopes: Tuple[Scope, ...] = ()
    order = 0

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        scopes = scopes_at[i]
        if len(scopes) < len(open_scopes):
            _close_scope(open_scopes[-1], scopes, bodies, rows)
        open_scopes = scopes

        in_module = any(scope.kind == "module" for scope in scopes)
        if tok.type in ("EXPORT", "IMPORT"):
            # `export action NAME` declares and exports NAME: read the name
            # after `action`, never the keyword itself.
            start = i + 1
            declares = start < len(tokens) and tokens[start].type == "ACTION"
            if declares:
                start += 1
            name, next_i = _read_dotted_name(tokens, start)
            if name:
                if not in_module:
                    row = _ExportImportRow(order, tok.type, name, tok.lineno - 1)
                    order += 1
                    owner = _innermost_object(scopes)
                    if owner is None:
                        rows.append(row)
                    else:
                        body = bodies.setdefault(owner, _ScopeRows())
                        body.held.append(row)
                        if declares:
                            body.declared.add(name)
                i = next_i
                continue
        if tok.type == "ACTION" and not in_module:
            name, _ = _read_dotted_name(tokens, i + 1)
            owner = _innermost_object(scopes)
            if name and owner is not None:
                bodies.setdefault(owner, _ScopeRows()).declared.add(name)
        i += 1

    for depth in range(len(open_scopes), 0, -1):
        _close_scope(open_scopes[depth - 1], open_scopes[: depth - 1], bodies, rows)

    exports: List[str] = []
    imports: List[str] = []
    export_lines: Dict[str, int] = {}
    import_lines: Dict[str, int] = {}
    for row in sorted(rows, key=lambda r: r.order):
        if row.kind == "EXPORT":
            exports.append(row.name)
            export_lines[row.name] = row.line
        else:
            imports.append(row.name)
            import_lines[row.name] = row.line

    return ExportImportInfo(
        file=filepath,
        exports=exports,
        imports=imports,
        export_lines=export_lines,
        import_lines=import_lines,
    )
