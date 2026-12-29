"""textDocument/codeAction feature handler.

Provides quick-fix code actions for known diagnostic codes:
- ``ivy.syntax.missingLangHeader``: Insert ``#lang ivy1.7`` at the top
- ``ivy.syntax.unmatchedBrace``: Remove offending `}` or append matching `}` at EOF
- ``ivy.include.nearMiss``: Replace the include's name with the one the
  diagnostic's data suggests
- ``ivy.module.unresolvedInclude`` and ``ivy.include.nearMiss``: Remove the
  offending include line
- ``ivy.action.noMonitor``: Insert a skeleton ``after`` monitor block for the
  action the diagnostic's data names, where the action's declaration ends,
  naming the action as the declaration's own scope writes it
- ``ivy.action.unguardedWrite``: Insert a skeleton ``require`` guard
- ``ivy.action.missingFinalize``: Insert a skeleton ``export action _finalize``
"""

from __future__ import annotations

import asyncio
import re
from typing import List, NamedTuple, Optional, Sequence, Tuple

from lsprotocol import types as lsp

from ivy_lsp.core.analysis.lexer_requirement_extractor import _read_dotted_name
from ivy_lsp.core.parsing.object_scopes import Scope, token_scopes
from ivy_lsp.core.parsing.token_stream import closing_bracket, tokenize_ivy
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.utils.position_utils import make_range, offset_to_position

logger = get_logger(__name__)


class _Tokens(NamedTuple):
    """A document's tokens and the scopes around each one."""

    tokens: list
    scopes: List[Tuple[Scope, ...]]


def compute_code_actions(
    uri: str,
    source: str,
    diagnostics: Sequence[lsp.Diagnostic],
) -> List[lsp.CodeAction]:
    """Compute quick-fix code actions for the given diagnostics."""
    actions: List[lsp.CodeAction] = []
    # Read at the first noMonitor diagnostic, once for the whole request.
    document: Optional[_Tokens] = None
    document_read = False

    for diag in diagnostics:
        if diag.code is None:
            code = None
        elif isinstance(diag.code, str):
            code = diag.code
        else:
            code = str(diag.code)

        if code == "ivy.syntax.missingLangHeader":
            actions.append(
                lsp.CodeAction(
                    title="Insert #lang ivy1.7 header",
                    kind=lsp.CodeActionKind.QuickFix,
                    diagnostics=[diag],
                    edit=lsp.WorkspaceEdit(
                        changes={
                            uri: [
                                lsp.TextEdit(
                                    range=make_range(0, 0, 0, 0),
                                    new_text="#lang ivy1.7\n",
                                )
                            ]
                        }
                    ),
                )
            )

        elif code in ("ivy.module.unresolvedInclude", "ivy.include.nearMiss"):
            # The range of either code is the include's name.
            data = diag.data if isinstance(diag.data, dict) else {}
            suggestion = data.get("suggestion")
            if suggestion:
                actions.append(
                    lsp.CodeAction(
                        title=f"Replace with '{suggestion}'",
                        kind=lsp.CodeActionKind.QuickFix,
                        diagnostics=[diag],
                        edit=lsp.WorkspaceEdit(
                            changes={
                                uri: [
                                    lsp.TextEdit(range=diag.range, new_text=suggestion)
                                ]
                            }
                        ),
                    )
                )
            lines = source.split("\n")
            line_no = diag.range.start.line
            if line_no < len(lines):
                if line_no + 1 < len(lines):
                    # Not the last line: delete from start to start of next
                    end_line = line_no + 1
                    end_char = 0
                else:
                    # Last line: delete to end of this line
                    end_line = line_no
                    end_char = len(lines[line_no])
                actions.append(
                    lsp.CodeAction(
                        title="Remove unresolved include",
                        kind=lsp.CodeActionKind.QuickFix,
                        diagnostics=[diag],
                        edit=lsp.WorkspaceEdit(
                            changes={
                                uri: [
                                    lsp.TextEdit(
                                        range=make_range(
                                            line_no, 0, end_line, end_char
                                        ),
                                        new_text="",
                                    )
                                ]
                            }
                        ),
                    )
                )

        elif code == "ivy.action.noMonitor":
            # Each producer the editor receives names the action in data as
            # {"action": <name>}; a dotted name cannot be read back from the
            # message. A hint that names no action gets no fix. The name may
            # be qualified or a leaf; the monitor spells it as the
            # declaration's own scope does (_monitor_site).
            data = diag.data if isinstance(diag.data, dict) else {}
            action_name = data.get("action")
            if action_name:
                if not document_read:
                    document = _read_tokens(uri, source)
                    document_read = True
                insert_line, indent, target = _monitor_site(
                    source, document, diag.range, action_name
                )
                snippet = (
                    f"\n{indent}after {target} {{\n"
                    f"{indent}    ensure ...\n"
                    f"{indent}}}\n"
                )
                actions.append(
                    lsp.CodeAction(
                        title=f"Add after monitor for '{action_name}'",
                        kind=lsp.CodeActionKind.QuickFix,
                        diagnostics=[diag],
                        edit=lsp.WorkspaceEdit(
                            changes={
                                uri: [
                                    lsp.TextEdit(
                                        range=make_range(
                                            insert_line,
                                            0,
                                            insert_line,
                                            0,
                                        ),
                                        new_text=snippet,
                                    )
                                ]
                            }
                        ),
                    )
                )

        elif code == "ivy.action.unguardedWrite":
            # Extract var name from message like "State var 'foo' is written ..."
            m = re.search(r"State var '([\w.]+)'", diag.message)
            var_name = m.group(1) if m else "state_var"
            insert_line = diag.range.end.line + 1
            snippet = f"    require {var_name}(...)\n"
            actions.append(
                lsp.CodeAction(
                    title=f"Add require guard for '{var_name}'",
                    kind=lsp.CodeActionKind.QuickFix,
                    diagnostics=[diag],
                    edit=lsp.WorkspaceEdit(
                        changes={
                            uri: [
                                lsp.TextEdit(
                                    range=make_range(
                                        insert_line,
                                        0,
                                        insert_line,
                                        0,
                                    ),
                                    new_text=snippet,
                                )
                            ]
                        }
                    ),
                )
            )

        elif code == "ivy.syntax.unmatchedBrace":
            # Both emit shapes carry their positional payload via
            # IvyDiagnostic.data: {"offending_col": col} for closing braces
            # and {"unclosed_count": N} for opening braces. The emit site
            # in structural_lint.py is the single source of truth; this
            # branch is a thin reader of that data.
            data = diag.data if isinstance(diag.data, dict) else {}
            offending_col = data.get("offending_col")
            unclosed_count = data.get("unclosed_count")
            if offending_col is not None:
                target_line = diag.range.start.line
                actions.append(
                    lsp.CodeAction(
                        title="Remove unmatched closing brace",
                        kind=lsp.CodeActionKind.QuickFix,
                        diagnostics=[diag],
                        edit=lsp.WorkspaceEdit(
                            changes={
                                uri: [
                                    lsp.TextEdit(
                                        range=make_range(
                                            target_line,
                                            offending_col,
                                            target_line,
                                            offending_col + 1,
                                        ),
                                        new_text="",
                                    )
                                ]
                            }
                        ),
                    )
                )
            elif unclosed_count is not None and unclosed_count > 0:
                lines = source.split("\n")
                last_line = max(0, len(lines) - 1)
                last_col = len(lines[last_line]) if lines else 0
                snippet = "\n" + "}\n" * unclosed_count
                actions.append(
                    lsp.CodeAction(
                        title=(
                            f"Append {unclosed_count} closing brace(s) at end of file"
                        ),
                        kind=lsp.CodeActionKind.QuickFix,
                        diagnostics=[diag],
                        edit=lsp.WorkspaceEdit(
                            changes={
                                uri: [
                                    lsp.TextEdit(
                                        range=make_range(
                                            last_line,
                                            last_col,
                                            last_line,
                                            last_col,
                                        ),
                                        new_text=snippet,
                                    )
                                ]
                            }
                        ),
                    )
                )

        elif code == "ivy.action.missingFinalize":
            # Append a skeleton `export action _finalize` block at end of
            # file. The diagnostic is file-level (line=0); end-of-file
            # placement keeps the insertion at top-level scope without
            # disrupting includes or other declarations. Keep the leading
            # newline so the skeleton is visually separated from the
            # preceding declaration.
            lines = source.split("\n")
            insert_line = max(0, len(lines) - 1)
            insert_col = len(lines[insert_line]) if lines else 0
            snippet = (
                "\n\nexport action _finalize = {\n"
                "    # End-of-test assertions go here\n"
                "}\n"
            )
            actions.append(
                lsp.CodeAction(
                    title="Add export action _finalize skeleton",
                    kind=lsp.CodeActionKind.QuickFix,
                    diagnostics=[diag],
                    edit=lsp.WorkspaceEdit(
                        changes={
                            uri: [
                                lsp.TextEdit(
                                    range=make_range(
                                        insert_line,
                                        insert_col,
                                        insert_line,
                                        insert_col,
                                    ),
                                    new_text=snippet,
                                )
                            ]
                        }
                    ),
                )
            )

    return actions


def _read_tokens(uri: str, source: str) -> Optional[_Tokens]:
    """The document's tokens and scopes, or ``None`` when the Ivy lexer cannot load."""
    try:
        tokens = tokenize_ivy(source, uri).tokens
    except ImportError as exc:
        logger.warning(
            "noMonitor quick fix: the Ivy lexer cannot be imported (%s); "
            "each monitor goes on the line after its hint",
            exc,
        )
        return None
    return _Tokens(tokens, token_scopes(tokens))


def _monitor_site(
    source: str,
    document: Optional[_Tokens],
    hint: lsp.Range,
    action_name: str,
) -> Tuple[int, str, str]:
    """Where a ``noMonitor`` fix writes its monitor, indented how, naming what.

    The declaration is the first ``action`` whose name the hint's range
    overlaps. The monitor goes on the line after the declaration ends: after
    its body's closing brace, or after its parameters and any ``returns (...)``
    when it has no body. It is indented as the declaration's line is, and names
    the action relative to the declaration's enclosing scopes.

    A hint on no declaration (the regex fallback's, on its ``export`` line), or
    a document whose tokens could not be read, keeps the line after the hint
    and the name the hint gives.

    Args:
        source: The document's text.
        document: Its tokens and scopes, or ``None``.
        hint: The diagnostic's range.
        action_name: The action the diagnostic's data names.

    Returns:
        The 0-based line to insert at, the indent, and the name to write.
    """
    unplaced = (hint.end.line + 1, "", action_name)
    if document is None:
        return unplaced
    tokens = document.tokens
    for index, tok in enumerate(tokens):
        if tok.type != "ACTION":
            continue
        name, after = _read_dotted_name(tokens, index + 1)
        if name is None:
            continue
        first, last = tokens[index + 1], tokens[after - 1]
        start = offset_to_position(first.lexpos, source)
        if start.line > hint.end.line:
            break
        end = offset_to_position(last.lexpos + len(str(last.value)), source)
        if not _overlaps(hint, start, end):
            continue
        end_token = tokens[_declaration_end(tokens, after)]
        end_line = offset_to_position(end_token.lexpos, source).line
        line_start = source.rfind("\n", 0, tok.lexpos) + 1
        before = source[line_start : tok.lexpos]
        indent = before[: len(before) - len(before.lstrip(" \t"))]
        return end_line + 1, indent, _in_scope(action_name, document.scopes[index])
    return unplaced


def _overlaps(hint: lsp.Range, start: lsp.Position, end: lsp.Position) -> bool:
    return (hint.start.line, hint.start.character) <= (end.line, end.character) and (
        start.line,
        start.character,
    ) <= (hint.end.line, hint.end.character)


def _declaration_end(tokens: list, after: int) -> int:
    """The index of an action declaration's last token, given the one after its name.

    That is its body's closing brace when ``=`` and ``{`` follow its header,
    else the header's last token: the name, its parameters' ``)``, or the
    ``)`` of its ``returns (...)``.
    """
    last = after - 1
    following = after
    if following < len(tokens) and tokens[following].type == "LPAREN":
        close = closing_bracket(tokens, following)
        if close is None:
            return last
        last, following = close, close + 1
    if (
        following + 1 < len(tokens)
        and tokens[following].type == "RETURNS"
        and tokens[following + 1].type == "LPAREN"
    ):
        close = closing_bracket(tokens, following + 1)
        if close is None:
            return last
        last, following = close, close + 1
    if (
        following + 1 < len(tokens)
        and tokens[following].type == "EQ"
        and tokens[following + 1].type == "LCB"
    ):
        body_end = closing_bracket(tokens, following + 1)
        if body_end is not None:
            return body_end
    return last


def _in_scope(action_name: str, scopes: Tuple[Scope, ...]) -> str:
    """The action's name as its declaration's scope writes it.

    When the name starts with the enclosing scopes' names joined by dots, the
    rest of it; otherwise the name unchanged (a leaf is already in scope, and
    at top level there is no prefix to take).
    """
    names = [scope.name for scope in scopes if scope.name is not None]
    if not names or len(names) != len(scopes):
        return action_name
    prefix = ".".join(names) + "."
    if action_name.startswith(prefix):
        return action_name[len(prefix) :]
    return action_name


def register(server) -> None:
    """Register the ``textDocument/codeAction`` feature handler."""

    @server.feature(
        lsp.TEXT_DOCUMENT_CODE_ACTION,
        lsp.CodeActionOptions(
            code_action_kinds=[lsp.CodeActionKind.QuickFix],
        ),
    )
    async def code_action(
        params: lsp.CodeActionParams,
    ) -> List[lsp.CodeAction]:
        try:
            uri = params.text_document.uri
            doc = server.workspace.get_text_document(uri)
            source = doc.source or ""
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(
                None,
                compute_code_actions,
                uri,
                source,
                params.context.diagnostics,
            )
        except Exception:
            logger.warning("code_action handler failed", exc_info=True)
            return []
