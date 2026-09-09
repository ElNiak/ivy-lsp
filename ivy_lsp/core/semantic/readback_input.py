"""Build the deliberately restricted input a blind read-back auditor sees.

Prove2Me's auditor is handed the formal declaration and its dependent
definitions and never the informal statement, because an auditor who has seen
the requirement anchors on it and rationalises the formalisation.

Blindness is weaker here than in that setting. The requirement's *pointer*
(``# [rfc4271:4.2]``) sits in a comment on the annotated line, and the RFC
text is in the model's training data. Masking comments closes the first leak;
the auditor prompt and its restricted tool set address the second. Neither
eliminates it -- this is a transfer caveat, not a solved problem.
"""

from __future__ import annotations

from ivy_lsp.core.semantic.rfc_annotations import _annotated_code
from ivy_lsp.infra.utils.source_masking import mask_non_code


def build_blind_input(source: str, line: int, context_lines: int = 12) -> str:
    """The masked code around *line*, with every comment removed.

    Args:
        source: Full text of the ``.ivy`` file.
        line: 0-based line index of the annotation.
        context_lines: How many masked lines of surrounding context to include
            on each side, so the auditor can resolve identifiers.

    Returns:
        Comment-free Ivy source. Returns "" in two distinct cases: *line* is
        out of range, or the annotated line has no attributable code -- e.g.
        a standalone section-header comment followed by a blank line, with
        no code line beneath it to describe.
    """
    raw = source.split("\n")
    masked = mask_non_code(source).split("\n")
    if line < 0 or line >= len(masked):
        return ""
    if not _annotated_code(raw, masked, line).strip():
        return ""
    start = max(0, line - context_lines)
    end = min(len(masked), line + context_lines + 1)
    window = [text for text in masked[start:end] if text.strip()]
    return "\n".join(window)
