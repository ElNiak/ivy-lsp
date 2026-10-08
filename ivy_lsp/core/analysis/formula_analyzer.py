"""Extract state variable references from Ivy formula text by tokenization."""

from __future__ import annotations

import logging
import re
from typing import List, Set

logger = logging.getLogger(__name__)

# Tokenizer for formula text: identifiers and dotted paths.
_IDENT_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_.]*")


def extract_state_var_references_text(
    formula_text: str, known_vars: Set[str]
) -> List[str]:
    """Tokenize formula text and match against known state variable names.

    This is the fallback for light mode or when the AST node is unavailable.
    Handles dotted names (e.g. ``frame.ack.sent_pkt``) by matching both the
    full dotted path and each suffix segment.
    """
    if not formula_text or not known_vars:
        return []

    found: list[str] = []
    seen: set[str] = set()

    for m in _IDENT_RE.finditer(formula_text):
        token = m.group()
        # Try full match first
        if token in known_vars and token not in seen:
            seen.add(token)
            found.append(token)
            continue

        # Try suffix segments: "a.b.c" -> check "b.c", "c"
        parts = token.split(".")
        for i in range(1, len(parts)):
            suffix = ".".join(parts[i:])
            if suffix in known_vars and suffix not in seen:
                seen.add(suffix)
                found.append(suffix)

        # Also check each individual part
        for part in parts:
            if part in known_vars and part not in seen:
                seen.add(part)
                found.append(part)

    return found
