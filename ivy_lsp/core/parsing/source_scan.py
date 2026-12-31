"""Scan Ivy source text past ``#`` comments and ``<<< ... >>>`` native code.

Neither a comment nor native code is Ivy: a brace or a ``call`` written in one
is not Ivy's. The brace matcher and the masking below skip both by the same
rules, so the light-mode requirement extractor and the reference extractor
read the same text as code. Both step over a quoted symbol whole: a brace, a
``#`` or a ``<<<`` written in one is its text.
"""

from __future__ import annotations

import re
from typing import Optional

from ivy_lsp.infra.utils.source_masking import _QUOTED_SYMBOL_RE

# Where a comment or a native block may start, or a whole quoted symbol, inside
# which neither does.
_INERT_START_RE = re.compile(rf"{_QUOTED_SYMBOL_RE.pattern}|#|<<<")
# What the brace matcher acts on: a brace, where a comment or native block starts,
# or a whole quoted symbol, inside which none of these counts.
_BRACE_SCAN_RE = re.compile(rf"{_QUOTED_SYMBOL_RE.pattern}|[{{}}#]|<<<")
# What ends a native block, or opens a C++ string literal inside one.
_NATIVE_SCAN_RE = re.compile(r'"|>>>')
# A whole C++ string literal, on one line as C++ has it; an escaped character never
# closes it. A quote that opens none is a character's (``'"'``).
_CPP_STRING_RE = re.compile(r'"(?:[^"\\\n]|\\.)*"')


def _past_inert(source: str, i: int) -> int:
    """Return the offset just past the comment or native block starting at *i*.

    A comment runs to its line's end, the newline included. A native block runs
    to its closing ``>>>``; a ``>>>`` inside a C++ string literal does not close
    it.

    Args:
        source: The Ivy source text.
        i: An offset into *source*.

    Returns:
        *i* itself when neither starts there, and ``len(source)`` when one runs
        unterminated to the end of the text.
    """
    # Skip Ivy line comments
    if source[i] == "#":
        nl = source.find("\n", i)
        return len(source) if nl == -1 else nl + 1
    # Skip native code blocks: <<< ... >>>
    # Must skip C++ string literals that might contain >>>
    if source.startswith("<<<", i):
        j = i + 3
        while True:
            match = _NATIVE_SCAN_RE.search(source, j)
            if match is None:
                return len(source)  # unterminated native block
            if match.group() == ">>>":
                return match.end()
            # Skip C++ string literal
            literal = _CPP_STRING_RE.match(source, match.start())
            j = match.end() if literal is None else literal.end()
    return i


def find_matching_brace(source: str, open_pos: int) -> Optional[int]:
    """Find the position of the matching closing brace.

    Braces inside Ivy line comments (``#``) and native code blocks
    (``<<<`` ... ``>>>``), which may contain C++ braces, do not affect the depth
    counter, and neither do those inside a quoted symbol.

    Args:
        source: The Ivy source text.
        open_pos: The offset of an opening ``{``.

    Returns:
        The offset of the matching ``}``, or None if it is unmatched.
    """
    depth = 1
    i = open_pos + 1

    while True:
        match = _BRACE_SCAN_RE.search(source, i)
        if match is None:
            return None
        i = match.start()
        ch = source[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        elif ch == '"':
            i = match.end()
            continue
        else:
            i = _past_inert(source, i)
            continue
        i += 1


def mask_comments_and_native(source: str) -> str:
    """Return *source* with every comment and native block blanked out.

    Each of their characters but a newline becomes a space, so every offset and
    every line number of the result is the source's own. A quoted symbol is kept
    as written.

    Args:
        source: The Ivy source text.

    Returns:
        The text, with only Ivy code left visible.
    """
    pieces = []
    last = 0
    while True:
        match = _INERT_START_RE.search(source, last)
        if match is None:
            break
        if match.group().startswith('"'):
            pieces.append(source[last : match.end()])
            last = match.end()
            continue
        end = _past_inert(source, match.start())
        pieces.append(source[last : match.start()])
        lines = source[match.start() : end].split("\n")
        pieces.append("\n".join(" " * len(line) for line in lines))
        last = end
    pieces.append(source[last:])
    return "".join(pieces)
