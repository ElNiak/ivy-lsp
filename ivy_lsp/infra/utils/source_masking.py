"""Blank out the spans of Ivy source that are not Ivy code."""

from __future__ import annotations


def mask_non_code(source: str) -> str:
    """Replace Ivy comments and ``<<< ... >>>`` native blocks with spaces.

    The result has the same length and the same newline positions as *source*,
    so a scanner can walk the mask and report offsets, lines and columns
    against the original document without a translation step.

    A native block embeds C++, whose ``//`` comments, string literals and
    braces are not Ivy syntax. Any scanner that counts tokens without skipping
    those spans reads the embedded language as if it were Ivy -- which is why
    this returns a mask rather than a stripped string: callers need the
    positions preserved.

    An unterminated ``<<<`` masks to end of input. That direction is
    deliberate: it hides findings rather than inventing them, which is the
    safer failure for a check that runs on every keystroke.

    Args:
        source: Ivy source text.

    Returns:
        A string of the same length as *source* with every comment and
        native-block character replaced by a space, newlines excepted.
    """
    out = list(source)
    n = len(source)
    i = 0
    while i < n:
        ch = source[i]

        if ch == "#":
            nl = source.find("\n", i)
            end = n if nl == -1 else nl
            for k in range(i, end):
                out[k] = " "
            i = end
            continue

        if ch == "<" and source[i : i + 3] == "<<<":
            j = i + 3
            while j < n:
                if source[j] == '"':
                    # A C++ string literal may contain '>>>', which would
                    # otherwise close the block early.
                    j += 1
                    while j < n and source[j] != '"':
                        if source[j] == "\\":
                            j += 1
                        j += 1
                    j += 1
                elif source[j : j + 3] == ">>>":
                    j += 3
                    break
                else:
                    j += 1
            else:
                j = n
            for k in range(i, min(j, n)):
                if out[k] != "\n":
                    out[k] = " "
            i = j
            continue

        i += 1

    return "".join(out)
