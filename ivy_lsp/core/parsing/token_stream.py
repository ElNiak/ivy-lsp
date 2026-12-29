"""Shared Ivy PLY lexer tokenization.

Single entry point for tokenizing Ivy source with the PLY lexer.
Used by both fallback_scanner (symbol extraction) and
lexer_requirement_extractor (requirement extraction) to avoid
double-tokenizing the same file.

A text Ivy's lexer refuses, or a process without Ivy, is tokenized by pattern
instead (:func:`tokenize_by_pattern`), for the readers that need only the
keywords and the punctuation it knows.
"""

from __future__ import annotations

import copy
import functools
import re
from dataclasses import dataclass, field
from typing import Any, FrozenSet, List, Optional

from ivy_lsp.core.parsing.source_scan import mask_comments_and_native
from ivy_lsp.infra.observability import get_logger

logger = get_logger(__name__)

# The Ivy language version the engine reads every file at, whatever the file's
# own ``#lang`` line says: the parser session pins it, the tokenizer lexes under
# it, and the reserved words are the ones Ivy's lexer reserves at it. Read as
# this module's attribute at each use, so this is the one place it is written.
ENGINE_LANGUAGE_VERSION = "1.7"

# How many reads of a version's reserved words are taken before giving up.
_TABLE_READS = 3


def reserved_words() -> FrozenSet[str]:
    """Return the words Ivy's lexer reserves at the engine's language version.

    Returns:
        ``reserved_words_at(ENGINE_LANGUAGE_VERSION)``, the constant read at
        each call.
    """
    return reserved_words_at(ENGINE_LANGUAGE_VERSION)


@functools.lru_cache(maxsize=None)
def reserved_words_at(version: str) -> FrozenSet[str]:
    """Return the words Ivy's lexer reserves at *version*, read once from Ivy.

    The table is ``ivy.ivy_lexer.reserved`` read inside ``LexerVersion``, which
    rebinds that module global to the version's table and restores what it
    found on exit. The tokenizer enters ``LexerVersion`` without a lock, so
    another thread's exit can restore Ivy's default table ``all_reserved``
    between this read's entry and its look-up; a read that finds that very
    object is taken again. Every ``LexerVersion`` this process enters is at the
    engine's version (compiles run in child processes), so any other table
    found is the version's own.

    Args:
        version: An Ivy language version, such as ``"1.7"``.

    Returns:
        The reserved words.

    Raises:
        RuntimeError: Every read found Ivy's default table.
    """
    import ivy.ivy_lexer as ivy_lexer
    from ivy.ivy_utils import string_version_to_numeric_version

    numeric = string_version_to_numeric_version(version)
    for _ in range(_TABLE_READS):
        with ivy_lexer.LexerVersion(numeric):
            table = ivy_lexer.reserved
        if table is not ivy_lexer.all_reserved:
            return frozenset(table)
    raise RuntimeError(
        f"Ivy's reserved words at {version} were not read: each of {_TABLE_READS} "
        "reads inside LexerVersion found Ivy's default table "
        "(ivy.ivy_lexer.all_reserved), which another thread's LexerVersion exit "
        "restores"
    )


@dataclass
class TokenStream:
    """Result of tokenizing Ivy source with the PLY lexer."""

    tokens: list
    source: str
    filename: str
    lines: List[str] = field(default_factory=list)
    error_info: Optional[dict] = None

    def __post_init__(self):
        """Derive the lines list from source if not provided."""
        if not self.lines:
            self.lines = self.source.split("\n")


def tokenize_ivy(source: str, filename: str = "<string>") -> TokenStream:
    """Tokenize source using the Ivy PLY lexer.

    Lexes at the engine's language version. Returns a TokenStream with
    best-effort tokens (partial on error).
    Raises ImportError if ivy.ivy_lexer is not available.
    """
    from ivy.ivy_lexer import LexerVersion
    from ivy.ivy_lexer import lexer as ivy_lexer
    from ivy.ivy_utils import string_version_to_numeric_version

    lex_copy = copy.copy(ivy_lexer)
    tokens: list = []
    error_info: Optional[dict] = None

    with LexerVersion(string_version_to_numeric_version(ENGINE_LANGUAGE_VERSION)):
        lex_copy.input(source)
        while True:
            try:
                tok = lex_copy.token()
            except Exception as exc:
                line = 1
                lineno = getattr(exc, "lineno", None)
                if lineno is not None:
                    if hasattr(lineno, "line") and isinstance(lineno.line, int):
                        line = lineno.line
                    elif isinstance(lineno, int):
                        line = lineno
                error_info = {"line": line, "message": str(exc)}
                logger.warning(
                    "Lexer error in %s after %d tokens; returning partial results",
                    filename,
                    len(tokens),
                    exc_info=True,
                )
                break
            if tok is None:
                break
            tokens.append(tok)

    return TokenStream(
        tokens=tokens,
        source=source,
        filename=filename,
        error_info=error_info,
    )


# The keywords and marks the requirement reader and ``token_scopes`` act on, by the
# type Ivy's lexer gives each. Any other word is a ``PRESYMBOL``, any other mark a
# type no reader looks for.
_PATTERN_TYPES = {
    **{
        word: word.upper()
        for word in (
            "object isolate class extract module of with action method before "
            "after around implement returns require ensure assume assert if else "
            "while"
        ).split()
    },
    "{": "LCB",
    "}": "RCB",
    "(": "LPAREN",
    ")": "RPAREN",
    "[": "LB",
    "]": "RB",
    ";": "SEMI",
    ":": "COLON",
    ",": "COMMA",
    ".": "DOT",
    "=": "EQ",
    ":=": "ASSIGN",
    "...": "DOTDOTDOT",
}
_PATTERN_TOKEN_RE = re.compile(r'"[^"\n]*"|\w+|\.\.\.|:=|~=|<=|>=|<->|->|[^\w\s]')


@dataclass(frozen=True)
class PatternToken:
    """A token read by pattern, with the fields of Ivy's lexer's tokens.

    Attributes:
        type: The type Ivy's lexer gives the word or mark, where the requirement
            reader needs it.
        value: Its text.
        lineno: Its 1-based line.
        lexpos: Its offset in the source.
    """

    type: str
    value: str
    lineno: int
    lexpos: int


def tokenize_by_pattern(source: str, filename: str = "<string>") -> TokenStream:
    """Tokenize source by a regular expression, without Ivy.

    A comment and a native block give no token. No text is refused, so the whole
    file is read where Ivy's lexer stops at the first character it does not know.

    Args:
        source: The Ivy source text.
        filename: Its path.

    Returns:
        The stream, with no error; its tokens are :class:`PatternToken`.
    """
    tokens = []
    line = 1
    last = 0
    for match in _PATTERN_TOKEN_RE.finditer(mask_comments_and_native(source)):
        line += source.count("\n", last, match.start())
        last = match.start()
        text = match.group()
        kind = _PATTERN_TYPES.get(text)
        if kind is None:
            kind = "PRESYMBOL" if text[0].isalnum() or text[0] in '_"' else "MARK"
        tokens.append(PatternToken(kind, text, line, match.start()))
    return TokenStream(tokens=tokens, source=source, filename=filename)


_CLOSING_TYPES = {"LCB": "RCB", "LPAREN": "RPAREN"}


def closing_bracket(tokens: List[Any], opening: int) -> Optional[int]:
    """Find the token that closes a brace or a parenthesis.

    Because the lexer already handles comments and native blocks, we simply
    count the two brackets' tokens.

    Args:
        tokens: A file's tokens.
        opening: The index of the ``{`` or ``(``.

    Returns:
        The index of the one that closes it, or None when nothing does.
    """
    open_type = tokens[opening].type
    close_type = _CLOSING_TYPES[open_type]
    depth = 0
    for i in range(opening, len(tokens)):
        if tokens[i].type == open_type:
            depth += 1
        elif tokens[i].type == close_type:
            depth -= 1
            if depth == 0:
                return i
    return None
