"""Reserved words are Ivy's lexer's at the engine's version (engine-landing 399).

The engine reads every file at one language version, ``ENGINE_LANGUAGE_VERSION``
(1.7): the parser session pins it, the tokenizer lexes under it, and the reserved
words are Ivy's own table at it, read once inside ``LexerVersion`` (394's R1, R2).
A read that finds Ivy's default table ``all_reserved`` (another thread's exit
restored it) is taken again, a bounded number of times (R2). Navigation's wall and
completion's keyword items read that table (R1, R3), so ``set``, ``field`` and
``for`` are ordinary names, and ``this``, ``init`` and ``action`` stay reserved.
"""

from __future__ import annotations

from types import SimpleNamespace

import ivy.ivy_lexer as ivy_lexer
import ivy.ivy_utils as iu
import pytest
from lsprotocol import types as lsp

from ivy_lsp.core.parsing import token_stream
from ivy_lsp.core.parsing.parser_session import ParserSession
from ivy_lsp.infra.utils.symbol_resolver import is_reserved
from ivy_lsp.lsp.completion import get_completions

# The words Ivy's default table holds that its 1.7 table does not (394's F1).
FREED_AT_1_7 = frozenset(
    {
        "common",
        "debug",
        "field",
        "for",
        "global",
        "match",
        "null",
        "process",
        "set",
        "state",
        "subclass",
        "template",
        "trigger",
        "unprovable",
        "whenfirst",
        "whenlast",
        "whennext",
        "whenprev",
    }
)


def _ivys_table(version: str) -> frozenset:
    """Ivy's reserved words at *version*, read here as Ivy's parser reads them."""
    with ivy_lexer.LexerVersion(iu.string_version_to_numeric_version(version)):
        return frozenset(ivy_lexer.reserved)


class _Entries(ivy_lexer.LexerVersion):
    """``LexerVersion``, counting its entries and recording each one's version."""

    versions: list = []

    def __enter__(self):
        type(self).versions.append(list(self.version))
        return super().__enter__()


class _DefaultFoundOnce(_Entries):
    """Leaves Ivy's default table in place at the first entry only.

    As another thread's ``__exit__`` does when it runs between this entry and
    the read of ``ivy.ivy_lexer.reserved``.
    """

    def __enter__(self):
        entered = super().__enter__()
        if len(type(self).versions) == 1:
            ivy_lexer.reserved = ivy_lexer.all_reserved
        return entered


class _DefaultFoundAlways(_Entries):
    """Leaves Ivy's default table in place at every entry."""

    def __enter__(self):
        entered = super().__enter__()
        ivy_lexer.reserved = ivy_lexer.all_reserved
        return entered


@pytest.fixture
def entries(monkeypatch):
    """Patch ``LexerVersion`` with a recording subclass; the table is read anew."""

    def use(cls):
        cls.versions = []
        monkeypatch.setattr(ivy_lexer, "LexerVersion", cls)
        return cls

    token_stream.reserved_words_at.cache_clear()
    yield use
    token_stream.reserved_words_at.cache_clear()


def _keyword_labels(indexer=None):
    """The labels of the keyword items a general completion with no prefix offers."""
    indexer = indexer or SimpleNamespace(get_symbols_in_scope=lambda filepath: [])
    result = get_completions(
        indexer, "/w/q.ivy", lsp.Position(line=0, character=0), [""]
    )
    return [
        item.label
        for item in result.items
        if item.kind == lsp.CompletionItemKind.Keyword
    ]


class TestTheTable:
    def test_is_ivys_own_table_at_the_engines_version(self):
        assert token_stream.ENGINE_LANGUAGE_VERSION == "1.7"
        assert token_stream.reserved_words() == _ivys_table("1.7")
        assert len(token_stream.reserved_words()) == 102

    def test_leaves_out_exactly_the_words_1_7_frees(self):
        table = token_stream.reserved_words()
        assert frozenset(ivy_lexer.all_reserved) - table == FREED_AT_1_7
        assert table <= frozenset(ivy_lexer.all_reserved)

    def test_set_field_and_for_are_not_reserved(self):
        for word in ("set", "field", "for"):
            assert not is_reserved(word), word

    def test_this_init_and_action_stay_reserved(self):
        for word in ("this", "init", "action"):
            assert is_reserved(word), word

    def test_is_read_once(self, entries):
        recorder = entries(_Entries)
        token_stream.reserved_words()
        token_stream.reserved_words()
        assert recorder.versions == [[1, 7]]

    def test_leaves_ivys_global_as_it_found_it(self):
        found = ivy_lexer.reserved
        token_stream.reserved_words_at.cache_clear()
        token_stream.reserved_words()
        assert ivy_lexer.reserved is found


class TestTheGuard:
    def test_a_read_that_found_the_default_table_is_taken_again(self, entries):
        expected = _ivys_table("1.7")
        recorder = entries(_DefaultFoundOnce)
        assert token_stream.reserved_words() == expected
        assert recorder.versions == [[1, 7], [1, 7]]

    def test_reads_that_always_find_the_default_table_end_in_an_error(self, entries):
        recorder = entries(_DefaultFoundAlways)
        with pytest.raises(RuntimeError, match="all_reserved"):
            token_stream.reserved_words()
        # A few reads, then the error: never an unbounded spin.
        assert recorder.versions == [[1, 7]] * 3


class TestOneVersion:
    """The parser session, the tokenizer and the wall all read the one constant."""

    def test_the_parser_session_pins_it(self, monkeypatch):
        monkeypatch.setattr(token_stream, "ENGINE_LANGUAGE_VERSION", "1.6")
        with ParserSession():
            assert iu.ivy_language_version == "1.6"

    def test_the_tokenizer_lexes_at_it(self, monkeypatch, entries):
        recorder = entries(_Entries)
        monkeypatch.setattr(token_stream, "ENGINE_LANGUAGE_VERSION", "1.6")
        token_stream.tokenize_ivy("type t\n")
        assert recorder.versions == [[1, 6]]

    def test_the_wall_reads_it(self, monkeypatch, entries):
        assert is_reserved("require")
        monkeypatch.setattr(token_stream, "ENGINE_LANGUAGE_VERSION", "1.6")
        # 1.6's lexer frees `require`, which 1.7 reserves.
        assert not is_reserved("require")

    def test_completions_keywords_read_it(self, monkeypatch, entries):
        assert "require" in _keyword_labels()
        monkeypatch.setattr(token_stream, "ENGINE_LANGUAGE_VERSION", "1.6")
        assert "require" not in _keyword_labels()


class TestCompletionsKeywords:
    def test_are_the_reserved_words(self):
        assert sorted(_keyword_labels()) == sorted(_ivys_table("1.7"))

    def test_offer_no_word_1_7_frees(self):
        assert not FREED_AT_1_7 & set(_keyword_labels())
