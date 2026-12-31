"""Tests for the non-code masking helper and the lint checks that use it.

Three scanners in ``structural_lint`` used to read Ivy comments and ``<<< ... >>>``
native blocks as if they were Ivy code. A native block embeds C++, so its braces,
``//`` comments and string literals all reached scanners that only understand Ivy.
Measured against the 674-file ``protocol-testing`` corpus before the fix: 32 files
carried a spurious ``ivy.syntax.unmatchedBrace`` at Error severity, every one of them
false, and 11 files reported a different ``ivy.action.unguardedWrite`` count because a
``require`` inside a comment or inside embedded C++ was being counted as a guard.

The cases below pin both directions -- the noise stays silent, and a real unmatched
brace is still reported, including one that follows a native block.
"""

from ivy_lsp.core.semantic.readback_input import build_blind_input  # noqa: E402
from ivy_lsp.core.structural_lint import check_structural_issues  # noqa: E402
from ivy_lsp.infra.utils.source_masking import (  # noqa: E402
    blank_quoted_symbols,
    mask_non_code,
)


def _codes(source: str) -> list[str]:
    return [d.code for d in check_structural_issues(source, "f.ivy")]


class TestMaskShape:
    """The mask must be substitutable for the source in a positional scan."""

    def test_length_and_newlines_are_preserved(self):
        src = "#lang ivy1.7\nobject o = {\n  <<< impl\n  int f(){}\n  >>>\n}\n"
        masked = mask_non_code(src)
        assert len(masked) == len(src)
        assert masked.count("\n") == src.count("\n")
        # Same line count means a caller can zip masked lines with real ones.
        assert len(masked.split("\n")) == len(src.split("\n"))

    def test_source_without_comments_or_native_is_unchanged(self):
        src = "#lang ivy1.7\naction a = {\n    x := 1\n}\n"
        # The `#lang` line is a comment by shape, so only the rest must survive.
        assert mask_non_code(src)[12:] == src[12:]


class TestMaskContent:
    def test_native_block_braces_are_blanked(self):
        src = "object o = {\n<<< impl\nint f(){ }\n>>>\n}\n"
        masked = mask_non_code(src)
        assert masked.count("{") == 1
        assert masked.count("}") == 1

    def test_cpp_string_containing_the_terminator(self):
        """A C++ literal holding '>>>' must not close the block early."""
        src = 'object o = {\n<<< impl\nchar *s = ">>>";\nint f(){\n>>>\n}\n'
        masked = mask_non_code(src)
        assert masked.count("{") == 1, "the C++ '{' after the literal leaked through"

    def test_hash_inside_a_native_block_is_not_an_ivy_comment(self):
        """C++ '#include' must not be read as an Ivy comment start."""
        src = "object o = {\n<<< impl\n#include <stdio.h>\nint f(){}\n>>>\n}\n"
        masked = mask_non_code(src)
        assert masked.count("{") == 1
        assert masked.count("}") == 1

    def test_ivy_comment_is_blanked_but_the_newline_survives(self):
        src = "a\n# comment {\nb\n"
        masked = mask_non_code(src)
        assert "{" not in masked
        assert masked.split("\n")[2] == "b"

    def test_unterminated_native_block_masks_to_end_of_input(self):
        """Hiding findings is the safer failure for an every-keystroke check."""
        src = "object o = {\n<<< impl\nint f(){\n"
        assert mask_non_code(src).count("{") == 1


class TestQuotedSymbols:
    """Ivy's lexer reads ``".*?"`` on one line as a symbol, with no escapes."""

    def test_a_comment_or_native_mark_inside_quotes_opens_nothing(self):
        src = 'a := "#"; b := "<<<" }\nc := "x" # gone\n'
        assert mask_non_code(src) == 'a := "#"; b := "<<<" }\nc := "x"       \n'

    def test_a_backslash_does_not_escape_the_closing_quote(self):
        src = 'a := "\\" # "gone"\n'
        assert mask_non_code(src) == 'a := "\\"         \n'

    def test_an_unclosed_quote_is_ordinary_text(self):
        """A quote its line does not close opens nothing, on that line or the next."""
        src = 'a := "x # gone\nb := y" # gone\n'
        assert mask_non_code(src) == 'a := "x       \nb := y"       \n'

    def test_a_quote_inside_a_comment_or_a_native_block_opens_nothing(self):
        src = '# it"s\na := "}" <<< "x" >>> b := "}"\n'
        assert mask_non_code(src) == '      \na := "}"             b := "}"\n'

    def test_quoted_symbols_are_blanked_in_place(self):
        src = 'a := "}"; { b := "{" }\nc := "x }\n'
        blanked = blank_quoted_symbols(mask_non_code(src))
        assert blanked == 'a :=    ; { b :=     }\nc := "x }\n'

    def test_an_empty_quoted_symbol_ends_at_its_second_quote(self):
        blanked = blank_quoted_symbols(mask_non_code('a := ""; { b := "}" }\n'))
        assert blanked == "a :=   ; { b :=     }\n"

    def test_the_read_back_input_keeps_a_quoted_comment_mark_and_what_follows(self):
        src = (
            "#lang ivy1.7\naction a = {\n"
            '    require tag = "#1" & x > 0; # [rfc1:2] It MUST be so\n}\n'
        )
        assert build_blind_input(src, line=2, context_lines=0) == (
            '    require tag = "#1" & x > 0;' + " " * len(" # [rfc1:2] It MUST be so")
        )


class TestBraceCounterStaysSilent:
    def test_unbalanced_cpp_in_a_native_block(self):
        src = (
            "#lang ivy1.7\nobject o = {\n  <<< impl\n"
            '  char *s = "}}}";  // }\n  >>>\n}\n'
        )
        assert "ivy.syntax.unmatchedBrace" not in _codes(src)

    def test_brace_in_an_ivy_comment(self):
        src = "#lang ivy1.7\naction a = {\n    x := 1   # trailing }\n}\n"
        assert "ivy.syntax.unmatchedBrace" not in _codes(src)

    def test_brace_in_a_quoted_symbol(self):
        src = '#lang ivy1.7\nobject o = {\n    after init { m := "{" }\n}\n'
        assert "ivy.syntax.unmatchedBrace" not in _codes(src)


class TestBraceCounterStillFires:
    def test_extra_closing_brace(self):
        src = "#lang ivy1.7\naction a = {\n    x := 1\n}\n}\n"
        assert _codes(src).count("ivy.syntax.unmatchedBrace") == 1

    def test_unclosed_brace(self):
        src = "#lang ivy1.7\naction a = {\n    x := 1\n"
        assert _codes(src).count("ivy.syntax.unmatchedBrace") == 1

    def test_real_imbalance_after_a_native_block(self):
        """The mask must not swallow code that follows the block."""
        src = "#lang ivy1.7\nobject o = {\n  <<< impl\n  int f(){}\n  >>>\n}\n}\n"
        assert _codes(src).count("ivy.syntax.unmatchedBrace") == 1

    def test_a_brace_after_a_quoted_one_is_found_at_its_own_column(self):
        src = '#lang ivy1.7\nattribute a = "{" }\n'
        found = [
            d
            for d in check_structural_issues(src, "f.ivy")
            if d.code == "ivy.syntax.unmatchedBrace"
        ]
        assert [(d.line, d.character) for d in found] == [(1, 18)]


class TestActionBodyScanner:
    def test_a_commented_require_is_not_a_guard(self):
        """This suppressed 14 real findings across 11 corpus files."""
        src = "#lang ivy1.7\naction a = {\n    # require x > 0\n    y := 1\n}\n"
        assert "ivy.action.unguardedWrite" in _codes(src)

    def test_a_real_require_still_guards(self):
        src = "#lang ivy1.7\naction a = {\n    require x > 0;\n    y := 1\n}\n"
        assert "ivy.action.unguardedWrite" not in _codes(src)

    def test_a_quoted_brace_does_not_end_the_body(self):
        src = (
            "#lang ivy1.7\naction a = {\n"
            '    m := "}";\n    require x > 0;\n    y := 1\n}\n'
        )
        assert "ivy.action.unguardedWrite" not in _codes(src)

    def test_a_quoted_opening_brace_does_not_run_the_body_on(self):
        """A body that ran on would take the next action's guard for its own."""
        src = (
            '#lang ivy1.7\naction a = {\n    m := "{"\n}\n'
            "action b = {\n    require x > 0;\n    y := 1\n}\n"
        )
        unguarded = [
            d.line
            for d in check_structural_issues(src, "f.ivy")
            if d.code == "ivy.action.unguardedWrite"
        ]
        assert unguarded == [1]

    def test_a_guard_word_inside_quotes_still_counts_as_a_guard(self):
        """A known limit: only the brace counts read the text without its symbols."""
        src = '#lang ivy1.7\naction a = {\n    m := "# require x"; y := 1\n}\n'
        assert "ivy.action.unguardedWrite" not in _codes(src)


class TestAfterInitScanner:
    def test_a_commented_brace_does_not_close_the_init_block(self):
        """Only a real brace ends the block.

        The scanner used to close on a '}' inside a comment, so every assignment
        below it went unseen and its relation was reported uninitialized.
        """
        src = (
            "#lang ivy1.7\n"
            "relation r(X:t)\n"
            "after init {\n"
            "    # a closing } in prose\n"
            "    r(X) := false\n"
            "}\n"
        )
        assert "ivy.state.missingInit" not in _codes(src)

    def test_a_quoted_brace_does_not_close_the_init_block(self):
        src = (
            "#lang ivy1.7\n"
            "relation r(X:t)\n"
            "after init {\n"
            '    m := "}";\n'
            "    r(X) := false\n"
            "}\n"
        )
        assert "ivy.state.missingInit" not in _codes(src)

    def test_an_assignment_inside_quotes_still_counts(self):
        """A known limit: only the brace counts read the text without its symbols."""
        src = '#lang ivy1.7\nrelation r(X:t)\nafter init { m := "# r := 1" }\n'
        assert "ivy.state.missingInit" not in _codes(src)

    def test_a_real_assignment_counts(self):
        src = (
            "#lang ivy1.7\n"
            "relation r(X:t)\n"
            "after init {\n"
            "    r(X) := false\n"
            "}\n"
        )
        assert "ivy.state.missingInit" not in _codes(src)

    def test_a_missing_assignment_is_still_reported(self):
        src = "#lang ivy1.7\nrelation r(X:t)\nafter init {\n    other := 1\n}\n"
        assert "ivy.state.missingInit" in _codes(src)
