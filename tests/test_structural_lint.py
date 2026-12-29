"""Tests for shared structural lint checks."""

from types import SimpleNamespace

import pytest

from ivy_lsp.core.structural_lint import (
    check_commented_out_requires,
    check_duplicate_tags,
    check_lowercase_params,
    check_structural_issues,
    check_unresolved_includes_raw,
)


def test_missing_lang_header():
    source = "type t\n"
    issues = check_structural_issues(source, "/fake/test.ivy")
    msgs = [i.message for i in issues]
    assert any("Missing" in m and "#lang" in m for m in msgs)


def test_valid_lang_header_no_warning():
    source = "#lang ivy1.7\ntype t\n"
    issues = check_structural_issues(source, "/fake/test.ivy")
    msgs = [i.message for i in issues]
    assert not any("#lang" in m for m in msgs)


def test_unmatched_closing_brace():
    source = "#lang ivy1.7\n}\n"
    issues = check_structural_issues(source, "/fake/test.ivy")
    msgs = [i.message for i in issues]
    assert any("closing brace" in m.lower() for m in msgs)


def test_unmatched_opening_brace():
    source = "#lang ivy1.7\nobject foo = {\n"
    issues = check_structural_issues(source, "/fake/test.ivy")
    msgs = [i.message for i in issues]
    assert any("opening brace" in m.lower() or "unclosed" in m.lower() for m in msgs)


def test_balanced_braces_no_issue():
    source = "#lang ivy1.7\nobject foo = {\n  type t\n}\n"
    issues = check_structural_issues(source, "/fake/test.ivy")
    msgs = [i.message for i in issues]
    assert not any("brace" in m.lower() for m in msgs)


def test_near_miss_include_suggestion():
    source = "#lang ivy1.7\ninclude ivy_quic_shim_client_example_ext\n"
    known_basenames = {
        "ivy_quic_shim_client_ext_example": [
            "/fake/ivy_quic_shim_client_ext_example.ivy"
        ],
        "quic_types": ["/fake/quic_types.ivy"],
    }

    def resolver(name, from_file):
        if name in known_basenames:
            return known_basenames[name][0]
        return None

    issues = check_unresolved_includes_raw(
        source,
        "/fake/test.ivy",
        resolve_callback=resolver,
        workspace_modules=lambda: known_basenames,
    )
    near_miss = [i for i in issues if i.code == "ivy.include.nearMiss"]
    assert len(near_miss) == 1
    assert "ivy_quic_shim_client_ext_example" in near_miss[0].message


def test_no_near_miss_when_no_close_match():
    source = "#lang ivy1.7\ninclude completely_unknown_module\n"
    known_basenames = {
        "quic_types": ["/fake/quic_types.ivy"],
    }

    def resolver(name, from_file):
        return None

    issues = check_unresolved_includes_raw(
        source,
        "/fake/test.ivy",
        resolve_callback=resolver,
        workspace_modules=lambda: known_basenames,
    )
    near_miss = [i for i in issues if i.code == "ivy.include.nearMiss"]
    assert len(near_miss) == 0
    unresolved = [i for i in issues if i.code == "ivy.module.unresolvedInclude"]
    assert len(unresolved) == 1


# --- D3: Duplicate tag tests ---


def test_duplicate_tag_detected():
    source = (
        "#lang ivy1.7\n"
        "object foo = {  # tag = 15\n"
        "    variant this of tp = struct { val : nat }\n"
        "}\n"
        "object bar = {  # tag = 15\n"
        "    variant this of tp = struct { val : nat }\n"
        "}\n"
    )
    issues = check_duplicate_tags(source, "/fake/tp.ivy")
    dupes = [i for i in issues if i.code == "ivy.type.duplicateTag"]
    assert len(dupes) >= 1
    assert "15" in dupes[0].message


def test_placeholder_tag_flagged():
    source = (
        "#lang ivy1.7\n"
        "object unknown = {  # tag = x\n"
        "    variant this of tp = struct { val : nat }\n"
        "}\n"
    )
    issues = check_duplicate_tags(source, "/fake/tp.ivy")
    placeholders = [i for i in issues if "placeholder" in i.message.lower()]
    assert len(placeholders) == 1
    assert placeholders[0].code == "ivy.type.placeholderTag"


def test_unique_tags_no_issue():
    source = (
        "#lang ivy1.7\n"
        "object foo = {  # tag = 0\n"
        "    variant this of tp = struct { val : nat }\n"
        "}\n"
        "object bar = {  # tag = 1\n"
        "    variant this of tp = struct { val : nat }\n"
        "}\n"
    )
    issues = check_duplicate_tags(source, "/fake/tp.ivy")
    dupes = [i for i in issues if i.code == "ivy.type.duplicateTag"]
    assert len(dupes) == 0


# --- D4: Commented-out require tests ---


def test_commented_require_detected():
    source = (
        "#lang ivy1.7\n"
        "before foo {\n"
        "    require x > 0;\n"
        "    # require y > 0;\n"
        "    # require z > 0;\n"
        "}\n"
    )
    issues = check_commented_out_requires(source, "/fake/test.ivy")
    commented = [i for i in issues if i.code == "ivy.require.commentedOut"]
    assert len(commented) == 2


def test_no_false_positive_on_regular_comment():
    source = (
        "#lang ivy1.7\n"
        "# This is a regular comment\n"
        "# See the requirements document\n"
        "before foo {\n"
        "    require x > 0;\n"
        "}\n"
    )
    issues = check_commented_out_requires(source, "/fake/test.ivy")
    commented = [i for i in issues if i.code == "ivy.require.commentedOut"]
    assert len(commented) == 0


def test_intentional_comment_suppressed():
    from lsprotocol import types as lsp

    source = (
        "#lang ivy1.7\n"
        "# TODO: re-enable this\n"
        "# require x > 0;\n"
        "before foo {\n"
        "    require y > 0;\n"
        "}\n"
    )
    issues = check_commented_out_requires(source, "/fake/test.ivy")
    commented = [i for i in issues if i.code == "ivy.require.commentedOut"]
    assert all(
        c.severity in (lsp.DiagnosticSeverity.Hint, lsp.DiagnosticSeverity.Information)
        for c in commented
    )


# --- D5: Lowercase parameter tests ---


def test_lowercase_relation_param_flagged():
    from lsprotocol import types as lsp

    source = "#lang ivy1.7\n\nrelation connected(src:cid, dst:cid)\n"
    issues = check_lowercase_params(source, "/fake/test.ivy")
    assert len(issues) == 2
    assert issues[0].severity == lsp.DiagnosticSeverity.Error
    assert "src" in issues[0].message
    assert "dst" in issues[1].message


def test_uppercase_relation_param_accepted():
    source = "#lang ivy1.7\n\nrelation connected(Src:cid, Dst:cid)\n"
    issues = check_lowercase_params(source, "/fake/test.ivy")
    assert len(issues) == 0


def test_lowercase_function_param_flagged():
    source = "#lang ivy1.7\n\nfunction count(x:nat) : nat\n"
    issues = check_lowercase_params(source, "/fake/test.ivy")
    assert len(issues) == 1
    assert "x" in issues[0].message


def test_action_lowercase_param_not_flagged():
    source = "#lang ivy1.7\n\naction send(src:cid, dst:cid)\n"
    issues = check_lowercase_params(source, "/fake/test.ivy")
    assert len(issues) == 0


def test_relation_no_params_not_flagged():
    source = "#lang ivy1.7\n\nrelation connected\n"
    issues = check_lowercase_params(source, "/fake/test.ivy")
    assert len(issues) == 0


def test_mixed_case_params():
    source = "#lang ivy1.7\n\nrelation link(X:node, y:node)\n"
    issues = check_lowercase_params(source, "/fake/test.ivy")
    assert len(issues) == 1
    assert "y" in issues[0].message


# --- Task 7: param-name-style (now ivy.declaration.lowercaseParam) ---


def test_param_name_collision_lowercase_multi_char():
    source = "#lang ivy1.7\nrelation update_processed(src:bgp_id, dst:bgp_id)\n"
    issues = check_lowercase_params(source, "/fake/test.ivy")
    codes = [i.code for i in issues]
    assert "ivy.declaration.lowercaseParam" in codes


def test_param_name_single_letter_ok():
    source = "#lang ivy1.7\nrelation conn_seen(C:cid)\n"
    issues = check_lowercase_params(source, "/fake/test.ivy")
    codes = [i.code for i in issues]
    assert "ivy.declaration.lowercaseParam" not in codes


def test_param_name_function_declaration():
    source = "#lang ivy1.7\nfunction getsock(addr:ip.addr) : net.socket\n"
    issues = check_lowercase_params(source, "/fake/test.ivy")
    codes = [i.code for i in issues]
    assert "ivy.declaration.lowercaseParam" in codes


def test_param_name_in_comment_ignored():
    source = "#lang ivy1.7\n# relation foo(src:bar)\n"
    issues = check_lowercase_params(source, "/fake/test.ivy")
    codes = [i.code for i in issues]
    assert "ivy.declaration.lowercaseParam" not in codes


# --- Task 8: missing-init (now ivy.state.missingInit) ---


def test_missing_after_init_relation():
    source = "#lang ivy1.7\nrelation conn_seen(C:cid)\n"
    issues = check_structural_issues(source, "/fake/test.ivy")
    codes = [i.code for i in issues]
    assert "ivy.state.missingInit" in codes


def test_relation_with_after_init_ok():
    source = (
        "#lang ivy1.7\nrelation conn_seen(C:cid)\n"
        "after init {\n    conn_seen(C) := false;\n}\n"
    )
    issues = check_structural_issues(source, "/fake/test.ivy")
    codes = [i.code for i in issues]
    assert "ivy.state.missingInit" not in codes


def test_missing_after_init_function():
    source = "#lang ivy1.7\nfunction last_pkt(C:cid) : nat\n"
    issues = check_structural_issues(source, "/fake/test.ivy")
    codes = [i.code for i in issues]
    assert "ivy.state.missingInit" in codes


def test_type_declaration_no_init_needed():
    source = "#lang ivy1.7\ntype packet_id\n"
    issues = check_structural_issues(source, "/fake/test.ivy")
    codes = [i.code for i in issues]
    assert "ivy.state.missingInit" not in codes


# --- Task 9: empty-init, duplicate-decl, unguarded-action (canonical names) ---


def test_empty_after_init_block():
    source = "#lang ivy1.7\nrelation foo(C:cid)\nafter init {\n}\n"
    issues = check_structural_issues(source, "/fake/test.ivy")
    codes = [i.code for i in issues]
    assert "ivy.state.emptyInit" in codes


def test_nonempty_after_init_ok():
    source = (
        "#lang ivy1.7\nrelation foo(C:cid)\nafter init {\n    foo(C) := false;\n}\n"
    )
    issues = check_structural_issues(source, "/fake/test.ivy")
    codes = [i.code for i in issues]
    assert "ivy.state.emptyInit" not in codes


@pytest.mark.parametrize(
    "line",
    [
        "# after init { }",
        "<<< after init { } >>>",
        'attribute a = "after init { }"',
    ],
    ids=["comment", "native", "quoted"],
)
def test_an_empty_after_init_that_is_not_code_is_not_reported(line):
    issues = check_structural_issues(f"#lang ivy1.7\n{line}\n", "/fake/test.ivy")
    assert "ivy.state.emptyInit" not in [i.code for i in issues]


def test_an_empty_after_init_below_one_in_a_comment_is_reported_at_its_own_line():
    source = "#lang ivy1.7\n# after init {\nafter init {\n}\n"
    issues = check_structural_issues(source, "/fake/test.ivy")
    assert [i.line for i in issues if i.code == "ivy.state.emptyInit"] == [2]


@pytest.mark.parametrize("between", ["# nothing yet", "<<< int i; >>>"])
def test_an_empty_after_init_with_no_code_before_its_brace_is_reported(between):
    source = f"#lang ivy1.7\nafter init {between}\n{{\n}}\n"
    issues = check_structural_issues(source, "/fake/test.ivy")
    assert [i.line for i in issues if i.code == "ivy.state.emptyInit"] == [1]


@pytest.mark.parametrize("body", ["# nothing to set", "# a } here", "<<< int i; >>>"])
def test_an_after_init_block_holding_only_a_comment_or_native_code_is_not_empty(body):
    source = f"#lang ivy1.7\nafter init {{\n    {body}\n}}\n"
    issues = check_structural_issues(source, "/fake/test.ivy")
    assert "ivy.state.emptyInit" not in [i.code for i in issues]


def test_a_quoted_after_init_starts_no_init_block():
    source = (
        "#lang ivy1.7\nrelation r(X:t)\naction a = {\n"
        '    m := "after init";\n    r(X) := false\n}\n'
    )
    issues = check_structural_issues(source, "/fake/test.ivy")
    assert "ivy.state.missingInit" in [i.code for i in issues]


def test_duplicate_declaration_same_file():
    source = "#lang ivy1.7\nrelation foo(C:cid)\nrelation foo(C:cid)\n"
    issues = check_structural_issues(source, "/fake/test.ivy")
    codes = [i.code for i in issues]
    assert "ivy.naming.duplicateDecl" in codes


def test_no_duplicate_different_names():
    source = "#lang ivy1.7\nrelation foo(C:cid)\nrelation bar(C:cid)\n"
    issues = check_structural_issues(source, "/fake/test.ivy")
    codes = [i.code for i in issues]
    assert "ivy.naming.duplicateDecl" not in codes


def test_unguarded_action():
    source = "#lang ivy1.7\naction send(S:cid) = {\n    sent(S) := true;\n}\n"
    issues = check_structural_issues(source, "/fake/test.ivy")
    codes = [i.code for i in issues]
    assert "ivy.action.unguardedWrite" in codes


def test_guarded_action_ok():
    source = (
        "#lang ivy1.7\naction send(S:cid) = {\n"
        "    require connected(S);\n    sent(S) := true;\n}\n"
    )
    issues = check_structural_issues(source, "/fake/test.ivy")
    codes = [i.code for i in issues]
    assert "ivy.action.unguardedWrite" not in codes


# --- Phase 5 cluster B: precise-range assertions per emit site ---


def _diag_by_code(issues, code):
    """Return the first diagnostic with the given code, or None."""
    for d in issues:
        if d.code == code:
            return d
    return None


def test_range_precision_empty_init():
    source = "#lang ivy1.7\nrelation foo(C:cid)\nafter init {\n}\n"
    issues = check_structural_issues(source, "/fake/test.ivy")
    d = _diag_by_code(issues, "ivy.state.emptyInit")
    assert d is not None
    assert d.line == 2
    assert d.character == 0  # "after" starts at column 0
    assert d.end_character is not None
    assert d.end_character > d.character


def test_range_precision_duplicate_decl():
    source = "#lang ivy1.7\nrelation foo(C:cid)\nrelation foo(C:cid)\n"
    issues = check_structural_issues(source, "/fake/test.ivy")
    d = _diag_by_code(issues, "ivy.naming.duplicateDecl")
    assert d is not None
    assert d.line == 2
    # Second `foo` starts at column 9 of "relation foo(C:cid)"
    assert d.character == len("relation ")
    assert d.end_character == d.character + len("foo")


def test_range_precision_unguarded_write():
    source = "#lang ivy1.7\naction send(S:cid) = {\n    sent(S) := true;\n}\n"
    issues = check_structural_issues(source, "/fake/test.ivy")
    d = _diag_by_code(issues, "ivy.action.unguardedWrite")
    assert d is not None
    assert d.line == 1
    assert d.character == 0
    assert d.end_character is not None
    # Header span ends before the `{`; should be roughly len("action send(S:cid) =")
    assert d.end_character > d.character
    assert d.end_character <= len("action send(S:cid) = ")


def test_range_precision_unresolved_include():
    source = "#lang ivy1.7\ninclude completely_unknown_module\n"

    def resolver(name, from_file):
        return None

    issues = check_unresolved_includes_raw(
        source,
        "/fake/test.ivy",
        resolve_callback=resolver,
    )
    d = _diag_by_code(issues, "ivy.module.unresolvedInclude")
    assert d is not None
    assert d.line == 1
    assert d.character == len("include ")
    assert d.end_character == d.character + len("completely_unknown_module")


def test_range_precision_near_miss_include():
    source = "#lang ivy1.7\ninclude ivy_quic_shim_client_example_ext\n"
    known_basenames = {
        "ivy_quic_shim_client_ext_example": [
            "/fake/ivy_quic_shim_client_ext_example.ivy"
        ],
    }

    def resolver(name, from_file):
        return None

    issues = check_unresolved_includes_raw(
        source,
        "/fake/test.ivy",
        resolve_callback=resolver,
        workspace_modules=lambda: known_basenames,
    )
    d = _diag_by_code(issues, "ivy.include.nearMiss")
    assert d is not None
    assert d.line == 1
    assert d.character == len("include ")
    assert d.end_character == d.character + len("ivy_quic_shim_client_example_ext")


def test_range_precision_placeholder_tag():
    source = (
        "#lang ivy1.7\n"
        "object unknown = {  # tag = x\n"
        "    variant this of tp = struct { val : nat }\n"
        "}\n"
    )
    issues = check_duplicate_tags(source, "/fake/tp.ivy")
    d = _diag_by_code(issues, "ivy.type.placeholderTag")
    assert d is not None
    assert d.line == 1
    # "x" is the last char of "object unknown = {  # tag = x"
    line_text = source.splitlines()[1]
    assert d.character == line_text.index("= x") + 2
    assert d.end_character == d.character + 1


def test_range_precision_duplicate_tag():
    source = (
        "#lang ivy1.7\n"
        "object foo = {  # tag = 15\n"
        "    variant this of tp = struct { val : nat }\n"
        "}\n"
        "object bar = {  # tag = 15\n"
        "    variant this of tp = struct { val : nat }\n"
        "}\n"
    )
    issues = check_duplicate_tags(source, "/fake/tp.ivy")
    d = _diag_by_code(issues, "ivy.type.duplicateTag")
    assert d is not None
    assert d.line == 4  # second "tag = 15" line
    line_text = source.splitlines()[4]
    assert d.character == line_text.index("= 15") + 2
    assert d.end_character == d.character + 2


def test_range_precision_lowercase_param_single_line():
    from ivy_lsp.core.structural_lint import check_lowercase_params

    source = "#lang ivy1.7\nrelation connected(src:cid, dst:cid)\n"
    issues = check_lowercase_params(source, "/fake/test.ivy")
    src_d = next(i for i in issues if "src" in i.message)
    dst_d = next(i for i in issues if "dst" in i.message)
    line_text = source.splitlines()[1]
    assert src_d.line == 1
    assert src_d.character == line_text.index("src")
    assert src_d.end_character == src_d.character + 3
    assert dst_d.line == 1
    assert dst_d.character == line_text.index("dst")
    assert dst_d.end_character == dst_d.character + 3


def test_range_precision_lowercase_param_multi_line():
    """Param list spanning multiple lines: column tracking must follow newlines."""
    from ivy_lsp.core.structural_lint import check_lowercase_params

    source = "#lang ivy1.7\nrelation linked(\n    src:cid,\n    dst:cid\n)\n"
    issues = check_lowercase_params(source, "/fake/test.ivy")
    src_d = next(i for i in issues if "src" in i.message)
    dst_d = next(i for i in issues if "dst" in i.message)
    # `src` is on line 2 at column 4; `dst` is on line 3 at column 4
    assert src_d.line == 2
    assert src_d.character == 4
    assert src_d.end_character == 7
    assert dst_d.line == 3
    assert dst_d.character == 4
    assert dst_d.end_character == 7


def test_range_precision_commented_out_require():
    source = "#lang ivy1.7\n" "before foo {\n" "    # require y > 0;\n" "}\n"
    issues = check_commented_out_requires(source, "/fake/test.ivy")
    d = _diag_by_code(issues, "ivy.require.commentedOut")
    assert d is not None
    assert d.line == 2
    # Line is "    # require y > 0;": "require" starts at column 6
    line_text = source.splitlines()[2]
    assert d.character == line_text.index("require")
    assert d.end_character == d.character + len("require")


# --- Phase 5 cluster B: line-only sites stay line-only by design ---


def test_line_only_missing_lang_header_no_regression():
    """Line-only fallback site: no token to span; diagnostic still fires."""
    source = "type t\n"
    issues = check_structural_issues(source, "/fake/test.ivy")
    d = _diag_by_code(issues, "ivy.syntax.missingLangHeader")
    assert d is not None
    # No precise end_character set; falls through to _DEFAULT_END_COLUMN at to_lsp().
    assert d.end_character is None


def test_unmatched_closing_brace_carries_offending_col():
    """Simplify D: closing-brace site emits precise (col, col+1) range and data."""
    source = "#lang ivy1.7\n}\n"
    issues = check_structural_issues(source, "/fake/test.ivy")
    d = _diag_by_code(issues, "ivy.syntax.unmatchedBrace")
    assert d is not None
    assert d.line == 1
    assert d.character == 0
    assert d.end_character == 1
    assert d.data == {"offending_col": 0}


def test_unmatched_opening_brace_carries_unclosed_count():
    """Simplify D: opening-brace site is line-only but sets data['unclosed_count']."""
    source = "#lang ivy1.7\nobject foo = {\nobject bar = {\n"
    issues = check_structural_issues(source, "/fake/test.ivy")
    d = _diag_by_code(issues, "ivy.syntax.unmatchedBrace")
    assert d is not None
    assert "opening" in d.message.lower()
    assert d.data == {"unclosed_count": 2}
    # Line-only by design: no source token to span (which `{` was the
    # offending one is ambiguous when multiple are unclosed).
    assert d.end_character is None


def test_line_only_missing_init_no_regression():
    """Line-only fallback site: diagnostic flags absence of init."""
    source = "#lang ivy1.7\nrelation conn_seen(C:cid)\n"
    issues = check_structural_issues(source, "/fake/test.ivy")
    d = _diag_by_code(issues, "ivy.state.missingInit")
    assert d is not None
    assert d.end_character is None


class TestIndentedDeclarations:
    """A relation inside an object is still mutable state that needs init.

    The two declaration regexes were both anchored at column zero, but only one
    of them should be. `_MUTABLE_RE` asks "is this name assigned in some `after
    init`", a question that does not depend on scope, and the anchor hid 13
    declarations across the corpus. `_TOP_DECL_RE` asks "is this name declared
    twice", which is only sound within one namespace -- see the sibling class.
    """

    def test_indented_relation_is_reported_uninitialized(self):
        source = "#lang ivy1.7\nobject o = {\n    relation r(X:t)\n}\n"
        d = _diag_by_code(
            check_structural_issues(source, "/fake/test.ivy"), "ivy.state.missingInit"
        )
        assert d is not None
        assert "'r'" in d.message

    def test_indented_relation_initialised_in_after_init_is_silent(self):
        source = (
            "#lang ivy1.7\n"
            "object o = {\n"
            "    relation r(X:t)\n"
            "    after init {\n"
            "        r(X) := false\n"
            "    }\n"
            "}\n"
        )
        issues = check_structural_issues(source, "/fake/test.ivy")
        assert _diag_by_code(issues, "ivy.state.missingInit") is None


class TestDuplicateDeclScopeAnchor:
    """The column-zero anchor on `_TOP_DECL_RE` is the scope test.

    `seen_decls` compares bare names, so it is only sound where names share a
    namespace. Allowing indentation took this from 4 findings to 111 across 25
    corpus files: `type this` inside sibling objects is idiomatic Ivy, not a
    redeclaration. This pins the behaviour so the anchor is not "fixed" away
    without adding scope tracking first.
    """

    def test_same_name_in_sibling_objects_is_not_a_duplicate(self):
        source = (
            "#lang ivy1.7\n"
            "object a = {\n"
            "    type this\n"
            "}\n"
            "object b = {\n"
            "    type this\n"
            "}\n"
        )
        issues = check_structural_issues(source, "/fake/test.ivy")
        assert _diag_by_code(issues, "ivy.naming.duplicateDecl") is None

    def test_a_real_top_level_duplicate_still_fires(self):
        source = "#lang ivy1.7\ntype foo\ntype foo\n"
        issues = check_structural_issues(source, "/fake/test.ivy")
        assert _diag_by_code(issues, "ivy.naming.duplicateDecl") is not None


class TestDuplicateIncludes:
    """A repeated include is inert, which is exactly why it needs reporting.

    Ivy's parser skips a module already in the include stack, so the second
    line neither errors nor does anything. Nothing else in the toolchain tells
    the author it is dead. One real instance exists in the corpus.
    """

    def test_repeated_include_is_flagged_on_the_second_occurrence(self):
        from ivy_lsp.core.structural_lint import check_duplicate_includes

        source = "#lang ivy1.7\ninclude quic_time\ninclude order\ninclude quic_time\n"
        diags = check_duplicate_includes(source, "/fake/test.ivy")
        assert len(diags) == 1
        assert diags[0].code == "ivy.module.duplicateInclude"
        # Anchored on the redundant line (0-based 3), not the working one.
        assert diags[0].line == 3
        assert "line 2" in diags[0].message

    def test_distinct_includes_are_silent(self):
        from ivy_lsp.core.structural_lint import check_duplicate_includes

        source = "#lang ivy1.7\ninclude quic_time\ninclude order\n"
        assert check_duplicate_includes(source, "/fake/test.ivy") == []

    def test_a_commented_include_is_not_a_duplicate(self):
        from ivy_lsp.core.structural_lint import check_duplicate_includes

        source = "#lang ivy1.7\ninclude quic_time\n# include quic_time\n"
        assert check_duplicate_includes(source, "/fake/test.ivy") == []

    def test_a_quoted_native_block_mark_hides_no_repeat(self):
        from ivy_lsp.core.structural_lint import check_duplicate_includes

        source = (
            "#lang ivy1.7\ninclude quic_time\n"
            'attribute a = "<<<"\ninclude quic_time\n'
        )
        diags = check_duplicate_includes(source, "/fake/test.ivy")
        assert [d.line for d in diags] == [3]


class TestIncludeNearMiss:
    """`ivy.include.nearMiss` needed an input, not a producer.

    The search for a close name was written and reachable, but every caller passed
    no names to it, so the suggestion branch could never be taken and the code
    was registered-but-unproducible. Both surfaces now pass what the include
    resolver knows.
    """

    @staticmethod
    def _unresolvable(_name, _from_file):
        return None

    MODULES = {"quic_time"}

    def test_a_misspelled_include_suggests_the_real_file(self):
        from ivy_lsp.core.structural_lint import check_unresolved_includes_raw

        diags = check_unresolved_includes_raw(
            "#lang ivy1.7\ninclude quic_tyme\n",
            "f.ivy",
            self._unresolvable,
            lambda: self.MODULES,
        )
        assert len(diags) == 1
        assert diags[0].code == "ivy.include.nearMiss"
        assert "quic_time" in diags[0].message

    def test_an_unrecognisable_include_gets_no_invented_suggestion(self):
        from ivy_lsp.core.structural_lint import check_unresolved_includes_raw

        diags = check_unresolved_includes_raw(
            "#lang ivy1.7\ninclude zzzz_nothing_like_this\n",
            "f.ivy",
            self._unresolvable,
            lambda: self.MODULES,
        )
        assert len(diags) == 1
        assert diags[0].code == "ivy.module.unresolvedInclude"

    def test_without_the_names_it_falls_back(self):
        """A resolver answering ``None`` for everything flags an unresolved include.

        With no module names there is no near-miss to suggest, so the plain
        ``ivy.module.unresolvedInclude`` diagnostic is what remains; the
        near-miss case is pinned beside it by the strict-``None`` test below.
        """
        from ivy_lsp.core.structural_lint import check_unresolved_includes_raw

        diags = check_unresolved_includes_raw(
            "#lang ivy1.7\ninclude quic_tyme\n", "f.ivy", self._unresolvable
        )
        assert diags[0].code == "ivy.module.unresolvedInclude"

    def test_near_miss_still_fires_after_a_strict_none(self):
        """A resolver's ``None`` is the question the near-miss answers."""
        from ivy_lsp.core.structural_lint import check_unresolved_includes_raw

        calls = []

        def strict(name, from_file):
            calls.append(name)
            return None

        diags = check_unresolved_includes_raw(
            "#lang ivy1.7\ninclude quic_tyme\n", "f.ivy", strict, lambda: self.MODULES
        )
        assert calls == ["quic_tyme"]
        assert [d.code for d in diags] == ["ivy.include.nearMiss"]

    def test_the_mcp_context_hands_its_resolvers_modules_to_the_near_miss(self):
        """``ToolContext.check_structural_issues`` passes the names through.

        A context that dropped the names (or passed none) would report
        the plain unresolved include and the suggestion would be unreachable
        on the MCP surface.
        """
        from ivy_lsp.mcp.context import ToolContext

        ctx = ToolContext(root="/tmp", staging_dir=None)
        ctx.include_resolver = SimpleNamespace(
            workspace_modules=lambda: self.MODULES, stdlib_modules=frozenset
        )

        diags = ctx.check_structural_issues(
            "#lang ivy1.7\ninclude quic_tyme\n", "f.ivy", self._unresolvable
        )

        near = [d for d in diags if d.get("code") == "ivy.include.nearMiss"]
        assert len(near) == 1
        assert "Did you mean 'quic_time'?" in near[0]["message"]
        assert not [d for d in diags if d.get("code") == "ivy.module.unresolvedInclude"]

    def test_the_resolve_argument_is_required(self, tmp_path):
        """No parent-directory guess: a sibling file is not an answer."""
        from ivy_lsp.core.structural_lint import check_unresolved_includes_raw

        (tmp_path / "quic_time.ivy").write_text("#lang ivy1.7\n")
        with pytest.raises(TypeError):
            check_unresolved_includes_raw(  # type: ignore[call-arg]
                "#lang ivy1.7\ninclude quic_time\n", str(tmp_path / "f.ivy")
            )


def _qualified_lint(body):
    """Lint ``body`` after a ``#lang`` header and a ``type t`` declaration."""
    return check_structural_issues("#lang ivy1.7\ntype t\n" + body, "/fake/test.ivy")


def _messages(issues, code):
    """Return the messages of every diagnostic with the given code."""
    return [d.message for d in issues if d.code == code]


class TestNamesWrittenWithDots:
    """A declaration may write its name with dots: `relation a.r` declares `a.r`.

    Ivy's parser accepts that form after `relation` and `function`. The lint used
    to read such a name only up to its first dot, so `relation a.r` was reported
    as `'a' is never initialized` even when `after init` assigned `a.r`, and two
    relations `a.r` and `a.s` were reported as a duplicate `a`. It also could not
    read an `after init` assignment whose left side is written with dots.
    """

    def test_two_relations_under_one_prefix_both_initialised(self):
        issues = _qualified_lint(
            "object a = {}\n"
            "relation a.r(X:t)\n"
            "relation a.s(X:t)\n"
            "after init {\n"
            "    a.r(X) := false;\n"
            "    a.s(X) := false\n"
            "}\n"
        )
        assert [d.code for d in issues] == []

    def test_one_relation_initialised_by_its_whole_name(self):
        issues = _qualified_lint(
            "object a = {}\n"
            "relation a.r(X:t)\n"
            "after init {\n"
            "    a.r(X) := false\n"
            "}\n"
        )
        assert [d.code for d in issues] == []

    def test_two_relations_under_one_prefix_are_not_duplicates(self):
        issues = _qualified_lint("relation a.r(X:t)\nrelation a.s(X:t)\n")
        assert _messages(issues, "ivy.naming.duplicateDecl") == []

    def test_an_assignment_written_with_the_objects_name_counts(self):
        """`o.r(X) := false` at top level initialises `relation r` inside `object o`."""
        issues = _qualified_lint(
            "object o = {\n"
            "    relation r(X:t)\n"
            "}\n"
            "after init {\n"
            "    o.r(X) := false\n"
            "}\n"
        )
        assert _messages(issues, "ivy.state.missingInit") == []

    def test_a_bare_assignment_inside_the_object_counts(self):
        """A bare `r` in the `after init` of `object a` counts for `relation a.r`.

        The relation stands at the top level, outside the object.
        """
        issues = _qualified_lint(
            "relation a.r(X:t)\n"
            "object a = {\n"
            "    after init {\n"
            "        r(X) := false\n"
            "    }\n"
            "}\n"
        )
        assert _messages(issues, "ivy.state.missingInit") == []

    def test_an_assignment_to_another_prefix_does_not_count(self):
        """`b.r` is not `a.r`: the match is by whole dot-separated segments."""
        issues = _qualified_lint(
            "relation a.r(X:t)\n" "after init {\n" "    b.r(X) := false\n" "}\n"
        )
        messages = _messages(issues, "ivy.state.missingInit")
        assert len(messages) == 1
        assert "'a.r'" in messages[0]

    def test_an_assignment_ending_in_the_name_without_a_dot_does_not_count(self):
        """`br` is not `r`: a suffix counts only at a dot."""
        issues = _qualified_lint(
            "relation r(X:t)\n" "after init {\n" "    br(X) := false\n" "}\n"
        )
        messages = _messages(issues, "ivy.state.missingInit")
        assert len(messages) == 1
        assert "'r'" in messages[0]

    def test_a_never_assigned_relation_is_named_whole(self):
        issues = _qualified_lint("relation a.q(X:t)\n")
        messages = _messages(issues, "ivy.state.missingInit")
        assert len(messages) == 1
        assert "'a.q'" in messages[0]

    def test_a_type_beside_a_relation_under_its_name_is_not_a_duplicate(self):
        issues = _qualified_lint("type a\nrelation a.r(X:t)\n")
        assert _messages(issues, "ivy.naming.duplicateDecl") == []

    def test_a_relation_declared_twice_is_one_duplicate_named_whole(self):
        issues = _qualified_lint("relation a.r(X:t)\nrelation a.r(X:t)\n")
        dups = [d for d in issues if d.code == "ivy.naming.duplicateDecl"]
        assert len(dups) == 1
        d = dups[0]
        assert d.message == "Duplicate declaration of 'a.r' (first declared at line 3)."
        assert (d.line, d.character, d.end_line, d.end_character) == (3, 9, 3, 12)

    def test_the_plain_control_stays_silent(self):
        issues = _qualified_lint(
            "relation r(X:t)\n" "after init {\n" "    r(X) := false\n" "}\n"
        )
        assert [d.code for d in issues] == []


class TestEveryAfterInitAssignment:
    """Every assignment in an `after init` body counts, wherever it stands.

    The matcher used to read one assignment, and only at the start of a line,
    so a one-line `after init { r(X) := false }` reported `r`, and of two
    assignments on one line only the first counted.
    """

    def test_a_one_line_after_init(self):
        issues = _qualified_lint("relation r(X:t)\nafter init { r(X) := false }\n")
        assert _messages(issues, "ivy.state.missingInit") == []

    def test_two_assignments_on_one_line(self):
        issues = _qualified_lint(
            "relation r(X:t)\n"
            "relation s(X:t)\n"
            "after init {\n"
            "    r(X) := false; s(X) := false\n"
            "}\n"
        )
        assert _messages(issues, "ivy.state.missingInit") == []

    def test_a_relation_read_in_a_condition_is_not_assigned(self):
        """An assignment's argument list ends at its own closing parenthesis.

        `r(X)` here is read, not assigned: only `s` is initialised.
        """
        issues = _qualified_lint(
            "relation r(X:t)\n"
            "relation s(X:t)\n"
            "after init { if r(X) then { s(X) := true } }\n"
        )
        messages = _messages(issues, "ivy.state.missingInit")
        assert len(messages) == 1
        assert "'r'" in messages[0]


class TestDefinedByBody:
    """A `relation` or `function` defined by an `=` body is no state variable.

    Its value is computed from other names, so no `after init` assigns it.
    The lint reads the declaration's signature (an optional parameter list,
    then an optional `: sort`) and leaves the declaration out when `=` comes
    next, on its own line or a later one. An `=` that belongs to a later
    declaration does not count.
    """

    def test_a_function_with_a_sort_then_an_equals_body(self):
        issues = _qualified_lint("function f(X:t) : t = X\n")
        assert _messages(issues, "ivy.state.missingInit") == []

    def test_a_relation_whose_equals_begins_the_next_line(self):
        issues = _qualified_lint("relation r(X:t, Y:t)\n    = X = Y\n")
        assert _messages(issues, "ivy.state.missingInit") == []

    def test_the_equals_ends_the_line_and_the_body_follows(self):
        """The shape of `get_stream_kind` in `quic_stack/quic_stream.ivy`."""
        issues = _qualified_lint(
            "type stream_id\n"
            "function get_stream_kind(S:stream_id) =\n"
            "    unidir if bfe[1][1](S) = bit.one else bidir\n"
        )
        assert _messages(issues, "ivy.state.missingInit") == []

    def test_a_subscripted_sort(self):
        issues = _qualified_lint("function f(X:t) : bv[8] = 0\n")
        assert _messages(issues, "ivy.state.missingInit") == []

    def test_a_sort_written_with_dots(self):
        issues = _qualified_lint("function f(X:t) : ip.addr = g(X)\n")
        assert _messages(issues, "ivy.state.missingInit") == []

    def test_a_name_written_with_dots(self):
        issues = _qualified_lint("function a.f(X:t) = X\n")
        assert _messages(issues, "ivy.state.missingInit") == []

    def test_a_comment_between_the_signature_and_the_equals(self):
        issues = _qualified_lint("function f(X:t) : t  # the identity\n    = X\n")
        assert _messages(issues, "ivy.state.missingInit") == []

    def test_a_bare_function_before_a_defined_one_still_reports(self):
        """The `=` on the next line belongs to `g`, not to `f`."""
        issues = _qualified_lint("function f(X:t) : t\n" "function g(X:t) : t = f(X)\n")
        messages = _messages(issues, "ivy.state.missingInit")
        assert any("'f'" in m for m in messages)

    def test_a_bare_relation_before_a_defined_one_still_reports(self):
        issues = _qualified_lint("relation r(X:t)\n" "relation q(X:t) = r(X)\n")
        messages = _messages(issues, "ivy.state.missingInit")
        assert any("'r'" in m for m in messages)
