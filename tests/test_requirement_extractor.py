"""Tests for ivy_lsp.core.analysis.requirement_extractor module.

Tests the full AST-based requirement extraction and the pattern of a
monitor's name, which does not depend on the ivy package.
"""

import ivy  # noqa: F401

# ===========================================================================
# The name pattern of a monitor's action (no ivy dependency)
# ===========================================================================


class TestMixinNameRegex:
    """MIXER_NAME_RE: the name ``make_mixin_name`` of Ivy gives a monitor's action."""

    def test_before_match(self):
        from ivy_lsp.core.patterns import MIXER_NAME_RE

        m = MIXER_NAME_RE.match("foo[before1]")
        assert m is not None
        assert m.group(1) == "foo"
        assert m.group(2) == "before"
        assert m.group(3) == "1"

    def test_after_match(self):
        from ivy_lsp.core.patterns import MIXER_NAME_RE

        m = MIXER_NAME_RE.match("bar[after2]")
        assert m is not None
        assert m.group(1) == "bar"
        assert m.group(2) == "after"
        assert m.group(3) == "2"

    def test_plain_name_no_match(self):
        from ivy_lsp.core.patterns import MIXER_NAME_RE

        m = MIXER_NAME_RE.match("plain_name")
        assert m is None

    def test_dotted_name_before(self):
        from ivy_lsp.core.patterns import MIXER_NAME_RE

        m = MIXER_NAME_RE.match("foo.step[before1]")
        assert m is not None
        assert m.group(1) == "foo.step"
        assert m.group(2) == "before"
        assert m.group(3) == "1"

    def test_multi_digit_index(self):
        from ivy_lsp.core.patterns import MIXER_NAME_RE

        m = MIXER_NAME_RE.match("action[after12]")
        assert m is not None
        assert m.group(1) == "action"
        assert m.group(2) == "after"
        assert m.group(3) == "12"

    def test_no_brackets(self):
        from ivy_lsp.core.patterns import MIXER_NAME_RE

        m = MIXER_NAME_RE.match("action_before1")
        assert m is None

    def test_empty_string(self):
        from ivy_lsp.core.patterns import MIXER_NAME_RE

        m = MIXER_NAME_RE.match("")
        assert m is None

    def test_around_mixin(self):
        from ivy_lsp.core.patterns import MIXER_NAME_RE

        m = MIXER_NAME_RE.match("some_action[around1]")
        assert m is not None
        assert m.group(2) == "around"

    def test_implement_mixin(self):
        from ivy_lsp.core.patterns import MIXER_NAME_RE

        m = MIXER_NAME_RE.match("some_action[implement0]")
        assert m is not None
        assert m.group(2) == "implement"

    def test_a_target_with_its_own_brackets_keeps_them(self):
        """Only the trailing suffix is the parser's: the target is all before it."""
        from ivy_lsp.core.patterns import MIXER_NAME_RE

        m = MIXER_NAME_RE.match("foo[bar][before1]")
        assert m is not None
        assert m.group(1) == "foo[bar]"
        assert m.group(2) == "before"
        assert m.group(3) == "1"

    def test_an_instance_prefixed_target_as_the_corpus_spells_it(self):
        """A monitor of an instance of a parameterised module, as in quic_packet.ivy."""
        from ivy_lsp.core.patterns import MIXER_NAME_RE

        m = MIXER_NAME_RE.match("vector[tls.extension].spec.set[after4554]")
        assert m is not None
        assert m.group(1) == "vector[tls.extension].spec.set"
        assert m.group(2) == "after"
        assert m.group(3) == "4554"

    def test_a_suffix_alone_names_no_target(self):
        from ivy_lsp.core.patterns import MIXER_NAME_RE

        assert MIXER_NAME_RE.match("[before1]") is None


# ===========================================================================
# Full extractor tests (require ivy + Z3)
# ===========================================================================


def _requirement_tags(*statements, text=None):
    """Return each requirement's tags, for *statements* on their own lines.

    The extractor reads the tags from *text*; None gives it the parsed source.
    """
    from ivy_lsp.core.analysis.requirement_extractor import extract_requirements_full
    from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

    body = "\n".join(statements)
    source = f"#lang ivy1.7\n\nrelation p\n\naction a = {{\n{body}\n}}\n"
    result = IvyParserWrapper().parse(source, "tags.ivy")
    assert result.success, f"Parse failed: {result.errors}"

    reqs, _ = extract_requirements_full(
        result.ast, "tags.ivy", source if text is None else text
    )
    assert len(reqs) == len(statements)
    return [r.bracket_tags for r in reqs]


class TestExtractBracketTags:
    """A requirement carries the RFC tags of the comment on its own line."""

    def test_a_bare_number_is_not_kept(self):
        assert _requirement_tags("    require p; # [4]") == [[]]

    def test_rfc_tag(self):
        tags = _requirement_tags("    require p; # [rfc9000:4.1]")
        assert tags == [["rfc9000:4.1"]]

    def test_a_document_id_needs_digits(self):
        assert _requirement_tags("    require p; # [rfc:4.1]") == [[]]

    def test_no_tag(self):
        assert _requirement_tags("    require p;") == [[]]

    def test_line_out_of_range_beyond(self):
        """A text that ends before the statement's line gives it no tag."""
        assert _requirement_tags("    require p; # [rfc9000:4.1]", text="") == [[]]

    def test_tag_with_trailing_whitespace(self):
        tags = _requirement_tags("    require p; # [rfc9000:7]   ")
        assert tags == [["rfc9000:7"]]

    def test_multiple_lines_correct_index(self):
        tags = _requirement_tags(
            "    require p;",
            "    require ~p; # [rfc9000:10]",
            "    require p | ~p; # [rfc9000:9.2]",
        )
        assert tags == [[], ["rfc9000:10"], ["rfc9000:9.2"]]

    def test_multi_tag(self):
        tags = _requirement_tags("    require p; # [rfc9000:4.1, rfc9000:8.1]")
        assert tags == [["rfc9000:4.1", "rfc9000:8.1"]]


class TestExtractRequirementsFullBeforeBlock:
    """Parse source with `before foo.step { require x ~= y; }` and extract."""

    def test_require_in_before_block(self, ivy_source_mixin):
        from ivy_lsp.core.analysis.requirement_extractor import (
            extract_requirements_full,
        )
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        wrapper = IvyParserWrapper()
        result = wrapper.parse(ivy_source_mixin, "mixin_test.ivy")
        assert result.success, f"Parse failed: {result.errors}"

        reqs, writes = extract_requirements_full(
            result.ast, "mixin_test.ivy", ivy_source_mixin
        )

        # The mixin source contains: before foo.step { require x ~= x; }
        require_reqs = [r for r in reqs if r.kind == "require"]
        assert len(require_reqs) >= 1, (
            f"Expected at least one require, got {len(require_reqs)} "
            f"from {len(reqs)} total requirements"
        )

        req = require_reqs[0]
        assert req.kind == "require"
        assert req.file == "mixin_test.ivy"
        assert req.mixin_kind == "before"
        assert req.monitor_action == "foo.step"


class TestExtractRequirementsFullAfterBlock:
    """Parse source with `after foo.step { ensure true; }` and extract."""

    def test_ensure_in_after_block(self, ivy_source_mixin):
        from ivy_lsp.core.analysis.requirement_extractor import (
            extract_requirements_full,
        )
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        wrapper = IvyParserWrapper()
        result = wrapper.parse(ivy_source_mixin, "mixin_test.ivy")
        assert result.success, f"Parse failed: {result.errors}"

        reqs, writes = extract_requirements_full(
            result.ast, "mixin_test.ivy", ivy_source_mixin
        )

        ensure_reqs = [r for r in reqs if r.kind == "ensure"]
        assert len(ensure_reqs) >= 1, (
            f"Expected at least one ensure, got {len(ensure_reqs)} "
            f"from {len(reqs)} total requirements"
        )

        ens = ensure_reqs[0]
        assert ens.kind == "ensure"
        assert ens.file == "mixin_test.ivy"
        assert ens.mixin_kind == "after"
        assert ens.monitor_action == "foo.step"


class TestExtractRequirementsFullMultiple:
    """Parse source with multiple requirements in one before block."""

    def test_multiple_requires_in_before(self):
        from ivy_lsp.core.analysis.requirement_extractor import (
            extract_requirements_full,
        )
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        source = """\
#lang ivy1.7

type t

object foo = {
    action step(x:t, y:t)
}

before foo.step {
    require x ~= y;
    require y ~= x;
}
"""
        wrapper = IvyParserWrapper()
        result = wrapper.parse(source, "multi_req.ivy")
        assert result.success, f"Parse failed: {result.errors}"

        reqs, writes = extract_requirements_full(result.ast, "multi_req.ivy", source)

        require_reqs = [r for r in reqs if r.kind == "require"]
        assert (
            len(require_reqs) >= 2
        ), f"Expected at least 2 require nodes, got {len(require_reqs)}"


class TestExtractRequirementsFullDirectAction:
    """Parse source with direct action body: action send(x:t) = { require x > 0; }."""

    def test_require_in_direct_action(self):
        from ivy_lsp.core.analysis.requirement_extractor import (
            extract_requirements_full,
        )
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        source = """\
#lang ivy1.7

type t
interpret t -> int

action send(x:t) = {
    require x > 0;
}
"""
        wrapper = IvyParserWrapper()
        result = wrapper.parse(source, "direct_action.ivy")
        assert result.success, f"Parse failed: {result.errors}"

        reqs, writes = extract_requirements_full(
            result.ast, "direct_action.ivy", source
        )

        require_reqs = [r for r in reqs if r.kind == "require"]
        assert (
            len(require_reqs) >= 1
        ), f"Expected at least one require in direct action, got {len(require_reqs)}"

        req = require_reqs[0]
        assert req.kind == "require"
        assert req.mixin_kind == "direct"
        assert req.monitor_action == "send"


class TestExtractRequirementsFullAssignment:
    """Parse source with assignment: before foo { sent := true; } and check writes."""

    def test_assignment_produces_write(self):
        from ivy_lsp.core.analysis.requirement_extractor import (
            extract_requirements_full,
        )
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        source = """\
#lang ivy1.7

type t

relation sent(X:t)

object foo = {
    action step(x:t)
}

before foo.step {
    sent(x) := true;
}
"""
        wrapper = IvyParserWrapper()
        result = wrapper.parse(source, "assign_test.ivy")
        assert result.success, f"Parse failed: {result.errors}"

        reqs, writes = extract_requirements_full(result.ast, "assign_test.ivy", source)

        assert (
            len(writes) >= 1
        ), f"Expected at least one write for assignment, got {len(writes)}"

        assert [(w.var, w.file, w.action) for w in writes] == [
            ("sent", "assign_test.ivy", "foo.step")
        ]


class TestExtractBracketTagFromParsedSource:
    """Test RFC tag extraction from a source line via full extraction."""

    def test_bracket_tag_extracted(self):
        from ivy_lsp.core.analysis.requirement_extractor import (
            extract_requirements_full,
        )
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        source = """\
#lang ivy1.7

type t

object foo = {
    action step(x:t)
}

before foo.step {
    require x ~= x; # [rfc9000:4.1]
    require x = x; # [42]
}
"""
        wrapper = IvyParserWrapper()
        result = wrapper.parse(source, "tag_test.ivy")
        assert result.success, f"Parse failed: {result.errors}"

        reqs, writes = extract_requirements_full(result.ast, "tag_test.ivy", source)

        require_reqs = [r for r in reqs if r.kind == "require"]
        assert len(require_reqs) >= 1

        # At least one requirement should have the RFC tag; the local
        # requirement label [42] is kept by none.
        all_tags = []
        for r in require_reqs:
            all_tags.extend(r.bracket_tags)
        assert (
            "rfc9000:4.1" in all_tags
        ), f"Expected RFC tag 'rfc9000:4.1' in tags, got {all_tags}"
        assert "42" not in all_tags, f"Local label '42' kept in tags: {all_tags}"


class TestExtractRequirementsFullNone:
    """Edge cases for extract_requirements_full."""

    def test_none_ast_returns_empty(self):
        from ivy_lsp.core.analysis.requirement_extractor import (
            extract_requirements_full,
        )

        reqs, writes = extract_requirements_full(None, "test.ivy", "")
        assert reqs == []
        assert writes == []

    def test_ast_without_decls_returns_empty(self):
        from ivy_lsp.core.analysis.requirement_extractor import (
            extract_requirements_full,
        )

        class FakeAst:
            pass

        reqs, writes = extract_requirements_full(FakeAst(), "test.ivy", "")
        assert reqs == []
        assert writes == []

    def test_empty_source_parses_clean(self):
        from ivy_lsp.core.analysis.requirement_extractor import (
            extract_requirements_full,
        )
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        wrapper = IvyParserWrapper()
        result = wrapper.parse("#lang ivy1.7\n\ntype t\n", "empty.ivy")
        assert result.success

        reqs, writes = extract_requirements_full(
            result.ast, "empty.ivy", "#lang ivy1.7\n\ntype t\n"
        )
        assert reqs == []
        assert writes == []


# ===========================================================================
# The parser's counter in labels and monitors' action names
# ===========================================================================

# Ivy's parser names every unlabelled assertion ``asrtN`` and every monitor's
# action ``<target>[<kind>N]`` from one process-global counter, and qualifies a
# label with the path of the object it sits in. A stored requirement carries
# neither number. ``vector[t]`` instantiates ``collections``' vector at its use,
# which is how ``quic_packet.ivy``'s ``vector[tls.extension]`` gets its monitors
# (``vector[t].spec.get[before3]``). Their requirements are ``collections``' own.

_VECTOR_SOURCE = """\
#lang ivy1.7

include collections

type t

action handle(v:vector[t]) = {
    var i : vector[t].domain := v.begin;
}
"""

_LABELS_SOURCE = """\
#lang ivy1.7

type t

object frame = {
    action handle(x:t) = {
        require false;
    }
    action check(x:t) = {
        require [my_check] x = x;
        require [check2] x = x;
    }
}

action top(x:t) = {
    require false;
    require [top_check] x = x;
}
"""


def _extract(source, name):
    """Parse *source* with Ivy's parser and extract its requirements."""
    from ivy_lsp.core.analysis.requirement_extractor import extract_requirements_full
    from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

    result = IvyParserWrapper().parse(source, name)
    assert result.success, f"Parse failed: {result.errors}"
    reqs, _writes = extract_requirements_full(result.ast, name, source)
    return reqs


def test_a_library_module_gives_the_file_that_uses_it_no_requirement():
    """``vector[t]`` puts a copy of the module's statements on this file's line."""
    from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

    parsed = IvyParserWrapper().parse(_VECTOR_SOURCE, "vector_use.ivy")
    names = [name for decl in parsed.ast.decls for name, *_ in decl.defines()]
    copies = [name for name in names if name.startswith("vector[t].spec.get[before")]
    assert copies, "the parse no longer expands vector[t]'s monitors into the file"
    assert _extract(_VECTOR_SOURCE, "vector_use.ivy") == []


class TestParserMintedLabels:
    """The extractor strips the parser's counter label, and only that label."""

    def _texts(self, monitor_action):
        return [
            r.formula_text
            for r in _extract(_LABELS_SOURCE, "labels.ivy")
            if r.monitor_action == monitor_action
        ]

    def test_an_object_qualified_counter_label_is_stripped(self):
        assert self._texts("frame.handle") == ["false"]

    def test_a_bare_counter_label_is_still_stripped(self):
        assert self._texts("top")[0] == "false"

    def test_a_label_the_user_wrote_is_kept(self):
        checks = self._texts("frame.check")
        assert len(checks) == 2
        assert checks[0].startswith("[frame.my_check] ")
        assert checks[1].startswith("[frame.check2] ")
        assert self._texts("top")[1].startswith("[top_check] ")


class TestDeadGuardOnAnObjectNestedRequire:
    """``require false`` in an object's action is a dead guard like a top-level one."""

    def test_a_nested_require_false_draws_the_dead_guard_hint(self):
        from ivy_lsp.core.analysis.requirement_graph import RequirementGraph
        from ivy_lsp.core.coverage_hints import compute_coverage_hints

        graph = RequirementGraph()
        for req in _extract(_LABELS_SOURCE, "labels.ivy"):
            graph.add_requirement(req)
        hints = compute_coverage_hints(graph, "labels.ivy")
        lines = sorted(h.line for h in hints if h.code == "ivy.require.deadGuard")
        # Line 15 is the top-level `require false`, the positive control.
        assert lines == [6, 15]
