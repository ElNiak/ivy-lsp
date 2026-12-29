"""Tests for ``token_scopes`` and ``module_parameters``: a token's bodies, by name."""

import pytest

from ivy_lsp.core.parsing.object_scopes import module_parameters, token_scopes
from ivy_lsp.core.parsing.token_stream import tokenize_ivy

pytestmark = pytest.mark.unit


def _scoped(source):
    tokens = tokenize_ivy(source, "scopes.ivy").tokens
    scopes = token_scopes(tokens)
    assert len(scopes) == len(tokens)
    return tokens, scopes


def _at(source, value, occurrence=0):
    """The (kind, name) pairs around the given occurrence of a token value."""
    tokens, scopes = _scoped(source)
    index = [i for i, tok in enumerate(tokens) if tok.value == value][occurrence]
    return [(scope.kind, scope.name) for scope in scopes[index]]


class TestTokenScopes:
    def test_nested_objects_are_given_outermost_first(self):
        source = (
            "object a = {\n"
            "    object b = {\n"
            "        action f = {}\n"
            "    }\n"
            "    action g = {}\n"
            "}\n"
            "action h = {}\n"
        )
        assert _at(source, "f") == [("object", "a"), ("object", "b")]
        assert _at(source, "g") == [("object", "a")]
        assert _at(source, "h") == []

    @pytest.mark.parametrize("keyword", ["object", "isolate", "class", "extract"])
    def test_each_object_like_body_is_an_object_scope(self, keyword):
        source = f"{keyword} s = {{\n    action f = {{}}\n}}\n"
        assert _at(source, "f") == [("object", "s")]

    def test_an_isolate_with_parameters_is_named_by_its_name(self):
        source = "isolate iso(x:t) = {\n    action f = {}\n}\n"
        assert _at(source, "f") == [("object", "iso")]

    def test_a_module_is_a_module_scope(self):
        source = "module counter(t) = {\n    action bump = {}\n}\n"
        assert _at(source, "bump") == [("module", "counter")]

    def test_a_module_object_header_names_the_module_after_its_category(self):
        source = "module object m = {\n    action go = {}\n}\n"
        assert _at(source, "go") == [("module", "m")]

    def test_a_dotted_scope_header_keeps_its_whole_name(self):
        source = "object frame.ack = {\n    action handle = {}\n}\n"
        assert _at(source, "handle") == [("object", "frame.ack")]

    def test_a_plain_block_adds_no_scope(self):
        source = (
            "object a = {\n"
            "    type t = struct {\n"
            "        fld : bool\n"
            "    }\n"
            "    action g = {\n"
            "        x := 1\n"
            "    }\n"
            "}\n"
        )
        assert _at(source, "fld") == [("object", "a")]
        assert _at(source, "x") == [("object", "a")]

    def test_the_braces_of_a_body_are_outside_it(self):
        source = "object a = {\n    action f = {}\n}\n"
        tokens, scopes = _scoped(source)
        types = [tok.type for tok in tokens]
        assert scopes[types.index("LCB")] == ()
        assert scopes[len(tokens) - 1] == ()
        assert [(s.kind, s.name) for s in scopes[types.index("ACTION")]] == [
            ("object", "a")
        ]

    def test_one_body_is_one_scope_and_a_reopened_body_is_another(self):
        source = (
            "object a = {\n"
            "    action f = {}\n"
            "    action g = {}\n"
            "}\n"
            "object a = {\n"
            "    action h = {}\n"
            "}\n"
        )
        tokens, scopes = _scoped(source)
        index = {tok.value: i for i, tok in enumerate(tokens)}
        (first,) = scopes[index["f"]]
        (same,) = scopes[index["g"]]
        (reopened,) = scopes[index["h"]]
        assert first is same
        assert reopened is not first
        assert (reopened.kind, reopened.name) == (first.kind, first.name)


class TestModuleParameters:
    def test_a_header_that_never_closes_gives_the_parameters_it_names(self):
        assert module_parameters(*_scoped("module m(a, b")) == {"m.a", "m.b"}

    def test_a_module_in_a_body_without_a_name_gives_none(self):
        source = "object = {\n    module m(a) = {\n    }\n}\nmodule n(b) = {\n}\n"
        assert module_parameters(*_scoped(source)) == {"n.b"}
