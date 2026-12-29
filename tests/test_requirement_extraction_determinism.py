"""Tests for requirement-extraction tier stamping and stale-artifact gates.

Phase 4 determinism work: every ``RequirementNode`` records which extractor
tier produced it (``extraction_tier``: ``"ast"`` | ``"lexer"`` | ``"regex"``),
``RequirementNode.to_dict()``/``from_dict()`` round-trip the full node, and
two stale-artifact gates (a pickled ``RequirementGraph``, an old-format
``requirements.json``/``manifest.json``) reject pre-stamp data instead of
silently upgrading it.
"""

from __future__ import annotations

import gzip
import pickle
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock

import ivy  # noqa: F401
import pytest

from ivy_lsp.core.analysis import requirement_graph as requirement_graph_module
from ivy_lsp.core.analysis.light_mode_extractor import extract_requirements_light
from ivy_lsp.core.analysis.requirement_graph import (
    REQUIREMENT_GRAPH_FORMAT,
    RequirementGraph,
    RequirementNode,
)
from ivy_lsp.core.indexer import parallel_indexer
from ivy_lsp.infra.utils import serialization
from tests.helpers.deep_index import index_to_the_end
from tests.helpers.process_pools import process_pool_refusal

FILEPATH = "test_monitor.ivy"

IVY_ROOT = Path(__file__).resolve().parent.parent

# A require statement wrapped across two physical lines *inside* the formula
# (between "require" and the terminating ";"): every extractor reads it, and
# the tier stamp says which one did.
WRAPPED_REQUIRE_SOURCE = "before foo.step {\n" "    require x ~=\n" "        y;\n" "}\n"

SINGLE_LINE_REQUIRE_SOURCE = "before foo.step {\n    require x ~= y;\n}\n"

# Ivy's lexer refuses the backquote on the last line, so the light dispatch
# falls back to the regex extractor for the whole file.
LEXER_REFUSED_REQUIRE_SOURCE = SINGLE_LINE_REQUIRE_SOURCE + "`\n"


# ---------------------------------------------------------------------------
# Step 1(1): in-memory tier stamping -- each extractor stamps its own tier,
# and the "" sentinel (meaning "nobody recorded this") is never emitted.
# ---------------------------------------------------------------------------


class TestExtractionTierStamping:
    def test_light_dispatch_on_wrapped_require_stamps_lexer_when_available(self):
        """A wrapped require is invisible to the regex fallback.

        extract_requirements_light must have dispatched to the lexer path
        to find it at all -- its nodes are stamped "lexer", never "regex"
        or "".
        """
        reqs, _writes = extract_requirements_light(WRAPPED_REQUIRE_SOURCE, FILEPATH)

        assert len(reqs) == 1, "wrapped require must be visible via the lexer path"
        assert {r.extraction_tier for r in reqs} == {"lexer"}

    def test_regex_extraction_stamps_regex(self):
        reqs, _writes = extract_requirements_light(
            LEXER_REFUSED_REQUIRE_SOURCE, FILEPATH
        )
        assert len(reqs) == 1
        assert {r.extraction_tier for r in reqs} == {"regex"}

    def test_full_extraction_stamps_ast(self):
        from ivy_lsp.core.analysis.requirement_extractor import (
            extract_requirements_full,
        )
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        source = (
            "#lang ivy1.7\n\n"
            "type t\n"
            "interpret t -> int\n\n"
            "action send(x:t) = {\n"
            "    require x > 0;\n"
            "}\n"
        )
        wrapper = IvyParserWrapper()
        result = wrapper.parse(source, "ast_tier.ivy")
        assert result.success, f"Parse failed: {result.errors}"

        reqs, _writes = extract_requirements_full(result.ast, "ast_tier.ivy", source)
        assert len(reqs) >= 1
        assert {r.extraction_tier for r in reqs} == {"ast"}


# ---------------------------------------------------------------------------
# A quantified, bound or ``isa`` formula's text is Ivy's own text.
#
# ``_formula_to_text`` stores ``str(formula)``, i.e. Ivy's AST ``__repr__``
# chain. Without a ``__repr__`` on ``Quantifier`` (``Forall``/``Exists``),
# ``NamedBinder`` and ``Isa``, the stored text was an object address
# (``<ivy.ivy_ast.Exists object at 0x...>``) that changed on every build, and
# every enclosing formula embedded it. Each expected literal is composed from
# the reprs Ivy already printed for the formula's parts (bounds, body, ``isa``
# arguments) before the printers existed, never from the printers' output.
# ---------------------------------------------------------------------------

FORMULA_TEXT_HEAD = (
    "#lang ivy1.7\n\n"
    "type t\n"
    "interpret t -> int\n"
    "relation p(X:t)\n"
    "relation q\n"
    "type u\n"
    "type v\n"
    "variant v of u = struct { f : bool }\n\n"
)
FORMULA_TEXT_FIXTURES = {
    "exists": "action a(x:t) = {\n    require exists I:t. I < x & p(I);\n}\n",
    "forall": "action a(x:t) = {\n    require forall X:t. p(X) -> X < x;\n}\n",
    "not_exists": "action a(x:t) = {\n    require ~exists I:t. p(I);\n}\n",
    "exists_and": "action a(x:t) = {\n    require (exists I:t. p(I)) & q;\n}\n",
    "exists_implies": "action a(x:t) = {\n    require (exists I:t. p(I)) -> q;\n}\n",
    "two_bounds": (
        "action a(x:t) = {\n    require forall X:t, Y:t. p(X) & p(Y) -> X = Y;\n}\n"
    ),
    "isa": "action a(y:u) = {\n    require y isa v;\n}\n",
    "binder_vars": "action a(x:t) = {\n    require ($foo X:t. p(X))(x);\n}\n",
    "binder_dot": "action a(x:t) = {\n    require $foo . q;\n}\n",
}
FORMULA_TEXT_EXPECTED = {
    "exists": "(exists I:t. (<(I:S, 'fml:x') & 'p'(I:S)))",
    "forall": "(forall X:t. 'p'(X:S) -> <(X:S, 'fml:x'))",
    "not_exists": "~(exists I:t. 'p'(I:S))",
    "exists_and": "((exists I:t. 'p'(I:S)) & 'q')",
    "exists_implies": "(exists I:t. 'p'(I:S)) -> 'q'",
    "two_bounds": "(forall X:t,Y:t. ('p'(X:S) & 'p'(Y:S)) -> =(X:S, Y:S))",
    "isa": "('fml:y' isa v)",
    "binder_vars": "($foo X:t. p(X:S))('fml:x')",
    "binder_dot": "($foo . q)",
}


def _parse_requirement(source: str, name: str) -> RequirementNode:
    """Parse ``source`` with a fresh parser and return its only requirement."""
    from ivy_lsp.core.analysis.requirement_extractor import extract_requirements_full
    from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

    result = IvyParserWrapper().parse(source, name)
    assert result.success, f"Parse failed: {result.errors}"
    reqs, _writes = extract_requirements_full(result.ast, name, source)
    assert len(reqs) == 1, [r.formula_text for r in reqs]
    return reqs[0]


def _parse_formula_text(key: str) -> str:
    """Parse one fixture with a fresh parser and return its requirement's text."""
    source = FORMULA_TEXT_HEAD + FORMULA_TEXT_FIXTURES[key]
    return _parse_requirement(source, f"formula_text_{key}.ivy").formula_text


class TestQuantifiedFormulaTextIsIvysText:
    @pytest.mark.parametrize("key", list(FORMULA_TEXT_FIXTURES))
    def test_formula_text_is_ivys_text_on_every_parse(self, key):
        first = _parse_formula_text(key)
        second = _parse_formula_text(key)

        assert first == FORMULA_TEXT_EXPECTED[key]
        assert " object at 0x" not in first, first
        assert first == second, f"{first!r} != {second!r}"


# ---------------------------------------------------------------------------
# A field read on a quantifier's bound variable is Ivy's text.
#
# Ivy's parser joins a field onto a receiver that is an ``App``, ``Atom`` or
# ``old`` term (``st.f`` is the one symbol ``'st.f'``) and builds a
# ``MethodCall`` for any other receiver: a bound variable ``X`` in ``X.f``, or
# the read ``X.h`` in ``X.h.g``. In these fixtures a field read reaches the
# stored text through two kinds of parent. The ``=`` of ``X.f = 1`` is an
# ``Atom`` whose symbol is the string ``'='``, and it prints its arguments with
# ``str()``; the other parents a field read has in these fixtures (``App``,
# ``Not``, ``And``, ``Implies``, ``Ite``, ``Forall``, ``NamedBinder``, ``Isa``,
# and the outer read of a chain) recurse with ``repr()``. Each expected literal
# writes a field read as ``repr(receiver) + "." + repr(field)``: ``X:S.'f'`` for
# ``X.f`` under ``forall X:s``, the text the ``=`` of ``X.f = 1`` prints for it.
# ---------------------------------------------------------------------------

FIELD_READ_HEAD = (
    "#lang ivy1.7\n\n"
    "type t\n"
    "interpret t -> int\n"
    "type r = struct { g : t }\n"
    "type s = struct { f : t, flag : bool, h : r }\n"
    "relation p(X:t)\n"
    "function k(X:t) : t\n"
    "type u\n"
    "type v\n"
    "variant v of u = struct { m : bool }\n"
    "type w = struct { q : u }\n"
    "individual st : s\n"
    "relation big(X:s, Y:t)\n\n"
)
FIELD_READ_FIXTURES = {
    "bool_field": "action a = {\n    require forall X:s. X.flag;\n}\n",
    "under_app": "action a = {\n    require forall X:s. k(X.f) = 1;\n}\n",
    "under_relation": "action a = {\n    require forall X:s. p(X.f);\n}\n",
    "chain_under_relation": "action a = {\n    require forall X:s. p(X.h.g);\n}\n",
    "under_arithmetic": "action a = {\n    require forall X:s. X.f + 1 = 2;\n}\n",
    "isa_of_quantifier": "action a = {\n    require forall X:w. X.q isa v;\n}\n",
    "under_isa": "action a = {\n    require forall X:w. (X.q isa v);\n}\n",
    "method_call": "action a = {\n    require forall X:s, Y:t. X.big(Y);\n}\n",
    "under_not": "action a = {\n    require forall X:s. ~X.flag;\n}\n",
    "under_implies": "action a = {\n    require forall X:s. X.flag -> p(X.f);\n}\n",
    "under_and": "action a = {\n    require forall X:s. X.flag & X.f = 1;\n}\n",
    "under_ite": (
        "action a = {\n    require forall X:s. (X.f if X.flag else 0) = 1;\n}\n"
    ),
    "binder_body": "action a = {\n    require ($foo X:s. X.flag)(st);\n}\n",
    "assert": "action a = {\n    assert forall X:s. p(X.f);\n}\n",
    "assume": "action a = {\n    assume forall X:s. X.f + 1 = 2;\n}\n",
    "ensure": "action a = {\n    ensure forall X:s. p(X.f);\n}\n",
    "before_monitor": (
        "action a(y:t) = {}\nbefore a {\n    require forall X:s. p(X.f);\n}\n"
    ),
    "after_monitor": (
        "action a(y:t) = {}\nafter a {\n    ensure forall X:s. X.f + 1 = 2;\n}\n"
    ),
    "repr_and_str_parent": (
        "action a = {\n    require forall X:s. p(X.f) & X.f = 1;\n}\n"
    ),
}
FIELD_READ_EXPECTED = {
    "bool_field": "(forall X:s. X:S.'flag')",
    "under_app": "(forall X:s. =('k'(X:S.'f'), '1'))",
    "under_relation": "(forall X:s. 'p'(X:S.'f'))",
    "chain_under_relation": "(forall X:s. 'p'(X:S.'h'.'g'))",
    "under_arithmetic": "(forall X:s. =('+'(X:S.'f', '1'), '2'))",
    "isa_of_quantifier": "((forall X:w. X:S.'q') isa v)",
    "under_isa": "(forall X:w. (X:S.'q' isa v))",
    "method_call": "(forall X:s,Y:t. X:S.'big'(Y:S))",
    "under_not": "(forall X:s. ~X:S.'flag')",
    "under_implies": "(forall X:s. X:S.'flag' -> 'p'(X:S.'f'))",
    "under_and": "(forall X:s. (X:S.'flag' & =(X:S.'f', '1')))",
    "under_ite": "(forall X:s. =((X:S.'f' if X:S.'flag' else '0'), '1'))",
    "binder_body": "($foo X:s. X:S.'flag')('st')",
    "assert": "(forall X:s. 'p'(X:S.'f'))",
    "assume": "(forall X:s. =('+'(X:S.'f', '1'), '2'))",
    "ensure": "(forall X:s. 'p'(X:S.'f'))",
    "before_monitor": "(forall X:s. 'p'(X:S.'f'))",
    "after_monitor": "(forall X:s. =('+'(X:S.'f', '1'), '2'))",
    "repr_and_str_parent": "(forall X:s. ('p'(X:S.'f') & =(X:S.'f', '1')))",
}
# The stored (kind, mixin_kind) of each fixture written as another statement
# kind or inside a monitor.
FIELD_READ_KINDS = {
    "assert": ("assert", "direct"),
    "assume": ("assume", "direct"),
    "ensure": ("ensure", "direct"),
    "before_monitor": ("require", "before"),
    "after_monitor": ("ensure", "after"),
}


def _parse_field_read(key: str) -> RequirementNode:
    """Parse one field-read fixture with a fresh parser and return its requirement."""
    source = FIELD_READ_HEAD + FIELD_READ_FIXTURES[key]
    return _parse_requirement(source, f"field_read_{key}.ivy")


class TestBoundFieldReadIsIvysText:
    @pytest.mark.parametrize("key", list(FIELD_READ_FIXTURES))
    def test_field_read_text_is_ivys_text_on_every_parse(self, key):
        first = _parse_field_read(key).formula_text
        second = _parse_field_read(key).formula_text

        assert first == FIELD_READ_EXPECTED[key]
        assert " object at 0x" not in first, first
        assert first == second, f"{first!r} != {second!r}"

    @pytest.mark.parametrize("key", list(FIELD_READ_KINDS))
    def test_fixture_is_stored_as_its_kind(self, key):
        req = _parse_field_read(key)

        assert (req.kind, req.mixin_kind) == FIELD_READ_KINDS[key]

    def test_field_read_reads_alike_under_repr_and_str_parents(self):
        """``p(X.f)`` prints ``X.f`` with ``repr()``, ``X.f = 1`` with ``str()``."""
        text = _parse_field_read("repr_and_str_parent").formula_text
        match = re.fullmatch(r"\(forall X:s\. \('p'\((.+)\) & =\((.+), '1'\)\)\)", text)
        assert match, text
        under_repr, under_str = match.groups()

        assert under_repr == under_str, f"{under_repr!r} != {under_str!r}"


# ---------------------------------------------------------------------------
# A ``this`` written at the top level of a file is Ivy's text.
#
# Inside an object Ivy replaces ``this`` by the enclosing object's name, a
# string. At the top level of a file the formula keeps Ivy's ``This`` node. A
# module's formula is read as the module writes it, so an argument the top level
# passes (``instance foo : md(this)``, ``instantiate md(this)``) is not in it:
# the parameter's name is. Ivy prints a name through two routes. A
# ``Variable``'s sort and an ``Atom``'s symbol print with ``str()``, so a name
# prints bare (``X:o``, ``isa o``); an ``App``'s symbol and its sort annotation
# print with ``repr()``, so a name prints quoted (``'o.c':'o'``). ``This``
# prints as the name ``this`` does. Each expected literal is the text Ivy
# prints for the formula when ``This`` has no printer, with the object address
# (``<ivy.ivy_ast.This object at 0x...>``) replaced by ``this`` on the ``str()``
# route and by ``'this'`` on the ``repr()`` route, never the printer's output.
# The text depends on where the ``this`` is, not on the statement that holds
# it. An object's ``this`` prints the object's name whether or not ``This`` has
# a printer.
# ---------------------------------------------------------------------------

TOP_LEVEL_THIS_HEAD = (
    "#lang ivy1.7\n\n"
    "type t\n"
    "interpret t -> int\n"
    "type s = struct { f : t }\n"
    "relation p(X:t)\n"
    "relation q(X:t)\n"
    "function k(X:t) : t\n"
    "individual st : s\n\n"
)
TOP_LEVEL_THIS_FORMULAS = {
    "bound_sort": "forall (X:this) q(X)",
    "body_var_annot": "forall X. q(X:this)",
    "isa_type": "st isa this",
    "annot_under_eq": "st:this = st",
    "annot_under_neq": "st:this ~= st",
    "annot_as_argument": "p(k(1):this)",
    "field_of_this_var": "forall (X:this) p(X.f)",
    "annot_under_and": "st:this = st & p(1)",
    "annot_under_implies": "p(1) -> st:this = st",
    "annot_under_not": "~(st:this = st)",
}
TOP_LEVEL_THIS_EXPECTED = {
    "bound_sort": "(forall X:this. 'q'(X:S))",
    "body_var_annot": "(forall X:S. 'q'(X:this))",
    "isa_type": "('st' isa this)",
    "annot_under_eq": "=('st':'this', 'st')",
    "annot_under_neq": "~=('st':'this', 'st')",
    "annot_as_argument": "p('k'('1'):'this')",
    "field_of_this_var": "(forall X:this. 'p'(X:S.'f'))",
    "annot_under_and": "(=('st':'this', 'st') & 'p'('1'))",
    "annot_under_implies": "'p'('1') -> =('st':'this', 'st')",
    "annot_under_not": "~=('st':'this', 'st')",
}
# Each statement that holds a formula, and the (kind, mixin_kind) it stores.
TOP_LEVEL_THIS_STATEMENTS = {
    "require": "action a = {{\n    require {formula};\n}}\n",
    "assert": "action a = {{\n    assert {formula};\n}}\n",
    "assume": "action a = {{\n    assume {formula};\n}}\n",
    "ensure": "action a = {{\n    ensure {formula};\n}}\n",
    "before": "action a = {{}}\nbefore a {{\n    require {formula};\n}}\n",
    "after": "action a = {{}}\nafter a {{\n    ensure {formula};\n}}\n",
}
TOP_LEVEL_THIS_KINDS = {
    "require": ("require", "direct"),
    "assert": ("assert", "direct"),
    "assume": ("assume", "direct"),
    "ensure": ("ensure", "direct"),
    "before": ("require", "before"),
    "after": ("ensure", "after"),
}
# Module ``md(c)`` with each use of its parameter, and the two copies of it
# that pass ``this`` as the argument.
THIS_ARGUMENT_SOURCE = "module md(c) = {{\n{body}}}\n\n{copy}\n"
THIS_ARGUMENT_BODIES = {
    "param_as_term": (
        "    individual d : t\n    action act = {\n        require c = c;\n    }\n"
    ),
    "param_as_bound_sort": (
        "    action act = {\n        require forall (X:c) q(X);\n    }\n"
    ),
    "param_as_isa_type": "    action act = {\n        require st isa c;\n    }\n",
    "param_as_annotation": "    action act = {\n        require st:c = st;\n    }\n",
}
THIS_ARGUMENT_COPIES = {
    "instance": "instance foo : md(this)",
    "instantiate": "instantiate md(this)",
}
THIS_ARGUMENT_EXPECTED = {
    "param_as_term": "=('c', 'c')",
    "param_as_bound_sort": "(forall X:c. 'q'(X:S))",
    "param_as_isa_type": "('st' isa c)",
    "param_as_annotation": "=('st':'c', 'st')",
}
# The twin of a position inside ``object o``, where Ivy replaces ``this`` by
# ``o`` before anything prints.
THIS_IN_OBJECT_HEAD = (
    "#lang ivy1.7\n\n"
    "type t\n"
    "interpret t -> int\n"
    "relation p(X:t)\n"
    "function k(X:t) : t\n\n"
)
THIS_IN_OBJECT_SOURCE = (
    "object o = {{\n"
    "    type this\n"
    "    relation q(X:this)\n"
    "    individual c : this\n"
    "    action a = {{\n"
    "        require {formula};\n"
    "    }}\n"
    "}}\n"
)
THIS_IN_OBJECT_FORMULAS = {
    "bound_sort": "forall (X:this) q(X)",
    "body_var_annot": "forall X. q(X:this)",
    "isa_type": "c isa this",
    "annot_under_eq": "c:this = c",
    "annot_under_neq": "c:this ~= c",
    "annot_as_argument": "p(k(1):this)",
}
THIS_IN_OBJECT_EXPECTED = {
    "bound_sort": "(forall X:o. 'o.q'(X:S))",
    "body_var_annot": "(forall X:S. 'o.q'(X:o))",
    "isa_type": "('o.c' isa o)",
    "annot_under_eq": "=('o.c':'o', 'o.c')",
    "annot_under_neq": "~=('o.c':'o', 'o.c')",
    "annot_as_argument": "p('k'('1'):'o')",
}


def _parse_top_level_this(position: str, statement: str) -> RequirementNode:
    """Parse one position held by one statement and return its requirement."""
    formula = TOP_LEVEL_THIS_FORMULAS[position]
    body = TOP_LEVEL_THIS_STATEMENTS[statement].format(formula=formula)
    source = TOP_LEVEL_THIS_HEAD + body
    return _parse_requirement(source, f"top_level_this_{position}_{statement}.ivy")


def _parse_this_argument(use: str, copy: str) -> RequirementNode:
    """Parse one use of ``md``'s parameter under one copy; return its requirement."""
    body = THIS_ARGUMENT_SOURCE.format(
        body=THIS_ARGUMENT_BODIES[use], copy=THIS_ARGUMENT_COPIES[copy]
    )
    source = TOP_LEVEL_THIS_HEAD + body
    return _parse_requirement(source, f"this_argument_{use}_{copy}.ivy")


def _parse_this_in_object(position: str) -> RequirementNode:
    """Parse one position inside ``object o`` and return its requirement."""
    formula = THIS_IN_OBJECT_FORMULAS[position]
    source = THIS_IN_OBJECT_HEAD + THIS_IN_OBJECT_SOURCE.format(formula=formula)
    return _parse_requirement(source, f"this_in_object_{position}.ivy")


class TestTopLevelThisIsIvysText:
    @pytest.mark.parametrize("statement", list(TOP_LEVEL_THIS_STATEMENTS))
    @pytest.mark.parametrize("position", list(TOP_LEVEL_THIS_FORMULAS))
    def test_top_level_this_text_is_ivys_text_on_every_parse(self, position, statement):
        first = _parse_top_level_this(position, statement).formula_text
        second = _parse_top_level_this(position, statement).formula_text

        assert first == TOP_LEVEL_THIS_EXPECTED[position]
        assert " object at 0x" not in first, first
        assert first == second, f"{first!r} != {second!r}"

    @pytest.mark.parametrize("statement", list(TOP_LEVEL_THIS_KINDS))
    @pytest.mark.parametrize("position", list(TOP_LEVEL_THIS_FORMULAS))
    def test_fixture_is_stored_as_its_kind(self, position, statement):
        req = _parse_top_level_this(position, statement)

        assert (req.kind, req.mixin_kind) == TOP_LEVEL_THIS_KINDS[statement]

    @pytest.mark.parametrize("copy", list(THIS_ARGUMENT_COPIES))
    @pytest.mark.parametrize("use", list(THIS_ARGUMENT_BODIES))
    def test_a_module_argument_is_not_in_the_text(self, use, copy):
        first = _parse_this_argument(use, copy).formula_text
        second = _parse_this_argument(use, copy).formula_text

        assert first == THIS_ARGUMENT_EXPECTED[use]
        assert " object at 0x" not in first, first
        assert first == second, f"{first!r} != {second!r}"


class TestThisInsideAnObjectIsTheObjectsName:
    @pytest.mark.parametrize("position", list(THIS_IN_OBJECT_FORMULAS))
    def test_this_inside_an_object_prints_the_objects_name(self, position):
        """Ivy replaces an object's ``this`` by ``o``: no ``This`` is left to print."""
        first = _parse_this_in_object(position).formula_text
        second = _parse_this_in_object(position).formula_text

        assert first == THIS_IN_OBJECT_EXPECTED[position]
        assert " object at 0x" not in first, first
        assert first == second, f"{first!r} != {second!r}"


# ---------------------------------------------------------------------------
# A counter label stays out of a Requirement's text.
#
# Ivy's parser gives every unlabelled require, assert, assume and ensure a
# counter label: ``asrt`` and a number from a process-wide counter, qualified by
# the path of the object that holds the Requirement. The counter moves on every
# parse, so each fixture is parsed three times, each time with a fresh parser. An
# object and an isolate with parameters (``object ob(x:s)``) print the counter
# label with their parameter list. A module's Requirement is read where the module
# writes it: the copy an Instance makes, whose label holds the Instance's name and
# parameters (``[foo.asrt2(X:s)]``), gives no row and changes no text. Each
# expected literal is the text Ivy prints for the formula without that label;
# a label the user writes stays in the text, unless it is spelled like the
# counter's (``[asrt7]``). The table also holds labels that only resemble the
# counter's, which stay; a label the user writes with a dotted bracket subscript
# (``[x[a.asrt3]]``), which stays whole; and a counter label under a quoted
# object name (``object "q r"``), which is left out.
# ---------------------------------------------------------------------------


def _module_md(statement: str) -> str:
    """Return the source of Module ``md(pp)``, one action holding ``statement``."""
    return f"module md(pp) = {{\n    action a = {{\n        {statement}\n    }}\n}}\n"


def _autoinstance_over_dotted_sort(label: str) -> str:
    """Return the source of ``av[o.asrt3]``, whose action requires under ``label``."""
    return (
        "object o = {\n    type asrt3\n}\n"
        "module avm(rr) = {\n    type this\n    relation q(X:rr)\n    action a = {\n"
        f"        require {label}forall X:rr. q(X);\n    }}\n}}\n"
        "autoinstance av[rr] : avm(rr)\n"
        "individual z : av[o.asrt3]\n"
    )


INSTANCE_FOO_OF_MD = "instance foo(X:s) : md(X)\n"
INSTANCE_LABEL_FIXTURES = {
    # An Instance's own label, its parameters and its arguments are in no text.
    "one_param": _module_md("require p(pp.f) & k(pp.f) = 1;") + INSTANCE_FOO_OF_MD,
    "two_params": (
        "module md2(pp, qq) = {\n    action a = {\n"
        "        require p(pp.f) | p(qq);\n    }\n}\n"
        "instance foo(X:s, Y:t) : md2(X, Y)\n"
    ),
    "param_in_object": _module_md("require p(pp.f);")
    + "object ob = {\n    instance foo(X:s) : md(X)\n}\n",
    "object_in_module_body": (
        "module md(pp) = {\n    object inner = {\n        action a = {\n"
        "            require p(pp.f);\n        }\n    }\n}\n" + INSTANCE_FOO_OF_MD
    ),
    "dotted_sort_param": (
        "object o = {\n    type t2 = struct { f2 : t }\n}\n"
        "module mdd(pp) = {\n    action a = {\n        require p(pp.f2);\n    }\n}\n"
        "instance foo(X:o.t2) : mdd(X)\n"
    ),
    "bracketed_sort_param": (
        "module avm(rr) = {\n    type this = struct { f3 : rr }\n}\n"
        "autoinstance av[rr] : avm(rr)\n"
        "module mdb(pp) = {\n    action a = {\n        require p(pp.f3);\n    }\n}\n"
        "instance foo(X:av[t]) : mdb(X)\n"
    ),
    "assert": _module_md("assert p(pp.f);") + INSTANCE_FOO_OF_MD,
    "assume": _module_md("assume p(pp.f);") + INSTANCE_FOO_OF_MD,
    "ensure": _module_md("ensure p(pp.f);") + INSTANCE_FOO_OF_MD,
    "before_monitor": (
        "module md(pp) = {\n    action a(y:t) = {}\n    before a {\n"
        "        require p(pp.f);\n    }\n}\n" + INSTANCE_FOO_OF_MD
    ),
    "after_monitor": (
        "module md(pp) = {\n    action a(y:t) = {}\n    after a {\n"
        "        ensure p(pp.f);\n    }\n}\n" + INSTANCE_FOO_OF_MD
    ),
    "bool_field_str_parent": _module_md("require pp.flag;") + INSTANCE_FOO_OF_MD,
    "chain_quant": _module_md("require forall Y:t. k(pp.h.g) = Y | p(pp.f);")
    + INSTANCE_FOO_OF_MD,
    "object_named_like_counter": _module_md("require p(pp.f);")
    + "object asrt1 = {\n    instance foo(X:s) : md(X)\n}\n",
    # A label the user writes stays, unless spelled like the counter's.
    "user_label": _module_md("require [my_check] p(pp.f);") + INSTANCE_FOO_OF_MD,
    "user_label_digits": _module_md("require [check2] p(pp.f);") + INSTANCE_FOO_OF_MD,
    "user_label_plain_instance": (
        "module md0 = {\n    action a = {\n        require [my_check] p(1);\n"
        "    }\n}\n"
        "instance foo : md0\n"
    ),
    "object_named_like_counter_user_label": _module_md("require [my_check] p(pp.f);")
    + "object asrt1 = {\n    instance foo(X:s) : md(X)\n}\n",
    # An Instance with no parameters, and Requirements outside a module.
    "const_arg": _module_md("require p(pp.f) & k(pp.f) = 1;")
    + "instance foo : md(st)\n",
    "plain_instance": (
        "module md0 = {\n    action a = {\n        require p(1);\n    }\n}\n"
        "instance foo : md0\n"
    ),
    "top_level_action": "action a = {\n    require p(1);\n}\n",
    "in_object": (
        "object frame = {\n    action a = {\n        require p(1);\n    }\n}\n"
    ),
    "bracketed_instance_name_typed": (
        "module avm(rr) = {\n    type this\n    relation q(X:rr)\n    action a = {\n"
        "        require forall X:rr. q(X);\n    }\n}\n"
        "autoinstance av[rr] : avm(rr)\n"
        "individual z : av[t]\n"
    ),
    # A label that only resembles the counter's stays.
    "label_with_a_letter_after_the_digits": _module_md("require [asrt7x] p(pp.f);")
    + INSTANCE_FOO_OF_MD,
    "label_ending_in_the_counters_part": _module_md("require [my_asrt7] p(pp.f);")
    + INSTANCE_FOO_OF_MD,
    "label_without_digits": _module_md("require [asrt] p(pp.f);") + INSTANCE_FOO_OF_MD,
    "label_in_another_case": _module_md("require [aSRT7] p(pp.f);")
    + INSTANCE_FOO_OF_MD,
    # A label the user writes with a bracket subscript stays whole.
    "bracket_subscript_label": "action a = {\n    require [x[a.asrt3]] p(1);\n}\n",
    "bracket_subscript_label_in_instance": _module_md("require [x[a.asrt3]] p(pp.f);")
    + INSTANCE_FOO_OF_MD,
    "undotted_bracket_subscript_label_in_instance": _module_md(
        "require [x[asrt7]] p(pp.f);"
    )
    + INSTANCE_FOO_OF_MD,
    # Under a dotted-subscript path a user label stays whole; a counter label goes.
    "user_label_in_dotted_autoinstance": _autoinstance_over_dotted_sort("[my_check] "),
    "counter_label_in_dotted_autoinstance": _autoinstance_over_dotted_sort(""),
    # A label spelled like the counter's reads as the counter's.
    "label_spelled_like_the_counters": _module_md("require [asrt7] p(pp.f);")
    + INSTANCE_FOO_OF_MD,
    "label_spelled_like_the_counters_top_level": (
        "action a = {\n    require [asrt7] p(1);\n}\n"
    ),
    # A counter label under a quoted object name is left out.
    "quoted_object": (
        'object "q r" = {\n    action a = {\n        require p(1);\n    }\n}\n'
    ),
    "quoted_object_holding_instance": _module_md("require p(pp.f);")
    + 'object "q r" = {\n    instance foo(X:s) : md(X)\n}\n',
    # The counter label carries an object's or an isolate's parameter list.
    "object_with_parameters": (
        "object ob(x:s) = {\n    action a = {\n        require p(x.f);\n    }\n}\n"
    ),
    "isolate_with_parameters": (
        "isolate iso(x:s) = {\n    action a = {\n        require p(x.f);\n    }\n}\n"
    ),
}
INSTANCE_LABEL_EXPECTED = {
    "one_param": "('p'('pp.f') & =('k'('pp.f'), '1'))",
    "two_params": "('p'('pp.f') | 'p'('qq'))",
    "param_in_object": "p('pp.f')",
    "object_in_module_body": "p('pp.f')",
    "dotted_sort_param": "p('pp.f2')",
    "bracketed_sort_param": "p('pp.f3')",
    "assert": "p('pp.f')",
    "assume": "p('pp.f')",
    "ensure": "p('pp.f')",
    "before_monitor": "p('pp.f')",
    "after_monitor": "p('pp.f')",
    "bool_field_str_parent": "pp.flag",
    "chain_quant": "(forall Y:t. (=('k'('pp.h.g'), Y:S) | 'p'('pp.f')))",
    "object_named_like_counter": "p('pp.f')",
    "user_label": "[my_check] p('pp.f')",
    "user_label_digits": "[check2] p('pp.f')",
    "user_label_plain_instance": "[my_check] p('1')",
    "object_named_like_counter_user_label": "[my_check] p('pp.f')",
    "const_arg": "('p'('pp.f') & =('k'('pp.f'), '1'))",
    "plain_instance": "p('1')",
    "top_level_action": "p('1')",
    "in_object": "p('1')",
    "bracketed_instance_name_typed": "(forall X:rr. 'q'(X:S))",
    "label_with_a_letter_after_the_digits": "[asrt7x] p('pp.f')",
    "label_ending_in_the_counters_part": "[my_asrt7] p('pp.f')",
    "label_without_digits": "[asrt] p('pp.f')",
    "label_in_another_case": "[aSRT7] p('pp.f')",
    "bracket_subscript_label": "[x[a.asrt3]] p('1')",
    "bracket_subscript_label_in_instance": "[x[a.asrt3]] p('pp.f')",
    "undotted_bracket_subscript_label_in_instance": "[x[asrt7]] p('pp.f')",
    "user_label_in_dotted_autoinstance": "[my_check] (forall X:rr. 'q'(X:S))",
    "counter_label_in_dotted_autoinstance": "(forall X:rr. 'q'(X:S))",
    "label_spelled_like_the_counters": "p('pp.f')",
    "label_spelled_like_the_counters_top_level": "p('1')",
    "quoted_object": "p('1')",
    "quoted_object_holding_instance": "p('pp.f')",
    "object_with_parameters": "p(V0:s.'f')",
    "isolate_with_parameters": "p(V0:s.'f')",
}
# The stored (kind, mixin_kind) of each fixture written as another statement
# kind or inside a monitor.
INSTANCE_LABEL_KINDS = {
    "assert": ("assert", "direct"),
    "assume": ("assume", "direct"),
    "ensure": ("ensure", "direct"),
    "before_monitor": ("require", "before"),
    "after_monitor": ("ensure", "after"),
}


def _parse_instance_label(key: str) -> RequirementNode:
    """Parse a fixture of the table with a fresh parser; return its requirement."""
    source = FIELD_READ_HEAD + INSTANCE_LABEL_FIXTURES[key]
    return _parse_requirement(source, f"instance_label_{key}.ivy")


class TestCounterLabelIsLeftOutOfFormulaText:
    @pytest.mark.parametrize("key", list(INSTANCE_LABEL_FIXTURES))
    def test_formula_text_is_ivys_text_on_every_parse(self, key):
        texts = [_parse_instance_label(key).formula_text for _ in range(3)]

        assert texts[0] == INSTANCE_LABEL_EXPECTED[key]
        assert len(set(texts)) == 1, texts

    @pytest.mark.parametrize("key", list(INSTANCE_LABEL_KINDS))
    def test_fixture_is_stored_as_its_kind(self, key):
        req = _parse_instance_label(key)

        assert (req.kind, req.mixin_kind) == INSTANCE_LABEL_KINDS[key]


# ---------------------------------------------------------------------------
# A counter-labelled formula that does not print stores no Requirement.
#
# A labelled formula prints its label and then its formula, and its ``repr()``
# is its ``str()``. When a formula does not print, its text falls back to the
# ``repr()`` of the formula as the parser built it, label included, so a
# counter-labelled one raises there and extraction stores no Requirement for
# it, never an address text. An unlabelled formula that does not print stores
# its own ``repr()``. Each case extracts from a hand-built action ``a`` that
# holds one ``require``; a counter-labelled formula whose inner formula prints
# stores that text, so the hand-built shape is one extraction reads.
# ---------------------------------------------------------------------------


class _DoesNotPrint:
    """A formula part whose ``str()`` raises; its ``repr()`` is Python's."""

    def __str__(self):
        raise ValueError("does not print")


class _DoesNotPrintOwnRepr(_DoesNotPrint):
    """A formula part whose ``str()`` raises and whose ``repr()`` is its own."""

    def __repr__(self):
        return "own repr text"


class _Prints:
    """A formula part whose ``str()`` is a fixed text."""

    def __str__(self):
        return "prints"


def _extract_from_require(formula) -> list[RequirementNode]:
    """Return the requirements of action ``a`` holding ``require <formula>``."""
    from types import SimpleNamespace

    import ivy.ivy_actions as iact
    import ivy.ivy_ast as ia

    from ivy_lsp.core.analysis.requirement_extractor import extract_requirements_full

    decl = ia.ActionDecl(ia.ActionDef(ia.Atom("a", []), iact.RequiresAction(formula)))
    reqs, _writes = extract_requirements_full(
        SimpleNamespace(decls=[decl]), "does_not_print.ivy", ""
    )
    return reqs


def _counter_labelled(inner, label_args=()):
    """Return ``inner`` under counter label ``foo.asrt2``, with ``label_args``."""
    import ivy.ivy_ast as ia

    label = ia.Atom("foo.asrt2", [ia.Atom(arg, []) for arg in label_args])
    return ia.LabeledFormula(label, inner)


class TestFormulaThatDoesNotPrint:
    @pytest.mark.parametrize(
        "label_args", [(), ("X:s",)], ids=["no_argument", "one_argument"]
    )
    @pytest.mark.parametrize(
        "inner", [_DoesNotPrint, _DoesNotPrintOwnRepr], ids=["python_repr", "own_repr"]
    )
    def test_counter_labelled_formula_stores_no_requirement(self, inner, label_args):
        formula = _counter_labelled(inner(), label_args)

        assert _extract_from_require(formula) == []

    def test_unlabelled_formula_stores_its_own_repr(self):
        reqs = _extract_from_require(_DoesNotPrintOwnRepr())

        assert [req.formula_text for req in reqs] == ["own repr text"]

    def test_counter_labelled_formula_that_prints_stores_its_text(self):
        reqs = _extract_from_require(_counter_labelled(_Prints()))

        assert [req.formula_text for req in reqs] == ["prints"]

    def test_unlabelled_formula_that_prints_stores_its_text(self):
        reqs = _extract_from_require(_Prints())

        assert [req.formula_text for req in reqs] == ["prints"]


# ---------------------------------------------------------------------------
# Step 1(2): RequirementNode.to_dict()/from_dict() round trip.
# ---------------------------------------------------------------------------


class TestRequirementNodeDictRoundTrip:
    def test_round_trip_with_nondefault_optional_fields(self):
        node = RequirementNode(
            id="/f:1",
            kind="assert",
            formula_text="y = 0",
            line=1,
            start_col=5,
            file="/f",
            monitor_action="act",
            mixin_kind="after",
            bracket_tags=["4", "rfc9000:8.1"],
            extraction_tier="lexer",
            end_col=42,
        )
        assert RequirementNode.from_dict(node.to_dict()) == node

    def test_from_dict_requires_extraction_tier_key(self):
        """A pre-stamp dict (missing extraction_tier) must raise KeyError.

        It must not silently default to "" -- that is how a stale
        requirements.json entry is detected by callers (see
        index_builder.py's reader).
        """
        node = RequirementNode(
            id="/f:1",
            kind="require",
            formula_text="true",
            line=0,
            start_col=0,
            file="/f",
            monitor_action="act",
            mixin_kind="before",
        )
        stale_dict = node.to_dict()
        del stale_dict["extraction_tier"]
        with pytest.raises(KeyError):
            RequirementNode.from_dict(stale_dict)

    def test_from_dict_refuses_a_column_under_its_old_name(self):
        """A row that calls its column ``col`` is refused, not read at column 0."""
        node = RequirementNode(
            id="/f:1",
            kind="require",
            formula_text="true",
            line=0,
            start_col=5,
            file="/f",
            monitor_action="act",
            mixin_kind="before",
            extraction_tier="ast",
        )
        row = node.to_dict()
        assert RequirementNode.from_dict(row).start_col == 5
        assert RequirementNode.from_dict({**row, "col": 7}).start_col == 5
        row["col"] = row.pop("start_col")
        with pytest.raises(KeyError, match="start_col"):
            RequirementNode.from_dict(row)


# ---------------------------------------------------------------------------
# Step 1(3): pickling a RequirementGraph keeps extraction_tier and _format.
# ---------------------------------------------------------------------------


class TestRequirementGraphPickleRoundTrip:
    def test_pickle_roundtrip_keeps_tier_and_format(self, monkeypatch):
        graph = RequirementGraph()
        node = RequirementNode(
            id="/f:1",
            kind="require",
            formula_text="true",
            line=1,
            start_col=0,
            file="/f",
            monitor_action="act",
            mixin_kind="before",
            extraction_tier="ast",
        )
        graph.add_requirement(node)

        restored = pickle.loads(pickle.dumps(graph))

        assert restored.requirements["/f:1"].extraction_tier == "ast"
        # The stamp the round trip carries is the current format: the graph
        # loads again under the current number and is refused under the next.
        again = pickle.dumps(restored)
        assert pickle.loads(again).requirements["/f:1"].extraction_tier == "ast"
        monkeypatch.setattr(
            requirement_graph_module,
            "REQUIREMENT_GRAPH_FORMAT",
            REQUIREMENT_GRAPH_FORMAT + 1,
        )
        with pytest.raises(
            serialization.StalePickleFormat,
            match=re.escape(
                f"expected {REQUIREMENT_GRAPH_FORMAT + 1!r}, "
                f"got {REQUIREMENT_GRAPH_FORMAT!r}"
            ),
        ):
            pickle.loads(again)


# ---------------------------------------------------------------------------
# Step 1(4): stale pickle gate -- a graph pickled under an old _format must
# load as None, not raise out to the caller and not silently upgrade.
# ---------------------------------------------------------------------------


class TestStalePickleGate:
    def test_stale_format_pickle_loads_as_none(self, tmp_path, monkeypatch):
        from ivy_lsp.core.workspace.context import _load_pickle

        # A graph that an engine of the previous format stamped; the number is
        # back to the current one before the load.
        with monkeypatch.context() as m:
            m.setattr(
                requirement_graph_module,
                "REQUIREMENT_GRAPH_FORMAT",
                REQUIREMENT_GRAPH_FORMAT - 1,
            )
            graph = RequirementGraph()

        path = tmp_path / "requirement_graph.pickle.gz"
        with gzip.open(str(path), "wb") as f:
            pickle.dump(graph, f, protocol=pickle.HIGHEST_PROTOCOL)

        result = _load_pickle(str(path), "requirement_graph", "quic")
        assert result is None


# ---------------------------------------------------------------------------
# Step 1(5): stale JSON gate -- an old manifest "version" forces every file
# to be treated as a cache miss, so a pre-stamp requirements.json entry is
# never fed into RequirementNode.from_dict().
# ---------------------------------------------------------------------------


class TestStaleJsonGate:
    def test_stale_manifest_version_forces_full_reextraction(self, tmp_path):
        from ivy_lsp.lsp.index_cache import CachedIndex, classify_files

        ivy_files = [str(tmp_path / "a.ivy"), str(tmp_path / "b.ivy")]
        cached = CachedIndex(
            manifest={"version": 1, "files": {}},
            symbols={},
            includes_raw={},
            exports={},
            requirements={},
        )

        result = classify_files(
            ivy_files=ivy_files,
            protocol_dir=str(tmp_path),
            cached=cached,
            force=False,
        )

        assert result.cache_hits == 0
        assert result.cache_misses == len(ivy_files)
        assert result.files_to_extract == ivy_files


# ---------------------------------------------------------------------------
# Task 2b: the shared ast-vs-light dispatcher.
# ---------------------------------------------------------------------------


class TestExtractRequirementsDispatcher:
    def test_ast_none_dispatches_to_light(self):
        from ivy_lsp.core.analysis.requirement_extractor import extract_requirements

        reqs, _writes = extract_requirements(
            SINGLE_LINE_REQUIRE_SOURCE, FILEPATH, ast=None
        )
        assert len(reqs) == 1
        assert reqs[0].extraction_tier in {"lexer", "regex"}

    def test_ast_provided_dispatches_to_full(self):
        from ivy_lsp.core.analysis.requirement_extractor import extract_requirements
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        source = (
            "#lang ivy1.7\n\n"
            "type t\n"
            "interpret t -> int\n\n"
            "action send(x:t) = {\n"
            "    require x > 0;\n"
            "}\n"
        )
        wrapper = IvyParserWrapper()
        result = wrapper.parse(source, "dispatch_ast.ivy")
        assert result.success, f"Parse failed: {result.errors}"

        reqs, _writes = extract_requirements(source, "dispatch_ast.ivy", ast=result.ast)
        assert len(reqs) >= 1
        assert {r.extraction_tier for r in reqs} == {"ast"}


class TestExtractRequirementsImportableWithoutIvy:
    def test_module_importable_without_ivy(self):
        """requirement_extractor.py must stay importable without ivy.

        It only imports ivy lazily inside function bodies. Exercised via
        a subprocess (rather than monkeypatch + importlib.reload) so the
        block is real and no reloaded module object leaks into the rest
        of this process's test session.
        """
        script = (
            "import sys\n"
            "sys.modules['ivy'] = None\n"
            "import ivy_lsp.core.analysis.requirement_extractor\n"
            "print('OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=30,
            cwd=str(IVY_ROOT),
        )
        assert proc.returncode == 0, proc.stderr
        assert "OK" in proc.stdout


# ---------------------------------------------------------------------------
# R3: the extraction tier must not follow the test-file count.
#
# `use_parallel = num_workers != 1 and len(test_files) > 3` in deep_indexer.py
# picks the dispatch. A require statement whose content never changes was once
# stamped "ast" when its protocol had 3 test files and "lexer" the moment a
# fourth, otherwise-irrelevant export-only test file was added to the SAME
# protocol -- with no parameter controlling the switch.
#
# The two configurations are built INCREMENTALLY under one shared
# ``proto_dir`` (not via separate ``tmp_path``-parametrised runs) so that
# ``RequirementNode.id`` -- which embeds the absolute file path
# (``f"{filepath}:{line}:{n}"``, given by number_requirements in
# requirement_graph.py) -- is byte-identical for the three unchanged files
# across both views. Without that, comparing two independently-rooted fixtures
# would make the id sets differ trivially by path prefix, masking whether the
# tier flip is the *only* thing that changed.
# ---------------------------------------------------------------------------


def _write_deep_index_test_file(
    proto_dir: Path, name: str, n: int, *, with_require: bool
) -> None:
    """Write ``<name>_test_<n>.ivy``: self-contained, no ``include``.

    ``has_exports`` (test_scope.py:30) requires an ``export action`` for
    the deep indexer to treat this file as a test entry point at all
    (``deep_indexer.py:81-83``: ``test_files = [f for f, info in
    self._file_export_imports.items() if info.has_exports]``). When
    ``with_require`` is True the file also carries a ``require`` wrapped
    over 2+ physical lines with an ``# [rfc...]`` tag, inside the file
    itself -- never via ``include`` -- so Tier 1's include-origin skip
    (``requirement_extractor.py:49-50``) never excludes it.
    """
    action = f"step_{n}"
    decl = f"action {action}(x:cid, y:cid) = {{ }}\n\n"
    if with_require:
        decl += (
            f"before {action} {{\n"
            "    require x ~=\n"
            f"        y; # [rfc9999:{n}]\n"
            "}\n\n"
        )
    decl += f"export action {action}\n"
    source = "#lang ivy1.7\n\ntype cid\n\n" + decl
    (proto_dir / f"{name}_test_{n}.ivy").write_text(source)


@pytest.fixture
def pools(monkeypatch) -> MagicMock:
    """Count the process pools the deep index makes; each one is real."""
    made = MagicMock(wraps=ProcessPoolExecutor)
    monkeypatch.setattr(parallel_indexer, "ProcessPoolExecutor", made)
    return made


def _deep_indexed(proto_dir: Path):
    """Index ``proto_dir`` as a server does; return the indexer.

    ``index_workspace`` scans the files, finds the test entry points, then
    re-reads them with the full parser on a thread of its own, which this waits
    for. Every file must have been re-read: with none, two indexes would hold the
    first scan's rows and agree whatever the re-reading does.
    """
    from ivy_lsp.core.indexer.include_resolver import IncludeResolver
    from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
    from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

    parser = IvyParserWrapper()
    resolver = IncludeResolver(str(proto_dir))
    indexer = WorkspaceIndexer(str(proto_dir), parser, resolver)
    index_to_the_end(indexer, timeout=120)
    window = indexer.deep_index_window()
    assert window.reread == window.of == len(list(proto_dir.glob("*.ivy")))
    return indexer


def _requirement_view(proto_dir: Path) -> set:
    """Index ``proto_dir`` as a server does; return ``{(id, tier)}``."""
    return {
        (node.id, node.extraction_tier)
        for node in _deep_indexed(proto_dir).requirement_graph.requirements.values()
    }


class TestExtractionTierStableAcrossTestFileCount:
    """R3: deep_indexer.py's dispatch must not flip tier by count."""

    def test_extraction_tier_stable_across_test_file_count(
        self, tmp_path, monkeypatch, pools
    ):
        refusal = process_pool_refusal()
        if refusal is not None:
            pytest.skip(f"no process pool can start here: {refusal!r}")
        from ivy_lsp.infra.config import get_config, reset_config

        # Pin worker count: parse_workers defaults to 0 ("!= 1", so the
        # parallel branch is reachable), but a dev shell exporting
        # IVY_LSP_PARSE_WORKERS=1 would force BOTH configurations serial
        # (both "ast"), hiding the switch this test targets for the wrong
        # reason.
        monkeypatch.setenv("IVY_LSP_PARSE_WORKERS", "0")
        reset_config()
        try:
            assert get_config().parse_workers != 1

            name = "detproto"
            proto_dir = tmp_path / "protocol-testing" / name / f"{name}_tests"
            proto_dir.mkdir(parents=True)

            # n_test_files=3: exactly 3 requirement-bearing test files.
            # len(test_files) == 3, "3 > 3" is False -> serial dispatch,
            # Tier 1 (AST) extraction.
            for n in range(3):
                _write_deep_index_test_file(proto_dir, name, n, with_require=True)
            view_3 = _requirement_view(proto_dir)
            assert pools.call_count == 0, "three test files were read by a pool"

            # n_test_files=4: the same 3 files, UNCHANGED, plus a 4th test
            # file that has an export (so it counts toward test_files) but
            # no require of its own (so it contributes zero nodes to the
            # graph -- it exists only to flip the switch). len(test_files)
            # == 4, "4 > 3" is True -> parallel dispatch, light-mode
            # (lexer) extraction for ALL FOUR files, including the three
            # whose content never changed.
            _write_deep_index_test_file(proto_dir, name, 3, with_require=False)
            view_4 = _requirement_view(proto_dir)
            assert pools.call_count == 1, "four test files were not read by a pool"

            assert view_3, "fixture produced no requirements at n=3; proves nothing"
            assert view_4, "fixture produced no requirements at n=4; proves nothing"

            ids_3 = {req_id for req_id, _tier in view_3}
            ids_4 = {req_id for req_id, _tier in view_4}
            id_diff = ids_3 ^ ids_4

            assert view_3 == view_4, (
                "extraction tier is not stable across test-file count "
                "(R3, deep_indexer.py):\n"
                f"view_3 (n=3 test files, serial dispatch)   = {sorted(view_3)!r}\n"
                f"view_4 (n=4 test files, parallel dispatch) = {sorted(view_4)!r}\n"
                f"id/line symmetric difference = {sorted(id_diff)!r} -- "
                + (
                    "only extraction_tier differs (ids and lines are identical)"
                    if not id_diff
                    else "the SET of requirement ids/lines differs too, "
                    "not just the tier"
                )
            )
        finally:
            reset_config()


# ---------------------------------------------------------------------------
# Task 4b: Tier-1 formula_text must be a pure function of the source file.
#
# ivy_parser.py's `label_counter`/`newlabel('asrt')`/`addlabel` attaches a
# process-global, monotonically increasing "[asrtN]" label to every
# unlabelled require/assert/ensure, and `_formula_to_text` used to render it
# verbatim via `str(formula)`. So byte-identical source produced different
# formula_text depending on how many formulas the process had already
# parsed -- silently breaking `coverage_hints.py:239`'s
# `formula_text.strip() == "false"` check for every Tier-1 node.
# ---------------------------------------------------------------------------


class TestFormulaTextPureFunctionOfSource:
    """Task 4b: formula_text must not depend on process-parse history."""

    def test_repeat_parse_of_identical_source_yields_equal_formula_text(self, tmp_path):
        """Parse the same wrapped-require + export-action source twice.

        Reuses `_write_deep_index_test_file` (the Task 4a fixture builder)
        so the source is byte-identical to what the real deep indexer
        writes: one require wrapped across two physical lines, plus an
        `export action`.
        """
        from ivy_lsp.core.analysis.requirement_extractor import (
            extract_requirements_full,
        )
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        _write_deep_index_test_file(tmp_path, "purity", 0, with_require=True)
        source = (tmp_path / "purity_test_0.ivy").read_text()

        texts = []
        for _ in range(2):
            wrapper = IvyParserWrapper()
            result = wrapper.parse(source, "purity_test_0.ivy")
            assert result.success, f"Parse failed: {result.errors}"
            reqs, _writes = extract_requirements_full(
                result.ast, "purity_test_0.ivy", source
            )
            assert reqs, "fixture produced no requirements; proves nothing"
            texts.append(reqs[0].formula_text)

        assert not texts[0].startswith("[asrt"), texts[0]
        assert not texts[1].startswith("[asrt"), texts[1]
        assert texts[0] == texts[1], (
            "formula_text differs between two in-process parses of "
            f"byte-identical source: {texts[0]!r} != {texts[1]!r}"
        )

    def test_require_false_formula_text_strips_to_bare_false(self):
        """The exact comparison `coverage_hints.py:239` performs."""
        from ivy_lsp.core.analysis.requirement_extractor import (
            extract_requirements_full,
        )
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        source = (
            "#lang ivy1.7\n\n"
            "action send = {\n"
            "    require false;\n"
            "}\n"
            "export action send\n"
        )
        wrapper = IvyParserWrapper()
        result = wrapper.parse(source, "false_req.ivy")
        assert result.success, f"Parse failed: {result.errors}"

        reqs, _writes = extract_requirements_full(result.ast, "false_req.ivy", source)
        assert len(reqs) == 1
        assert reqs[0].formula_text.strip() == "false"


# ---------------------------------------------------------------------------
# Task 4a: the worker must extract requirements/exports with the AST it
# already has, instead of the parent falling back to light-mode extraction
# once symbols cross the process boundary as plain dicts.
#
# Indexes the SAME on-disk protocol twice, each time with a fresh indexer: once
# with one parse worker, which reads the files one after the other, and once
# with two. The fixture's 4 files are over the 3 that both the deep index and
# ``ParallelDeepIndexer.SERIAL_THRESHOLD`` still read without a pool, so the
# second run takes the parallel branch's real ``ProcessPoolExecutor`` dispatch.
#
# ``RequirementNode.formula_text`` is compared with plain dataclass
# equality (Task 4b made it a pure function of source, so the underlying
# ``ivy`` library's process-global "[asrtN]" assertion-label counter no
# longer leaks into the text -- see requirement_extractor.py's
# ``_formula_to_text``, ``_has_counter_label`` and its module-level
# ``_COUNTER_LABEL_PART_RE``).
# ---------------------------------------------------------------------------


class TestWorkerExtractsRequirementsAndExports:
    """Task 4a: serial and parallel deep indexing must be extraction-identical."""

    def test_serial_and_parallel_produce_identical_requirements_and_exports(
        self, tmp_path, parse_workers, pools
    ):
        refusal = process_pool_refusal()
        if refusal is not None:
            pytest.skip(f"no process pool can start here: {refusal!r}")

        name = "parityproto"
        proto_dir = tmp_path / "protocol-testing" / name / f"{name}_tests"
        proto_dir.mkdir(parents=True)
        for n in range(4):
            _write_deep_index_test_file(proto_dir, name, n, with_require=True)

        parse_workers(1)
        indexer_a = _deep_indexed(proto_dir)
        assert pools.call_count == 0, "one worker read the files by a pool"
        parse_workers(2)
        indexer_b = _deep_indexed(proto_dir)
        assert pools.call_count == 1, "two workers did not read the files by a pool"

        assert indexer_a.deep_index_window().files == (
            indexer_b.deep_index_window().files
        )

        reqs_a = sorted(
            indexer_a.requirement_graph.requirements.values(), key=lambda r: r.id
        )
        reqs_b = sorted(
            indexer_b.requirement_graph.requirements.values(), key=lambda r: r.id
        )

        assert reqs_a, "fixture produced no requirements; proves nothing"
        assert reqs_a == reqs_b, (
            "serial and parallel requirement graphs diverge:\n"
            f"serial   = {reqs_a!r}\n"
            f"parallel = {reqs_b!r}"
        )
        assert {r.extraction_tier for r in reqs_a} == {"ast"}
        assert {r.extraction_tier for r in reqs_b} == {"ast"}

        with indexer_a._exports_lock:
            exports_a = dict(indexer_a._file_export_imports)
        with indexer_b._exports_lock:
            exports_b = dict(indexer_b._file_export_imports)
        assert exports_a == exports_b


# ---------------------------------------------------------------------------
# Task 7: Tier-1 requirements must be attributed to the file their statement
# lives in, not to whichever file happens to be the extraction root.
#
# ``is_from_included_file`` (ast_to_symbols.py) is a decl-level pre-filter
# keyed on ``ActionDecl.defines()``'s location. For a mixin ("before"/
# "after") action nested inside an ``object`` block, the mixer's mangled,
# dotted name (e.g. ``spec.lib_step[before2]``) carries no location at all --
# ``defines()`` returns ``[(name, None)]`` for it -- so the pre-filter cannot
# tell it is foreign and lets it through. Measured on the real bgp workspace:
# 405 of 1818 post-include ActionDecls carry no ``lineno.filename`` this way.
# The requirement *statement* inside that body (the ``RequiresAction`` node
# itself) always keeps its own correct ``lineno.filename`` regardless --
# confirmed by probing this exact fixture -- which is what the
# statement-level check must key on instead.
# ---------------------------------------------------------------------------


_INCLUDE_LIB_SOURCE = (
    "#lang ivy1.7\n\n"
    "type cid\n\n"
    "object spec = {\n"
    "    action lib_step(x:cid, y:cid) = { }\n\n"
    "    before lib_step {\n"
    "        require x ~=\n"
    "            y; # [rfc4271:6.2]\n"
    "    }\n"
    "}\n\n"
    "export spec.lib_step\n"
)

_INCLUDE_MAIN_SOURCE = (
    "#lang ivy1.7\n\n"
    "include lib\n\n"
    "action main_step(x:cid, y:cid) = { }\n\n"
    "before main_step {\n"
    "    require x ~=\n"
    "        y; # [rfc9999:0]\n"
    "}\n\n"
    "export action main_step\n"
)


class TestIncludedRequirementsNotAttributedToIncludingFile:
    """Task 7: a requirement statement belongs to the file it is written in."""

    def test_main_file_gets_only_its_own_requirement(self, tmp_path):
        from ivy_lsp.core.analysis.requirement_extractor import (
            extract_requirements_full,
        )
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        lib_path = tmp_path / "lib.ivy"
        main_path = tmp_path / "main.ivy"
        lib_path.write_text(_INCLUDE_LIB_SOURCE)
        main_path.write_text(_INCLUDE_MAIN_SOURCE)

        def resolver(name, from_file):
            return str(lib_path) if name == "lib" else None

        wrapper = IvyParserWrapper(resolve_callback=resolver)
        result = wrapper.parse(_INCLUDE_MAIN_SOURCE, str(main_path))
        assert result.success, f"Parse failed: {result.errors}"

        reqs, _writes = extract_requirements_full(
            result.ast, str(main_path), _INCLUDE_MAIN_SOURCE
        )
        assert len(reqs) == 1, (
            "expected exactly the one requirement written in main.ivy itself, "
            f"got {[(r.file, r.line) for r in reqs]}"
        )
        assert reqs[0].file == str(main_path)
        assert reqs[0].line == 7

    def test_lib_file_parsed_standalone_still_yields_its_own_requirement(
        self, tmp_path
    ):
        """Proves the fix is attribution, not loss: lib.ivy alone finds it."""
        from ivy_lsp.core.analysis.requirement_extractor import (
            extract_requirements_full,
        )
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        lib_path = tmp_path / "lib.ivy"
        lib_path.write_text(_INCLUDE_LIB_SOURCE)

        wrapper = IvyParserWrapper()
        result = wrapper.parse(_INCLUDE_LIB_SOURCE, str(lib_path))
        assert result.success, f"Parse failed: {result.errors}"

        reqs, _writes = extract_requirements_full(
            result.ast, str(lib_path), _INCLUDE_LIB_SOURCE
        )
        assert len(reqs) == 1
        assert reqs[0].file == str(lib_path)
        assert reqs[0].line == 8
