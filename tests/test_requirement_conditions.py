"""A requirement row says which tests enclose its statement and what they demand.

``conditions`` lists the ``if``, ``else`` and ``while`` tests around the statement,
outermost first; an ``else`` holds its ``if``'s test unchanged, and an ``else if`` is
two entries. ``generating_sense`` says what those tests and the formula's own antecedent
demand of the ``_generating`` flag. Ivy's parser and its lexer record both and agree on
the kinds and the sense; each writes a test's text by its own rule, as it does a
formula's. The pattern's rows say that their conditions were not recorded, and have a
sense only where the formula itself demands one.

The text rule of the two light readers is here too: a text ends at the statement's own
``;``, else where its block closes, holds no comment, and has one space for each run of
white space.
"""

from __future__ import annotations

import ivy  # noqa: F401
import pytest

from ivy_lsp.core.analysis.requirement_graph import RequirementNode
from tests.helpers.requirement_tiers import TIERS, requirement_rows

pytestmark = pytest.mark.unit

HEAD = "#lang ivy1.7\ntype t\naction step(x:t)\nvar p : bool\nvar q : bool\n"
FLAG = "_generating"


def _rows(body: str, tier: str) -> list[RequirementNode]:
    """The rows of a monitor's body, in source order."""
    rows = requirement_rows(HEAD + f"before step {{\n{body}\n}}\n", tier)
    return sorted(rows, key=lambda row: (row.line, int(row.id.rpartition(":")[2])))


def _if(test: str) -> tuple[str, str]:
    return ("if", test)


def _else(test: str) -> tuple[str, str]:
    return ("else", test)


# Each body, and the tests around each of its requirements as the source writes them.
NESTED = {
    "none": ("require p", [[]]),
    "if": ("if p { require q }", [[_if("p")]]),
    "if, then after it": ("if p { require q }; require q", [[_if("p")], []]),
    "if, then after it with no semicolon": (
        "if p { require q }\nrequire q",
        [[_if("p")], []],
    ),
    "else": ("if p { q := p } else { require q }", [[_else("p")]]),
    "an else with no brace": (
        "if p { require p } else require q; require p",
        [[_if("p")], [_else("p")], []],
    ),
    "else if": (
        "if p { require p } else if q { require q } else { require p }",
        [[_if("p")], [_else("p"), _if("q")], [_else("p"), _else("q")]],
    ),
    "if in if": (
        "if p {\nif q {\nrequire p\n};\nrequire q\n}",
        [[_if("p"), _if("q")], [_if("p")]],
    ),
    "three blocks closing at once": (
        "if p { if q { if p { require q } } }",
        [[_if("p"), _if("q"), _if("p")]],
    ),
    "while": (
        "while p invariant q decreases x { require q }; require p",
        [[("while", "p")], []],
    ),
    "a while with a ranking alone": (
        "while p decreases x { require q }",
        [[("while", "p")]],
    ),
    "an else that is a loop": (
        "if p { require p } else while q { require q }\nrequire p",
        [[_if("p")], [_else("p"), ("while", "q")], []],
    ),
    "a choice": (
        "if * { require p } else { require q }",
        [[_if("*")], [_else("*")]],
    ),
    "an if inside an expression": (
        "q := p if q else p; if p { require q }",
        [[_if("p")]],
    ),
    "a block with no test": (
        "if p { var y:t := x; { require q } }",
        [[_if("p")]],
    ),
}


@pytest.mark.parametrize("shape", list(NESTED))
def test_the_lexer_and_the_parser_record_the_same_conditions(shape):
    body, want = NESTED[shape]
    lexer, ast = _rows(body, "lexer"), _rows(body, "ast")
    assert [[(c["kind"], c["text"]) for c in r.conditions] for r in lexer] == want
    assert [[c["kind"] for c in r.conditions] for r in ast] == [
        [kind for kind, _ in tests] for tests in want
    ]
    assert [r.id for r in lexer] == [r.id for r in ast]


@pytest.mark.parametrize("shape", list(NESTED))
def test_the_pattern_says_the_conditions_were_not_recorded(shape):
    body, want = NESTED[shape]
    rows = _rows(body, "regex")
    assert [(r.conditions, r.generating_sense) for r in rows] == [(None, None)] * len(
        want
    )
    assert [r.formula_text for r in rows] == [
        r.formula_text for r in _rows(body, "lexer")
    ]


def test_each_tier_writes_a_test_by_its_own_text_rule():
    body = "if x = x # why\n   & p { require p }"
    (ast,), (lexer,) = _rows(body, "ast"), _rows(body, "lexer")
    assert lexer.conditions == [{"kind": "if", "text": "x = x & p"}]
    assert ast.conditions == [{"kind": "if", "text": "(=('fml:x', 'fml:x') & 'p')"}]


# Each body of one requirement (the last, where there are more), and what it demands.
SENSES = {
    "no test": ("require p", "either"),
    "the flag": (f"if {FLAG} {{ require p }}", "generating"),
    "its negation": (f"if ~{FLAG} {{ require p }}", "not_generating"),
    "in parentheses": (f"if (~({FLAG})) {{ require p }}", "not_generating"),
    "a double negation": (f"if ~(~{FLAG}) {{ require p }}", "either"),
    "a conjunct": (f"if p & ({FLAG} & q) {{ require p }}", "generating"),
    "a negated conjunct": (f"if p & ~{FLAG} {{ require p }}", "not_generating"),
    "a disjunct": (f"if p | {FLAG} {{ require p }}", "either"),
    "a conjunct in a disjunct": (f"if p | q & {FLAG} {{ require p }}", "either"),
    "a conjunct under a quantifier": (
        f"if p & forall X:t. X = x & {FLAG} {{ require p }}",
        "either",
    ),
    "a conjunct before a quantifier": (
        f"if {FLAG} & forall X:t. X = x | p {{ require p }}",
        "generating",
    ),
    "in a chosen witness's formula": (
        f"if some y:t. y = x & {FLAG} {{ require p }}",
        "either",
    ),
    "in the value a test binds": (
        f"if y:t := x & {FLAG} {{ require p }}",
        "either",
    ),
    "compared, not demanded": (f"if {FLAG} = p {{ require p }}", "either"),
    "the else of the flag": (
        f"if {FLAG} {{ q := p }} else {{ require p }}",
        "not_generating",
    ),
    "the else of its negation": (
        f"if ~{FLAG} {{ q := p }} else {{ require p }}",
        "generating",
    ),
    "the else of a conjunction": (
        f"if {FLAG} & p {{ q := p }} else {{ require p }}",
        "either",
    ),
    "a while loop": (f"while {FLAG} {{ require p }}", "generating"),
    "an outer test": (f"if {FLAG} {{ if p {{ require p }} }}", "generating"),
    "both at once": (
        f"if {FLAG} {{ if ~{FLAG} {{ require p }} }}",
        "neither",
    ),
    "an if and its antecedent apart": (
        f"if {FLAG} {{ require ~{FLAG} -> p }}",
        "neither",
    ),
}

# Each formula, and what its own antecedent demands.
ANTECEDENTS = {
    f"{FLAG} -> p": "generating",
    f"~{FLAG} & p -> q": "not_generating",
    f"[tag] ({FLAG} & p -> q)": "generating",
    f"{FLAG} & ~{FLAG} -> p": "neither",
    f"{FLAG} -> forall X:t. X = x -> p": "generating",
    f"p -> {FLAG}": None,
    f"{FLAG} -> p -> q": None,
    f"{FLAG} & p": None,
    f"{FLAG} <-> p": None,
    f"({FLAG} -> p) -> q": None,
    f"{FLAG} -> p <-> q": None,
    f"forall X:t. {FLAG} -> X = x": None,
}


@pytest.mark.parametrize("tier", ["ast", "lexer"])
@pytest.mark.parametrize("shape", list(SENSES))
def test_the_tests_around_a_statement_give_its_sense(shape, tier):
    body, want = SENSES[shape]
    assert _rows(body, tier)[-1].generating_sense == want


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("formula", list(ANTECEDENTS))
def test_an_antecedent_gives_a_sense_on_every_tier(formula, tier):
    want = ANTECEDENTS[formula]
    if want is None and tier != "regex":
        want = "either"
    (row,) = _rows(f"require {formula}", tier)
    assert row.generating_sense == want


@pytest.mark.parametrize("tier", ["lexer", "regex"])
@pytest.mark.parametrize(
    ("body", "want"),
    [
        ("require p; # why; not }", "p"),
        ("require p &\n        q", "p & q"),
        ("require p & # one; two }\n    # three\n\t q;", "p & q"),
        ("if p { if q { require p\n | q } }", "p | q"),
        ("if p { require p } else { q := p }", "p"),
        ("require p\n    # the last words", "p"),
    ],
)
def test_a_light_text_ends_with_its_statement_and_holds_no_comment(body, want, tier):
    (row,) = _rows(body, tier)
    assert row.formula_text == want


@pytest.mark.parametrize("tier", TIERS)
def test_a_proof_is_no_part_of_the_text_and_holds_no_requirement(tier):
    body = "assert p proof {showgoals; assume named_axiom};\nrequire q"
    assert [(r.kind, r.formula_text) for r in _rows(body, tier)] == [
        ("assert", "p"),
        ("require", "q"),
    ]


@pytest.mark.parametrize("missing", ["conditions", "generating_sense"])
def test_a_stored_row_without_the_field_is_refused(missing):
    """None says the tier did not record it; a row that lacks the key says nothing."""
    row = _rows("if p { require q }", "ast")[0]
    stored = row.to_dict()
    assert RequirementNode.from_dict(stored) == row
    del stored[missing]
    with pytest.raises(KeyError, match=missing):
        RequirementNode.from_dict(stored)


def test_a_stored_row_keeps_not_recorded_apart_from_no_test():
    """None is not an empty list: only one of them says that nothing encloses it."""
    unread = _rows("require q", "regex")[0]
    assert unread.to_dict()["conditions"] is None
    assert RequirementNode.from_dict(unread.to_dict()) == unread
    assert _rows("require q", "ast")[0].to_dict()["conditions"] == []
