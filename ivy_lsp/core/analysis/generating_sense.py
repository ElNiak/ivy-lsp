"""What a requirement demands of the ``_generating`` flag before it checks anything.

An Ivy tester sets ``_generating`` while it generates an action itself, and leaves it
unset when the action comes from the implementation under test. A requirement may
demand one of the two: by a condition around it (``if _generating { … }``), or by its
own formula, when that is an implication (``_generating & p -> q``).

A test demands a sense of the flag when the flag, or its negation, is the whole test or
one of its top-level conjuncts. The ``else`` of an ``if`` demands the opposite, and only
when the flag or its negation is the whole of the ``if``'s test: the ``else`` of
``if _generating & p`` runs with either sense.

A test is read as the senses of its conjuncts, from Ivy's syntax tree
(:func:`conjuncts_of_tree`) or from the words of its text (:func:`conjuncts_of_words`),
which give the same answer.
"""

from __future__ import annotations

from typing import Any, FrozenSet, Iterable, List, Optional, Sequence, Tuple

GENERATING = "generating"
NOT_GENERATING = "not_generating"
#: Nothing demands a sense: the requirement is checked with either.
EITHER = "either"
#: Both senses are demanded at once, so the requirement is never checked.
NEITHER = "neither"

_FLAG = "_generating"
_OPPOSITE = {GENERATING: NOT_GENERATING, NOT_GENERATING: GENERATING}
_CLOSING = {"(": ")", "[": "]", "{": "}"}
# Words whose operand reaches as far right as it can.
_SWALLOWING = frozenset(
    {"forall", "exists", "some", "lambda", "globally", "eventually"}
)
# Operators that bind looser than ``&``, and the ``:=`` of an ``if x := …`` test.
_LOOSER_THAN_AND = frozenset({"|", "->", "<->", ":="})


def demanded_sense(demands: Iterable[FrozenSet[str]]) -> str:
    """Put the demands on a requirement together.

    Args:
        demands: What each condition around it, and its own antecedent, demands.

    Returns:
        ``GENERATING``, ``NOT_GENERATING``, ``EITHER`` or ``NEITHER``.
    """
    senses = frozenset().union(*demands)
    if len(senses) == 2:
        return NEITHER
    return next(iter(senses), EITHER)


def demand_of(conjuncts: Sequence[Optional[str]]) -> FrozenSet[str]:
    """What a test demands before what it encloses runs.

    Args:
        conjuncts: The test, as :func:`conjuncts_of_tree` or
            :func:`conjuncts_of_words` reads it.

    Returns:
        The senses demanded.
    """
    return frozenset(sense for sense in conjuncts if sense is not None)


def demand_of_else(conjuncts: Sequence[Optional[str]]) -> FrozenSet[str]:
    """What the ``else`` of an ``if`` demands before it runs.

    Args:
        conjuncts: The ``if``'s test, as :func:`demand_of` takes it.

    Returns:
        The senses demanded.
    """
    if len(conjuncts) != 1 or conjuncts[0] is None:
        return frozenset()
    return frozenset({_OPPOSITE[conjuncts[0]]})


def conjuncts_of_tree(test: Any) -> List[Optional[str]]:
    """Read a formula of Ivy's syntax tree as the senses of its conjuncts.

    Args:
        test: The formula.

    Returns:
        One entry per top-level conjunct: the sense it demands, or None.
    """
    import ivy.ivy_ast as ia

    if isinstance(test, ia.And) and test.args:
        return [sense for arg in test.args for sense in conjuncts_of_tree(arg)]
    if _is_flag(test):
        return [GENERATING]
    if isinstance(test, ia.Not) and _is_flag(test.args[0]):
        return [NOT_GENERATING]
    return [None]


def antecedent_of_tree(formula: Any) -> List[Optional[str]]:
    """Read the antecedent of a requirement's formula in Ivy's syntax tree.

    Args:
        formula: The formula, labelled or not.

    Returns:
        The antecedent as :func:`conjuncts_of_tree` reads it; nothing when the formula
        is no implication.
    """
    import ivy.ivy_ast as ia

    if isinstance(formula, ia.LabeledFormula):
        formula = formula.formula
    if not isinstance(formula, ia.Implies):
        return []
    return conjuncts_of_tree(formula.args[0])


def _is_flag(node: Any) -> bool:
    return getattr(node, "rep", None) == _FLAG and not getattr(node, "args", ())


def conjuncts_of_words(words: Sequence[str]) -> List[Optional[str]]:
    """Read a test's text as the senses of its conjuncts.

    Args:
        words: The test's names, numbers and marks, in order, comments left out.

    Returns:
        One entry per top-level conjunct: the sense it demands, or None.
    """
    words = _without_parentheses(words)
    places = _top_level(words)
    if any(words[i] in _LOOSER_THAN_AND for i in places):
        return [None]
    ands = [i for i in places if words[i] == "&"]
    if ands:
        starts, ends = [0, *(i + 1 for i in ands)], [*ands, len(words)]
        return [
            sense
            for start, end in zip(starts, ends)
            for sense in conjuncts_of_words(words[start:end])
        ]
    if list(words) == [_FLAG]:
        return [GENERATING]
    if words and words[0] == "~" and list(_without_parentheses(words[1:])) == [_FLAG]:
        return [NOT_GENERATING]
    return [None]


def antecedent_of_words(words: Sequence[str]) -> List[Optional[str]]:
    """Read the antecedent of a requirement's formula in its text.

    Args:
        words: The formula's words, as :func:`conjuncts_of_words` takes them; a label
            may stand before it.

    Returns:
        The antecedent as :func:`conjuncts_of_words` reads it; nothing when the
        formula is no implication.
    """
    if words and words[0] == "[":
        words = words[_closing_place(words, 0) + 1 :]
    words = _without_parentheses(words)
    arrows = [i for i in _top_level(words) if words[i] in ("->", "<->")]
    # The two arrows bind alike, from the left, so the last one is the outermost.
    if not arrows or words[arrows[-1]] != "->":
        return []
    return conjuncts_of_words(words[: arrows[-1]])


def _without_parentheses(words: Sequence[str]) -> Sequence[str]:
    while words and words[0] == "(" and _closing_place(words, 0) == len(words) - 1:
        words = words[1:-1]
    return words


def _closing_place(words: Sequence[str], opening: int) -> int:
    """The place of the bracket that closes *opening*, else of the last word."""
    open_word, close_word = words[opening], _CLOSING[words[opening]]
    depth = 0
    for i in range(opening, len(words)):
        depth += (words[i] == open_word) - (words[i] == close_word)
        if depth == 0:
            return i
    return len(words) - 1


def _top_level(words: Sequence[str]) -> Tuple[int, ...]:
    """The places outside every bracket, up to a quantifier, which takes the rest."""
    places = []
    i = 0
    while i < len(words) and words[i] not in _SWALLOWING:
        if words[i] in _CLOSING:
            i = _closing_place(words, i)
        else:
            places.append(i)
        i += 1
    return tuple(places)
