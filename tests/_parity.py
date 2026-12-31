"""The one failure message of the tests that hold a hand-kept list to its source.

:func:`assert_members` compares a list with its source and, when they
disagree, names the list and the file it is in, the members missing and
extra, and the file to edit. The plugin's parity tests fail with the same
message, so a drift reads the same in either repository.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal


def assert_members(
    name: str,
    where: str,
    actual: Iterable[str],
    source_members: Iterable[str],
    *,
    source: str,
    relation: Literal["subset", "equal"],
    edit: str,
) -> None:
    """Assert that a hand-kept list agrees with its source.

    Args:
        name: The list's name, e.g. ``"TOOL_TIMEOUTS"``.
        where: The file the list is in, relative to the repository root.
        actual: The list's members.
        source_members: The members of the source it is held to.
        source: What the source is, in words, for the message.
        relation: ``"subset"`` when every member must be in the source,
            ``"equal"`` when the two must hold the same members.
        edit: The file to edit when they disagree.

    Raises:
        AssertionError: When the list and its source disagree.
    """
    have, want = set(actual), set(source_members)
    extra = sorted(have - want)
    missing = sorted(want - have) if relation == "equal" else []
    if not extra and not missing:
        return
    relation_words = "a subset of" if relation == "subset" else "equal to"
    lines = [f"{name} ({where}) is not {relation_words} {source}."]
    if missing:
        lines.append(f"  Missing (in the source, not in {name}): {missing}")
    if extra:
        lines.append(f"  Extra (in {name}, not in the source): {extra}")
    lines.append(f"  Edit {edit}, or the source if it is the one wrong.")
    raise AssertionError("\n".join(lines))
