"""Match the names in Ivy formula text against the declared state variables."""

from __future__ import annotations

import re
from typing import AbstractSet, List, Optional

# A name in formula text, dots and all. Ivy's parser prints a monitor's own
# parameter as ``fml:x`` and a local as ``loc:x``: a ``:`` is part of the name, so
# neither is taken for a state variable ``x``. What follows a ``.`` that no name
# precedes (``f(X).src``) is a field, never a name of its own.
_NAME_RE = re.compile(r"(?<![\w.:])[a-zA-Z_][\w.:]*")


def match_state_var(name: str, known_vars: AbstractSet[str]) -> Optional[str]:
    """Find the state variable a dotted name reads or writes.

    Ivy reads ``pkt.src`` as the field ``src`` of ``pkt`` when no declaration has the
    whole name, so the longest dotted prefix that is a state variable is the one
    meant. A map's element is cut in the same way, brackets and all:
    ``m[k.l].src`` is of ``m``. The end of a name, or a part inside it, never is.

    Args:
        name: The name as the formula or the assignment has it.
        known_vars: The state variables' qualified names.

    Returns:
        *name* when it is a state variable, else its longest prefix that is one,
        else None.
    """
    while name:
        if name in known_vars:
            return name
        name = _without_last_step(name)
    return None


def _without_last_step(name: str) -> str:
    """Cut a name's last field, or the brackets that end it and what they hold."""
    if not name.endswith("]"):
        return name.rpartition(".")[0]
    depth = 0
    for i in range(len(name) - 1, -1, -1):
        depth += (name[i] == "]") - (name[i] == "[")
        if depth == 0:
            return name[:i]
    return ""


def extract_state_var_references_text(
    formula_text: str, known_vars: AbstractSet[str]
) -> List[str]:
    """Name the state variables a formula's text reads.

    Args:
        formula_text: The formula, as any extraction tier writes it.
        known_vars: The state variables' qualified names.

    Returns:
        Each state variable :func:`match_state_var` finds for a name in the text,
        once, in the order of first appearance.
    """
    if not formula_text or not known_vars:
        return []
    matched = (
        match_state_var(m.group().rstrip(".:"), known_vars)
        for m in _NAME_RE.finditer(formula_text)
    )
    return list(dict.fromkeys(name for name in matched if name is not None))
