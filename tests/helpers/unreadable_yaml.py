"""One YAML value of each kind that makes the file holding it unreadable.

Written after a key (``b"text: " + value``), each value makes ``yaml.safe_load``
raise, or the file is not UTF-8. The ids name the error a reader must then catch.
"""

from __future__ import annotations

import pytest

_VALUES = {
    "YAMLError": b"[unclosed\n  : : :\n",
    "UnicodeDecodeError": b"caf\xe9\n",
    "ValueError": b"2026-99-99\n",
    "AttributeError": b"!!timestamp soon\n",
    "KeyError": b"!!bool perhaps\n",
    "IndexError": b"!!int\n",
    "TypeError": b"!!timestamp {=: 1}\n",
    "OverflowError": b"1" + b":00" * 200 + b".0\n",
    "RecursionError": b"[" * 1000 + b"]" * 1000 + b"\n",
}

#: Runs a test once per value, passed as ``value``.
UNREADABLE_VALUES = pytest.mark.parametrize(
    "value", list(_VALUES.values()), ids=list(_VALUES)
)


def kind_said(value: bytes) -> str:
    """What the reason given for *value* starts with: its error's name and a colon.

    Empty for broken YAML, whose own text explains it.
    """
    [name] = [name for name, listed in _VALUES.items() if listed == value]
    return "" if name == "YAMLError" else f"{name}: "
