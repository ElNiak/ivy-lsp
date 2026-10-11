"""Vulture finds no dead code the whitelist does not hold, and the whitelist holds nothing stale.

The scan reads ``[tool.vulture]`` from the engine's ``pyproject.toml`` through
vulture's own configuration loader, so ``vulture`` run from the repository root
reports the same findings. A finding is keyed by its path relative to the
repository root, vulture's kind and the name. A name can repeat in one file, so
findings and entries are counted, not collected into a set. Line numbers are
left out, so an edit above an entry does not move it.

The two equality tests make the whitelist only shrink. A new finding fails the
first: delete the dead code, or, when the code is used in a way vulture cannot
see, add a rule to ``[tool.vulture]`` (a registration decorator, a name a
framework injects) or an entry under the reason it stays. An entry whose code
was deleted or became used fails the second: delete the entry in the same
commit.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
import vulture
from _vulture_whitelist import WHITELISTED
from vulture.config import make_config
from vulture.core import Item

import ivy_lsp

pytestmark = pytest.mark.unit

_ROOT = Path(ivy_lsp.__file__).resolve().parent.parent

Entry = tuple[str, str, str]


def _scan() -> list[Item]:
    config = make_config(["--config", str(_ROOT / "pyproject.toml")])
    scavenger = vulture.Vulture(
        ignore_names=config["ignore_names"],
        ignore_decorators=config["ignore_decorators"],
    )
    scavenger.scavenge(
        [str(_ROOT / path) for path in config["paths"]], exclude=config["exclude"]
    )
    return scavenger.get_unused_code(min_confidence=config["min_confidence"])


def _key(item: Item) -> Entry:
    path = Path(item.filename).resolve().relative_to(_ROOT).as_posix()
    return (path, item.typ, item.name)


@pytest.fixture(scope="module")
def findings() -> list[Item]:
    return _scan()


def _whitelisted() -> Counter[Entry]:
    counted: Counter[Entry] = Counter()
    for entries in WHITELISTED.values():
        counted.update(entries)
    return counted


def test_the_scan_finds_something(findings: list[Item]) -> None:
    assert findings, "vulture found nothing: the configured paths read no file"


def test_every_vulture_finding_is_whitelisted(
    findings: list[Item],
) -> None:
    unlisted = Counter(_key(item) for item in findings) - _whitelisted()
    reports = sorted(
        item.get_report() for item in findings if unlisted.get(_key(item), 0) > 0
    )
    assert (
        not unlisted
    ), "vulture reports dead code the whitelist does not hold:\n" + "\n".join(reports)


def test_every_whitelist_entry_is_still_a_finding(
    findings: list[Item],
) -> None:
    stale = _whitelisted() - Counter(_key(item) for item in findings)
    reasons = {
        entry: reason for reason, entries in WHITELISTED.items() for entry in entries
    }
    assert not stale, "whitelist entries vulture no longer reports:\n" + "\n".join(
        f"{path}: {kind} {name!r} (x{count}), under {reasons[(path, kind, name)]!r}"
        for (path, kind, name), count in sorted(stale.items())
    )


def test_no_entry_is_listed_under_two_reasons() -> None:
    seen: dict[Entry, str] = {}
    doubled = []
    for reason, entries in WHITELISTED.items():
        for entry in set(entries):
            if entry in seen:
                doubled.append(f"{entry} under {seen[entry]!r} and {reason!r}")
            seen[entry] = reason
    assert not doubled, "\n".join(doubled)
