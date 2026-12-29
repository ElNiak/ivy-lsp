"""No test reaches a private name of an engine source module.

A test that imports, reads or patches an underscore-prefixed name of an
``ivy_lsp`` module is tied to that module's implementation, not its interface.
This file finds every such reach under ``tests/`` from each file's syntax tree
and compares the (module, name) pairs it finds with ``HELD`` in
``tests/_private_name_reach_allowlist.py``, grouped by the subject of the rewrite
or design that will end them, or, under a ``kept:`` key, that would have ended
them but is not planned. The comparison is an equality, so the list can only
shrink: a new reach fails, and so does an entry whose reach is gone, until
whoever removed the reach deletes the entry in the same commit.

A reach is counted in any of these forms, anywhere in a test file (a test, a
fixture, a helper, ``conftest.py``):

1. ``from ivy_lsp.m import _x``;
2. ``m._x``, where ``m`` names an engine module;
3. a dotted string literal such as ``"ivy_lsp.m._x"`` (a ``patch`` target,
   written in place or held in a constant), counted at its first private
   segment after the module;
4. ``patch.object(t, "_x")`` and ``setattr(t, "_x", ...)``, ``monkeypatch``'s
   included, on a module, an engine class or any other object;
5. ``C._x``, where ``C`` is a name imported from an engine module;
6. an import of a private module, ``ivy_lsp.p._m``, counted as ``(ivy_lsp.p, _m)``;
7. ``obj._x`` on any other object, when an engine class defines ``_x``
   privately (a ``self._x`` or ``cls._x`` assignment, or a private name in a
   class body), counted against every engine module that defines it. Form 4
   on such an object counts the same way.

A name is private when it starts with an underscore and is not a dunder.
``self._x`` and ``cls._x`` are the test's own, and so is ``obj._x`` when the
test file itself defines ``_x`` privately on one of its own classes.

Limits. A path assembled at run time (an f-string, a join) is not a literal and
is not seen, and neither is ``getattr`` with a computed name. Form 7 matches by
name, not by type, so it also counts an object that is not an engine instance
when its attribute shares a private name with an engine class.
"""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pytest

import ivy_lsp
from tests._private_name_reach_allowlist import HELD

pytestmark = pytest.mark.unit

_PACKAGE_DIR = Path(ivy_lsp.__file__).resolve().parent
_ROOT = _PACKAGE_DIR.parent
_TESTS_DIR = Path(__file__).resolve().parent
# The guard and its allowlist name private reach as data; they are not reach.
_NOT_SCANNED = frozenset(
    {Path(__file__).resolve(), _TESTS_DIR / "_private_name_reach_allowlist.py"}
)

_DOTTED = re.compile(r"ivy_lsp(\.[A-Za-z_][A-Za-z0-9_]*)+")
_PATCHERS = ("patch.object", "setattr")


def _is_private(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def _private_class_names(tree: ast.Module) -> set[str]:
    """Return every private name *tree* defines on a class or an instance."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.ctx, ast.Store)
            and isinstance(node.value, ast.Name)
            and node.value.id in ("self", "cls")
            and _is_private(node.attr)
        ):
            names.add(node.attr)
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    targets = [item.name]
                elif isinstance(item, ast.Assign):
                    targets = [t.id for t in item.targets if isinstance(t, ast.Name)]
                elif isinstance(item, ast.AnnAssign) and isinstance(
                    item.target, ast.Name
                ):
                    targets = [item.target.id]
                else:
                    targets = []
                names.update(t for t in targets if _is_private(t))
    return names


@dataclass(frozen=True)
class _Reach:
    """One private name of one engine module, reached at one place in a test."""

    module: str
    name: str
    where: str


class _Engine:
    """The engine's modules, and the modules that define each private class name."""

    def __init__(self) -> None:
        self.modules: set[str] = set()
        self.defined_by: dict[str, set[str]] = defaultdict(set)
        for path in sorted(_PACKAGE_DIR.rglob("*.py")):
            relative = path.relative_to(_ROOT).with_suffix("")
            parts = relative.parts[:-1] if path.stem == "__init__" else relative.parts
            module = ".".join(parts)
            self.modules.add(module)
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for name in _private_class_names(tree):
                self.defined_by[name].add(module)

    def split(self, dotted: str) -> tuple[str, list[str]] | None:
        """Split *dotted* into its longest engine-module prefix and the rest."""
        parts = dotted.split(".")
        for end in range(len(parts), 0, -1):
            if ".".join(parts[:end]) in self.modules:
                return ".".join(parts[:end]), parts[end:]
        return None


class _TestFile:
    """The private reach of one test file."""

    def __init__(self, engine: _Engine, path: Path) -> None:
        self.engine = engine
        self.label = str(path.relative_to(_ROOT))
        self.tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        self.own_names = _private_class_names(self.tree)
        # A local name bound to an engine module, and one bound to a name taken
        # from an engine module, each mapped to that module.
        self.module_alias: dict[str, str] = {}
        self.taken_from: dict[str, str] = {}
        self.found: list[_Reach] = []
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in engine.modules and alias.asname:
                        self.module_alias[alias.asname] = alias.name
            elif isinstance(node, ast.ImportFrom) and node.module in engine.modules:
                for alias in node.names:
                    local = alias.asname or alias.name
                    full = f"{node.module}.{alias.name}"
                    if full in engine.modules:
                        self.module_alias[local] = full
                    else:
                        self.taken_from[local] = node.module

    def _add(self, module: str, name: str, node: ast.stmt | ast.expr) -> None:
        self.found.append(_Reach(module, name, f"{self.label}:{node.lineno}"))

    def _private_module(self, dotted: str, node: ast.stmt | ast.expr) -> None:
        """Form 6: count the first private segment of an engine module path."""
        parts = dotted.split(".")
        for index, part in enumerate(parts[1:], start=1):
            if _is_private(part):
                self._add(".".join(parts[:index]), part, node)
                return

    def _module_of(self, node: ast.expr) -> str | None:
        """Return the engine module *node* names, if it names one."""
        if isinstance(node, ast.Name):
            if node.id in self.module_alias:
                return self.module_alias[node.id]
            if node.id == "ivy_lsp":
                return "ivy_lsp"
            return None
        dotted = ast.unparse(node)
        return dotted if dotted in self.engine.modules else None

    def _owner_of(self, node: ast.expr) -> str | None:
        """Return the module of an engine module or a name taken from one."""
        module = self._module_of(node)
        if module is not None:
            return module
        if isinstance(node, ast.Name):
            return self.taken_from.get(node.id)
        if isinstance(node, ast.Attribute):
            return self._module_of(node.value)
        return None

    def _instance(self, owner: ast.expr, name: str, node: ast.stmt | ast.expr) -> None:
        """Form 7: count *name* against every engine module that defines it."""
        if isinstance(owner, ast.Name) and owner.id in ("self", "cls"):
            return
        if name in self.own_names:
            return
        for module in sorted(self.engine.defined_by.get(name, ())):
            self._add(module, name, node)

    def scan(self) -> list[_Reach]:
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("ivy_lsp."):
                        self._private_module(alias.name, node)
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.startswith("ivy_lsp."):
                    self._private_module(node.module, node)
                if node.module in self.engine.modules:
                    for alias in node.names:
                        if _is_private(alias.name):
                            self._add(node.module, alias.name, node)
            elif isinstance(node, ast.Attribute) and _is_private(node.attr):
                owner = self._owner_of(node.value)
                if owner is not None:
                    self._add(owner, node.attr, node)
                else:
                    self._instance(node.value, node.attr, node)
            elif isinstance(node, ast.Call):
                self._patch_call(node)
            elif (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and _DOTTED.fullmatch(node.value)
            ):
                self._dotted(node.value, node)
        return self.found

    def _patch_call(self, node: ast.Call) -> None:
        """Form 4: ``patch.object(t, "_x")`` and ``setattr(t, "_x", ...)``."""
        if len(node.args) < 2 or not ast.unparse(node.func).endswith(_PATCHERS):
            return
        target, attribute = node.args[0], node.args[1]
        if not (
            isinstance(attribute, ast.Constant)
            and isinstance(attribute.value, str)
            and _is_private(attribute.value)
        ):
            return
        owner = self._owner_of(target)
        if owner is not None:
            self._add(owner, attribute.value, node)
        else:
            self._instance(target, attribute.value, node)

    def _dotted(self, dotted: str, node: ast.stmt | ast.expr) -> None:
        """Forms 3 and 6: a dotted engine path written as a string."""
        split = self.engine.split(dotted)
        if split is None:
            return
        module, rest = split
        self._private_module(module, node)
        for part in rest:
            if _is_private(part):
                self._add(module, part, node)
                return


def _scan() -> list[_Reach]:
    engine = _Engine()
    found: list[_Reach] = []
    for path in sorted(_TESTS_DIR.rglob("*.py")):
        if path.resolve() in _NOT_SCANNED:
            continue
        found.extend(_TestFile(engine, path).scan())
    return found


@pytest.fixture(scope="module")
def reach() -> dict[tuple[str, str], list[str]]:
    """Every private (module, name) a test reaches, with where it is reached."""
    places: dict[tuple[str, str], list[str]] = defaultdict(list)
    for found in _scan():
        places[(found.module, found.name)].append(found.where)
    return dict(places)


def _held() -> dict[tuple[str, str], str]:
    return {entry: holder for holder, entries in HELD.items() for entry in entries}


def test_the_scan_finds_reach(reach):
    assert reach, "the scan found no private reach at all; the collector is broken"


def test_every_private_reach_is_held(reach):
    held = _held()
    unheld = sorted(
        f"{where} -> {module}.{name}"
        for (module, name), places in reach.items()
        if (module, name) not in held
        for where in places
    )
    assert not unheld, (
        "tests reach private engine names that no entry of HELD holds; go through the "
        "public interface instead:\n" + "\n".join(unheld)
    )


def test_every_allowlist_entry_is_still_reached(reach):
    stale = sorted(
        f"{module}.{name} (held by {holder})"
        for (module, name), holder in _held().items()
        if (module, name) not in reach
    )
    assert not stale, (
        "allowlist entries no test reaches any more; delete them from "
        "tests/_private_name_reach_allowlist.py:\n" + "\n".join(stale)
    )


def test_each_entry_has_one_holder():
    holders: dict[tuple[str, str], list[str]] = defaultdict(list)
    for holder, entries in HELD.items():
        for entry in entries:
            holders[entry].append(holder)
    shared = sorted(
        f"{module}.{name}: {', '.join(names)}"
        for (module, name), names in holders.items()
        if len(names) > 1
    )
    assert not shared, "allowlist entries listed under two holders:\n" + "\n".join(
        shared
    )
