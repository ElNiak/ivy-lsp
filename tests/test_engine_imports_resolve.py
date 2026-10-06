"""Every engine import resolves: a moved code module leaves no dangling importer.

Importing a module does not run the imports inside its functions, so the check
has two halves: every module is imported in a fresh interpreter, and every
import statement that names an engine module is resolved from the syntax tree,
at module level, inside a function and under ``TYPE_CHECKING``. Two more tests
cover engine paths that no import statement shows: a dotted engine path
written as a string literal, and a function handed to a child process, which
the child finds again by its defining module and qualified name.

Limits. One interpreter imports every module in sorted order, so an import
cycle that fails only when a given module is imported first is not caught. A
module path assembled at run time (an f-string, a join) is not a literal and is
not seen.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

import ivy_lsp

pytestmark = pytest.mark.unit

_PACKAGE = "ivy_lsp"
_PACKAGE_DIR = Path(ivy_lsp.__file__).resolve().parent
_ROOT = _PACKAGE_DIR.parent

# The path literals known not to resolve. ``SUBSYSTEM_MAP`` still names the
# ``tools`` package, which was deleted; no logger name matches it any more.
# The assertion is an equality: it fails on a new stale path, and it fails when
# a listed one is repaired while still listed here, so an exemption cannot
# outlive its defect. Whoever repairs the table empties this set in the same
# commit.
KNOWN_UNRESOLVED_PATHS: set[str] = {"ivy_lsp.tools"}

_PATH_LITERAL = re.compile(r"ivy_lsp(\.[A-Za-z_][A-Za-z0-9_]*)+")
# A dotted name passed to one of these is a logger name, not a module path.
_LOGGER_FACTORIES = frozenset({"getLogger", "get_logger"})

# Runs in a fresh interpreter, so every module is imported from nothing and the
# suite's own interpreter is left as it was. Questions and answers travel in
# two JSON files, not on stdout: an imported module may print.
_CHILD = """
import importlib
import json
import pickle
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    request = json.load(handle)
sys.path.insert(0, request["root"])
import ivy_lsp

report = {
    "package_file": ivy_lsp.__file__,
    "import_errors": {},
    "missing_attributes": [],
    "handed": [],
}
loaded = {}
for name in request["modules"]:
    try:
        loaded[name] = importlib.import_module(name)
    except (Exception, SystemExit) as exc:
        report["import_errors"][name] = f"{type(exc).__name__}: {exc}"
for target, attribute in request["attributes"]:
    if target in loaded and not hasattr(loaded[target], attribute):
        report["missing_attributes"].append([target, attribute])
for owner, attribute in request["handed"]:
    entry = {"owner": owner, "name": attribute, "path": None, "error": None}
    try:
        function = getattr(loaded[owner], attribute)
        entry["path"] = f"{function.__module__}.{function.__qualname__}"
        if pickle.loads(pickle.dumps(function)) is not function:
            entry["error"] = "it unpickles to a different object"
    except (Exception, SystemExit) as exc:
        entry["error"] = f"{type(exc).__name__}: {exc}"
    report["handed"].append(entry)
with open(sys.argv[2], "w", encoding="utf-8") as handle:
    json.dump(report, handle)
"""


@dataclass(frozen=True)
class _ImportSite:
    """One engine module named by an import statement, with one name taken from it."""

    where: str
    target: str
    name: str | None
    type_checking: bool


class _Engine:
    """The engine's source files, each parsed once."""

    def __init__(self) -> None:
        self.sources: dict[str, Path] = {}
        for path in sorted(_PACKAGE_DIR.rglob("*.py")):
            relative = path.relative_to(_ROOT).with_suffix("")
            parts = relative.parts[:-1] if path.stem == "__init__" else relative.parts
            self.sources[".".join(parts)] = path
        self.trees: dict[str, ast.Module] = {
            module: ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for module, path in self.sources.items()
        }
        self._bound: dict[str, set[str]] = {}

    def where(self, module: str, line: int) -> str:
        """Return ``path:line`` for a line of *module*, relative to the repo root."""
        return f"{self.sources[module].relative_to(_ROOT)}:{line}"

    def bound_names(self, module: str) -> set[str]:
        """Return every name the source of *module* binds, at any depth."""
        if module not in self._bound:
            names: set[str] = set()
            for node in ast.walk(self.trees[module]):
                if isinstance(
                    node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                ):
                    names.add(node.name)
                elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                    names.add(node.id)
                elif isinstance(node, ast.alias):
                    names.add((node.asname or node.name).split(".")[0])
            self._bound[module] = names
        return self._bound[module]


def _last_name(node: ast.expr) -> str:
    """Return the last name of a dotted expression: ``c`` for ``c`` and ``a.b.c``."""
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return ""


def _import_sites(engine: _Engine, module: str) -> list[_ImportSite]:
    """List every engine module that *module* imports, at any depth."""
    path = engine.sources[module]
    package = module if path.stem == "__init__" else module.rpartition(".")[0]
    sites: list[_ImportSite] = []

    def record(node: ast.Import | ast.ImportFrom, type_checking: bool) -> None:
        if isinstance(node, ast.Import):
            targets = [(alias.name, None) for alias in node.names]
        else:
            target = node.module or ""
            if node.level:
                base = package.split(".")
                base = base[: len(base) - (node.level - 1)]
                target = ".".join(base + ([node.module] if node.module else []))
            targets = [
                (target, None if alias.name == "*" else alias.name)
                for alias in node.names
            ]
        for target, name in targets:
            if target == _PACKAGE or target.startswith(_PACKAGE + "."):
                where = engine.where(module, node.lineno)
                sites.append(_ImportSite(where, target, name, type_checking))

    def visit(node: ast.AST, type_checking: bool) -> None:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            record(node, type_checking)
        elif isinstance(node, ast.If) and _last_name(node.test) == "TYPE_CHECKING":
            for child in node.body:
                visit(child, True)
            for child in node.orelse:
                visit(child, type_checking)
        else:
            # An import is a statement, so no expression is descended into.
            for child in ast.iter_child_nodes(node):
                if not isinstance(child, ast.expr):
                    visit(child, type_checking)

    visit(engine.trees[module], False)
    return sites


def _path_literals(tree: ast.Module) -> list[tuple[int, str]]:
    """List the string literals of a module that are shaped like an engine path."""
    logger_names: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _last_name(node.func) in _LOGGER_FACTORIES:
            arguments = [*node.args, *(keyword.value for keyword in node.keywords)]
            logger_names.update(id(argument) for argument in arguments)
    return [
        (node.lineno, node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and _PATH_LITERAL.fullmatch(node.value)
        and id(node) not in logger_names
    ]


def _path_resolves(engine: _Engine, dotted: str) -> bool:
    """Tell whether a dotted path names an engine module, or a name bound in one."""
    if dotted in engine.sources:
        return True
    parent, _, last = dotted.rpartition(".")
    return parent in engine.sources and last in engine.bound_names(parent)


def _spawn_walk(tree: ast.Module) -> tuple[list[tuple[int, str]], list[int]]:
    """Find the functions a module hands to a child process, from its syntax.

    Three shapes are read: ``Process(target=f)``,
    ``ProcessPoolExecutor(initializer=f)``, and ``pool.submit(f, ...)`` or
    ``pool.map(f, ...)`` on a name bound to such a pool.

    Args:
        tree: The module's syntax tree.

    Returns:
        The ``(line, function name)`` pairs found, and the lines of the calls
        that start a process but hand it no function this walk can name.
    """
    handed: list[tuple[int, str]] = []
    unseen: list[int] = []
    pool_calls: dict[int, ast.Call] = {}
    bound_as: dict[int, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            callee = _last_name(node.func)
            keywords = {keyword.arg: keyword.value for keyword in node.keywords}
            if callee == "Process" and "target" in keywords:
                _file_handed(keywords["target"], node.lineno, handed, unseen)
            elif callee == "ProcessPoolExecutor":
                pool_calls[id(node)] = node
                initializer = keywords.get("initializer")
                if initializer is not None and not _is_none(initializer):
                    _file_handed(initializer, node.lineno, handed, unseen)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                bound_as[id(node.value)] = ast.unparse(target)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    bound_as[id(item.context_expr)] = ast.unparse(item.optional_vars)

    pools = {
        bound_as[key]: call.lineno
        for key, call in pool_calls.items()
        if key in bound_as
    }
    unseen += [call.lineno for key, call in pool_calls.items() if key not in bound_as]
    fed: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("submit", "map")
            and node.args
            and ast.unparse(node.func.value) in pools
        ):
            before = len(handed)
            _file_handed(node.args[0], node.lineno, handed, unseen)
            if len(handed) > before:
                fed.add(ast.unparse(node.func.value))
    unseen += [line for pool, line in pools.items() if pool not in fed]
    return handed, sorted(unseen)


def _is_none(node: ast.expr) -> bool:
    """Tell whether an expression is the literal ``None``."""
    return isinstance(node, ast.Constant) and node.value is None


def _file_handed(
    value: ast.expr, line: int, handed: list[tuple[int, str]], unseen: list[int]
) -> None:
    """File a function handed to a child under its name, or as one not nameable."""
    if isinstance(value, ast.Name):
        handed.append((line, value.id))
    else:
        unseen.append(line)


@pytest.fixture(scope="module")
def engine() -> _Engine:
    """Parse the engine's source once for the module."""
    return _Engine()


@pytest.fixture(scope="module")
def import_sites(engine: _Engine) -> list[_ImportSite]:
    """List every import of an engine module in the engine."""
    return [site for module in engine.sources for site in _import_sites(engine, module)]


@pytest.fixture(scope="module")
def spawn_entries(engine: _Engine) -> tuple[list[tuple[str, int, str]], list[str]]:
    """List what the engine hands to child processes, and the calls not readable."""
    handed: list[tuple[str, int, str]] = []
    unseen: list[str] = []
    for module, tree in engine.trees.items():
        found, blind = _spawn_walk(tree)
        handed += [(module, line, name) for line, name in found]
        unseen += [engine.where(module, line) for line in blind]
    return handed, unseen


@pytest.fixture(scope="module")
def child_report(engine, import_sites, spawn_entries, tmp_path_factory) -> dict:
    """Have one fresh interpreter import the engine and answer the walk's questions."""
    attributes = sorted(
        {
            (site.target, site.name)
            for site in import_sites
            if site.name is not None
            and not site.type_checking
            and site.target in engine.sources
            and f"{site.target}.{site.name}" not in engine.sources
        }
    )
    request = {
        "root": str(_ROOT),
        "modules": [m for m in engine.sources if m.rpartition(".")[2] != "__main__"],
        "attributes": attributes,
        "handed": sorted({(module, name) for module, _, name in spawn_entries[0]}),
    }
    folder = tmp_path_factory.mktemp("engine-imports")
    request_file, report_file = folder / "request.json", folder / "report.json"
    request_file.write_text(json.dumps(request), encoding="utf-8")
    done = subprocess.run(
        [sys.executable, "-c", _CHILD, str(request_file), str(report_file)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, f"the child interpreter failed:\n{done.stderr[-2000:]}"
    report = json.loads(report_file.read_text(encoding="utf-8"))
    imported_from = Path(report["package_file"]).resolve().parent
    assert (
        imported_from == _PACKAGE_DIR
    ), f"the child imported {imported_from}, but the walk read {_PACKAGE_DIR}"
    return report


def test_every_engine_module_imports_in_a_fresh_interpreter(engine, child_report):
    """No engine module raises when a fresh interpreter imports it."""
    assert len(engine.sources) > 1, "the walk found no engine module"
    errors = child_report["import_errors"]
    assert not errors, "\n".join(
        f"{module}: {error}" for module, error in sorted(errors.items())
    )


def test_every_engine_import_statement_resolves(engine, import_sites, child_report):
    """An import of an engine module names a module that exists and a name it holds.

    A name imported under ``TYPE_CHECKING`` is looked up in the target's source,
    because a module may bind it only under its own ``TYPE_CHECKING`` and then
    never holds it at run time. Every other name is looked up on the imported
    module.
    """
    assert import_sites, "the walk found no import of an engine module"
    missing = {tuple(pair) for pair in child_report["missing_attributes"]}
    unresolved = []
    for site in import_sites:
        if site.target not in engine.sources:
            unresolved.append(f"{site.where}: no engine module {site.target}")
        elif site.name is None or f"{site.target}.{site.name}" in engine.sources:
            continue
        elif site.type_checking:
            if site.name not in engine.bound_names(site.target):
                unresolved.append(
                    f"{site.where}: {site.target} binds no name {site.name}"
                )
        elif (site.target, site.name) in missing:
            unresolved.append(f"{site.where}: {site.target} has no name {site.name}")
    assert not unresolved, "\n".join(unresolved)


def test_every_engine_path_literal_resolves(engine):
    """A dotted engine path written as a string names a module or a name in one."""
    literals = [
        (value, engine.where(module, line))
        for module, tree in engine.trees.items()
        for line, value in _path_literals(tree)
    ]
    assert literals, "the walk found no engine path written as a string literal"
    unresolved = {
        value: where for value, where in literals if not _path_resolves(engine, value)
    }
    assert set(unresolved) == KNOWN_UNRESOLVED_PATHS, (
        "unresolved engine paths: "
        + (", ".join(f"{v} ({w})" for v, w in sorted(unresolved.items())) or "none")
        + f"; known: {sorted(KNOWN_UNRESOLVED_PATHS) or 'none'}"
    )


def test_every_function_handed_to_a_child_process_is_found_by_the_child(
    spawn_entries, child_report
):
    """A function handed to a child process resolves by the path the child gets.

    A spawned child receives a function as its defining module and qualified
    name and imports it again, so the function must pickle and unpickle to
    itself in a fresh interpreter.
    """
    handed, unseen = spawn_entries
    assert not unseen, (
        "a call starts a process but hands it no function this test can name, "
        "so the walk must learn its shape: " + ", ".join(unseen)
    )
    assert handed, "the walk found no function handed to a child process"
    failures = [
        f"{entry['owner']} hands {entry['name']}: {entry['error']}"
        for entry in child_report["handed"]
        if entry["error"]
    ]
    assert not failures, "\n".join(failures)
