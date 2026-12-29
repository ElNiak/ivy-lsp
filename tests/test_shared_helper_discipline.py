"""No test file takes a module out of the table by hand; none is imported.

First rule: no test file takes a module out of ``sys.modules`` by hand. A module
taken out and not put back is imported again by a later test, as a second copy whose
classes are not the first copy's. ``packages_dropped`` in
``tests/helpers/module_table.py`` takes packages out for a block and puts the
table back. This file reads the syntax tree of every other file under ``tests/``
and finds two forms of removal: ``del sys.modules[...]``, and a call of the
table's ``pop``, ``popitem``, ``clear`` or ``__delitem__``. It knows ``sys`` and
the table by any name an ``import sys`` or a ``from sys import modules`` of that
file gives them.

``monkeypatch.delitem``, ``monkeypatch.setitem`` and ``patch.dict`` are not
refused: each puts the table back itself.

Limits. Any other form passes unseen. Examples are ``operator.delitem``, a new
table assigned to ``sys.modules``, a table reached through another variable, and
a removal inside a string, such as the script of a child process. A module put
into the table and left there is not a removal.

Second rule: no file under ``tests/`` imports a test file. A file that does is tied
to how the test file is written: a rename or a changed fixture there breaks tests
that have nothing to do with it, and importing it runs its module-level code. A
helper that a second file needs moves to a module of ``tests/helpers/``, and both
files import it from there. A fixture that they share moves there too, under a name
that no test file defines, and ``tests/conftest.py`` names its module in
``pytest_plugins``.

A test file is a ``test_*.py`` under ``tests/``, in a subfolder too. An import counts
wherever in a file it stands, in a function's body too, and in any of these forms:

1. ``from tests.test_a import _run`` and ``from tests import test_a``;
2. ``import tests.test_a``;
3. ``import_module("tests.test_a")`` and ``__import__("tests.test_a")``, when the name
   is a string literal.

A relative import counts like the absolute one, and so does a name without its
leading ``tests.``, since pytest puts ``tests/`` itself on ``sys.path``.

Limits. Any other form passes unseen. Examples are a module name put together at run
time; ``pytest.importorskip``; a loader reached through another variable; a test file
loaded by its path, named in ``pytest_plugins`` or in a patch target, or reached as an
attribute of ``tests``; an import inside a string, such as the script of a child
process; a name that a helper module passes on. A relative name given to
``import_module`` with a package that is not a string literal is read as if the package
were the file's own.
"""

from __future__ import annotations

import ast
import sys
import types
from collections import defaultdict
from collections.abc import Collection
from pathlib import Path

import pytest

from tests.helpers.module_table import packages_dropped

pytestmark = pytest.mark.unit

_TESTS_DIR = Path(__file__).resolve().parent
_HELPER = _TESTS_DIR / "helpers" / "module_table.py"
_REMOVERS = frozenset({"pop", "popitem", "clear", "__delitem__"})


def _removals(source: str) -> list[int]:
    """Return the line of each removal in *source* of a form named above."""
    tree = ast.parse(source)
    sys_names: set[str] = set()
    table_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            sys_names.update(a.asname or a.name for a in node.names if a.name == "sys")
        elif isinstance(node, ast.ImportFrom) and node.module == "sys":
            table_names.update(
                a.asname or a.name for a in node.names if a.name == "modules"
            )

    def is_table(node: ast.expr) -> bool:
        if isinstance(node, ast.Name):
            return node.id in table_names
        return (
            isinstance(node, ast.Attribute)
            and node.attr == "modules"
            and isinstance(node.value, ast.Name)
            and node.value.id in sys_names
        )

    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Del):
            if is_table(node.value):
                lines.append(node.lineno)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in _REMOVERS and is_table(node.func.value):
                lines.append(node.lineno)
    return sorted(lines)


def test_no_test_file_removes_a_module_by_hand():
    files = sorted(_TESTS_DIR.rglob("*.py"))
    # A scan that misses files, those in a subfolder among them, shows nothing.
    assert {_HELPER, Path(__file__).resolve()} <= set(files)
    found = [
        f"{path.relative_to(_TESTS_DIR.parent)}:{line}"
        for path in files
        if path != _HELPER
        for line in _removals(path.read_text(encoding="utf-8"))
    ]
    assert not found, (
        "these lines take a module out of sys.modules by hand; use packages_dropped "
        "from tests/helpers/module_table.py instead:\n" + "\n".join(found)
    )


def test_the_shared_helper_is_where_modules_are_removed():
    """The control: the scan sees the removals of the one file that may hold them."""
    assert _removals(_HELPER.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "source",
    [
        "import sys\ndel sys.modules['a']",
        "import sys\ndel x, sys.modules['a']",
        "import sys\nsys.modules.pop('a', None)",
        "import sys\nsys.modules.popitem()",
        "import sys\nsys.modules.clear()",
        "import sys\nsys.modules.__delitem__('a')",
        "import sys as system\nsystem.modules.pop('a')",
        "from sys import modules\ndel modules['a']",
        "from sys import modules as table\ntable.pop('a')",
    ],
)
def test_a_removal_by_hand_is_found(source):
    assert _removals(source) == [2]


@pytest.mark.parametrize(
    "source",
    [
        "import sys\nmonkeypatch.delitem(sys.modules, 'a')",
        "import sys\nmonkeypatch.setitem(sys.modules, 'a', None)",
        "import sys\npatch.dict(sys.modules, {'a': None})",
        "import sys\nsys.modules['a'] = None",
        "import sys\nsys.modules.get('a')",
        "import sys\ndel cache[sys.modules['a']]",
        "modules = {}\nmodules.pop('a')",
        "script = \"import sys; del sys.modules['a']\"",
    ],
)
def test_what_is_not_a_removal_by_hand_is_left_alone(source):
    assert _removals(source) == []


@pytest.fixture
def table(monkeypatch):
    """A package with a submodule, and a module whose name only starts like it."""
    modules = {n: types.ModuleType(n) for n in ("pkg_t", "pkg_t.sub", "pkg_t_other")}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return modules


def test_packages_dropped_takes_out_the_package_and_its_submodules_only(table):
    with packages_dropped("pkg_t"):
        assert "pkg_t" not in sys.modules
        assert "pkg_t.sub" not in sys.modules
        assert sys.modules["pkg_t_other"] is table["pkg_t_other"]


def test_packages_dropped_puts_the_table_back_when_the_block_raises(table):
    before = dict(sys.modules)
    with pytest.raises(RuntimeError, match="in the block"):
        with packages_dropped("pkg_t"):
            sys.modules["pkg_t"] = types.ModuleType("pkg_t")
            sys.modules["pkg_t_other"] = None
            sys.modules["added_in_the_block"] = types.ModuleType("added_in_the_block")
            raise RuntimeError("in the block")
    assert sys.modules == before


# A name one file takes from a test file: (the test file, the file that imports it,
# the name). The name is ``*`` when the test file is imported as a whole.
_Case = tuple[str, str, str]


def _absolute(name: str, package: tuple[str, ...]) -> str:
    """Return the module *name* means in a file of *package*, its dots resolved."""
    bare = name.lstrip(".")
    level = len(name) - len(bare)
    parts = package[: len(package) - level + 1] if level else ()
    return ".".join([*parts, bare] if bare else parts)


def _loader_names(tree: ast.Module) -> set[str]:
    """Return the names by which a file calls ``import_module`` or ``__import__``."""
    return {"import_module", "__import__"} | {
        alias.asname
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "importlib"
        for alias in node.names
        if alias.name == "import_module" and alias.asname
    }


def _literals(nodes: list[ast.expr]) -> list[str]:
    """Return the value of each string literal among *nodes*."""
    return [
        node.value
        for node in nodes
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]


def _imported(
    node: ast.AST, package: tuple[str, ...], loaders: Collection[str]
) -> list[tuple[str, str]]:
    """List what *node* imports, as (module, name) pairs.

    A name taken from a module may itself be a module, so it is listed both ways.
    """
    if isinstance(node, ast.Import):
        return [(alias.name, "*") for alias in node.names]
    if isinstance(node, ast.ImportFrom):
        module = _absolute("." * node.level + (node.module or ""), package)
        names = [alias.name for alias in node.names]
        return [(module, n) for n in names] + [(f"{module}.{n}", "*") for n in names]
    if isinstance(node, ast.Call):
        called = node.func
        name = called.attr if isinstance(called, ast.Attribute) else ast.unparse(called)
        given = [*node.args[:1], *(k.value for k in node.keywords if k.arg == "name")]
        anchor = [
            *node.args[1:2],
            *(k.value for k in node.keywords if k.arg == "package"),
        ]
        if name in loaders:
            for value in _literals(anchor):
                package = tuple(value.split("."))
            return [(_absolute(value, package), "*") for value in _literals(given)]
    return []


def _test_file_imports(
    file: str, source: str, test_files: Collection[str]
) -> list[tuple[_Case, int]]:
    """List each name that a file imports from a test file, with its line.

    Args:
        file: The file's path from the repository root, ``tests/test_b.py``.
        source: Its text.
        test_files: The path of every test file.

    Returns:
        (case, line) pairs.
    """
    tree = ast.parse(source, filename=file)
    package = Path(file).parent.parts
    loaders = _loader_names(tree)
    return [
        ((path, file, name), node.lineno)
        for node in ast.walk(tree)
        for module, name in _imported(node, package, loaders)
        for path in (
            f"{module.replace('.', '/')}.py",
            f"tests/{module.replace('.', '/')}.py",
        )
        if path in test_files
    ]


def _cases(tests_dir: Path) -> dict[_Case, list[int]]:
    """Return every name a file under *tests_dir* takes from a test file, by line."""
    sources = {
        path.relative_to(tests_dir.parent).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(tests_dir.rglob("*.py"))
    }
    test_files = {file for file in sources if Path(file).match("test_*.py")}
    lines: dict[_Case, list[int]] = defaultdict(list)
    for file, source in sources.items():
        for case, line in _test_file_imports(file, source, test_files):
            lines[case].append(line)
    return dict(lines)


@pytest.fixture(scope="module")
def cases() -> dict[_Case, list[int]]:
    """Every name a file under ``tests/`` takes from a test file, by line."""
    return _cases(_TESTS_DIR)


def _named(cases: dict[_Case, list[int]]) -> list[str]:
    """Name each import in *cases* by its line."""
    return sorted(
        f"{file}:{line} imports {name} from {shared}"
        for (shared, file, name), lines in cases.items()
        for line in lines
    )


def test_no_file_imports_a_test_file(cases):
    found = _named(cases)
    assert not found, (
        "these imports take a name from a test file. Move what the files share to a "
        "module of tests/helpers/ and import it from there:\n" + "\n".join(found)
    )


def test_each_import_of_a_test_file_is_named_by_its_line():
    a, b = "tests/test_a.py", "tests/test_b.py"

    assert _named({(a, b, "x"): [2, 5], (a, b, "*"): [1]}) == [
        "tests/test_b.py:1 imports * from tests/test_a.py",
        "tests/test_b.py:2 imports x from tests/test_a.py",
        "tests/test_b.py:5 imports x from tests/test_a.py",
    ]


@pytest.mark.parametrize(
    ("source", "name"),
    [
        ("\nfrom tests.test_a import _run", "_run"),
        ("\nfrom tests.test_a import _run as run", "_run"),
        ("\nfrom tests.test_a import *", "*"),
        ("\nfrom tests import _parity, test_a", "*"),
        ("\nimport tests.test_a as a", "*"),
        ("\nfrom .test_a import _run", "_run"),
        ("\nfrom . import test_a", "*"),
        ("\nfrom test_a import _run", "_run"),
        ("\nimport test_a", "*"),
        ("def test_b():\n    from tests.test_a import _run", "_run"),
        ("import importlib\nimportlib.import_module('tests.test_a')", "*"),
        ("import importlib\nimportlib.import_module(name='tests.test_a')", "*"),
        ("import importlib\nimportlib.import_module('.test_a', __package__)", "*"),
        ("from importlib import import_module\nimport_module('test_a')", "*"),
        ("from importlib import import_module as load\nload('tests.test_a')", "*"),
        ("\n__import__('tests.test_a')", "*"),
    ],
)
def test_an_import_of_a_test_file_is_found(source, name):
    found = _test_file_imports("tests/test_b.py", source, {"tests/test_a.py"})
    assert found == [(("tests/test_a.py", "tests/test_b.py", name), 2)]


@pytest.mark.parametrize(
    "source",
    [
        "from ivy_lsp.core.analysis.test_scope import TestScope",
        "from ivy_lsp.core.analysis import test_scope",
        "import ivy_lsp.core.analysis.test_scope",
        "from tests.helpers.reply import reply_text",
        "from tests.helpers.reply import test_scope",
        "import importlib\nimportlib.import_module(name)",
        "import importlib\nimportlib.import_module('ivy_lsp.test_scope')",
        "import importlib\nimportlib.import_module('.test_scope', 'ivy_lsp.core')",
        "loaded('tests.test_scope')",
        "text = 'from tests.test_scope import _run'",
    ],
)
def test_an_import_of_anything_else_is_left_alone(source):
    files = {"tests/test_scope.py"}
    assert _test_file_imports("tests/test_b.py", source, files) == []


def test_helpers_conftest_and_subfolders_are_read(tmp_path):
    files = {
        "conftest.py": "from tests.test_a import x",
        "helpers/shared.py": "from tests.core.test_c import y\nfrom ..test_a import x",
        "core/test_c.py": (
            "import tests.test_a\nimport tests.test_a\nfrom tests.helpers import shared"
        ),
        "core/test_d.py": "from .test_c import y",
        "core/test_e.py": "import_module('.test_a', package='tests')",
        "test_a.py": "",
        "test_f.py": "import_module('..test_c', 'tests.core.deep')",
    }
    for name, source in files.items():
        (tmp_path / "tests" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "tests" / name).write_text(source, encoding="utf-8")

    assert _cases(tmp_path / "tests") == {
        ("tests/test_a.py", "tests/conftest.py", "x"): [1],
        ("tests/core/test_c.py", "tests/helpers/shared.py", "y"): [1],
        ("tests/core/test_c.py", "tests/core/test_d.py", "y"): [1],
        ("tests/test_a.py", "tests/helpers/shared.py", "x"): [2],
        ("tests/test_a.py", "tests/core/test_c.py", "*"): [1, 2],
        ("tests/test_a.py", "tests/core/test_e.py", "*"): [1],
        ("tests/core/test_c.py", "tests/test_f.py", "*"): [1],
    }
