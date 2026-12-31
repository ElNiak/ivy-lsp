"""What the engine retired stays retired: its old Python, its old names.

Three checks read the engine's own files. Every place that declares the
engine's lowest Python names the same version. ``sys.version_info`` is read
only where the engine refuses to start on an older Python. No name the engine
retired is back in the code under ``ivy_lsp/``.

The last two read the syntax tree, not the text: names the code uses and string
values it holds. A comment is not in the tree and a docstring is skipped, so
prose may still tell what a name used to be. The changelog and the tests name
retired things on purpose and are not read.

Limits. A name assembled at run time is not seen. A retired behaviour that had
no name of its own, such as a branch for a result without an outcome, is not
listed. A Python version read another way than ``version_info``, as from
``sys.hexversion``, is not seen. A workflow's versions are those under a
``python-version`` key and those on a line of another value that names
``python-version``; a version kept elsewhere, as in a ``python-version-file``, is
not read. Of ``requires-python`` only the version is compared, not its operator.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml

import ivy_lsp
from ivy_lsp.python_floor import PYTHON_FLOOR

pytestmark = pytest.mark.unit

_PACKAGE_DIR = Path(ivy_lsp.__file__).resolve().parent
_ROOT = _PACKAGE_DIR.parent
_FLOOR_MODULE = "ivy_lsp/python_floor.py"
_CONFIG_MODULE = "ivy_lsp/infra/config.py"
_DIAGNOSTIC_MODULE = "ivy_lsp/core/diagnostics/rich_diagnostic.py"

#: Each kind of floor declaration in ``pyproject.toml``, as the line it is on.
_PYPROJECT_DECLARATIONS = {
    "requires-python": re.compile(r"^requires-python\s*="),
    "classifier": re.compile(r'^\s*"Programming Language :: Python :: \d+\.\d+"'),
    "black target-version": re.compile(r"^target-version\s*="),
    "mypy python_version": re.compile(r"^python_version\s*="),
    "pyright pythonVersion": re.compile(r"^pythonVersion\s*="),
}
_VERSION = re.compile(r"(?<![\d.])(\d+)\.(\d+)|\bpy(\d)(\d+)\b")

#: How many declarations of the lowest Python each place holds. Whoever adds or
#: removes one changes its count, so none disappears unseen.
DECLARATION_COUNTS = {
    **dict.fromkeys(_PYPROJECT_DECLARATIONS, 1),
    "ci.yml": 4,
    "publish.yml": 1,
}

#: Names no code under ``ivy_lsp/`` uses or holds as a string value any more. A
#: string value is searched for the whole name, so a longer name that contains
#: one, as ``IVY_LSP_WORKSPACE_HINT`` contains the first, is not a hit.
RETIRED_NAMES = (
    # The second name of the workspace root.
    "IVY_LSP_WORKSPACE",
    # The compile route through a Docker image.
    "IVY_DOCKER_IMAGE",
    "IVY_BASE_PATH",
    "docker_image",
    "--docker-image",
    "--base-path",
    "IvyExecutor",
    "generate_compile_commands",
    "_docker_fallback_reason",
    "Docker setup failed",
    # The sidecar's older transport.
    "sse_app",
    "Using SSE transport",
    # A journal row read under a name it was not written with.
    "_alias_legacy_entry",
    # The verification status from before the outcome contract.
    "NOT_RUN",
    # The converter of diagnostics held as plain dicts.
    "_STR_TO_SEVERITY",
    "IvyDiagnostic.severity must not be None",
    # A sidecar that reports no time budgets.
    "older sidecar",
    # The stand-ins for exception groups on a Python below the floor.
    "exceptiongroup",
    "_BaseExceptionGroup",
)

#: Configuration keys that are gone; elsewhere these words may name other things.
RETIRED_CONFIG_KEYS = frozenset({"workspace", "docker_image", "base_path"})


def _relative(path: Path) -> str:
    return path.relative_to(_ROOT).as_posix()


def _versions(line: str) -> set[tuple[int, int]]:
    """Return every ``3.11`` or ``py311`` a line names, as pairs of numbers."""
    return {(int(m[1] or m[3]), int(m[2] or m[4])) for m in _VERSION.finditer(line)}


def _workflow_declarations(text: str) -> list[tuple[int, set[tuple[int, int]]]]:
    """Return ``(line, versions)`` for each Python version a workflow declares.

    Each value under a ``python-version`` key is a declaration, in a list or
    alone. One that is not written ``N.M`` declares no version, which the check
    reports. An expression that names no version refers to a declaration made
    elsewhere and is not one. Another value declares what a line of it that
    names ``python-version`` compares it with.
    """
    found: list[tuple[int, set[tuple[int, int]]]] = []

    def walk(node: yaml.Node | None, declares: bool) -> None:
        if isinstance(node, yaml.MappingNode):
            for key, value in node.value:
                walk(value, declares or key.value == "python-version")
        elif isinstance(node, yaml.SequenceNode):
            for value in node.value:
                walk(value, declares)
        elif isinstance(node, yaml.ScalarNode):
            number = node.start_mark.line + 1
            if declares and "${{" not in node.value:
                whole = re.fullmatch(r"\d+\.\d+", node.value)
                found.append((number, _versions(node.value) if whole else set()))
                return
            lines = node.value.splitlines()
            named = [
                _versions(line)
                for line in lines
                if declares or "python-version" in line
            ]
            if versions := set().union(*named):
                found.append((number, versions))

    walk(yaml.compose(text, Loader=yaml.SafeLoader), False)
    return found


def _floor_declarations(root: Path) -> list[tuple[str, str, set[tuple[int, int]]]]:
    """Return ``(kind, file:line, versions)`` for each floor declaration found."""
    found = []
    pyproject = root / "pyproject.toml"
    for number, line in enumerate(pyproject.read_text("utf-8").splitlines(), 1):
        for kind, pattern in _PYPROJECT_DECLARATIONS.items():
            if pattern.match(line):
                found.append((kind, f"pyproject.toml:{number}", _versions(line)))
    for workflow in sorted((root / ".github" / "workflows").glob("*.y*ml")):
        for number, versions in _workflow_declarations(workflow.read_text("utf-8")):
            where = f".github/workflows/{workflow.name}:{number}"
            found.append((workflow.name, where, versions))
    return found


def _docstrings(tree: ast.Module) -> set[int]:
    """Return the ids of the string nodes that stand alone as a statement."""
    return {
        id(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
    }


def _names_and_strings(tree: ast.Module) -> Iterator[tuple[int, str, bool]]:
    """Yield ``(line, text, whether it is a string value)`` for a module's code.

    The names are those of variables, attributes, functions, classes, parameters,
    keyword arguments and imports; an imported dotted path is yielded part by
    part. The name an ``except`` clause or a ``match`` pattern binds is not.
    """
    docstrings = _docstrings(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str) and id(node) not in docstrings:
                yield node.lineno, node.value, True
        elif isinstance(node, ast.Name):
            yield node.lineno, node.id, False
        elif isinstance(node, ast.Attribute):
            yield node.lineno, node.attr, False
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield node.lineno, node.name, False
        elif isinstance(node, (ast.arg, ast.keyword)) and node.arg:
            yield node.lineno, node.arg, False
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            paths = [getattr(node, "module", None) or ""]
            for alias in node.names:
                paths += [alias.name, alias.asname or ""]
            for part in {part for path in paths for part in path.split(".") if part}:
                yield node.lineno, part, False


def _retired_names_in(tree: ast.Module) -> list[tuple[int, str]]:
    """Return ``(line, retired name)`` for each retired name a module's code has."""
    hits = []
    for line, text, is_string in _names_and_strings(tree):
        for name in RETIRED_NAMES:
            whole = re.compile(rf"(?<![\w-]){re.escape(name)}(?![\w-])")
            if text == name or (is_string and whole.search(text)):
                hits.append((line, name))
    return sorted(hits)


def _version_checks_in(tree: ast.Module) -> list[int]:
    """Return the lines of a module's code that read ``version_info`` off a module."""
    return sorted(
        node.lineno
        for node in ast.walk(tree)
        if (isinstance(node, ast.Attribute) and node.attr == "version_info")
        or (
            isinstance(node, ast.ImportFrom)
            and any(alias.name == "version_info" for alias in node.names)
        )
    )


def _config_keys_in(tree: ast.Module) -> dict[str, int]:
    """Return each key the configuration module declares, with its line.

    A key is a ``_Key("name", ...)`` row or an annotated field of a class.
    """
    keys: dict[str, int] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_Key"
            and node.args
            and isinstance(node.args[0], ast.Constant)
        ):
            keys[str(node.args[0].value)] = node.lineno
        elif isinstance(node, ast.ClassDef):
            for field in node.body:
                if isinstance(field, ast.AnnAssign) and isinstance(
                    field.target, ast.Name
                ):
                    keys[field.target.id] = field.lineno
    return keys


@pytest.fixture(scope="module")
def trees() -> dict[str, ast.Module]:
    """Parse every module of the engine once."""
    return {
        _relative(path): ast.parse(path.read_text(encoding="utf-8"))
        for path in sorted(_PACKAGE_DIR.rglob("*.py"))
    }


def test_every_declaration_of_the_lowest_python_names_the_same_version():
    """``pyproject.toml``, the workflows and the start-up refusal agree."""
    declarations = _floor_declarations(_ROOT)
    counts = Counter(kind for kind, _, _ in declarations)
    assert counts == DECLARATION_COUNTS, (
        "a declaration of the lowest Python appeared or disappeared; found "
        + ", ".join(where for _, where, _ in declarations)
    )
    disagreeing = [
        f"{where} ({kind}) names {sorted(versions) or 'no version'}"
        for kind, where, versions in declarations
        if versions != {PYTHON_FLOOR}
    ]
    assert (
        not disagreeing
    ), f"{_FLOOR_MODULE} refuses a Python below {PYTHON_FLOOR}, but:\n" + "\n".join(
        disagreeing
    )


def test_only_the_start_up_refusal_reads_the_python_version(trees):
    """A second ``sys.version_info`` site is a branch for a Python not supported."""
    sites = {module: _version_checks_in(tree) for module, tree in trees.items()}
    assert sites.pop(_FLOOR_MODULE), f"{_FLOOR_MODULE} no longer reads the version"
    others = [f"{module}:{line}" for module, lines in sites.items() for line in lines]
    assert not others, "sys.version_info is also read at: " + ", ".join(others)


def test_no_retired_name_is_back_in_the_engine_code(trees):
    """Neither an identifier nor a string value holds a retired name."""
    assert len(trees) > 1, "the walk found no engine module"
    back = [
        f"{module}:{line}: {name}"
        for module, tree in trees.items()
        for line, name in _retired_names_in(tree)
    ]
    assert not back, "retired names are back:\n" + "\n".join(back)


def test_no_retired_configuration_key_is_back(trees):
    """The configuration declares none of the keys it dropped."""
    keys = _config_keys_in(trees[_CONFIG_MODULE])
    assert "workspace_root" in keys, "the walk read no configuration key"
    back = [
        f"{_CONFIG_MODULE}:{keys[name]}: {name}"
        for name in RETIRED_CONFIG_KEYS & {*keys}
    ]
    assert not back, "retired configuration keys are back:\n" + "\n".join(back)


def test_the_diagnostic_is_not_built_from_a_dict_again(trees):
    """``IvyDiagnostic`` defines no ``from_dict``; other classes keep theirs."""
    [diagnostic] = [
        node
        for node in ast.walk(trees[_DIAGNOSTIC_MODULE])
        if isinstance(node, ast.ClassDef) and node.name == "IvyDiagnostic"
    ]
    names = [text for _, text, _ in _names_and_strings(ast.Module([diagnostic], []))]
    assert "from_dict" not in names, f"{_DIAGNOSTIC_MODULE}: IvyDiagnostic.from_dict"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("'3.11'", [{(3, 11)}]),
        ("3.11  # not 3.12", [{(3, 11)}]),
        ('["3.11", "3.12"]', [{(3, 11)}, {(3, 12)}]),
        ("\n      - '3.11'\n      - '3.12'", [{(3, 11)}, {(3, 12)}]),
        ("'3.x'", [set()]),
        ("'3.12.1'", [set()]),
        ("3", [set()]),
        ("", [set()]),
        ("${{ matrix.python-version }}", []),
        ("${{ inputs.python || '3.12' }}", [{(3, 12)}]),
    ],
)
def test_a_workflows_version_is_read_or_reported(value, expected):
    """What is not written ``N.M`` declares no version and is not passed over."""
    text = f"on: push\nwith:\n    python-version: {value}\n"
    assert [versions for _, versions in _workflow_declarations(text)] == expected


def test_a_workflows_condition_on_the_version_is_read():
    """A condition left on an old version would never hold; a title names none."""
    text = "name: On ${{ matrix.python-version }}\nif: matrix.python-version == '3.12'"
    assert _workflow_declarations(text) == [(2, {(3, 12)})]


@pytest.mark.parametrize("name", RETIRED_NAMES)
def test_the_walk_sees_each_retired_name_in_a_string_and_in_no_prose(name):
    """A string value is a hit; a comment, a docstring and a longer name are not."""
    source = f'"""{name}"""\n# {name}\nvalue = "read {name} now"\nlonger = "{name}_X"\n'
    assert _retired_names_in(ast.parse(source)) == [(3, name)]


@pytest.mark.parametrize(
    "source",
    [
        "NOT_RUN = 1",
        "class NOT_RUN: ...",
        "m.NOT_RUN",
        "from m import NOT_RUN",
        "import m.NOT_RUN",
        "def NOT_RUN(): ...",
        "def f(NOT_RUN): ...",
        "f(NOT_RUN=1)",
        "f'{x} NOT_RUN'",
    ],
)
def test_the_walk_sees_a_retired_identifier_in_every_form(source):
    """Bound, read, imported, defined, taken as a parameter or passed by name."""
    assert {name for _, name in _retired_names_in(ast.parse(source))} == {"NOT_RUN"}


@pytest.mark.parametrize(
    "source",
    [
        "import sys\nsys.version_info",
        "import sys as s\ns.version_info",
        "from sys import version_info",
    ],
)
def test_the_walk_sees_a_version_check(source):
    """Read from the module, or imported by name."""
    assert len(_version_checks_in(ast.parse(source))) == 1
