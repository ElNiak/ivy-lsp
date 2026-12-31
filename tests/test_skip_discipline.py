"""No skip hides a failure, and every expected failure is strict.

A skipped test reads as a pass. That is right when a fact of the machine leaves
nothing to test (a run as root, a sandbox that refuses a process pool), and wrong
when the skip hides what the test is there to find: a declared dependency that is
missing, a timeout, an empty result. No syntax tells the two apart, so every skip
under ``tests/`` is named in ``MACHINE_FACTS`` with the fact it rests on. Any other
skip fails the suite.

A skip is named by its file, its enclosing function or class, and its
condition: the nearest ``if`` test or ``except`` types around it, or the
argument of ``skipif`` and ``importorskip``. A condition whose text changes is a
new skip and is read again; a moved line is not.

An expected failure is a ``pytest.mark.xfail`` marker that ``pyproject.toml`` makes
strict, so a repaired test turns red until its marker goes. The imperative
``pytest.xfail()`` stops the test where it stands, so it can never report a
repair: it is refused.

Limits. The check reads syntax: a marker named by a string, or a skip reached
through a variable that holds ``pytest`` or ``pytest.mark``, is not seen, and
neither is a skip imported from ``_pytest``. A second skip under the same condition
in the same function is not told apart from the first. A test that returns before it
asserts anything is no skip here, and passes. A condition that calls a helper or
reads a variable is compared by its text alone, so what the helper does can change
unseen. A marker with ``run=False`` passes, though its test never runs. The reason
beside a name is prose that nothing checks.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import NamedTuple

import pytest

pytestmark = pytest.mark.unit

_TESTS_DIR = Path(__file__).resolve().parent

_SKIPS = {
    "pytest.skip",
    "pytest.skip.Exception",
    "pytest.importorskip",
    "pytest.mark.skip",
    "pytest.mark.skipif",
    "unittest.skip",
    "unittest.skipIf",
    "unittest.skipUnless",
    "unittest.SkipTest",
}
#: The skips whose condition is an argument, not the code around them.
_CONDITION_IN_ARGUMENT = {
    "pytest.importorskip",
    "pytest.mark.skipif",
    "unittest.skipIf",
    "unittest.skipUnless",
}


class Skip(NamedTuple):
    """One skip: its file under ``tests/``, its function or class, its condition."""

    file: str
    scope: str
    condition: str


#: Skips that rest on a fact of the machine or the checkout, each with the fact.
MACHINE_FACTS: dict[Skip, str] = {
    Skip(
        "_stated_absence.py", "_require", "os.environ.get(variable) == '1'"
    ): "the run states that the corpus or the plugin is absent; if unstated, it fails",
    Skip(
        "test_canonical_ivy_entry.py",
        "test_entry_command_matches_the_console_script",
        "not _ivy_check_beside_interpreter()",
    ): "the PATH has no ivy_check, or another install's: there is nothing to compare",
    Skip(
        "test_mcp_path_traversal.py", "test_symlink_escape_blocked", "except OSError"
    ): "this disk or this user cannot make a symbolic link",
    Skip(
        "test_orphaned_pool_workers.py",
        "TestRealPoolWorkersDieWithTheirParent"
        ".test_workers_exit_after_the_parent_dies",
        "'PermissionError' in err or 'Operation not permitted' in err",
    ): "a sandbox refuses the process pool",
    Skip(
        "test_a_record_by_someone_else.py",
        "test_no_command_of_a_repository_inside_the_workspace_is_run",
        "not _git_knows_the_setting()",
    ): "git before 2.38 has no safe.bareRepository, which one of the two cases tests",
    Skip(
        "test_a_record_by_someone_else.py",
        "letter_case_is_one",
        "not (tmp_path / 'case').exists()",
    ): "the file system keeps letter case apart, so no link has a second name by it",
    Skip(
        "test_persistent_file_cache.py",
        "TestABrokenCacheFolderFallsBackToMemory"
        ".test_a_database_that_cannot_be_written",
        "os.geteuid() == 0",
    ): "root writes everywhere, so a file it cannot write cannot be staged",
    Skip(
        "test_persistent_file_cache.py",
        "TestABrokenCacheFolderFallsBackToMemory.test_a_folder_that_cannot_be_written",
        "os.geteuid() == 0",
    ): "root writes everywhere, so a folder it cannot write cannot be staged",
    Skip(
        "test_shared_folder_files.py", "not_as_root", "os.getuid() == 0"
    ): "root's folders count for every user, so none of another user can be staged",
    Skip(
        "test_records_footprint.py", "<module>", "sys.platform != 'darwin'"
    ): "the footprint these tests read is a macOS counter",
    Skip(
        "test_real_process_pools_lose_no_file.py",
        "_a_pool_can_start",
        "refusal is not None",
    ): "a sandbox refuses the process pool",
    Skip(
        "test_requirement_extraction_determinism.py",
        "TestExtractionTierStableAcrossTestFileCount"
        ".test_extraction_tier_stable_across_test_file_count",
        "refusal is not None",
    ): "a sandbox refuses the process pool",
    Skip(
        "test_requirement_extraction_determinism.py",
        "TestWorkerExtractsRequirementsAndExports"
        ".test_serial_and_parallel_produce_identical_requirements_and_exports",
        "refusal is not None",
    ): "a sandbox refuses the process pool",
}


class _Reader(ast.NodeVisitor):
    """Collects one file's skips and its expected failures that are not strict."""

    def __init__(self, file: str) -> None:
        self.file = file
        self.skips: set[Skip] = set()
        self.lax_xfails: list[str] = []
        self._names: dict[str, str] = {}
        self._scope: list[str] = []
        self._condition = "always"

    def read(self, source: str) -> _Reader:
        tree = ast.parse(source, filename=self.file)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    name = alias.asname or top
                    self._names[name] = alias.name if alias.asname else top
            elif isinstance(node, ast.ImportFrom) and node.module:
                for alias in node.names:
                    full = f"{node.module}.{alias.name}"
                    self._names[alias.asname or alias.name] = full
        self.visit(tree)
        return self

    def _dotted(self, node: ast.AST) -> str | None:
        """Return the imported name an expression spells, or None."""
        if isinstance(node, ast.Name):
            return self._names.get(node.id)
        if isinstance(node, ast.Attribute):
            if node.attr == "skipTest":
                return "unittest.skip"
            base = self._dotted(node.value)
            return f"{base}.{node.attr}" if base else None
        return None

    def _under(self, condition: str, nodes: list[ast.stmt]) -> None:
        outer, self._condition = self._condition, condition
        for node in nodes:
            self.visit(node)
        self._condition = outer

    def _add_skip(self, condition: str) -> None:
        scope = ".".join(self._scope) or "<module>"
        self.skips.add(Skip(self.file, scope, condition))

    def _add_lax_xfail(self, node: ast.AST, problem: str) -> None:
        scope = ".".join(self._scope) or "<module>"
        self.lax_xfails.append(f"{self.file}:{node.lineno} {scope}: {problem}")

    def _visit_definition(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
    ) -> None:
        self._scope.append(node.name)
        self.generic_visit(node)
        self._scope.pop()

    visit_FunctionDef = _visit_definition
    visit_AsyncFunctionDef = _visit_definition
    visit_ClassDef = _visit_definition

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        test = ast.unparse(node.test)
        self._under(test, node.body)
        self._under(f"else of: {test}", node.orelse)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        # The types are not visited: catching a skip is not skipping.
        types = f"except {ast.unparse(node.type)}" if node.type else "except"
        self._under(types, node.body)

    def visit_Call(self, node: ast.Call) -> None:
        name = self._dotted(node.func)
        if name in _CONDITION_IN_ARGUMENT:
            named = ("condition", "modname")
            given = node.args[:1] + [k.value for k in node.keywords if k.arg in named]
            self._add_skip(" or ".join(map(ast.unparse, given)))
        elif name == "pytest.mark.xfail":
            for keyword in node.keywords:
                strict = isinstance(keyword.value, ast.Constant) and keyword.value.value
                if keyword.arg in ("strict", None) and strict is not True:
                    self._add_lax_xfail(node, "strict is not True")
        else:
            self.visit(node.func)
        for argument in (*node.args, *node.keywords):
            self.visit(argument)

    def _visit_name(self, node: ast.Name | ast.Attribute) -> None:
        name = self._dotted(node)
        if name in _SKIPS:
            self._add_skip(self._condition)
        elif name == "pytest.xfail":
            self._add_lax_xfail(node, "pytest.xfail() is never strict")
        else:
            self.generic_visit(node)

    visit_Name = _visit_name
    visit_Attribute = _visit_name


@pytest.fixture(scope="module")
def readings() -> list[_Reader]:
    """Every Python file under ``tests/``, read once."""
    return [
        _Reader(path.relative_to(_TESTS_DIR).as_posix()).read(
            path.read_text(encoding="utf-8")
        )
        for path in sorted(_TESTS_DIR.rglob("*.py"))
    ]


def _lines(skips: set[Skip]) -> str:
    return "\n  ".join(f"{s.file} {s.scope}: {s.condition}" for s in sorted(skips))


def test_every_skip_rests_on_a_named_fact(readings: list[_Reader]) -> None:
    found = {skip for reading in readings for skip in reading.skips}
    unnamed = found - MACHINE_FACTS.keys()
    assert not unnamed, (
        "these skips are not named. Where one hides a missing dependency, a "
        "timeout or an empty result, make the test fail instead; where a fact of "
        "the machine leaves nothing to test, add it to MACHINE_FACTS:\n  "
        + _lines(unnamed)
    )


def test_every_named_skip_is_still_there(readings: list[_Reader]) -> None:
    found = {skip for reading in readings for skip in reading.skips}
    gone = MACHINE_FACTS.keys() - found
    assert (
        not gone
    ), f"these skips are gone or changed; remove or renew them here:\n  {_lines(gone)}"


def test_every_expected_failure_is_strict(
    readings: list[_Reader], pytestconfig: pytest.Config
) -> None:
    lax = [line for reading in readings for line in reading.lax_xfails]
    assert not lax, "expected failures that are not strict:\n  " + "\n  ".join(lax)
    assert pytestconfig.getini("xfail_strict") is True, (
        "pyproject.toml must set xfail_strict = true: without it a marker whose test "
        "passes again stays green"
    )


@pytest.mark.parametrize(
    ("source", "scope", "condition"),
    [
        (
            "import pytest\ndef test_a(out):\n    if out is None:\n"
            "        pytest.skip('nothing')\n",
            "test_a",
            "out is None",
        ),
        (
            "import pytest\ndef test_a(out):\n    if out:\n        pass\n"
            "    else:\n        pytest.skip('nothing')\n",
            "test_a",
            "else of: out",
        ),
        (
            "import pytest, subprocess\nclass TestA:\n    def test_a(self):\n"
            "        try:\n            run()\n"
            "        except subprocess.TimeoutExpired:\n"
            "            raise pytest.skip.Exception('slow')\n",
            "TestA.test_a",
            "except subprocess.TimeoutExpired",
        ),
        ("import pytest as pt\nyaml = pt.importorskip('yaml')\n", "<module>", "'yaml'"),
        (
            "from pytest import mark\n@mark.skipif(not HAS, reason='r')\n"
            "class TestA: pass\n",
            "TestA",
            "not HAS",
        ),
        (
            "import pytest\n@pytest.mark.skip\ndef test_a(): pass\n",
            "test_a",
            "always",
        ),
        ("from pytest import skip\nleave = skip\n", "<module>", "always"),
        (
            "import unittest\nclass TestA(unittest.TestCase):\n"
            "    def test_a(self):\n        self.skipTest('r')\n",
            "TestA.test_a",
            "always",
        ),
    ],
    ids=[
        "empty-result",
        "else-branch",
        "timeout",
        "importorskip",
        "class-marker",
        "bare-marker",
        "alias",
        "unittest",
    ],
)
def test_the_reader_names_a_skip(source: str, scope: str, condition: str) -> None:
    assert _Reader("f.py").read(source).skips == {Skip("f.py", scope, condition)}


def test_the_reader_leaves_a_caught_skip_alone() -> None:
    source = (
        "import pytest\ntry:\n    call()\nexcept pytest.skip.Exception as exc:\n"
        "    print(exc)\n"
    )
    assert _Reader("f.py").read(source).skips == set()


@pytest.mark.parametrize(
    ("line", "lax"),
    [
        ("pytest.xfail('later')", 1),
        ("pytest.mark.xfail(strict=False)", 1),
        ("pytest.mark.xfail(reason='r', strict=STRICT)", 1),
        ("pytest.mark.xfail(**options)", 1),
        ("pytest.mark.xfail(reason='r')", 0),
        ("pytest.mark.xfail(reason='r', strict=True)", 0),
        ("pytest.mark.xfail", 0),
    ],
)
def test_the_reader_finds_an_expected_failure_that_is_not_strict(
    line: str, lax: int
) -> None:
    reading = _Reader("f.py").read(f"import pytest\n{line}\n")
    assert len(reading.lax_xfails) == lax
