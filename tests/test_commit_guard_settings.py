"""The commit guard's settings name every rule test and the pins the CI uses.

A rule test reads every Python file of the package or of the tests and holds each to one
rule, so any commit can break it. The guard runs these at each commit, by name. A file
counts as one when it searches a folder for ``*.py`` files, imports the shared lister of
source files, or holds a hand-kept list to its source ("parity" in its name). The search
knows the usual ways to write the first, not every one.
"""

from __future__ import annotations

import ast
import json
import tomllib
from pathlib import Path

import pytest
import yaml
from _parity import assert_members

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[1]
_GUARD = _ROOT / ".githooks"
_SETTINGS = json.loads((_GUARD / "commit_guard.json").read_text())
_PINS = tomllib.loads((_ROOT / "pyproject.toml").read_text())["dependency-groups"]
_LISTER = "helpers.listed_files"


def _is_a_rule_test(name: str, source: str) -> bool:
    if "parity" in name:
        return True
    nodes = list(ast.walk(ast.parse(source)))
    texts = [node.value for node in nodes if isinstance(node, ast.Constant)]
    if "*.py" in texts or "**/*.py" in texts:
        return True
    for node in nodes:
        if isinstance(node, ast.ImportFrom) and node.module == _LISTER:
            return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            pattern = getattr(node.args[0], "value", "") if node.args else ""
            if node.func.attr in ("glob", "rglob") and str(pattern).endswith(".py"):
                return True
            if node.func.attr == "rglob" and pattern == "*" and ".py" in texts:
                return True
    return False


@pytest.mark.parametrize(
    ("name", "source", "expected"),
    [
        ("test_a.py", "for path in PACKAGE.rglob('*.py'): pass", True),
        ("test_a.py", "for path in sorted(folder.glob('test_*.py')): pass", True),
        ("test_a.py", f"from {_LISTER} import python_files", True),
        ("test_a_parity.py", "", True),
        ("test_a.py", "SHIPPED = {HOOKS: '*.py'}", True),
        ("test_a.py", "for pattern in ('*.md', '**/*.py'): pass", True),
        ("test_a.py", "[p for p in SKILLS.rglob('*') if p.suffix == '.py']", True),
        ("test_a.py", "[p for p in SKILLS.rglob('*') if p.suffix == '.md']", False),
        ("test_a.py", "for path in folder.rglob('*.ivy'): pass", False),
        ("test_a.py", "listed_files = {'a.py'}", False),
    ],
)
def test_a_rule_test_is_known_by_what_it_reads(name, source, expected):
    assert _is_a_rule_test(name, source) is expected


def test_every_rule_test_is_run_at_each_commit():
    """A new file with a rule test must be listed, and so must one that is renamed.

    The search cannot see a new rule test in a file of which only single tests are
    listed, nor one that finds its files in yet another way: add those by hand.
    """
    found = {
        path.relative_to(_ROOT).as_posix()
        for path in (_ROOT / "tests").rglob("test_*.py")
        if _is_a_rule_test(path.name, path.read_text(encoding="utf-8"))
    }
    assert_members(
        "the rule tests found",
        "tests/",
        found,
        {entry.partition("::")[0] for entry in _SETTINGS["rule_tests"]},
        source="the files under rule_tests",
        relation="subset",
        edit=".githooks/commit_guard.json",
    )


def test_every_listed_rule_test_is_there():
    for entry in _SETTINGS["rule_tests"]:
        name, _, member = entry.partition("::")
        body = ast.parse((_ROOT / name).read_text(encoding="utf-8")).body
        held = {getattr(node, "name", None) for node in body}
        assert not member or member in held, f"{entry} is in no file"


def test_the_format_tools_have_the_versions_the_ci_uses():
    config = yaml.safe_load((_ROOT / ".pre-commit-config.yaml").read_text())
    revisions = {
        hook["id"]: repository["rev"].lstrip("v")
        for repository in config["repos"]
        if repository["repo"] != "local"
        for hook in repository["hooks"]
    }
    pins = dict(pin.split("==") for pin in _PINS["guard"])
    assert pins == {name: revisions[name] for name in pins}
    assert {"black", "isort", "ruff", "bandit", "flake8"} <= set(pins)


def test_every_pinned_format_tool_is_a_step_of_the_check():
    """A tool that is pinned but never run would let its findings come back."""
    steps = {step["name"] for step in _SETTINGS["format"]}
    assert {pin.split("==")[0] for pin in _PINS["guard"]} <= steps


def test_flake8_asks_the_same_of_a_commit_as_in_the_ci():
    [step] = [step for step in _SETTINGS["format"] if step["name"] == "flake8"]
    config = yaml.safe_load((_ROOT / ".pre-commit-config.yaml").read_text())
    [hook] = [
        hook
        for repository in config["repos"]
        for hook in repository["hooks"]
        if hook["id"] == "flake8"
    ]
    assert step["command"] == ["{tools}", "-m", "flake8", *hook["args"]]
    assert hook["files"] == f"^({'|'.join(step['files'])})/.*\\.py$"


def test_every_environment_is_pinned_and_built_from_the_same_group():
    """A build command that installs another group could never meet the pins."""
    for environment in _SETTINGS["environments"].values():
        create, install = environment["create"], environment["install"]
        # "uv venv" could empty a folder that is there, so the line tests for it.
        assert create.startswith(f"test ! -e {environment['folder']} && uv venv ")
        assert create.endswith(f" {environment['folder']}")
        assert f"--python {environment['folder']}/bin/python" in install
        groups = [pin[6:] for pin in environment["pins"] if pin[:6] == "group:"]
        assert groups and all(f"--group {group}" in install for group in groups)
        assert all("==" in pin for group in groups for pin in _PINS[group])
        ignored = (_ROOT / ".gitignore").read_text().split()
        assert {environment["folder"], environment["folder"] + "/"} & set(ignored)


def test_the_scripts_run_on_the_python_a_git_hook_may_find():
    script = _GUARD / "commit_guard.py"
    ast.parse(script.read_text(encoding="utf-8"), feature_version=(3, 9))
    for name in ("commit_guard.py", "pre-commit", "reference-transaction"):
        assert (_GUARD / name).stat().st_mode & 0o111, f"{name} is not executable"
