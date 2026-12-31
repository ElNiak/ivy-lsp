"""No test file, function or class is named after a unit of work.

A name that carries a ticket, task, plan, phase or question number says where a
test came from, not what it holds: once the work is done the number points nowhere,
and a reader has to open the body to learn the behaviour. Test names say what they
assert instead.

The words ``ticket``, ``task``, ``plan``, ``phase`` and ``question`` followed by a
number are refused, and so is the short form ``q10``. The engine's own numbered terms
stay: extraction tiers (``tier1``, ``t3``), stored formats (``format18``),
workspace file versions (``v3``) and Ivy's language versions (``1_7``).

Limits. Any other word before a number passes, so a name can still carry a number
of work under a word this check does not know. A longer word that ends in one of
the five words (``TestMultitask3``) is refused. Folder names are not read.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_TESTS_DIR = Path(__file__).resolve().parent

_WORK_NUMBER = re.compile(
    r"(?i:ticket|task|plan|phase|question)s?_*\d"
    r"|(?<![A-Za-z])q_*\d|(?<![A-Z])Q_*\d|(?i:(?<=test)q_*\d)"
)


def _work_named(file: str, source: str) -> list[str]:
    names = []
    if _WORK_NUMBER.search(Path(file).stem):
        names.append(file)
    for node in ast.walk(ast.parse(source, filename=file)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if _WORK_NUMBER.search(node.name):
                names.append(f"{file}:{node.lineno} {node.name}")
    return names


def _refuse_work_names(tests_dir: Path) -> None:
    offenders = [
        name
        for path in sorted(tests_dir.rglob("test_*.py"))
        for name in _work_named(
            path.relative_to(tests_dir).as_posix(), path.read_text(encoding="utf-8")
        )
    ]
    if offenders:
        pytest.fail(
            "rename these after the behaviour they assert:\n  " + "\n  ".join(offenders)
        )


def test_no_test_is_named_after_a_unit_of_work() -> None:
    assert Path(__file__).resolve() in _TESTS_DIR.rglob("test_*.py")
    _refuse_work_names(_TESTS_DIR)


def test_every_test_file_of_every_subfolder_is_read(tmp_path: Path) -> None:
    folder = tmp_path / "core" / "task_3"
    folder.mkdir(parents=True)
    (folder / "test_phase_2_steps.py").write_text("")
    (folder / "test_steps.py").write_text("def test_steps(): pass\n")
    (tmp_path / "test_top.py").write_text("class TestPlan4: pass\n")
    with pytest.raises(pytest.fail.Exception) as failure:
        _refuse_work_names(tmp_path)
    assert str(failure.value) == (
        "rename these after the behaviour they assert:\n"
        "  core/task_3/test_phase_2_steps.py\n"
        "  test_top.py:1 TestPlan4"
    )


@pytest.mark.parametrize(
    "name",
    [
        "test_tickets_7_and_8_text",
        "test_task_1_1_layout",
        "test_plan2_steps",
        "TestPhase2Pipeline",
        "test_question_10_levels",
        "test_q10_levels",
        "TestQ10Handlers",
        "test_task__3",
        "test_q_10",
        "testq10",
        "TestLevelsQ_10",
        "TESTQ10",
    ],
)
def test_a_name_that_carries_a_work_number_is_refused(name: str) -> None:
    assert _work_named(f"{name}.py", "") == [f"{name}.py"]
    for kind in ("def", "async def", "class"):
        source = f"\n{kind} {name}(): pass\n"
        assert _work_named("test_a.py", source) == [f"test_a.py:2 {name}"]
    method = f"class TestA:\n    def {name}(self): pass\n"
    assert _work_named("test_a.py", method) == [f"test_a.py:2 {name}"]


@pytest.mark.parametrize(
    "name",
    [
        "TestTier1DeclarationLine",
        "test_t3_pipeline",
        "TestAnIndexStoredAtFormat18",
        "test_v3_layer_parsing",
        "test_sets_version_to_1_7",
        "test_rfc9000_sections",
        "test_seq1_is_kept",
        "TestSEQ1IsKept",
        "test_the_task_ends_at_60_s",
    ],
)
def test_a_name_that_carries_a_product_number_is_kept(name: str) -> None:
    assert _work_named(f"{name}.py", f"def {name}(): pass\n") == []
