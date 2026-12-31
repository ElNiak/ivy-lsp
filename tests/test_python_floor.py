"""The engine refuses to start on a Python older than its floor, Python 3.11.

The suite itself runs on a supported Python, so each test hands the check the
interpreter it describes, or starts a child that pretends to be older.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

import ivy_lsp
from ivy_lsp.python_floor import require_python_floor

OLD_PYTHON = "/opt/old/bin/python"
REFUSAL = "ivy-lsp needs Python 3.11 or newer; this is Python 3.10.12 at "


def test_below_the_floor_it_exits_with_one_line_naming_the_floor_and_python():
    with pytest.raises(SystemExit) as exited:
        require_python_floor((3, 10, 12), OLD_PYTHON)
    assert exited.value.code == REFUSAL + OLD_PYTHON


@pytest.mark.parametrize("version_info", [(3, 11, 0), (3, 12, 4), (4, 0, 0)])
def test_at_or_above_the_floor_it_returns(version_info: tuple[int, int, int]):
    assert require_python_floor(version_info, OLD_PYTHON) is None


def _import_as_python_3_10(module: str) -> subprocess.CompletedProcess[str]:
    """Import *module* in a child whose ``sys.version_info`` reads 3.10.12.

    Args:
        module: The dotted name to import.

    Returns:
        The completed process.
    """
    package_root = Path(ivy_lsp.__path__[0]).resolve().parent
    return subprocess.run(
        [
            sys.executable,
            "-c",
            f"import sys; sys.version_info = (3, 10, 12); import {module}",
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(package_root)},
        timeout=60,
    )


def test_starting_the_engine_runs_the_check_first():
    child = _import_as_python_3_10("ivy_lsp.__main__")
    assert child.returncode == 1, child.stderr
    assert child.stderr.strip() == REFUSAL + sys.executable


def test_importing_the_package_alone_does_not_run_it():
    child = _import_as_python_3_10("ivy_lsp")
    assert child.returncode == 0, child.stderr
    assert child.stderr == ""
