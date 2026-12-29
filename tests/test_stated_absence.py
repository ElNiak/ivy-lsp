"""The corpus and the plugin are absent only when a variable says so.

Each case runs one of the two helpers on a layout made under ``tmp_path``, with the
variable set by the case, so the answer does not depend on this machine's checkouts.
Two tests alone read this machine: they ask which folder the fixtures look in. The last
test runs the two fixtures that must read their own checkout, in one it makes for them.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import ivy
import pytest

from tests._stated_absence import (
    CORPUS_ABSENT,
    PLUGIN_ABSENT,
    require_corpus,
    require_plugin,
)

pytestmark = pytest.mark.unit

#: One row per resource: its helper, its variable, its folder, a path the tests ask
#: for in that folder, and a file whose presence alone makes the resource be there.
RESOURCES = pytest.mark.parametrize(
    ("require", "variable", "root", "inside", "file"),
    [
        (
            require_corpus,
            CORPUS_ABSENT,
            "protocol-testing",
            "quic/quic_stack",
            "minip/minip_stack/ping_types.ivy",
        ),
        (
            require_plugin,
            PLUGIN_ABSENT,
            "panther-ivy-plugin",
            "plugins/panther-ivy-plugin/hooks/scripts",
            "README.md",
        ),
    ],
    ids=["corpus", "plugin"],
)
ABSENCES = pytest.mark.parametrize("empty", [False, True], ids=["none", "empty"])
STATED = pytest.mark.parametrize("stated", [False, True], ids=["unstated", "stated"])

#: Files of the ``protocol-testing/`` folder that the published ivy package installs.
PUBLISHED = (
    "collect_protocols_parameters.py",
    "apt/apt_protocols/quic/test/show.py",
    "quic/test/show.py",
)


def _outcome(require: Callable, asked: Path | str) -> tuple[str, str]:
    """Return how *require* ended, and its message or the path it returned.

    Both outcomes are caught: a skip let through would skip the test that finds it.
    """
    try:
        return "used", str(require(asked))
    except pytest.skip.Exception as skip:
        return "skipped", str(skip)
    except pytest.fail.Exception as failure:
        return "failed", str(failure)


def _write(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")


@RESOURCES
@ABSENCES
@pytest.mark.parametrize("value", [None, "", "0", "true"])
def test_an_unstated_absence_fails_and_names_the_folder_and_the_variable(
    tmp_path: Path, monkeypatch, require, variable, root, inside, file, empty, value
) -> None:
    if value is None:
        monkeypatch.delenv(variable, raising=False)
    else:
        monkeypatch.setenv(variable, value)
    if empty:
        (tmp_path / root).mkdir()
    ended, message = _outcome(require, tmp_path / root / inside)
    assert ended == "failed", message
    assert str(tmp_path / root) in message
    assert ("there is no folder" in message) is not empty
    assert f"{variable}=1" in message


@RESOURCES
@ABSENCES
def test_a_stated_absence_skips_and_names_the_folder_and_the_variable(
    tmp_path: Path, monkeypatch, require, variable, root, inside, file, empty
) -> None:
    monkeypatch.setenv(variable, "1")
    if empty:
        (tmp_path / root).mkdir()
    ended, message = _outcome(require, tmp_path / root / inside)
    assert ended == "skipped", message
    assert str(tmp_path / root) in message
    assert f"{variable}=1" in message


@pytest.mark.parametrize("asked", ["quic/quic_stack", "quic/test"])
@STATED
def test_the_folder_of_the_published_package_is_no_corpus(
    tmp_path: Path, monkeypatch, stated: bool, asked: str
) -> None:
    monkeypatch.setenv(CORPUS_ABSENT, "1" if stated else "0")
    root = tmp_path / "protocol-testing"
    for file in PUBLISHED:
        _write(root / file)
    ended, message = _outcome(require_corpus, root / asked)
    assert ended == ("skipped" if stated else "failed"), message
    assert f"{root} has no .ivy file" in message
    assert "It holds apt, collect_protocols_parameters.py, quic" in message


@STATED
def test_a_plugin_folder_that_holds_only_finder_data_is_no_checkout(
    tmp_path: Path, monkeypatch, stated: bool
) -> None:
    monkeypatch.setenv(PLUGIN_ABSENT, "1" if stated else "0")
    root = tmp_path / "panther-ivy-plugin"
    _write(root / ".DS_Store")
    ended, message = _outcome(require_plugin, root / "plugins/panther-ivy-plugin")
    assert ended == ("skipped" if stated else "failed"), message
    absence = f"no plugin checkout: {root} is empty, or holds only a .DS_Store"
    assert absence in message


@STATED
def test_a_plugin_folder_that_holds_another_hidden_file_is_drift(
    tmp_path: Path, monkeypatch, stated: bool
) -> None:
    monkeypatch.setenv(PLUGIN_ABSENT, "1" if stated else "0")
    root = tmp_path / "panther-ivy-plugin"
    _write(root / ".git")
    ended, message = _outcome(require_plugin, root / "plugins/panther-ivy-plugin")
    assert ended == "failed", message
    assert "no plugin checkout" not in message


@RESOURCES
def test_one_statement_does_not_cover_the_other_resource(
    tmp_path: Path, monkeypatch, require, variable, root, inside, file
) -> None:
    monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv(({CORPUS_ABSENT, PLUGIN_ABSENT} - {variable}).pop(), "1")
    ended, message = _outcome(require, tmp_path / root / inside)
    assert ended == "failed", message


@RESOURCES
@STATED
def test_a_missing_part_of_what_is_there_fails_even_when_the_absence_is_stated(
    tmp_path: Path, monkeypatch, require, variable, root, inside, file, stated
) -> None:
    monkeypatch.setenv(variable, "1" if stated else "0")
    _write(tmp_path / root / file)
    ended, message = _outcome(require, tmp_path / root / inside)
    assert ended == "failed", message
    assert f"{tmp_path / root / inside} is not" in message


@RESOURCES
@STATED
def test_what_is_there_is_used_even_when_its_absence_is_stated(
    tmp_path: Path, monkeypatch, require, variable, root, inside, file, stated
) -> None:
    monkeypatch.setenv(variable, "1" if stated else "0")
    _write(tmp_path / root / file)
    path = tmp_path / root / inside
    path.mkdir(parents=True)
    assert _outcome(require, path) == ("used", str(path))


def test_the_corpus_is_looked_for_beside_the_installed_ivy(request) -> None:
    # An ivy with no file of its own falls back to the folder in this repository.
    beside = Path(ivy.__file__ or __file__).resolve().parent.parent / "protocol-testing"
    ended, said = _outcome(request.getfixturevalue, "quic_stack_dir")
    assert str(beside) in said, ended


def test_the_plugin_is_looked_for_beside_this_repository(request) -> None:
    beside = Path(__file__).resolve().parents[2] / "panther-ivy-plugin"
    ended, said = _outcome(request.getfixturevalue, "plugin_dir")
    assert str(beside) in said, ended


_READ_IN_A_CHECKOUT = """
from pathlib import Path

def test_read(bgp_protocol_dir, patterns_corpus_dir):
    corpus = Path(__file__).resolve().parents[3] / "protocol-testing"
    assert Path(bgp_protocol_dir) == corpus / "bgp"
    assert patterns_corpus_dir == corpus / "patterns"
"""


def test_the_bgp_and_pattern_corpora_are_read_from_the_checkout_that_holds_the_tests(
    tmp_path: Path,
) -> None:
    # The installed ivy lies outside this checkout, so a corpus read beside it differs.
    engine = tmp_path / "submodules" / "ivy-lsp"
    (engine / "tests").mkdir(parents=True)
    # conftest.py and what it loads from this folder.
    here = Path(__file__).parent
    for name in ("__init__.py", "_stated_absence.py", "conftest.py"):
        shutil.copy(here / name, engine / "tests" / name)
    shutil.copytree(here / "helpers", engine / "tests" / "helpers")
    (engine / "tests" / "test_read.py").write_text(_READ_IN_A_CHECKOUT)
    for folder in ("bgp", "patterns"):
        _write(tmp_path / "protocol-testing" / folder / "a.ivy")
    unset = ("PANTHER_IVY_PROTOCOL_DIR", "PYTEST_ADDOPTS")
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
        cwd=engine,
        env={name: value for name, value in os.environ.items() if name not in unset},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "1 passed" in run.stdout
