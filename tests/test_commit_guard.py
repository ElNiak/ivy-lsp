"""The commit guard's ``group`` tests the right content once and cleans up after it."""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from helpers.guarded_repository import BRANCH, RULE_TEST, GuardedRepository

pytestmark = pytest.mark.unit


@pytest.fixture
def repo(tmp_path):
    """Return a repository with the guard in it, not switched on."""
    return GuardedRepository(tmp_path)


def _files_of_the_full_run(repo) -> dict[str, str]:
    return repo.calls()[-1]["files"]


def test_the_staged_content_is_tested_and_not_the_file_on_disk(repo):
    repo.write(new="staged")
    repo.git("add", "-A")
    repo.write(new="FAILS")
    done = repo.guard("group")
    assert done.returncode == 0, done.stderr
    assert _files_of_the_full_run(repo)["tests/test_new.py"] == "staged"


def test_a_private_index_is_honoured(repo):
    index = str(repo.folder / "index")
    repo.git("read-tree", "HEAD", GIT_INDEX_FILE=index)
    repo.write(new="private")
    repo.git("add", "tests/test_new.py", GIT_INDEX_FILE=index)
    done = repo.guard("group", GIT_INDEX_FILE=index)
    assert done.returncode == 0, done.stderr
    assert _files_of_the_full_run(repo)["tests/test_new.py"] == "private"


def test_a_staged_deletion_is_gone_from_the_tested_content(repo):
    repo.git("rm", "-q", "tests/test_kept.py")
    done = repo.guard("group")
    assert done.returncode == 0, done.stderr
    assert list(_files_of_the_full_run(repo)) == [RULE_TEST]


def test_named_paths_are_tested_without_other_edits_and_nothing_is_changed(repo):
    """The peer's staged file fails and is left out; the folder stays as it was."""
    repo.write(mine="mine", staged="FAILS")
    repo.git("add", "-A")
    repo.write(mine="mine, as on disk", kept="FAILS")
    before = repo.git("status", "--porcelain"), repo.git("diff"), repo.tip()
    done = repo.guard("group", "--", "tests/test_mine.py")
    assert done.returncode == 0, done.stderr
    assert _files_of_the_full_run(repo) == {
        "tests/test_kept.py": "",
        "tests/test_mine.py": "mine, as on disk",
        RULE_TEST: "",
    }
    after = repo.git("status", "--porcelain"), repo.git("diff"), repo.tip()
    assert after == before


def test_named_paths_give_the_content_that_git_commits_for_them(repo):
    """A changed, a new and a deleted file: git's own commit needs no second run."""
    repo.switch_on()
    repo.write(new="new", rule="changed", peer="a peer's")
    repo.git("add", "tests/test_new.py", "tests/test_peer.py")
    repo.git("rm", "-q", "tests/test_kept.py")
    paths = ["tests/test_new.py", RULE_TEST, "tests/test_kept.py"]
    tested = repo.guard("group", "--", *paths)
    assert tested.returncode == 0, tested.stderr
    repo.git("commit", "-q", "-m", "mine", "--", *paths)
    assert repo.git("status", "--porcelain") == "A  tests/test_peer.py"


def test_a_path_git_does_not_know_is_refused(repo):
    repo.write(new="new")
    done = repo.guard("group", "--", "tests/test_new.py")
    assert done.returncode == 1
    assert "did not match any file" in done.stderr


@pytest.mark.parametrize("words", [["group"], ["group", "--", "tests"]])
def test_content_that_is_the_present_one_is_refused(repo, words):
    done = repo.guard(*words)
    assert done.returncode == 1
    assert "nothing to test" in done.stderr


@pytest.mark.parametrize(
    ("files", "named"),
    [
        ({"new": "UGLY"}, "the formatter failed"),
        ({"rule": "FAILS"}, "the rule tests and the changed test files failed"),
        ({"new": "FAILS"}, "the rule tests and the changed test files failed"),
    ],
)
def test_a_failed_check_of_a_commit_names_itself_and_ends_the_run(repo, files, named):
    target = repo.commit_on("topic", **files)
    done = repo.guard("group", target)
    assert done.returncode == 1
    assert named in done.stderr
    assert not [call for call in repo.calls() if call["named"] == ["tests"]]


def test_a_failed_full_run_names_the_tests_and_leaves_no_receipt(repo):
    """The failing file is one no commit of the group changed."""
    repo.write(kept="FAILS")
    repo.git("commit", "-aqm", "a failing test that is there already")
    target = repo.commit_on("topic", new="new")
    for _ in range(2):
        done = repo.guard("group", target)
        assert done.returncode == 1
        assert "the full tests failed:\nFAILED tests/test_kept.py::test_it" in (
            done.stderr
        )
    kept = repo.root / ".git/commit-guard/last-failure.txt"
    assert f"The whole output is in {kept.resolve()}" in done.stderr
    assert "FAILED tests/test_kept.py::test_it" in kept.read_text()
    assert [call["named"] for call in repo.calls()] == [
        [RULE_TEST, "tests/test_new.py"],
        ["tests"],
        ["tests"],
    ]


def test_each_commit_is_checked_once_and_the_full_tests_run_once(repo):
    repo.commit_on("topic", one="one")
    repo.git("switch", "-q", "topic")
    repo.write(two="two", rule="changed")
    repo.git("add", "-A")
    repo.git("commit", "-qm", "two")
    repo.git("switch", "-q", BRANCH)
    first = repo.guard("group", "topic")
    assert first.returncode == 0, first.stderr
    assert [call["named"] for call in repo.calls()] == [
        [RULE_TEST, "tests/test_one.py"],
        [RULE_TEST, "tests/test_two.py"],
        ["tests"],
    ]
    second = repo.guard("group", "topic")
    assert second.returncode == 0
    assert "has passed already" in second.stdout
    assert len(repo.calls()) == 3


def test_a_stopped_group_goes_on_after_the_last_commit_that_passed(repo):
    repo.commit_on("topic", one="one")
    repo.git("switch", "-q", "topic")
    repo.write(two="FAILS")
    repo.git("add", "-A")
    repo.git("commit", "-qm", "two")
    repo.git("config", "commitguard.branch", BRANCH)
    assert repo.guard("group", "topic").returncode == 1
    repo.write(two="repaired")
    repo.git("commit", "-aq", "--amend", "-m", "two")
    repo.git("switch", "-q", BRANCH)
    done = repo.guard("group", "topic")
    assert done.returncode == 0, done.stderr
    assert "1 of 2" in done.stdout and "checked already" in done.stdout
    checked = [call["named"][-1] for call in repo.calls()]
    assert checked.count("tests/test_one.py") == 1


def test_a_commit_is_checked_again_after_another_content(repo):
    """The same content changes other files there, so other test files are run."""
    repo.commit_on("topic", new="new")
    repo.add_commit("topic", last="last")
    assert repo.guard("group", "topic").returncode == 0
    repo.commit_on("other", kept="changed")
    repo.add_commit("other", kept="", new="new")
    repo.add_commit("other", last="another")
    done = repo.guard("group", "other")
    assert done.returncode == 0, done.stderr
    assert [RULE_TEST, "tests/test_kept.py", "tests/test_new.py"] in (
        [call["named"] for call in repo.calls()]
    )


def test_the_first_commit_of_all_is_checked_whole(repo):
    """It has no parent; the guarded branch is still to be made from it."""
    repo.git("config", "commitguard.branch", "next")
    done = repo.guard("group", "HEAD")
    assert done.returncode == 0, done.stderr
    assert sorted(repo.calls()[0]["named"]) == ["tests/test_kept.py", RULE_TEST]


def test_a_content_that_passed_does_not_spare_the_commits_before_it(repo):
    """The last content was tested by itself first, as after a commit is split."""
    repo.write(one="repaired")
    repo.git("add", "-A")
    assert repo.guard("group").returncode == 0
    repo.git("reset", "-q", "--hard")
    repo.commit_on("topic", one="UGLY")
    repo.add_commit("topic", one="repaired")
    before = len(repo.calls())
    done = repo.guard("group", "topic")
    assert done.returncode == 1
    assert "1 of 2" in done.stderr and "the formatter failed" in done.stderr
    assert len(repo.calls()) == before


def test_the_receipt_holds_the_number_of_skipped_tests(repo):
    target = repo.commit_on("topic", new="SKIPS")
    assert "1 skipped" in repo.guard("group", target).stdout
    tree = repo.git("rev-parse", f"{target}^{{tree}}")
    receipt = repo.root / ".git/commit-guard/passed" / tree
    assert json.loads(receipt.read_text()) == {
        "commit": target,
        "failed": 0,
        "skipped": 1,
        "tests": 3,
    }


def test_a_commit_beside_the_branch_is_tested_with_a_note(repo):
    target = repo.commit_on("topic", new="new")
    repo.write(kept="moved on")
    repo.git("commit", "-aqm", "the branch moves on")
    done = repo.guard("group", target)
    assert done.returncode == 0, done.stderr
    assert "does not contain the branch's tip" in done.stdout
    assert "merge --ff-only" not in done.stdout


def test_a_branch_that_moves_during_the_tests_of_a_commit_asks_for_a_rebase(repo):
    """A second run on the same commit then says why a fast-forward cannot work."""
    target = repo.commit_on("topic", new="new")
    peers = "$(git commit-tree -p HEAD -m peer 'HEAD^{tree}')"
    repo.during_the_tests(f"cd '{repo.root}' && git update-ref HEAD {peers}")
    done = repo.guard("group", target)
    assert done.returncode == 1
    assert "the branch moved while the tests ran" in done.stderr
    assert "Rebase the commits and run the test command once more" in done.stderr
    repo.during_the_tests("")
    second = repo.guard("group", target)
    assert second.returncode == 0, second.stderr
    assert "has passed already" in second.stdout
    assert "does not contain the branch's tip" in second.stdout
    assert second.stdout.splitlines()[-1] == "Now: finish as the refusal said."
    assert "merge --ff-only" not in second.stdout


def test_a_branch_that_moves_during_the_tests_asks_for_a_second_run(repo):
    repo.write(new="new")
    repo.git("add", "-A")
    peers = "$(git commit-tree -p HEAD -m peer 'HEAD^{tree}')"
    repo.during_the_tests(f"cd '{repo.root}' && git update-ref HEAD {peers}")
    done = repo.guard("group")
    assert done.returncode == 1
    assert "the branch moved while the tests ran" in done.stderr
    assert "Run the test command once more" in done.stderr
    assert repo.guard("group").returncode == 0


# ------------------------------------------------------------ the environments


def test_a_missing_environment_names_the_command_that_builds_it(repo):
    repo.environment.rename(repo.folder / "away")
    done = repo.guard("group", repo.commit_on("topic", new="new"))
    assert done.returncode == 1
    assert f"{repo.environment} is missing" in done.stderr
    there = f"  cd {repo.root.resolve()} && "
    lines = done.stderr.splitlines()
    assert lines[-2:] == [f"{there}create the environment", f"{there}install the pins"]


def test_a_folder_without_a_working_python_is_not_built_over(repo):
    """The command that builds an environment could empty a folder that is there."""
    repo.environment.rename(repo.folder / "away")
    target = repo.commit_on("topic", new="new")
    dead = repo.environment / "bin" / "python"
    dead.parent.mkdir(parents=True)
    for _ in range(2):
        done = repo.guard("group", target)
        assert done.returncode == 1
        assert f"{repo.environment} has no working bin/python" in done.stderr
        assert "create the environment" not in done.stderr
        if not dead.is_symlink():
            dead.symlink_to(repo.folder / "gone")


def test_the_environments_are_those_the_tested_content_names(repo):
    """The settings are read from the content under test, not from HEAD."""
    file = repo.root / ".githooks/commit_guard.json"
    file.write_text(file.read_text().replace('".venv-guard"', '".venv-other"'))
    repo.git("add", "-A")
    done = repo.guard("group")
    assert done.returncode == 1
    assert f"{repo.root / '.venv-other'} is missing" in done.stderr


def test_an_environment_that_differs_from_the_pins_is_refused(repo):
    """The pins are those of the tested content. An environment is never made anew.

    The command that is shown names them itself: the main checkout has other ones.
    """
    repo.git("switch", "-qc", "topic")
    pins = '[dependency-groups]\nguard = ["pytest==0.1", "no-such-package>=2,<3"]\n'
    (repo.root / "pyproject.toml").write_text(pins)
    repo.git("commit", "-aqm", "other pins")
    repo.git("switch", "-q", BRANCH)
    done = repo.guard("group", "topic")
    assert done.returncode == 1
    assert "pytest==0.1 is wanted, " in done.stderr
    assert "no-such-package>=2,<3 is wanted, nothing is installed" in done.stderr
    there, _, install = done.stderr.splitlines()[-1].partition(" && ")
    assert there == f"  cd {repo.root.resolve()}"
    python = ".venv-guard/bin/python"
    wanted = ["pytest==0.1", "no-such-package>=2,<3"]
    assert shlex.split(install) == ["uv", "pip", "install", "--python", python, *wanted]
    assert "create the environment" not in done.stderr
    assert repo.calls() == []


@pytest.mark.parametrize("status", [0, 1])
@pytest.mark.parametrize("writes", ["a faulty line", "\\351 is no UTF-8", ""])
def test_a_fault_of_an_environments_python_is_shown_as_it_is(repo, writes, status):
    """A faulty ``.pth`` file makes Python write to its error stream and go on."""
    away = repo.folder / "away"
    repo.environment.rename(away)
    python = repo.environment / "bin" / "python"
    python.parent.mkdir(parents=True)
    answer = f'printf "{writes}\\n" >&2\n{shlex.quote(str(away / "bin/python"))} "$@"'
    python.write_text(
        f"#!/bin/sh\n{answer if writes else 'cat >/dev/null'}\nexit {status}\n"
    )
    python.chmod(0o755)
    done = repo.guard("group", repo.commit_on("topic", new="new"))
    assert done.returncode == 1
    shown = {"": f"its Python wrote nothing (exit status {status})"}.get(writes, writes)
    shown = shown.replace("\\351", "\N{REPLACEMENT CHARACTER}")
    assert f"could not be compared with pyproject.toml:\n{shown}\n" in done.stderr
    assert done.stderr.splitlines()[-1].endswith(" && install the pins")


def test_the_pins_of_the_main_checkout_are_installed_as_the_settings_say(repo):
    """The command of the settings reads the file that is there: the tested one."""
    pins = repo.root / "pyproject.toml"
    pins.write_text(pins.read_text().replace("guard = [", 'guard = ["not-there==2", '))
    repo.git("add", "-A")
    done = repo.guard("group")
    assert done.returncode == 1
    shown = f"  cd {repo.root.resolve()} && install the pins"
    assert done.stderr.splitlines()[-1] == shown


def _hold(repo, *installed: str, folders: tuple[str, ...] = ()) -> None:
    """Have the environment hold packages, each as ``name==version``, by their notes.

    Those named in *folders* were installed from a folder.
    """
    packages = repo.environment / "packages"
    for name, _, version in (each.partition("==") for each in installed):
        notes = packages / f"{name.replace('-', '_')}-{version}.dist-info"
        notes.mkdir(parents=True)
        (notes / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n")
        if name in folders:
            origin = {"url": f"file:///the/{name}", "dir_info": {"editable": True}}
            (notes / "direct_url.json").write_text(json.dumps(origin))
    # The guard's -I keeps PYTHONPATH out, so the folder is named in the code itself.
    first = f"import sys; sys.path.insert(0, {str(packages)!r})\n"
    (repo.environment / "bin/python").write_text(
        f"#!{sys.executable}\nimport os, sys\nwords = sys.argv[1:]\n"
        f"words[2] = {first!r} + words[2]\n"
        f"os.execv({sys.executable!r}, [{sys.executable!r}, *words])\n"
    )


def _refusal_of_other_pins(repo, here: str, tested: str, **variables: str) -> str:
    """Return what ``group`` says of a topic's pins when the branch has others."""
    pins = repo.root / "pyproject.toml"
    repo.git("switch", "-qc", "topic")
    pins.write_text(tested, encoding="utf-8")
    repo.git("commit", "-aqm", "the tested pins")
    repo.git("switch", "-q", BRANCH)
    pins.write_text(here, encoding="utf-8")
    done = repo.guard("group", "topic", **variables)
    assert done.returncode == 1
    assert repo.calls() == []
    return done.stderr


def _shown(repo, stderr: str) -> list[str]:
    """Return the commands of a refusal, without the ``cd`` before each."""
    there = f"  cd {repo.root.resolve()} && "
    lines = stderr.splitlines()
    return [line[len(there) :] for line in lines if line.startswith(there)]


def _guard_group(*wanted: str) -> str:
    return f"[dependency-groups]\nguard = {json.dumps(wanted)}\n"


_BY_NAME = "uv pip install --python .venv-guard/bin/python "


def test_what_both_files_want_is_left_to_the_command_of_the_settings(repo):
    """That one may know a package from a folder, which no name would find."""
    here = _guard_group("of-a-folder")
    tested = _guard_group("of-a-folder", "not-there==2")
    said = _refusal_of_other_pins(repo, here, tested)
    assert _shown(repo, said) == ["install the pins", f"{_BY_NAME}not-there==2"]


def test_the_command_by_name_mends_what_that_of_the_settings_undoes(repo):
    """The first installs the pins of the main checkout, also over one that is right."""
    _hold(repo, "tool==9.0.2")
    here = _guard_group("tool==8.0.0", "nope==1")
    tested = _guard_group("tool==9.0.2", "nope==1", "other==3")
    said = _refusal_of_other_pins(repo, here, tested)
    assert "tool==9.0.2 is wanted" not in said
    assert _shown(repo, said) == [
        "install the pins",
        f"{_BY_NAME}tool==9.0.2 other==3",
    ]
    assert "/pyproject.toml, which is not the\nfile under test" in said


def test_pins_that_only_the_tested_content_has_are_installed_together(repo):
    """The installer can then see that two of them do not go together."""
    _hold(repo, "one==1", "two==1")
    here = _guard_group("one==1", "two>=0")
    tested = _guard_group("one==2", "two==1")
    said = _refusal_of_other_pins(repo, here, tested)
    assert _shown(repo, said) == [f"{_BY_NAME}one==2 two==1"]


@pytest.mark.parametrize("installed", [True, False])
def test_a_package_from_a_folder_is_never_installed_by_its_name(repo, installed):
    """Its name would fetch another one from the package index.

    One that is not installed may come from a folder too when the main checkout asks
    for it: the command of the settings knows.
    """
    held = ["mine==1"] if installed else []
    _hold(repo, "tool==1", *held, folders=("mine",))
    here = _guard_group("tool==1", "mine")
    tested = _guard_group("tool==2", "mine>=2")
    said = _refusal_of_other_pins(repo, here, tested)
    assert _shown(repo, said) == ["install the pins", f"{_BY_NAME}tool==2"]
    where = "1 is installed from file:///the/mine" if installed else "nothing is"
    assert f"mine>=2 is wanted, {where}" in said


def test_a_group_that_the_main_checkout_lacks_leaves_the_others_to_the_settings(repo):
    file = repo.root / ".githooks/commit_guard.json"
    text = file.read_text().replace('["group:guard"]', '["group:guard", "group:more"]')
    file.write_text(text)
    repo.git("commit", "-aqm", "one more group is asked for")
    here = _guard_group("of-a-folder")
    said = _refusal_of_other_pins(repo, here, f'{here}more = ["not-there==2"]\n')
    assert _shown(repo, said) == ["install the pins", f"{_BY_NAME}not-there==2"]


@pytest.mark.parametrize("here", ["", "<<<<<<< not to be read\n"])
def test_a_main_checkout_whose_pins_cannot_be_read_asks_for_nothing(repo, here):
    said = _refusal_of_other_pins(repo, here, _guard_group("not-there==2"))
    assert _shown(repo, said) == [f"{_BY_NAME}not-there==2"]


def test_a_refusal_needs_no_locale_that_can_write_the_files_text(repo):
    """A dash in a comment is one that Latin-1 has no letter for."""
    here = _guard_group("not-there==1") + "# a dash \u2014 and more\n"
    tested = here.replace("==1", "==2")
    latin = {"LC_ALL": "en_US.ISO8859-1"}
    said = _refusal_of_other_pins(repo, here, tested, **latin)
    assert "not-there==2 is wanted, nothing is installed" in said


def test_a_new_environment_says_when_it_gets_other_pins_than_the_tested_ones(repo):
    """The commands that build one read the file of the main checkout."""
    pins = repo.root / "pyproject.toml"
    said = f"the pins of {repo.root.resolve()}/pyproject.toml, which is not the\nfile"
    repo.git("switch", "-qc", "topic")
    pins.write_text(pins.read_text() + "# another file\n")
    repo.git("commit", "-aqm", "another file")
    repo.environment.rename(repo.folder / "away")
    done = repo.guard("group", "topic")
    assert done.returncode == 1
    assert "install the pins" in done.stderr and said not in done.stderr
    repo.git("switch", "-q", BRANCH)
    done = repo.guard("group", "topic")
    assert done.returncode == 1
    assert "install the pins" in done.stderr and said in done.stderr


@pytest.mark.parametrize("there", [False, True])
def test_what_the_tests_need_and_the_caller_lacks_is_said_before_the_run(repo, there):
    """One line names it, and the tests run all the same.

    The look sees only the variables that the tests get.
    """
    file = repo.root / ".githooks/commit_guard.json"
    settings = json.loads(file.read_text())
    need = {"try": "command -v a-program-of-this-test", "otherwise": "it is not there."}
    unlisted = {"try": 'test -z "$NOT_LISTED"', "otherwise": "it came through."}
    file.write_text(json.dumps({**settings, "needs": [need, unlisted]}))
    repo.git("add", "-A")
    if there:
        program = repo.folder / "programs" / "a-program-of-this-test"
        program.write_text("#!/bin/sh\n")
        program.chmod(0o755)
    done = repo.guard("group", NOT_LISTED="x")
    assert done.returncode == 0, done.stderr
    lines = done.stdout.splitlines()
    assert ("commit guard: note: it is not there." == lines[0]) is not there
    assert done.stdout.count("commit guard: note: ") == (not there)
    assert len(repo.calls()) == 2


# ------------------------------------------------------------ an end in one sentence


def _assert_a_bad_report(repo, done, run: str, why: str) -> None:
    """The refusal names the run and the kept output, and no receipt is written."""
    assert done.returncode == 1
    *_, said, kept = done.stderr.splitlines()
    assert said.startswith(f"the report of {run} {why}")
    file = repo.root / ".git/commit-guard/last-failure.txt"
    assert kept == f"The whole output is in {file.resolve()}"
    assert file.is_file()


def test_a_report_that_is_no_xml_fails_the_full_run(repo):
    """The file that spoils it is one that no commit of the group changed."""
    repo.write(kept="GARBLED")
    repo.git("commit", "-aqm", "a file that spoils the report is there already")
    done = repo.guard("group", repo.commit_on("topic", new="new"))
    _assert_a_bad_report(repo, done, "the full tests", "is no JUnit report: ")
    assert len(done.stderr.splitlines()) == 2
    assert not list((repo.root / ".git/commit-guard").glob("passed/*"))


def test_a_full_run_whose_report_holds_no_test_is_not_a_passed_one(repo):
    """The run itself ends well here: only its report tells that nothing was tested."""
    file = repo.root / ".githooks/commit_guard.json"
    file.write_text(json.dumps({**json.loads(file.read_text()), "suite": ["ivy_lsp"]}))
    repo.git("add", "-A")
    done = repo.guard("group")
    why = "is not a passed run: 0 tests, 0 failed."
    _assert_a_bad_report(repo, done, "the full tests", why)
    assert not list((repo.root / ".git/commit-guard").glob("passed/*"))


@pytest.mark.parametrize("empty", [False, True])
def test_a_commit_whose_own_run_left_a_bad_report_is_refused(repo, empty):
    """The next commit takes the cause away, so the full tests would not meet it."""
    if empty:
        file = repo.root / ".githooks/commit_guard.json"
        settings = {**json.loads(file.read_text()), "rule_tests": ["ivy_lsp"]}
        file.write_text(json.dumps(settings))
        repo.git("commit", "-aqm", "the rule tests are in no file")
        repo.git("switch", "-qc", "topic")
        repo.git("rm", "-q", "tests/test_kept.py")
        repo.git("commit", "-qm", "no test file is left to run for this one")
        repo.git("switch", "-q", BRANCH)
    else:
        repo.commit_on("topic", kept="GARBLED")
    repo.add_commit("topic", kept="repaired")
    done = repo.guard("group", "topic")
    assert "1 of 2" in done.stderr
    why = "is not a passed run: 0 " if empty else "is no JUnit report: "
    run = "the rule tests and the changed test files"
    _assert_a_bad_report(repo, done, run, why)
    assert not list((repo.root / ".git/commit-guard").glob("checked/*"))


def test_an_error_of_the_system_ends_the_run_in_one_sentence(repo):
    """Here nothing can be written where the receipts are kept."""
    (repo.root / ".git/commit-guard").write_text("a file, not a folder")
    repo.write(new="new")
    repo.git("add", "-A")
    done = repo.guard("group")
    assert done.returncode == 1
    assert done.stderr.startswith("commit guard: ended by ")
    assert len(done.stderr.splitlines()) == 1


def test_a_child_gets_the_listed_variables_and_no_other(repo):
    repo.write(new="new")
    repo.git("add", "-A")
    planted = {"A_SECRET_TOKEN": "x", "CLAUDE_CODE_SESSION_ID": "x"}
    index = str(repo.root / ".git/index")
    done = repo.guard("group", GIT_INDEX_FILE=index, **planted)
    assert done.returncode == 0, done.stderr
    allowed = {"PATH", "HOME", "TMPDIR", "PYTHONPATH", "IVY_LSP_DEV_ROOT"}
    # The system adds these two to any process on its own.
    allowed |= {"LC_CTYPE", "__CF_USER_TEXT_ENCODING"}
    for call in repo.calls() + repo.calls("formatter"):
        assert set(call["variables"]) <= allowed
        assert call["variables"]["PYTHONPATH"] == call["folder"] != str(repo.root)
        assert not call["blocked"]
        own = Path(call["folder"]).parents[1]
        assert own.parent == repo.temporary.resolve()
        assert Path(call["variables"]["TMPDIR"]).parent == own


def test_tests_that_would_import_another_engine_are_refused(repo):
    settings = repo.root / ".githooks/commit_guard.json"
    text = settings.read_text()
    settings.write_text(text.replace('"PYTHONPATH": "{engine}"', '"PYTHONPATH": "/"'))
    repo.git("add", "-A")
    done = repo.guard("group", PYTHONPATH=str(repo.root))
    assert done.returncode == 1
    assert "the tests would import ivy_lsp from" in done.stderr
    assert not repo.calls()


@pytest.mark.parametrize("own_settings", [False, True])
def test_a_linked_worktree_uses_the_environment_of_the_main_checkout(
    tmp_path, own_settings
):
    """The main checkout is found where a submodule's git folder names it.

    git moves that name to another file once worktrees have settings of their own.
    """
    repo = GuardedRepository(tmp_path)
    far = tmp_path / "modules" / "ivy-lsp"
    far.parent.mkdir()
    repo.git("init", "-q", "--separate-git-dir", str(far))
    repo.git("config", "core.worktree", "../../repository")
    if own_settings:
        repo.git("sparse-checkout", "init")
        repo.git("sparse-checkout", "disable")
        asked = ("config", "--file", str(far / "config"), "core.worktree")
        assert repo.run("git", *asked).returncode == 1
    linked = tmp_path / "linked"
    repo.git("worktree", "add", "-q", "-b", "other", str(linked))
    (linked / "tests/test_new.py").write_text("new")
    repo.git("add", "-A", at=linked)
    done = repo.guard("group", at=linked)
    assert done.returncode == 0, done.stderr
    assert "tests/test_new.py" in _files_of_the_full_run(repo)
    assert len(list((far / "commit-guard/passed").iterdir())) == 1


# --------------------------------------------------------- against an engine


def test_the_plugin_is_tested_against_the_engines_committed_code(tmp_path):
    repo = GuardedRepository(tmp_path, engine=True)
    (repo.engine / "ivy_lsp/__init__.py").write_text("NOT_COMMITTED = True\n")
    copy = "$IVY_LSP_DEV_ROOT/ivy_lsp/__init__.py"
    repo.during_the_tests(f'cp "{copy}" "{tmp_path}/seen"')
    repo.write(new="new")
    repo.git("add", "-A")
    done = repo.guard("group")
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "seen").read_text() == "FIRST = True\n"
    assert repo.left_behind() == []


def test_another_engine_checkout_can_be_named(tmp_path):
    repo = GuardedRepository(tmp_path, engine=True)
    clone = tmp_path / "clone"
    repo.git("clone", "-q", str(repo.engine), str(clone))
    repo.engine.rename(tmp_path / "away")
    repo.write(new="new")
    repo.git("add", "-A")
    refused = repo.guard("group")
    assert refused.returncode == 1
    assert '"group" and "receipt" also take another one: --engine' in refused.stderr
    done = repo.guard("group", "--engine", str(clone))
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("linked", [False, True])
def test_the_engine_can_be_a_submodule_or_a_linked_worktree(tmp_path, linked):
    """Its ``.git`` is a file then, which names the folder the commits are in."""
    repo = GuardedRepository(tmp_path, engine=True)
    engine = repo.engine
    if linked:
        engine = tmp_path / "linked"
        repo.git("worktree", "add", "-q", "--detach", str(engine), at=repo.engine)
    else:
        far = tmp_path / "modules"
        repo.git("init", "-q", "--separate-git-dir", str(far), at=engine)
        repo.git("config", "core.worktree", "../ivy-lsp", at=engine)
    assert (engine / ".git").is_file()
    (engine / "ivy_lsp/only_here.py").write_text("")
    repo.git("add", "-A", at=engine)
    repo.git("commit", "-qm", "only here", at=engine)
    repo.during_the_tests('test -e "$IVY_LSP_DEV_ROOT/ivy_lsp/only_here.py"')
    repo.write(new="new")
    repo.git("add", "-A")
    done = repo.guard("group", "--engine", str(engine))
    assert done.returncode == 0, done.stderr


def test_an_engine_that_moves_during_the_tests_asks_for_a_second_run(tmp_path):
    repo = GuardedRepository(tmp_path, engine=True)
    repo.write(new="new")
    repo.git("add", "-A")
    move = f"cd '{repo.engine}' && git commit -q --allow-empty -m peer"
    repo.during_the_tests(move)
    done = repo.guard("group")
    assert done.returncode == 1
    assert "the engine moved while the tests ran" in done.stderr


def test_a_repository_without_an_engine_refuses_the_option(repo):
    done = repo.guard("group", repo.commit_on("topic", new="new"), "--engine", ".")
    assert done.returncode == 1
    assert "takes no --engine" in done.stderr


# ------------------------------------------------ what a run makes and removes


def _saying(text: str, file: Path) -> str:
    """Return the shell command that makes a file of one line, whole at once."""
    return f"echo {text} > {file}.part && mv {file}.part {file}"


def _start_a_run_that_hangs(repo, script="exec sleep 120") -> subprocess.Popen:
    """Start a run and return it once the stand-in is in the middle of the tests."""
    ready = repo.folder / "ready"
    repo.during_the_tests(f"{_saying('$$', ready)}; {script}")
    child = _start(repo)
    child.sleeper = int(repo.wait_for(ready, child))
    ready.unlink()
    return child


def _hear_every_signal() -> None:
    """Undo what a shell sets for a job in the background: SIGINT is ignored there."""
    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, signal.SIG_DFL)


def _start(repo, **variables: str) -> subprocess.Popen:
    script = str(repo.root / ".githooks/commit_guard.py")
    return subprocess.Popen(
        [sys.executable, script, "group"],
        cwd=repo.root,
        env={**repo.variables, **variables},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        preexec_fn=_hear_every_signal,
    )


def _pass(repo) -> None:
    for words in (["group"], ["group", "--", "tests/test_new.py"], ["group", "topic"]):
        done = repo.guard(*words)
        assert done.returncode == 0, done.stderr


def _fail(repo) -> None:
    repo.during_the_tests("exit 1")
    assert repo.guard("group").returncode == 1


def _be_stopped(repo) -> None:
    child = _start_a_run_that_hangs(repo)
    child.terminate()
    assert child.wait(timeout=60) == 130


def _be_killed(repo) -> None:
    child = _start_a_run_that_hangs(repo)
    child.kill()
    child.wait(timeout=60)
    os.kill(child.sleeper, signal.SIGKILL)


# Worktrees and plain folders of somebody else, called like what a run makes or made.
_FOREIGN_WORKTREES = {
    "commit-guard-mine/repository": (),
    "temporary/commit-guard-mine/1/repository": ("--lock",),
    "temporary/commit-guard-aaaaaaaa/repository": (
        "--lock",
        "--reason",
        "temporary, made by the commit guard",
    ),
    "temporary/full": (),
}
_FOREIGN_FOLDERS = [
    "commit-guard-other/full/repository",
    "temporary/commit-guard-bbbbbbbb",
    "temporary/commit-guard-index-1",
    "temporary/repository",
    "temporary/1",
]


@pytest.mark.parametrize("ends", [_pass, _fail, _be_stopped, _be_killed])
def test_a_run_touches_nothing_that_it_did_not_make(repo, ends):
    """Neither does the run after it, whose tests pass."""
    for name, lock in _FOREIGN_WORKTREES.items():
        repo.git("worktree", "add", "-q", *lock, "--detach", str(repo.folder / name))
    repo.commit_on("topic", other="other")
    repo.write(new="new")
    repo.git("add", "-A")
    precious = [
        repo.folder / name / "precious.txt"
        for name in [*_FOREIGN_WORKTREES, *_FOREIGN_FOLDERS]
    ]
    for file in precious:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("not committed")
    before, there = repo.own_state(), repo.left_behind()
    ends(repo)
    left = repo.left_behind()
    assert len(set(left) - set(there)) == (ends is _be_killed)
    assert repo.own_state() == before
    repo.during_the_tests("")
    repo.write(new="another")
    repo.git("add", "-A")
    before = repo.own_state()
    done = repo.guard("group")
    assert done.returncode == 0, done.stderr
    assert repo.left_behind() == left
    assert repo.own_state() == before
    assert [file.read_text() for file in precious] == ["not committed"] * 9


def test_the_engines_repository_is_only_read(tmp_path):
    repo = GuardedRepository(tmp_path, engine=True)
    before = repo.own_state(repo.engine)
    repo.write(new="new")
    repo.git("add", "-A")
    _be_killed(repo)
    assert repo.own_state(repo.engine) == before


def test_the_clone_has_no_git_hook_no_remote_and_no_setting_of_the_repository(repo):
    """Nor does it take a git hook from the user's template folder or settings."""
    ran = repo.folder / "ran"
    home = repo.folder / "home"
    for folder in (repo.root / ".git/hooks", home / "hooks"):
        folder.mkdir(parents=True, exist_ok=True)
        hook = folder / "post-checkout"
        hook.write_text(f"#!/bin/sh\ntouch '{ran}'\n")
        hook.chmod(0o755)
    settings = f"[init]\ntemplateDir = {home}\n[core]\nhooksPath = {home}/hooks\n"
    (home / ".gitconfig").write_text(settings)
    repo.git("config", "commitguard.branch", BRANCH)
    repo.git("remote", "add", "origin", str(repo.folder))
    seen = repo.folder / "seen"
    look = "git remote; git config --get-regexp '^(remote|commitguard)'; ls .git/hooks"
    repo.during_the_tests(f"{{ {look}; }} > '{seen}' 2> /dev/null || true")
    repo.write(new="new")
    repo.git("add", "-A")
    done = repo.guard("group", HOME=str(home))
    assert done.returncode == 0, done.stderr
    assert seen.read_text() == ""
    assert not ran.exists()


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_a_signal_ends_the_tests_and_leaves_nothing(repo, number):
    repo.write(new="new")
    repo.git("add", "-A")
    child = _start_a_run_that_hangs(repo)
    child.send_signal(number)
    assert child.wait(timeout=60) == 130
    assert repo.left_behind() == []
    with pytest.raises(ProcessLookupError):
        os.kill(child.sleeper, 0)


def test_a_second_signal_does_not_disturb_the_end_of_a_run(repo):
    """The tests ignore the first one; they get a few seconds, then they are killed."""
    repo.write(new="new")
    repo.git("add", "-A")
    repo.let_the_tests_be_stubborn()
    noted = repo.folder / "noted"
    waits = f"trap 'echo x > \"{noted}\"' TERM; for _ in $(seq 300); do sleep 0.1; done"
    child = _start_a_run_that_hangs(repo, waits)
    child.terminate()
    repo.wait_for(noted, child)
    child.send_signal(signal.SIGINT)
    assert child.wait(timeout=60) == 130
    assert repo.left_behind() == []
    with pytest.raises(ProcessLookupError):
        os.kill(child.sleeper, 0)


def test_a_signal_during_the_removal_waits_for_it(repo):
    """Should the signal come too late, the test passes and has shown nothing."""
    repo.write(new="new")
    repo.git("add", "-A")
    many = "[open(f'many/{n}', 'w') for n in range(5000)]"
    ready = repo.folder / "ready"
    making = f"mkdir many && '{sys.executable}' -c \"{many}\""
    repo.during_the_tests(f"{making} && {_saying('$PWD/many', ready)}")
    child = _start(repo)
    one_of_them = Path(repo.wait_for(ready, child).strip(), "0")
    deadline = time.monotonic() + 60
    while one_of_them.exists():
        assert time.monotonic() < deadline, "the folder was not removed"
    child.terminate()
    child.wait(timeout=60)
    assert repo.left_behind() == []


def test_a_signal_during_the_checkout_leaves_nothing(repo):
    """A filter of the user runs then, and it ends with git."""
    ready = repo.folder / "ready"
    home = repo.folder / "home"
    home.mkdir()
    slow = f"sh -c '{_saying('$$', ready)}; exec sleep 120'"
    (home / ".gitconfig").write_text(f'[filter "slow"]\nsmudge = "{slow}"\n')
    (repo.root / ".gitattributes").write_text("tests/test_new.py filter=slow\n")
    repo.write(new="new")
    repo.git("add", "-A")
    child = _start(repo, HOME=str(home))
    sleeper = int(repo.wait_for(ready, child))
    child.terminate()
    assert child.wait(timeout=60) == 130
    assert repo.left_behind() == []
    with pytest.raises(ProcessLookupError):
        os.kill(sleeper, 0)


def test_a_signal_that_the_caller_ignores_ends_nothing(repo):
    """As under nohup: the terminal closes and the run goes on."""
    repo.write(new="new")
    repo.git("add", "-A")
    number = repo.folder / "number"
    repo.during_the_tests(f"kill -HUP $(cat '{number}')")
    script = str(repo.root / ".githooks/commit_guard.py")
    ignoring = f"trap '' HUP; echo $$ > '{number}'; exec \"$0\" \"$@\""
    done = repo.run("sh", "-c", ignoring, sys.executable, script, "group")
    assert done.returncode == 0, done.stderr


def test_two_runs_at_once_do_not_disturb_each_other(repo):
    repo.write(new="new")
    repo.git("add", "-A")
    child = _start_a_run_that_hangs(repo)
    repo.during_the_tests("")
    going = repo.left_behind()
    done = repo.guard("group")
    assert done.returncode == 0, done.stderr
    assert repo.left_behind() == going
    child.terminate()
    assert child.wait(timeout=60) == 130
    assert repo.left_behind() == []


def test_what_a_test_leaves_is_removed_and_a_link_loses_the_link_only(repo):
    """A folder that may not be written goes too; one behind a link stays as it is."""
    outside = repo.folder / "outside"
    outside.mkdir()
    (outside / "precious.txt").write_text("not committed")
    outside.chmod(0o500)
    repo.write(new="new")
    repo.git("add", "-A")
    shut = "mkdir -p shut/in && touch shut/in/file && chmod 500 shut/in"
    links = f"ln -s '{outside}' link && ln -s '{outside}/precious.txt' file"
    repo.during_the_tests(f'{links} && {shut} && touch "$TMPDIR/left"')
    done = repo.guard("group")
    assert done.returncode == 0, done.stderr
    assert repo.left_behind() == []
    assert (outside / "precious.txt").read_text() == "not committed"
    assert outside.stat().st_mode & 0o777 == 0o500


def test_a_folder_that_cannot_be_removed_is_named(repo):
    """The temporary folder itself is shut while the tests run."""
    repo.write(new="new")
    repo.git("add", "-A")
    repo.during_the_tests(f"chmod 500 '{repo.temporary}'")
    done = repo.guard("group")
    repo.temporary.chmod(0o700)
    [left] = repo.left_behind()
    assert f"left in place: {repo.temporary / left}\n" in done.stdout


@pytest.mark.parametrize("put", ["mkdir {}", "ln -s ../foreign {}"])
def test_what_has_taken_the_place_of_a_runs_folder_is_kept(repo, put):
    """The path is the one the run made; what lies there now is somebody else's."""
    foreign = repo.folder / "foreign"
    foreign.mkdir()
    (foreign / "inner").mkdir(mode=0o500)
    repo.write(new="new")
    repo.git("add", "-A")
    run = '"$(dirname "$(dirname "$PWD")")"'
    note = "echo x > {}/precious.txt"
    repo.during_the_tests(
        f"mv {run} '{repo.folder}/moved' && {put.format(run)} && {note.format(run)}"
    )
    repo.guard("group")
    [name] = repo.left_behind()
    assert (repo.temporary / name / "precious.txt").read_text() == "x\n"
    assert (foreign / "inner").stat().st_mode & 0o777 == 0o500


@pytest.mark.parametrize("inside", ["tests", ".git", "../linked", "tests/nested"])
def test_a_temporary_folder_inside_the_repository_is_refused(repo, inside):
    """Any of its worktrees counts, and so does another repository within it."""
    linked = repo.folder / "linked"
    repo.git("worktree", "add", "-q", "--detach", str(linked))
    for checkout in (linked, repo.root):
        (checkout / "tests/test_new.py").write_text("new")
        repo.git("add", "-A", at=checkout)
    repo.make(repo.root / "tests/nested", {"a.py": ""})
    folder = repo.root / inside
    before = sorted(folder.iterdir())
    at = linked if inside == "tests" else repo.root
    done = repo.guard("group", at=at, TMPDIR=str(folder))
    assert done.returncode == 1
    assert "Set TMPDIR to a folder outside it" in done.stderr
    assert sorted(folder.iterdir()) == before


@pytest.mark.parametrize("around", ["the main checkout", "the linked one"])
def test_a_temporary_folder_in_a_repository_within_a_checkout_is_refused(repo, around):
    """Seen from a linked worktree, where the two checkouts are not the same."""
    linked = repo.folder / "linked"
    repo.git("worktree", "add", "-q", "--detach", str(linked))
    (linked / "tests/test_new.py").write_text("new")
    repo.git("add", "-A", at=linked)
    nested = (linked if around == "the linked one" else repo.root) / "tests/nested"
    repo.make(nested, {"a.py": ""})
    done = repo.guard("group", at=linked, TMPDIR=str(nested))
    assert done.returncode == 1
    assert "Set TMPDIR to a folder outside it" in done.stderr


def test_a_temporary_folder_inside_the_engine_is_refused(tmp_path):
    repo = GuardedRepository(tmp_path, engine=True)
    repo.write(new="new")
    repo.git("add", "-A")
    inside = repo.engine / "ivy_lsp"
    done = repo.guard("group", TMPDIR=str(inside))
    assert done.returncode == 1
    assert "inside the engine's checkout. Set TMPDIR to" in done.stderr
    assert [path.name for path in inside.iterdir()] == ["__init__.py"]


def test_a_temporary_folder_behind_a_link(repo):
    """As /var is on a Mac."""
    link = repo.folder / "link"
    link.symlink_to(repo.temporary)
    repo.write(new="new")
    repo.git("add", "-A")
    done = repo.guard("group", TMPDIR=str(link))
    assert done.returncode == 0, done.stderr
    assert repo.left_behind() == []


def test_a_link_in_place_of_the_kept_output_is_not_followed(repo):
    notes = repo.folder / "notes"
    notes.write_text("not committed")
    kept = repo.root / ".git/commit-guard/last-failure.txt"
    kept.parent.mkdir()
    kept.symlink_to(notes)
    repo.write(new="FAILS")
    repo.git("add", "-A")
    assert repo.guard("group").returncode == 1
    assert notes.read_text() == "not committed"
    assert "FAILED tests/test_new.py::test_it" in kept.read_text()


# ------------------------------------------------- settings that lead elsewhere


def _group_with_settings(repo, change) -> subprocess.CompletedProcess[str]:
    """Run ``group`` on staged settings that *change* has altered."""
    file = repo.root / ".githooks/commit_guard.json"
    settings = json.loads(file.read_text())
    change(settings)
    file.write_text(json.dumps(settings))
    repo.git("add", "-A")
    return repo.guard("group")


@pytest.mark.parametrize("name", ["..", ".", "", "a/b", "../mine", "absolute"])
def test_a_checkout_that_is_no_plain_name_is_refused(repo, name):
    """The name comes from the tested content; the folder it leads to is not ours."""
    foreign = repo.temporary / "mine"
    foreign.mkdir()
    (foreign / "precious.txt").touch()
    name = str(foreign) if name == "absolute" else name
    done = _group_with_settings(repo, lambda held: held.update(checkout=name))
    assert done.returncode == 1
    assert f'"{name}" is no name for a checkout' in done.stderr
    assert (foreign / "precious.txt").exists()
    assert repo.left_behind() == ["mine"]


@pytest.mark.parametrize("path", ["../mine", "/mine", "tests/../../mine", "--co", ""])
@pytest.mark.parametrize("field", ["suite", "rule_tests", "folder"])
def test_a_test_path_that_leaves_the_checkout_is_refused(repo, field, path):
    def change(settings):
        if field == "folder":
            settings["pytest"]["folder"] = path
        else:
            settings[field].append(path)

    done = _group_with_settings(repo, change)
    assert done.returncode == 1
    assert f'"{path}" is not in the checkout' in done.stderr
    assert not repo.calls()


@pytest.mark.parametrize(
    ("change", "named"),
    [
        (lambda held: held.pop("suite"), "KeyError: 'suite'"),
        (lambda held: held.update(checkout=5), "TypeError: "),
        (lambda held: held.update(checkout="a\0b"), "ValueError: "),
        (lambda held: held.update(environments=[]), "AttributeError: "),
    ],
)
def test_settings_that_cannot_be_used_end_in_one_plain_line(repo, change, named):
    done = _group_with_settings(repo, change)
    assert done.returncode == 1
    last = done.stderr.splitlines()[-1]
    assert last.startswith(f"commit guard: ended by {named}")
    assert last.endswith("Is .githooks/commit_guard.json right?")
    assert "Traceback" not in done.stderr
    assert repo.left_behind() == []


# --------------------------------------------------------- the receipt command


def test_a_receipt_is_written_from_a_passed_report_only(repo):
    report = repo.folder / "report.xml"
    failed = "<testsuite><testcase name='a'><failure/></testcase></testsuite>"
    for text, answer in (
        (failed, "is not a passed run"),
        (failed.replace("failure", "error"), "is not a passed run"),
        ("<testsuite/>", "is not a passed run"),
        ("<testsuite", "is no JUnit report"),
        ("<?xml version='1.0' encoding='x-none'?><a/>", "is no JUnit report"),
        ("<?xml version='1.0' encoding='utf-7'?><a/>", "is no JUnit report"),
        (None, "is no JUnit report"),
    ):
        report.unlink(missing_ok=True)
        if text is not None:
            report.write_text(text)
        refused = repo.guard("receipt", str(report))
        assert refused.returncode == 1
        assert answer in refused.stderr and "Traceback" not in refused.stderr
    assert not (repo.root / ".git/commit-guard/passed").exists()
    report.write_text(failed.replace("failure", "skipped"))
    done = repo.guard("receipt", str(report))
    assert done.returncode == 0, done.stderr
    tree = repo.git("rev-parse", "HEAD^{tree}")
    receipt = repo.root / ".git/commit-guard/passed" / tree
    assert json.loads(receipt.read_text())["skipped"] == 1


def test_a_receipt_is_the_guarded_branchs_also_from_another_branch(repo):
    repo.git("config", "commitguard.branch", BRANCH)
    repo.commit_on("topic", new="new")
    repo.git("switch", "-q", "topic")
    report = repo.folder / "report.xml"
    report.write_text("<testsuite><testcase name='a'/></testsuite>")
    assert repo.guard("receipt", str(report)).returncode == 0
    [receipt] = (repo.root / ".git/commit-guard/passed").iterdir()
    assert json.loads(receipt.read_text())["commit"] == repo.tip()
