"""The commit guard's git hooks let the branch move only to content that has passed."""

from __future__ import annotations

import pytest
from helpers.guarded_repository import BRANCH, GUARD_FOLDER, GuardedRepository

pytestmark = pytest.mark.unit

_NOT_MOVED = "commit guard: live was not moved"
_NOT_COMMITTED = "commit guard: not committed"


@pytest.fixture
def repo(tmp_path):
    """Return a repository whose guard is switched on."""
    made = GuardedRepository(tmp_path)
    made.switch_on()
    return made


def _commands_of(refusal: str) -> list[str]:
    """Return the commands a refusal shows on lines of their own, as one copies them."""
    lines = refusal[refusal.index("commit guard:") :].splitlines()
    return [line.strip() for line in lines if line.startswith("  ")]


def _command_of(refusal: str) -> str:
    return _commands_of(refusal)[0]


def _paste(repo, command: str, **variables: str):
    """Run a shown command alone in a shell that stands in another repository."""
    return repo.run("sh", "-c", command, at=repo.elsewhere(), **variables)


# -------------------------------------------------------------- a commit by hand


def test_a_commit_is_refused_at_once_and_its_two_commands_lead_to_it(repo):
    """The peer's staged file fails its tests; leaving its path out is enough."""
    repo.write(mine="mine", peer="FAILS")
    repo.git("add", "-A")
    refused = repo.run("git", "commit", "-m", "mine")
    assert refused.returncode == 1
    assert refused.stderr.startswith(_NOT_COMMITTED)
    assert not repo.calls()
    assert repo.git("status", "--porcelain").splitlines() == [
        "A  tests/test_mine.py",
        "A  tests/test_peer.py",
    ]
    shown = _command_of(refused.stderr)
    assert shown.endswith("group -- tests/test_mine.py tests/test_peer.py")
    tested = _paste(repo, shown.replace(" tests/test_peer.py", ""))
    assert tested.returncode == 0, tested.stderr
    repo.git("commit", "-qm", "mine", "--", "tests/test_mine.py")
    assert repo.git("status", "--porcelain") == "A  tests/test_peer.py"


def test_the_commands_of_a_refused_commit_work_as_they_are_shown(repo):
    """Also where the refused one was typed, and with a name the shell would split.

    That is in another repository, which stays as it is with its owner's edits.
    """
    there = repo.elsewhere()
    (there / "tests/test_two words.py").write_text("somebody else's staged file")
    repo.git("add", "tests/test_two words.py", at=there)
    before = repo.git("status", "--porcelain", at=there)
    repo.write(**{"two words": "new"})
    repo.git("add", "-A")
    refused = repo.run("git", "-C", str(repo.root), "commit", "-m", "new", at=there)
    assert len(refused.stderr.splitlines()) <= 8
    shown = _command_of(refused.stderr)
    assert shown.startswith(f"cd {repo.root.resolve()} && ")
    tested = _paste(repo, shown)
    assert tested.returncode == 0, tested.stderr
    commit = _finish_of(refused.stderr)
    done = _paste(repo, commit, GIT_EDITOR="echo a message >")
    assert done.returncode == 0, done.stderr
    assert repo.git("status", "--porcelain") == ""
    assert repo.git("status", "--porcelain", at=there) == before


@pytest.mark.parametrize(
    "name", ["tests/test_[ab].py", "tests/test_?.py", ":(top)x.py"]
)
def test_a_name_that_git_reads_as_a_pattern_takes_no_other_file(repo, name):
    """Somebody's failing edit of a file that matches is neither tested nor taken."""
    _commit_past_the_guard(repo, a="first")
    (repo.root / name).write_text("mine")
    repo.git("add", "-A")
    repo.write(a="FAILS")
    refused = repo.run("git", "commit")
    assert _paste(repo, _command_of(refused.stderr)).returncode == 0
    finish = _finish_of(refused.stderr)
    done = _paste(repo, finish, GIT_EDITOR="echo a message >")
    assert done.returncode == 0, done.stderr
    assert repo.git("status", "--porcelain") == " M tests/test_a.py"


def test_a_commit_in_a_linked_worktree_beside_an_engine(tmp_path):
    """There git names the repository to the git hook; the engine is another one."""
    repo = GuardedRepository(tmp_path, engine=True)
    repo.switch_on()
    repo.git("switch", "-q", "--detach")
    linked = tmp_path / "a linked worktree"
    repo.git("worktree", "add", "-q", str(linked), BRANCH)
    (linked / "tests/test_new.py").write_text("new")
    repo.git("add", "-A", at=linked)
    refused = repo.run("git", "commit", at=linked)
    assert refused.stderr.startswith(_NOT_COMMITTED)
    assert _paste(repo, _command_of(refused.stderr)).returncode == 0
    finish = _finish_of(refused.stderr)
    done = _paste(repo, finish, GIT_EDITOR="echo a message >")
    assert done.returncode == 0, done.stderr
    assert repo.git("status", "--porcelain", at=linked) == ""


def test_a_file_staged_in_part_is_tested_as_it_is_staged(repo):
    repo.write(mine="staged")
    repo.git("add", "-A")
    repo.write(mine="FAILS")
    refused = repo.run("git", "commit", "-m", "mine")
    assert len(refused.stderr.splitlines()) <= 8
    shown = _command_of(refused.stderr)
    assert shown.endswith("commit_guard.py group")
    assert _paste(repo, shown).returncode == 0
    repo.git("commit", "-qm", "mine")


def test_a_new_message_for_the_same_content_needs_no_run(repo):
    """Also where the tip has no receipt, as after a commit made past the guard."""
    (repo.root / ".git/commit-guard").rename(repo.folder / "receipts")
    repo.git("commit", "-q", "--amend", "-m", "a better message")
    assert not repo.calls()


def test_the_tips_receipt_can_come_from_a_run_on_the_tip(tmp_path):
    """The switch-on the README describes, with no report of an earlier run."""
    repo = GuardedRepository(tmp_path)
    done = repo.guard("group", "HEAD")
    assert done.returncode == 0, done.stderr
    assert [call["named"] for call in repo.calls()] == [["tests"]]
    assert "Now:" not in done.stdout
    repo.git("config", "commitguard.branch", BRANCH)
    repo.git("config", "core.hooksPath", str(repo.root / ".githooks"))
    assert "has passed already" in repo.guard("group", "HEAD").stdout
    repo.git("commit", "-q", "--amend", "-m", "the guard is on")
    assert len(repo.calls()) == 1


def test_another_branch_and_a_guard_that_is_off_are_left_alone(repo):
    repo.commit_on("topic", new="FAILS")
    repo.git("config", "--unset", "commitguard.branch")
    repo.write(new="FAILS")
    repo.git("add", "-A")
    repo.git("commit", "-qm", "the guard is off")


# ------------------------------- how each refused command is finished afterwards

# What git itself runs while the guard is off, to build what a case starts from.
_PAST_THE_GUARD = ("-c", "core.hooksPath=/dev/null")


def _commit_past_the_guard(repo, **files: str) -> None:
    repo.write(**files)
    repo.git("add", "-A")
    repo.git(*_PAST_THE_GUARD, "commit", "-qm", " ".join(files))


_NO_COMMAND = "repeat or finish the git command: git status says where it stands."


def _finish_of(refusal: str) -> str | None:
    """Return the command a refusal says to finish with, or None when it names none."""
    text = refusal[refusal.index("commit guard:") :]
    said = text.splitlines()
    last = next(line for line in said if "run the test command" in line)
    assert said.index(last) < 8, refusal
    if text.startswith(_NOT_COMMITTED):
        return _commands_of(refusal)[1]
    start = "When it passes (some minutes), "
    if said[2] == start + _NO_COMMAND:
        return None
    assert said[2] == f"{start}finish with", refusal
    assert said[4] == "git status says what is left.", refusal
    return said[3].strip()


def _fast_forward_beside_a_peer(repo):
    repo.commit_on("topic", new="new")
    repo.write(peer="a peer's staged file")
    repo.git("add", "-A")
    return ("git", "merge", "--ff-only", "topic")


def _merge(repo):
    repo.commit_on("topic", new="new")
    _commit_past_the_guard(repo, kept="moved on")
    return ("git", "merge", "--no-edit", "topic")


def _merge_with_a_conflict(repo):
    repo.commit_on("topic", new="new", kept="theirs")
    _commit_past_the_guard(repo, kept="ours")
    assert repo.run("git", "merge", "topic").returncode == 1
    repo.write(kept="both")
    repo.git("add", "-A")
    return ("git", "commit")


def _merge_that_commits_every_change(repo):
    """The conflict is resolved on disk and not staged."""
    _merge_with_a_conflict(repo)
    repo.git("reset", "-q", "--", "tests/test_kept.py")
    return ("git", "commit", "-a")


def _cherry_pick(repo):
    repo.commit_on("topic", new="new")
    _commit_past_the_guard(repo, kept="moved on")
    return ("git", "cherry-pick", "topic")


def _cherry_pick_with_a_conflict(repo):
    repo.commit_on("topic", new="new", kept="theirs")
    _commit_past_the_guard(repo, kept="ours")
    assert repo.run("git", "cherry-pick", "topic").returncode == 1
    repo.write(kept="both")
    repo.git("add", "-A")
    return ("git", "cherry-pick", "--continue")


def _revert(repo):
    _commit_past_the_guard(repo, new="new", other="other")
    _commit_past_the_guard(repo, new="changed")
    return ("git", "revert", "--no-edit", "HEAD")


def _revert_with_a_conflict(repo):
    _commit_past_the_guard(repo, new="new")
    _commit_past_the_guard(repo, new="changed")
    _commit_past_the_guard(repo, new="changed again")
    assert repo.run("git", "revert", "--no-edit", "HEAD~1").returncode == 1
    repo.write(new="both")
    repo.git("add", "-A")
    return ("git", "revert", "--continue")


def _patch_of_the_topic(repo) -> str:
    patch = repo.folder / "topic.patch"
    patch.write_text(repo.git("format-patch", "-1", "--stdout", "topic") + "\n")
    return str(patch)


def _am(repo):
    repo.commit_on("topic", new="new")
    return ("git", "am", _patch_of_the_topic(repo))


def _rebase(repo):
    repo.commit_on("topic", new="new")
    _commit_past_the_guard(repo, kept="moved on")
    return ("git", "rebase", "topic")


def _rebase_beside_an_edit(repo):
    words = _rebase(repo)
    repo.write(rule="an edit of one's own")
    return (*words, "--autostash")


def _rebase_with_patches(repo):
    return ("git", "rebase", "--apply", *_rebase(repo)[2:])


def _commit(repo):
    repo.write(new="new")
    repo.git("add", "-A")
    return ("git", "commit")


def _commit_of_a_path_beside_a_peer(repo):
    repo.write(peer="a peer's staged file")
    return (*_commit(repo), "--", "tests/test_new.py")


def _commit_of_every_change(repo):
    repo.write(kept="changed")
    return ("git", "commit", "-a")


def _amend(repo):
    _commit_past_the_guard(repo, other="other")
    return (*_commit(repo), "--amend")


def _commit_that_skips_the_first_git_hook(repo):
    return (*_commit(repo), "--no-verify")


def _amend_that_skips_the_first_git_hook(repo):
    return (*_amend(repo), "--no-verify")


def _file_that_is_no_longer_tracked(repo):
    repo.git("rm", "-q", "--cached", "tests/test_kept.py")
    return ("git", "commit")


def _hard_reset(repo):
    repo.commit_on("topic", new="new")
    return ("git", "reset", "--hard", "topic")


def _branch_made_anew(repo):
    repo.commit_on("topic", new="new")
    repo.git("switch", "-q", "--detach")
    return ("git", "switch", "-C", BRANCH, "topic")


def _fetch(repo):
    repo.commit_on("topic", new="new")
    repo.git("switch", "-q", "--detach")
    return ("git", "fetch", ".", f"topic:{BRANCH}")


def _reference_beside_somebody_elses_merge(repo):
    """What is under way is not what was refused."""
    target = repo.commit_on("side", new="new")
    words = _merge_with_a_conflict(repo)
    assert words == ("git", "commit")
    mine = repo.git("commit-tree", "-p", "HEAD", "-m", "mine", f"{target}^{{tree}}")
    return ("git", "update-ref", f"refs/heads/{BRANCH}", mine)


# What git status shows afterwards, for the cases where that is not nothing.
_LEFT_ALONE = {
    _fast_forward_beside_a_peer: "A  tests/test_peer.py",
    _commit_of_a_path_beside_a_peer: "A  tests/test_peer.py",
    _rebase_beside_an_edit: " M tests/test_rule.py",
    _file_that_is_no_longer_tracked: "?? tests/test_kept.py",
}


@pytest.mark.parametrize(
    "case",
    [
        _fast_forward_beside_a_peer,
        _merge,
        _merge_with_a_conflict,
        _merge_that_commits_every_change,
        _cherry_pick,
        _cherry_pick_with_a_conflict,
        _revert,
        _revert_with_a_conflict,
        _rebase,
        _rebase_beside_an_edit,
        _hard_reset,
        _commit,
        _commit_of_a_path_beside_a_peer,
        _commit_of_every_change,
        _amend,
        _commit_that_skips_the_first_git_hook,
        _file_that_is_no_longer_tracked,
    ],
)
def test_what_a_refusal_says_to_do_finishes_the_refused_command(repo, case):
    """Both commands are pasted as they are shown, and the command has done its work.

    The guard cannot see ``--amend``; its text says to add it.
    """
    words = case(repo)
    before = repo.tip()
    editor = {"GIT_EDITOR": "echo a message >"}
    refused = repo.run(*words, **editor)
    assert refused.returncode != 0
    assert repo.tip() == before
    finish = _finish_of(refused.stderr)
    if case is _amend:
        assert 'add "--amend" if you amended' in refused.stderr
        finish = finish.replace("git commit", "git commit --amend")
    elif words[1] != "commit" or "--continue" in finish:
        assert "--amend" not in refused.stderr
        assert "-- <paths>" not in refused.stderr  # git refuses paths there
    if case is _merge_that_commits_every_change:
        assert "\nStage what you resolved, then run:\n" in refused.stderr
        repo.git("add", "tests/test_kept.py")
    tested = _paste(repo, _command_of(refused.stderr))
    assert tested.returncode == 0, tested.stderr
    if refused.stderr.startswith(_NOT_COMMITTED):
        last = tested.stdout.splitlines()[-1]
        assert case is _amend or last == f"Now: {finish}"
    else:
        assert "\nNow: finish as the refusal said.\n" in tested.stdout
    done = _paste(repo, finish, **editor)
    assert done.returncode == 0, (finish, done.stderr)
    assert repo.tip() != before
    assert repo.git("status", "--porcelain") == _LEFT_ALONE.get(case, "")
    under_way = "in progress" in repo.git("status")
    assert not under_way and not (repo.root / ".git/sequencer").exists()


@pytest.mark.parametrize(
    "case",
    [
        _am,
        _rebase_with_patches,
        _branch_made_anew,
        _fetch,
        _amend_that_skips_the_first_git_hook,
        _reference_beside_somebody_elses_merge,
    ],
)
def test_a_refusal_names_no_command_where_only_git_can_tell(repo, case):
    words = case(repo)
    before = repo.tip()
    refused = repo.run(*words, GIT_EDITOR="echo a message >")
    assert _NOT_MOVED in refused.stderr
    assert repo.tip() == before
    assert _finish_of(refused.stderr) is None


def test_a_refused_rebase_with_patches_is_finished_as_the_readme_says(repo):
    """No text can name the command: the README does, for a user who knows the case."""
    before = repo.tip()
    refused = repo.run(*_rebase_with_patches(repo))
    assert _NOT_MOVED in refused.stderr
    assert _paste(repo, _command_of(refused.stderr)).returncode == 0
    finish = "git rebase --quit && git switch -C <branch>"
    readme = (GUARD_FOLDER.parent / "README.md").read_text(encoding="utf-8")
    assert f"`{finish}`" in readme
    done = repo.run("sh", "-c", finish.replace("<branch>", BRANCH))
    assert done.returncode == 0, done.stderr
    assert repo.git("log", "--format=%s").splitlines() == ["kept", "new", "first"]
    assert repo.git("symbolic-ref", "HEAD") == f"refs/heads/{BRANCH}"
    assert repo.git("status", "--porcelain") == "" and repo.tip() != before
    assert "in progress" not in repo.git("status")


def test_each_revert_of_a_refused_range_is_finished_as_the_text_says(repo):
    """The second revert is made, and refused, once git goes on after the first."""
    for name in ("other", "one", "two"):
        _commit_past_the_guard(repo, **{name: name})
    done = repo.run("git", "revert", "--no-edit", "HEAD~2..HEAD")
    for left in (True, False):
        assert done.returncode != 0
        assert _paste(repo, _command_of(done.stderr)).returncode == 0
        finished = _paste(repo, _finish_of(done.stderr))
        assert finished.returncode == 0, finished.stderr
        if left:
            assert '(run "git revert --continue" to continue)' in repo.git("status")
            done = repo.run("git", "revert", "--continue")
    assert repo.git("log", "-2", "--format=%s") == 'Revert "one"\nRevert "two"'
    assert repo.git("status", "--porcelain") == ""


@pytest.mark.parametrize("on_disk", ["private", "a peer's later edit"])
@pytest.mark.parametrize("more", [(), ("-a",)])
def test_a_refused_commit_of_a_private_index_is_tested_and_finished_from_it(
    repo, on_disk, more
):
    """The peer's file in the ordinary index is left out, and stays staged there."""
    repo.write(peer="FAILS")
    repo.git("add", "-A")
    index = str(repo.folder / "an index")
    repo.git("read-tree", "HEAD", GIT_INDEX_FILE=index)
    repo.write(new="private")
    repo.git("add", "tests/test_new.py", GIT_INDEX_FILE=index)
    repo.write(new=on_disk)
    editor = {"GIT_EDITOR": "echo a message >"}
    refused = repo.run("git", "commit", *more, GIT_INDEX_FILE=index, **editor)
    assert refused.stderr.startswith(_NOT_COMMITTED)
    tested = _paste(repo, _command_of(refused.stderr))
    assert tested.returncode == 0, tested.stderr
    finish = _finish_of(refused.stderr)
    assert tested.stdout.splitlines()[-1] == f"Now: {finish}"
    done = _paste(repo, finish, **editor)
    assert done.returncode == 0, done.stderr
    held = repo.git("show", "HEAD:tests/test_new.py")
    assert held == (on_disk if more else "private")
    names = repo.git("show", "--format=", "--name-only", "HEAD")
    assert names == "tests/test_new.py"
    assert "test_peer.py" in repo.git("diff", "--cached", "--name-only")


# ------------------------------------------------------- every way to move it


def _fast_forward(repo, target):
    return repo.run("git", "merge", "--ff-only", target)


def _reset(repo, target):
    return repo.run("git", "reset", "--hard", target)


def _update_ref(repo, target):
    return repo.run("git", "update-ref", f"refs/heads/{BRANCH}", target)


def _from_another_folder(repo, target):
    words = ("--git-dir", str(repo.root / ".git"), "update-ref")
    return repo.run("git", *words, f"refs/heads/{BRANCH}", target, at=repo.folder)


def _inside_the_git_folder(repo, target):
    words = ("git", "update-ref", f"refs/heads/{BRANCH}", target)
    return repo.run(*words, at=repo.root / ".git")


def _with_git_variables(repo, target):
    words = ("git", "update-ref", f"refs/heads/{BRANCH}", target)
    git, top = str(repo.root / ".git"), str(repo.root)
    return repo.run(*words, at=repo.folder, GIT_DIR=git, GIT_WORK_TREE=top)


def _from_a_linked_worktree_without_the_scripts(repo, target):
    linked = repo.folder / "linked"
    repo.git("worktree", "add", "-q", "--detach", str(linked))
    repo.git("rm", "-rq", ".githooks", at=linked)
    words = ("git", "update-ref", f"refs/heads/{BRANCH}", target)
    return repo.run(*words, at=linked)


def _push_from_a_clone(repo, target):
    clone = repo.folder / "clone"
    repo.git("clone", "-q", str(repo.root), str(clone))
    repo.git("switch", "-q", "--detach")
    return repo.run("git", "push", "origin", f"{target}:refs/heads/{BRANCH}", at=clone)


_WAYS = [
    _fast_forward,
    _reset,
    _update_ref,
    _from_another_folder,
    _inside_the_git_folder,
    _with_git_variables,
    _from_a_linked_worktree_without_the_scripts,
    _push_from_a_clone,
]


@pytest.mark.parametrize("way", _WAYS)
def test_the_branch_moves_only_to_content_that_passed(repo, way):
    target, before = repo.commit_on("topic", new="new"), repo.tip()
    repo.git("branch", "kept", target)
    refused = way(repo, target)
    assert refused.returncode != 0
    assert _NOT_MOVED in refused.stderr
    assert "read-tree" not in refused.stderr
    assert repo.tip() == before
    tested = _paste(repo, _command_of(refused.stderr))
    assert tested.returncode == 0, tested.stderr
    if way is _fast_forward or way is _reset:
        done = way(repo, target)
        assert done.returncode == 0, done.stderr
        assert repo.git("status", "--porcelain") == ""
    else:
        repo.git("update-ref", f"refs/heads/{BRANCH}", target)
    assert repo.tip() == target


def test_a_refused_fast_forward_is_repeated_after_the_command_that_is_shown(repo):
    """The files moved before git asked; a peer's own edits stay all along."""
    target = repo.commit_on("topic", new="new")
    repo.write(kept="a peer's edit", peer="a peer's staged file")
    repo.git("add", "tests/test_peer.py")
    refused = _fast_forward(repo, target)
    text = refused.stderr[refused.stderr.index("commit guard:") :]
    assert len(text[: text.index("fatal:")].splitlines()) <= 8
    tested = _paste(repo, _command_of(refused.stderr))
    assert tested.returncode == 0, tested.stderr
    assert _fast_forward(repo, target).returncode == 0
    assert repo.git("status", "--porcelain").splitlines() == [
        " M tests/test_kept.py",
        "A  tests/test_peer.py",
    ]


def test_a_refused_fast_forward_can_be_given_up_as_the_readme_says(repo):
    target = repo.commit_on("topic", new="new", rule="changed")
    repo.write(kept="a peer's edit", peer="a peer's staged file")
    repo.git("add", "tests/test_peer.py")
    before = repo.git("status", "--porcelain")
    assert _NOT_MOVED in _fast_forward(repo, target).stderr
    assert repo.git("status", "--porcelain") != before
    repo.git("read-tree", "-m", "-u", target, "HEAD")
    assert repo.git("status", "--porcelain") == before


def test_a_fast_forward_that_was_tested_first_is_done_as_it_is_shown(repo):
    """From a worktree that is on another branch, the command would move that one."""
    target = repo.commit_on("topic", new="new")
    linked = repo.folder / "linked"
    repo.git("worktree", "add", "-q", str(linked), "topic")
    there = repo.guard("group", target, at=linked)
    assert there.returncode == 0, there.stderr
    assert "merge" not in there.stdout
    here = repo.guard("group", target)
    done = _paste(repo, here.stdout.splitlines()[-1])
    assert done.returncode == 0, done.stderr
    assert repo.tip() == target


def test_a_path_given_from_a_subfolder_is_committed_as_it_is_shown(repo):
    repo.switch_on()
    repo.write(new="new")
    repo.git("add", "-A")
    done = repo.guard("group", "--", "test_new.py", at=repo.root / "tests")
    assert done.returncode == 0, done.stderr
    shown = done.stdout.splitlines()[-1].removeprefix("Now: ")
    committed = _paste(repo, shown, GIT_EDITOR="echo new >")
    assert committed.returncode == 0, committed.stderr
    assert repo.git("show", "--name-only", "--format=").split() == ["tests/test_new.py"]


def test_the_engine_is_read_where_it_is_when_git_names_the_repository(tmp_path):
    """The caller's ``GIT_DIR`` reaches the git hook; it is not the engine's."""
    repo = GuardedRepository(tmp_path, engine=True)
    repo.switch_on()
    target = repo.commit_on("topic", new="new")
    assert repo.guard("group", target).returncode == 0
    words = ("git", "update-ref", f"refs/heads/{BRANCH}", target)
    git = str(repo.root / ".git")
    done = repo.run(*words, at=repo.folder, GIT_DIR=git)
    assert done.returncode == 0, done.stderr


def test_a_commit_that_skips_the_first_git_hook_is_refused_by_the_second(repo):
    repo.write(new="new")
    repo.git("add", "-A")
    refused = repo.run("git", "commit", "--no-verify", "-m", "new")
    assert _NOT_MOVED in refused.stderr
    assert repo.git("status", "--porcelain") == "A  tests/test_new.py"
    assert _paste(repo, _command_of(refused.stderr)).returncode == 0
    repo.git("commit", "-q", "--no-verify", "-m", "new")


def test_a_commit_that_was_only_checked_is_not_let_through(repo):
    """The per-commit checks passed for both; the full tests ran on the second."""
    first = repo.commit_on("topic", one="one")
    repo.git("switch", "-q", "topic")
    repo.write(two="two")
    repo.git("add", "-A")
    repo.git("commit", "-qm", "two")
    repo.git("switch", "-q", BRANCH)
    assert repo.guard("group", "topic").returncode == 0
    assert _NOT_MOVED in _update_ref(repo, first).stderr
    assert _fast_forward(repo, "topic").returncode == 0


def test_every_new_commit_needs_its_own_receipt(repo):
    """The last content passed by itself; the text names the commit that did not."""
    repo.write(one="one", two="two")
    repo.git("add", "-A")
    assert repo.guard("group").returncode == 0
    repo.git("reset", "-q", "--hard")
    first = repo.commit_on("topic", one="one")
    last = repo.add_commit("topic", two="two")
    refused = _fast_forward(repo, "topic")
    why = f"because {first[:12]} has not passed the checks that each commit gets. Run:"
    assert why in refused.stderr
    shown = _command_of(refused.stderr)
    assert shown.endswith(f"group {last[:12]}")
    tested = _paste(repo, shown)
    assert tested.returncode == 0, tested.stderr
    assert _fast_forward(repo, "topic").returncode == 0


def test_a_full_run_stands_in_for_a_commits_own_checks(repo):
    repo.commit_on("topic", one="one")
    assert repo.guard("group", "topic").returncode == 0
    repo.add_commit("topic", two="two")
    assert repo.guard("group", "topic").returncode == 0
    (repo.root / ".git/commit-guard/checked").rename(repo.folder / "checked")
    done = _fast_forward(repo, "topic")
    assert done.returncode == 0, done.stderr


def test_a_commit_that_is_taken_back_again_is_asked_for_too(repo):
    """The last content is the branch's own; the one before it never passed."""
    repo.commit_on("topic", kept="FAILS")
    repo.add_commit("topic", kept="")
    refused = _fast_forward(repo, "topic")
    assert "has not passed the checks that each commit gets" in refused.stderr


def test_a_guarded_branch_that_is_not_there_yet_is_made_from_what_passed(repo):
    target = repo.commit_on("topic", new="new")
    repo.git("config", "commitguard.branch", "next")
    refused = repo.run("git", "branch", "next", target)
    assert "next was not moved" in refused.stderr
    assert _paste(repo, _command_of(refused.stderr)).returncode == 0
    repo.git("branch", "next", target)


def test_the_branch_moves_back_to_an_ancestor_and_again_to_its_tip(repo):
    """The ancestor has no receipt: only the last of the two commits has one."""
    repo.commit_on("topic", one="one")
    repo.git("switch", "-q", "topic")
    repo.write(two="two")
    repo.git("add", "-A")
    repo.git("commit", "-qm", "two")
    repo.git("switch", "-q", BRANCH)
    assert repo.guard("group", "topic").returncode == 0
    for name in ("topic", "topic~1", "topic~1", "topic"):
        repo.git("reset", "-q", "--hard", name)
        assert repo.tip() == repo.git("rev-parse", name)
    assert len(repo.calls()) == 3


@pytest.mark.parametrize(
    "words",
    [
        ("branch", "-D", BRANCH),
        ("branch", "-m", BRANCH, "gone"),
        ("branch", "-M", "topic", BRANCH),
        ("update-ref", "-d", f"refs/heads/{BRANCH}"),
        ("symbolic-ref", f"refs/heads/{BRANCH}", "refs/heads/topic"),
    ],
)
@pytest.mark.parametrize("packed", [False, True])
def test_the_branch_is_not_deleted_renamed_or_replaced(repo, words, packed):
    target, before = repo.commit_on("topic", new="FAILS"), repo.tip()
    repo.git("switch", "-q", "--detach", target)
    if packed:
        repo.git("pack-refs", "--all")
    refused = repo.run("git", *words)
    assert refused.returncode != 0
    assert "guarded. It cannot be deleted, renamed or" in refused.stderr
    assert repo.tip() == before
    assert _paste(repo, _command_of(refused.stderr)).returncode == 0
    assert repo.run("git", "config", "commitguard.branch").returncode == 1


@pytest.mark.parametrize("words", [("pack-refs", "--all"), ("gc", "-q")])
def test_the_clean_up_of_references_is_not_taken_for_a_deletion(repo, words):
    before = repo.tip()
    done = repo.run("git", *words)
    assert (done.returncode, done.stderr) == (0, "")
    assert not (repo.root / ".git/refs/heads" / BRANCH).exists()
    assert repo.tip() == before


def test_a_deletion_is_no_clean_up_when_the_packed_file_lacks_the_value(repo):
    """The branch has moved since it was packed: its loose copy is the only one."""
    repo.git("pack-refs", "--all")
    repo.git("commit", "-q", "--amend", "-m", "another commit of that content")
    refused = repo.guard("reference-transaction", "0" * 40)
    assert refused.returncode == 1
    assert "cannot be deleted" in refused.stderr


def test_settings_that_are_half_written_stop_a_commit_with_one_plain_line(repo):
    file = repo.root / ".githooks/commit_guard.json"
    file.write_text(file.read_text()[:-1])
    repo.write(new="new")
    repo.git("add", "tests")
    refused = repo.run("git", "commit", "-m", "new")
    assert refused.returncode == 1
    [said] = refused.stderr.splitlines()
    assert said.startswith("commit guard: ended by JSONDecodeError: ")


def test_a_commit_without_the_engine_beside_it_says_where_that_must_be(tmp_path):
    repo = GuardedRepository(tmp_path, engine=True)
    repo.switch_on()
    repo.engine.rename(tmp_path / "away")
    repo.write(new="new")
    repo.git("add", "-A")
    refused = repo.run("git", "commit", "-m", "new")
    there = f"no engine checkout at {repo.engine.resolve()}. The git hooks need it"
    assert there in refused.stderr


def test_a_move_of_the_engine_voids_the_receipt_of_the_plugin(tmp_path):
    repo = GuardedRepository(tmp_path, engine=True)
    repo.switch_on()
    target = repo.commit_on("topic", new="new")
    assert repo.guard("group", target).returncode == 0
    (repo.engine / "ivy_lsp/new.py").write_text("")
    repo.git("add", "-A", at=repo.engine)
    repo.git("commit", "-qm", "the engine moves", at=repo.engine)
    refused = _fast_forward(repo, target)
    assert "with the engine's present commit" in refused.stderr
    assert _paste(repo, _command_of(refused.stderr)).returncode == 0
    assert _fast_forward(repo, target).returncode == 0
