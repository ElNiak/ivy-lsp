#!/usr/bin/env python3
"""The commit guard: only content that passed the full tests reaches the branch.

``group`` runs the tests beforehand, in throwaway clones, and writes a receipt for the
content that passed. The two git hooks beside this file only look the receipt up, so a
commit never waits for the tests. ``README.md`` says how to switch it on.

A run works in one temporary folder that it makes itself. Removing that folder when the
run ends is the only thing this script ever deletes.

This file is the same, byte for byte, in ivy-lsp and in panther-ivy-plugin. What
differs is in ``commit_guard.json`` beside it; only the command that installs packages
by their names, uv's in both, is written here. It uses the standard library only and
runs on Python 3.9 or newer, because a git hook starts whichever ``python3`` is there.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ElementTree
from pathlib import Path
from typing import Any, Iterator, NamedTuple

_CONFIG = ".githooks/commit_guard.json"
_LAST_LINES = 60
_STOPPING = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
_say = functools.partial(print, flush=True)

# Run by the environment's own Python. It reads the text of two pyproject.toml, the one
# under test and that of the main checkout, and prints for each requirement of the
# first: its text, what is wrong with it here, and whether to leave it to the settings'
# command.
_COMPARE_WITH_PINS = """
import contextlib, json, sys, tomllib
from importlib import metadata
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

def wanted(declared, part):
    kind, _, name = part.partition(":")
    return {
        "project": lambda: declared["project"]["dependencies"],
        "extra": lambda: declared["project"]["optional-dependencies"][name],
        "group": lambda: declared["dependency-groups"][name],
    }[kind]()

tested, main = json.load(sys.stdin)
asked = {}
for part in sys.argv[1:]:
    # What cannot be read there, the settings' command cannot install either.
    with contextlib.suppress(KeyError, TypeError, ValueError):
        for text in wanted(tomllib.loads(main), part):
            asked[text] = canonicalize_name(Requirement(text).name)
tested, answers = tomllib.loads(tested), []
for text in [text for part in sys.argv[1:] for text in wanted(tested, part)]:
    requirement, wrong = Requirement(text), ""
    try:
        found = metadata.distribution(requirement.name)
    except metadata.PackageNotFoundError:
        wrong = "nothing is installed"
        # The settings' command may take it from a folder, which nothing here tells.
        leave = text in asked or canonicalize_name(requirement.name) in asked.values()
    else:
        # Only a package that is not from an index has this note of where it is from.
        origin = json.loads(found.read_text("direct_url.json") or "{}").get("url")
        leave = text in asked or origin is not None
        if not requirement.specifier.contains(found.version, prereleases=True):
            wrong = f"{found.version} is installed"
            if origin is not None:
                wrong += f" from {origin}"
    answers.append([text, wrong, leave])
print(json.dumps(answers))
"""

_OTHER_PINS = """
The first install command takes the pins of {0}/pyproject.toml, which is not the
file under test. If the environment still differs then, the test command says so."""


class Refusal(Exception):
    """The guard says no; the text is what the user reads."""


# ------------------------------------------------------------------ git


def _without_git_variables() -> dict[str, str]:
    return {key: text for key, text in os.environ.items() if key[:4] != "GIT_"}


def _git(
    *words: str,
    at: Path | None = None,
    env: dict[str, str] | None = None,
    given: str | None = None,
) -> str:
    """Run git and return its output; a failure becomes a Refusal with git's words.

    With *at*, git runs in that folder and reads no inherited ``GIT_*`` variable.
    Without it, git runs where the caller is, as the caller's own git would.
    """
    done = subprocess.run(
        ["git", *words],
        cwd=at,
        env=env if env is not None else (_without_git_variables() if at else None),
        input=given,
        stdin=subprocess.DEVNULL if given is None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
    )
    if done.returncode != 0:
        said = done.stderr.strip()
        raise Refusal(f"commit guard: git {shlex.join(words)[:200]} failed: {said}")
    return done.stdout.strip("\n")


def _git_or_none(*words: str, at: Path | None = None) -> str | None:
    try:
        return _git(*words, at=at)
    except Refusal:
        return None


def _names(*words: str, at: Path | None = None) -> list[str]:
    """Return the file names that a git command prints with ``-z``."""
    return [name for name in _git(*words, "-z", at=at).split("\0") if name]


def _tree(commit: str, at: Path | None = None) -> str:
    return _git("rev-parse", "--verify", f"{commit}^{{tree}}", at=at)


def _new_commits(base: str | None, target: str, *more: str) -> list[str]:
    """Return the commits that a branch at *base* would gain, the oldest first."""
    if base is None:
        return [target]
    words = ("rev-list", "--reverse", "--topo-order", *more, target, f"^{base}")
    return _git(*words).split()


def _trees_of(commits: list[str]) -> list[tuple[str, str]]:
    """Return for each commit the tree of its first parent and its own."""
    asked = "".join(f"{each}^1^{{tree}}\n{each}^{{tree}}\n" for each in commits)
    said = _git("cat-file", "--batch-check=%(objectname)", given=asked).splitlines()
    if any(line.endswith(" missing") for line in said):
        # A first commit has no parent; it is compared with nothing.
        empty = _git("hash-object", "-t", "tree", "/dev/null")
        said = [empty if line.endswith(" missing") else line for line in said]
    return list(zip(said[::2], said[1::2]))


# The engine checkout that the tests run against, at the commit it had.
_Engine = NamedTuple("_Engine", [("path", Path), ("commit", str), ("tree", str)])


class _Repository:
    """The repository the command or the git hook was started in."""

    def __init__(self) -> None:
        common = _git("rev-parse", "--path-format=absolute", "--git-common-dir")
        self.common = Path(common).resolve()
        self.state = self.common / "commit-guard"
        self.main = self.common.parent
        # A submodule's git folder names its checkout, in the second file once worktrees
        # have settings of their own.
        for name in ("config", "config.worktree"):
            words = ("config", "--file", str(self.common / name), "core.worktree")
            if named := _git_or_none(*words):
                self.main = (self.common / named).resolve()
        top = _git_or_none("rev-parse", "--path-format=absolute", "--show-toplevel")
        # With GIT_DIR alone, git takes any folder for the work tree.
        real = top is not None and Path(top, ".git").exists()
        self.top = Path(top).resolve() if real else self.main
        self.branch = _git_or_none("config", "commitguard.branch")

    def base(self) -> str | None:
        """Return the guarded branch's commit; when the guard is off, HEAD's."""
        name = f"refs/heads/{self.branch}" if self.branch else "HEAD"
        return _git_or_none("rev-parse", "-q", "--verify", f"{name}^{{commit}}")

    def engine(self, beside: str | None, given: str | None = None) -> _Engine | None:
        """Return the engine the tests run against, or None when they need none.

        It is the checkout at *given*, or else at *beside*, which the settings name
        relative to the main checkout. What counts is its committed HEAD.
        """
        if beside is None:
            if given:
                raise Refusal("commit guard: this repository takes no --engine.")
            return None
        path = Path(given or self.main / beside).resolve()
        if not path.is_dir():
            raise Refusal(
                f"commit guard: no engine checkout at {path}. The git hooks need it\n"
                'there. "group" and "receipt" also take another one: --engine <path>.'
            )
        commit = _git("rev-parse", "HEAD", at=path)
        return _Engine(path, commit, _tree(commit, at=path))

    def has_branch_out(self) -> bool:
        """Tell whether the guarded branch is checked out in ``top``.

        While no branch is guarded, whatever is checked out there counts as it.
        """
        on_it = _git_or_none("symbolic-ref", "-q", "HEAD", at=self.top)
        return self.branch is None or on_it == f"refs/heads/{self.branch}"

    def receipt(self, tree: str, engine: _Engine | None, before: str = "") -> Path:
        """Return where the receipt of a content is kept.

        It is that of a passed full run, or, with *before*, that of one commit's own
        checks: the tree of its first parent tells which files the commit changed.
        """
        key = tree if engine is None else f"{tree}-{engine.tree}"
        return self.state / (f"checked/{before}-{key}" if before else f"passed/{key}")

    def is_checked(self, before: str, tree: str, engine: _Engine | None) -> bool:
        """Tell whether a commit's own checks, or a full run on its content, passed."""
        full = self.receipt(tree, engine).is_file()
        return full or self.receipt(tree, engine, before).is_file()

    def lacks(self, tree: str) -> str | None:
        """Say what keeps a content from the branch, or None when it has passed."""
        if self.receipt(tree, self.engine(_beside_settings().get("engine"))).is_file():
            return None
        moved = any((self.state / "passed").glob(f"{tree}-*"))
        with_it = " with the engine's present commit" if moved else ""
        return f"has not passed the full tests{with_it}"


def _beside_settings() -> dict[str, Any]:
    text = Path(__file__).resolve().with_suffix(".json").read_text(encoding="utf-8")
    return json.loads(text)


def _write_receipt(path: Path, content: dict[str, Any]) -> None:
    """Write what a run found as the receipt at *path*."""
    _write_whole(path, (json.dumps(content, indent=2) + "\n").encode())


def _write_whole(path: Path, content: bytes) -> None:
    """Write a file so that no reader sees half of it; a link there is not followed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    beside = path.with_name(f"{path.name}.{os.getpid()}")
    beside.write_bytes(content)
    os.replace(str(beside), str(path))


# ------------------------------------------------------------- the git hooks


def _shown(repository: _Repository, *words: str) -> str:
    """Return a command of the guard, on a line that works from any folder."""
    script = Path(__file__).resolve()
    with contextlib.suppress(ValueError):
        script = script.relative_to(repository.top)
    command = _private_index(repository) + shlex.join([str(script), *words])
    return f"  {_there(repository.top)}{command}"


def _there(folder: Path) -> str:
    """Return the start of a shown command: pasted alone, it goes to *folder* first."""
    return f"cd {shlex.quote(str(folder))} && "


def _private_index(repository: _Repository) -> str:
    """Return ``GIT_INDEX_FILE=<path>`` and a space when the caller has their own index.

    git names its own index to every git hook too; for that one the text is empty.
    """
    given = os.environ.get("GIT_INDEX_FILE")
    if not given:
        return ""
    index = repository.top / given  # git reads a relative one from there
    folder = Path(_git("rev-parse", "--absolute-git-dir")).resolve()
    own = index.name in ("index", "index.lock") or index.name[:11] == "next-index-"
    if own and index.parent.resolve() == folder:
        return ""
    # "commit -a" writes a copy beside it, which is gone when the commit is refused.
    if index.suffix == ".lock" and index.with_suffix("").exists():
        index = index.with_suffix("")
    return f"GIT_INDEX_FILE={shlex.quote(str(index))} "


def _in_progress() -> str | None:
    """Return the git command that a merge, pick or rebase under way is ended with."""
    folder = Path(_git("rev-parse", "--absolute-git-dir"))
    for name, command in (
        ("CHERRY_PICK_HEAD", "git cherry-pick --continue"),
        ("REVERT_HEAD", "git revert --continue"),
        ("MERGE_HEAD", "git merge --continue"),
        ("rebase-merge", "git rebase --continue"),
    ):
        if (folder / name).exists():
            return command
    return None


def _before_commit() -> None:
    """Refuse a commit on the guarded branch early, with the exact command to run."""
    repository = _Repository()
    tree = _git("write-tree")
    lacks = None if tree == _tree("HEAD") else repository.lacks(tree)
    if lacks is None:
        return
    changed = ("diff", "--cached", "--name-only", "--no-renames")
    paths = _names(*changed)
    here = [f":(top,literal){path}" for path in paths]
    unlike_the_files = _git("diff", "--name-only", "--", *here)
    # git no longer compares a file with the disk once it is out of the index.
    removed = [repository.top / each for each in _names(*changed, "--diff-filter=D")]
    kept = any(os.path.lexists(str(path)) for path in removed)
    # git would read such a name as a pattern, and could take other files with it.
    odd = [path for path in paths if path[0] == ":" or set("*?[\\") & set(path)]
    paths = [f":(literal){path}" if path in odd else path for path in paths]
    index = _there(repository.top) + _private_index(repository)
    going_on = _in_progress()
    amended = 'add "--amend" if you amended'
    run, own = " Run:", ""
    if going_on:  # git takes no paths there, and nothing is amended
        if os.environ.get("GIT_INDEX_FILE", "").endswith(".lock"):
            # "commit -a" staged for itself alone, and git throws that away.
            run = "\nStage what you resolved, then run:"
    elif not unlike_the_files and not kept:
        raise Refusal(
            f"commit guard: not committed, because this content {lacks}. Run:\n"
            f"{_shown(repository, 'group', '--', *paths)}\n"
            f"When it passes (some minutes), commit the same paths ({amended}):\n"
            f"  {index}{shlex.join(['git', 'commit', '--', *paths])}\n"
            'Name only your own paths: "-- <paths>" leaves other people\'s edits out.\n'
            "If somebody else commits in the meantime, run the test command once more."
        )
    else:
        own = (
            'To test only your own files instead, add "-- <paths>": it takes them\n'
            "as they are on disk and leaves other people's edits out.\n"
        )
    raise Refusal(
        f"commit guard: not committed, because the staged content {lacks}.{run}\n"
        f"{_shown(repository, 'group')}\n"
        "It tests all that is staged. When it passes (some minutes"
        f"{'' if going_on else f'; {amended}'}):\n"
        f"  {index}{going_on or 'git commit'}\n{own}"
        "If somebody commits or stages in the meantime, run the test command again."
    )


def _only_packed(repository: _Repository, ref: str, current: str) -> bool:
    """Tell the clean-up of ``git pack-refs`` and ``git gc`` from a real deletion.

    Both reach the git hook as the same line. The clean-up removes the loose copy of a
    branch that the packed file already holds, after that file was closed; a real
    deletion holds the packed file's lock.
    """
    packed = repository.common / "packed-refs"
    if packed.with_suffix(".lock").exists() or not packed.is_file():
        return False
    return f"{current} {ref}" in packed.read_text(encoding="utf-8").splitlines()


def _finish_of_a_move(repository: _Repository, current: str | None, new: str) -> str:
    """Say how a refused move of the branch is finished once its content has passed.

    A command is named only where it is known to work: the refused one left its result
    staged, and either something is under way or the branch can simply go forward. The
    second is so after a refused fast-forward and after a clean revert, which git
    refuses to repeat on its own staged result.
    """
    unknown = "repeat or finish the git command: git status says where it stands."
    at, names = repository.top, ("--name-only", "--no-renames")
    if current is None:
        return unknown
    moved = _names("diff-tree", "-r", *names, current, new, at=at)
    if set(moved) & set(_names("diff-index", "--cached", *names, new, at=at)):
        return unknown
    finish = _in_progress()
    if finish is None:
        patches = Path(_git("rev-parse", "--absolute-git-dir"), "rebase-apply")
        if (
            patches.exists()
            or not repository.has_branch_out()
            or _git_or_none("merge-base", new, current) != current
        ):
            return unknown
        finish = f"git merge --ff-only {new[:12]}"
    return f"finish with\n  {_there(at)}{finish}\ngit status says what is left."


def _first_unchecked(repository: _Repository, base: str | None, new: str) -> str | None:
    """Return the oldest new commit of the branch's own line without a receipt.

    What a merge brings in from the side is left out; ``group <commit>`` checks it too.
    """
    commits = _new_commits(base, new, "--first-parent")
    engine = repository.engine(_beside_settings().get("engine"))
    there_already = _tree(base) if base else None
    for commit, (before, tree) in zip(commits, _trees_of(commits)):
        if tree not in (before, there_already):
            if not repository.is_checked(before, tree, engine):
                return commit
    return None


def _before_branch_moves(new: str) -> None:
    """Let the guarded branch move only to content that has a receipt.

    *new* is the value git wants to give the branch: a commit, zeros for a deletion, or
    ``ref:<name>`` for a branch turned into another one's alias.
    """
    repository = _Repository()
    branch = repository.branch
    ref = f"refs/heads/{branch}"
    # git gives zeros as the old value for some commands, so the branch is read here.
    current = _git_or_none("rev-parse", "-q", "--verify", ref)
    if not new.strip("0"):
        if current is None or _only_packed(repository, ref, current):
            return
    if not new.strip("0") or new.startswith("ref:"):
        raise Refusal(
            f"commit guard: {branch} is guarded. It cannot be deleted, renamed or\n"
            "replaced by another branch. To switch the guard off first:\n"
            f"  {_there(repository.top)}git config --unset commitguard.branch"
        )
    if current and _git_or_none("merge-base", new, current) == new:
        return
    tree, untested = _tree(new), new
    lacks = None if current and tree == _tree(current) else repository.lacks(tree)
    if lacks is None:
        untested = _first_unchecked(repository, current, new) or ""
        if not untested:
            return
        lacks = "has not passed the checks that each commit gets"
    raise Refusal(
        f"commit guard: {branch} was not moved, because {untested[:12]} {lacks}. Run:\n"
        f"{_shown(repository, 'group', new[:12])}\n"
        "When it passes (some minutes), "
        f"{_finish_of_a_move(repository, current, new)}\n"
        "Leave the files and the staged changes as they are until then.\n"
        f"If {branch} moves in the meantime, run the test command once more."
    )


# ------------------------------------------- the run's folder and its programs


def _refuse_temporary_folder_in(name: str, *folders: Path, known: bool = False) -> None:
    """Refuse when a run's folder would lie in one of these, or is *known* to."""
    # Python falls back to the present folder when it may write to no other.
    parent = Path(tempfile.gettempdir()).resolve()
    if known or any(each == parent or each in parent.parents for each in folders):
        raise Refusal(
            f"commit guard: the temporary folder would be in {parent},\n"
            f"inside {name}. Set TMPDIR to a folder outside it."
        )


@contextlib.contextmanager
def _folder_of_this_run(repository: _Repository) -> Iterator[Path]:
    """Make the one folder that a run works in, and remove it when the run ends."""
    asked = ("rev-parse", "--path-format=absolute", "--git-common-dir")
    # The same from any of its worktrees, also those that are elsewhere.
    around = _git_or_none(*asked, at=Path(tempfile.gettempdir()))
    known = bool(around) and Path(around).resolve() == repository.common
    checkouts = (repository.top, repository.main)
    _refuse_temporary_folder_in("the repository", *checkouts, known=known)
    made = None
    try:
        with _signals_held():
            made = tempfile.mkdtemp(prefix="commit-guard-")
            own = os.lstat(made)
        yield Path(made).resolve()
    finally:
        with _signals_held():
            if made:
                _remove(made, own)


def _remove(made: str, own: os.stat_result) -> None:
    """Remove the folder that this very process made. Nothing else is ever deleted.

    *made* is the path as ``mkdtemp`` returned it, never one put together otherwise, and
    *own* is what lay there then: whatever has taken its place since stays.
    """
    with contextlib.suppress(FileNotFoundError):
        if os.path.samestat(os.lstat(made), own):
            # A test can leave a folder that may not be written. A link is not followed.
            for top, names, _ in os.walk(made):
                for path in (os.path.join(top, name) for name in names):
                    if not os.path.islink(path):
                        with contextlib.suppress(OSError):
                            os.chmod(path, 0o700)
            shutil.rmtree(made, ignore_errors=True)
    if os.path.lexists(made):
        _say(f"commit guard: left in place: {made}")


@contextlib.contextmanager
def _signals_held() -> Iterator[set[signal.Signals]]:
    """Let INT, TERM and HUP wait, and hand out what was held before."""
    before = signal.pthread_sigmask(signal.SIG_BLOCK, _STOPPING)
    try:
        yield before
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, before)


def _stop(number: int, _: Any) -> None:
    """End the run on the first signal; a further one does not disturb its clean-up."""
    for each in _STOPPING:
        signal.signal(each, signal.SIG_IGN)
    _say(f"commit guard: stopped by {signal.Signals(number).name}", file=sys.stderr)
    sys.exit(130)


def _run(words: list[str], folder: Path, env: dict[str, str], log: Path) -> int:
    """Run a program, its output in *log*; a stopped guard ends its process group."""
    child = None
    with open(str(log), "wb") as output:
        try:
            with _signals_held() as before:
                child = subprocess.Popen(
                    words,
                    cwd=str(folder),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    preexec_fn=lambda: signal.pthread_sigmask(
                        signal.SIG_SETMASK, before
                    ),
                )
            return child.wait()
        finally:
            if child and child.poll() is None:
                for number in (signal.SIGTERM, signal.SIGKILL):
                    with contextlib.suppress(ProcessLookupError, PermissionError):
                        os.killpg(child.pid, number)
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        child.wait(timeout=5)


def _last_lines(log: Path) -> str:
    text = log.read_text(encoding="utf-8", errors="replace")
    return "\n".join(text.splitlines()[-_LAST_LINES:])


def _clone(source: Path, commit: str, to: Path, log: Path) -> None:
    """Check a commit out in a throwaway clone that shares the source's objects.

    git keeps no note of the clone in the source. The clone has no git hook, no remote
    and none of the source's own settings.
    """
    clone = ["git", "clone", "--quiet", "--shared", "--no-checkout", "--origin=origin"]
    # Named outright, so that git never looks for a repository around the clone.
    inside = ["git", f"--git-dir={to / '.git'}", f"--work-tree={to}"]
    for words in (
        [*clone, "--template=", "-c", "core.hooksPath=/dev/null", str(source), str(to)],
        [*inside, "remote", "remove", "origin"],
        [*inside, "checkout", "--quiet", "--detach", commit],
    ):
        if _run(words, to.parent, _without_git_variables(), log) != 0:
            said = _last_lines(log)
            raise Refusal(f"commit guard: {shlex.join(words)} failed:\n{said}")


# ------------------------------------------------------------------ the checks


class _Content:
    """One content in its own clone, and the checks that run on it."""

    def __init__(
        self,
        repository: _Repository,
        engine: _Engine | None,
        commit: str,
        folder: Path,
        name: str,
    ) -> None:
        """Check a commit out in the run's folder, under a name used once in the run."""
        self._kept = repository.state / "last-failure.txt"
        self._settings = settings = _settings_of(commit, repository.top)
        self._log, self._report = folder / f"{name}.txt", folder / f"{name}.xml"
        # Only the checkouts lie in the first, whatever the settings call theirs.
        place, temporary = folder / name, folder / f"{name}-temporary"
        place.mkdir()
        temporary.mkdir()
        self._checkout = tested = place / settings["checkout"]
        _clone(repository.common, commit, self._checkout, self._log)
        if engine:
            tested = place / "ivy-lsp"
            _clone(engine.path, engine.commit, tested, self._log)
        self._places = {"{checkout}": str(self._checkout), "{engine}": str(tested)}
        for key, environment in settings["environments"].items():
            python = repository.main / environment["folder"] / "bin" / "python"
            self._places[f"{{{key}}}"] = str(python)
        passed_on = {key: os.environ.get(key) for key in settings["pass"]}
        self._env = {key: text for key, text in passed_on.items() if text is not None}
        for key, text in settings["variables"].items():
            self._env[key] = self._filled(text)
        # What the tests leave in their temporary folder goes with the run's.
        self._env["TMPDIR"] = str(temporary)
        # A child that a test starts elsewhere must import the code under test too.
        code = "import importlib.util as u; print(u.find_spec('ivy_lsp').origin)"
        python = self._filled(settings["pytest"]["python"])
        status = _run([python, "-c", code], temporary, self._env, self._log)
        found = _last_lines(self._log)
        if status or tested not in Path(found).resolve().parents:
            raise Refusal(
                "commit guard: the tests would import ivy_lsp from\n"
                f"  {found}\nand not from the content under test, {tested}."
            )

    def _filled(self, text: str) -> str:
        """Fill in the folders and the Python programs a setting names."""
        for name, path in self._places.items():
            text = text.replace(name, path)
        return text

    def check(self, changed: list[str]) -> None:
        """Run the format checks, the rule tests and the changed test files."""
        failed = []
        for step in self._settings["format"]:
            words = [self._filled(word) for word in step["command"]]
            files = [name for name in changed if _is_under(name, step["files"])]
            if files and _run(words + files, self._checkout, self._env, self._log):
                failed.append(f"{step['name']} failed:\n{_last_lines(self._log)}")
        if failed:
            raise Refusal("\n".join(failed))
        folder = self._settings["pytest"]["folder"]
        tests = [
            os.path.relpath(name, folder)
            for name in changed
            if _is_under(name, [os.path.normpath(os.path.join(folder, "tests"))])
            and os.path.basename(name).startswith("test_")
        ]
        rules = self._settings["rule_tests"]
        rules = [each for each in rules if each.partition("::")[0] not in tests]
        self._run_pytest("the rule tests and the changed test files", rules + tests)

    def full_suite(self) -> dict[str, int]:
        """Run the whole suite and return the counts of its report."""
        return self._run_pytest("the full tests", self._settings["suite"])

    def _run_pytest(self, name: str, selection: list[str]) -> dict[str, int]:
        """Run pytest and return its report's counts; keep what a refused run said."""
        settings = self._settings["pytest"]
        words = [self._filled(settings["python"]), "-m", "pytest", *selection]
        words += [*settings["arguments"], f"--junitxml={self._report}"]
        folder = self._checkout / settings["folder"]
        if _run(words, folder, self._env, self._log) == 0:
            # A test file can end pytest with this status before its tests ran.
            try:
                return _outcome(self._report, f"the report of {name}")
            except Refusal as why:
                said = str(why)
        else:
            text = self._log.read_text(encoding="utf-8", errors="replace")
            lines = text.splitlines()
            failing = [line for line in lines if line.startswith(("FAILED ", "ERROR "))]
            said = f"{name} failed:\n" + "\n".join(failing or lines[-_LAST_LINES:])
        _write_whole(self._kept, self._log.read_bytes())
        raise Refusal(f"{said}\nThe whole output is in {self._kept}")


def _is_under(name: str, folders: list[str]) -> bool:
    inside = any(folder == "." or name.startswith(f"{folder}/") for folder in folders)
    return inside and name.endswith(".py")


def _outcome(report: Path, called: str) -> dict[str, int]:
    """Count the tests of a passed run's JUnit report; any other report is refused.

    The refusal names the report as *called*: a run's own is gone when it is read.
    """
    counts = {"tests": 0, "skipped": 0, "failed": 0}
    try:
        read = ElementTree.parse(str(report))
    except (OSError, ElementTree.ParseError, LookupError, ValueError) as why:
        # The last two are for an encoding that the parser does not know.
        raise Refusal(f"{called} is no JUnit report: {why}.") from None
    for case in read.iter("testcase"):
        kinds = {part.tag for part in case}
        counts["tests"] += 1
        counts["skipped"] += "skipped" in kinds
        counts["failed"] += bool(kinds & {"failure", "error"})
    if counts["failed"] or not counts["tests"]:
        raise Refusal(
            f"{called} is not a passed run: {counts['tests']} tests, "
            f"{counts['failed']} failed."
        )
    return counts


def _settings_of(commit: str, at: Path) -> dict[str, Any]:
    """Return the settings a commit holds; a path that leads out of it is refused."""
    text = _git_or_none("show", f"{commit}:{_CONFIG}", at=at)
    if text is None:
        raise Refusal(f"commit guard: {commit[:12]} holds no {_CONFIG}.")
    settings = json.loads(text)
    name = settings["checkout"]
    if name in ("", ".", "..") or os.path.basename(name) != name:
        raise Refusal(f'commit guard: {_CONFIG}: "{name}" is no name for a checkout.')
    tests = [*settings["suite"], *settings["rule_tests"]]
    for path in (settings["pytest"]["folder"], *tests):
        file = path.partition("::")[0]
        if file[:1] in ("", "/", "-") or ".." in file.split("/"):
            raise Refusal(f'commit guard: {_CONFIG}: "{path}" is not in the checkout.')
    return settings


def _say_what_is_missing(settings: dict[str, Any], folder: Path) -> None:
    """Print one line for each thing that the tests need and the caller lacks.

    A test that fails for want of it does not name the cause. The run goes on: the
    tests decide.
    """
    env = {key: os.environ[key] for key in settings["pass"] if key in os.environ}
    for need in settings.get("needs", []):
        done = subprocess.run(
            ["/bin/sh", "-c", need["try"]],
            cwd=str(folder),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if done.returncode != 0:
            _say(f"commit guard: note: {need['otherwise']}")


def _refuse_other_environments(
    repository: _Repository, settings: dict[str, Any], commit: str
) -> None:
    """Refuse when an environment is missing or differs from the pins of a commit."""
    declared = _git("show", f"{commit}:pyproject.toml", at=repository.top)
    # The settings' command that installs reads this file, not the one under test. It is
    # decoded as git's output is.
    file = repository.main / "pyproject.toml"
    read = file.read_text(errors="replace").strip("\n") if file.is_file() else ""
    for environment in settings["environments"].values():
        folder = repository.main / environment["folder"]
        python = folder / "bin" / "python"
        if os.path.lexists(str(folder)) and not python.is_file():
            # The command that creates an environment could empty this folder.
            raise Refusal(
                f"commit guard: the environment {folder} has no working bin/python.\n"
                "Move that folder away and run the test command once more: it then\n"
                "says how to build a new one."
            )
        wrong, build = "is missing", [environment["create"], environment["install"]]
        if python.is_file():
            done = subprocess.run(
                [str(python), "-I", "-c", _COMPARE_WITH_PINS, *environment["pins"]],
                env={"PATH": os.environ.get("PATH", "")},
                input=json.dumps([declared, read]),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                errors="replace",
            )
            # Creating it again would empty an environment that servers may run from.
            del build[0]
            said, answers = done.stdout.strip(), None
            with contextlib.suppress(json.JSONDecodeError):
                answers = json.loads(said) if done.returncode == 0 else None
            wrong = "differs from pyproject.toml"
            if not isinstance(answers, list):
                # A faulty .pth file, for one, makes Python write beside the answer.
                wrong = "could not be compared with pyproject.toml"
                nothing = f"its Python wrote nothing (exit status {done.returncode})"
                said = said or nothing
            else:
                differs = [each for each in answers if each[1]]
                if not differs:
                    continue
                said = "\n".join(f"{each[0]} is wanted, {each[1]}" for each in differs)
                if not any(leave for _, _, leave in differs):
                    build = []
                # All of them, also those that are met: the settings' command can undo
                # one, and the installer must see which do not go together.
                named = [text for text, _, leave in answers if not leave]
                if named:
                    into = f"{environment['folder']}/bin/python"
                    words = ["uv", "pip", "install", "--python", into]
                    build.append(shlex.join(words + list(dict.fromkeys(named))))
            wrong = f"{wrong}:\n{said}"
        same = environment["install"] not in build or read == declared
        raise Refusal(
            f"commit guard: the environment {folder} {wrong}\n"
            "Run this once (it downloads packages):"
            + "".join(f"\n  {_there(repository.main)}{each}" for each in build)
            + ("" if same else _OTHER_PINS.format(repository.main))
        )


# ---------------------------------------------------------------- the commands


def _tree_under_test(paths: list[str], folder: Path) -> str:
    """Return the staged tree, or what ``git commit -- <paths>`` would commit.

    Everything happens in an index of the run's own: ``git write-tree`` locks the index
    it reads and writes it anew.
    """
    own = folder / "index"
    env = dict(os.environ, GIT_INDEX_FILE=str(own))
    if paths:
        named = ("ls-files", "--with-tree=HEAD", "--error-unmatch", "-z", "--", *paths)
        known = _git(*named) + "\0"
        _git("read-tree", "HEAD", env=env)
        update = ("update-index", "--add", "--remove", "--replace", "-z", "--stdin")
        _git(*update, env=env, given=known)
    else:
        words = ("rev-parse", "--path-format=absolute", "--git-path", "index")
        with contextlib.suppress(FileNotFoundError):  # nothing was ever staged
            shutil.copyfile(_git(*words), str(own))
    return _git("write-tree", env=env)


def _content_commit(repository: _Repository, tree: str) -> str:
    """Return a loose commit of a tree on HEAD; no branch names it."""
    env = _without_git_variables()
    for role in ("AUTHOR", "COMMITTER"):
        env[f"GIT_{role}_NAME"] = "commit guard"
        env[f"GIT_{role}_EMAIL"] = "commit-guard@localhost"
    words = ("commit-tree", tree, "-p", "HEAD", "-m", "content under test")
    return _git(*words, at=repository.top, env=env)


def _run_group(named: str | None, engine_path: str | None, paths: list[str]) -> None:
    """Check every commit up to a target, then run the full tests once on it.

    The target is the commit that is *named*, or else HEAD plus the *paths* as they are
    on disk, or else what is staged.
    """
    repository = _Repository()
    with _folder_of_this_run(repository) as folder:
        base = repository.base()
        if named:
            before = base
            target = _git("rev-parse", "--verify", f"{named}^{{commit}}")
            commits = _new_commits(base, target)
        else:
            before = _git("rev-parse", "HEAD")
            tree = _tree_under_test(paths, folder)
            if tree == _tree("HEAD"):
                raise Refusal(
                    "commit guard: nothing to test: that content is HEAD's. Name a "
                    "commit,\nstage something, or name changed paths after --."
                )
            target = _content_commit(repository, tree)
            commits = [target]
        settings = _settings_of(target, repository.top)
        engine = repository.engine(settings.get("engine"), engine_path)
        if engine:
            _refuse_temporary_folder_in("the engine's checkout", engine.path)
        _refuse_other_environments(repository, settings, target)
        _say_what_is_missing(settings, folder)
        forward = True
        if named and base and _git_or_none("merge-base", target, base) != base:
            forward = False
            _say(
                f"commit guard: note: {named} does not contain the branch's tip "
                f"{base[:12]},\nso a fast-forward to it will be refused by git."
            )
        _check_each(repository, engine, commits, folder)
        receipt = repository.receipt(_tree(target), engine)
        if receipt.is_file():
            _say("commit guard: this content has passed already.")
        else:
            _say(f"commit guard: the full tests on {target[:12]}")
            started = time.monotonic()
            counts = _Content(repository, engine, target, folder, "full").full_suite()
            _write_receipt(receipt, dict(counts, commit=target))
            _say(
                f"commit guard: passed: {counts['tests']} tests, {counts['skipped']} "
                f"skipped, {time.monotonic() - started:.0f} s"
            )
    moved = ""
    if (repository.base() if named else _git("rev-parse", "HEAD")) != before:
        moved = "branch"
    elif engine and _git("rev-parse", "HEAD", at=engine.path) != engine.commit:
        moved = "engine"
    if moved:
        again = "Rebase the commits and run" if named and moved == "branch" else "Run"
        raise Refusal(
            f"commit guard: the {moved} moved while the tests ran, so what they\n"
            f"tested is not what would go in now. {again} the test command once more."
        )
    now = f"Now: {_there(Path.cwd())}{_private_index(repository)}"
    if paths:
        _say(now + shlex.join(["git", "commit", "--", *paths]))
    elif not named:
        _say(now + (_in_progress() or "git commit"))
    elif commits:
        _say("Now: finish as the refusal said.")
        if forward and repository.has_branch_out():
            finish = f"git merge --ff-only {target[:12]}"
            _say(f"If nothing was refused yet:\n  {_there(repository.top)}{finish}")


def _check_each(
    repository: _Repository, engine: _Engine | None, commits: list[str], folder: Path
) -> None:
    """Check the commits that have no receipt yet, and write each one's at once."""
    top = repository.top
    for number, (commit, trees) in enumerate(zip(commits, _trees_of(commits)), 1):
        before, tree = trees
        subject = _git("log", "-1", "--format=%h %s", commit, at=top)
        place = f"commit guard: {number} of {len(commits)}: {subject[:60]}"
        if repository.is_checked(before, tree, engine):
            _say(f"{place}: checked already")
            continue
        words = ("diff-tree", "-r", "--name-only", "--no-renames", "--diff-filter=d")
        started = time.monotonic()
        try:
            content = _Content(repository, engine, commit, folder, str(number))
            content.check(_names(*words, before, tree, at=top))
        except Refusal as why:
            raise Refusal(f"{place}: refused\n{why}") from None
        _write_receipt(repository.receipt(tree, engine, before), {"commit": commit})
        _say(f"{place}: {time.monotonic() - started:.0f} s")


def _receipt_from(report: str, engine_path: str | None) -> None:
    """Write the receipt of the branch's present tip from a passed run's report."""
    repository = _Repository()
    counts = _outcome(Path(report), f"commit guard: {report}")
    tip = _git("rev-parse", "--verify", repository.base() or "HEAD")
    engine = repository.engine(_beside_settings().get("engine"), engine_path)
    receipt = repository.receipt(_tree(tip), engine)
    _write_receipt(receipt, dict(counts, commit=tip))
    _say(f"commit guard: receipt written for {tip[:12]}: {receipt}")


def main(words: list[str]) -> int:
    """Run one command of the guard.

    Args:
        words: The command line without the program's name.

    Returns:
        The exit status: 0 when the answer is yes.
    """
    parser = argparse.ArgumentParser(
        usage="commit_guard.py group [<commit>] [--engine <path>] [-- <paths>]\n"
        "       commit_guard.py receipt <JUnit report> [--engine <path>]",
        epilog="pre-commit and reference-transaction are for the git hooks.",
    )
    names = ("group", "receipt", "pre-commit", "reference-transaction")
    parser.add_argument("command", choices=names)
    parser.add_argument("what", nargs="?")
    parser.add_argument("--engine", help="the engine checkout to test against")
    cut = words.index("--") if "--" in words else len(words)
    options, paths = parser.parse_args(words[:cut]), words[cut + 1 :]
    command, what = options.command, options.what
    if cut < len(words) and (command != "group" or what or not paths):
        parser.error('"-- <paths>" goes with group alone, without a commit')
    if not what and command in ("receipt", "reference-transaction"):
        parser.error(f"{command} needs one more word")
    for each in _STOPPING:
        # A signal that the caller chose to ignore (nohup) stays ignored.
        if signal.getsignal(each) != signal.SIG_IGN:
            signal.signal(each, _stop)
    try:
        if command == "group":
            _run_group(what, options.engine, paths)
        elif command == "receipt":
            _receipt_from(what, options.engine)
        elif command == "pre-commit":
            _before_commit()
        else:
            _before_branch_moves(what)
    except Refusal as why:
        _say(why, file=sys.stderr)
        return 1
    except (ValueError, LookupError, TypeError, AttributeError) as why:
        # The settings are used as they are read; one that is wrong ends up here.
        what = f"ended by {type(why).__name__}: {why}"
        _say(f"commit guard: {what}. Is {_CONFIG} right?", file=sys.stderr)
        return 1
    except OSError as why:
        _say(f"commit guard: ended by {type(why).__name__}: {why}.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
