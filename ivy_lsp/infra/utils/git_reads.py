"""Reading from git what a record names, when others may have written the record.

A record comes with the repository that holds it, and so does every folder that git is
started in. What a record says reaches git as a value alone, never as an option:

- A commit is a commit's id in hexadecimal digits, or it is refused.
- ``--end-of-options`` stands before a revision. git knows it since version 2.24.

Two ways are closed by which a folder could name a command for git to run:

- A bare repository inside a folder is not used, as its configuration could name
  commands. git knows a setting for that since version 2.38
  (``safe.bareRepository``); :func:`git` looks itself for an older one.
- No file-system monitor is started.

A git that starts a hook or an editor names its repository in variables such as
``GIT_DIR``. None of them is handed on: git would answer for that repository.

An ordinary repository's own ``.git`` folder is trusted as git trusts it: a clean
filter that its configuration names runs when git looks for changed files. ``git
clone`` brings no such configuration along, but a workspace that arrives with its
``.git`` folder, as in an archive, does.
"""

from __future__ import annotations

import os
import re
import subprocess

GIT_TIMEOUT_S = 2.0
#: For the list of a whole repository's links: no answer refuses a link of the user's.
_LINKS_TIMEOUT_S = 10.0

#: What :func:`not_the_users_link` answers when git lists the link.
HELD_BY_THE_REPOSITORY = "a link that the repository holds"

_COMMIT_ID = re.compile(r"[0-9A-Fa-f]{4,64}")
NO_COMMANDS = ("-c", "safe.bareRepository=explicit", "-c", "core.fsmonitor=false")

#: The ``GIT_*`` variables that name no repository, index or work tree: the user's own
#: settings, and how far up git looks. The plugin's hooks keep the same ones.
_KEPT_VARIABLES = re.compile(
    r"GIT_CEILING_DIRECTORIES|GIT_DISCOVERY_ACROSS_FILESYSTEM"
    r"|GIT_CONFIG_(GLOBAL|SYSTEM|NOSYSTEM|PARAMETERS|COUNT|KEY_\d+|VALUE_\d+)"
)


class GitFailed(subprocess.SubprocessError):
    """Git ran and did not answer; the text is its own first line."""


def git(cwd: str, *args: str, timeout: float = GIT_TIMEOUT_S) -> bytes:
    """Run git in a folder that may have come from someone else.

    Args:
        cwd: The folder to run it in.
        *args: The command and its arguments. A value that a record holds goes behind
            ``--end-of-options`` or ``--``.
        timeout: Seconds after which git is ended.

    Returns:
        What git wrote to its output.

    Raises:
        GitFailed: Git gave an error or took too long, or it would use a bare
            repository.
        OSError: Git could not be started.
    """
    bare = bare_repository_around(cwd)
    if bare is not None:
        raise GitFailed(
            f"git {args[0]}: {bare} is a bare repository, which is not used"
        )
    try:
        done = subprocess.run(
            ["git", *NO_COMMANDS, *args],
            cwd=cwd,
            env=_environment(),
            capture_output=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise GitFailed(f"git {args[0]}: no answer in {timeout:g} seconds") from None
    if done.returncode:
        said = done.stderr.decode("utf-8", "replace").strip()
        first = said.splitlines()[0] if said else f"exit code {done.returncode}"
        raise GitFailed(f"git {args[0]}: {first}")
    return done.stdout


def _environment() -> dict[str, str]:
    """This process's environment, for a git that only reads the folder it runs in."""
    kept = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("GIT_") or _KEPT_VARIABLES.fullmatch(name)
    }
    # ``git status`` would write the index too, and its lock refuses a user's command.
    return kept | {"GIT_OPTIONAL_LOCKS": "0"}


def bare_repository_around(folder: str) -> str | None:
    """The bare repository that git would find from *folder*, as it goes up."""
    folder = os.path.realpath(folder)
    while not os.path.lexists(os.path.join(folder, ".git")):
        held = {
            name
            for name in ("HEAD", "objects", "refs", "commondir")
            if os.path.lexists(os.path.join(folder, name))
        }
        if held >= {"HEAD", "objects", "refs"} or held >= {"HEAD", "commondir"}:
            return folder
        above = os.path.dirname(folder)
        if above == folder:
            return None
        folder = above
    return None


def git_text(cwd: str, *args: str, timeout: float = GIT_TIMEOUT_S) -> str:
    """Run :func:`git` and return its output as text, without the outer white space.

    Args:
        cwd: As :func:`git` takes it.
        *args: As :func:`git` takes them.
        timeout: As :func:`git` takes it.

    Returns:
        The output.
    """
    return git(cwd, *args, timeout=timeout).decode("utf-8", "replace").strip()


def repository_of(path: str) -> str:
    """Find the working tree that holds a path, which need not exist any more.

    Args:
        path: The path.

    Returns:
        The top folder of the working tree.

    Raises:
        GitFailed: As :func:`git` raises it, as when no repository holds the path.
        OSError: As :func:`git` raises it.
    """
    folder = os.path.dirname(path)
    while folder and not os.path.isdir(folder):
        folder = os.path.dirname(folder)
    return git_text(folder or ".", "rev-parse", "--show-toplevel")


def commit_fault(commit: object) -> str | None:
    """Say why a value is not the id of a commit.

    Args:
        commit: What a record gives as its commit.

    Returns:
        The reason, or None when git may be asked for it.
    """
    if isinstance(commit, str) and _COMMIT_ID.fullmatch(commit):
        return None
    return f"{commit!r} is not a commit id (4 to 64 hexadecimal digits)"


def file_at_commit(repository: str, commit: str, path: str) -> bytes:
    """Read a file as a commit holds it.

    Args:
        repository: The top folder of the working tree.
        commit: The commit's id.
        path: The file's path from *repository*.

    Returns:
        The file's bytes.

    Raises:
        ValueError: *commit* is no commit id.
        GitFailed: As :func:`git` raises it, as when the commit does not hold the file.
        OSError: As :func:`git` raises it.
    """
    fault = commit_fault(commit)
    if fault is not None:
        raise ValueError(fault)
    return git(repository, "show", "--end-of-options", f"{commit}:{path}")


def tracked_beside(folder: str, path: str) -> bool:
    """Say whether the repository that holds a folder tracks a file.

    Args:
        folder: The folder.
        path: The file's real path, in the folder or not. It need not exist.

    Returns:
        True when git lists the file. False too when git does not answer.
    """
    try:
        top = os.path.realpath(git_text(folder, "rev-parse", "--show-toplevel"))
        inside = os.path.relpath(path, top)
        if inside.split(os.sep, 1)[0] == os.pardir:
            return False
        return bool(git(top, "--literal-pathspecs", "ls-files", "-z", "--", inside))
    except (OSError, subprocess.SubprocessError):
        return False


def not_the_users_link(link: str) -> str | None:
    """Say why a symbolic link does not count as one that the user made.

    The links are compared as entries of the file system, not by name: a file system
    can find one link under several names, by the case of a letter or by how an accent
    is written, and git holds one of them.

    Args:
        link: The link's path.

    Returns:
        What the link is instead, a noun phrase: one that the repository holds, or one
        of which git did not say so. None when git does not list it, or no repository
        holds its folder: then the user, or a program of theirs, made it.
    """
    folder = os.path.realpath(os.path.dirname(os.path.abspath(link)))
    try:
        # All of the repository's links: two folders of it can be one on this disk.
        top = git_text(folder, "rev-parse", "--show-toplevel", timeout=_LINKS_TIMEOUT_S)
        listed = git(top, "ls-files", "--stage", "-z", timeout=_LINKS_TIMEOUT_S)
        asked = os.lstat(link)
    except (OSError, subprocess.SubprocessError) as exc:
        if nearest_repository(folder) is None:
            return None
        return f"a link, and git did not say whether the repository holds it ({exc})"
    for entry in listed.split(b"\0"):
        about, _, name = entry.partition(b"\t")
        if not about.startswith(b"120000 "):
            continue
        try:
            held = os.lstat(os.path.join(os.fsencode(top), name))
        except OSError:
            continue  # It is not in the working tree.
        if os.path.samestat(held, asked):
            return HELD_BY_THE_REPOSITORY
    return None


def nearest_repository(folder: str) -> str | None:
    """Name the working tree that a folder lies in, as its ``.git`` shows it.

    Args:
        folder: The folder's real path. It need not exist.

    Returns:
        The tree's top folder; for a submodule that is its own. None without one.
    """
    while not os.path.lexists(os.path.join(folder, ".git")):
        above = os.path.dirname(folder)
        if above == folder:
            return None
        folder = above
    return folder
