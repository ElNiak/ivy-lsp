"""A small repository with this one's commit guard in it, for the guard's tests.

The scripts under ``.githooks/`` are the shipped ones. The settings are the test's own,
and the Python of both environments is a stand-in that runs no real tool: it writes
down each call and lets a file fail when its text says so.

- ``UGLY`` in a file fails the format step.
- ``FAILS`` in a test file fails the run that selects it.
- ``GARBLED`` in a test file leaves a report that is no XML; the run passes.

A shell script saved as ``during.sh`` beside the stand-in runs while the tests do. With
a file ``stubborn`` there, the tests do not end when they are asked to.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

ENGINE_ROOT = Path(__file__).resolve().parents[2]
GUARD_FOLDER = ENGINE_ROOT / ".githooks"
BRANCH = "live"
RULE_TEST = "tests/test_rule.py"

_STAND_IN = """#!{python}
import json, os, signal, subprocess, sys
from pathlib import Path

words, beside = sys.argv[1:], Path(__file__).resolve().parent
if words[0] != "-m":
    os.execv({python!r}, [{python!r}, *words])
named = [word for word in words[2:] if not word.startswith("-")]
files = []
for name in named:
    path = Path(name)
    files += sorted(path.rglob("test_*.py")) if path.is_dir() else [path]
call = dict(tool=words[1], named=named, folder=os.getcwd(), variables=dict(os.environ))
call["blocked"] = len(signal.pthread_sigmask(signal.SIG_BLOCK, []))
call["files"] = {{str(path): path.read_text() for path in files}}
with open(beside / "calls.jsonl", "a") as calls:
    calls.write(json.dumps(call) + "\\n")
if words[1] != "pytest":
    sys.exit(any("UGLY" in text for text in call["files"].values()))
if (beside / "stubborn").exists():
    signal.signal(signal.SIGTERM, lambda *_: None)
if (beside / "during.sh").exists():
    subprocess.run(["sh", str(beside / "during.sh")], check=True)
bad = [name for name, text in call["files"].items() if "FAILS" in text]
report = [word.partition("=")[2] for word in words if word.startswith("--junitxml=")]
cases = "".join(
    "<testcase name='%s'>%s</testcase>"
    % (name, "<failure/>" if name in bad else "<skipped/>" if "SKIPS" in text else "")
    for name, text in call["files"].items()
)
garbled = any("GARBLED" in text for text in call["files"].values())
Path(report[0]).write_text("<testsuite>" + cases + "</testsuite>" * (not garbled))
for name in bad:
    print("FAILED " + name + "::test_it")
sys.exit(bool(bad))
"""


class GuardedRepository:
    """A repository on the branch ``live`` whose first commit holds the guard."""

    def __init__(self, folder: Path, *, engine: bool = False) -> None:
        """Make the repository, and an engine checkout beside it when asked.

        Args:
            folder: An empty folder to build in.
            engine: Whether the tests run against an engine checkout, as the plugin's
                do.
        """
        self.folder = folder
        self.root = folder / "repository"
        self.temporary = folder / "temporary"
        self.environment = self.root / ".venv-guard"
        self.engine = folder / "ivy-lsp"
        self.temporary.mkdir(parents=True)
        programs = folder / "programs"
        programs.mkdir()
        (programs / "python3").symlink_to(sys.executable)
        kept = {key: text for key, text in os.environ.items() if key[:4] != "GIT_"}
        self.variables = {
            **kept,
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_EDITOR": "true",
            "PATH": f"{programs}{os.pathsep}{os.environ['PATH']}",
            "TMPDIR": str(self.temporary),
        }
        if engine:
            self.make(self.engine, {"ivy_lsp/__init__.py": "FIRST = True\n"})
        self.make(self.root, self._first_files(engine))
        self._make_environment()

    def _first_files(self, engine: bool) -> dict[str, str]:
        settings = {
            "checkout": "repository",
            "environments": {
                "tests": {
                    "folder": ".venv-guard",
                    "pins": ["group:guard"],
                    "create": "create the environment",
                    "install": "install the pins",
                }
            },
            "format": [
                {
                    "name": "the formatter",
                    "files": ["tests"],
                    "command": ["{tests}", "-m", "formatter"],
                }
            ],
            "pytest": {"folder": ".", "python": "{tests}", "arguments": ["-q"]},
            "suite": ["tests"],
            "rule_tests": [RULE_TEST],
            "pass": ["PATH", "HOME"],
            "variables": {"PYTHONPATH": "{engine}", "IVY_LSP_DEV_ROOT": "{engine}"},
        }
        files = {
            ".gitignore": ".venv-guard\n",
            ".githooks/commit_guard.json": json.dumps(settings),
            "pyproject.toml": "[dependency-groups]\nguard = "
            f'["pytest=={metadata.version("pytest")}"]\n',
            RULE_TEST: "",
            "tests/test_kept.py": "",
        }
        if engine:
            settings["engine"] = "../ivy-lsp"
            files[".githooks/commit_guard.json"] = json.dumps(settings)
        else:
            files["ivy_lsp/__init__.py"] = ""
        return files

    def make(self, root: Path, files: dict[str, str]) -> None:
        """Make a repository whose first commit holds the files, by name and text."""
        root.mkdir()
        self.git("init", "-q", "-b", BRANCH, at=root)
        self.git("config", "user.name", "a test", at=root)
        self.git("config", "user.email", "a@test", at=root)
        for name, text in files.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text)
        if root == self.root:
            for script in ("commit_guard.py", "pre-commit", "reference-transaction"):
                shutil.copy(GUARD_FOLDER / script, root / ".githooks" / script)
        self.git("add", "-A", at=root)
        self.git("commit", "-q", "-m", "first", at=root)

    def _make_environment(self) -> None:
        python = self.environment / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.write_text(_STAND_IN.format(python=sys.executable))
        python.chmod(0o755)

    def run(
        self, *words: str, at: Path | None = None, **variables: str
    ) -> subprocess.CompletedProcess[str]:
        """Run a program as a user in the repository would, and return what it did."""
        return subprocess.run(
            words,
            cwd=at or self.root,
            env={**self.variables, **variables},
            capture_output=True,
            text=True,
            timeout=120,
        )

    def git(self, *words: str, at: Path | None = None, **variables: str) -> str:
        """Run git, which must succeed, and return what it printed."""
        done = self.run("git", *words, at=at, **variables)
        assert done.returncode == 0, done.stderr
        return done.stdout.rstrip()

    def guard(
        self, *words: str, at: Path | None = None, **variables: str
    ) -> subprocess.CompletedProcess[str]:
        """Run one command of the guard."""
        script = str(self.root / ".githooks" / "commit_guard.py")
        return self.run(sys.executable, script, *words, at=at, **variables)

    def elsewhere(self) -> Path:
        """Return another repository, with an edited file of a name used here too."""
        other = self.folder / "another repository"
        if not other.exists():
            self.make(other, {"tests/test_new.py": ""})
            (other / "tests/test_new.py").write_text("somebody else's edit")
        return other

    def wait_for(self, file: Path, child: subprocess.Popen) -> str:
        """Return what a run writes to a file, as soon as the file is there.

        Args:
            file: The file, which must come into being with its whole text.
            child: The run. It is told to end when the file does not come.

        Returns:
            The text of the file.

        Raises:
            AssertionError: The run ended without the file, or a minute went by.
        """
        deadline = time.monotonic() + 60
        while True:
            ended = child.poll() is not None
            if file.exists():
                return file.read_text()
            if ended or time.monotonic() > deadline:
                child.terminate()
                raise AssertionError(f"no {file.name} from the run: {child.poll()=}")
            time.sleep(0.02)

    def switch_on(self) -> None:
        """Turn the guard on, as the README says, with the tip's receipt written."""
        report = self.folder / "passed.xml"
        report.write_text("<testsuite><testcase name='a'/></testsuite>")
        written = self.guard("receipt", str(report))
        assert written.returncode == 0, written.stderr
        self.git("config", "commitguard.branch", BRANCH)
        self.git("config", "core.hooksPath", str(self.root / ".githooks"))

    def write(self, **files: str) -> None:
        """Write test files, each named by its stem: ``a="FAILS"`` is test_a.py."""
        for stem, text in files.items():
            (self.root / "tests" / f"test_{stem}.py").write_text(text)

    def commit_on(self, branch: str, **files: str) -> str:
        """Commit test files on another branch and return the commit; ``live`` stays."""
        self.git("switch", "-q", "-C", branch)
        self.write(**files)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", " ".join(files))
        made = self.git("rev-parse", "HEAD")
        self.git("switch", "-q", BRANCH)
        return made

    def add_commit(self, branch: str, **files: str) -> str:
        """Commit test files on top of another branch and return the commit."""
        self.git("switch", "-q", branch)
        self.write(**files)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", " ".join(files))
        made = self.git("rev-parse", "HEAD")
        self.git("switch", "-q", BRANCH)
        return made

    def tip(self) -> str:
        """Return the guarded branch's commit."""
        return self.git("rev-parse", f"refs/heads/{BRANCH}")

    def calls(self, tool: str = "pytest") -> list[dict]:
        """Return what the stand-in was asked to run, oldest first."""
        kept = self.environment / "bin" / "calls.jsonl"
        lines = kept.read_text().splitlines() if kept.exists() else []
        return [call for call in map(json.loads, lines) if call["tool"] == tool]

    def during_the_tests(self, script: str) -> None:
        """Have a shell script run while the stand-in runs the tests."""
        (self.environment / "bin" / "during.sh").write_text(script)

    def let_the_tests_be_stubborn(self) -> None:
        """Have the stand-in go on when it is told to end (TERM)."""
        (self.environment / "bin" / "stubborn").touch()

    def left_behind(self) -> list[str]:
        """Name what is in the temporary folder."""
        return sorted(path.name for path in self.temporary.iterdir())

    def own_state(self, at: Path | None = None) -> tuple[str, bytes, bytes]:
        """Return what no run may change: the worktrees, the index and the settings."""
        git = (at or self.root) / ".git"
        listed = self.git("worktree", "list", "--porcelain", at=at)
        return listed, (git / "index").read_bytes(), (git / "config").read_bytes()
