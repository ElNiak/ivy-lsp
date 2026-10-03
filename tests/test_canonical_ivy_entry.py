"""Canonical Ivy entry: ticket 12 of the engine-landing map.

Pins the two rulings that make the engine read one Ivy by construction: map
#9's ruling 25 (the engine refuses the other Ivy install) and the
engine-landing ticket 47 rulings (one implicit stdlib lookup; the three MCP
runners share one ``sys.executable`` entry command).

  * ruling 16: the files this landing touches hold no silent broad handler;
  * the entry command behaves like the PATH's console script;
  * the compile worker reaches ``sys.executable`` through the spawn context,
    so it needs no change (a change to that is a spawn-boundary change).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))

from _silent_handlers import find_silent_broad_handlers  # noqa: E402

from ivy_lsp.core import verification  # noqa: E402

pytestmark = pytest.mark.unit

_PKG = IVY_ROOT / "ivy_lsp"


@pytest.mark.parametrize(
    "relpath",
    [
        ("core", "verification.py"),
        ("core", "indexer", "include_resolver.py"),
        ("core", "parsing", "parser_session.py"),
        ("core", "environment.py"),
        ("infra", "utils", "async_subprocess.py"),
        ("mcp", "context.py"),
    ],
    ids=[
        "verification.py",
        "include_resolver.py",
        "parser_session.py",
        "environment.py",
        "async_subprocess.py",
        "mcp/context.py",
    ],
)
def test_file_has_no_silent_broad_handlers(relpath):
    assert find_silent_broad_handlers(str(_PKG.joinpath(*relpath))) == []


def test_tool_context_defaults_to_no_known_stdlib_modules():
    """A bare ToolContext knows no stdlib modules; production passes the discovered set."""
    from ivy_lsp.mcp.context import ToolContext

    ctx = ToolContext(root="/tmp", executor=None)
    assert ctx.stdlib_modules == frozenset()


_SMOKE_MODEL = """\
#lang ivy1.7

include collections
include order

type id
instance idx : unbounded_sequence

relation seen(X:id)

after init {
    seen(X) := false;
}

export action mark(x:id) = {
    seen(x) := true;
}

invariant seen(X) -> seen(X)
"""


def _ivy_check_beside_interpreter() -> bool:
    found = shutil.which("ivy_check")
    return (
        found is not None
        and Path(found).resolve().parent == Path(sys.executable).parent.resolve()
    )


@pytest.mark.skipif(
    not _ivy_check_beside_interpreter(),
    reason="the PATH's ivy_check is not beside sys.executable (e.g. a pyenv shim): "
    "a different install, and divergence between installs is ticket 19's",
)
def test_entry_command_matches_the_console_script(tmp_path):
    """`sys.executable -c` entry and the PATH's ivy_check give the same result."""
    (tmp_path / "model.ivy").write_text(_SMOKE_MODEL)
    # The venv's pytest-cov .pth starts coverage in any child that inherits
    # COV_CORE_* / COVERAGE_*; the suite's coverage combine then raises
    # INTERNALERROR. Both runs get an env without those keys.
    env = {
        k: v
        for k, v in os.environ.items()
        # A plugin option inherited from a live session would steer the
        # child engine (Statusline Repair ticket 24).
        if not k.startswith(("COV_CORE_", "COVERAGE_", "CLAUDE_PLUGIN_OPTION_"))
    }

    def run(cmd):
        return subprocess.run(
            cmd,
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )

    script = run([shutil.which("ivy_check"), "model.ivy"])
    assert script.returncode == 0, script.stdout + script.stderr

    entry = run(verification._ivy_entry_command("ivy_check", "main") + ["model.ivy"])
    assert entry.returncode == script.returncode
    assert entry.stdout + entry.stderr == script.stdout + script.stderr


def test_compile_worker_reaches_sys_executable_by_the_spawn_context():
    """The compile worker needs no entry change because it is spawned.

    Ticket 47's finding: ``multiprocessing.get_context("spawn")`` starts the
    child under ``sys.executable`` with the parent's ``sys.path``, and nothing
    overrides the executable. A change to either is a spawn-boundary change.
    """
    manager = (_PKG / "core" / "compilation" / "compiler_manager.py").read_text()
    assert 'multiprocessing.get_context("spawn")' in manager

    offenders = [
        str(p.relative_to(_PKG))
        for p in _PKG.rglob("*.py")
        if "set_executable(" in p.read_text()
    ]
    assert offenders == []
