"""The MCP writer and the plugin hook writer must not lose each other's events.

Both append to one ``workflow-journal.yaml`` from separate OS processes with
no shared code. ``flock`` is advisory, so this is the only test that shows the
cross-implementation race is actually closed -- each repo's own concurrency
test proves only that it does not race against itself.

Measured on the plugin side before either took the lock: four writers
appending 50 events each left 52 of 200 entries on disk.

The plugin surface is read via a relative path; if panther-ivy-plugin is not
checked out as a sibling submodule, the test skips with a clear marker.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

IVY_ROOT = Path(__file__).resolve().parent.parent
PLUGIN_HOOKS = (
    IVY_ROOT.parent
    / "panther-ivy-plugin"
    / "plugins"
    / "panther-ivy-plugin"
    / "hooks"
    / "scripts"
)

_PER_WRITER = 40

_LSP_WRITER = """
import sys, types
sys.path.insert(0, {ivy_root!r})
from ivy_lsp.mcp.tools.workflow_state import _handle_append_journal
ctx = types.SimpleNamespace(root={root!r}, active_workspace=None)
for i in range({n}):
    _handle_append_journal(ctx, "bgp", "progress", {{"detail": "lsp%d" % i}})
"""

_HOOK_WRITER = """
import sys
sys.path.insert(0, {hooks!r})
from lib.workflow_state.journal import append_journal_event
for i in range({n}):
    append_journal_event({proto!r}, "progress", {{"detail": "hook%d" % i}}, "refine", "1")
"""


@pytest.mark.skipif(
    not PLUGIN_HOOKS.is_dir(),
    reason="panther-ivy-plugin not checked out as a sibling submodule",
)
def test_mcp_and_hook_writers_do_not_lose_each_others_events(tmp_path):
    proto_dir = tmp_path / "protocol-testing" / "bgp"
    (proto_dir / ".panther-ivy").mkdir(parents=True)

    procs = [
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                _LSP_WRITER.format(
                    ivy_root=str(IVY_ROOT), root=str(tmp_path), n=_PER_WRITER
                ),
            ]
        ),
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                _HOOK_WRITER.format(
                    hooks=str(PLUGIN_HOOKS), proto=str(proto_dir), n=_PER_WRITER
                ),
            ]
        ),
    ]
    for p in procs:
        assert p.wait(timeout=180) == 0, "a writer died; the race test proves nothing"

    journal = proto_dir / ".panther-ivy" / "workflow-journal.yaml"
    entries = yaml.safe_load(journal.read_text())

    assert isinstance(entries, list)
    assert len(entries) == 2 * _PER_WRITER, (
        "an interleaved read-modify-write dropped events; both writers must "
        "take the same advisory lock on <journal>.lock"
    )
    details = {e["payload"]["detail"] for e in entries}
    assert len(details) == 2 * _PER_WRITER, "duplicate or overwritten entries"
    assert sum(d.startswith("lsp") for d in details) == _PER_WRITER
    assert sum(d.startswith("hook") for d in details) == _PER_WRITER


@pytest.mark.skipif(
    not PLUGIN_HOOKS.is_dir(),
    reason="panther-ivy-plugin not checked out as a sibling submodule",
)
def test_both_implementations_derive_the_same_lock_path(tmp_path):
    """An advisory lock on two different paths protects nothing.

    Pins the agreement directly rather than inferring it from the race test,
    which would go green if both writers merely happened not to collide.
    """
    sys.path.insert(0, str(PLUGIN_HOOKS))
    from lib.workflow_state.locking import journal_lock as hook_lock  # noqa: F401

    from ivy_lsp.mcp.tools.journal_locking import journal_lock as lsp_lock  # noqa: F401

    journal = tmp_path / ".panther-ivy" / "workflow-journal.yaml"
    journal.parent.mkdir(parents=True)

    with lsp_lock(str(journal)):
        pass
    lsp_created = {p.name for p in journal.parent.iterdir()}

    for p in journal.parent.iterdir():
        p.unlink()
    with hook_lock(journal):
        pass
    hook_created = {p.name for p in journal.parent.iterdir()}

    assert lsp_created == hook_created == {"workflow-journal.yaml.lock"}
