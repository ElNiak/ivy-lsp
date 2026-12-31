"""How ``python -m ivy_lsp --mcp`` treats an exception from the MCP server.

A group holding a cancel-scope error, a nested group whose message names the cancel
scope included, starts the server again, up to three starts in all. The third such
group, or a group of other errors at any start, ends the process with status 1 and
one ``[MCP-FATAL]`` line, and so does an error that is in no group. A Language
Server's port held by one start is not held by the next.

Each case runs the entry point in a child process whose ``start_mcp`` is replaced:
it prints one line per call, with the port held then, holds a port of its own, and
raises the case's error for that call, or returns.
Every path the child writes is under the test's ``tmp_path``.
"""

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

import ivy_lsp

pytestmark = pytest.mark.unit

_CHILD_SCRIPT = """
import json
import sys

cfg = json.loads(sys.argv[1])

import ivy_lsp.mcp.startup as startup
from ivy_lsp.mcp.client import get_sidecar_port, set_sidecar_port

CANCEL_SCOPE = "Attempted to exit cancel scope in a different task"
calls = []


def start_mcp(**_kwargs):
    calls.append(1)
    print(f"start_mcp call {len(calls)}, port held: {get_sidecar_port()}", flush=True)
    set_sidecar_port(4000 + len(calls))
    kind = cfg["errors"][min(len(calls), len(cfg["errors"])) - 1]
    if kind == "cancel":
        raise BaseExceptionGroup("serve", [RuntimeError(CANCEL_SCOPE)])
    if kind == "nested":
        inner = BaseExceptionGroup("cancel scope crash", [ValueError("inside")])
        raise BaseExceptionGroup("serve", [inner])
    if kind == "other":
        raise BaseExceptionGroup("serve", [ValueError("not a cancel scope")])
    if kind == "plain":
        raise ValueError("in no group")
    if kind == "runtime":
        raise RuntimeError("in no group")


startup.start_mcp = start_mcp
sys.argv = ["ivy_lsp", "--mcp", "--workspace", cfg["workspace"]]

import ivy_lsp.__main__ as entry

entry.main()
"""


def _run_mcp_mode(
    tmp_path: Path, errors: list[str]
) -> subprocess.CompletedProcess[str]:
    """Run the ``--mcp`` entry point in a child whose ``start_mcp`` raises *errors*.

    Args:
        tmp_path: Directory for every file the child reads or writes.
        errors: The error kind of each call, the last repeated: ``cancel``,
            ``nested``, ``other``, ``plain``, ``runtime``, or ``none`` to return.

    Returns:
        The completed process.
    """
    workspace = tmp_path / "ws"
    workspace.mkdir()
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("COV_CORE_", "COVERAGE_", "CLAUDE", "IVY"))
    }
    package_root = str(Path(ivy_lsp.__path__[0]).resolve().parent)
    env.update(
        {
            "IVY_LSP_LOG_FILE": str(tmp_path / "ivy-lsp.log"),
            "IVY_LSP_RUNTIME_DIR": str(tmp_path / "run"),
            "IVY_OBSERVABILITY_DIR": str(tmp_path / "obs"),
            "IVY_WORKSPACE_ROOT": str(workspace),
            "IVY_SESSION_ID": f"mcp-restart-test-{uuid.uuid4().hex}",
            "TMPDIR": str(tmp_path),
            "PYTHONPATH": os.pathsep.join(
                p for p in (package_root, env.get("PYTHONPATH")) if p
            ),
        }
    )
    cfg = {"workspace": str(workspace), "errors": errors}
    return subprocess.run(
        [sys.executable, "-c", _CHILD_SCRIPT, json.dumps(cfg)],
        cwd=str(tmp_path),
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
    )


def _calls(proc: subprocess.CompletedProcess[str]) -> int:
    return proc.stdout.count("start_mcp call ")


@pytest.mark.parametrize("kind", ["cancel", "nested"])
def test_a_cancel_scope_group_starts_the_server_again(tmp_path: Path, kind: str):
    proc = _run_mcp_mode(tmp_path, [kind, "none"])

    assert proc.returncode == 0, proc.stderr[-2000:]
    assert _calls(proc) == 2
    assert proc.stderr.count("[MCP-RESTART] Cancel scope crash (attempt 1/3)") == 1
    assert "[MCP-FATAL]" not in proc.stderr


def test_the_third_cancel_scope_group_ends_the_process(tmp_path: Path):
    proc = _run_mcp_mode(tmp_path, ["cancel"])

    assert proc.returncode == 1, proc.stderr[-2000:]
    assert _calls(proc) == 3
    assert proc.stderr.count("[MCP-RESTART] Cancel scope crash") == 2
    assert proc.stderr.count("[MCP-FATAL] Ivy MCP server crashed") == 1


@pytest.mark.parametrize("kind", ["plain", "runtime"])
def test_an_error_in_no_group_ends_the_process_at_once(tmp_path: Path, kind: str):
    proc = _run_mcp_mode(tmp_path, [kind])

    assert proc.returncode == 1, proc.stderr[-2000:]
    assert _calls(proc) == 1
    assert "[MCP-RESTART]" not in proc.stderr
    assert proc.stderr.count("[MCP-FATAL] Ivy MCP server crashed: in no group") == 1


def test_a_group_of_other_errors_ends_the_process_at_once(tmp_path: Path):
    proc = _run_mcp_mode(tmp_path, ["other"])

    assert proc.returncode == 1, proc.stderr[-2000:]
    assert _calls(proc) == 1
    assert "[MCP-RESTART]" not in proc.stderr
    assert proc.stderr.count("[MCP-FATAL] Ivy MCP server crashed") == 1


def test_a_restart_drops_the_held_port(tmp_path: Path):
    proc = _run_mcp_mode(tmp_path, ["cancel", "cancel", "none"])

    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.splitlines() == [
        f"start_mcp call {number}, port held: None" for number in (1, 2, 3)
    ]
