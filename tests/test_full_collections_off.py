"""A Language Server never starts a full garbage collection; the ``--mcp`` server may.

A full collection walks the whole heap with the GIL held, so on a large workspace
it stops every thread for tens of seconds (engine-landing ticket 369). The
Language Server branch of ``main()`` first raises the third collection threshold
to the largest value CPython accepts, so the count that starts a full collection
is never reached; the two younger thresholds are kept. The ``--mcp`` server keeps
CPython's defaults (369's ruling 3).

The seam is tested in-process, under a fixture that puts the thresholds back. The
two branches are tested through the real ``main()`` in a child process (the
pattern of ``test_mcp_mode_restarts``): the child replaces the Language Server
class, or ``start_mcp``, with a stand-in that prints ``gc.get_threshold()`` and
the values the child read before ``main()``. No test asserts a time.
"""

import gc
import json
import logging
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

import ivy_lsp

pytestmark = pytest.mark.unit

_REPORT = "THRESHOLDS "

_CHILD_SCRIPT = """
import gc
import json
import os
import sys

cfg = json.loads(sys.argv[1])
before = list(gc.get_threshold())


def _report(where):
    at = list(gc.get_threshold())
    print("THRESHOLDS " + json.dumps({"where": where, "before": before, "at": at}))
    sys.stdout.flush()


if cfg["mode"] == "lsp":
    import ivy_lsp.lsp.server as server_module

    class _ServerStandIn:
        def __init__(self, *_args, **_kwargs):
            _report("Language Server built")
            os._exit(0)

    server_module.IvyLanguageServer = _ServerStandIn
    sys.argv = ["ivy_lsp", "--lsp-only"]
else:
    import ivy_lsp.mcp.startup as startup

    def _start_mcp(**_kwargs):
        _report("start_mcp")

    startup.start_mcp = _start_mcp
    sys.argv = ["ivy_lsp", "--mcp", "--workspace", cfg["workspace"]]

import ivy_lsp.__main__ as entry

entry.main()
"""


@pytest.fixture
def restored_thresholds():
    """Put CPython's thresholds back after the test, whatever it set."""
    saved = gc.get_threshold()
    yield saved
    gc.set_threshold(*saved)


def _run_entry_point(tmp_path: Path, mode: str) -> dict:
    """Run the real ``main()`` in a child and return the thresholds it reported.

    Args:
        tmp_path: Directory for every file the child reads or writes.
        mode: ``"lsp"`` for the Language Server branch, ``"mcp"`` for ``--mcp``.

    Returns:
        The child's one report: ``where``, ``before`` (read before ``main()``)
        and ``at`` (read when the branch built the server or started MCP).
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
            "IVY_SESSION_ID": f"full-collections-test-{uuid.uuid4().hex}",
            "TMPDIR": str(tmp_path),
            "PYTHONPATH": os.pathsep.join(
                p for p in (package_root, env.get("PYTHONPATH")) if p
            ),
        }
    )
    cfg = {"mode": mode, "workspace": str(workspace)}
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD_SCRIPT, json.dumps(cfg)],
        cwd=str(tmp_path),
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    reports = [
        json.loads(line[len(_REPORT) :])
        for line in proc.stdout.splitlines()
        if line.startswith(_REPORT)
    ]
    assert len(reports) == 1, proc.stdout[-2000:] + proc.stderr[-2000:]
    return reports[0]


def test_the_seam_raises_only_the_third_threshold_to_the_largest_accepted(
    restored_thresholds, caplog
):
    from ivy_lsp.__main__ import stop_full_collections

    young, middle, old = restored_thresholds
    with caplog.at_level(logging.INFO, logger="ivy_lsp"):
        returned = stop_full_collections(logging.getLogger("ivy_lsp"))

    after = gc.get_threshold()
    assert after[:2] == (young, middle)
    assert after[2] > old
    assert returned == after
    with pytest.raises(OverflowError):
        gc.set_threshold(young, middle, after[2] + 1)
    lines = [
        r.getMessage()
        for r in caplog.records
        if r.name == "ivy_lsp" and r.levelno == logging.INFO
    ]
    assert lines == [
        "[GC] Automatic full collections off for this Language Server: "
        f"thresholds ({young}, {middle}, {after[2]})"
    ]


def test_the_language_server_is_built_with_the_third_threshold_raised(tmp_path):
    report = _run_entry_point(tmp_path, "lsp")

    assert report["where"] == "Language Server built"
    assert report["at"][:2] == report["before"][:2]
    assert report["at"][2] > report["before"][2]


def test_the_mcp_server_keeps_cpythons_thresholds(tmp_path):
    report = _run_entry_point(tmp_path, "mcp")

    assert report["where"] == "start_mcp"
    assert report["at"] == report["before"]
