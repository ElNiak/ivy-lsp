"""A real ``ivy_lsp --mcp`` child on a toy workspace, driven over MCP stdio.

The first-use load's work-count tests observe an MCP process
from outside, as a session sees it: the server's own log, its replies, and a
test-side ``sitecustomize`` that records every import of Ivy's parser the child
attempts. Nothing in the engine knows it is under test.

The toy workspace holds one-file protocols whose stored indexes the engine's own
``IndexBuilder`` writes with a full parse, so each reads ``fresh``, Tier 1-built,
at this engine's format and version.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TOY_IVY = (
    "#lang ivy1.7\n\ntype packet\n\nrelation seen(P:packet)\n\n"
    "after init {\n    seen(P) := false\n}\n"
)
TOY_PROTOCOLS = ("alpha", "beta", "gamma")

# The line the stored-index load logs once it has loaded (``mcp/server.py``'s
# pre-warm thread): one per load, naming every protocol it loaded.
LOAD_LINE = "[MCP-INDEX] Loaded offline index for:"
# Exactly one of these ends a start's pre-warm thread.
THREAD_TOKENS = ("[MCP-PREWARM-SKIPPED]", "[MCP-PREWARM-DONE]", "[MCP-PREWARM-FAILED]")

_SITECUSTOMIZE = '''\
"""Test-side recorder: every attempt to import Ivy's parser, written at once."""
import os
import sys

_RECORD = os.environ.get("IVY_TEST_IMPORT_RECORD")


def _note(line):
    with open(_RECORD, "a", encoding="utf-8") as handle:
        handle.write(line + "\\n")


class _ParserImportRecorder:
    def find_spec(self, name, path=None, target=None):
        if name == "ivy.ivy_parser":
            _note("attempt " + name)
        return None


if _RECORD:
    sys.meta_path.insert(0, _ParserImportRecorder())
    _note("installed")
'''

_START_TIMEOUT_S = 60.0
_CALL_TIMEOUT_S = 60.0


def build_toy_workspace(root: Path, protocols: tuple[str, ...] = TOY_PROTOCOLS) -> Path:
    """Write one-file protocols under ``root`` with full-parse stored indexes.

    Args:
        root: The workspace root to create (``protocol-testing/`` goes under it).
        protocols: The protocol directory names.

    Returns:
        ``root``.

    Raises:
        AssertionError: When the builder does not write an ``ast`` index.
    """
    from ivy_lsp.core.workspace.detection import WorkspaceConfig
    from ivy_lsp.lsp.index_builder import IndexBuilder

    config = WorkspaceConfig(workspace_root=str(root), detected_by="test")
    for name in protocols:
        proto_dir = root / "protocol-testing" / name
        proto_dir.mkdir(parents=True)
        (proto_dir / "types.ivy").write_text(TOY_IVY)
        summary = IndexBuilder(str(root), config, fast=False).build_protocol(
            str(proto_dir)
        )
        assert summary["status"] == "ok", summary
        tier = IndexBuilder._existing_default_tier(str(proto_dir / ".ivy-index"))
        assert tier == "ast", f"{name}: the toy index was built at {tier!r}"
    return root


def copy_workspace(source: Path, destination: Path) -> Path:
    """Copy a toy workspace, keeping every file's mtime so its indexes stay fresh.

    Args:
        source: A workspace from :func:`build_toy_workspace`.
        destination: Where to put the copy (must not exist).

    Returns:
        ``destination``.
    """
    shutil.copytree(source, destination, copy_function=shutil.copy2)
    return destination


@dataclass
class ChildRun:
    """What one ``ivy_lsp --mcp`` child did.

    Attributes:
        log: The server's log file, read after it exited.
        thread_token: The token that ended the start's pre-warm thread.
        loads_before_calls: Load lines logged before the first call.
        loads_after_each_call: Load lines logged after each call's reply, in
            order, counted from the start.
        replies: Each call's reply text.
        import_record: The lines the test-side recorder wrote.
    """

    log: str
    thread_token: str | None
    loads_before_calls: int
    loads_after_each_call: list[int] = field(default_factory=list)
    replies: list[str] = field(default_factory=list)
    import_record: list[str] = field(default_factory=list)

    def parser_attempts(self) -> list[str]:
        """Return the recorder's import attempts of Ivy's parser."""
        return [line for line in self.import_record if line.startswith("attempt ")]

    def line_with(self, token: str) -> str | None:
        """Return the first log line holding ``token``, or None."""
        for line in self.log.splitlines():
            if token in line:
                return line
        return None


def ivy_lsp_root() -> str:
    """Return the checkout the test process imports ``ivy_lsp`` from."""
    import ivy_lsp

    return os.path.dirname(os.path.dirname(os.path.abspath(ivy_lsp.__file__)))


def _child_env(workspace: Path, run_dir: Path, extra: dict[str, str]) -> dict[str, str]:
    # Nothing inherited may steer the child: no session, plugin option, engine
    # switch or coverage hook from the process running the tests.
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(
            ("IVY", "CLAUDE", "COV_CORE_", "COVERAGE_", "PYTHON", "MCP_")
        )
    }
    site_dir = run_dir / "site"
    site_dir.mkdir()
    (site_dir / "sitecustomize.py").write_text(_SITECUSTOMIZE)
    (run_dir / "tmp").mkdir()
    env.update(
        {
            "PYTHONPATH": os.pathsep.join((str(site_dir), ivy_lsp_root())),
            "PYTHONDONTWRITEBYTECODE": "1",
            "IVY_TEST_IMPORT_RECORD": str(run_dir / "imports.txt"),
            "IVY_LSP_LOG_FILE": str(run_dir / "ivy-lsp.log"),
            "IVY_LSP_LOG_LEVEL": "INFO",
            "IVY_OBSERVABILITY_ENABLED": "0",
            "IVY_OBSERVABILITY_DIR": str(run_dir / "obs"),
            "IVY_LSP_RUNTIME_DIR": str(run_dir / "rt"),
            "IVY_WORKSPACE_ROOT": str(workspace),
            "IVY_SESSION_ID": f"p29-test-{uuid.uuid4().hex}",
            "IVY_MCP_DISABLE_UPGRADE": "1",
            "TMPDIR": str(run_dir / "tmp"),
        }
    )
    env.update(extra)
    return env


def _read(path: Path) -> str:
    try:
        return path.read_text(errors="replace")
    except OSError:
        return ""


def _thread_token(log: str) -> str | None:
    for line in log.splitlines():
        for token in THREAD_TOKENS:
            if token in line:
                return token
    return None


async def _drive(
    workspace: Path,
    run_dir: Path,
    calls: list[tuple[str, dict[str, Any]]],
    env_extra: dict[str, str],
    settle_s: float,
) -> ChildRun:
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    log_path = run_dir / "ivy-lsp.log"
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "ivy_lsp", "--mcp", "--workspace", str(workspace)],
        env=_child_env(workspace, run_dir, env_extra),
        cwd=str(run_dir),
    )
    loads_after: list[int] = []
    replies: list[str] = []
    with open(run_dir / "stderr.txt", "w") as errlog:
        async with stdio_client(params, errlog=errlog) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                deadline = time.monotonic() + _START_TIMEOUT_S
                while _thread_token(_read(log_path)) is None:
                    if time.monotonic() > deadline:
                        raise AssertionError(
                            "the start's pre-warm thread logged no ending token in "
                            f"{_START_TIMEOUT_S:.0f} s; log:\n{_read(log_path)[-4000:]}"
                        )
                    await asyncio.sleep(0.1)
                # Whatever the thread started in the background has time to show.
                await asyncio.sleep(settle_s)
                loads_before = _read(log_path).count(LOAD_LINE)
                for name, arguments in calls:
                    result = await asyncio.wait_for(
                        session.call_tool(name, arguments), _CALL_TIMEOUT_S
                    )
                    replies.append(
                        "\n".join(
                            getattr(block, "text", "") for block in result.content
                        )
                    )
                    loads_after.append(_read(log_path).count(LOAD_LINE))
    log = _read(log_path)
    return ChildRun(
        log=log,
        thread_token=_thread_token(log),
        loads_before_calls=loads_before,
        loads_after_each_call=loads_after,
        replies=replies,
        import_record=_read(run_dir / "imports.txt").splitlines(),
    )


def run_mcp_child(
    workspace: Path,
    run_dir: Path,
    *,
    calls: list[tuple[str, dict[str, Any]]] | None = None,
    env: dict[str, str] | None = None,
    settle_s: float = 2.0,
) -> ChildRun:
    """Start a real ``ivy_lsp --mcp`` on ``workspace``, make ``calls``, then end it.

    The child is started as Claude Code starts it (``-m ivy_lsp --mcp``) with a
    test-side ``sitecustomize`` first on its path. After ``initialize`` the run
    waits for the start's pre-warm thread to end, then ``settle_s`` more, then
    makes each call in order and closes the session, which ends the child.

    Args:
        workspace: The workspace root the child serves.
        run_dir: An empty directory for the child's log, records and temp files.
        calls: ``(tool, arguments)`` pairs to call, in order.
        env: Variables set in the child after the defaults (e.g. a pre-warm
            option).
        settle_s: Seconds to wait after the thread's ending token.

    Returns:
        The :class:`ChildRun`.
    """
    run_dir.mkdir(parents=True)
    return asyncio.run(
        _drive(workspace, run_dir, list(calls or []), dict(env or {}), settle_s)
    )
