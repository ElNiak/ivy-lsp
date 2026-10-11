"""Tests for ivy_lsp.infra.utils.async_subprocess."""

from __future__ import annotations

import asyncio
import contextlib
import os
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.utils.async_subprocess import (
    SubprocessResult,
    get_tool_semaphore,
    run_ivy_subprocess,
)

# ---------------------------------------------------------------------------
# SubprocessResult dataclass
# ---------------------------------------------------------------------------


class TestSubprocessResult:
    def test_frozen(self):
        r = SubprocessResult(success=True, message="OK")
        with pytest.raises(AttributeError):
            r.success = False  # type: ignore[misc]

    def test_defaults(self):
        r = SubprocessResult(success=False, message="fail")
        assert r.output_lines == []
        assert r.duration == 0.0
        assert r.returncode is None


# ---------------------------------------------------------------------------
# Semaphore
# ---------------------------------------------------------------------------


class TestGetToolSemaphore:
    async def test_returns_semaphore(self):
        sem = get_tool_semaphore()
        assert isinstance(sem, asyncio.Semaphore)

    async def test_default_limit(self, monkeypatch):
        monkeypatch.delenv("IVY_LSP_MAX_CONCURRENT_TOOLS", raising=False)
        reset_config()
        # Reset module-level state to force re-creation
        import ivy_lsp.infra.utils.async_subprocess as mod

        mod._semaphores.clear()
        mod._semaphore_limit = None

        sem = get_tool_semaphore()
        # Default is 4 — verify by acquiring 4 times without blocking
        assert sem._value == 4  # noqa: SLF001

    async def test_env_override(self, monkeypatch):
        monkeypatch.setenv("IVY_LSP_MAX_CONCURRENT_TOOLS", "2")
        reset_config()
        import ivy_lsp.infra.utils.async_subprocess as mod

        mod._semaphores.clear()
        mod._semaphore_limit = None

        sem = get_tool_semaphore()
        assert sem._value == 2  # noqa: SLF001

    async def test_minimum_one(self, monkeypatch):
        monkeypatch.setenv("IVY_LSP_MAX_CONCURRENT_TOOLS", "0")
        reset_config()
        import ivy_lsp.infra.utils.async_subprocess as mod

        mod._semaphores.clear()
        mod._semaphore_limit = None

        sem = get_tool_semaphore()
        assert sem._value == 1  # noqa: SLF001


# ---------------------------------------------------------------------------
# run_ivy_subprocess — success path
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestRunIvySubprocess:
    async def test_success(self):
        result = await run_ivy_subprocess(
            [sys.executable, "-c", "print('hello')"],
            timeout=10.0,
            use_semaphore=False,
        )
        assert result.success is True
        assert result.message == "OK"
        assert any("hello" in line for line in result.output_lines)
        assert result.duration > 0
        assert result.returncode == 0

    async def test_nonzero_exit(self):
        result = await run_ivy_subprocess(
            [sys.executable, "-c", "import sys; sys.exit(1)"],
            timeout=10.0,
            use_semaphore=False,
        )
        assert result.success is False
        assert "Exit code 1" in result.message
        assert result.returncode == 1

    async def test_stderr_combined(self):
        result = await run_ivy_subprocess(
            [
                sys.executable,
                "-c",
                "import sys; sys.stderr.write('err\\n'); print('out')",
            ],
            timeout=10.0,
            use_semaphore=False,
        )
        assert result.success is True
        lines = result.output_lines
        assert any("err" in line for line in lines)
        assert any("out" in line for line in lines)


# ---------------------------------------------------------------------------
# run_ivy_subprocess — error paths
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestRunIvySubprocessErrors:
    async def test_timeout(self):
        result = await run_ivy_subprocess(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            timeout=0.5,
            use_semaphore=False,
        )
        assert result.success is False
        assert "Timed out" in result.message

    async def test_timeout_keeps_output_written_before_the_kill(self):
        """A killed process must still surrender what it already emitted.

        ivy_check on an intractable model prints per-isolate progress and then
        stalls in the solver. Discarding that output leaves the caller unable to
        tell how far the run got or which isolate stalled -- the run reports
        nothing at all rather than a partial result.
        """
        result = await run_ivy_subprocess(
            [
                sys.executable,
                "-c",
                "import sys, time; print('isolate iso_a: PASS', flush=True); "
                "sys.stderr.write('progress\\n'); sys.stderr.flush(); time.sleep(30)",
            ],
            timeout=1.0,
            use_semaphore=False,
        )
        assert result.success is False
        assert "Timed out" in result.message
        joined = "\n".join(result.output_lines)
        assert "isolate iso_a: PASS" in joined, "stdout lost on timeout"
        assert "progress" in joined, "stderr lost on timeout"

    async def test_file_not_found(self):
        result = await run_ivy_subprocess(
            ["__nonexistent_ivy_tool__"],
            timeout=5.0,
            use_semaphore=False,
        )
        assert result.success is False
        assert "not found on PATH" in result.message

    async def test_cwd(self, tmp_path, monkeypatch):
        # A real child in tmp_path that inherits COV_CORE_* finds no
        # pyproject.toml there and writes statement coverage data, which
        # breaks the suite's coverage combine (Engine Landing 22, Slice A).
        for key in list(os.environ):
            if key.startswith(("COV_CORE_", "COVERAGE_")):
                monkeypatch.delenv(key)
        result = await run_ivy_subprocess(
            [sys.executable, "-c", "import os; print(os.getcwd())"],
            timeout=10.0,
            cwd=str(tmp_path),
            use_semaphore=False,
        )
        assert result.success is True
        assert str(tmp_path) in "\n".join(result.output_lines)


# ---------------------------------------------------------------------------
# run_ivy_subprocess — display name
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestRunIvySubprocessDisplayName:
    """`-c` entry commands all begin with sys.executable; `name` tells them apart."""

    async def _spawn_phase_names(self, **kwargs) -> list[str]:
        timed = MagicMock(side_effect=lambda *a, **kw: contextlib.nullcontext())
        # Never spawn: a real child inherits COV_CORE_* and starts coverage.
        with (
            patch("ivy_lsp.infra.utils.async_subprocess.timed_phase", timed),
            patch(
                "asyncio.create_subprocess_exec",
                new=AsyncMock(side_effect=FileNotFoundError),
            ),
        ):
            result = await run_ivy_subprocess(
                [sys.executable, "-c", "pass"],
                timeout=5.0,
                use_semaphore=False,
                **kwargs,
            )
        # The FileNotFoundError message keeps cmd[0], never the display name.
        assert result.message == f"{sys.executable} not found on PATH"
        return [c.kwargs["name"] for c in timed.call_args_list]

    async def test_name_labels_the_spawn_phase(self):
        names = await self._spawn_phase_names(name="ivy_check")
        assert "spawn:ivy_check" in names

    async def test_without_name_the_spawn_phase_uses_cmd0(self):
        names = await self._spawn_phase_names()
        assert f"spawn:{sys.executable}" in names


# ---------------------------------------------------------------------------
# Semaphore concurrency limiting
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestSemaphoreLimiting:
    async def test_bounds_concurrency(self, monkeypatch):
        monkeypatch.setenv("IVY_LSP_MAX_CONCURRENT_TOOLS", "2")
        reset_config()
        import ivy_lsp.infra.utils.async_subprocess as mod

        mod._semaphores.clear()
        mod._semaphore_limit = None

        # Use a script that takes a measurable amount of time
        cmd = [sys.executable, "-c", "import time; time.sleep(0.3); print('done')"]

        async def _tracked_run():
            result = await run_ivy_subprocess(
                cmd,
                timeout=10.0,
                use_semaphore=True,
            )
            return result

        # We can't easily track concurrency inside run_ivy_subprocess
        # without mocking, so instead verify the semaphore value directly
        sem = get_tool_semaphore()
        assert sem._value == 2  # noqa: SLF001

        # Launch 4 tasks; only 2 should be allowed through at a time
        tasks = [asyncio.create_task(_tracked_run()) for _ in range(4)]
        results = await asyncio.gather(*tasks)
        assert all(r.success for r in results)

    async def test_bypass_semaphore(self):
        result = await run_ivy_subprocess(
            [sys.executable, "-c", "print('fast')"],
            timeout=10.0,
            use_semaphore=False,
        )
        assert result.success is True
