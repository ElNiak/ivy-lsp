"""A command that stands in for Ivy or PANTHER, and what is left of it.

``tests/conftest.py`` names this module in ``pytest_plugins``, so every test file sees
its fixture, ``stand_in``. Each command starts a child of its own, writes both
process ids to a file and waits. A command ends by itself after a minute.
"""

from __future__ import annotations

import asyncio
import os
import signal
import time
from pathlib import Path

import pytest

#: Neither the command nor its child ends on SIGTERM.
STUBBORN = "trap '' TERM\nsleep 60 &\n{note}\nwait\n"
#: On SIGTERM the command tidies up, which it says in the file ``tidied``, then ends.
TIDY = (
    "trap 'sleep 0.2; echo done > \"{folder}/tidied\"; exit 0' TERM\n"
    "sleep 60 &\n{note}\nwait\nwait\n"
)
#: The command ends on SIGTERM and its child does not.
LEAVES_A_CHILD = "(trap '' TERM; exec sleep 60) &\n{note}\nwait\n"


def _is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


class StandIn:
    """One stand-in command.

    Attributes:
        script: The command's text.
        path: Where the command is, when the stand-in wrote it.
    """

    def __init__(self, folder: Path, body: str) -> None:
        """Write the command.

        Args:
            folder: An empty folder for the command and its notes.
            body: One of this module's texts.
        """
        self._folder = folder
        # Moved into place, so a reader never sees half a line.
        note = 'echo $$ $! > "{0}/part"; mv "{0}/part" "{0}/pids"'.format(folder)
        self.script = "#!/bin/sh\n" + body.format(folder=folder, note=note)
        self.path = folder / "command"
        self.path.write_text(self.script)
        self.path.chmod(0o755)

    @property
    def tidied(self) -> bool:
        """Whether the command tidied up."""
        return (self._folder / "tidied").exists()

    def pids(self) -> list[int]:
        """The command's process id and its child's; empty before it started."""
        noted = self._folder / "pids"
        return [int(p) for p in noted.read_text().split()] if noted.exists() else []

    async def started(self) -> list[int]:
        """Wait until the command and its child run.

        Returns:
            Their process ids.
        """
        deadline = time.monotonic() + 15
        while not self.pids():
            assert time.monotonic() < deadline, "the stand-in never started"
            await asyncio.sleep(0.02)
        return self.pids()

    async def left(self, within: float = 1.0, of: list[int] | None = None) -> list[int]:
        """The processes that still run.

        Args:
            within: How long a process that was just killed has to be gone.
            of: The process ids to look at; None is those of the latest run.

        Returns:
            Their process ids, empty when all are gone.
        """
        deadline = time.monotonic() + within
        while True:
            running = [pid for pid in of or self.pids() if _is_running(pid)]
            if not running or time.monotonic() > deadline:
                return running
            await asyncio.sleep(0.02)

    def forget(self) -> None:
        """Forget a run that has ended, so ``started`` waits for the next one."""
        (self._folder / "pids").unlink()

    def kill(self) -> None:
        """Kill what is left, so no test leaves a process behind."""
        for pid in self.pids():
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


@pytest.fixture
def stand_in(tmp_path):
    """Make stand-in commands, and kill what is left of them after the test.

    Yields:
        A function of one of this module's texts that gives a :class:`StandIn`.
    """
    made: list[StandIn] = []

    def make(body: str) -> StandIn:
        folder = tmp_path / f"stand-in-{len(made)}"
        folder.mkdir()
        made.append(StandIn(folder, body))
        return made[-1]

    yield make
    for one in made:
        one.kill()
