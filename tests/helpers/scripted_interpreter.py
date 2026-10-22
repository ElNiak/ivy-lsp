"""A scripted interpreter for Ivy runs.

It stands where :class:`ivy_lsp.core.ivy_run.ServerInterpreter` stands: it
answers importability from a set of missing modules, records every command
line a run starts, and replies with scripted output. No Ivy needs to be
installed to use it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

from ivy_lsp.core.ivy_run import ProcessRun


@dataclass(frozen=True)
class Call:
    """One command line a run started, with everything it was started with."""

    argv: list[str]
    cwd: str
    env: dict[str, str] | None
    timeout: float
    slot: bool
    name: str


class ScriptedInterpreter:
    """Replies to every run with the same scripted output, and records it.

    Attributes:
        executable: The path the runner puts first on each command line.
        missing: Ivy entry modules (``"ivy_check"``) this interpreter cannot
            import; change it between calls to script an install or a removal.
        reply: What every run returns.
        calls: Every command line started, in order.
        during_run: Called with each call before the reply, while the
            run's staged files are in place.
    """

    def __init__(
        self,
        *output: str,
        ok: bool = True,
        message: str = "OK",
        duration: float = 1.0,
        timed_out: bool = False,
        missing: Iterable[str] = (),
        during_run: Callable[[Call], None] | None = None,
    ) -> None:
        self.executable = "/scripted/bin/python"
        self.missing = set(missing)
        self.reply = ProcessRun(
            ok=ok,
            output_lines=list(output),
            message=message,
            duration=duration,
            timed_out=timed_out,
        )
        self.calls: list[Call] = []
        self.during_run = during_run

    def importable(self, module: str) -> bool:
        return module not in self.missing

    async def run(
        self,
        argv: Sequence[str],
        *,
        cwd: str,
        env: dict[str, str] | None,
        timeout: float,
        slot: bool,
        name: str,
    ) -> ProcessRun:
        call = Call(list(argv), cwd, env, timeout, slot, name)
        self.calls.append(call)
        if self.during_run is not None:
            self.during_run(call)
        return self.reply
