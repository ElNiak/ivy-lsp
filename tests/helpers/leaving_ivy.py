"""Ivy going missing while ``ivy_verify`` runs, on a scripted interpreter.

An uninstalled Ivy takes all three of its entry modules with it, so Ivy leaves
here as one package: ``interpreter.missing.clear()`` brings it back.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Collection
from pathlib import Path
from typing import Any
from unittest.mock import patch

from ivy_lsp.core.ivy_run import ProcessRun
from ivy_lsp.core.public_action_probe import RESULT_MARKER
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.tools import verification
from tests.helpers.scripted_interpreter import Call, ScriptedInterpreter

_IVY_MODULES = ("ivy_check", "ivy_to_cpp", "ivy_show")

#: What a check is refused with, however many of Ivy's modules are missing.
CHECK_REFUSAL = (
    "Ivy cannot run here: ivy.ivy_check is not importable by this server's "
    "interpreter (/scripted/bin/python), and every Ivy run starts in that "
    "interpreter, so Ivy must be installed into it."
)


def leaving_ivy(
    isolates: dict[str, dict[str, Any]],
    *,
    after: int | None = None,
    failing: Collection[str] = (),
) -> ScriptedInterpreter:
    """Return an interpreter that Ivy leaves during a call.

    A check passes, or refutes, its isolate. A probe started without Ivy
    prints no result line.

    Args:
        isolates: What the public-action probe lists.
        after: Ivy leaves once this many runs have started, the probe
            counted first; None never leaves.
        failing: What is refuted: a check's action, or its isolate when the
            check names no action.

    Returns:
        The interpreter; its ``calls`` name each run that started.
    """
    interpreter = ScriptedInterpreter()

    def _answer(call: Call) -> None:
        if call.name == "public_action_probe":
            ok = "ivy_check" not in interpreter.missing
            listed = {"status": "ok", "isolates": isolates}
            lines = [RESULT_MARKER + json.dumps(listed)] if ok else ["No module: ivy"]
        else:
            asked = dict(arg.split("=", 1) for arg in call.argv[3:] if "=" in arg)
            isolate = asked.get("isolate", "this")
            ok = asked.get("action", isolate) not in failing
            lines = [
                f"Isolate {isolate}:",
                "",
                "    The following program assertions are treated as guarantees:",
                "        in action go when called from the environment:",
                "            entry.ivy: line 5: guarantee ... "
                + ("PASS" if ok else "FAIL"),
                "",
                "OK" if ok else "error: failed checks: 1",
            ]
        interpreter.reply = ProcessRun(
            ok=ok,
            output_lines=lines,
            message="OK" if ok else "Exit code 1",
            duration=0.1,
            timed_out=False,
        )
        if len(interpreter.calls) == after:
            interpreter.missing.update(_IVY_MODULES)

    interpreter.during_run = _answer
    return interpreter


def verify_on(
    interpreter: ScriptedInterpreter, folder: Path
) -> Callable[..., Awaitable[Any]]:
    """Return ``ivy_verify`` over a new *folder* holding ``entry.ivy``.

    Args:
        interpreter: What every run of the tool starts on.
        folder: Created here, so two calls of one test stay apart.

    Returns:
        The tool's handler.
    """
    folder.mkdir()
    (folder / "entry.ivy").write_text("#lang ivy1.7\n")
    tools: dict[str, Callable[..., Awaitable[Any]]] = {}

    class _Mcp:
        def tool(self, *_args, **_kwargs):
            return lambda handler: tools.setdefault(handler.__name__, handler)

    with patch.object(verification, "ServerInterpreter", return_value=interpreter):
        verification.register_verification_tools(_Mcp(), ToolContext(root=str(folder)))
    return tools["ivy_verify"]


async def verify_losing_ivy_before_any_run(
    ivy_verify: Callable[..., Awaitable[Any]],
    interpreter: ScriptedInterpreter,
    **kwargs: Any,
) -> dict[str, Any]:
    """Call *ivy_verify*; Ivy leaves once the tool has found it ready.

    Args:
        ivy_verify: The handler `verify_on` returned.
        interpreter: The interpreter it runs on.
        **kwargs: The call's arguments beside ``relative_path``.

    Returns:
        The reply's payload.
    """
    resolve = verification.resolve_include_closure

    def _closure(*args):
        interpreter.missing.update(_IVY_MODULES)
        return resolve(*args)

    with patch.object(verification, "resolve_include_closure", _closure):
        return payload(await ivy_verify(relative_path="entry.ivy", **kwargs))


async def whole_file_refusal(folder: Path) -> dict[str, Any]:
    """Return what a whole-file check answers when Ivy leaves before its run.

    Args:
        folder: A new folder for the check's own file.

    Returns:
        The reply's payload.
    """
    interpreter = leaving_ivy({})
    return await verify_losing_ivy_before_any_run(
        verify_on(interpreter, folder), interpreter
    )


def payload(reply: Any) -> dict[str, Any]:
    """Return a tool reply's result dict, whichever way it is wrapped."""
    return getattr(reply, "structuredContent", reply)
