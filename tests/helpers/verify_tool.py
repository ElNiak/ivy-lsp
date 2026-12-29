"""``ivy_verify`` over a workspace of one file, ``entry.ivy``, and its two fan-outs.

The runs' results come from ``tests/helpers/verify_runs.py``.
"""

from __future__ import annotations

import os
from unittest.mock import AsyncMock, patch

from ivy_lsp.core.ivy_run import IvyRunner, RunWorkspace, ServerInterpreter
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.tools import verification
from ivy_lsp.mcp.tools import verification_cache as vc
from ivy_lsp.mcp.tools.verification_cache import (
    content_sha_for,
    resolve_include_closure,
)
from tests.helpers.mcp_helpers import CapturingMcp
from tests.helpers.reply import reply_header
from tests.helpers.scripted_interpreter import ScriptedInterpreter
from tests.helpers.verify_runs import PROBE_PATCH, ok_probe, probe_listing


class _Node:
    """A semantic node: its name and its kind."""

    def __init__(self, name: str, kind: str) -> None:
        self.name = name
        self.kind = kind


class _FakeModel:
    """A semantic model that only lists each file's nodes."""

    def __init__(self, nodes_by_file: dict) -> None:
        self._nodes_by_file = nodes_by_file

    def get_nodes_in_file(self, filepath: str) -> list:
        return self._nodes_by_file.get(filepath, [])


def registered_verify(
    tmp_path, *, probe_cache=None, isolates=(), source="#lang ivy1.7\n"
):
    """Register ivy_verify over ``tmp_path/entry.ivy``.

    ``probe_cache``, when given, is the dict the handler uses as its probe
    cache: the patch is active while the tools register, and the handler keeps
    the dict it closed over after the patch exits. ``isolates``, when given,
    are isolate rows the context's built semantic model holds for the entry;
    the isolate fan-out never reads them, since it takes Ivy's own list from
    the public-action probe.

    Args:
        tmp_path: The workspace root.
        probe_cache: The probe cache; None lets the tool make its own.
        isolates: The names of the isolates the semantic model holds.
        source: The entry's text.

    Returns:
        ``(handler, the entry's path)``.
    """
    entry = tmp_path / "entry.ivy"
    entry.write_text(source)
    abs_path = str(entry)
    ctx = ToolContext(root=str(tmp_path))
    if isolates:
        nodes = [_Node(name, "isolate") for name in isolates]
        model = _FakeModel({abs_path: nodes, os.path.realpath(abs_path): nodes})

        async def _get_model():
            return model

        ctx.get_model = _get_model
        ctx.get_model_status = lambda: {"state": "ready"}
    mcp = CapturingMcp()
    if probe_cache is None:
        verification.register_verification_tools(mcp, ctx)
    else:
        with patch.object(verification, "create_probe_cache", return_value=probe_cache):
            verification.register_verification_tools(mcp, ctx)
    return mcp.tools["ivy_verify"], abs_path


def registered_verify_listing(tmp_path, isolates, source="#lang ivy1.7\n"):
    """Register ivy_verify over an entry whose probe lists *isolates*.

    Every call of the returned handler runs with the public-action probe
    answering *isolates* (and ``this``), so a fan-out runs those isolates.
    With *isolates* None the probe is left as it is, for a test that patches
    its own.

    Args:
        tmp_path: The workspace root.
        isolates: The isolates' names, or None.
        source: The entry's text.

    Returns:
        ``(handler, tool context)``.
    """
    entry = tmp_path / "entry.ivy"
    entry.write_text(source)
    ctx = ToolContext(root=str(tmp_path))
    mcp = CapturingMcp()
    verification.register_verification_tools(mcp, ctx)
    tool = mcp.tools["ivy_verify"]
    if isolates is None:
        return tool, ctx
    probe = AsyncMock(return_value=probe_listing(isolates))

    async def _ivy_verify(**kwargs):
        with patch(PROBE_PATCH, probe):
            return await tool(**kwargs)

    return _ivy_verify, ctx


def payload_or_header(result):
    """What the client reads: the raw dict, or a CallToolResult's reply header.

    The suite runs with raw JSON on, so a result is the handler's dict; an
    error envelope is always formatted, and on stdio its reader reads the
    reply header.

    Args:
        result: What the handler answered.

    Returns:
        The dict, or the header.
    """
    if isinstance(result, dict):
        return result
    return reply_header(result)


def unstaged_runner():
    """A runner over no staging, for a probe the test answers itself.

    Returns:
        The runner.
    """
    return IvyRunner(ScriptedInterpreter(), lambda: RunWorkspace(None, None))


async def seed_probe(cache, abs_path, probe):
    """Store *probe* in *cache* through the probe cache's own helper.

    Args:
        cache: The probe cache.
        abs_path: The file the probe is of.
        probe: The probe's result.

    Returns:
        What the helper answers.
    """
    with patch.object(IvyRunner, "probe", AsyncMock(return_value=probe)):
        return await vc.probe_and_cache(
            cache,
            abs_path,
            runner=unstaged_runner(),
            closure=resolve_include_closure(abs_path, None),
            content_sha=content_sha_for(abs_path),
            timeout=5.0,
        )


async def registered_with_probe(tmp_path, isolates):
    """Register ivy_verify over a file whose fresh cached probe lists *isolates*.

    Args:
        tmp_path: The workspace root.
        isolates: What the probe lists: each isolate's entry, by its name.

    Returns:
        ``(handler, the entry's path, probe cache)``.
    """
    cache = vc.create_probe_cache()
    ivy_verify, abs_path = registered_verify(tmp_path, probe_cache=cache)
    await seed_probe(cache, abs_path, ok_probe(isolates))
    return ivy_verify, abs_path, cache


def no_probe():
    """A probe stub that must never run: a fresh cached probe answers.

    Returns:
        The stub.
    """
    return AsyncMock(side_effect=AssertionError("the probe ran"))


async def fan_out_actions(ivy_verify, stub, probe_stub=None, clock=None, **kwargs):
    """Call ``ivy_verify(fan_out=True, isolate="c")`` with the stubs in place.

    Args:
        ivy_verify: The handler.
        stub: Stands in for ``IvyRunner.check``.
        probe_stub: Stands in for ``IvyRunner.probe``; None is a stub that fails the
            test when it is called.
        clock: Stands in for the tool's ``time`` module; None leaves it.
        **kwargs: More arguments of the call, ``isolate`` among them.

    Returns:
        The reply's payload.
    """
    kwargs.setdefault("isolate", "c")
    with (
        patch.object(IvyRunner, "check", stub),
        patch.object(ServerInterpreter, "importable", return_value=True),
        patch(PROBE_PATCH, probe_stub if probe_stub is not None else no_probe()),
    ):
        if clock is None:
            result = await ivy_verify(relative_path="entry.ivy", fan_out=True, **kwargs)
        else:
            with patch.object(verification, "time", clock):
                result = await ivy_verify(
                    relative_path="entry.ivy", fan_out=True, **kwargs
                )
    return getattr(result, "structuredContent", result)
