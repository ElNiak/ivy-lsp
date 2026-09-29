"""ivy_model_info reports a redirect it could not look up.

Without ``isolate``, ``ivy_model_info`` redirects to a test entry point that
includes the file, so ``ivy_show`` has context. The lookup used to swallow
every failure: a raise, or a requirement graph that was never built, looked
exactly like "no test entry point includes this file". These tests pin the
ruled shape (engine-landing ticket 45): a failed lookup logs a WARNING and adds
``redirect: "failed (...)"`` to the result; every other outcome adds no
``redirect`` key. They also pin the sibling silent handler in
``_detect_isolates`` and the formatter line that renders the reason.
"""

import logging
import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))


from _silent_handlers import find_silent_broad_handlers  # noqa: E402

from ivy_lsp.mcp.context import ToolContext  # noqa: E402
from ivy_lsp.mcp.tools import verification  # noqa: E402
from ivy_lsp.mcp.tools.formatters.verification import (  # noqa: E402
    _format_ivy_model_info,
)
from ivy_lsp.mcp.tools.verification_cache import IncludeClosure  # noqa: E402

pytestmark = pytest.mark.unit

_LOGGER = "ivy_lsp.mcp.tools.verification"


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


class _Node:
    """A stand-in for a semantic-model SymbolNode."""

    def __init__(self, name: str, kind: str) -> None:
        self.name = name
        self.kind = kind


class _FakeMcp:
    """Captures the handlers ``register_verification_tools`` registers."""

    def __init__(self) -> None:
        self.tools: dict = {}

    def tool(self, *args, **kwargs):
        def _decorator(fn):
            self.tools[fn.__name__] = fn
            return fn

        return _decorator


class _Graph:
    """A requirement graph whose test lookup returns a fixed set, or raises."""

    def __init__(self, tests=(), raises: Exception | None = None) -> None:
        self._tests = set(tests)
        self._raises = raises

    def get_tests_for_file(self, path: str) -> set:
        if self._raises is not None:
            raise self._raises
        return set(self._tests)


def _register(tmp_path, get_req_graph):
    """Register ivy_model_info over a workspace holding ``model.ivy``.

    ``get_req_graph`` is set on every case, never left at the default: a bare
    ``ToolContext`` defaults it to a *sync* ``lambda: None``, and awaiting its
    ``None`` raises ``TypeError`` -- a failure shape of its own, not the one a
    case means to exercise.
    """
    (tmp_path / "model.ivy").write_text("#lang ivy1.7\n")
    ctx = ToolContext(root=str(tmp_path), executor=None)
    ctx.get_req_graph = get_req_graph
    mcp = _FakeMcp()
    verification.register_verification_tools(mcp, ctx)
    return mcp.tools["ivy_model_info"], ctx


def _show_stub():
    """An ``ivy_show`` stand-in returning a fresh result dict per call."""
    return AsyncMock(side_effect=lambda **kw: {"success": True, "output": "ok"})


async def _call(ivy_model_info, show, **kwargs):
    with (
        patch.object(verification, "shared_ivy_show", show),
        patch.object(verification.shutil, "which", return_value="/usr/bin/ivy_show"),
    ):
        result = await ivy_model_info(relative_path="model.ivy", **kwargs)
    return _payload(result)


def _payload(result):
    """The structured dict ``safe_tool`` wraps in a CallToolResult."""
    return getattr(result, "structuredContent", result)


def _warnings(caplog):
    """WARNING-or-above records from the verification tool's own logger."""
    return [
        rec
        for rec in caplog.records
        if rec.name == _LOGGER and rec.levelno >= logging.WARNING
    ]


# ---------------------------------------------------------------------------
# ivy_model_info: a lookup that failed says so
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("site", ["get_req_graph", "get_tests_for_file"])
async def test_a_lookup_that_raises_is_reported_and_warned(tmp_path, caplog, site):
    """Either raise site yields the same ruled reason and a WARNING with exc_info."""
    boom = RuntimeError("boom")
    if site == "get_req_graph":
        get_req_graph = AsyncMock(side_effect=boom)
    else:
        get_req_graph = AsyncMock(return_value=_Graph(raises=boom))
    ivy_model_info, _ = _register(tmp_path, get_req_graph)
    show = _show_stub()

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        data = await _call(ivy_model_info, show)

    assert data["redirect"] == "failed (RuntimeError: boom)"
    assert "redirected_to" not in data
    assert data["success"] is True
    assert show.await_args.kwargs["filepath"] == str(tmp_path / "model.ivy")
    assert any(
        rec.exc_info and isinstance(rec.exc_info[1], RuntimeError)
        for rec in _warnings(caplog)
    ), [rec.getMessage() for rec in caplog.records]


async def test_an_unbuilt_graph_is_reported_and_warned(tmp_path, caplog):
    """A ``None`` graph is not "no test includes this file"."""
    ivy_model_info, _ = _register(tmp_path, AsyncMock(return_value=None))
    show = _show_stub()

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        data = await _call(ivy_model_info, show)

    assert data["redirect"] == "failed (requirement graph not built)"
    assert "redirected_to" not in data
    assert data["success"] is True
    assert _warnings(caplog), [rec.getMessage() for rec in caplog.records]


# ---------------------------------------------------------------------------
# ivy_model_info: every other outcome adds no redirect key
# ---------------------------------------------------------------------------


async def test_a_graph_with_no_tests_adds_no_redirect(tmp_path, caplog):
    """No entry point includes the file: a fact, not a failure."""
    ivy_model_info, _ = _register(tmp_path, AsyncMock(return_value=_Graph()))
    show = _show_stub()

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        data = await _call(ivy_model_info, show)

    assert "redirect" not in data
    assert "redirected_to" not in data
    assert _warnings(caplog) == []


async def test_a_successful_redirect_adds_no_redirect_key(tmp_path):
    """The redirect happened; ``redirected_to`` says where, ``redirect`` stays out."""
    entry = str(tmp_path / "test_entry.ivy")
    ivy_model_info, _ = _register(
        tmp_path, AsyncMock(return_value=_Graph(tests={entry}))
    )
    show = _show_stub()

    data = await _call(ivy_model_info, show)

    assert show.await_args.kwargs["filepath"] == entry
    assert data["redirected_from"] == "model.ivy"
    assert data["redirected_to"] == "test_entry.ivy"
    assert "redirect" not in data


async def test_an_explicit_isolate_skips_the_lookup(tmp_path):
    """With ``isolate`` given there is nothing to redirect, so nothing is asked."""
    get_req_graph = AsyncMock()
    ivy_model_info, _ = _register(tmp_path, get_req_graph)
    show = _show_stub()

    data = await _call(ivy_model_info, show, isolate="foo")

    get_req_graph.assert_not_awaited()
    assert show.await_args.kwargs["isolate"] == "foo"
    assert "redirect" not in data
    assert "redirected_to" not in data


# ---------------------------------------------------------------------------
# _detect_isolates: a file the model cannot read is named
# ---------------------------------------------------------------------------


async def test_detect_isolates_warns_on_a_path_it_cannot_read(tmp_path, caplog):
    """One unreadable path is warned about by name; the rest are still read."""
    bad = str(tmp_path / "bad.ivy")
    good = str(tmp_path / "good.ivy")
    bad_forms = {bad, os.path.realpath(bad)}
    good_forms = {good, os.path.realpath(good)}

    class _Model:
        def get_nodes_in_file(self, path: str) -> list:
            if path in bad_forms:
                raise RuntimeError("unreadable")
            if path in good_forms:
                return [_Node("iso_ok", "isolate")]
            return []

    model = _Model()
    ctx = ToolContext(root=str(tmp_path), executor=None)
    ctx.get_model_status = lambda: {"state": "ready"}

    async def _get_model():
        return model

    ctx.get_model = _get_model

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        names = await verification._detect_isolates(
            ctx, bad, IncludeClosure(mtimes={good: 0.0})
        )

    assert names is not None and "iso_ok" in names
    assert any(
        any(form in rec.getMessage() for form in bad_forms)
        and rec.exc_info
        and isinstance(rec.exc_info[1], RuntimeError)
        for rec in _warnings(caplog)
    ), [rec.getMessage() for rec in caplog.records]


# ---------------------------------------------------------------------------
# Formatter: the reason reaches the rendered text
# ---------------------------------------------------------------------------


def test_the_formatter_renders_the_redirect_reason():
    out = _format_ivy_model_info(
        {"file": "x.ivy", "redirect": "failed (RuntimeError: boom)"}
    )

    assert "Redirect" in out
    assert "failed (RuntimeError: boom)" in out


# ---------------------------------------------------------------------------
# Ticket 16 ruling 1: no silent broad ``except`` in a file 09 touches
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "relpath",
    [
        ("mcp", "tools", "verification.py"),
        ("mcp", "tools", "formatters", "verification.py"),
    ],
    ids=["tools/verification.py", "formatters/verification.py"],
)
def test_file_has_no_silent_broad_handlers(relpath):
    path = os.path.join(os.path.dirname(__file__), "..", "ivy_lsp", *relpath)
    assert find_silent_broad_handlers(path) == []
