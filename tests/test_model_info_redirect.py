"""ivy_model_info reports a redirect it could not look up.

Without ``isolate``, ``ivy_model_info`` shows the file's check target, so
``ivy_show`` has context: the file itself when it has a test scope, else an
enclosing test entry point, else an enclosing verification harness. The lookup
used to swallow every failure: a raise, or a requirement graph that was never
built, looked exactly like "no test entry point includes this file". These
tests pin how a failed lookup is reported instead: it logs a WARNING and adds
``redirect: "failed (...)"`` to the result, and every other outcome adds no
``redirect`` key. They also pin the formatter line that renders the reason, and
the one that names both files after a redirect.
"""

import logging
from unittest.mock import AsyncMock

import pytest

from ivy_lsp.core.analysis.test_scope import (  # noqa: E402
    ScopedRequirementModel,
    TestScope,
)
from ivy_lsp.mcp.tools.formatters import (  # noqa: E402
    format_tool_body,
    format_tool_result,
)
from tests.helpers.model_info_tool import registered_model_info, show_stub, shown_model

pytestmark = pytest.mark.unit

_LOGGER = "ivy_lsp.mcp.tools.verification"


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


class _Graph:
    """A requirement graph whose check target is a fixed answer, or raises."""

    def __init__(
        self, target: str | None = None, raises: Exception | None = None
    ) -> None:
        self._target = target
        self._raises = raises

    def check_target(self, path: str) -> str | None:
        if self._raises is not None:
            raise self._raises
        return self._target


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


@pytest.mark.parametrize("site", ["graph_read", "check_target"])
async def test_a_lookup_that_raises_is_reported_and_warned(tmp_path, caplog, site):
    """Either raise site yields the same ruled reason and a WARNING with exc_info."""
    boom = RuntimeError("boom")
    if site == "graph_read":
        graph_read = AsyncMock(side_effect=boom)
    else:
        graph_read = AsyncMock(return_value=_Graph(raises=boom))
    ivy_model_info, _ = registered_model_info(tmp_path, graph_read)
    show = show_stub()

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        data = await shown_model(ivy_model_info, show)

    assert data["redirect"] == "failed (RuntimeError: boom)"
    assert "redirected_to" not in data
    assert data["success"] is True
    assert show.await_args.kwargs["path"] == str(tmp_path / "model.ivy")
    assert any(
        rec.exc_info and isinstance(rec.exc_info[1], RuntimeError)
        for rec in _warnings(caplog)
    ), [rec.getMessage() for rec in caplog.records]


async def test_a_failed_graph_build_is_reported_and_warned(tmp_path, caplog):
    """A ``None`` graph is not "no test includes this file"."""
    ivy_model_info, ctx = registered_model_info(tmp_path, AsyncMock(return_value=None))
    ctx.get_req_graph_status = lambda: {
        "state": "failed",
        "error": "boom",
        "retry_in_seconds": 12,
    }
    show = show_stub()

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        data = await shown_model(ivy_model_info, show)

    assert data["redirect"] == "failed (requirement graph build failed: boom)"
    assert "redirected_to" not in data
    assert data["success"] is True
    assert _warnings(caplog), [rec.getMessage() for rec in caplog.records]


# ---------------------------------------------------------------------------
# ivy_model_info: every other outcome adds no redirect key
# ---------------------------------------------------------------------------


async def test_a_graph_with_no_target_adds_no_redirect(tmp_path, caplog):
    """No scope is the file or encloses it: a fact, not a failure."""
    ivy_model_info, _ = registered_model_info(
        tmp_path, AsyncMock(return_value=_Graph())
    )
    show = show_stub()

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        data = await shown_model(ivy_model_info, show)

    assert "redirect" not in data
    assert "redirected_to" not in data
    assert _warnings(caplog) == []


async def test_a_successful_redirect_adds_no_redirect_key(tmp_path):
    """The redirect happened; ``redirected_to`` says where, ``redirect`` stays out."""
    entry = str(tmp_path / "test_entry.ivy")
    ivy_model_info, _ = registered_model_info(
        tmp_path, AsyncMock(return_value=_Graph(target=entry))
    )
    show = show_stub()

    data = await shown_model(ivy_model_info, show)

    assert show.await_args.kwargs["path"] == entry
    assert data["redirected_from"] == "model.ivy"
    assert data["redirected_to"] == "test_entry.ivy"
    assert "redirect" not in data


# ---------------------------------------------------------------------------
# ivy_model_info: the file's check target, read from the requirement graph
# ---------------------------------------------------------------------------


def _scoped_graph(tmp_path, scopes):
    """A requirement graph of ``(test file, include closure, kind)`` scopes."""
    graph = ScopedRequirementModel()
    for test_file, closure, kind in scopes:
        graph.register_test_scope(
            TestScope(
                test_file=str(tmp_path / test_file),
                include_closure=frozenset(
                    {str(tmp_path / test_file), *(str(tmp_path / f) for f in closure)}
                ),
                exported_actions=frozenset(),
                imported_actions=frozenset(),
                tester_role="unknown",
                kind=kind,
            )
        )
    return graph


@pytest.mark.parametrize(
    "scopes, runs_on",
    [
        (
            [
                ("a_verify.ivy", {"model.ivy"}, "harness"),
                ("e_test.ivy", {"model.ivy"}, "entry_point"),
            ],
            "e_test.ivy",
        ),
        ([("a_verify.ivy", {"model.ivy"}, "harness")], "a_verify.ivy"),
    ],
    ids=["an enclosing entry point first", "else an enclosing harness"],
)
async def test_a_module_is_redirected_to_its_check_target(tmp_path, scopes, runs_on):
    """An enclosing entry point is chosen before a harness that sorts first."""
    graph = _scoped_graph(tmp_path, scopes)
    ivy_model_info, _ = registered_model_info(tmp_path, AsyncMock(return_value=graph))
    show = show_stub()

    data = await shown_model(ivy_model_info, show)

    assert show.await_args.kwargs["path"] == str(tmp_path / runs_on)
    assert data["redirected_from"] == "model.ivy"
    assert data["redirected_to"] == runs_on
    reply = format_tool_result("ivy_model_info", data)
    assert (
        f"ran on `{runs_on}`, which includes the file asked for, `model.ivy`" in reply
    )


@pytest.mark.parametrize(
    "scopes",
    [
        [
            ("model.ivy", {"lib.ivy"}, "harness"),
            ("e_test.ivy", {"model.ivy"}, "entry_point"),
        ],
        [
            ("model.ivy", {"lib.ivy"}, "entry_point"),
            ("a_stream_test.ivy", {"model.ivy"}, "entry_point"),
        ],
    ],
    ids=["a harness an entry point includes", "a test base a stream test includes"],
)
async def test_a_scoped_file_resolves_to_itself(tmp_path, scopes):
    """A file with its own scope is shown as itself, even inside another scope."""
    graph = _scoped_graph(tmp_path, scopes)
    ivy_model_info, _ = registered_model_info(tmp_path, AsyncMock(return_value=graph))
    show = show_stub()

    data = await shown_model(ivy_model_info, show)

    assert show.await_args.kwargs["path"] == str(tmp_path / "model.ivy")
    assert "redirected_from" not in data
    assert "redirected_to" not in data
    assert "redirect" not in data
    assert "Redirect" not in format_tool_result("ivy_model_info", data)


async def test_an_explicit_isolate_skips_the_lookup(tmp_path):
    """With ``isolate`` given there is nothing to redirect, so nothing is asked."""
    graph_read = AsyncMock()
    ivy_model_info, _ = registered_model_info(tmp_path, graph_read)
    show = show_stub()

    data = await shown_model(ivy_model_info, show, isolate="foo")

    graph_read.assert_not_awaited()
    assert show.await_args.kwargs["isolate"] == "foo"
    assert "redirect" not in data
    assert "redirected_to" not in data


# ---------------------------------------------------------------------------
# Formatter: the reason reaches the rendered text
# ---------------------------------------------------------------------------


def test_the_formatter_renders_the_redirect_reason():
    out = format_tool_body(
        "ivy_model_info", {"file": "x.ivy", "redirect": "failed (RuntimeError: boom)"}
    )

    assert "Redirect" in out
    assert "failed (RuntimeError: boom)" in out
