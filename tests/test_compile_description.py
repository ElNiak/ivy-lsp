"""What the ``ivy_compile`` tool description tells a model about a diagnostic.

A compile result's diagnostics each carry a ``source``, and the source tells a
failure of Ivy's own front-end check apart from a failure of the host's C++
build of code Ivy generated. A result whose only error comes from
``cpp_compiler`` therefore says the model passed Ivy's check and generation;
on a host missing a header the generated code includes, that is the whole
failure. The description names every source the parser sets and says what a
lone ``cpp_compiler`` error means, and keeps its older sentences. It says the
compile keeps no binary, so it sends no one to compile before another tool. It
names the key that cuts a run, ``compile_timeout``, in place of a duration.
"""

from __future__ import annotations

import pytest

from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import create_mcp_app

pytestmark = pytest.mark.asyncio


@pytest.fixture(scope="module")
def app():
    """Build the real FastMCP app; ``create_mcp_app`` only registers tools."""
    ctx = ToolContext(root="/tmp/test-compile-description")
    return create_mcp_app(ctx)


async def _description(app) -> str:
    tools = {t.name: t for t in await app.list_tools()}
    return " ".join(tools["ivy_compile"].description.split())


async def test_the_returns_line_lists_each_diagnostics_source(app):
    description = await _description(app)
    assert "[{file, line, severity, message, source}]" in description
    for source in ("ivy_check", "ivy_error", "cpp_compiler", "python_exception"):
        assert source in description


async def test_a_lone_cpp_compiler_error_means_generation_passed(app):
    description = await _description(app)
    assert (
        "A result whose only error comes from cpp_compiler means the front-end "
        "check and C++ generation passed and the host's C++ build failed."
    ) in description


async def test_the_older_sentences_stay(app):
    description = await _description(app)
    assert (
        "For property checking without compilation, use ivy_verify instead."
    ) in description
    assert "Use ivy_diagnostics mode=structural for fast lint." in description


async def test_it_names_the_key_that_cuts_the_run(app):
    # The key that raises the budget, never a measured duration that rots.
    description = await _description(app)
    assert "A run is cut at compile_timeout, 300 s by default." in description
    assert "1-6 minutes" not in description


async def test_it_says_the_compile_keeps_no_binary(app):
    description = await _description(app)
    assert "keeps no binary" in description
    assert "ivy_iut_test" not in description
