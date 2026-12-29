"""Tests for the argument that a code lens command reads from its params."""

from types import SimpleNamespace

from ivy_lsp.core.semantic.model import SemanticModel
from tests.helpers.lsp_commands import registered_handlers


async def _tag_asked_for(params):
    """The tag ``ivy.showRfcDetails`` looks up for *params*, or None when it has none.

    The model holds no tag, so the reply names the one that was looked up.
    """
    server, handlers, _ = registered_handlers()
    server.semantic_model = SemanticModel()
    reply = await handlers["ivy.showRfcDetails"](params)
    if reply == {"error": "No RFC tag provided"}:
        return None
    before, tag, after = reply["error"].split("'")
    assert (before, after) == ("RFC tag ", " not found")
    return tag


class TestExtractParam:
    """Tests for the command argument covering all input formats."""

    async def test_flat_list(self):
        assert await _tag_asked_for(["rfc9000:4.1"]) == "rfc9000:4.1"

    async def test_nested_list(self):
        params = [["rfc9000:4.1", "file:///a.ivy"]]
        assert await _tag_asked_for(params) == "rfc9000:4.1"

    async def test_dict(self):
        assert await _tag_asked_for({"tag": "rfc9000:4.1"}) == "rfc9000:4.1"

    async def test_dict_missing_key(self):
        assert await _tag_asked_for({"other": "val"}) is None

    async def test_object_with_arguments(self):
        params = SimpleNamespace(arguments=["rfc9000:4.1"])
        assert await _tag_asked_for(params) == "rfc9000:4.1"

    async def test_object_with_nested_arguments(self):
        params = SimpleNamespace(arguments=[["rfc9000:4.1", "extra"]])
        assert await _tag_asked_for(params) == "rfc9000:4.1"

    async def test_none_returns_none(self):
        assert await _tag_asked_for(None) is None

    async def test_empty_list_returns_none(self):
        assert await _tag_asked_for([]) is None

    async def test_empty_nested_list(self):
        assert await _tag_asked_for([[]]) is None

    async def test_non_string_value_returns_none(self):
        """Non-string values should be rejected."""
        assert await _tag_asked_for([42]) is None

    async def test_non_string_dict_value_returns_none(self):
        assert await _tag_asked_for({"tag": 42}) is None

    async def test_non_string_nested_returns_none(self):
        assert await _tag_asked_for([[42, "extra"]]) is None
