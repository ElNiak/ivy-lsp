# tests/test_rfc_search.py
"""Tests for IETF Datatracker search client."""

import json
from http.client import IncompleteRead
from unittest.mock import patch

import pytest

from ivy_lsp.core.rfc.fetcher import FetchError
from ivy_lsp.core.rfc.search import DataTrackerClient
from ivy_lsp.core.rfc.types import RfcSearchResult
from tests.helpers.fake_urlopen import URLOPEN, respond_with

MOCK_RESPONSE = {
    "meta": {"total_count": 2},
    "objects": [
        {
            "name": "rfc4271",
            "title": "A Border Gateway Protocol 4 (BGP-4)",
            "time": "2006-01-01T00:00:00",
            "std_level": "/api/v1/name/stdlevelname/ps/",
            "abstract": "This document discusses the Border Gateway Protocol.",
        },
        {
            "name": "rfc4456",
            "title": "BGP Route Reflection",
            "time": "2006-04-01T00:00:00",
            "std_level": "/api/v1/name/stdlevelname/ps/",
            "abstract": "Route reflection for BGP.",
        },
    ],
}


class TestDataTrackerClient:
    def setup_method(self):
        self.client = DataTrackerClient()

    @pytest.mark.asyncio
    async def test_search_parses_results(self):
        with patch(URLOPEN, side_effect=respond_with(json.dumps(MOCK_RESPONSE))):
            results = await self.client.search("BGP", limit=5)

        assert len(results) == 2
        assert isinstance(results[0], RfcSearchResult)
        assert results[0].number == "rfc4271"
        assert results[0].title == "A Border Gateway Protocol 4 (BGP-4)"

    @pytest.mark.asyncio
    async def test_search_asks_the_datatracker_over_https(self):
        body = json.dumps(MOCK_RESPONSE)
        with patch(URLOPEN, side_effect=respond_with(body)) as network:
            await self.client.search("ftp://example.com/x")

        network.assert_called_once()
        request = network.call_args.args[0]
        assert request.full_url.startswith("https://datatracker.ietf.org/")
        assert request.get_header("Accept") == "application/json"

    @pytest.mark.asyncio
    async def test_a_search_waits_for_a_silent_host_only_so_long(self):
        body = json.dumps(MOCK_RESPONSE)
        with patch(URLOPEN, side_effect=respond_with(body)) as network:
            await self.client.search("BGP")

        assert network.call_args.kwargs["timeout"] > 0

    @pytest.mark.asyncio
    async def test_search_empty_results(self):
        empty_response = {"meta": {"total_count": 0}, "objects": []}
        with patch(URLOPEN, side_effect=respond_with(json.dumps(empty_response))):
            results = await self.client.search("nonexistent_xyz")

        assert results == []

    @pytest.mark.asyncio
    async def test_search_caches_results(self):
        with patch(
            URLOPEN, side_effect=respond_with(json.dumps(MOCK_RESPONSE))
        ) as mock_fetch:
            await self.client.search("BGP", limit=5)
            results = await self.client.search("BGP", limit=5)

        # Second call should hit cache, so only one HTTP call
        assert mock_fetch.call_count == 1
        assert len(results) == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "answer",
        [
            OSError("Connection refused"),
            IncompleteRead(b"half"),
            respond_with("<html>maintenance</html>"),
            respond_with(b"\xff\xfe"),
            respond_with("[]"),
            respond_with('{"error": "down"}'),
            respond_with('{"objects": null}'),
            respond_with('{"objects": {}}'),
            respond_with('{"objects": [{"name": "rfc4271"}, 1]}'),
        ],
        ids=[
            "no-network",
            "a-cut-answer",
            "no-json",
            "no-text",
            "no-json-object",
            "no-objects",
            "null-for-the-objects",
            "one-object-for-the-list",
            "a-list-that-holds-a-number",
        ],
    )
    async def test_a_search_with_no_answer_to_read_is_no_empty_result(self, answer):
        with patch(URLOPEN, side_effect=answer):
            with pytest.raises(FetchError, match="Datatracker"):
                await self.client.search("BGP")

    @pytest.mark.asyncio
    async def test_a_failed_search_is_asked_again(self):
        with patch(URLOPEN, side_effect=OSError("Connection refused")):
            with pytest.raises(FetchError):
                await self.client.search("BGP")
        with patch(URLOPEN, side_effect=respond_with(json.dumps(MOCK_RESPONSE))):
            assert len(await self.client.search("BGP")) == 2

    async def _found(self, **fields):
        """The one result of a search the network answers with *fields*."""
        body = json.dumps({"objects": [fields]})
        with patch(URLOPEN, side_effect=respond_with(body)):
            (result,) = await self.client.search("BGP")
        return result

    @pytest.mark.asyncio
    async def test_a_null_field_of_a_result_reads_as_an_absent_one(self):
        fields = ("name", "title", "time", "std_level", "abstract")

        nulls = await self._found(**dict.fromkeys(fields))

        assert nulls == RfcSearchResult("", "", "", "Unknown", "")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("name", "number"),
        [("rfc4271", "rfc4271"), ("RFC 9000", "rfc9000")],
        ids=["datatracker-name", "written-name"],
    )
    async def test_a_result_gives_its_number_in_one_form(self, name, number):
        assert (await self._found(name=name)).number == number

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("level", "status"),
        [
            ("/api/v1/name/stdlevelname/ps/", "Proposed Standard"),
            ("unknown", "unknown"),
        ],
        ids=["a-level-it-knows", "any-other-text"],
    )
    async def test_a_result_names_its_standard_level(self, level, status):
        assert (await self._found(name="rfc4271", std_level=level)).status == status
