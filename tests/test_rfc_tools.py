"""Tests for RFC MCP tools."""

import tempfile
from unittest.mock import patch
from urllib.error import URLError

import pytest

from ivy_lsp.core.rfc.fetcher import FetchResult
from ivy_lsp.core.rfc.service import RFC_OFFLINE_REFUSAL, RfcService
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import create_mcp_app
from tests.helpers.fake_urlopen import URLOPEN, respond_with
from tests.helpers.rfc_tool import rfc_reply

SAMPLE_RFC_TEXT = """\
Network Working Group                                         Y. Rekhter
Request for Comments: 4271


         A Border Gateway Protocol 4 (BGP-4)

1.  Introduction

   The Border Gateway Protocol is inter-AS routing.

2.  Summary

   Peers MUST use TCP.  See Section 1 for background.
   Implementations SHOULD validate all fields.

3.  Messages

   Each message has a header.
"""


class TestIvyRfcGetTool:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.service = RfcService(cache_dir=self.tmpdir)

    @pytest.mark.asyncio
    async def test_get_full(self):
        with patch("ivy_lsp.core.rfc.service.fetch_rfc") as mock_fetch:
            mock_fetch.return_value = FetchResult(
                text=SAMPLE_RFC_TEXT,
                source="https://rfc-editor.org/rfc/rfc4271.txt",
                content_hash="abc",
            )
            doc = await self.service.get_rfc("4271", format="full")
        assert doc.number == "rfc4271"
        assert len(doc.sections) >= 3

    @pytest.mark.asyncio
    async def test_get_sections_toc(self):
        with patch("ivy_lsp.core.rfc.service.fetch_rfc") as mock_fetch:
            mock_fetch.return_value = FetchResult(
                text=SAMPLE_RFC_TEXT,
                source="https://rfc-editor.org/rfc/rfc4271.txt",
                content_hash="abc",
            )
            doc = await self.service.get_rfc("4271", format="sections")
        for s in doc.sections:
            assert s.text == ""


class TestIvyRfcSectionTool:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.service = RfcService(cache_dir=self.tmpdir)

    @pytest.mark.asyncio
    async def test_section_with_analysis(self):
        with patch("ivy_lsp.core.rfc.service.fetch_rfc") as mock_fetch:
            mock_fetch.return_value = FetchResult(
                text=SAMPLE_RFC_TEXT,
                source="https://rfc-editor.org/rfc/rfc4271.txt",
                content_hash="abc",
            )
            doc = await self.service.get_rfc("4271", format="full")
            section = next(s for s in doc.sections if s.number == "2")
            stmts = self.service.extract_normative_statements(section, rfc="rfc4271")
            refs = self.service.extract_cross_references(section)

        assert len(stmts) >= 1
        assert any(s.keyword == "MUST" for s in stmts)
        assert any(r.target_section == "1" for r in refs)

    @pytest.mark.asyncio
    async def test_section_mode_serves_an_appendix_section(self):
        text = """\
Request for Comments: 9002

1.  Introduction

   Loss detection for QUIC.

Appendix A.  Loss Recovery Pseudocode

   The pseudocode follows.

A.1.  Tracking Sent Packets

   A sender MUST store every packet it sends.
"""
        with patch("ivy_lsp.core.rfc.service.fetch_rfc") as mock_fetch:
            mock_fetch.return_value = FetchResult(
                text=text,
                source="https://rfc-editor.org/rfc/rfc9002.txt",
                content_hash="abc",
            )
            result = await rfc_reply(
                self.service, mode="section", number="9002", section="A.1", analyze=True
            )
        assert result["status"] == "ok"
        assert result["section"] == "A.1"
        assert result["title"] == "Tracking Sent Packets"
        assert result["text"] == "A sender MUST store every packet it sends."
        assert any(s["keyword"] == "MUST" for s in result["normative_statements"])

    @pytest.mark.asyncio
    async def test_section_mode_serves_a_page_break_mid_sentence_as_one_line_break(
        self,
    ):
        text = """\
Request for Comments: 4271

1.  Introduction

   It is common for a single AS to




Rekhter, et al.             Standards Track                     [Page 1]
\f
RFC 4271                         BGP-4                      January 2006


   use several IGPs.

2.  Summary

   Next text.
"""
        with patch("ivy_lsp.core.rfc.service.fetch_rfc") as mock_fetch:
            mock_fetch.return_value = FetchResult(
                text=text,
                source="https://rfc-editor.org/rfc/rfc4271.txt",
                content_hash="abc",
            )
            result = await rfc_reply(
                self.service, mode="section", number="4271", section="1", analyze=False
            )
        assert result["text"] == "It is common for a single AS to\n   use several IGPs."

    @pytest.mark.asyncio
    async def test_section_mode_closes_a_split_the_rfc_writes_closed(self):
        # The RFC writes "Subcode" and never "sub-code" on one line, so the
        # split closes; the lookup ignores case.
        text = """\
Request for Comments: 4271

6.  Errors

   The error sub-
   code MUST be set.

7.  Codes

   Each Error Subcode is listed.
"""
        with patch("ivy_lsp.core.rfc.service.fetch_rfc") as mock_fetch:
            mock_fetch.return_value = FetchResult(
                text=text,
                source="https://rfc-editor.org/rfc/rfc4271.txt",
                content_hash="abc",
            )
            result = await rfc_reply(
                self.service, mode="section", number="4271", section="6", analyze=True
            )
        assert result["text"] == "The error subcode MUST be set."
        assert [s["text"] for s in result["normative_statements"]] == [
            "The error subcode MUST be set."
        ]


def _must_not_fetch(*_args, **_kwargs):
    pytest.fail("a network fetch was attempted")


def _assert_refused(result: dict) -> None:
    """The typed refusal of RFC offline mode, and nothing that reads as an answer."""
    assert result["success"] is False
    assert result["message"] == RFC_OFFLINE_REFUSAL
    assert result["outcome"]["tool"] == "ivy_rfc"
    assert result["outcome"]["status"] == "ERROR"
    assert result["outcome"]["reason"] == "environment_missing"
    assert result["outcome"]["detail"] == RFC_OFFLINE_REFUSAL
    for answer_key in ("results", "count", "sections", "text", "metadata"):
        assert answer_key not in result


class TestIvyRfcSearchTool:
    @pytest.mark.asyncio
    async def test_offline_search_is_the_typed_refusal(self):
        service = RfcService(offline=True)
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            result = await rfc_reply(service, mode="search", query="BGP", limit=10)
        network.assert_not_called()
        _assert_refused(result)

    @pytest.mark.asyncio
    async def test_a_search_the_network_does_not_answer_is_no_empty_result(self):
        with patch(URLOPEN, side_effect=URLError("no route to host")):
            result = await rfc_reply(RfcService(), mode="search", query="BGP")

        assert result["success"] is False
        assert "results" not in result
        outcome = result["outcome"]
        assert (outcome["status"], outcome["reason"]) == (
            "ERROR",
            "environment_missing",
        )
        assert "no route to host" in outcome["detail"]


class TestIvyRfcInOfflineMode:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.offline = RfcService(cache_dir=self.tmpdir, offline=True)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("fmt", ["full", "sections", "metadata"])
    async def test_get_miss_is_the_typed_refusal(self, fmt):
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            result = await rfc_reply(
                self.offline, mode="get", number="4271", format=fmt
            )
        network.assert_not_called()
        _assert_refused(result)

    @pytest.mark.asyncio
    async def test_section_miss_is_the_typed_refusal(self):
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            result = await rfc_reply(
                self.offline, mode="section", number="4271", section="2", analyze=True
            )
        network.assert_not_called()
        _assert_refused(result)

    @pytest.mark.asyncio
    async def test_cached_text_is_served_to_get_and_section(self):
        with patch(URLOPEN, side_effect=respond_with(SAMPLE_RFC_TEXT)):
            await RfcService(cache_dir=self.tmpdir).fetch_source("4271")
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            got = await rfc_reply(
                self.offline, mode="get", number="4271", format="full"
            )
            section = await rfc_reply(
                self.offline, mode="section", number="4271", section="2", analyze=True
            )
        network.assert_not_called()
        assert got["status"] == "ok"
        assert len(got["sections"]) >= 3
        assert section["status"] == "ok"
        assert "MUST" in section["text"]


def _assert_not_fetched(result: dict) -> None:
    """The refusal of a fetch that failed: a lack outside the server, by its cause."""
    assert result["success"] is False
    assert result["message"].startswith("Failed to fetch RFC 4271:")
    assert "no route to host" in result["message"]
    outcome = result["outcome"]
    assert (outcome["status"], outcome["reason"]) == ("ERROR", "environment_missing")
    assert outcome["detail"] == result["message"]


class TestIvyRfcOnlineFailure:
    """A fetch that fails online reads as one RFC offline mode refuses does."""

    def setup_method(self):
        self.service = RfcService(cache_dir=tempfile.mkdtemp())

    @pytest.mark.asyncio
    async def test_a_failed_get_names_what_the_environment_lacks(self):
        with patch(URLOPEN, side_effect=URLError("no route to host")):
            result = await rfc_reply(
                self.service, mode="get", number="4271", format="full"
            )
        _assert_not_fetched(result)

    @pytest.mark.asyncio
    async def test_a_failed_section_names_what_the_environment_lacks(self):
        with patch(URLOPEN, side_effect=URLError("no route to host")):
            result = await rfc_reply(
                self.service, mode="section", number="4271", section="2", analyze=True
            )
        _assert_not_fetched(result)


class TestIvyRfcDescription:
    @pytest.mark.asyncio
    async def test_description_states_what_rfc_offline_mode_does(self, tmp_path):
        app = create_mcp_app(ToolContext(root=str(tmp_path)))
        description = next(
            tool.description
            for tool in await app.list_tools()
            if tool.name == "ivy_rfc"
        )
        assert "RFC offline mode" in description
        assert "record_fetched_at" in description
        assert "environment_missing" in description


class TestToolMetadataRegistration:
    def test_rfc_tool_in_metadata(self):
        from ivy_lsp.mcp.tools import get_tool_metadata

        meta = get_tool_metadata("ivy_rfc")
        assert meta, "ivy_rfc not registered"
        assert meta["category"] == "rfc"
        assert meta["rendering"] == "raw"
        assert meta["tier"] == "fast"
