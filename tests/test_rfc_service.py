# tests/test_rfc_service.py
"""Tests for the RfcService facade."""

import hashlib
import json
import os
import tempfile
from unittest.mock import patch

import pytest

from ivy_lsp.core.rfc.fetcher import UnknownSourceError
from ivy_lsp.core.rfc.service import RFC_OFFLINE_REFUSAL, RfcOfflineError, RfcService
from ivy_lsp.core.rfc.types import RfcDocument
from ivy_lsp.infra.config import reset_config
from tests.helpers.fake_urlopen import URLOPEN, respond_with
from tests.helpers.mcp_helpers import extract_text, get_mcp_app

SAMPLE_RFC_TEXT = """\
Network Working Group                                         Y. Rekhter
Request for Comments: 4271                                      T. Li


         A Border Gateway Protocol 4 (BGP-4)

Status of this Memo

   This document specifies an Internet standards track protocol.

1.  Introduction

   The Border Gateway Protocol (BGP) is an inter-Autonomous System
   routing protocol.

2.  Summary of Operation

   BGP peers MUST use TCP as the transport protocol.

3.  Message Formats

3.1.  Message Header Format

   Each message has a fixed-size header.  See Section 2 for context.
   Implementations SHOULD follow [RFC1771] guidelines.
"""


class TestRfcServiceGetRfc:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.service = RfcService(cache_dir=self.tmpdir)

    @pytest.mark.asyncio
    async def test_get_rfc_full(self):
        with patch("ivy_lsp.core.rfc.service.fetch_rfc") as mock_fetch:
            from ivy_lsp.core.rfc.fetcher import FetchResult

            mock_fetch.return_value = FetchResult(
                text=SAMPLE_RFC_TEXT,
                source="https://rfc-editor.org/rfc/rfc4271.txt",
                content_hash="abc123",
            )
            doc = await self.service.get_rfc("4271", format="full")

        assert isinstance(doc, RfcDocument)
        assert doc.number == "rfc4271"
        assert len(doc.sections) > 0

    @pytest.mark.asyncio
    async def test_get_rfc_metadata(self):
        with patch("ivy_lsp.core.rfc.service.fetch_rfc") as mock_fetch:
            from ivy_lsp.core.rfc.fetcher import FetchResult

            mock_fetch.return_value = FetchResult(
                text=SAMPLE_RFC_TEXT,
                source="https://rfc-editor.org/rfc/rfc4271.txt",
                content_hash="abc123",
            )
            doc = await self.service.get_rfc("4271", format="metadata")

        assert doc.number == "rfc4271"
        assert doc.sections == []

    @pytest.mark.asyncio
    async def test_get_rfc_sections_toc(self):
        with patch("ivy_lsp.core.rfc.service.fetch_rfc") as mock_fetch:
            from ivy_lsp.core.rfc.fetcher import FetchResult

            mock_fetch.return_value = FetchResult(
                text=SAMPLE_RFC_TEXT,
                source="https://rfc-editor.org/rfc/rfc4271.txt",
                content_hash="abc123",
            )
            doc = await self.service.get_rfc("4271", format="sections")

        assert len(doc.sections) > 0
        for s in doc.sections:
            assert s.text == ""


class TestRfcServiceLocalCache:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.local_dir = tempfile.mkdtemp()
        self.service = RfcService(cache_dir=self.tmpdir, local_dir=self.local_dir)

    @pytest.mark.asyncio
    async def test_local_file_used_first(self):
        local_path = os.path.join(self.local_dir, "rfc4271.txt")
        with open(local_path, "w") as f:
            f.write(SAMPLE_RFC_TEXT)

        with patch("ivy_lsp.core.rfc.service.fetch_rfc") as mock_fetch:
            doc = await self.service.get_rfc("4271")
            mock_fetch.assert_not_called()

        assert doc.number == "rfc4271"


DRAFT = "draft-ietf-quic-transport-34"
URL = "https://example.com/specs/rfc.txt"


def _must_not_fetch(*_args, **_kwargs):
    pytest.fail("a network fetch was attempted")


def _age_text_on_disk(cache_dir: str, rfc_id: str, seconds: float = 7200) -> None:
    """Move a cached text's fetch time into the past, in the file the cache wrote."""
    path = os.path.join(cache_dir, rfc_id, "meta.json")
    with open(path) as f:
        meta = json.load(f)
    meta["fetch_time"] -= seconds
    with open(path, "w") as f:
        json.dump(meta, f)


async def _cache_then_age(cache_dir: str, source: str = "4271") -> None:
    """Fetch *source* through an online service, then age every cached text."""
    with patch(URLOPEN, side_effect=respond_with(SAMPLE_RFC_TEXT)):
        await RfcService(cache_dir=cache_dir).fetch_source(source)
    for rfc_id in os.listdir(cache_dir):
        _age_text_on_disk(cache_dir, rfc_id)


class TestRfcOfflineMode:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.offline = RfcService(cache_dir=self.tmpdir, offline=True)

    def test_the_refusal_names_the_mode_and_holds_no_double_quote(self):
        assert RFC_OFFLINE_REFUSAL == (
            "RFC offline mode is on, so nothing is fetched from the network; "
            "only an RFC already in the cache or a local file is served, and "
            "search is unavailable."
        )
        assert '"' not in RFC_OFFLINE_REFUSAL
        assert str(RfcOfflineError()) == RFC_OFFLINE_REFUSAL

    @pytest.mark.asyncio
    async def test_aged_text_is_served(self):
        await _cache_then_age(self.tmpdir)
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            doc = await self.offline.get_rfc("4271")
        network.assert_not_called()
        assert doc.number == "rfc4271"
        assert len(doc.sections) > 0

    @pytest.mark.asyncio
    async def test_aged_text_is_a_miss_online(self):
        await _cache_then_age(self.tmpdir)
        online = RfcService(cache_dir=self.tmpdir)
        with patch(URLOPEN, side_effect=respond_with(SAMPLE_RFC_TEXT)) as network:
            await online.get_rfc("4271")
        assert network.call_count == 1

    @pytest.mark.asyncio
    async def test_miss_raises_the_refusal(self):
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            with pytest.raises(RfcOfflineError) as refused:
                await self.offline.get_rfc("4271")
        network.assert_not_called()
        assert str(refused.value) == RFC_OFFLINE_REFUSAL

    @pytest.mark.asyncio
    async def test_a_name_of_no_document_is_not_blamed_on_the_mode(self):
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            with pytest.raises(UnknownSourceError):
                await self.offline.get_rfc("nosuch")
        network.assert_not_called()

    @pytest.mark.asyncio
    async def test_metadata_miss_raises_the_refusal(self):
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            with pytest.raises(RfcOfflineError):
                await self.offline.get_rfc_metadata("4271")
        network.assert_not_called()

    @pytest.mark.asyncio
    async def test_search_raises_the_refusal(self):
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            with pytest.raises(RfcOfflineError):
                await self.offline.search("BGP")
        network.assert_not_called()


class TestFetchSource:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.service = RfcService(cache_dir=self.tmpdir)
        self.offline = RfcService(cache_dir=self.tmpdir, offline=True)

    @pytest.mark.asyncio
    async def test_number_is_fetched_once_then_read_from_the_disk_cache(self):
        with patch(URLOPEN, side_effect=respond_with(SAMPLE_RFC_TEXT)) as network:
            first = await self.service.fetch_source("4271")
            again = await RfcService(cache_dir=self.tmpdir).fetch_source("RFC4271")
        assert network.call_count == 1
        assert first.text == again.text == SAMPLE_RFC_TEXT
        assert first.source == "https://www.rfc-editor.org/rfc/rfc4271.txt"
        assert (
            first.content_hash == hashlib.sha256(SAMPLE_RFC_TEXT.encode()).hexdigest()
        )
        assert again.content_hash == first.content_hash
        assert (first.cached, again.cached) == (False, True)

    @pytest.mark.asyncio
    async def test_number_shares_its_entry_with_get_rfc(self):
        with patch(URLOPEN, side_effect=respond_with(SAMPLE_RFC_TEXT)) as network:
            await self.service.get_rfc("4271")
            result = await RfcService(cache_dir=self.tmpdir).fetch_source("4271")
        assert network.call_count == 1
        assert result.text == SAMPLE_RFC_TEXT

    @pytest.mark.asyncio
    async def test_draft_is_cached_under_its_name(self):
        with patch(URLOPEN, side_effect=respond_with(SAMPLE_RFC_TEXT)) as network:
            result = await self.service.fetch_source(DRAFT)
            await RfcService(cache_dir=self.tmpdir).fetch_source(DRAFT)
        assert network.call_count == 1
        assert result.source == f"https://www.ietf.org/archive/id/{DRAFT}.txt"
        assert os.listdir(self.tmpdir) == [DRAFT]

    @pytest.mark.asyncio
    async def test_url_is_cached_under_a_key_with_no_path_in_it(self):
        with patch(URLOPEN, side_effect=respond_with(SAMPLE_RFC_TEXT)) as network:
            result = await self.service.fetch_source(URL)
            await RfcService(cache_dir=self.tmpdir).fetch_source(URL)
        assert network.call_count == 1
        assert result.source == URL
        (entry,) = os.listdir(self.tmpdir)
        assert entry.startswith("url-")
        with open(os.path.join(self.tmpdir, entry, "meta.json")) as f:
            assert json.load(f)["source"] == URL

    @pytest.mark.asyncio
    async def test_two_urls_get_two_entries(self):
        with patch(URLOPEN, side_effect=respond_with(SAMPLE_RFC_TEXT)):
            await self.service.fetch_source(URL)
            await self.service.fetch_source(URL + "?v=2")
        assert len(os.listdir(self.tmpdir)) == 2

    @pytest.mark.asyncio
    async def test_local_path_is_read_from_disk_with_the_mode_on(self, tmp_path):
        local = tmp_path / "rfc.txt"
        local.write_text("first text")
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            first = await self.offline.fetch_source(str(local))
            local.write_text("second text")
            second = await self.offline.fetch_source(str(local))
        network.assert_not_called()
        assert first.text == "first text"
        assert first.source == str(local)
        assert second.text == "second text"
        assert os.listdir(self.tmpdir) == []

    @pytest.mark.asyncio
    async def test_local_directory_is_read_before_the_cache(self, tmp_path):
        (tmp_path / "rfc4271.txt").write_text("local directory text")
        service = RfcService(cache_dir=self.tmpdir, local_dir=tmp_path, offline=True)
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            result = await service.fetch_source("4271")
        network.assert_not_called()
        assert result.text == "local directory text"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("source", ["4271", DRAFT, URL])
    async def test_offline_serves_an_aged_entry(self, source):
        await _cache_then_age(self.tmpdir, source)
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            result = await self.offline.fetch_source(source)
        network.assert_not_called()
        assert result.text == SAMPLE_RFC_TEXT
        assert result.cached is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize("source", ["4271", DRAFT, URL])
    async def test_offline_miss_raises_the_refusal(self, source):
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            with pytest.raises(RfcOfflineError):
                await self.offline.fetch_source(source)
        network.assert_not_called()
        assert os.listdir(self.tmpdir) == []


class TestFetchFresh:
    """The path for a check that compares the source as it is now."""

    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.service = RfcService(cache_dir=self.tmpdir)
        self.offline = RfcService(cache_dir=self.tmpdir, offline=True)

    @pytest.mark.asyncio
    async def test_online_fetch_reads_and_writes_no_cache(self):
        with patch(URLOPEN, side_effect=respond_with(SAMPLE_RFC_TEXT)):
            await self.service.fetch_source("4271")
        with patch(URLOPEN, side_effect=respond_with("a newer text")) as network:
            fresh = await self.service.fetch_fresh("4271")
        assert network.call_count == 1
        assert fresh.text == "a newer text"
        # The cached text is still the one fetch_source stored.
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            cached = await self.service.fetch_source("4271")
        network.assert_not_called()
        assert cached.text == SAMPLE_RFC_TEXT

    @pytest.mark.asyncio
    async def test_offline_refuses_although_the_text_is_cached(self):
        await _cache_then_age(self.tmpdir, "4271")
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            with pytest.raises(RfcOfflineError):
                await self.offline.fetch_fresh("4271")
        network.assert_not_called()

    @pytest.mark.asyncio
    async def test_offline_local_path_is_read(self, tmp_path):
        local = tmp_path / "rfc.txt"
        local.write_text("local text")
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            result = await self.offline.fetch_fresh(str(local))
        network.assert_not_called()
        assert result.text == "local text"

    @pytest.mark.asyncio
    async def test_online_record_is_fetched_although_one_is_cached(self):
        with patch(
            URLOPEN,
            side_effect=respond_with(json.dumps({"status": "PROPOSED STANDARD"})),
        ):
            await self.service.get_rfc_metadata("4271")
        with patch(
            URLOPEN, side_effect=respond_with(json.dumps({"status": "HISTORIC"}))
        ) as network:
            record = await self.service.fetch_fresh_record("4271")
        assert network.call_count == 1
        assert record == {"status": "HISTORIC"}

    @pytest.mark.asyncio
    async def test_offline_record_is_refused(self):
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            with pytest.raises(RfcOfflineError):
                await self.offline.fetch_fresh_record("4271")
        network.assert_not_called()


#: The sample under a heading line the parser reads the RFC's number from.
NUMBERED_RFC_TEXT = f"RFC 4271 BGP-4\n\n{SAMPLE_RFC_TEXT}"


class TestTextInHand:
    """Parsing a text the caller already holds needs no service instance."""

    def test_a_text_is_parsed_into_its_number_and_sections(self):
        parsed = RfcService.parse_text(NUMBERED_RFC_TEXT)
        assert parsed.rfc_number == "4271"
        assert [s.number for s in parsed.sections] == ["1", "2", "3", "3.1"]

    def test_a_bare_snippet_has_no_section(self):
        assert RfcService.parse_text("The sender MUST send data.").sections == []

    def test_a_requested_section_brings_its_subsections_only(self):
        parsed = RfcService.parse_text(SAMPLE_RFC_TEXT)
        text = RfcService.section_text(parsed, ["3"])
        assert "Each message has a fixed-size header." in text
        assert "BGP peers MUST use TCP" not in text

    def test_no_matching_section_is_the_empty_text(self):
        parsed = RfcService.parse_text(SAMPLE_RFC_TEXT)
        assert RfcService.section_text(parsed, ["9"]) == ""


class TestRequirementExtractionParsesThroughTheService:
    """``ivy_extract_requirements`` reaches the parsers through the service."""

    @staticmethod
    async def _extract(root, **arguments) -> dict:
        reset_config()
        app = get_mcp_app(str(root))
        with patch(URLOPEN, side_effect=_must_not_fetch):
            result = await app.call_tool("ivy_extract_requirements", arguments)
        return json.loads(extract_text(result))

    @pytest.mark.asyncio
    async def test_a_source_is_cut_to_the_requested_sections(self, tmp_path):
        local = tmp_path / "rfc.txt"
        local.write_text(NUMBERED_RFC_TEXT)
        whole = await self._extract(tmp_path, rfc_source=str(local))
        cut = await self._extract(tmp_path, rfc_source=str(local), sections="2, 9")
        assert [r["id"] for r in whole["requirements"]] == [
            "rfc4271:2",
            "rfc4271:3.1",
        ]
        assert [r["text"] for r in cut["requirements"]] == [
            "BGP peers MUST use TCP as the transport protocol."
        ]

    @pytest.mark.asyncio
    async def test_a_source_is_parsed_and_cut_by_the_service(self, tmp_path):
        local = tmp_path / "rfc.txt"
        local.write_text(NUMBERED_RFC_TEXT)
        parsed = patch.object(
            RfcService, "parse_text", side_effect=RfcService.parse_text
        )
        cut = patch.object(RfcService, "section_text", return_value="A peer MAY wait.")
        with parsed as parse, cut as section_text:
            payload = await self._extract(
                tmp_path, rfc_source=str(local), sections="2, 9"
            )
        assert parse.call_args_list[0].args == (NUMBERED_RFC_TEXT,)
        assert section_text.call_args.args[1] == ["2", "9"]
        assert [r["keyword"] for r in payload["requirements"]] == ["MAY"]

    @pytest.mark.asyncio
    async def test_a_given_text_is_parsed_by_the_service(self, tmp_path):
        snippet = "The sender MUST send data."
        with patch.object(
            RfcService, "parse_text", side_effect=RfcService.parse_text
        ) as parse:
            payload = await self._extract(tmp_path, rfc_text=snippet)
        parse.assert_called_once_with(snippet)
        assert payload["total"] == 1
