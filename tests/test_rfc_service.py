# tests/test_rfc_service.py
"""Tests for the RfcService facade."""

import hashlib
import json
import os
import tempfile
from unittest.mock import patch

import pytest

from ivy_lsp.core.rfc.service import RFC_OFFLINE_REFUSAL, RfcOfflineError, RfcService
from ivy_lsp.core.rfc.types import RfcDocument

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


class TestRfcServiceGetSection:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.service = RfcService(cache_dir=self.tmpdir)

    @pytest.mark.asyncio
    async def test_get_existing_section(self):
        with patch("ivy_lsp.core.rfc.service.fetch_rfc") as mock_fetch:
            from ivy_lsp.core.rfc.fetcher import FetchResult

            mock_fetch.return_value = FetchResult(
                text=SAMPLE_RFC_TEXT,
                source="https://rfc-editor.org/rfc/rfc4271.txt",
                content_hash="abc123",
            )
            section = await self.service.get_section("4271", "2")

        assert section is not None
        assert section.number == "2"
        assert "MUST" in section.text

    @pytest.mark.asyncio
    async def test_get_nonexistent_section(self):
        with patch("ivy_lsp.core.rfc.service.fetch_rfc") as mock_fetch:
            from ivy_lsp.core.rfc.fetcher import FetchResult

            mock_fetch.return_value = FetchResult(
                text=SAMPLE_RFC_TEXT,
                source="https://rfc-editor.org/rfc/rfc4271.txt",
                content_hash="abc123",
            )
            section = await self.service.get_section("4271", "99.9")

        assert section is None


class TestRfcServiceTagResolution:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.service = RfcService(cache_dir=self.tmpdir)

    @pytest.mark.asyncio
    async def test_resolve_tag(self):
        with patch("ivy_lsp.core.rfc.service.fetch_rfc") as mock_fetch:
            from ivy_lsp.core.rfc.fetcher import FetchResult

            mock_fetch.return_value = FetchResult(
                text=SAMPLE_RFC_TEXT,
                source="https://rfc-editor.org/rfc/rfc4271.txt",
                content_hash="abc123",
            )
            section = await self.service.resolve_tag_to_section("rfc4271:2")

        assert section is not None
        assert section.number == "2"

    @pytest.mark.asyncio
    async def test_resolve_invalid_tag(self):
        section = await self.service.resolve_tag_to_section("not-a-tag")
        assert section is None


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


# The fetcher's one network call (texts and records) and the search client's.
NETWORK = "ivy_lsp.core.rfc.fetcher._fetch_url"
SEARCH_NETWORK = "ivy_lsp.core.rfc.search._fetch_json"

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
    with patch(NETWORK, return_value=SAMPLE_RFC_TEXT):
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
        with patch(NETWORK, side_effect=_must_not_fetch):
            doc = await self.offline.get_rfc("4271")
        assert doc.number == "rfc4271"
        assert len(doc.sections) > 0

    @pytest.mark.asyncio
    async def test_aged_text_is_a_miss_online(self):
        await _cache_then_age(self.tmpdir)
        online = RfcService(cache_dir=self.tmpdir)
        with patch(NETWORK, return_value=SAMPLE_RFC_TEXT) as network:
            await online.get_rfc("4271")
        assert network.call_count == 1

    @pytest.mark.asyncio
    async def test_miss_raises_the_refusal(self):
        with patch(NETWORK, side_effect=_must_not_fetch):
            with pytest.raises(RfcOfflineError) as refused:
                await self.offline.get_rfc("4271")
        assert str(refused.value) == RFC_OFFLINE_REFUSAL

    @pytest.mark.asyncio
    async def test_metadata_miss_raises_the_refusal(self):
        with patch(NETWORK, side_effect=_must_not_fetch):
            with pytest.raises(RfcOfflineError):
                await self.offline.get_rfc_metadata("4271")

    @pytest.mark.asyncio
    async def test_search_raises_the_refusal(self):
        with patch(SEARCH_NETWORK, side_effect=_must_not_fetch):
            with pytest.raises(RfcOfflineError):
                await self.offline.search("BGP")

    @pytest.mark.asyncio
    async def test_a_refused_tag_resolves_to_no_section(self):
        with patch(NETWORK, side_effect=_must_not_fetch):
            assert await self.offline.resolve_tag_to_section("rfc4271:2") is None


class TestFetchSource:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.service = RfcService(cache_dir=self.tmpdir)
        self.offline = RfcService(cache_dir=self.tmpdir, offline=True)

    @pytest.mark.asyncio
    async def test_number_is_fetched_once_then_read_from_the_disk_cache(self):
        with patch(NETWORK, return_value=SAMPLE_RFC_TEXT) as network:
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
        with patch(NETWORK, return_value=SAMPLE_RFC_TEXT) as network:
            await self.service.get_rfc("4271")
            result = await RfcService(cache_dir=self.tmpdir).fetch_source("4271")
        assert network.call_count == 1
        assert result.text == SAMPLE_RFC_TEXT

    @pytest.mark.asyncio
    async def test_draft_is_cached_under_its_name(self):
        with patch(NETWORK, return_value=SAMPLE_RFC_TEXT) as network:
            result = await self.service.fetch_source(DRAFT)
            await RfcService(cache_dir=self.tmpdir).fetch_source(DRAFT)
        assert network.call_count == 1
        assert result.source == f"https://www.ietf.org/archive/id/{DRAFT}.txt"
        assert os.listdir(self.tmpdir) == [DRAFT]

    @pytest.mark.asyncio
    async def test_url_is_cached_under_a_key_with_no_path_in_it(self):
        with patch(NETWORK, return_value=SAMPLE_RFC_TEXT) as network:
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
        with patch(NETWORK, return_value=SAMPLE_RFC_TEXT):
            await self.service.fetch_source(URL)
            await self.service.fetch_source(URL + "?v=2")
        assert len(os.listdir(self.tmpdir)) == 2

    @pytest.mark.asyncio
    async def test_local_path_is_read_from_disk_with_the_mode_on(self, tmp_path):
        local = tmp_path / "rfc.txt"
        local.write_text("first text")
        with patch(NETWORK, side_effect=_must_not_fetch):
            first = await self.offline.fetch_source(str(local))
            local.write_text("second text")
            second = await self.offline.fetch_source(str(local))
        assert first.text == "first text"
        assert first.source == str(local)
        assert second.text == "second text"
        assert os.listdir(self.tmpdir) == []

    @pytest.mark.asyncio
    async def test_local_directory_is_read_before_the_cache(self, tmp_path):
        (tmp_path / "rfc4271.txt").write_text("local directory text")
        service = RfcService(cache_dir=self.tmpdir, local_dir=tmp_path, offline=True)
        with patch(NETWORK, side_effect=_must_not_fetch):
            result = await service.fetch_source("4271")
        assert result.text == "local directory text"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("source", ["4271", DRAFT, URL])
    async def test_offline_serves_an_aged_entry(self, source):
        await _cache_then_age(self.tmpdir, source)
        with patch(NETWORK, side_effect=_must_not_fetch):
            result = await self.offline.fetch_source(source)
        assert result.text == SAMPLE_RFC_TEXT
        assert result.cached is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize("source", ["4271", DRAFT, URL])
    async def test_offline_miss_raises_the_refusal(self, source):
        with patch(NETWORK, side_effect=_must_not_fetch):
            with pytest.raises(RfcOfflineError):
                await self.offline.fetch_source(source)
        assert os.listdir(self.tmpdir) == []


class TestFetchFresh:
    """The path for a check that compares the source as it is now."""

    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.service = RfcService(cache_dir=self.tmpdir)
        self.offline = RfcService(cache_dir=self.tmpdir, offline=True)

    @pytest.mark.asyncio
    async def test_online_fetch_reads_and_writes_no_cache(self):
        with patch(NETWORK, return_value=SAMPLE_RFC_TEXT):
            await self.service.fetch_source("4271")
        with patch(NETWORK, return_value="a newer text") as network:
            fresh = await self.service.fetch_fresh("4271")
        assert network.call_count == 1
        assert fresh.text == "a newer text"
        # The cached text is still the one fetch_source stored.
        with patch(NETWORK, side_effect=_must_not_fetch):
            cached = await self.service.fetch_source("4271")
        assert cached.text == SAMPLE_RFC_TEXT

    @pytest.mark.asyncio
    async def test_offline_refuses_although_the_text_is_cached(self):
        await _cache_then_age(self.tmpdir, "4271")
        with patch(NETWORK, side_effect=_must_not_fetch):
            with pytest.raises(RfcOfflineError):
                await self.offline.fetch_fresh("4271")

    @pytest.mark.asyncio
    async def test_offline_local_path_is_read(self, tmp_path):
        local = tmp_path / "rfc.txt"
        local.write_text("local text")
        with patch(NETWORK, side_effect=_must_not_fetch):
            result = await self.offline.fetch_fresh(str(local))
        assert result.text == "local text"

    @pytest.mark.asyncio
    async def test_online_record_is_fetched_although_one_is_cached(self):
        with patch(NETWORK, return_value=json.dumps({"status": "PROPOSED STANDARD"})):
            await self.service.get_rfc_metadata("4271")
        with patch(NETWORK, return_value=json.dumps({"status": "HISTORIC"})) as network:
            record = await self.service.fetch_fresh_record("4271")
        assert network.call_count == 1
        assert record == {"status": "HISTORIC"}

    @pytest.mark.asyncio
    async def test_offline_record_is_refused(self):
        with patch(NETWORK, side_effect=_must_not_fetch):
            with pytest.raises(RfcOfflineError):
                await self.offline.fetch_fresh_record("4271")
