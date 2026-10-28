"""Tests for ``ivy_rfc(format="metadata")`` and the un-offered-mode rule.

Pins ticket 13 ruling 1 (via engine-landing 46: metadata from the RFC Editor
record), ruling 4 (a ``format`` the tool cannot perform is refused), and
ticket 16 ruling 1 (no silent broad handler in a file the landing touches).
Hermetic: every fetch is patched, no test reaches the network.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ivy_lsp.core.rfc.cache import RfcCache
from ivy_lsp.core.rfc.fetcher import FetchError
from ivy_lsp.core.rfc.service import RFC_OFFLINE_REFUSAL, RfcService
from ivy_lsp.core.rfc.staleness import check_staleness
from ivy_lsp.mcp.tools.rfc_tools import _rfc_get_impl
from tests._silent_handlers import find_silent_broad_handlers
from tests.helpers.fake_urlopen import URLOPEN, requested_url, respond_with
from tests.helpers.mcp_helpers import get_mcp_app

RECORD = {
    "doc_id": "RFC4271",
    "title": "A Border Gateway Protocol 4 (BGP-4)",
    "authors": ["Y. Rekhter, Ed.", "T. Li, Ed.", "S. Hares, Ed."],
    "pub_date": "January 2006",
    "status": "DRAFT STANDARD",
    "obsoletes": ["RFC1771"],
    "updates": [],
    "obsoleted_by": [],
    "updated_by": ["RFC6286"],
    "errata_url": "https://www.rfc-editor.org/errata/rfc4271",
}

EXPECTED_METADATA = {
    "authors": ["Y. Rekhter, Ed.", "T. Li, Ed.", "S. Hares, Ed."],
    "date": "January 2006",
    "status": "DRAFT STANDARD",
    "obsoletes": ["RFC1771"],
    "updates": [],
}

SERVICE_FETCH = "ivy_lsp.core.rfc.service.fetch_rfc_record"


def _ctx(service) -> SimpleNamespace:
    return SimpleNamespace(rfc_service=service)


def _must_not_fetch(*_args, **_kwargs):
    pytest.fail("fetch_rfc_record was called")


class TestMetadataPopulated:
    @pytest.mark.asyncio
    async def test_metadata_carries_the_five_record_fields(self, tmp_path):
        """Ticket 13 ruling 1 via engine-landing 46: real metadata, no stub note."""
        service = RfcService(cache_dir=str(tmp_path))
        with patch(SERVICE_FETCH, return_value=RECORD):
            result = await _rfc_get_impl("4271", "metadata", _ctx(service))

        assert result["status"] == "ok"
        assert result["number"] == "rfc4271"
        assert result["title"] == RECORD["title"]
        assert result["format"] == "metadata"
        assert result["metadata"] == EXPECTED_METADATA
        assert "note" not in result


def _stored_fetch_time(cache_dir, age_by: float = 0) -> float:
    """Read the record's stored fetch time, first moving it *age_by* seconds back."""
    path = cache_dir / "rfc4271" / "record.json"
    stored = json.loads(path.read_text())
    if age_by:
        stored["fetch_time"] -= age_by
        path.write_text(json.dumps(stored))
    return stored["fetch_time"]


def _as_result_writes_it(fetch_time: float) -> str:
    return datetime.fromtimestamp(fetch_time, tz=timezone.utc).isoformat(
        timespec="seconds"
    )


class TestRecordFetchDate:
    """A metadata result names when its record was fetched, online and offline."""

    @pytest.mark.asyncio
    async def test_online_result_names_the_fetch_date_beside_the_format(self, tmp_path):
        service = RfcService(cache_dir=str(tmp_path))
        with patch(SERVICE_FETCH, return_value=RECORD):
            result = await _rfc_get_impl("4271", "metadata", _ctx(service))

        fetched_at = result["record_fetched_at"]
        assert fetched_at == _as_result_writes_it(_stored_fetch_time(tmp_path))
        assert fetched_at.endswith("+00:00")
        assert "." not in fetched_at
        assert result["metadata"] == EXPECTED_METADATA

    @pytest.mark.asyncio
    async def test_cached_record_keeps_the_date_of_its_fetch(self, tmp_path):
        with patch(SERVICE_FETCH, return_value=RECORD):
            await _rfc_get_impl(
                "4271", "metadata", _ctx(RfcService(cache_dir=str(tmp_path)))
            )
        stored = _stored_fetch_time(tmp_path, age_by=600)

        service = RfcService(cache_dir=str(tmp_path))
        with patch(SERVICE_FETCH, side_effect=_must_not_fetch):
            from_disk = await _rfc_get_impl("4271", "metadata", _ctx(service))
            from_memory = await _rfc_get_impl("4271", "metadata", _ctx(service))
        assert from_disk["record_fetched_at"] == _as_result_writes_it(stored)
        assert from_memory["record_fetched_at"] == _as_result_writes_it(stored)

    @pytest.mark.asyncio
    async def test_aged_record_is_served_in_rfc_offline_mode_with_its_date(
        self, tmp_path
    ):
        with patch(SERVICE_FETCH, return_value=RECORD):
            await _rfc_get_impl(
                "4271", "metadata", _ctx(RfcService(cache_dir=str(tmp_path)))
            )
        stored = _stored_fetch_time(tmp_path, age_by=7200)

        offline = RfcService(cache_dir=str(tmp_path), offline=True)
        with patch(SERVICE_FETCH, side_effect=_must_not_fetch):
            result = await _rfc_get_impl("4271", "metadata", _ctx(offline))
        assert result["status"] == "ok"
        assert result["metadata"] == EXPECTED_METADATA
        assert result["record_fetched_at"] == _as_result_writes_it(stored)

    @pytest.mark.asyncio
    async def test_aged_record_is_fetched_again_online(self, tmp_path):
        with patch(SERVICE_FETCH, return_value=RECORD):
            await _rfc_get_impl(
                "4271", "metadata", _ctx(RfcService(cache_dir=str(tmp_path)))
            )
        aged = _stored_fetch_time(tmp_path, age_by=7200)

        online = RfcService(cache_dir=str(tmp_path))
        with patch(SERVICE_FETCH, return_value=RECORD) as fetch:
            result = await _rfc_get_impl("4271", "metadata", _ctx(online))
        assert fetch.call_count == 1
        assert _stored_fetch_time(tmp_path) > aged
        assert result["record_fetched_at"] == _as_result_writes_it(
            _stored_fetch_time(tmp_path)
        )


class TestMetadataUnavailable:
    @staticmethod
    def _assert_environment_missing(result):
        assert result["success"] is False
        assert "metadata" not in result
        assert result["outcome"]["status"] == "ERROR"
        assert result["outcome"]["reason"] == "environment_missing"

    @pytest.mark.asyncio
    async def test_offline_and_uncached_is_environment_missing(self, tmp_path):
        """Ticket 13 ruling 1 via engine-landing 46: never partial metadata."""
        service = RfcService(cache_dir=str(tmp_path), offline=True)
        with patch(SERVICE_FETCH, side_effect=_must_not_fetch):
            result = await _rfc_get_impl("4271", "metadata", _ctx(service))
        self._assert_environment_missing(result)
        assert result["message"] == RFC_OFFLINE_REFUSAL

    @pytest.mark.asyncio
    async def test_failed_fetch_is_environment_missing(self, tmp_path):
        """Ticket 13 ruling 1 via engine-landing 46: a failed fetch is an ERROR."""
        service = RfcService(cache_dir=str(tmp_path))
        with patch(SERVICE_FETCH, side_effect=FetchError("boom")):
            result = await _rfc_get_impl("4271", "metadata", _ctx(service))
        self._assert_environment_missing(result)


class TestRecordCacheTiers:
    @pytest.mark.asyncio
    async def test_memory_then_disk_then_text_miss(self, tmp_path):
        """Ticket 13 ruling 1 via engine-landing 46: a record tier beside the text tier."""
        service = RfcService(cache_dir=str(tmp_path))
        with patch(SERVICE_FETCH, return_value=RECORD):
            first = await _rfc_get_impl("4271", "metadata", _ctx(service))
        assert first["metadata"] == EXPECTED_METADATA

        # (a) memory tier on the same service
        with patch(SERVICE_FETCH, side_effect=FetchError("boom")):
            second = await _rfc_get_impl("4271", "metadata", _ctx(service))
        assert second["metadata"] == EXPECTED_METADATA

        # (b) disk tier on a new service over the same directory
        fresh = RfcService(cache_dir=str(tmp_path))
        with patch(SERVICE_FETCH, side_effect=FetchError("boom")):
            third = await _rfc_get_impl("4271", "metadata", _ctx(fresh))
        assert third["metadata"] == EXPECTED_METADATA
        assert (tmp_path / "rfc4271" / "record.json").exists()

        # (c) record.json alone is not a text hit
        assert RfcCache(cache_dir=str(tmp_path)).get("rfc4271") is None


class TestStalenessMetadata:
    """The RFC editor record check, seen through the staleness report."""

    @staticmethod
    async def _record_check(service: RfcService):
        return await check_staleness(
            "", "", rfc_number="4271", check_online=True, rfc_service=service
        )

    @pytest.mark.asyncio
    async def test_failure_returns_empty_and_warns(self, caplog):
        """Ticket 13 ruling 1 via engine-landing 46: the {} contract stays, now visible."""
        with patch(SERVICE_FETCH, side_effect=FetchError("boom")):
            with caplog.at_level(logging.DEBUG, logger="ivy_lsp.core.rfc.staleness"):
                report = await self._record_check(RfcService())
        warnings = [
            r
            for r in caplog.records
            if r.name == "ivy_lsp.core.rfc.staleness" and r.levelno >= logging.WARNING
        ]
        assert warnings
        # An empty selection, not a failed check: nothing is selected and no
        # line says the check could not run.
        assert report.checked_online is True
        assert not report.is_stale
        assert (report.obsoleted_by, report.updated_by, report.errata_ids) == (
            "",
            "",
            [],
        )
        assert not any("Could not check RFC editor metadata" in i for i in report.info)

    @pytest.mark.asyncio
    async def test_a_failed_record_fetch_is_no_answer(self):
        """The report's empty selection stays; only record_answered tells it apart."""
        with patch(SERVICE_FETCH, side_effect=FetchError("boom")):
            report = await self._record_check(RfcService())
        assert report.checked_online is True
        assert report.record_answered is False

    @pytest.mark.asyncio
    async def test_a_returned_record_is_an_answer(self):
        with patch(SERVICE_FETCH, return_value={}):
            report = await self._record_check(RfcService())
        assert report.record_answered is True
        assert (report.obsoleted_by, report.updated_by, report.errata_ids) == (
            "",
            "",
            [],
        )

    @pytest.mark.asyncio
    async def test_success_keeps_the_same_selection(self):
        """Ticket 13 ruling 1 via engine-landing 46: same selection as before."""
        with patch(SERVICE_FETCH, return_value=RECORD):
            report = await self._record_check(RfcService())
        assert report.obsoleted_by == ""
        assert not report.is_stale
        assert "RFC6286" in report.updated_by
        assert report.errata_ids == ["https://www.rfc-editor.org/errata/rfc4271"]

    @pytest.mark.asyncio
    async def test_refusal_is_raised_not_turned_into_an_empty_selection(self):
        with patch(SERVICE_FETCH, side_effect=_must_not_fetch) as fetch:
            report = await self._record_check(RfcService(offline=True))
        fetch.assert_not_called()
        assert report.checked_online is False
        assert (
            f"Could not check RFC editor metadata: {RFC_OFFLINE_REFUSAL}" in report.info
        )


class TestFetchRfcRecord:
    def test_returns_dict_from_the_record_url(self):
        """Ticket 13 ruling 1 via engine-landing 46: one raw record fetch."""
        from ivy_lsp.core.rfc.fetcher import fetch_rfc_record

        with patch(URLOPEN, side_effect=respond_with(json.dumps(RECORD))) as network:
            assert fetch_rfc_record("4271") == RECORD
        network.assert_called_once()
        assert requested_url(network) == "https://www.rfc-editor.org/rfc/rfc4271.json"

    def test_invalid_json_raises_fetch_error(self):
        """Ticket 13 ruling 1 via engine-landing 46: a bad body is a FetchError."""
        from ivy_lsp.core.rfc.fetcher import fetch_rfc_record

        with patch(URLOPEN, side_effect=respond_with("<html>")):
            with pytest.raises(FetchError):
                fetch_rfc_record("4271")


class TestFormatRefusal:
    @pytest.mark.asyncio
    async def test_schema_offers_exactly_three_formats(self, tmp_path):
        """Ruling 4: the input schema enumerates the formats the tool can perform."""
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        tools = {t.name: t for t in await mcp.list_tools()}
        prop = tools["ivy_rfc"].inputSchema["properties"]["format"]
        values = set(prop.get("enum") or [])
        for branch in prop.get("anyOf", []):
            values |= set(branch.get("enum") or [])
        assert values == {"full", "metadata", "sections"}

    @pytest.mark.asyncio
    async def test_mcp_path_refuses_unoffered_format(self, tmp_path):
        """Ruling 4: FastMCP refuses a format outside the enum before the handler."""
        import mcp.server.fastmcp.exceptions as mcp_exc

        mcp = get_mcp_app(workspace_root=str(tmp_path))
        with pytest.raises(mcp_exc.ToolError, match="format"):
            await mcp.call_tool(
                "ivy_rfc", {"mode": "get", "number": "4271", "format": "toc"}
            )

    @pytest.mark.asyncio
    async def test_format_refusal_precedes_service_guard(self):
        """Ruling 4: the format check runs ahead of the service-not-initialized guard."""
        result = await _rfc_get_impl("4271", "toc", _ctx(None))
        assert result["success"] is False
        assert "'format'" in result["message"]
        assert "RFC service not initialized" not in result["message"]


class TestNoSilentBroadHandlers:
    """Ticket 16 ruling 1: no silent broad ``except`` in a file 11 touches."""

    @pytest.mark.parametrize(
        "relpath",
        [
            ("mcp", "tools", "rfc_tools.py"),
            ("core", "rfc", "staleness.py"),
            ("core", "rfc", "fetcher.py"),
            ("core", "rfc", "service.py"),
            ("core", "rfc", "cache.py"),
            ("core", "rfc", "manifest_texts.py"),
            ("mcp", "tools", "workspace.py"),
        ],
        ids=[
            "rfc_tools.py",
            "staleness.py",
            "fetcher.py",
            "service.py",
            "cache.py",
            "manifest_texts.py",
            "workspace.py",
        ],
    )
    def test_file_has_no_silent_broad_handlers(self, relpath):
        path = os.path.join(os.path.dirname(__file__), "..", "ivy_lsp", *relpath)
        assert find_silent_broad_handlers(path) == []
