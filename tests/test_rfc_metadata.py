"""Tests for ``ivy_rfc(format="metadata")`` and the un-offered-mode rule.

Pins ticket 13 ruling 1 (via engine-landing 46: metadata from the RFC Editor
record), ruling 4 (a ``format`` the tool cannot perform is refused), and
ticket 16 ruling 1 (no silent broad handler in a file the landing touches).
Hermetic: every fetch is patched, no test reaches the network.
"""

from __future__ import annotations

import logging
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ivy_lsp.core.rfc.cache import RfcCache
from ivy_lsp.core.rfc.fetcher import FetchError
from ivy_lsp.core.rfc.service import RfcService
from ivy_lsp.mcp.tools.rfc_tools import _rfc_get_impl
from tests._silent_handlers import find_silent_broad_handlers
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
STALENESS_FETCH = "ivy_lsp.core.rfc.staleness.fetch_rfc_record"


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
    def test_failure_returns_empty_and_warns(self, caplog):
        """Ticket 13 ruling 1 via engine-landing 46: the {} contract stays, now visible."""
        from ivy_lsp.core.rfc.staleness import _fetch_rfc_metadata

        with patch(STALENESS_FETCH, side_effect=FetchError("boom")):
            with caplog.at_level(logging.DEBUG, logger="ivy_lsp.core.rfc.staleness"):
                assert _fetch_rfc_metadata("4271") == {}
        warnings = [
            r
            for r in caplog.records
            if r.name == "ivy_lsp.core.rfc.staleness" and r.levelno >= logging.WARNING
        ]
        assert warnings

    def test_success_keeps_the_same_selection(self):
        """Ticket 13 ruling 1 via engine-landing 46: same selection as before."""
        from ivy_lsp.core.rfc.staleness import _fetch_rfc_metadata

        with patch(STALENESS_FETCH, return_value=RECORD):
            assert _fetch_rfc_metadata("4271") == {
                "updated_by": ["RFC6286"],
                "errata": ["https://www.rfc-editor.org/errata/rfc4271"],
            }


class TestFetchRfcRecord:
    def test_returns_dict_from_the_record_url(self):
        """Ticket 13 ruling 1 via engine-landing 46: one raw record fetch."""
        import json

        from ivy_lsp.core.rfc.fetcher import fetch_rfc_record

        with patch(
            "ivy_lsp.core.rfc.fetcher._fetch_url", return_value=json.dumps(RECORD)
        ) as fetch:
            assert fetch_rfc_record("4271") == RECORD
        fetch.assert_called_once_with("https://www.rfc-editor.org/rfc/rfc4271.json")

    def test_invalid_json_raises_fetch_error(self):
        """Ticket 13 ruling 1 via engine-landing 46: a bad body is a FetchError."""
        from ivy_lsp.core.rfc.fetcher import fetch_rfc_record

        with patch("ivy_lsp.core.rfc.fetcher._fetch_url", return_value="<html>"):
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
            ("mcp", "tools", "workspace.py"),
        ],
        ids=[
            "rfc_tools.py",
            "staleness.py",
            "fetcher.py",
            "service.py",
            "cache.py",
            "workspace.py",
        ],
    )
    def test_file_has_no_silent_broad_handlers(self, relpath):
        path = os.path.join(os.path.dirname(__file__), "..", "ivy_lsp", *relpath)
        assert find_silent_broad_handlers(path) == []
