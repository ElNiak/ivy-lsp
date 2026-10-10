"""Tests for staleness detection and manifest metadata loading."""

import hashlib
import json
import os
import tempfile
from unittest.mock import patch

import pytest

from ivy_lsp.core.rfc.service import RFC_OFFLINE_REFUSAL, RfcService
from ivy_lsp.core.rfc.staleness import check_staleness
from ivy_lsp.core.semantic.nodes import ManifestMetadata
from ivy_lsp.core.semantic.rfc_annotations import (
    ManifestLoadResult,
    load_manifest_with_metadata,
)
from tests.helpers.fake_urlopen import URLOPEN, respond_with


def _content_hash(text: str) -> str:
    """The SHA-256 hex digest the fetcher records for a text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class TestManifestLoadResult:
    def test_load_valid_manifest_with_metadata(self):
        try:
            import yaml
        except ImportError:
            pytest.skip("PyYAML not installed")

        content = """\
rfc: RFC9000
metadata:
  generated_at: "2026-03-17T12:00:00Z"
  generator_version: "ivy-lsp"
  source: "https://www.rfc-editor.org/rfc/rfc9000.txt"
  content_hash: "abc123"
requirements:
  rfc9000:4.1:
    text: "senders MUST NOT send data"
    section: "4.1"
    level: MUST
    layer: frame
    testable: true
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(content)
            path = f.name
        try:
            result = load_manifest_with_metadata(path)
            assert isinstance(result, ManifestLoadResult)
            assert len(result.requirements) == 1
            assert result.metadata is not None
            assert isinstance(result.metadata, ManifestMetadata)
            assert result.metadata.source.endswith("rfc9000.txt")
            assert result.metadata.content_hash == "abc123"
            assert result.metadata.generated_at == "2026-03-17T12:00:00Z"
            assert result.path == path
        finally:
            os.unlink(path)

    def test_load_manifest_without_metadata(self):
        try:
            import yaml
        except ImportError:
            pytest.skip("PyYAML not installed")

        content = """\
rfc: RFC9000
requirements:
  rfc9000:4.1:
    text: "something"
    section: "4.1"
    level: MUST
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(content)
            path = f.name
        try:
            result = load_manifest_with_metadata(path)
            assert result.metadata is None
            assert len(result.requirements) == 1
        finally:
            os.unlink(path)

    def test_load_nonexistent_returns_warnings(self):
        result = load_manifest_with_metadata("/nonexistent/path.yaml")
        assert result.warnings
        assert result.requirements == {}

    def test_load_manifest_with_validation_warnings(self):
        try:
            import yaml
        except ImportError:
            pytest.skip("PyYAML not installed")

        content = """\
requirements:
  rfc9000:4.1:
    text: "something"
    section: "4.1"
    level: INVALID_LEVEL
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(content)
            path = f.name
        try:
            result = load_manifest_with_metadata(path)
            # Should have warnings about missing rfc and invalid level
            assert any("rfc" in w.lower() for w in result.warnings)
            assert any("invalid level" in w.lower() for w in result.warnings)
        finally:
            os.unlink(path)


class TestStalenessReport:
    @pytest.mark.asyncio
    async def test_no_metadata_info_message(self):
        report = await check_staleness(
            manifest_source="",
            manifest_hash="",
            rfc_number="",
            check_online=False,
            rfc_service=RfcService(),
        )
        assert not report.is_stale
        assert any("cannot check" in i.lower() for i in report.info)

    @pytest.mark.asyncio
    async def test_content_hash_match(self):
        """When source hash matches, manifest is not stale."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("Some RFC content MUST be validated.")
            path = f.name

        try:
            expected_hash = _content_hash("Some RFC content MUST be validated.")
            report = await check_staleness(
                manifest_source=path,
                manifest_hash=expected_hash,
                check_online=False,
                rfc_service=RfcService(),
            )
            assert not report.is_stale
            assert report.content_hash_match is True
        finally:
            os.unlink(path)

    @pytest.mark.asyncio
    async def test_content_hash_mismatch(self):
        """When source hash doesn't match, manifest is stale."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("Updated content")
            path = f.name

        try:
            report = await check_staleness(
                manifest_source=path,
                manifest_hash="old_hash_that_doesnt_match",
                check_online=False,
                rfc_service=RfcService(),
            )
            assert report.is_stale
            assert report.content_hash_match is False
            assert any("changed" in r.lower() for r in report.reasons)
        finally:
            os.unlink(path)

    @pytest.mark.asyncio
    async def test_graceful_fetch_failure(self):
        """Network errors should not crash, just add info."""
        report = await check_staleness(
            manifest_source="/nonexistent/path.txt",
            manifest_hash="abc",
            check_online=False,
            rfc_service=RfcService(),
        )
        # Should gracefully handle the error
        assert any("could not" in i.lower() for i in report.info)
        # Not marked stale since we couldn't check
        assert not report.is_stale

    @pytest.mark.asyncio
    async def test_online_check_skipped(self):
        """check_online=False should skip RFC editor API."""
        report = await check_staleness(
            manifest_source="",
            manifest_hash="",
            rfc_number="9000",
            check_online=False,
            rfc_service=RfcService(),
        )
        assert not report.checked_online


URL_SOURCE = "https://www.rfc-editor.org/rfc/rfc9000.txt"
HASH_LINE = f"Could not verify content hash: {RFC_OFFLINE_REFUSAL}"
EDITOR_LINE = f"Could not check RFC editor metadata: {RFC_OFFLINE_REFUSAL}"


def _must_not_fetch(*_args, **_kwargs):
    pytest.fail("a network fetch was attempted")


class TestStalenessInRfcOfflineMode:
    """A skipped check says so, and never reads as a match."""

    def setup_method(self):
        self.cache_dir = tempfile.mkdtemp()
        self.offline = RfcService(cache_dir=self.cache_dir, offline=True)

    @pytest.mark.asyncio
    async def test_url_source_is_not_fetched_and_not_called_a_match(self):
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            report = await check_staleness(
                manifest_source=URL_SOURCE,
                manifest_hash="abc",
                rfc_number="9000",
                check_online=False,
                rfc_service=self.offline,
            )
        network.assert_not_called()
        assert report.info == [HASH_LINE]
        assert report.content_hash_match is None
        assert not report.is_stale
        assert report.reasons == []

    @pytest.mark.asyncio
    async def test_a_cached_text_is_not_what_the_hash_is_compared_with(self):
        text = "Cached RFC text MUST be ignored here."
        with patch(URLOPEN, side_effect=respond_with(text)):
            await RfcService(cache_dir=self.cache_dir).fetch_source(URL_SOURCE)
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            report = await check_staleness(
                manifest_source=URL_SOURCE,
                manifest_hash=_content_hash(text),
                check_online=False,
                rfc_service=self.offline,
            )
        network.assert_not_called()
        assert report.info == [HASH_LINE]
        assert report.content_hash_match is None

    @pytest.mark.asyncio
    async def test_local_source_is_still_compared(self, tmp_path):
        local = tmp_path / "rfc.txt"
        local.write_text("Some RFC content MUST be validated.")
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            same = await check_staleness(
                manifest_source=str(local),
                manifest_hash=_content_hash("Some RFC content MUST be validated."),
                check_online=False,
                rfc_service=self.offline,
            )
            changed = await check_staleness(
                manifest_source=str(local),
                manifest_hash="another-hash",
                check_online=False,
                rfc_service=self.offline,
            )
        network.assert_not_called()
        assert same.content_hash_match is True
        assert not same.is_stale
        assert changed.content_hash_match is False
        assert changed.is_stale

    @pytest.mark.asyncio
    async def test_rfc_editor_line_when_the_online_check_was_asked(self):
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            report = await check_staleness(
                manifest_source="",
                manifest_hash="",
                rfc_number="9000",
                check_online=True,
                rfc_service=self.offline,
            )
        network.assert_not_called()
        assert report.info == [EDITOR_LINE]
        assert not report.checked_online
        assert not report.is_stale

    @pytest.mark.asyncio
    async def test_both_lines_in_order(self):
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            report = await check_staleness(
                manifest_source=URL_SOURCE,
                manifest_hash="abc",
                rfc_number="9000",
                check_online=True,
                rfc_service=self.offline,
            )
        network.assert_not_called()
        assert report.info == [HASH_LINE, EDITOR_LINE]
        assert report.content_hash_match is None
        assert not report.is_stale


class TestStalenessOnline:
    """Online, both checks fetch anew whatever the cache holds."""

    def setup_method(self):
        self.cache_dir = tempfile.mkdtemp()
        self.service = RfcService(cache_dir=self.cache_dir)

    @pytest.mark.asyncio
    async def test_the_source_is_fetched_although_its_text_is_cached(self):
        old = "The text the manifest was generated from."
        with patch(URLOPEN, side_effect=respond_with(old)):
            await self.service.fetch_source(URL_SOURCE)
        with patch(
            URLOPEN, side_effect=respond_with("The text the source holds now.")
        ) as network:
            report = await check_staleness(
                manifest_source=URL_SOURCE,
                manifest_hash=_content_hash(old),
                check_online=False,
                rfc_service=self.service,
            )
        assert network.call_count == 1
        assert report.content_hash_match is False
        assert report.is_stale

    @pytest.mark.asyncio
    async def test_the_record_is_fetched_when_the_online_check_was_asked(self):
        record = {"obsoleted_by": [], "updated_by": ["RFC9369"]}
        with patch(URLOPEN, side_effect=respond_with(json.dumps(record))) as network:
            report = await check_staleness(
                manifest_source="",
                manifest_hash="",
                rfc_number="9000",
                check_online=True,
                rfc_service=self.service,
            )
        assert network.call_count == 1
        assert report.checked_online
        assert "9369" in report.updated_by
        assert not report.is_stale
