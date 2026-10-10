"""Tests for RFC fetcher module."""

import hashlib
import os
import tempfile

import pytest

from ivy_lsp.core.rfc.fetcher import FetchError, FetchResult, fetch_rfc, resolve_source


class TestResolveSource:
    def test_rfc_number(self):
        kind, url = resolve_source("RFC9000")
        assert kind == "rfc"
        assert "9000" in url

    def test_bare_number(self):
        kind, url = resolve_source("9000")
        assert kind == "rfc"
        assert "9000" in url

    def test_draft(self):
        kind, url = resolve_source("draft-ietf-quic-transport-34")
        assert kind == "draft"
        assert "draft-ietf-quic-transport-34" in url

    def test_local_file(self):
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            f.write(b"test content")
            path = f.name
        try:
            kind, resolved = resolve_source(path)
            assert kind == "local"
            assert resolved == os.path.abspath(path)
        finally:
            os.unlink(path)

    def test_url(self):
        kind, url = resolve_source("https://example.com/rfc.txt")
        assert kind == "url"
        assert url == "https://example.com/rfc.txt"

    def test_invalid_source(self):
        with pytest.raises(FetchError):
            resolve_source("not-a-valid-source")


class TestComputeHash:
    """The content hash a fetch records, read from two local files."""

    @staticmethod
    async def _hashes(tmp_path, first: str, second: str) -> tuple[str, str]:
        (tmp_path / "a.txt").write_text(first, encoding="utf-8")
        (tmp_path / "b.txt").write_text(second, encoding="utf-8")
        a = await fetch_rfc(str(tmp_path / "a.txt"))
        b = await fetch_rfc(str(tmp_path / "b.txt"))
        return a.content_hash, b.content_hash

    @pytest.mark.asyncio
    async def test_consistent_hash(self, tmp_path):
        h1, h2 = await self._hashes(tmp_path, "hello world", "hello world")
        assert h1 == h2
        assert len(h1) == 64  # SHA-256 hex

    @pytest.mark.asyncio
    async def test_different_content_different_hash(self, tmp_path):
        h1, h2 = await self._hashes(tmp_path, "hello", "world")
        assert h1 != h2


class TestFetchRfcLocal:
    @pytest.mark.asyncio
    async def test_fetch_local_file(self):
        content = "Section 4.  Streams\n\nEndpoints MUST accept frames.\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write(content)
            path = f.name
        try:
            result = await fetch_rfc(path)
            assert isinstance(result, FetchResult)
            assert result.text == content
            assert (
                result.content_hash
                == hashlib.sha256(content.encode("utf-8")).hexdigest()
            )
            assert not result.cached
        finally:
            os.unlink(path)

    @pytest.mark.asyncio
    async def test_fetch_nonexistent_file_error(self):
        with pytest.raises(FetchError):
            # This won't match as local file, so resolve_source will fail
            await fetch_rfc("/nonexistent/path/to/rfc.txt")
