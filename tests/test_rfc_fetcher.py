"""Tests for RFC fetcher module."""

import hashlib
import os
import tempfile
from email.message import Message
from io import BytesIO
from unittest.mock import patch
from urllib.response import addinfourl

import pytest

from ivy_lsp.core.rfc.fetcher import (
    FetchError,
    FetchResult,
    UnknownSourceError,
    fetch_rfc,
    resolve_source,
)
from ivy_lsp.core.rfc.search import DataTrackerClient
from tests.helpers.fake_urlopen import URLOPEN, respond_with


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

    @pytest.mark.parametrize("port", ["", ":8080", ":65535", ":"])
    def test_a_url_with_a_port_it_can_ask(self, port):
        url = f"https://example.com{port}/rfc.txt"
        assert resolve_source(url) == ("url", url)

    @pytest.mark.parametrize("port", ["65536", "0", "http"])
    def test_a_url_with_another_port_is_refused_by_its_port(self, port):
        with pytest.raises(UnknownSourceError, match="port that is no number from 1"):
            resolve_source(f"https://example.com:{port}/rfc.txt")

    def test_invalid_source(self):
        with pytest.raises(FetchError):
            resolve_source("not-a-valid-source")


class TestUrlScheme:
    """The fetcher takes an http or https URL as a source, and no other kind."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("scheme", ["file", "FILE", "ftp", "data"])
    async def test_a_source_url_of_another_scheme_is_refused(self, tmp_path, scheme):
        document = tmp_path / "rfc.txt"
        document.write_text("The text a file URL would serve.", encoding="utf-8")

        with patch(URLOPEN, side_effect=respond_with("opened")) as network:
            with pytest.raises(FetchError, match="Cannot resolve RFC source"):
                await fetch_rfc(f"{scheme}://localhost{document}")

        network.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("scheme", ["http", "https", "HTTPS"])
    async def test_an_http_url_is_opened(self, scheme):
        with patch(URLOPEN, side_effect=respond_with("opened")) as network:
            result = await fetch_rfc(f"{scheme}://example.com/rfc.txt")

        assert result.text == "opened"
        network.assert_called_once()

    @pytest.mark.asyncio
    async def test_a_url_is_asked_in_the_servers_name_and_for_a_limited_time(self):
        with patch(URLOPEN, side_effect=respond_with("opened")) as network:
            await fetch_rfc("https://example.com/rfc.txt")

        request = network.call_args.args[0]
        assert request.get_header("User-agent") == "ivy-lsp/1.0"
        assert network.call_args.kwargs["timeout"] > 0


@pytest.fixture
def redirected(monkeypatch):
    """Fake a host that sends every request on, and an ftp server.

    Yields a function that sets the address the host names. ``yielded.ftp`` is the
    stand-in for the standard library's opening of an ftp address.
    """
    # A proxy the environment names would be asked first.
    monkeypatch.setenv("no_proxy", "*")
    named = Message()

    def send_to(address: str, status: int = 302, header: str = "Location") -> None:
        named[header] = address
        send_to.status = status

    def answer(request):
        if request.full_url.endswith("/here"):
            reply = addinfourl(BytesIO(b"arrived"), Message(), request.full_url, 200)
        else:
            reply = addinfourl(BytesIO(), named, request.full_url, send_to.status)
        reply.msg = "text"
        return reply

    with (
        patch("urllib.request.HTTPSHandler.https_open", side_effect=answer),
        patch("urllib.request.HTTPHandler.http_open", side_effect=answer),
        patch(
            "urllib.request.FTPHandler.ftp_open", side_effect=respond_with("[]")
        ) as send_to.ftp,
    ):
        yield send_to


class TestRedirect:
    """A host may send a request on to an http or https address that can be asked."""

    SOURCE = "https://example.com/rfc.txt"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "address", ["ftp://host/rfc.txt", "file:///rfc.txt", "file://host/rfc.txt"]
    )
    async def test_a_source_sent_on_to_another_scheme_is_refused(
        self, redirected, address
    ):
        redirected(address)

        with pytest.raises(UnknownSourceError, match=f"'{address}' is not allowed"):
            await fetch_rfc(self.SOURCE)
        redirected.ftp.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("address", "fault"),
        [
            ("https://host:65536/rfc.txt", "port that is no number from 1"),
            ("//host:http/rfc.txt", "port that is no number from 1"),
            ("https://[host/rfc.txt", "no host"),
            ("http:///rfc.txt", "no host"),
            ("http:", "no host"),
        ],
        ids=["no-such-port", "a-port-in-letters", "malformed", "no-host", "no-slashes"],
    )
    async def test_a_source_sent_on_to_an_address_none_can_ask_is_refused(
        self, redirected, address, fault
    ):
        """As the address it stands for is when the caller gives it."""
        redirected(address)

        with pytest.raises(UnknownSourceError) as refused:
            await fetch_rfc(self.SOURCE)
        assert f"'{address}' is not allowed: it names" in str(refused.value)
        assert fault in str(refused.value)

    @pytest.mark.asyncio
    async def test_an_address_in_the_uri_header_is_judged(self, redirected):
        """The standard handler follows it when there is no Location header."""
        redirected("ftp://host/rfc.txt", header="URI")

        with pytest.raises(UnknownSourceError, match="is not allowed"):
            await fetch_rfc(self.SOURCE)
        redirected.ftp.assert_not_called()

    @pytest.mark.asyncio
    async def test_the_location_header_is_judged_before_the_uri_header(
        self, redirected
    ):
        """It is the one that the standard handler follows when a host sends both."""
        redirected("ftp://host/rfc.txt")
        redirected("https://example.com/here", header="URI")

        with pytest.raises(UnknownSourceError, match="is not allowed"):
            await fetch_rfc(self.SOURCE)
        redirected.ftp.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_redirect_with_no_address_is_a_failed_fetch(self, redirected):
        """There is no address to refuse; the host may answer better another time."""
        redirected("a header that names no address", header="Refresh")

        with pytest.raises(FetchError, match="302") as failed:
            await fetch_rfc(self.SOURCE)
        assert not isinstance(failed.value, UnknownSourceError)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [301, 303, 307, 308])
    async def test_a_redirect_of_every_status_is_judged(self, redirected, status):
        redirected("https://[host/rfc.txt", status)

        with pytest.raises(UnknownSourceError, match="is not allowed"):
            await fetch_rfc(self.SOURCE)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "address", ["ftp://host/answer.json", "https://host:65536/", "https://[host/"]
    )
    async def test_a_search_sent_on_to_an_address_not_opened_is_a_failed_one(
        self, redirected, address
    ):
        redirected(address)

        with pytest.raises(FetchError, match="is not allowed"):
            await DataTrackerClient().search("BGP")
        redirected.ftp.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("address", ["/here", "http://example.com/here"])
    async def test_a_source_sent_on_to_an_address_that_can_be_asked_is_read_there(
        self, redirected, address
    ):
        """An address without a scheme keeps the source's own, https here."""
        redirected(address)

        assert (await fetch_rfc(self.SOURCE)).text == "arrived"

    @pytest.mark.asyncio
    async def test_a_source_sent_round_in_a_loop_is_the_hosts_fault(self, redirected):
        redirected("/rfc.txt")

        with pytest.raises(FetchError, match="infinite loop") as failed:
            await fetch_rfc(self.SOURCE)
        assert not isinstance(failed.value, UnknownSourceError)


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
