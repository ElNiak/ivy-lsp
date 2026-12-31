"""RFC text fetcher with async support."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin, urlsplit

from ivy_lsp.core.rfc.cache import RfcCache
from ivy_lsp.infra.observability import get_logger

logger = get_logger(__name__)

_RFC_NUMBER_RE = re.compile(r"^(?:RFC\s*)?(\d+)$", re.IGNORECASE)
_DRAFT_RE = re.compile(r"^draft-[^-]", re.IGNORECASE)
_URL_RE = re.compile(r"^https?://", re.IGNORECASE)
_MAX_SIZE = 2 * 1024 * 1024  # 2MB
_TIMEOUT = 15  # seconds
_RFC_EDITOR_RECORD_URL = "https://www.rfc-editor.org/rfc/{rfc_id}.json"


class FetchError(Exception):
    """Raised when RFC fetching fails."""


class UnknownSourceError(FetchError):
    """Raised when a source names no document to serve: only another can help.

    It has no form the fetcher takes, the host answers that it holds no such
    document or sends the fetcher to an address that is not opened, or the
    document is over the size limit.
    """


class MissingSourceFileError(UnknownSourceError):
    """Raised when a source is written as a file path and no file is there."""


@dataclass
class FetchResult:
    """Result of fetching an RFC document."""

    text: str
    source: str  # URL, file path, or cache key
    content_hash: str  # SHA-256 hex digest
    cached: bool = False
    fetch_time: float = 0.0  # seconds


def _compute_hash(text: str) -> str:
    """Compute SHA-256 hash of text content."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class _RefusedRedirect(urllib.error.HTTPError):
    """A host sent the request on to an address that is not opened."""


class _HttpRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Follow a redirect to http or https; the standard one follows ftp too."""

    def http_error_302(self, req, fp, code, msg, headers):
        """Refuse the address the host names, unless it is one that can be asked.

        It is read here, before the standard handler does: that one cannot read a
        malformed address.
        """
        named = headers.get("location", headers.get("uri", ""))
        try:
            target = urljoin(req.full_url, named)
            http = urlsplit(target).scheme in ("http", "https")
        except ValueError:
            fault = _address_fault(named)
        else:
            fault = _address_fault(target) if http else "is neither http nor https"
        if fault is not None:
            raise _RefusedRedirect(
                named,
                code,
                f"{msg} - Redirection to url '{named}' is not allowed: it {fault}",
                headers,
                fp,
            )
        return super().http_error_302(req, fp, code, msg, headers)

    http_error_301 = http_error_303 = http_error_302
    http_error_307 = http_error_308 = http_error_302


def open_http(url: str, *, timeout: float, headers: dict[str, str]) -> Any:
    """Open an http or https address, and follow its host to another such only.

    Args:
        url: The address. The caller has checked its scheme.
        timeout: Seconds to wait for the host at each step.
        headers: The request's headers.

    Returns:
        The response, to be read and closed as the standard library's ``urlopen``
        gives it.

    Raises:
        urllib.error.HTTPError: The host answered an error, or sent the request on
            to an address that is neither http nor https, or that names no host, or
            a port that is no number from 1 to 65535.
        OSError: The host gave no answer.
        http.client.HTTPException: No request can be made of the address, or the
            answer is no HTTP.
    """
    request = urllib.request.Request(url, headers=headers)
    opener = urllib.request.build_opener(_HttpRedirectHandler)
    return opener.open(request, timeout=timeout)


def _fetch_url(url: str) -> str:
    """Synchronous URL fetch with timeout and size limit."""
    try:
        # Each caller passes an http or https URL: the RFC Editor's or the IETF
        # archive's, or one that resolve_source accepts by its scheme.
        with open_http(
            url, timeout=_TIMEOUT, headers={"User-Agent": "ivy-lsp/1.0"}
        ) as resp:
            data = resp.read(_MAX_SIZE + 1)
            if len(data) > _MAX_SIZE:
                raise UnknownSourceError(
                    f"Response exceeds {_MAX_SIZE} bytes limit from {url}"
                )
            return data.decode("utf-8", errors="replace")
    except FetchError:
        raise
    except urllib.error.HTTPError as exc:
        refused = isinstance(exc, _RefusedRedirect)
        kind = UnknownSourceError if exc.code == 404 or refused else FetchError
        raise kind(f"Failed to fetch {url}: {exc}") from exc
    except Exception as exc:
        raise FetchError(f"Failed to fetch {url}: {exc}") from exc


def fetch_rfc_record(number: str) -> dict:
    """Fetch the RFC Editor's JSON record for one RFC.

    Args:
        number: RFC number or id ("9000", "rfc4271", "RFC4271").

    Returns:
        The decoded record, exactly as the RFC Editor publishes it.

    Raises:
        FetchError: The fetch failed, or the body is not a JSON object.
        ValueError: ``number`` is not a valid RFC id (path traversal).
    """
    rfc_id = RfcCache.normalize_id(number)
    text = _fetch_url(_RFC_EDITOR_RECORD_URL.format(rfc_id=rfc_id))
    try:
        record = json.loads(text)
    except json.JSONDecodeError as exc:
        raise FetchError(
            f"RFC Editor record for {rfc_id} is not valid JSON: {exc}"
        ) from exc
    if not isinstance(record, dict):
        raise FetchError(f"RFC Editor record for {rfc_id} is not a JSON object")
    return record


def _fetch_local(path: str) -> str:
    """Read a local file."""
    try:
        with open(path, encoding="utf-8") as f:
            data = f.read(_MAX_SIZE + 1)
            if len(data) > _MAX_SIZE:
                raise UnknownSourceError(
                    f"File exceeds {_MAX_SIZE} bytes limit: {path}"
                )
            return data
    except FetchError:
        raise
    except Exception as exc:
        raise FetchError(f"Failed to read {path}: {exc}") from exc


def rfc_number(name: str) -> str | None:
    """Return the RFC number a document name gives, when the name is an RFC's.

    The whole name must be an RFC number, with or without an ``RFC`` prefix,
    as an RFC source is read: ``RFC4271``, ``rfc9000`` and ``9000`` name RFCs;
    ``MINIP-1`` and a draft name do not.

    Args:
        name: A document name, such as a requirements manifest's ``rfc:``.

    Returns:
        The number's digits, or None when the name is not an RFC's.
    """
    m = _RFC_NUMBER_RE.match(name.strip())
    return m.group(1) if m else None


def _address_fault(url: str) -> str | None:
    """What keeps *url* from saying which host and port to ask, or None."""
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").strip()
    except ValueError:
        host = ""
    if not host:
        return "names no host"
    try:
        port = parts.port
    except ValueError:
        port = 0
    return "names a port that is no number from 1 to 65535" if port == 0 else None


def resolve_source(rfc_source: str, *, files: bool = True) -> tuple[str, str]:
    """Resolve an RFC source string to (kind, identifier).

    Args:
        rfc_source: The source, in one of the forms below.
        files: Whether the source may be a file's path. False for a document's
            name, which must not reach a file that happens to stand where the
            server runs.

    Returns:
        ("local", absolute_path) for local files, with *files* only
        ("rfc", url) for RFC numbers
        ("draft", url) for internet drafts
        ("url", url) for direct URLs

    Raises:
        MissingSourceFileError: The source may be a path and is written as one,
            and nothing is there.
        UnknownSourceError: The source has none of these forms, or is a URL that
            names no host, or a port that is no number from 1 to 65535.
    """
    # Local file
    if files and os.path.exists(rfc_source):
        return ("local", os.path.abspath(rfc_source))

    # RFC number: "RFC9000" or "9000"
    m = _RFC_NUMBER_RE.match(rfc_source.strip())
    if m:
        num = m.group(1)
        url = f"https://www.rfc-editor.org/rfc/rfc{num}.txt"
        return ("rfc", url)

    # Internet draft
    name = rfc_source.strip()
    if _DRAFT_RE.match(name):
        url = f"https://www.ietf.org/archive/id/{name}.txt"
        return ("draft", url)

    # Direct URL
    if _URL_RE.match(rfc_source):
        fault = _address_fault(rfc_source)
        if fault is not None:
            raise UnknownSourceError(
                f"Cannot resolve RFC source: {rfc_source!r} {fault}"
            )
        return ("url", rfc_source)

    kind = (
        MissingSourceFileError
        if files and (os.sep in rfc_source or rfc_source.endswith(".txt"))
        else UnknownSourceError
    )
    raise kind(f"Cannot resolve RFC source: {rfc_source!r}")


async def fetch_rfc(rfc_source: str) -> FetchResult:
    """Fetch RFC text from a source (RFC number, draft name, URL, or local file).

    Args:
        rfc_source: RFC identifier. Accepts:
            - RFC number: "RFC9000" or "9000"
            - Internet draft: "draft-ietf-quic-transport-34"
            - Local file path: "/path/to/rfc.txt"
            - Direct URL: "https://example.com/rfc.txt"

    Returns:
        FetchResult with the RFC text, source identifier, and content hash.
    """
    kind, identifier = resolve_source(rfc_source)

    start = time.time()

    if kind == "local":
        text = _fetch_local(identifier)
    else:
        # Run blocking URL fetch in thread pool
        text = await asyncio.to_thread(_fetch_url, identifier)

    elapsed = time.time() - start
    content_hash = _compute_hash(text)

    return FetchResult(
        text=text,
        source=identifier,
        content_hash=content_hash,
        cached=False,
        fetch_time=round(elapsed, 3),
    )
