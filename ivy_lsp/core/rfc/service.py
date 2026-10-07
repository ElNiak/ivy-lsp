"""Unified RFC service layer.

Composes fetcher, parser, analyzer, cache, and search into a single
facade for all RFC operations.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from pathlib import Path
from typing import List, Optional

from ivy_lsp.core.rfc.analyzer import RfcAnalyzer
from ivy_lsp.core.rfc.cache import RfcCache
from ivy_lsp.core.rfc.fetcher import (
    FetchError,
    FetchResult,
    fetch_rfc,
    fetch_rfc_record,
    resolve_source,
)
from ivy_lsp.core.rfc.parser import RfcSection, parse_rfc_text
from ivy_lsp.core.rfc.search import DataTrackerClient
from ivy_lsp.core.rfc.types import (
    CrossReference,
    NormativeStatement,
    RfcDocument,
    RfcMetadata,
    RfcSearchResult,
)

logger = logging.getLogger(__name__)

_TAG_RE = re.compile(r"^(rfc\d+):(.+)$", re.IGNORECASE)

#: What RFC offline mode answers to a request that needs the network. One
#: sentence for every caller, with no double quote in it.
RFC_OFFLINE_REFUSAL = (
    "RFC offline mode is on, so nothing is fetched from the network; only an "
    "RFC already in the cache or a local file is served, and search is "
    "unavailable."
)


class RfcOfflineError(FetchError):
    """Raised when RFC offline mode refuses a request that needs the network."""

    def __init__(self) -> None:
        """Carry the refusal sentence as the message."""
        super().__init__(RFC_OFFLINE_REFUSAL)


class RfcService:
    """Unified entry point for RFC document operations.

    Args:
        cache_dir: Directory for persistent disk cache.
        cache_ttl: Seconds before cached entries are stale.
        local_dir: Directory of user-provided local RFC files.
        offline: RFC offline mode. If True, nothing is fetched from the
            network: a cached entry is served whatever its age, a local file
            is read, and any other request raises RfcOfflineError.
    """

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        cache_ttl: int = 3600,
        local_dir: str | Path | None = None,
        offline: bool = False,
    ):
        """Initialize with cache, analyzer, and search client."""
        self._cache = RfcCache(
            cache_dir=cache_dir, cache_ttl=cache_ttl, local_dir=local_dir
        )
        self._analyzer = RfcAnalyzer()
        self._search_client = DataTrackerClient()
        self._offline = offline
        self._parsed_cache: dict[str, RfcDocument] = {}

    async def get_rfc_metadata(self, number: str) -> RfcDocument:
        """Return an RFC's metadata from the RFC Editor's JSON record.

        Args:
            number: RFC number (e.g. "4271" or "rfc4271").

        Returns:
            RfcDocument with title, metadata and the record's fetch time set,
            and no sections.

        Raises:
            RfcOfflineError: The record is not cached and RFC offline mode is
                on.
            FetchError: The fetch failed.
        """
        rfc_id = RfcCache.normalize_id(number)
        cached = self._cache.get_record(rfc_id, any_age=self._offline)
        if cached is None:
            if self._offline:
                raise RfcOfflineError()
            record = await asyncio.to_thread(fetch_rfc_record, rfc_id)
            fetched_at = self._cache.put_record(rfc_id, record)
        else:
            record, fetched_at = cached

        return RfcDocument(
            number=rfc_id,
            title=record.get("title", ""),
            sections=[],
            record_fetched_at=fetched_at,
            metadata=RfcMetadata(
                **{
                    key: record[src]
                    for key, src in (
                        ("authors", "authors"),
                        ("date", "pub_date"),
                        ("status", "status"),
                        ("obsoletes", "obsoletes"),
                        ("updates", "updates"),
                    )
                    if src in record
                }
            ),
        )

    async def get_rfc(self, number: str, format: str = "full") -> RfcDocument:
        """Fetch and return an RFC document.

        Args:
            number: RFC number (e.g. "4271" or "rfc4271").
            format: One of "full", "metadata", or "sections".

        Returns:
            Parsed RfcDocument.
        """
        rfc_id = RfcCache.normalize_id(number)
        doc = await self._get_or_parse(rfc_id, number)

        if format == "metadata":
            return RfcDocument(
                number=doc.number,
                title=doc.title,
                sections=[],
                metadata=doc.metadata,
            )

        if format == "sections":
            toc_sections = [
                RfcSection(
                    number=s.number,
                    title=s.title,
                    start_line=s.start_line,
                    text="",
                )
                for s in doc.sections
            ]
            return RfcDocument(
                number=doc.number,
                title=doc.title,
                sections=toc_sections,
                metadata=doc.metadata,
            )

        return doc

    async def get_section(self, number: str, section: str) -> Optional[RfcSection]:
        """Return a specific section from an RFC, or None if not found.

        Args:
            number: RFC number.
            section: Section number string (e.g. "3.1").

        Returns:
            Matching RfcSection or None.
        """
        doc = await self.get_rfc(number, format="full")
        for s in doc.sections:
            if s.number == section:
                return s
        return None

    async def search(self, query: str, limit: int = 10) -> List[RfcSearchResult]:
        """Search for RFCs matching a query string.

        Args:
            query: Free-text search query.
            limit: Maximum number of results.

        Returns:
            List of RfcSearchResult.

        Raises:
            RfcOfflineError: RFC offline mode is on; a search has no cache to
                be served from.
        """
        if self._offline:
            raise RfcOfflineError()
        return await self._search_client.search(query, limit=limit)

    async def fetch_source(self, rfc_source: str) -> FetchResult:
        """Return an RFC's text from any source the fetcher takes.

        A local file path is read from disk whatever the mode. A number, a
        draft name or a URL is served from the local RFC directory, then the
        cache, then the network.

        Args:
            rfc_source: An RFC number ("9000", "RFC9000"), a draft name, a URL
                or a local file path.

        Returns:
            FetchResult with the text, where it came from and its content
            hash. ``cached`` is True when nothing was fetched.

        Raises:
            RfcOfflineError: RFC offline mode is on and the source is neither
                a local file nor in the cache.
            FetchError: The source cannot be resolved, or the fetch failed.
        """
        kind, identifier = resolve_source(rfc_source)
        if kind == "local":
            return await fetch_rfc(rfc_source, use_cache=False)

        entry, served = await self._fetch_entry(
            self._cache_key(kind, identifier), rfc_source
        )
        return FetchResult(
            text=entry["text"],
            source=entry["source"],
            content_hash=entry["content_hash"],
            cached=served,
        )

    async def fetch_fresh(self, rfc_source: str) -> FetchResult:
        """Fetch a source anew, reading and writing no cache.

        For a check that compares a source as it is now, where a cached copy
        would always match. A local file path is read from disk whatever the
        mode.

        Args:
            rfc_source: An RFC number, a draft name, a URL or a local file
                path.

        Returns:
            FetchResult with the text as the source holds it now.

        Raises:
            RfcOfflineError: RFC offline mode is on and the source is not a
                local file.
            FetchError: The source cannot be resolved, or the fetch failed.
        """
        kind, _ = resolve_source(rfc_source)
        if kind != "local" and self._offline:
            raise RfcOfflineError()
        return await fetch_rfc(rfc_source, use_cache=False)

    async def fetch_fresh_record(self, number: str) -> dict:
        """Fetch the RFC Editor's record anew, reading and writing no cache.

        Args:
            number: RFC number or id ("9000", "rfc4271").

        Returns:
            The record, as the RFC Editor publishes it now.

        Raises:
            RfcOfflineError: RFC offline mode is on.
            FetchError: The fetch failed.
        """
        if self._offline:
            raise RfcOfflineError()
        return await asyncio.to_thread(fetch_rfc_record, number)

    def extract_normative_statements(
        self, section: RfcSection, rfc: str
    ) -> List[NormativeStatement]:
        """Extract MUST/SHOULD/MAY statements from a section."""
        return self._analyzer.extract_normative_statements(section, rfc=rfc)

    def extract_cross_references(self, section: RfcSection) -> List[CrossReference]:
        """Extract cross-references (e.g. [RFC1771]) from a section."""
        return self._analyzer.extract_cross_references(section)

    async def resolve_tag_to_section(self, tag: str) -> Optional[RfcSection]:
        """Resolve a tag like "rfc4271:3.1" to its section, or None."""
        m = _TAG_RE.match(tag)
        if not m:
            return None
        rfc_id = m.group(1).lower()
        section_num = m.group(2)
        try:
            return await self.get_section(rfc_id, section_num)
        except FetchError:
            logger.warning("Failed to resolve tag '%s': fetch error", tag)
            return None

    def set_local_cache_dir(self, path: Path) -> None:
        """Override the local RFC file directory at runtime."""
        self._cache.set_local_dir(path)

    def clear_cache(self) -> None:
        """Clear all in-memory and search caches."""
        self._cache.clear()
        self._parsed_cache.clear()
        self._search_client.clear()

    async def _get_or_parse(self, rfc_id: str, original_source: str) -> RfcDocument:
        """Return a cached RfcDocument, or fetch + parse + cache it."""
        if rfc_id in self._parsed_cache:
            return self._parsed_cache[rfc_id]

        entry, _ = await self._fetch_entry(rfc_id, original_source)
        parsed = parse_rfc_text(entry["text"])

        rfc_number = parsed.rfc_number or rfc_id
        if not rfc_number.startswith("rfc"):
            rfc_number = f"rfc{rfc_number}"
        rfc_number = rfc_number.lower()

        doc = RfcDocument(
            number=rfc_number,
            title=parsed.title,
            sections=parsed.sections,
            metadata=RfcMetadata(),
        )
        self._parsed_cache[rfc_id] = doc
        return doc

    @staticmethod
    def _cache_key(kind: str, identifier: str) -> str:
        """Name the cache entry of a source that is not a local file.

        An RFC number and a draft keep the key ``get_rfc`` gives them, so one
        entry serves both paths. A URL is keyed by a digest: it holds ``/``,
        which a cache id may not.
        """
        if kind == "url":
            digest = hashlib.sha256(identifier.encode("utf-8")).hexdigest()
            return f"url-{digest[:16]}"
        # The fetcher resolves both to ".../<name>.txt".
        name = identifier.rsplit("/", 1)[-1].removesuffix(".txt")
        return RfcCache.normalize_id(name)

    async def _fetch_entry(
        self, rfc_id: str, original_source: str
    ) -> tuple[dict, bool]:
        """Fetch an RFC's entry: local files -> cache -> remote.

        Returns:
            The entry (text, content hash, source), and whether it was served
            without a fetch.

        Raises:
            RfcOfflineError: RFC offline mode is on and the entry is neither
                a local file nor in the cache.
        """
        local = self._cache.get_local(rfc_id)
        if local is not None:
            # Promote local file into memory cache to avoid re-reading/re-hashing.
            self._cache.put(
                rfc_id, local["text"], local["content_hash"], local["source"]
            )
            return local, True

        cached = self._cache.get(rfc_id, any_age=self._offline)
        if cached is not None:
            return cached, True

        if self._offline:
            raise RfcOfflineError()

        result = await fetch_rfc(original_source, use_cache=False)
        self._cache.put(rfc_id, result.text, result.content_hash, result.source)
        entry = {
            "text": result.text,
            "content_hash": result.content_hash,
            "source": result.source,
        }
        return entry, False
