"""Async client for the IETF Datatracker REST API.

Opens its address as fetcher.py does, in a thread of asyncio.to_thread.
No external HTTP dependencies required.
"""

from __future__ import annotations

import asyncio
import http.client
import json
import re
import time
import urllib.parse
from typing import List

from ivy_lsp.core.rfc.fetcher import FetchError, open_http
from ivy_lsp.core.rfc.types import RfcSearchResult

_DATATRACKER_BASE = "https://datatracker.ietf.org/api/v1/doc/document/"
_REQUEST_TIMEOUT = 10  # seconds
_CACHE_TTL = 300  # 5 minutes for search results

_STD_LEVEL_MAP = {
    "ps": "Proposed Standard",
    "ds": "Draft Standard",
    "std": "Internet Standard",
    "bcp": "Best Current Practice",
    "inf": "Informational",
    "exp": "Experimental",
    "hist": "Historic",
}


def _fetch_json(url: str) -> dict:
    """Blocking JSON fetch via urllib (run in thread pool).

    Raises:
        FetchError: No answer came, or it is no JSON object.
    """
    try:
        # The one caller passes the Datatracker's https address and an encoded query.
        with open_http(
            url, timeout=_REQUEST_TIMEOUT, headers={"Accept": "application/json"}
        ) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise FetchError(f"no usable answer from the IETF Datatracker: {exc}") from exc
    if not isinstance(data, dict):
        raise FetchError("the IETF Datatracker's answer is not a JSON object")
    return data


class DataTrackerClient:
    """Async client for searching RFCs via the IETF Datatracker API."""

    def __init__(self) -> None:
        """Initialize with an empty result cache."""
        self._search_cache: dict[str, tuple[List[RfcSearchResult], float]] = {}

    async def search(self, query: str, limit: int = 10) -> List[RfcSearchResult]:
        """Search for RFCs matching *query*.

        Args:
            query: Search terms.
            limit: Maximum number of results.

        Returns:
            List of RfcSearchResult objects, empty when no RFC matches.

        Raises:
            FetchError: The Datatracker gave no answer that could be read, or one
                that holds no list of objects.
        """
        cache_key = f"{query}:{limit}"
        if cache_key in self._search_cache:
            results, ts = self._search_cache[cache_key]
            if time.time() - ts < _CACHE_TTL:
                return results

        params = urllib.parse.urlencode(
            {
                "format": "json",
                "title__icontains": query,
                "type": "rfc",
                "limit": str(limit),
            }
        )
        url = f"{_DATATRACKER_BASE}?{params}"

        data = await asyncio.to_thread(_fetch_json, url)
        objects = data.get("objects")
        if not isinstance(objects, list) or not all(
            isinstance(obj, dict) for obj in objects
        ):
            raise FetchError("the IETF Datatracker's answer holds no list of objects")

        results: list[RfcSearchResult] = []
        for obj in objects:
            # A field may be null, which reads as an absent one.
            name = obj.get("name") or ""
            results.append(
                RfcSearchResult(
                    number=self._extract_rfc_number(name),
                    title=obj.get("title") or "",
                    date=(obj.get("time") or "")[:10],
                    status=self._extract_std_level(obj.get("std_level") or ""),
                    abstract=(obj.get("abstract") or "")[:500],
                )
            )

        self._search_cache[cache_key] = (results, time.time())
        return results

    @staticmethod
    def _extract_rfc_number(name: str) -> str:
        """Normalize an RFC name like 'rfc4271' or 'RFC 9000' to 'rfcNNNN'."""
        m = re.search(r"(\d+)", name)
        return f"rfc{m.group(1)}" if m else name.lower()

    @staticmethod
    def _extract_std_level(level_uri: str) -> str:
        """Convert Datatracker std_level URI to human-readable string."""
        for key, label in _STD_LEVEL_MAP.items():
            if f"/{key}/" in level_uri:
                return label
        return level_uri if level_uri else "Unknown"
