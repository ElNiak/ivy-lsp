"""Two-tier (memory + disk) cache for RFC documents."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import NamedTuple, Optional

from ivy_lsp.infra.observability import get_logger

logger = get_logger(__name__)


class CachedRecord(NamedTuple):
    """An RFC Editor record with the time it was fetched.

    Attributes:
        record: The record, as the RFC Editor published it.
        fetch_time: When the record was fetched, in seconds since the epoch.
    """

    record: dict
    fetch_time: float


class RfcCache:
    """Two-tier cache: in-memory dict backed by on-disk file store.

    Args:
        cache_dir: Directory for persistent disk cache. None disables disk tier.
        cache_ttl: Seconds before a cached entry is considered stale.
        local_dir: Directory of user-provided local RFC text files.
    """

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        cache_ttl: int = 3600,
        local_dir: str | Path | None = None,
    ) -> None:
        """Initialize cache tiers and configuration."""
        self._memory: dict[str, tuple[dict, float]] = {}
        # Each record is kept with the time the memory tier took it, which
        # decides its expiry, and with the time it was fetched.
        self._records: dict[str, tuple[CachedRecord, float]] = {}
        self._cache_dir = Path(cache_dir) if cache_dir else None
        self._cache_ttl = cache_ttl
        self._local_dir = Path(local_dir) if local_dir else None

    def get(self, rfc_id: str, any_age: bool = False) -> Optional[dict]:
        """Look up *rfc_id* in memory, then disk.

        Args:
            rfc_id: RFC id (e.g. "rfc4271" or "4271").
            any_age: Serve an entry older than the TTL instead of treating it
                as a miss.

        Returns:
            The cached entry, or None on a miss.
        """
        rfc_id = self.normalize_id(rfc_id)

        # Memory tier.
        if rfc_id in self._memory:
            entry, ts = self._memory[rfc_id]
            if any_age or time.time() - ts < self._cache_ttl:
                return entry
            del self._memory[rfc_id]

        # Disk tier.
        if self._cache_dir is not None:
            disk_entry = self._read_disk(rfc_id, any_age)
            if disk_entry is not None:
                self._memory[rfc_id] = (disk_entry, time.time())
                return disk_entry

        return None

    def put(self, rfc_id: str, text: str, content_hash: str, source: str) -> None:
        """Store an RFC in both memory and disk tiers."""
        rfc_id = self.normalize_id(rfc_id)
        entry = {
            "text": text,
            "content_hash": content_hash,
            "source": source,
        }
        self._memory[rfc_id] = (entry, time.time())

        if self._cache_dir is not None:
            self._write_disk(rfc_id, text, content_hash, source)

    def get_record(self, rfc_id: str, any_age: bool = False) -> Optional[CachedRecord]:
        """Look up the RFC Editor record for *rfc_id*.

        The record tier is separate from the text tier: it lives in
        ``record.json``, never ``meta.json``, so a directory holding only a
        record stays a miss for :meth:`get`.

        Args:
            rfc_id: RFC id (e.g. "rfc4271" or "4271").
            any_age: Serve a record older than the TTL instead of treating it
                as a miss.

        Returns:
            The record with the time it was fetched, or None on a miss. A
            stored record with no fetch time is a miss at any age: a record is
            never served undated.
        """
        rfc_id = self.normalize_id(rfc_id)

        if rfc_id in self._records:
            cached, ts = self._records[rfc_id]
            if any_age or time.time() - ts < self._cache_ttl:
                return cached
            del self._records[rfc_id]

        if self._cache_dir is not None:
            record_path = self._cache_dir / rfc_id / "record.json"
            if record_path.is_file():
                try:
                    with open(record_path) as f:
                        stored = json.load(f)
                    fetch_time = stored.get("fetch_time")
                    if fetch_time is not None and (
                        any_age or time.time() - fetch_time < self._cache_ttl
                    ):
                        cached = CachedRecord(stored["record"], fetch_time)
                        self._records[rfc_id] = (cached, time.time())
                        return cached
                except (json.JSONDecodeError, KeyError, AttributeError, OSError) as exc:
                    logger.warning(
                        "Failed to read record cache for %s: %s", rfc_id, exc
                    )
        return None

    def put_record(self, rfc_id: str, record: dict) -> float:
        """Store the RFC Editor record in memory and, when enabled, on disk.

        Args:
            rfc_id: RFC id (e.g. "rfc4271" or "4271").
            record: The record, as the RFC Editor published it.

        Returns:
            The fetch time stored with the record, in seconds since the epoch.
        """
        rfc_id = self.normalize_id(rfc_id)
        fetch_time = time.time()
        self._records[rfc_id] = (CachedRecord(record, fetch_time), fetch_time)

        if self._cache_dir is not None:
            rfc_dir = self._cache_dir / rfc_id
            try:
                rfc_dir.mkdir(parents=True, exist_ok=True)
                with open(rfc_dir / "record.json", "w") as f:
                    json.dump({"fetch_time": fetch_time, "record": record}, f)
            except OSError as exc:
                logger.warning("Failed to write record cache for %s: %s", rfc_id, exc)
        return fetch_time

    def get_local(self, rfc_id: str) -> Optional[dict]:
        """Check local RFC directory for a matching file.

        An id has no capitals, but a user's file name may: ``MQTT-3.1.1.txt`` is
        found for ``mqtt-3.1.1``. A name without them comes first.
        """
        if self._local_dir is None:
            return None

        rfc_id = self.normalize_id(rfc_id)
        try:
            files = sorted(self._local_dir.iterdir(), reverse=True)
        except (FileNotFoundError, NotADirectoryError):
            return None
        for ext in (".txt", ".text", ""):
            for path in files:
                if path.name.lower() != f"{rfc_id}{ext}" or not path.is_file():
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
                content_hash = hashlib.sha256(text.encode()).hexdigest()
                return {
                    "text": text,
                    "content_hash": content_hash,
                    "source": str(path),
                }
        return None

    @staticmethod
    def normalize_id(rfc_id: str) -> str:
        """Normalize to lowercase, reject path traversal attempts."""
        rfc_id = rfc_id.lower().strip()
        if ".." in rfc_id or "/" in rfc_id or "\\" in rfc_id:
            raise ValueError(f"Invalid RFC ID: {rfc_id!r}")
        if rfc_id.startswith("rfc"):
            return rfc_id
        if rfc_id.isdigit():
            return f"rfc{rfc_id}"
        return rfc_id

    def _read_disk(self, rfc_id: str, any_age: bool = False) -> Optional[dict]:
        """Read cached RFC from disk if present and, unless *any_age*, not stale."""
        rfc_dir = self._cache_dir / rfc_id  # type: ignore[union-attr]
        meta_path = rfc_dir / "meta.json"
        raw_path = rfc_dir / "raw.txt"

        if not meta_path.is_file() or not raw_path.is_file():
            return None

        try:
            with open(meta_path) as f:
                meta = json.load(f)
            fetch_time = meta.get("fetch_time", 0)
            if not any_age and time.time() - fetch_time >= self._cache_ttl:
                return None
            text = raw_path.read_text(encoding="utf-8", errors="replace")
            return {
                "text": text,
                "content_hash": meta.get("content_hash", ""),
                "source": meta.get("source", ""),
            }
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Failed to read disk cache for %s: %s", rfc_id, exc)
            return None

    def _write_disk(
        self, rfc_id: str, text: str, content_hash: str, source: str
    ) -> None:
        """Write RFC text and metadata to disk cache."""
        rfc_dir = self._cache_dir / rfc_id  # type: ignore[union-attr]
        try:
            rfc_dir.mkdir(parents=True, exist_ok=True)
            (rfc_dir / "raw.txt").write_text(text, encoding="utf-8")
            meta = {
                "content_hash": content_hash,
                "source": source,
                "fetch_time": time.time(),
            }
            with open(rfc_dir / "meta.json", "w") as f:
                json.dump(meta, f, indent=2)
        except OSError as exc:
            logger.warning("Failed to write disk cache for %s: %s", rfc_id, exc)
