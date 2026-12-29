# tests/test_rfc_cache.py
"""Tests for RFC two-tier cache."""

import json
import os
import tempfile
import time

from ivy_lsp.core.rfc.cache import RfcCache


class TestMemoryTier:
    def setup_method(self):
        self.cache = RfcCache(cache_dir=None, cache_ttl=3600)

    def test_miss_returns_none(self):
        assert self.cache.get("rfc9000") is None

    def test_put_and_get(self):
        self.cache.put("rfc9000", "some text", "abc123", "https://example.com")
        entry = self.cache.get("rfc9000")
        assert entry is not None
        assert entry["text"] == "some text"
        assert entry["content_hash"] == "abc123"

    def test_ttl_expiry(self):
        self.cache = RfcCache(cache_dir=None, cache_ttl=0)
        self.cache.put("rfc9000", "text", "hash", "source")
        # TTL=0 means immediately stale
        time.sleep(0.01)
        assert self.cache.get("rfc9000") is None


class TestDiskTier:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.cache = RfcCache(cache_dir=self.tmpdir, cache_ttl=3600)

    def test_put_creates_files(self):
        self.cache.put("rfc4271", "BGP text", "hash123", "https://example.com")
        rfc_dir = os.path.join(self.tmpdir, "rfc4271")
        assert os.path.isfile(os.path.join(rfc_dir, "raw.txt"))
        assert os.path.isfile(os.path.join(rfc_dir, "meta.json"))

    def test_disk_fallback_on_memory_miss(self):
        self.cache.put("rfc4271", "BGP text", "hash123", "https://example.com")
        # Create a fresh cache instance pointing at same dir (empty memory)
        fresh = RfcCache(cache_dir=self.tmpdir, cache_ttl=3600)
        entry = fresh.get("rfc4271")
        assert entry is not None
        assert entry["text"] == "BGP text"

    def test_meta_json_content(self):
        self.cache.put("rfc4271", "text", "hash123", "https://src.com")
        meta_path = os.path.join(self.tmpdir, "rfc4271", "meta.json")
        with open(meta_path) as f:
            meta = json.load(f)
        assert meta["content_hash"] == "hash123"
        assert meta["source"] == "https://src.com"
        assert "fetch_time" in meta


class TestLocalFiles:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.local_dir = tempfile.mkdtemp()
        self.cache = RfcCache(
            cache_dir=self.tmpdir, cache_ttl=3600, local_dir=self.local_dir
        )

    def test_local_file_found(self):
        local_path = os.path.join(self.local_dir, "rfc4271.txt")
        with open(local_path, "w") as f:
            f.write("Local BGP content")
        entry = self.cache.get_local("rfc4271")
        assert entry is not None
        assert entry["text"] == "Local BGP content"

    def test_local_file_whose_name_holds_capitals(self):
        path = os.path.join(self.local_dir, "MQTT-3.1.1.txt")
        with open(path, "w") as f:
            f.write("a kept text")

        entry = self.cache.get_local("MQTT-3.1.1")

        assert entry is not None
        assert (entry["text"], entry["source"]) == ("a kept text", path)

    def test_local_directory_that_is_not_there(self):
        gone = os.path.join(self.local_dir, "gone")

        assert RfcCache(local_dir=gone).get_local("rfc4271") is None

    def test_local_file_not_found(self):
        assert self.cache.get_local("rfc9999") is None


def _age_on_disk(cache_dir: str, rfc_id: str, filename: str, seconds: float) -> float:
    """Move a stored entry's fetch time into the past, in the file the cache wrote.

    Returns:
        The fetch time now stored.
    """
    path = os.path.join(cache_dir, rfc_id, filename)
    with open(path) as f:
        stored = json.load(f)
    stored["fetch_time"] -= seconds
    with open(path, "w") as f:
        json.dump(stored, f)
    return stored["fetch_time"]


class TestTextAtAnyAge:
    """An aged text is a miss by default and a hit when any age is asked for."""

    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.cache = RfcCache(cache_dir=self.tmpdir, cache_ttl=3600)

    def _aged_on_disk(self) -> RfcCache:
        self.cache.put("rfc4271", "BGP text", "hash123", "https://example.com")
        _age_on_disk(self.tmpdir, "rfc4271", "meta.json", 7200)
        # A new instance has an empty memory tier, so the read reaches the disk.
        return RfcCache(cache_dir=self.tmpdir, cache_ttl=3600)

    def test_aged_text_on_disk_is_a_miss_by_default(self):
        assert self._aged_on_disk().get("rfc4271") is None

    def test_aged_text_on_disk_is_served_at_any_age(self):
        entry = self._aged_on_disk().get("rfc4271", any_age=True)
        assert entry is not None
        assert entry["text"] == "BGP text"
        assert entry["content_hash"] == "hash123"

    def test_aged_text_in_memory_is_served_at_any_age_and_kept(self):
        cache = RfcCache(cache_dir=None, cache_ttl=0)
        cache.put("rfc4271", "BGP text", "hash", "source")
        time.sleep(0.01)
        assert cache.get("rfc4271", any_age=True)["text"] == "BGP text"
        # The read did not evict the aged entry.
        assert cache.get("rfc4271", any_age=True)["text"] == "BGP text"
        assert cache.get("rfc4271") is None


class TestRecordTier:
    """The record tier returns a record with the time it was fetched."""

    RECORD = {"doc_id": "RFC4271", "status": "DRAFT STANDARD"}

    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.cache = RfcCache(cache_dir=self.tmpdir, cache_ttl=3600)

    def _fresh(self) -> RfcCache:
        return RfcCache(cache_dir=self.tmpdir, cache_ttl=3600)

    def _record_path(self) -> str:
        return os.path.join(self.tmpdir, "rfc4271", "record.json")

    def test_put_record_returns_the_fetch_time_it_stored(self):
        before = time.time()
        fetch_time = self.cache.put_record("rfc4271", self.RECORD)
        with open(self._record_path()) as f:
            stored = json.load(f)
        assert stored["fetch_time"] == fetch_time
        assert before <= fetch_time <= time.time()

    def test_record_comes_back_with_its_fetch_time(self):
        fetch_time = self.cache.put_record("rfc4271", self.RECORD)
        hit = self.cache.get_record("rfc4271")
        assert hit.record == self.RECORD
        assert hit.fetch_time == fetch_time

    def test_disk_hit_keeps_the_stored_fetch_time(self):
        self.cache.put_record("rfc4271", self.RECORD)
        stored = _age_on_disk(self.tmpdir, "rfc4271", "record.json", 600)
        fresh = self._fresh()
        assert fresh.get_record("rfc4271").fetch_time == stored
        # The second read is served from memory, with the same time.
        assert fresh.get_record("rfc4271").fetch_time == stored

    def test_aged_record_is_a_miss_by_default(self):
        self.cache.put_record("rfc4271", self.RECORD)
        _age_on_disk(self.tmpdir, "rfc4271", "record.json", 7200)
        assert self._fresh().get_record("rfc4271") is None

    def test_aged_record_on_disk_is_served_at_any_age_with_its_fetch_time(self):
        self.cache.put_record("rfc4271", self.RECORD)
        stored = _age_on_disk(self.tmpdir, "rfc4271", "record.json", 7200)
        hit = self._fresh().get_record("rfc4271", any_age=True)
        assert hit.record == self.RECORD
        assert hit.fetch_time == stored

    def test_aged_record_in_memory_is_served_at_any_age_and_kept(self):
        cache = RfcCache(cache_dir=None, cache_ttl=0)
        fetch_time = cache.put_record("rfc4271", self.RECORD)
        time.sleep(0.01)
        assert cache.get_record("rfc4271", any_age=True).fetch_time == fetch_time
        assert cache.get_record("rfc4271", any_age=True).record == self.RECORD
        assert cache.get_record("rfc4271") is None

    def test_record_with_no_fetch_time_is_a_miss_at_any_age(self):
        self.cache.put_record("rfc4271", self.RECORD)
        with open(self._record_path()) as f:
            stored = json.load(f)
        del stored["fetch_time"]
        with open(self._record_path(), "w") as f:
            json.dump(stored, f)
        assert self._fresh().get_record("rfc4271") is None
        assert self._fresh().get_record("rfc4271", any_age=True) is None
