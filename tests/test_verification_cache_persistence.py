"""Verification results survive a restart, and are keyed by content."""

import os
import sys
from pathlib import Path

import pytest

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))

from ivy_lsp.mcp.tools.verification_cache import (  # noqa: E402
    CacheEntry,
    cache_is_fresh,
    content_sha_for,
    get_file_mtime,
    load_cache,
    save_cache,
)


@pytest.mark.unit
def test_a_saved_cache_reloads(tmp_path):
    cache = {("f.ivy", "iso"): {"success": True, "content_sha": "abc"}}
    save_cache(str(tmp_path), cache)
    assert load_cache(str(tmp_path))[("f.ivy", "iso")]["success"] is True


@pytest.mark.unit
def test_loading_an_absent_cache_is_empty(tmp_path):
    assert load_cache(str(tmp_path)) == {}


@pytest.mark.unit
def test_a_real_cache_entry_round_trips(tmp_path):
    """The production value shape, not just the toy dict above."""
    entry = CacheEntry(
        result={"success": True, "diagnostics": [], "isolate": "this"},
        file_mtime=123.5,
        include_mtimes={"/a/b.ivy": 7.0},
        content_sha="deadbeef",
    )
    save_cache(str(tmp_path), {("/a/f.ivy", "this"): entry})
    payload = load_cache(str(tmp_path))[("/a/f.ivy", "this")]
    assert CacheEntry(**payload) == entry


@pytest.mark.unit
def test_a_whole_file_key_round_trips_as_none(tmp_path):
    """``isolate=None`` is the default ivy_verify key; it must not become "None"."""
    save_cache(str(tmp_path), {("/a/f.ivy", None): {"success": False}})
    assert list(load_cache(str(tmp_path))) == [("/a/f.ivy", None)]


@pytest.mark.unit
def test_a_corrupt_cache_file_reads_as_empty(tmp_path):
    (tmp_path / "verify_cache.json").write_text("{not json")
    assert load_cache(str(tmp_path)) == {}


def _entry(abs_path: str) -> CacheEntry:
    return CacheEntry(
        result={"success": True},
        file_mtime=get_file_mtime(abs_path),
        include_mtimes={},
        content_sha=content_sha_for(abs_path),
    )


@pytest.mark.unit
def test_a_touch_that_changed_no_bytes_stays_fresh(tmp_path):
    """The whole point of hashing: mtime moved, bytes did not."""
    src = tmp_path / "a.ivy"
    src.write_text("#lang ivy1.7\ntype cid\n")
    entry = _entry(str(src))
    os.utime(src, (1, 1))
    assert cache_is_fresh(entry, str(src))


@pytest.mark.unit
def test_changed_bytes_invalidate(tmp_path):
    src = tmp_path / "a.ivy"
    src.write_text("#lang ivy1.7\ntype cid\n")
    entry = _entry(str(src))
    src.write_text("#lang ivy1.7\ntype cid\ntype other\n")
    assert not cache_is_fresh(entry, str(src))


@pytest.mark.unit
def test_without_a_hash_freshness_falls_back_to_mtime(tmp_path):
    """No recorded hash is absence of evidence, never evidence of sameness."""
    src = tmp_path / "a.ivy"
    src.write_text("#lang ivy1.7\ntype cid\n")
    entry = CacheEntry(
        result={"success": True},
        file_mtime=get_file_mtime(str(src)),
        include_mtimes={},
    )
    assert cache_is_fresh(entry, str(src))
    os.utime(src, (1, 1))
    assert not cache_is_fresh(entry, str(src))


@pytest.mark.unit
def test_a_matching_hash_does_not_excuse_an_edited_include(tmp_path):
    """content_sha certifies the entry file alone; the closure still counts."""
    src = tmp_path / "a.ivy"
    src.write_text("#lang ivy1.7\ntype cid\n")
    inc = tmp_path / "b.ivy"
    inc.write_text("#lang ivy1.7\n")
    entry = CacheEntry(
        result={"success": True},
        file_mtime=get_file_mtime(str(src)),
        include_mtimes={str(inc): get_file_mtime(str(inc))},
        content_sha=content_sha_for(str(src)),
    )
    assert cache_is_fresh(entry, str(src))

    inc.write_text("#lang ivy1.7\ntype other\n")
    os.utime(inc, (1, 1))
    assert not cache_is_fresh(entry, str(src)), "stale include served a fresh verdict"


@pytest.mark.unit
def test_a_missing_file_has_no_hash(tmp_path):
    assert content_sha_for(str(tmp_path / "nope.ivy")) == ""
