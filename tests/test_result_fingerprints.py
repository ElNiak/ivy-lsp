"""The result-fingerprint ledger, and the freshness predicate it records for."""

import json
import os

import pytest

from ivy_lsp.mcp.tools.verification_cache import (
    RESULT_FINGERPRINTS_FILENAME,
    CacheEntry,
    append_fingerprint,
    cache_is_fresh,
    content_sha_for,
    get_file_mtime,
    load_fingerprints,
)


def _fingerprint(**overrides) -> CacheEntry:
    """A cache entry with the fingerprint fields the ledger actually stores."""
    fields = {
        "result": {"success": True, "diagnostics": []},
        "file_mtime": 123.5,
        "include_mtimes": {"/a/b.ivy": 7.0},
        "content_sha": "deadbeef",
        "closure_complete": True,
    }
    fields.update(overrides)
    return CacheEntry(**fields)


@pytest.mark.unit
def test_an_appended_fingerprint_reloads(tmp_path):
    append_fingerprint(
        str(tmp_path),
        ("/a/f.ivy", "this", None, 0),
        _fingerprint(),
        tool="ivy_verify",
        status="PASS",
    )
    record = load_fingerprints(str(tmp_path))[("/a/f.ivy", "this", None, 0)]
    assert record["content_sha"] == "deadbeef"
    assert record["include_mtimes"] == {"/a/b.ivy": 7.0}
    assert record["closure_complete"] is True
    assert record["tool"] == "ivy_verify"
    assert record["ts"]


@pytest.mark.unit
def test_loading_an_absent_ledger_is_empty(tmp_path):
    assert load_fingerprints(str(tmp_path)) == {}


@pytest.mark.unit
def test_the_ledger_never_stores_a_result():
    """A ledger dates a verdict; it must never be able to serve one.

    The moment a result is on disk, a caller can skip a verification on the
    strength of a file -- and `cache_is_fresh` is the only thing standing
    between that and a stale PASS.
    """
    import inspect

    from ivy_lsp.mcp.tools import verification_cache

    source = inspect.getsource(verification_cache.append_fingerprint)
    body = source.split('"""', 2)[-1]
    assert '"result"' not in body
    assert "entry.result" not in body


@pytest.mark.unit
def test_a_result_is_not_persisted(tmp_path):
    append_fingerprint(
        str(tmp_path),
        ("/a/f.ivy", None, None, 0),
        _fingerprint(),
        tool="ivy_verify",
        status="PASS",
    )
    assert "result" not in load_fingerprints(str(tmp_path))[("/a/f.ivy", None, None, 0)]


@pytest.mark.unit
def test_a_whole_file_key_round_trips_as_none(tmp_path):
    """``isolate=None`` is the default ivy_verify key; it must not become "None"."""
    append_fingerprint(
        str(tmp_path),
        ("/a/f.ivy", None, None, 0),
        _fingerprint(),
        tool="ivy_verify",
        status="FAIL",
    )
    assert list(load_fingerprints(str(tmp_path))) == [("/a/f.ivy", None, None, 0)]


@pytest.mark.unit
def test_the_latest_record_for_a_key_wins(tmp_path):
    """Append-only: a re-verification supersedes without rewriting the file."""
    for status in ("INCOMPLETE", "FAIL", "PASS"):
        append_fingerprint(
            str(tmp_path),
            ("/a/f.ivy", None, None, 0),
            _fingerprint(),
            tool="ivy_verify",
            status=status,
        )
    path = tmp_path / RESULT_FINGERPRINTS_FILENAME
    assert (
        len(path.read_text().splitlines()) == 3
    ), "records were rewritten, not appended"
    assert (
        load_fingerprints(str(tmp_path))[("/a/f.ivy", None, None, 0)]["status"]
        == "PASS"
    )


@pytest.mark.unit
def test_isolate_slots_stay_separate(tmp_path):
    """A whole-file run and an isolate run are different verifications."""
    append_fingerprint(
        str(tmp_path),
        ("/a/f.ivy", None, None, 0),
        _fingerprint(),
        tool="ivy_verify",
        status="PASS",
    )
    append_fingerprint(
        str(tmp_path),
        ("/a/f.ivy", "this", None, 0),
        _fingerprint(),
        tool="ivy_compile",
        status="SUCCESS",
    )
    loaded = load_fingerprints(str(tmp_path))
    assert loaded[("/a/f.ivy", None, None, 0)]["status"] == "PASS"
    assert loaded[("/a/f.ivy", "this", None, 0)]["status"] == "SUCCESS"


@pytest.mark.unit
def test_a_non_verdict_status_is_recorded_verbatim(tmp_path):
    """A timeout is a fingerprint like any other.

    Freshness and verdict are two axes. Dropping INCOMPLETE would leave the
    only protocol whose verifies never complete with an empty ledger, which
    reads as "nothing recorded" rather than "recorded, and it timed out".
    """
    append_fingerprint(
        str(tmp_path),
        ("/a/f.ivy", None, None, 0),
        _fingerprint(),
        tool="ivy_verify",
        status="INCOMPLETE",
    )
    assert (
        load_fingerprints(str(tmp_path))[("/a/f.ivy", None, None, 0)]["status"]
        == "INCOMPLETE"
    )


@pytest.mark.unit
def test_a_torn_line_costs_one_record_not_the_ledger(tmp_path):
    """The reason the ledger is append-only rather than a whole-file replace."""
    append_fingerprint(
        str(tmp_path),
        ("/a/f.ivy", None, None, 0),
        _fingerprint(),
        tool="ivy_verify",
        status="PASS",
    )
    append_fingerprint(
        str(tmp_path),
        ("/a/g.ivy", None, None, 0),
        _fingerprint(),
        tool="ivy_verify",
        status="FAIL",
    )
    path = tmp_path / RESULT_FINGERPRINTS_FILENAME
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"key": "/a/h.ivy\\u0000", "tru\n')
    loaded = load_fingerprints(str(tmp_path))
    assert set(loaded) == {("/a/f.ivy", None, None, 0), ("/a/g.ivy", None, None, 0)}


@pytest.mark.unit
def test_a_key_without_a_separator_is_skipped_not_guessed(tmp_path):
    path = tmp_path / RESULT_FINGERPRINTS_FILENAME
    path.write_text(json.dumps({"key": "/a/f.ivy", "status": "PASS"}) + "\n")
    assert load_fingerprints(str(tmp_path)) == {}


@pytest.mark.unit
def test_compaction_collapses_superseded_records(tmp_path, monkeypatch):
    """Past the cap, the ledger keeps one record per key and no verdict is lost."""
    monkeypatch.setattr(
        "ivy_lsp.mcp.tools.verification_cache.FINGERPRINT_LEDGER_MAX_BYTES", 1
    )
    for status in ("INCOMPLETE", "FAIL", "PASS"):
        append_fingerprint(
            str(tmp_path),
            ("/a/f.ivy", None, None, 0),
            _fingerprint(),
            tool="ivy_verify",
            status=status,
        )
    path = tmp_path / RESULT_FINGERPRINTS_FILENAME
    assert len(path.read_text().splitlines()) == 1
    assert (
        load_fingerprints(str(tmp_path))[("/a/f.ivy", None, None, 0)]["status"]
        == "PASS"
    )


@pytest.mark.unit
def test_the_ledger_directory_is_created(tmp_path):
    """A protocol that has never been indexed still gets its result dated."""
    index_dir = tmp_path / "never-existed" / ".ivy-index"
    append_fingerprint(
        str(index_dir),
        ("/a/f.ivy", None, None, 0),
        _fingerprint(),
        tool="ivy_verify",
        status="PASS",
    )
    assert (index_dir / RESULT_FINGERPRINTS_FILENAME).is_file()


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


@pytest.mark.unit
def test_a_ledger_that_is_a_link_is_not_written_through(tmp_path):
    """A link in the folder can have come with the workspace."""
    own = tmp_path / "of-the-user"
    own.write_text("keep me\n")
    index_dir = tmp_path / ".ivy-index"
    index_dir.mkdir()
    (index_dir / RESULT_FINGERPRINTS_FILENAME).symlink_to(own)

    with pytest.raises(OSError):
        append_fingerprint(
            str(index_dir),
            ("/a/f.ivy", None, None, 0),
            _fingerprint(),
            tool="ivy_verify",
            status="PASS",
        )

    assert own.read_text() == "keep me\n"
