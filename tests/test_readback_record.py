"""Read-backs are keyed by witness content, so they survive a reindex."""

import json
import sys
from pathlib import Path

import pytest

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))

from ivy_lsp.core.semantic.readback import (
    READBACK_FILENAME,
    ReadbackRecord,
    load_readbacks,
    save_readbacks,
    witness_hash,
)


def test_hash_is_stable_across_whitespace():
    assert witness_hash("a > 0 ;", "require") == witness_hash("a  >  0", "require")


def test_hash_changes_when_the_predicate_changes():
    assert witness_hash("a > 0", "require") != witness_hash("a >= 0", "require")


def test_hash_changes_when_the_kind_changes():
    assert witness_hash("a > 0", "require") != witness_hash("a > 0", "assert")


def test_hash_does_not_collapse_all_whitespace():
    """Pins the normalizer to collapsing whitespace runs, not deleting them.

    Distinct tokens separated only by whitespace ("not x") must not collide
    with the same tokens run together ("notx") — the normalizer must never
    be widened to `_WS.sub("", ...)`.
    """
    assert witness_hash("not x", "require") != witness_hash("notx", "require")


def test_roundtrip_through_disk(tmp_path):
    rec = ReadbackRecord(
        witness_hash=witness_hash("a > 0", "require"),
        rendering="Asserts that a is strictly greater than zero.",
        model="claude-opus-5",
        created_at="2026-09-09T00:00:00Z",
        req_ids=["rfc4271:4.2"],
    )
    save_readbacks(str(tmp_path), {rec.witness_hash: rec})
    back = load_readbacks(str(tmp_path))
    assert back[rec.witness_hash] == rec


def test_load_is_empty_when_absent(tmp_path):
    assert load_readbacks(str(tmp_path)) == {}


def test_load_returns_empty_for_non_object_json(tmp_path):
    """A valid-but-wrong-shape file (e.g. a JSON array) must not crash.

    `load_readbacks` documents itself as returning ``{}`` for unreadable or
    invalid content; a top-level JSON array is neither absent, unreadable,
    nor invalid JSON, but it is not the documented object shape either.
    """
    (tmp_path / READBACK_FILENAME).write_text(json.dumps(["not", "an", "object"]))
    assert load_readbacks(str(tmp_path)) == {}


def test_save_raises_when_the_target_cannot_be_created(tmp_path):
    """A lost LLM-generated rendering must surface as an error, not silence.

    `save_readbacks` calls `os.makedirs(index_dir, exist_ok=True)`; pointing
    it at a path that already exists as a plain file makes that raise
    `FileExistsError`, which must propagate rather than being logged away.
    """
    blocked = tmp_path / "not_a_directory"
    blocked.write_text("occupied")
    with pytest.raises(OSError):
        save_readbacks(str(blocked), {})
