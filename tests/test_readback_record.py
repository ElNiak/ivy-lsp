"""Read-backs are keyed by witness content, so they survive a reindex."""

import sys
from pathlib import Path

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))

from ivy_lsp.core.semantic.readback import (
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
