"""The preserved-output store: never rotated, named by the content's digest.

A preserved output is kept whole at
``<home>/.panther-ivy/preserved/<sub-kind>/<sha256 hex>``, written once
without a lock through a temporary file renamed to its digest name, and
skipped when the name is there. A home comes only from a protocol the caller
names; a run that names none preserves nothing and says so.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ivy_lsp.mcp.tools import full_output, preserved
from ivy_lsp.mcp.tools import record_schema as rs

pytestmark = pytest.mark.unit

_BYTES = b"Isolate this:\n    bgp_t.ivy: line 3: guarantee ... PASS\n"


@pytest.fixture
def ctx(tmp_path):
    (tmp_path / "protocol-testing" / "bgp").mkdir(parents=True)
    return SimpleNamespace(root=str(tmp_path))


def _store(tmp_path: Path, sub_kind: str = "tool_output") -> Path:
    return (
        tmp_path / "protocol-testing" / "bgp" / ".panther-ivy" / "preserved" / sub_kind
    )


# ---------------------------------------------------------------------------
# The closed names
# ---------------------------------------------------------------------------


def test_the_store_directory_and_the_five_sub_kinds_are_closed():
    assert rs.PRESERVED_DIR == "preserved"
    assert rs.PRESERVED_SUB_KINDS == (
        "prompt",
        "ai_output",
        "agent_reply",
        "tool_output",
        "dossier",
    )


@pytest.mark.parametrize("sub_kind", rs.PRESERVED_SUB_KINDS)
def test_no_sub_kind_is_a_name_the_ignore_file_matches(sub_kind):
    assert sub_kind not in {"build", "dist", "temp", "specs", "gnutls", ".venv"}
    assert "." not in sub_kind


# ---------------------------------------------------------------------------
# preserve(): the pointer, or why not
# ---------------------------------------------------------------------------


def test_a_named_home_keeps_the_bytes_under_their_full_digest(ctx, tmp_path):
    pointer = preserved.preserve(ctx, "bgp", "tool_output", _BYTES)

    digest = hashlib.sha256(_BYTES).hexdigest()
    assert pointer == {
        "digest": digest,
        "size": len(_BYTES),
        "sub_kind": "tool_output",
        "protocol": "bgp",
    }
    assert (_store(tmp_path) / digest).read_bytes() == _BYTES
    assert sorted(p.name for p in _store(tmp_path).iterdir()) == [digest]


def test_the_same_bytes_twice_are_one_file_written_once(ctx, tmp_path):
    first = preserved.preserve(ctx, "bgp", "tool_output", _BYTES)
    path = _store(tmp_path) / first["digest"]
    os.utime(path, (1_000_000, 1_000_000))

    assert preserved.preserve(ctx, "bgp", "tool_output", _BYTES) == first
    assert path.stat().st_mtime == 1_000_000, "the file already there is left as is"


def test_empty_bytes_are_preserved_too(ctx, tmp_path):
    pointer = preserved.preserve(ctx, "bgp", "tool_output", b"")
    assert pointer["size"] == 0
    assert (_store(tmp_path) / hashlib.sha256(b"").hexdigest()).read_bytes() == b""


@pytest.mark.parametrize("protocol", [None, ""])
def test_no_protocol_named_preserves_nothing(ctx, tmp_path, protocol):
    reason = preserved.preserve(ctx, protocol, "tool_output", _BYTES)
    assert reason.startswith(preserved.NOT_PRESERVED)
    assert "no protocol named" in reason
    assert not (tmp_path / "protocol-testing" / "bgp" / ".panther-ivy").exists()


@pytest.mark.parametrize("protocol", ["quic", "../bgp", "bgp/x"])
def test_a_protocol_that_names_no_home_preserves_nothing(ctx, tmp_path, protocol):
    reason = preserved.preserve(ctx, protocol, "tool_output", _BYTES)
    assert reason.startswith(preserved.NOT_PRESERVED)
    assert "names no home" in reason
    assert list(tmp_path.rglob("preserved")) == []


def test_the_reserved_plugin_home_is_a_home(ctx, tmp_path):
    pointer = preserved.preserve(ctx, "plugin", "tool_output", _BYTES)
    assert pointer["protocol"] == "plugin"
    store = tmp_path / "protocol-testing" / ".panther-ivy" / "preserved" / "tool_output"
    assert (store / pointer["digest"]).is_file()


def test_a_sub_kind_outside_the_closed_set_is_refused(ctx):
    with pytest.raises(ValueError, match="sub-kind"):
        preserved.preserve(ctx, "bgp", "tool-output", _BYTES)


def test_a_failed_write_says_so_and_never_raises(ctx):
    with patch.object(preserved.os, "replace", side_effect=OSError("disk full")):
        reason = preserved.preserve(ctx, "bgp", "tool_output", _BYTES)
    assert reason.startswith(preserved.NOT_PRESERVED)
    assert "failed" in reason and "disk full" in reason


# ---------------------------------------------------------------------------
# write_once(): the one idiom both stores use
# ---------------------------------------------------------------------------


def test_write_once_writes_through_a_tmp_name_and_leaves_none(tmp_path):
    seen: list[str] = []
    real_replace = os.replace

    def _spy(src, dst):
        seen.append(os.path.basename(src))
        return real_replace(src, dst)

    with patch.object(preserved.os, "replace", side_effect=_spy):
        path = preserved.write_once(tmp_path / "d", "abc", b"x")

    assert path == (tmp_path / "d" / "abc").resolve()
    assert path.read_bytes() == b"x"
    assert len(seen) == 1 and seen[0].endswith(".tmp") and seen[0].startswith(".abc.")
    assert [p.name for p in (tmp_path / "d").iterdir()] == ["abc"]


def test_write_once_skips_a_name_already_there(tmp_path):
    (tmp_path / "abc").write_bytes(b"first")
    preserved.write_once(tmp_path, "abc", b"second")
    assert (tmp_path / "abc").read_bytes() == b"first"


def test_the_session_folders_full_output_uses_the_same_write_once(tmp_path):
    content = b"header\n\nbody"
    with patch.object(preserved, "write_once", wraps=preserved.write_once) as shared:
        path = full_output.write_once(tmp_path, content)
    shared.assert_called_once_with(tmp_path, full_output.file_name(content), content)
    assert path.name == full_output.file_name(content)


# ---------------------------------------------------------------------------
# The IUT tool's one document
# ---------------------------------------------------------------------------


def test_the_iut_document_is_three_labelled_sections_in_order():
    doc = preserved.iut_document("out é", "err", "logs\n")
    assert doc == (
        b"stdout 6 bytes\nout \xc3\xa9\n"
        b"stderr 3 bytes\nerr\n"
        b"iut_logs 5 bytes\nlogs\n\n"
    )


def test_missing_iut_logs_are_an_empty_section():
    assert preserved.iut_document("", "", None).endswith(b"iut_logs 0 bytes\n\n")
