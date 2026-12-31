"""The two staleness surfaces must agree on an empty manifest.

``WorkspaceContext._check_staleness`` and ``IndexBuilder.check_status`` are
line-for-line parallel implementations of the same decision, reached by
different callers: the offline index loader and ``ivy_index(action="status")``.
An empty ``files`` map is the one case where they historically disagreed.

The disagreement is expensive rather than cosmetic.  ``build_mcp_model()``
accepts the pre-built offline index only when *no* protocol was skipped, so a
single protocol answering ``stale_major`` discards the whole merge and forces a
full workspace rebuild of the semantic model -- which exceeds the 600-second
tool timeout, taking ``ivy_coverage`` and ``ivy_diagnostics(mode=full)`` down
with it.
"""

import hashlib
import json
import os

import pytest

from ivy_lsp.core.workspace.context import WorkspaceContext, read_stored_manifests
from ivy_lsp.core.workspace.detection import WorkspaceConfig
from ivy_lsp.lsp.index_builder import INDEX_FORMAT_VERSION, IndexBuilder

EMPTY_MANIFEST = {"version": INDEX_FORMAT_VERSION, "files": {}}


def _make_protocol(tmp_path, with_source: bool):
    """Build a protocol directory whose index manifest describes no files.

    Args:
        tmp_path: The pytest ``tmp_path`` fixture value.
        with_source: Whether to place a ``.ivy`` file beside the index.

    Returns:
        The protocol directory path.
    """
    proto_dir = tmp_path / "protocol-testing" / "patterns"
    proto_dir.mkdir(parents=True)
    if with_source:
        (proto_dir / "main.ivy").write_text("#lang ivy1.7\n")

    index_dir = proto_dir / ".ivy-index"
    index_dir.mkdir()
    (index_dir / "manifest.json").write_text(json.dumps(EMPTY_MANIFEST))
    return proto_dir


def _both_surfaces(tmp_path, proto_dir):
    """Ask both staleness implementations about the same protocol directory.

    Args:
        tmp_path: Workspace root handed to the :class:`IndexBuilder`.
        proto_dir: The protocol directory to judge.

    Returns:
        ``(context_status, builder_status)`` as plain strings.
    """
    manifest = json.loads((proto_dir / ".ivy-index" / "manifest.json").read_text())

    context_status = WorkspaceContext._check_staleness(manifest, str(proto_dir)).status

    config = WorkspaceConfig(workspace_root=str(tmp_path), detected_by="test")
    builder = IndexBuilder(str(tmp_path), config)
    builder_status = builder.check_status(str(proto_dir))["status"]

    return context_status, builder_status


def test_source_less_protocol_reads_empty_on_both_surfaces(tmp_path):
    """A protocol with no ``.ivy`` files is ``empty``, never permanently stale.

    ``patterns`` ships zero sources, so an empty manifest describes it
    correctly.  Reporting it stale makes it skipped forever, and one skipped
    protocol is enough for ``build_mcp_model()`` to reject the offline index
    and rebuild the semantic model from scratch, which hits the 600-second
    timeout on every call.  ``fresh`` hid it as a protocol with something to
    be fresh about; ``empty`` names the state, and the loader leaves such a
    directory out of ``protocol_indexes`` (Engine Landing ticket 49).
    """
    proto_dir = _make_protocol(tmp_path, with_source=False)

    context_status, builder_status = _both_surfaces(tmp_path, proto_dir)

    assert context_status == "empty"
    assert builder_status == "empty"


def test_destroyed_index_reads_stale_major_on_both_surfaces(tmp_path):
    """An empty manifest beside real sources means the index was destroyed.

    This is the case the empty-manifest branch exists for, and it must keep
    answering ``stale_major``.  Calling it fresh would serve an index that
    describes none of the files on disk, so symbol lookups and coverage
    queries would silently return nothing instead of triggering a rebuild.
    """
    proto_dir = _make_protocol(tmp_path, with_source=True)

    context_status, builder_status = _both_surfaces(tmp_path, proto_dir)

    assert context_status == "stale_major"
    assert builder_status == "stale_major"


def _make_indexed_protocol(
    tmp_path, *, recorded_text: str, on_disk_text: str, record_sha: bool = True
):
    """Build a protocol whose manifest describes one file with a stale mtime.

    The manifest always records an mtime far enough in the past to exceed the
    one-second tolerance, so the mtime check alone always says "changed".  What
    varies is whether the recorded ``sha256`` still matches the bytes on disk.

    Args:
        tmp_path: The pytest ``tmp_path`` fixture value.
        recorded_text: Content the manifest's ``sha256`` is computed over.
        on_disk_text: Content actually written to the file.
        record_sha: Whether to record a ``sha256`` at all.

    Returns:
        The protocol directory path.
    """
    proto_dir = tmp_path / "protocol-testing" / "apt"
    proto_dir.mkdir(parents=True)
    source = proto_dir / "main.ivy"
    source.write_text(on_disk_text)

    meta = {"mtime": os.path.getmtime(source) - 5000.0, "size": len(on_disk_text)}
    if record_sha:
        meta["sha256"] = hashlib.sha256(recorded_text.encode()).hexdigest()

    index_dir = proto_dir / ".ivy-index"
    index_dir.mkdir()
    (index_dir / "manifest.json").write_text(
        json.dumps({"version": INDEX_FORMAT_VERSION, "files": {"main.ivy": meta}})
    )
    return proto_dir


def test_mtime_drift_with_identical_content_reads_fresh(tmp_path):
    """An untouched file whose mtime moved is fresh, on both surfaces.

    This is the ``apt`` case measured 2026-09-10: a PANTHER run rewrites the
    mirrored sources under ``apt_protocols/`` with byte-identical content, so
    121 of 330 files drift in mtime while every ``sha256`` still matches.  The
    mtime-only check called that ``stale_major``, which forced a rebuild of all
    330 files on every model load -- roughly 13 minutes against a 600-second
    budget, so the build could never finish.
    """
    proto_dir = _make_indexed_protocol(
        tmp_path, recorded_text="#lang ivy1.7\n", on_disk_text="#lang ivy1.7\n"
    )

    context_status, builder_status = _both_surfaces(tmp_path, proto_dir)

    assert context_status == "fresh"
    assert builder_status == "fresh"


def test_genuine_content_change_still_reads_stale(tmp_path):
    """Real edits must still be caught once mtime stops being the authority.

    The whole point of hashing is to ignore mtime churn, so this guards the
    other direction: content that actually differs from the recorded digest is
    stale however the timestamps look.
    """
    proto_dir = _make_indexed_protocol(
        tmp_path,
        recorded_text="#lang ivy1.7\n",
        on_disk_text="#lang ivy1.7\nrelation r\n",
    )

    context_status, builder_status = _both_surfaces(tmp_path, proto_dir)

    assert context_status == "stale_major"
    assert builder_status == "stale_major"


def test_missing_sha256_falls_back_to_the_mtime_verdict(tmp_path):
    """Without a recorded digest there is nothing to compare, so mtime rules.

    Older manifests may predate the ``sha256`` field.  Treating an absent digest
    as "unchanged" would serve a stale index silently, so the conservative
    mtime answer is kept.
    """
    proto_dir = _make_indexed_protocol(
        tmp_path,
        recorded_text="#lang ivy1.7\n",
        on_disk_text="#lang ivy1.7\n",
        record_sha=False,
    )

    context_status, builder_status = _both_surfaces(tmp_path, proto_dir)

    assert context_status == "stale_major"
    assert builder_status == "stale_major"


def test_absent_manifest_with_no_sources_reads_empty(tmp_path):
    """A placeholder protocol with no index and no sources is ``empty``.

    ``http/`` (a lone ``.gitkeep``) and ``system/`` (empty scaffold
    subdirectories) have no ``.ivy-index/`` at all.  ``check_status`` answered
    ``stale_major`` unconditionally when the manifest file was absent, so they
    could never leave the rebuild set -- a rebuild writes nothing for a protocol
    with no sources, so the condition was permanent.

    Only the builder surface is exercised: ``_check_staleness`` takes an
    already-loaded manifest, so "no manifest at all" cannot reach it.
    """
    proto_dir = tmp_path / "protocol-testing" / "http"
    proto_dir.mkdir(parents=True)
    (proto_dir / ".gitkeep").write_text("")

    config = WorkspaceConfig(workspace_root=str(tmp_path), detected_by="test")
    builder = IndexBuilder(str(tmp_path), config)

    assert builder.check_status(str(proto_dir))["status"] == "empty"


def test_absent_manifest_with_sources_reads_stale_major(tmp_path):
    """An unindexed protocol that has sources genuinely needs building."""
    proto_dir = tmp_path / "protocol-testing" / "newproto"
    proto_dir.mkdir(parents=True)
    (proto_dir / "main.ivy").write_text("#lang ivy1.7\n")

    config = WorkspaceConfig(workspace_root=str(tmp_path), detected_by="test")
    builder = IndexBuilder(str(tmp_path), config)

    assert builder.check_status(str(proto_dir))["status"] == "stale_major"


@pytest.mark.parametrize("indexed", [True, False])
def test_a_closed_folder_is_the_reason_on_both_surfaces(tmp_path, indexed):
    """No build can renew the index before the folder is open."""
    proto_dir = _make_protocol(tmp_path, with_source=False)
    if not indexed:
        (proto_dir / ".ivy-index" / "manifest.json").unlink()
    closed = proto_dir / "src"
    closed.mkdir(mode=0)
    try:
        status = IndexBuilder(str(tmp_path), None).check_status(str(proto_dir))
        [stored] = read_stored_manifests(str(tmp_path))
    finally:
        closed.chmod(0o755)
    assert status["status"] == "stale_major"
    assert status["reason"] == (stored.reason if indexed else stored.refusal)
    assert status["reason"].startswith(f"{closed} cannot be read or entered")
