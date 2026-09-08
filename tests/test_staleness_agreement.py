"""The two staleness surfaces must agree on an empty manifest.

``WorkspaceContext._check_staleness`` and ``IndexBuilder.check_status`` are
line-for-line parallel implementations of the same decision, reached by
different callers: the offline index loader and ``ivy_index(status=True)``.
An empty ``files`` map is the one case where they historically disagreed.

The disagreement is expensive rather than cosmetic.  ``build_mcp_model()``
accepts the pre-built offline index only when *no* protocol was skipped, so a
single protocol answering ``stale_major`` discards the whole merge and forces a
full workspace rebuild of the semantic model -- which exceeds the 600-second
tool timeout, taking ``ivy_coverage`` and ``ivy_diagnostics(mode=full)`` down
with it.
"""

import json

from ivy_lsp.core.workspace.context import WorkspaceContext
from ivy_lsp.core.workspace.detection import WorkspaceConfig
from ivy_lsp.lsp.index_builder import IndexBuilder

EMPTY_MANIFEST = {"version": 2, "files": {}}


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


def test_source_less_protocol_reads_fresh_on_both_surfaces(tmp_path):
    """A protocol with no ``.ivy`` files is fresh, never permanently stale.

    ``patterns`` ships zero sources, so an empty manifest describes it
    correctly.  Reporting it stale makes it skipped forever, and one skipped
    protocol is enough for ``build_mcp_model()`` to reject the offline index
    and rebuild the semantic model from scratch, which hits the 600-second
    timeout on every call.
    """
    proto_dir = _make_protocol(tmp_path, with_source=False)

    context_status, builder_status = _both_surfaces(tmp_path, proto_dir)

    assert context_status == "fresh"
    assert builder_status == "fresh"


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
