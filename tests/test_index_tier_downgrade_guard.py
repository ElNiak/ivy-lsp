"""A fast rebuild must not silently replace a full-parse index.

``default_parse_tier`` records build *policy*, not capability: a ``--fast``
build writes ``lexer`` even where the parser was available. Because
``write_index_artifacts`` replaces ``manifest.json`` unconditionally, a fast
rebuild used to overwrite a healthy ``ast`` index with a strictly worse one and
say nothing -- and since ``build_mcp_model`` requires ``ast`` for the cached
graph, the whole workspace then fell back to the full rebuild that the 600s
timeout kills.

Measured on apt, 2026-09-08: the merged semantic model dropped from 23,304
nodes to 16,937, a 27% loss, with no error raised anywhere. The operator most
likely to reach for ``fast`` is the one whose full build just timed out, which
is exactly when a warning goes unread -- so the write is refused rather than
warned about, with an explicit opt-in to override.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))

from ivy_lsp.lsp.index_builder import IndexBuilder  # noqa: E402

pytestmark = pytest.mark.unit


def _write_manifest(index_dir: Path, tier: str) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "manifest.json").write_text(
        json.dumps({"version": 2, "default_parse_tier": tier, "files": {}})
    )


class TestExistingTierLookup:
    def test_reads_the_recorded_tier(self, tmp_path):
        _write_manifest(tmp_path / ".ivy-index", "ast")
        assert (
            IndexBuilder._existing_default_tier(str(tmp_path / ".ivy-index")) == "ast"
        )

    def test_absent_manifest_reads_as_none(self, tmp_path):
        assert IndexBuilder._existing_default_tier(str(tmp_path)) is None

    def test_unreadable_manifest_reads_as_none(self, tmp_path):
        """A damaged index must stay rebuildable, so this must not raise."""
        index_dir = tmp_path / ".ivy-index"
        index_dir.mkdir()
        (index_dir / "manifest.json").write_text("{ not json")
        assert IndexBuilder._existing_default_tier(str(index_dir)) is None


SAMPLE_IVY = (
    "#lang ivy1.7\n\ntype packet\n\nrelation seen(P:packet)\n\n"
    "after init {\n    seen(P) := false\n}\n"
)


@pytest.fixture
def workspace(tmp_path):
    """A real one-file protocol, so the guard is exercised through the builder."""
    from ivy_lsp.core.workspace.detection import WorkspaceConfig

    proto_dir = tmp_path / "protocol-testing" / "demo"
    proto_dir.mkdir(parents=True)
    (proto_dir / "types.ivy").write_text(SAMPLE_IVY)
    config = WorkspaceConfig(workspace_root=str(tmp_path), detected_by="test")
    return str(tmp_path), str(proto_dir), config


def _tier_on_disk(proto_dir: str):
    return IndexBuilder._existing_default_tier(os.path.join(proto_dir, ".ivy-index"))


class TestDowngradeIsRefusedThroughTheBuilder:
    """Drives build_protocol, so deleting the guard fails these."""

    def test_fast_over_an_ast_index_is_refused_and_writes_nothing(self, workspace):
        ws_root, proto_dir, config = workspace
        IndexBuilder(ws_root, config, fast=False).build_protocol(proto_dir)
        assert _tier_on_disk(proto_dir) == "ast"

        summary = IndexBuilder(ws_root, config, fast=True, force=True).build_protocol(
            proto_dir
        )

        assert summary["status"] == "refused_tier_downgrade"
        assert "ast" in summary["errors"][0]
        assert _tier_on_disk(proto_dir) == "ast", "the index was overwritten anyway"

    def test_the_opt_in_permits_it(self, workspace):
        ws_root, proto_dir, config = workspace
        IndexBuilder(ws_root, config, fast=False).build_protocol(proto_dir)

        summary = IndexBuilder(
            ws_root, config, fast=True, force=True, allow_tier_downgrade=True
        ).build_protocol(proto_dir)

        assert summary["status"] == "ok"
        assert _tier_on_disk(proto_dir) == "lexer"

    def test_a_first_fast_build_is_not_blocked(self, workspace):
        """Nothing to protect when no index exists."""
        ws_root, proto_dir, config = workspace
        summary = IndexBuilder(ws_root, config, fast=True).build_protocol(proto_dir)
        assert summary["status"] == "ok"
        assert _tier_on_disk(proto_dir) == "lexer"

    def test_upgrading_a_lexer_index_is_not_blocked(self, workspace):
        ws_root, proto_dir, config = workspace
        IndexBuilder(ws_root, config, fast=True).build_protocol(proto_dir)
        assert _tier_on_disk(proto_dir) == "lexer"

        summary = IndexBuilder(ws_root, config, fast=False, force=True).build_protocol(
            proto_dir
        )
        assert summary["status"] == "ok"
        assert _tier_on_disk(proto_dir) == "ast"


class TestDefaultWorkers:
    """Refusing `fast` only helps if the full build can actually finish.

    Indexing defaulted to one worker, so a large protocol's full parse could not
    complete inside any timeout it runs under -- which is what pushed callers
    onto `fast` in the first place. A pool that cannot start falls back to
    sequential, so a parallel default is safe where it cannot be honoured.
    """

    def test_is_parallel_where_cores_allow(self):
        from ivy_lsp.lsp.index_builder import default_workers

        assert default_workers() >= 1
        if (os.cpu_count() or 1) >= 4:
            assert default_workers() > 1, "a batch indexer should not default to serial"

    def test_leaves_headroom_and_is_capped(self):
        from ivy_lsp.lsp.index_builder import default_workers

        cpus = os.cpu_count() or 2
        assert default_workers() <= max(1, cpus - 2)
        assert default_workers() <= 8

    def test_the_mcp_index_tool_requests_them(self):
        """The tool builds under a call timeout, so it must not run serial."""
        import inspect

        from ivy_lsp.mcp.tools import analysis

        src = inspect.getsource(analysis)
        assert "workers=default_workers()" in src


class TestBuilderWiring:
    def test_guard_is_on_by_default(self):
        b = IndexBuilder(workspace_root=os.sep, workspace_config=None, fast=True)
        assert b.allow_tier_downgrade is False

    def test_opt_in_is_carried(self):
        b = IndexBuilder(
            workspace_root=os.sep,
            workspace_config=None,
            fast=True,
            allow_tier_downgrade=True,
        )
        assert b.allow_tier_downgrade is True
