"""The reason a file fell back from Tier 1 must survive to disk (defect D3).

The builder computed a ``tier1_failures`` summary and returned it, but never
wrote it into the index, and it was assembled only from freshly-extracted
files.  So after one rebuild a cached-degraded entry carried a ``parse_tier``
of ``"lexer"`` with no recoverable explanation -- which is exactly the state
39 QUIC files were found in, their original errors unrecoverable.
"""

from __future__ import annotations

import json
import os

import pytest

from ivy_lsp.core.workspace.detection import WorkspaceConfig
from ivy_lsp.lsp.index_builder import IndexBuilder, _extract_one_file

pytestmark = pytest.mark.unit

# Lexes fine but cannot parse, so Tier 1 raises and Tier 2 takes over.
UNPARSEABLE_IVY = "#lang ivy1.7\naction ) ( } broken {\n"
VALID_IVY = "#lang ivy1.7\ntype packet\n"


@pytest.fixture
def workspace(tmp_path):
    """Workspace with one parseable and one unparseable .ivy file."""
    proto_dir = tmp_path / "protocol-testing" / "quic"
    proto_dir.mkdir(parents=True)
    (proto_dir / "good.ivy").write_text(VALID_IVY)
    (proto_dir / "broken.ivy").write_text(UNPARSEABLE_IVY)
    return str(tmp_path), str(proto_dir)


def _resolver_config(ws_root: str, proto_dir: str) -> dict:
    from ivy_lsp.core.indexer.include_resolver import IncludeResolver

    return IncludeResolver(
        workspace_root=ws_root,
        exclude_paths=[],
        include_paths=[os.path.relpath(proto_dir, ws_root)],
        workspace_layers=[],
    ).to_config_dict()


class TestParseErrorInManifestEntry:
    """A degraded manifest entry must carry its reason."""

    def test_degraded_entry_records_the_reason(self, workspace):
        ws_root, proto_dir = workspace
        result = _extract_one_file(
            filepath=os.path.join(proto_dir, "broken.ivy"),
            protocol_dir=proto_dir,
            resolver_config=_resolver_config(ws_root, proto_dir),
            fast=False,
            parser_timeout=5.0,
        )

        if result.tier_label == "ast":
            pytest.skip("Tier 1 unavailable or accepted the sample")

        assert result.manifest_entry.get(
            "parse_error"
        ), "degraded entry carries no reason"

    def test_clean_entry_has_no_parse_error(self, workspace):
        ws_root, proto_dir = workspace
        result = _extract_one_file(
            filepath=os.path.join(proto_dir, "good.ivy"),
            protocol_dir=proto_dir,
            resolver_config=_resolver_config(ws_root, proto_dir),
            fast=False,
            parser_timeout=5.0,
        )

        if result.tier_label != "ast":
            pytest.skip("Tier 1 unavailable")

        assert "parse_error" not in result.manifest_entry


class TestParseErrorSurvivesTheCache:
    """A cached degraded entry must still be reportable."""

    def _build(self, ws_root: str, proto_dir: str, force: bool) -> dict:
        builder = IndexBuilder(
            workspace_root=ws_root,
            workspace_config=WorkspaceConfig(
                workspace_root=ws_root, detected_by="test"
            ),
            fast=False,
            force=force,
            workers=1,
        )
        return builder.build_protocol(proto_dir)

    def test_reason_is_written_to_the_manifest_on_disk(self, workspace):
        ws_root, proto_dir = workspace
        first = self._build(ws_root, proto_dir, force=True)
        if first.get("parse_tiers", {}).get("lexer", 0) == 0:
            pytest.skip("Tier 1 unavailable or accepted the sample")

        manifest_path = os.path.join(proto_dir, ".ivy-index", "manifest.json")
        with open(manifest_path) as fh:
            manifest = json.load(fh)
        entry = manifest["files"]["broken.ivy"]
        assert entry["parse_tier"] != "ast"
        assert entry.get("parse_error"), "manifest lost the reason"

    def test_second_build_still_reports_the_failure(self, workspace):
        """The rebuild is all cache hits; the failure must not vanish."""
        ws_root, proto_dir = workspace
        first = self._build(ws_root, proto_dir, force=True)
        if first.get("parse_tiers", {}).get("lexer", 0) == 0:
            pytest.skip("Tier 1 unavailable or accepted the sample")
        assert first.get("tier1_failures"), "first build reported no failure"

        second = self._build(ws_root, proto_dir, force=False)
        assert second["parse_tiers"].get("lexer"), "expected a cached lexer entry"
        assert second.get(
            "tier1_failures"
        ), "cached degradation reported no reason on rebuild"
        reported = {
            f for entry in second["tier1_failures"] for f in entry["files_sample"]
        }
        assert "broken.ivy" in reported
