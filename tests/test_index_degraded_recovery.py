"""A degraded index entry must be recoverable (defects D1 and D2).

D1: classify_files() keyed a cache hit on the file's own SHA alone, so a
``parse_tier`` of ``"lexer"`` -- which is a *transient* Tier-1 failure, not a
property of the file -- was copied forward verbatim on every later rebuild.
39 QUIC files were pinned that way, and fixing the parser un-degraded none.

D2: the ivy_index MCP tool exposed no ``force``, so a caller had no way to
re-parse a pinned entry short of editing the file.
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

from ivy_lsp.lsp.index_cache import CachedIndex, classify_files
from tests.helpers.mcp_helpers import extract_text, get_mcp_app

pytestmark = pytest.mark.unit

_TIER_LABELS = {"ast": "ast", "lexer": "lexer", "regex": "regex", "unknown": "unknown"}


def _cached_for(proto_dir: str, rel: str, tier: str, sha: str) -> CachedIndex:
    """A CachedIndex holding one fully-populated entry at *tier*."""
    return CachedIndex(
        manifest={
            "version": 2,
            "files": {
                rel: {
                    "mtime": 1.0,
                    "size": 13,
                    "sha256": sha,
                    "completeness": "complete" if tier == "ast" else "partial",
                    "parse_tier": tier,
                }
            },
        },
        symbols={rel: []},
        includes_raw={rel: []},
        exports={rel: {}},
        requirements={rel: []},
    )


@pytest.fixture
def one_file(tmp_path):
    """A protocol dir with a single .ivy file; returns (proto_dir, rel, sha)."""
    from ivy_lsp.infra.utils.hashing import file_sha256

    proto_dir = tmp_path / "protocol-testing" / "quic"
    proto_dir.mkdir(parents=True)
    path = proto_dir / "types.ivy"
    path.write_text("#lang ivy1.7\n")
    return str(proto_dir), "types.ivy", file_sha256(str(path))


class TestDegradedEntriesAreRetried:
    """A cached non-ast tier must not be trusted when Tier 1 is available."""

    def test_lexer_entry_is_re_extracted(self, one_file):
        proto_dir, rel, sha = one_file
        result = classify_files(
            ivy_files=[os.path.join(proto_dir, rel)],
            protocol_dir=proto_dir,
            cached=_cached_for(proto_dir, rel, "lexer", sha),
            force=False,
            tier_labels=_TIER_LABELS,
            retry_degraded=True,
        )
        assert result.files_to_extract == [os.path.join(proto_dir, rel)]
        assert result.cache_hits == 0

    def test_lexer_entry_is_kept_when_tier1_is_unavailable(self, one_file):
        """Without Tier 1 a retry cannot do better, so don't pay for it."""
        proto_dir, rel, sha = one_file
        result = classify_files(
            ivy_files=[os.path.join(proto_dir, rel)],
            protocol_dir=proto_dir,
            cached=_cached_for(proto_dir, rel, "lexer", sha),
            force=False,
            tier_labels=_TIER_LABELS,
            retry_degraded=False,
        )
        assert result.files_to_extract == []
        assert result.cache_hits == 1

    def test_ast_entry_is_still_a_cache_hit(self, one_file):
        """Retrying degraded entries must not invalidate healthy ones."""
        proto_dir, rel, sha = one_file
        result = classify_files(
            ivy_files=[os.path.join(proto_dir, rel)],
            protocol_dir=proto_dir,
            cached=_cached_for(proto_dir, rel, "ast", sha),
            force=False,
            tier_labels=_TIER_LABELS,
            retry_degraded=True,
        )
        assert result.files_to_extract == []
        assert result.cache_hits == 1


class TestIvyIndexExposesForce:
    """ivy_index must be able to force a rebuild (D2).

    Asserted against the *declared schema*, not by passing the argument: the
    MCP layer silently drops unknown kwargs, so a call with ``force=True``
    succeeds either way and proves nothing.
    """

    @pytest.mark.asyncio
    async def test_force_is_a_declared_parameter(self, tmp_path):
        (tmp_path / "protocol-testing" / "quic").mkdir(parents=True)
        mcp = get_mcp_app(workspace_root=str(tmp_path))

        tools = await mcp.list_tools()
        index_tool = next(t for t in tools if t.name == "ivy_index")
        params = index_tool.inputSchema.get("properties", {})

        assert "force" in params, sorted(params)

    @pytest.mark.asyncio
    async def test_force_build_succeeds(self, tmp_path):
        proto = tmp_path / "protocol-testing" / "quic"
        proto.mkdir(parents=True)
        (proto / "types.ivy").write_text("#lang ivy1.7\n\ntype cid\n")

        mcp = get_mcp_app(workspace_root=str(tmp_path))
        result = await mcp.call_tool("ivy_index", {"protocol": "quic", "force": True})
        data = json.loads(extract_text(result))
        assert "summaries" in data, data
