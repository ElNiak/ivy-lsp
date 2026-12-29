"""A requirement record keeps its manifest entry's ``note`` and ``witness``.

The manifest loader reads each as the manifest writes it, ``""`` when the entry has
none or writes the key with no value, and a stored index keeps both in its
requirement graph and its semantic model. An index stored at format 17 holds
requirements with neither, so the engine refuses it. No coverage reply gains a key.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.nodes import RfcRequirement
from ivy_lsp.core.semantic.rfc_annotations import load_requirement_manifest
from ivy_lsp.core.workspace.context import WorkspaceContext
from ivy_lsp.infra.utils.serialization import write_locked_pickle
from ivy_lsp.lsp.index_builder import INDEX_FORMAT_VERSION
from tests.helpers.mcp_helpers import extract_text, get_mcp_app

pytestmark = pytest.mark.unit

_NOTE = (
    "Realized by the assignment at bgp_utils/bgp_time.ivy:36. STRUCTURAL witness: "
    "an assignment is not a runtime check."
)

_MANIFEST = """\
rfc: RFC4271
requirements:
  rfc4271:8.2.2:
    text: The ConnectRetryTimer is set to 120 seconds.
    section: '8.2.2'
    level: SHOULD
    layer: fsm
    testable: true
    witness: structural
    note: >-
      Realized by the assignment at bgp_utils/bgp_time.ivy:36. STRUCTURAL witness:
      an assignment is not a runtime check.
  rfc4271:4.2:
    text: The first message sent by each side is an OPEN message.
    section: '4.2'
    level: MUST
    layer: message
    testable: true
  rfc4271:6.3:
    text: An UPDATE message with a malformed attribute is an error.
    section: '6.3'
    level: MUST
    layer: message
    testable: true
    note:
    witness:
  rfc4271:9.1:
    text: The Decision Process selects routes.
    section: '9.1'
    level: MUST
    layer: decision
    testable: false
    reason: not observable on the wire
"""


def _loaded(tmp_path: Path) -> dict[str, RfcRequirement]:
    path = tmp_path / "rfc4271_requirements.yaml"
    path.write_text(_MANIFEST)
    return load_requirement_manifest(str(path))


class TestTheLoader:
    def test_an_entry_with_both_keeps_each_as_written(self, tmp_path):
        req = _loaded(tmp_path)["rfc4271:8.2.2"]
        assert req.note == _NOTE
        assert req.witness == "structural"

    def test_an_entry_with_neither_reads_empty_for_each(self, tmp_path):
        req = _loaded(tmp_path)["rfc4271:4.2"]
        assert req.note == ""
        assert req.witness == ""

    def test_a_key_written_with_no_value_reads_empty(self, tmp_path):
        req = _loaded(tmp_path)["rfc4271:6.3"]
        assert req.note == ""
        assert req.witness == ""

    def test_reason_is_not_carried(self, tmp_path):
        req = _loaded(tmp_path)["rfc4271:9.1"]
        assert req.id == "rfc4271:9.1"
        assert not hasattr(req, "reason")


@pytest.fixture
def ws(tmp_path, monkeypatch):
    """A workspace with a ``.ivyworkspace`` marker and one bgp source.

    The marker keeps detection from guessing the root, and the source keeps the
    load from setting the bgp directory aside as empty before it reads the index.
    """
    marker = {
        "version": 3,
        "workspace_layers": [{"id": "default", "include_paths": ["protocol-testing"]}],
    }
    (tmp_path / ".ivyworkspace").write_text(json.dumps(marker))
    monkeypatch.delenv("IVY_WORKSPACE_ROOT", raising=False)
    home = tmp_path / "protocol-testing" / "bgp"
    home.mkdir(parents=True)
    (home / "bgp.ivy").write_text("#lang ivy1.7\n")
    return tmp_path


def _index_dir(root: Path, version: int) -> Path:
    """Write protocol-testing/bgp/.ivy-index/manifest.json at *version*."""
    index_dir = root / "protocol-testing" / "bgp" / ".ivy-index"
    index_dir.mkdir()
    (index_dir / "manifest.json").write_text(
        json.dumps({"version": version, "protocol": "bgp", "files": {}})
    )
    return index_dir


def _stored_index(root: Path, version: int) -> None:
    """Write a bgp stored index at *version*, holding one requirement."""
    index_dir = _index_dir(root, version)
    req = RfcRequirement(
        id="rfc4271:8.2.2",
        rfc="RFC4271",
        section="8.2.2",
        text="The ConnectRetryTimer is set to 120 seconds.",
        level="SHOULD",
        note=_NOTE,
        witness="structural",
    )
    graph = ScopedRequirementModel()
    graph.add_rfc_requirement(req)
    model = SemanticModel()
    model.add_node(req)
    log = logging.getLogger(__name__)
    assert write_locked_pickle(
        str(index_dir), "requirement_graph.pickle.gz", graph, log
    )
    assert write_locked_pickle(str(index_dir), "semantic_model.pickle.gz", model, log)


class TestTheStoredIndex:
    def test_a_stored_index_keeps_both_in_its_graph_and_its_model(self, ws):
        _stored_index(ws, INDEX_FORMAT_VERSION)
        ctx = WorkspaceContext.load(str(ws))
        assert ctx.index_refusals == {}
        index = ctx.protocol_indexes["bgp"]
        stored = index.requirement_graph.rfc_requirements["rfc4271:8.2.2"]
        assert (stored.note, stored.witness) == (_NOTE, "structural")
        (node,) = index.semantic_model.get_nodes_by_type(RfcRequirement)
        assert (node.note, node.witness) == (_NOTE, "structural")

    def test_an_index_stored_at_format_17_is_refused(self, ws):
        _index_dir(ws, 17)
        ctx = WorkspaceContext.load(str(ws))
        assert "bgp" not in ctx.protocol_indexes
        assert ctx.index_refusals["bgp"].startswith("its format version is 17;")

    def test_an_index_of_the_previous_format_is_refused(self, ws):
        previous = INDEX_FORMAT_VERSION - 1
        _index_dir(ws, previous)
        ctx = WorkspaceContext.load(str(ws))
        assert "bgp" not in ctx.protocol_indexes
        assert ctx.index_refusals == {
            "bgp": (
                f"its format version is {previous}; "
                f"this engine reads {INDEX_FORMAT_VERSION}"
            )
        }


_RFC = {"quic": "rfc9000", "bgp": "rfc4271"}


def _workspace(root: Path, protocol: str) -> None:
    """Write protocol-testing/<protocol>/ with one tagged requirement that has both."""
    rfc = _RFC[protocol]
    home = root / "protocol-testing" / protocol
    home.mkdir(parents=True)
    (home / f"{protocol}_requirements.yaml").write_text(
        f"rfc: {rfc.upper()}\n"
        "requirements:\n"
        f"  {rfc}:6.1:\n"
        "    text: Sender MUST check the source.\n"
        "    section: '6.1'\n"
        "    level: MUST\n"
        "    layer: transport\n"
        "    testable: true\n"
        "    witness: runtime\n"
        "    note: Checked by the before monitor on send.\n"
    )
    (home / "a_frames.ivy").write_text(
        "#lang ivy1.7\n"
        "\n"
        "type cid\n"
        "\n"
        "action send(src:cid, dst:cid)\n"
        "\n"
        "before send {\n"
        f"    require src ~= dst; # [{rfc}:6.1]\n"
        "}\n"
    )


@pytest.fixture(params=sorted(_RFC))
def protocol(request) -> str:
    return request.param


class TestNoReplyChanges:
    async def test_a_matrix_row_carries_neither(self, tmp_path, protocol):
        _workspace(tmp_path, protocol)
        app = get_mcp_app(workspace_root=str(tmp_path))
        result = await app.call_tool(
            "ivy_coverage", {"protocol": protocol, "mode": "matrix"}
        )
        data = json.loads(extract_text(result))
        (row,) = [r for r in data["matrix"] if r["id"] == f"{_RFC[protocol]}:6.1"]
        assert row["text"] == "Sender MUST check the source."
        assert "note" not in row
        assert "witness" not in row
