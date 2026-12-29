"""A protocol named in another letter case, on a disk that ignores it.

``protocol-testing/QUIC`` opens the folder ``quic`` there, so the protocol is quic,
and every tool answers as it does for that name. A disk that tells letter case apart
has no such folder, and no tool takes the name for quic.
"""

from __future__ import annotations

import json

import pytest

from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.workspace.context import WorkspaceContext
from ivy_lsp.core.workspace.detection import WorkspaceConfig
from ivy_lsp.lsp.index_builder import IndexBuilder
from ivy_lsp.mcp.server import McpServerState, create_mcp_app
from tests.helpers.mcp_helpers import extract_text

pytestmark = pytest.mark.unit

_STACK = "protocol-testing/quic/quic_stack"
_FILES = {
    f"{_STACK}/quic_types.ivy": (
        "#lang ivy1.7\n\n"
        "object frame = {\n"
        "    type this\n"
        "    object ack = {\n"
        "        variant this of frame = struct {\n"
        "            largest : cid\n"
        "        }\n"
        "    }\n"
        "}\n"
    ),
    f"{_STACK}/quic_connection.ivy": (
        "#lang ivy1.7\n\n"
        "include quic_types\n"
        "type cid\n"
        "relation conn_open(C:cid)\n"
        "action send(c:cid)\n"
        "action idle(c:cid)\n"
        "before send {\n"
        "    require conn_open(c);  # [rfc9000:4.1]\n"
        "}\n"
    ),
    "protocol-testing/other/other_types.ivy": "#lang ivy1.7\n\ntype t\n",
}
_MANIFEST = (
    "rfc: TEST-1\nrequirements:\n"
    "  rfc9000:4.1:\n    text: t\n    section: '4.1'\n    level: MUST\n"
    "  rfc9000:4.2:\n    text: u\n    section: '4.2'\n    level: MUST\n"
)


@pytest.fixture
def app(tmp_path):
    """A standalone server over quic, which has a manifest and a stored index."""
    for name, text in _FILES.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    (tmp_path / "protocol-testing/quic/quic_requirements.yaml").write_text(_MANIFEST)
    (tmp_path / ".ivyworkspace").write_text(json.dumps({"version": 3}))
    builder = IndexBuilder(str(tmp_path), WorkspaceConfig(workspace_root=str(tmp_path)))
    builder.build_protocol(str(tmp_path / "protocol-testing/quic"))
    ctx = McpServerState(
        root=str(tmp_path), resolver=IncludeResolver(str(tmp_path))
    ).build_tool_context()
    ctx.workspace_context = WorkspaceContext.load(str(tmp_path))
    yield create_mcp_app(ctx)
    ctx.tool_executor.shutdown(wait=False)


async def _reply(app, tool: str, **args) -> dict:
    return json.loads(extract_text(await app.call_tool(tool, args)))


_CALLS = [
    *(("ivy_coverage", {"mode": mode}) for mode in ("stats", "matrix", "gaps")),
    *(
        ("ivy_visualize", {"mode": mode})
        for mode in (
            "dependencies",
            "state_machine",
            "layers",
            "summary",
            "requirements",
        )
    ),
    ("ivy_quality", {"mode": "suggestions"}),
    ("ivy_quality", {"mode": "gate", "gate_level": "comprehensive"}),
    *(("ivy_patterns", {"mode": mode}) for mode in ("analyze", "validate", "check")),
    ("ivy_readback", {"mode": "report"}),
    *(("ivy_manifest", {"mode": mode}) for mode in ("info", "validate")),
    ("ivy_propagation", {"mode": "variants", "type_name": "frame"}),
]


@pytest.mark.parametrize(
    ("tool", "args"), _CALLS, ids=[f"{t}-{a['mode']}" for t, a in _CALLS]
)
async def test_a_tool_answers_as_for_the_listed_name(app, tmp_path, tool, args):
    listed = await _reply(app, tool, protocol="quic", **args)
    asked = await _reply(app, tool, protocol="QUIC", **args)

    assert listed.get("success", True)
    ignores_case = (tmp_path / "protocol-testing/QUIC").exists()
    assert (asked == listed) is ignores_case


async def test_a_comparison_takes_both_names_so(app, tmp_path):
    listed = await _reply(
        app, "ivy_patterns", mode="compare", protocol="quic", reference_protocol="other"
    )
    asked = await _reply(
        app, "ivy_patterns", mode="compare", protocol="QUIC", reference_protocol="OTHER"
    )

    assert listed["success"]
    ignores_case = (tmp_path / "protocol-testing/QUIC").exists()
    assert (asked == listed) is ignores_case


@pytest.mark.parametrize("mode", ["stats", "gaps"])
@pytest.mark.parametrize("beneath", ["", "/quic_stack"], ids=["folder", "beneath"])
async def test_a_folder_given_as_the_path_is_read_too(app, tmp_path, mode, beneath):
    listed = await _reply(
        app, "ivy_coverage", mode=mode, relative_path=f"protocol-testing/quic{beneath}"
    )
    asked = await _reply(
        app,
        "ivy_coverage",
        mode=mode,
        relative_path=f"protocol-testing/QUIC{beneath.upper()}",
    )

    assert listed["scope_reading"]["files"] == 2
    ignores_case = (tmp_path / "protocol-testing/QUIC").exists()
    assert (asked == listed) is ignores_case
