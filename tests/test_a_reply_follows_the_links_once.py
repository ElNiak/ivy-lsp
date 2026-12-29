"""A reply that names many files looks once where the linked protocols lead."""

from __future__ import annotations

import json
import os

import pytest

from ivy_lsp.core.workspace.detection import detect_ivy_workspace
from ivy_lsp.mcp.startup import start_mcp
from tests.helpers.mcp_helpers import extract_text

pytestmark = pytest.mark.unit

_LINK = "protocol-testing/linkp"


def _write_protocol(folder, count: int) -> None:
    """Write *count* files, each with a manifest, a stray tag and rows of a gap."""
    folder.mkdir(parents=True, exist_ok=True)
    for n in range(count):
        (folder / f"f{n}.ivy").write_text(
            "#lang ivy1.7\n"
            f"individual unread{n} : bool\n"
            f"individual state{n} : bool\n"
            f"action act{n}\n"
            f"before act{n} {{\n"
            f"    require state{n};  # [rfc1:{n}.1]\n"
            f"    require ~state{n};  # [rfc1:77.{n}]\n"
            f"    require state{n} | true;\n"
            "}\n"
        )
        (folder / f"m{n}_requirements.yaml").write_text(
            f"rfc: RFC1\nrequirements:\n  rfc1:{n}.1:\n    text: t\n    level: MUST\n"
        )


@pytest.mark.parametrize(
    ("tool", "args", "cut"),
    [
        ("ivy_coverage", {"mode": "stats"}, "max_items"),
        ("ivy_coverage", {"mode": "matrix"}, "max_items"),
        ("ivy_coverage", {"mode": "gaps"}, "max_items"),
        ("ivy_search", {"q": "state"}, "limit"),
    ],
    ids=["stats", "matrix", "gaps", "search"],
)
async def test_more_files_follow_the_link_no_more_often(
    tmp_path, monkeypatch, tool, args, cut
):
    root = tmp_path.resolve()
    (root / "protocol-testing").mkdir()
    (root / ".ivyworkspace").write_text(json.dumps({"version": 3}))
    _write_protocol(root / "specs", 1)
    (root / _LINK).symlink_to(root / "specs")
    link, realpath = str(root / _LINK), os.path.realpath
    followed: list[str] = []

    def follow(path, **kwargs):
        followed.extend([path] if path == link else [])
        return realpath(path, **kwargs)

    async def times() -> int:
        app = start_mcp(
            workspace_root=str(root),
            ws_config=detect_ivy_workspace(start_dir=str(root)),
            _return_app=True,
        )
        # This one builds the model and the graph. The next differs from it, so it
        # is not answered with this one's result.
        await app.call_tool(tool, {**args, cut: 40})
        followed.clear()
        with monkeypatch.context() as patched:
            patched.setattr(os.path, "realpath", follow)
            text = extract_text(await app.call_tool(tool, args))
        assert f"{_LINK}/f0.ivy" in text
        return len(followed)

    await times()  # Stores an index, which more files make out of date.
    _write_protocol(root / "specs", 2)
    few = await times()
    _write_protocol(root / "specs", 9)

    assert 0 < await times() == few
