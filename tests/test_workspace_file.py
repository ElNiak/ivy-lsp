"""The record action's placing helper: one form for a subject's file and a cited path.

``ivy_lsp/mcp/tools/workspace_file.py`` stores a file relative to the Workspace root
when it lies under it and absolute when it lies outside, and places a file given in
another form from three candidates. The plugin's hooks carry the same rule (they never
import the engine), and both are held to one table of cases: this repository's copy is
``tests/fixtures/workspace_file_cases.json``, which the plugin's parity test holds equal
to its own.
"""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

CASES = json.loads(
    (
        Path(__file__).resolve().parent / "fixtures" / "workspace_file_cases.json"
    ).read_text()
)["cases"]


def _helper() -> Any:
    return importlib.import_module("ivy_lsp.mcp.tools.workspace_file")


def _build(tmp: Path, case: dict[str, Any]) -> str | None:
    """Build a case's tree under ``tmp`` and return its root as the action passes it."""
    for entry in case["tree"]:
        path = tmp / entry
        if entry.endswith("/"):
            path.mkdir(parents=True, exist_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("#lang ivy1.7\n")
    for link, target in case["links"].items():
        (tmp / link).parent.mkdir(parents=True, exist_ok=True)
        os.symlink(tmp / target, tmp / link)
    root = case["root"]
    return str(tmp / root) if root else root


def _fill(text: str | None, tmp: Path) -> str | None:
    return None if text is None else text.replace("{tmp}", str(tmp))


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_each_case_is_placed_and_stored_as_the_table_says(
    tmp_path: Path, case: dict[str, Any]
) -> None:
    root = _build(tmp_path, case)
    placed = _helper().place(_fill(case["given"], tmp_path), root)
    assert placed.stored == _fill(case["stored"], tmp_path)
    assert placed.candidate == case["candidate"]
    assert placed.note == _fill(case["note"], tmp_path)


def test_a_test_given_by_the_caller_decides_what_names_something(
    tmp_path: Path,
) -> None:
    """A citation is placed through the resolver, not the disk: the test is given."""
    (tmp_path / "protocol-testing").mkdir()
    seen: list[str] = []

    def resolves(full: str) -> bool:
        seen.append(full)
        return full.endswith("protocol-testing/bgp/x.ivy")

    placed = _helper().place("bgp/x.ivy", str(tmp_path), test=resolves)
    assert placed.stored == "protocol-testing/bgp/x.ivy"
    assert placed.candidate == 3
    assert seen == [
        str(tmp_path / "bgp/x.ivy"),
        str(tmp_path / "protocol-testing/bgp/x.ivy"),
    ]


@pytest.mark.parametrize(
    "subject",
    [
        None,
        {"kind": "requirement_tag", "value": "rfc4271:6.8"},
        {"kind": "plugin_topic", "value": "hooks", "file": "bgp/conn.ivy"},
    ],
    ids=["no subject", "no file", "a plugin topic"],
)
def test_a_subject_whose_stamp_reads_no_workspace_file_is_left_as_given(
    tmp_path: Path, subject: dict[str, Any] | None
) -> None:
    placed_subject, placed = _helper().place_subject(subject, str(tmp_path))
    assert placed_subject == subject
    assert placed is None
