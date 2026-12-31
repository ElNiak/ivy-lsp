"""An MCP process loads its stored indexes at the first call that needs them.

A start loads no stored index, the Tier 1 probe runs only when its answer is read, a
start whose manifests fault pre-warms both stages whatever the options say, the two
pre-warm options cover the load and default to off, and ``ivy_status`` reports from
the manifests without loading; a tool outside the first-use list never loads.

Every test is a work count, not a timing, and drives a real ``ivy_lsp --mcp`` child
on a toy workspace whose three protocols carry fresh full-parse stored indexes; it
reads the child's log, its replies, and the test-side record of any import of Ivy's
parser.
"""

from __future__ import annotations

import json
import os

import pytest

from ivy_lsp.core.workspace.detection import WorkspaceConfig
from ivy_lsp.lsp.index_builder import IndexBuilder
from tests.helpers.mcp_child import (
    LOAD_LINE,
    TOY_PROTOCOLS,
    build_toy_workspace,
    copy_workspace,
    run_mcp_child,
)

pytestmark = pytest.mark.unit

OPTIONS_OFF = {"IVY_LSP_PREWARM_MODEL": "0", "IVY_LSP_PREWARM_GRAPH": "0"}


@pytest.fixture(scope="module")
def toy_indexes(tmp_path_factory):
    """Three one-file protocols with fresh full-parse stored indexes, built once."""
    return build_toy_workspace(tmp_path_factory.mktemp("toy") / "ws")


@pytest.fixture
def workspace(toy_indexes, tmp_path):
    """A private copy of the toy workspace, its mtimes kept."""
    return copy_workspace(toy_indexes, tmp_path / "ws")


def test_a_start_on_fresh_stored_indexes_loads_none_of_them(workspace, tmp_path):
    run = run_mcp_child(workspace, tmp_path / "run", env=OPTIONS_OFF)

    assert run.thread_token == "[MCP-PREWARM-SKIPPED]"
    assert run.loads_before_calls == 0, run.line_with(LOAD_LINE)
    skipped = run.line_with("[MCP-PREWARM-SKIPPED]")
    assert "load at the first call that needs them" in skipped, skipped


COVERAGE = ("ivy_coverage", {"mode": "stats"})


def test_the_first_call_that_reads_the_copy_loads_every_protocol_once(
    workspace, tmp_path
):
    run = run_mcp_child(
        workspace, tmp_path / "run", env=OPTIONS_OFF, calls=[COVERAGE, COVERAGE]
    )

    assert run.loads_before_calls == 0, run.line_with(LOAD_LINE)
    assert run.loads_after_each_call == [1, 1], run.log[-4000:]
    loaded = run.line_with(LOAD_LINE)
    assert all(protocol in loaded for protocol in TOY_PROTOCOLS), loaded


def test_a_graph_read_from_tier1_stored_graphs_imports_no_parser(workspace, tmp_path):
    run = run_mcp_child(workspace, tmp_path / "run", env=OPTIONS_OFF, calls=[COVERAGE])

    # The recorder ran in the child, so an empty attempt list is a reading.
    assert run.import_record[:1] == ["installed"], run.import_record
    assert run.loads_after_each_call == [1], run.log[-4000:]
    assert run.parser_attempts() == [], run.log[-4000:]


@pytest.mark.parametrize("mode", ["stats", "gaps", "matrix"])
def test_the_answer_of_the_call_that_loads_the_copy_is_given_back(
    workspace, tmp_path, mode
):
    """What the call itself loads and builds is no change that voids its answer."""
    alpha = workspace / "protocol-testing" / TOY_PROTOCOLS[0]
    (alpha / "alpha_requirements.yaml").write_text(
        "rfc: RFC1\nrequirements:\n  rfc1:1:\n    text: A MUST do b.\n"
        "    section: '1'\n    level: MUST\n"
    )
    (alpha / "sender.ivy").write_text(
        "#lang ivy1.7\n\ninclude types\n\naction send(p:packet)\n\n"
        "before send {\n    require seen(p); # [rfc1:1]\n}\n"
    )
    config = WorkspaceConfig(workspace_root=str(workspace), detected_by="test")
    built = IndexBuilder(str(workspace), config, fast=False).build_protocol(str(alpha))
    assert built["status"] == "ok", built
    # As in any workspace that a session has worked in.
    (alpha / ".panther-ivy").mkdir()
    call = ("ivy_coverage", {"mode": mode, "protocol": TOY_PROTOCOLS[0]})

    run = run_mcp_child(
        workspace, tmp_path / "run", env=OPTIONS_OFF, calls=[call, call]
    )

    assert run.loads_before_calls == 0, run.line_with(LOAD_LINE)
    assert run.loads_after_each_call == [1, 1], run.log[-4000:]
    given_back = ["**Recovered from**" in reply for reply in run.replies]
    assert given_back == [False, True], run.replies[1][:2000]


def _stage_ran(run, stage: str) -> bool:
    """Whether the start's pre-warm reached ``stage`` (``MODEL`` or ``GRAPH``)."""
    return any(
        run.line_with(f"[INDEX-{stage}-{end}]") is not None
        for end in ("READY", "FAILED", "DEADLINE")
    )


def _fault_format(manifest: dict, proto_dir) -> None:
    manifest["version"] = -1


def _fault_builder_version(manifest: dict, proto_dir) -> None:
    manifest["builder_version"] = "0.0.0-another-engine"


def _fault_staleness(manifest: dict, proto_dir) -> None:
    source = proto_dir / "types.ivy"
    source.write_text(source.read_text() + "\nrelation sent(P:packet)\n")
    stamp = source.stat().st_mtime + 100
    os.utime(source, (stamp, stamp))


@pytest.mark.parametrize(
    "fault", [_fault_format, _fault_builder_version, _fault_staleness]
)
def test_a_start_with_one_faulted_stored_index_loads_and_runs_both_stages(
    workspace, tmp_path, fault
):
    proto_dir = workspace / "protocol-testing" / TOY_PROTOCOLS[0]
    manifest_path = proto_dir / ".ivy-index" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    fault(manifest, proto_dir)
    manifest_path.write_text(json.dumps(manifest))

    run = run_mcp_child(workspace, tmp_path / "run", env=OPTIONS_OFF)

    assert run.loads_before_calls == 1, run.log[-4000:]
    assert _stage_ran(run, "MODEL") and _stage_ran(run, "GRAPH"), run.log[-4000:]
    assert run.thread_token in ("[MCP-PREWARM-DONE]", "[MCP-PREWARM-FAILED]")


@pytest.mark.parametrize(
    ("option", "built", "skipped"),
    [
        ("IVY_LSP_PREWARM_MODEL", "MODEL", "GRAPH"),
        ("IVY_LSP_PREWARM_GRAPH", "GRAPH", "MODEL"),
    ],
)
def test_either_option_on_loads_at_start_and_builds_its_stage(
    workspace, tmp_path, option, built, skipped
):
    env = {**OPTIONS_OFF, option: "1"}

    run = run_mcp_child(workspace, tmp_path / "run", env=env)

    assert run.loads_before_calls == 1, run.log[-4000:]
    assert _stage_ran(run, built), run.log[-4000:]
    assert run.line_with(f"[INDEX-{skipped}-SKIPPED]") is not None, run.log[-4000:]


NOT_LOADED_YET = "not loaded yet: loads at the first call that needs it"


@pytest.mark.parametrize("mode", ["health", "capabilities"])
def test_ivy_status_before_a_load_loads_nothing_and_says_when_it_loads(
    workspace, tmp_path, mode
):
    run = run_mcp_child(
        workspace,
        tmp_path / "run",
        env=OPTIONS_OFF,
        calls=[("ivy_status", {"mode": mode})],
    )

    assert run.loads_after_each_call == [0], run.line_with(LOAD_LINE)
    reply = run.replies[0]
    assert NOT_LOADED_YET in reply, reply[:4000]
    for protocol in TOY_PROTOCOLS:
        lines = [line for line in reply.splitlines() if protocol in line]
        assert any("fresh" in line for line in lines), (protocol, reply[:4000])


def test_a_verify_call_loads_no_stored_index(workspace, tmp_path):
    # A tool outside the first-use list never loads the copy; its protocol
    # inference falls back without it.
    verify = (
        "ivy_verify",
        {"relative_path": f"protocol-testing/{TOY_PROTOCOLS[0]}/types.ivy"},
    )

    run = run_mcp_child(workspace, tmp_path / "run", env=OPTIONS_OFF, calls=[verify])

    assert run.loads_before_calls == 0, run.line_with(LOAD_LINE)
    assert run.loads_after_each_call == [0], run.line_with(LOAD_LINE)
    assert "**Outcome**" in run.replies[0], run.replies[0][:2000]


def test_both_options_default_to_off(workspace, tmp_path):
    run = run_mcp_child(workspace, tmp_path / "run")

    assert run.thread_token == "[MCP-PREWARM-SKIPPED]", run.log[-4000:]
    assert run.loads_before_calls == 0, run.line_with(LOAD_LINE)
