"""Tests for the Derivation dossier: ``ivy_workflow_state(action="dossier")``.

The dossier reproduces one home's determinations word for word for a reader
who has never seen the harness. Deterministic code renders it; every block
carries a Source caption and is compared byte-exact with its source; every
pointer is resolved again; gaps are rendered, flagged and counted, never
refused. Each run is kept in the preserved-output store and exported, with
every preserved output it references, into a dated directory.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path

import pytest
import yaml

from ivy_lsp.mcp.tools import dossier
from ivy_lsp.mcp.tools import pointer_resolver as pr
from tests import record_fixtures as fx
from tests.helpers.access_denied import CLOSED_STORES
from tests.helpers.broken_folder import broken_folder
from tests.helpers.workflow_state_tool import MockToolContext, registered_workflow_state


@pytest.fixture
def tool(tmp_path, monkeypatch):
    monkeypatch.delenv("CLAUDE_PLUGIN_ROOT", raising=False)
    for home in ("bgp", "quic"):
        (tmp_path / "protocol-testing" / home).mkdir(parents=True)
    return registered_workflow_state(MockToolContext(root=str(tmp_path))), tmp_path


async def _dossier(fn, protocol="bgp", **kw):
    result = await fn(action="dossier", protocol=protocol, **kw)
    assert result.get("success") is True, result
    return result, Path(result["location"], "dossier.md").read_text(encoding="utf-8")


def _preserve(root: Path, sub_kind: str, content: bytes) -> dict:
    digest = hashlib.sha256(content).hexdigest()
    folder = fx.state(root) / "preserved" / sub_kind
    folder.mkdir(parents=True, exist_ok=True)
    (folder / digest).write_bytes(content)
    return {"digest": digest, "size": len(content), "sub_kind": sub_kind}


def _cite(kind: str, pointer: dict, **extra) -> dict:
    return dict(
        kind=kind,
        pointer=pointer,
        attached_at=fx.T0,
        attached_by=None,
        at_settling=True,
        **extra,
    )


def _journal(root: Path, rows: list[dict]) -> None:
    state = fx.state(root)
    state.mkdir(parents=True, exist_ok=True)
    (state / "workflow-journal.yaml").write_text(yaml.safe_dump(rows))


def _row(event_id: str, payload: dict) -> dict:
    return {
        "ts": fx.T0,
        "type": "gate_verdict",
        "workflow": None,
        "phase": None,
        "payload": payload,
        "event_id": event_id,
        "session_id": None,
    }


# ---------------------------------------------------------------------------
# The action
# ---------------------------------------------------------------------------


async def test_a_run_naming_no_home_writes_nothing(tool):
    fn, root = tool
    before = sorted(root.rglob("*"))
    result = await fn(action="dossier", protocol=None)
    assert result.get("success") is not True
    assert "A run that names no home writes nothing" in result["message"]
    assert sorted(root.rglob("*")) == before


async def test_the_run_is_preserved_and_exported_and_returns_where(tool):
    fn, root = tool
    fx.determination(root, "d-000000000001", subject=fx.tag_subject("rfc4271:6.8"))
    result, text = await _dossier(fn)
    assert "act" not in result and "record_id" not in result
    content = text.encode("utf-8")
    assert result["digest"] == hashlib.sha256(content).hexdigest()
    assert result["size"] == len(content)
    stored = fx.state(root) / "preserved" / "dossier" / result["digest"]
    assert stored.read_bytes() == content
    location = Path(result["location"])
    assert location.parent == fx.state(root) / "dossiers"
    assert location.name.endswith(result["digest"][:12])
    assert result["counts"]["determinations"] == 1
    assert result["counts"]["subjects"] == 1


async def test_the_export_carries_every_preserved_output_it_references(tool):
    fn, root = tool
    pointer = _preserve(root, "agent_reply", b"VERDICT: SOUND\n")
    fx.determination(
        root, "d-000000000001", citations=[_cite("preserved_output", pointer)]
    )
    result, _ = await _dossier(fn)
    copy = Path(result["location"], pointer["digest"])
    assert copy.read_bytes() == b"VERDICT: SOUND\n"


async def test_an_unknown_effort_is_refused_and_writes_nothing(tool):
    fn, root = tool
    result = await fn(action="dossier", protocol="bgp", effort_id="e-0000000000ff")
    assert result.get("success") is not True
    assert not (fx.state(root) / "dossiers").exists()


async def test_a_broken_state_folder_is_named_before_an_unknown_effort(tool):
    fn, root = tool
    broken_folder(fx.state(root), "a file")
    result = await fn(action="dossier", protocol="bgp", effort_id="e-0000000000ff")
    assert result["success"] is False, result
    assert result["message"].startswith(f"{fx.state(root)} is not a folder, ")


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------


async def test_the_header_stamps_time_commits_digest_and_the_byte_exact_check(tool):
    fn, root = tool
    fx.determination(root, "d-000000000001", question="Which topology?")
    _, text = await _dossier(fn)
    header, body = text.split("\n\n", 1)
    assert header.startswith("# Derivation dossier — home bgp")
    assert re.search(r"^Generated: \d{4}-\d\d-\d\dT", header, re.M)
    assert "PANTHER: not a checkout" in header
    assert "Plugin: not visible to the engine" in header
    digest = re.search(r"^Body digest: sha256:([0-9a-f]{64})$", header, re.M).group(1)
    assert digest == hashlib.sha256(body.encode("utf-8")).hexdigest()
    check = re.search(
        r"^Byte-exact check: (\d+) blocks?, (\d+) byte-exact", header, re.M
    )
    assert check and check.group(1) == check.group(2) and int(check.group(1)) > 0


SNAP_SHA = "dd29f8029f3058e83b1d94ac6b701e7cc936ab27"


@pytest.mark.parametrize(
    ("manifest", "plugin_line"),
    [
        ('{"sha": "%s"}' % SNAP_SHA, f"Plugin: {SNAP_SHA} (snapshot, clean)"),
        ("{not json", "Plugin: snapshot identity not read: "),
    ],
)
async def test_the_header_names_a_snapshots_own_commit(
    tool, tmp_path, monkeypatch, manifest, plugin_line
):
    # The snapshot sits inside a repository; git run in it would name that repository.
    fn, root = tool
    outer = tmp_path / "outer"
    outer.mkdir()
    for args in (["init", "-q"], ["commit", "-q", "--allow-empty", "-m", "outer"]):
        subprocess.run(
            ["git", "-c", "user.email=t@t", "-c", "user.name=t", *args],
            cwd=outer,
            check=True,
            capture_output=True,
        )
    snapshot = outer / ".plugin-snapshots" / SNAP_SHA
    snapshot.mkdir(parents=True)
    (snapshot / ".session-snapshot.json").write_text(manifest)
    monkeypatch.setenv("CLAUDE_PLUGIN_ROOT", str(snapshot))
    fx.determination(root, "d-000000000001", question="Which topology?")
    _, text = await _dossier(fn)
    header = text.split("\n\n", 1)[0]
    line = next(x for x in header.splitlines() if x.startswith("Plugin: "))
    assert line.startswith(plugin_line), line


# ---------------------------------------------------------------------------
# Verbatim blocks and captions
# ---------------------------------------------------------------------------


async def test_question_answer_and_rationale_are_reproduced_verbatim(tool):
    fn, root = tool
    question = (
        "Which reading of §6.8?\n  - with *markdown* and | pipes\nno final newline"
    )
    fx.determination(
        root,
        "d-000000000001",
        question=question,
        answer="A\n\nB\n",
        rationale="  leading spaces kept  ",
    )
    _, text = await _dossier(fn)
    blocks = dossier.blocks_of(text)
    assert (
        question in blocks
        and "A\n\nB\n" in blocks
        and "  leading spaces kept  " in blocks
    )
    assert (
        "Source: determination bgp/d-000000000001, question · no final newline" in text
    )


def test_a_fence_is_longer_than_any_backtick_run_in_its_content():
    content = "before\n```\ninner\n````\nafter\n"
    rendered = dossier.block("Source: x", content)
    assert dossier.blocks_of(rendered) == [content]
    assert rendered.splitlines()[1] == "`````"


def test_the_check_catches_a_block_that_differs_from_its_source():
    text = (
        dossier.block("Source: a", "same\n")
        + "\n"
        + dossier.block("Source: b", "old\n")
    )
    compared, exact, differ = dossier.check_blocks(text, [b"same\n", b"new\n"])
    assert (compared, exact, differ) == (2, 1, [2])


def test_the_check_counts_every_block_as_differing_when_counts_disagree():
    text = dossier.block("Source: a", "x\n")
    assert dossier.check_blocks(text, [b"x\n", b"y\n"]) == (1, 0, [1])


async def test_a_file_citation_inlines_its_line_range_under_its_caption(tool):
    fn, root = tool
    model = root / "protocol-testing" / "bgp" / "bgp_fsm.ivy"
    model.write_text("one\ntwo\nthree\n")
    fx.determination(
        root,
        "d-000000000001",
        citations=[
            _cite("file", {"path": "protocol-testing/bgp/bgp_fsm.ivy", "lines": "2-3"})
        ],
    )
    _, text = await _dossier(fn)
    assert "Source: protocol-testing/bgp/bgp_fsm.ivy, lines 2-3 (working tree)" in text
    assert "two\nthree\n" in dossier.blocks_of(text)


async def test_a_journal_row_inlines_its_stored_copy_and_flags_a_live_difference(tool):
    fn, root = tool
    live = {"gate": "G2", "verdict": "SOUND", "vote": "3-0"}
    _journal(root, [_row("aaaaaaaaaaaa", live), _row("bbbbbbbbbbbb", live)])
    fx.determination(
        root,
        "d-000000000001",
        citations=[
            _cite(
                "journal_row",
                {"home": "bgp", "event_id": "aaaaaaaaaaaa"},
                payload_copy=live,
            ),
            _cite(
                "journal_row",
                {"home": "bgp", "event_id": "bbbbbbbbbbbb"},
                payload_copy=dict(live, verdict="UNSOUND"),
            ),
        ],
    )
    result, text = await _dossier(fn)
    assert f"Source: bgp journal, event aaaaaaaaaaaa (payload copied {fx.T0})" in text
    assert text.splitlines().count("differs from the live row") == 1
    assert result["counts"]["blocks"]["differ"] == 1
    assert result["counts"]["gaps"]["copy differs from the live row"] == 1
    assert re.search(r"^Byte-exact check: .* 1 differs? \(block \d+\)", text, re.M)


async def test_a_small_preserved_output_is_inlined_a_large_one_carried_beside(tool):
    fn, root = tool
    small = _preserve(root, "agent_reply", b"VERDICT: SOUND\n")
    large_bytes = b"x" * (dossier.INLINE_LIMIT + 1)
    large = _preserve(root, "tool_output", large_bytes)
    fx.determination(
        root,
        "d-000000000001",
        citations=[_cite("preserved_output", small), _cite("preserved_output", large)],
    )
    result, text = await _dossier(fn)
    assert dossier.INLINE_LIMIT == 65536
    assert f"Source: preserved output {small['digest']} (15 bytes, agent_reply)" in text
    assert "VERDICT: SOUND\n" in dossier.blocks_of(text)
    assert f"carried beside the dossier as {large['digest']}" in text
    assert Path(result["location"], large["digest"]).read_bytes() == large_bytes


async def test_determination_and_question_record_citations_get_captions(tool):
    fn, root = tool
    fx.determination(root, "d-000000000002", home="quic")
    fx.determination(
        root,
        "d-000000000001",
        citations=[
            _cite("determination", {"home": "quic", "id": "d-000000000002"}),
            _cite("question_record", {"row_id": "q-0123456789ab", "log": "s-1"}),
        ],
    )
    _, text = await _dossier(fn)
    assert "Source: determination quic/d-000000000002" in text
    assert "Source: question record s-1/q-0123456789ab" in text


# ---------------------------------------------------------------------------
# Gaps
# ---------------------------------------------------------------------------


async def test_write_time_unresolved_is_marked_apart_from_unresolvable_now(tool):
    fn, root = tool
    fx.determination(
        root,
        "d-000000000001",
        citations=[
            _cite(
                "preserved_output",
                {"digest": "a" * 64, "size": 1, "sub_kind": "prompt"},
                unresolved="not preserved: the session owns no workflow flag",
            ),
            _cite("journal_row", {"home": "bgp", "event_id": "ffffffffffff"}),
        ],
    )
    result, text = await _dossier(fn)
    assert "unresolved: not preserved: the session owns no workflow flag" in text
    assert "unresolvable now: no event ffffffffffff" in text
    assert "unresolvable now: no preserved prompt" not in text
    gaps = result["counts"]["gaps"]
    assert gaps["unresolved"] == 1
    assert gaps["unresolvable now"] == 1


async def test_an_output_nobody_kept_is_unresolved_once_and_named_not_kept(tool):
    fn, root = tool
    fx.determination(
        root,
        "d-000000000001",
        citations=[
            _cite(
                "preserved_output",
                {"sub_kind": "prompt"},
                unresolved="not preserved: the judged file's prompt is not kept",
            )
        ],
    )
    result, text = await _dossier(fn)
    assert "Source: preserved output, not kept (prompt)" in text
    assert "unresolved: not preserved: the judged file's prompt is not kept" in text
    assert "unresolvable now" not in text.split("## Subjects", 1)[1]
    assert result["counts"]["gaps"] == {"unresolved": 1}


async def test_an_unresolved_citation_that_resolves_today_is_inlined(tool):
    fn, root = tool
    pointer = _preserve(root, "agent_reply", b"VERDICT: SOUND\n")
    fx.determination(
        root,
        "d-000000000001",
        citations=[
            _cite("preserved_output", pointer, unresolved="not preserved: written late")
        ],
    )
    result, text = await _dossier(fn)
    assert "VERDICT: SOUND\n" in dossier.blocks_of(text)
    assert "unresolved: not preserved: written late" in text
    assert "unresolvable now" not in result["counts"]["gaps"]


async def test_none_cited_and_rationale_not_given_are_flagged_and_counted(tool):
    fn, root = tool
    fx.determination(root, "d-000000000001", rationale="not given")
    result, text = await _dossier(fn)
    assert "Citations: none cited" in text
    assert result["counts"]["gaps"]["none cited"] == 1
    assert result["counts"]["gaps"]["rationale not given"] == 1


async def test_an_open_discrepancy_is_flagged(tool):
    fn, root = tool
    fx.determination(
        root, "d-000000000001", open_discrepancy="the RFC and the IUT disagree"
    )
    result, text = await _dossier(fn)
    assert "FLAG: open discrepancy" in text
    assert "the RFC and the IUT disagree" in dossier.blocks_of(text)
    assert result["counts"]["gaps"]["open discrepancy"] == 1


async def test_check_cells_read_no_ai_output_cited_without_ai_output(tool):
    fn, root = tool
    fx.determination(root, "d-000000000001")
    _, text = await _dossier(fn)
    row = next(line for line in text.splitlines() if line.startswith("| none recorded"))
    assert row.count(dossier.NO_AI_OUTPUT) == 5


async def test_a_determination_citing_ai_output_with_no_check_reads_not_recorded(tool):
    fn, root = tool
    ai = _preserve(root, "ai_output", b"action a\n")
    fx.determination(root, "d-000000000001", citations=[_cite("preserved_output", ai)])
    result, text = await _dossier(fn)
    assert text.count(dossier.NOT_RECORDED) >= 5
    assert result["counts"]["gaps"]["check not recorded"] == 5
    assert "prompt: not preserved: no prompt citation beside the AI output" in text
    assert result["counts"]["gaps"]["prompt not preserved"] == 1


async def test_a_stored_check_renders_in_its_runners_vocabulary(tool):
    fn, root = tool
    ai = _preserve(root, "ai_output", b"action a\n")
    prompt = _preserve(root, "prompt", b"write action a\n")
    check = {
        "check": "b1",
        "result": "PASS",
        "runner": "tool",
        "access": "full",
        "method": "ivy_compile",
        "pointer": {"kind": "journal_row"},
    }
    fx.determination(
        root,
        "d-000000000001",
        citations=[
            _cite("preserved_output", ai),
            _cite("preserved_output", prompt),
            _cite("certification_check", check),
        ],
    )
    result, text = await _dossier(fn)
    row = next(line for line in text.splitlines() if line.startswith("| none recorded"))
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert cells[-5] == "PASS"
    assert cells[-4:] == [dossier.NOT_RECORDED] * 4
    assert result["counts"]["gaps"]["check not recorded"] == 4
    assert "prompt not preserved" not in result["counts"]["gaps"]


# ---------------------------------------------------------------------------
# Chains and amendments
# ---------------------------------------------------------------------------


async def test_a_chain_is_rendered_oldest_first_with_the_superseding_rationale(tool):
    fn, root = tool
    tag = fx.tag_subject("rfc4271:6.8")
    fx.determination(
        root,
        "d-000000000002",
        subject=tag,
        answer="second",
        timestamp="2026-10-02T10:00:00+00:00",
    )
    fx.determination(
        root,
        "d-000000000001",
        subject=tag,
        answer="first",
        history=[
            dict(fx.superseded_by("d-000000000002"), reason="the topology changed")
        ],
    )
    _, text = await _dossier(fn)
    assert text.index("#### d-000000000001") < text.index("#### d-000000000002")
    assert "superseded by d-000000000002: the topology changed" in text
    assert "second (2 on its chain)" in text


async def test_a_withdrawal_shows_its_entry_and_the_ticket_it_reopened(tool):
    fn, root = tool
    fx.determination(
        root, "d-000000000001", history=[dict(fx.withdrawal(), reason="it was wrong")]
    )
    fx.ticket(
        root,
        "t-000000000001",
        kind="question",
        opened_by="withdrawal_writer",
        opener={"kind": "determination", "home": "bgp", "id": "d-000000000001"},
    )
    _, text = await _dossier(fn)
    assert "withdrawn" in text and "it was wrong" in text
    assert "reopened t-000000000001" in text


async def test_a_determination_on_a_changed_file_reads_on_an_older_version(tool):
    fn, root = tool
    fx.determination(
        root,
        "d-000000000001",
        subject=fx.file_subject("x.ivy"),
        source_stamp={"commit": "abc", "path": "x.ivy", "dirty": True},
    )
    _, text = await _dossier(fn)
    assert "dirty at settling, not compared" in text


# ---------------------------------------------------------------------------
# Range and the open tickets
# ---------------------------------------------------------------------------


async def test_a_subject_prefix_narrows_and_counts_tickets_not_tied_to_it(tool):
    fn, root = tool
    fx.determination(
        root, "d-000000000001", subject=fx.tag_subject("rfc4271:6.8"), answer="in range"
    )
    fx.determination(
        root,
        "d-000000000002",
        subject=fx.tag_subject("rfc4271:4.2"),
        answer="out of range",
    )
    fx.ticket(
        root,
        "t-000000000001",
        kind="question",
        text="tied by subject",
        subject=fx.tag_subject("rfc4271:6.8.1"),
    )
    fx.ticket(
        root,
        "t-000000000002",
        kind="question",
        text="tied by opener",
        opener={"kind": "determination", "home": "bgp", "id": "d-000000000001"},
    )
    fx.ticket(root, "t-000000000003", text="untied")
    _, text = await _dossier(fn, subject_prefix="rfc4271:6.8")
    assert "in range" in text and "out of range" not in text
    assert "tied by subject" in text and "tied by opener" in text
    assert "untied" not in text
    assert "1 open ticket not tied to this range" in text


async def test_an_effort_narrows_to_what_its_closes_reach_and_shows_its_fog(tool):
    fn, root = tool
    fx.effort(root, "e-000000000001", goal="g", fog="topology unclear")
    fx.determination(root, "d-000000000001", answer="reached")
    fx.determination(root, "d-000000000002", answer="not reached")
    fx.ticket(
        root,
        "t-000000000001",
        kind="question",
        effort="e-000000000001",
        close=fx.close(cites=["d-000000000001"]),
    )
    fx.ticket(root, "t-000000000002", text="open in effort", effort="e-000000000001")
    _, text = await _dossier(fn, effort_id="e-000000000001")
    assert "reached" in text and "not reached" not in text
    assert "open in effort" in text and "Fog: topology unclear" in text


async def test_the_open_tickets_section_names_standing_and_opener(tool):
    fn, root = tool
    fx.determination(root, "d-000000000001")
    fx.ticket(
        root,
        "t-000000000001",
        kind="question",
        text="a gap",
        opener={"kind": "determination", "home": "bgp", "id": "d-000000000001"},
    )
    fx.ticket(root, "t-000000000002", text="closed", close=fx.close())
    _, text = await _dossier(fn)
    line = next(x for x in text.splitlines() if "t-000000000001" in x and "a gap" in x)
    assert "open" in line and "opened by d-000000000001" in line
    assert "t-000000000002" not in text


async def test_the_limitations_block_carries_the_fixed_cannot_see_list_and_store(tool):
    fn, root = tool
    _, text = await _dossier(fn)
    limitations = text[text.index("## Limitations") : text.index("## Subjects")]
    for item in (
        "questions asked without a framing",
        "determinations refused for naming no home",
        "questions dismissed in a session that ended without its end hook",
        "rulings and gate verdicts from before the record began",
    ):
        assert item in limitations
    assert "Store: " in limitations


@pytest.mark.parametrize(
    "records, folders, said",
    [
        (2, [], "2"),
        (0, ["tickets"], "every ticket"),
        (1, ["efforts", "determinations"], "1 · every determination · every effort"),
    ],
)
async def test_the_kept_dossier_tells_an_unreadable_folder_from_one_record(
    tool, records, folders, said
):
    fn, root = tool
    fx.state(root).mkdir()
    for n in range(records):
        fx.ticket(root, f"t-00000000000{n}")
        (fx.state(root) / "tickets" / f"t-00000000000{n}.yaml").write_text("[bad\n")
    for folder in folders:
        (fx.state(root) / folder).symlink_to(root / "gone")
    _, text = await _dossier(fn)
    assert f"Records left out as unreadable: {said}\n" in text


def test_payload_bytes_round_trips_into_a_block():
    payload = {"b": [1, 2], "a": "x"}
    text = dossier.block("Source: j", pr.payload_bytes(payload).decode())
    assert dossier.check_blocks(text, [pr.payload_bytes(payload)]) == (1, 1, [])


# ---------------------------------------------------------------------------
# A folder that cannot be used
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shape, fault, remedy",
    [
        ("a file", "is not a folder", "Move or remove it"),
        (
            "a link to nothing",
            "is a link that leads nowhere",
            "Repair or remove the link",
        ),
    ],
)
async def test_a_dossier_is_not_written_where_none_can_be_exported(
    tool, shape, fault, remedy
):
    fn, root = tool
    folder = fx.state(root) / "dossiers"
    folder.parent.mkdir()
    broken_folder(folder, shape)
    before = sorted(root.rglob("*"))

    result = await fn(action="dossier", protocol="bgp")

    assert result["success"] is False, result
    assert result["message"] == (
        f"{folder} {fault}, so no dossier can be exported in the home of protocol "
        f"'bgp'. {remedy}. Nothing was written."
    )
    assert sorted(root.rglob("*")) == before


@CLOSED_STORES
async def test_a_dossier_says_that_the_store_was_not_counted(
    tool, monkeypatch, deny, closed
):
    fn, root = tool
    _preserve(root, "ai_output", b"the model's text")
    deny(monkeypatch, fx.state(root) / closed)

    result, text = await _dossier(fn)

    [line] = [line for line in text.splitlines() if line.startswith("Store: ")]
    why = (
        f"not counted, {fx.state(root) / closed} cannot be read or entered. "
        "Change its permissions."
    )
    assert line == f"Store: {why}"
    assert f"store {why}" in result["warnings"]
