"""Tests for the pointer resolver.

Every citation names its store and home. :func:`resolve` reads what a
pointer names (a journal row in the home's live journal or its archive, a
preserved output by digest, a determination by home and id, a file at its
commit and line range, a question row in a session's Question record) and
returns its bytes, or why it does not resolve now. It never raises on a bad
pointer.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from ivy_lsp.mcp.tools import pointer_resolver as pr
from tests import record_fixtures as fx
from tests.helpers.access_denied import deny_entering, deny_listing


@pytest.fixture
def root(tmp_path: Path) -> Path:
    for home in ("bgp", "quic"):
        (tmp_path / "protocol-testing" / home).mkdir(parents=True)
    return tmp_path


def _ctx(root: Path) -> SimpleNamespace:
    return SimpleNamespace(root=str(root), active_workspace=None)


def _resolve(root, kind, pointer, home="bgp", **kw):
    return pr.resolve(_ctx(root), kind, pointer, home=home, **kw)


# ---------------------------------------------------------------------------
# Journal rows
# ---------------------------------------------------------------------------


def _journal(
    root: Path, rows: list[dict], home: str = "bgp", archive: str | None = None
):
    state = fx.state(root, home)
    state.mkdir(parents=True, exist_ok=True)
    if archive is None:
        path = state / "workflow-journal.yaml"
    else:
        (state / "journal-archive").mkdir(exist_ok=True)
        path = state / "journal-archive" / archive
    path.write_text(yaml.safe_dump(rows, sort_keys=False))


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


def test_a_journal_row_resolves_to_its_payload_in_the_live_journal(root):
    payload = {"gate": "G2", "verdict": "SOUND", "vote": "3-0"}
    _journal(root, [_row("aaaaaaaaaaaa", {"x": 1}), _row("bbbbbbbbbbbb", payload)])
    got = _resolve(root, "journal_row", {"home": "bgp", "event_id": "bbbbbbbbbbbb"})
    assert got == pr.payload_bytes(payload)


def test_a_journal_row_rotated_into_the_archive_still_resolves(root):
    _journal(root, [_row("aaaaaaaaaaaa", {"x": 1})])
    _journal(root, [_row("cccccccccccc", {"y": 2})], archive="2026-10-01.yaml")
    got = _resolve(root, "journal_row", {"home": "bgp", "event_id": "cccccccccccc"})
    assert got == pr.payload_bytes({"y": 2})


def test_a_journal_row_is_read_in_the_home_its_pointer_names(root):
    _journal(root, [_row("dddddddddddd", {"z": 3})], home="quic")
    assert _resolve(
        root, "journal_row", {"home": "quic", "event_id": "dddddddddddd"}
    ) == pr.payload_bytes({"z": 3})


def test_a_missing_journal_row_says_so(root):
    _journal(root, [_row("aaaaaaaaaaaa", {"x": 1})])
    got = _resolve(root, "journal_row", {"home": "bgp", "event_id": "ffffffffffff"})
    assert isinstance(got, pr.Unresolvable)
    assert "ffffffffffff" in got.reason


@pytest.mark.parametrize(
    "text, said",
    [
        ("[unclosed\n", "cannot parse journal at {path}: "),
        ("a: 1\n", "journal at {path} parsed to dict, expected a list"),
    ],
    ids=["no-yaml", "no-list"],
)
def test_a_broken_journal_gives_the_reason_it_cannot_be_read(root, text, said):
    """It is no closed folder, so no remedy is named; what is wrong still is."""
    state = fx.state(root)
    state.mkdir(parents=True)
    path = state / "workflow-journal.yaml"
    path.write_text(text)
    pointer = {"home": "bgp", "event_id": "aaaaaaaaaaaa"}

    got = _resolve(root, "journal_row", pointer)

    assert isinstance(got, pr.Unresolvable)
    assert got.reason.startswith(
        "no event aaaaaaaaaaaa in the bgp journal or its archive "
        f"({said.format(path=path)}"
    )
    assert pr.journal_payload(_ctx(root), pointer) == got


@pytest.mark.parametrize("closed", [".", "journal-archive"])
def test_a_journal_in_a_closed_folder_names_that_folder_once(root, monkeypatch, closed):
    _journal(root, [_row("aaaaaaaaaaaa", {"x": 1})])
    for day in ("2026-10-01", "2026-10-02"):
        _journal(root, [_row("cccccccccccc", {"y": 2})], archive=f"{day}.yaml")
    folder = fx.state(root) / closed
    deny_entering(monkeypatch, folder)
    pointer = {"home": "bgp", "event_id": "cccccccccccc"}

    expected = pr.Unresolvable(
        "no event cccccccccccc in the bgp journal or its archive "
        f"({folder} cannot be read or entered. Change its permissions.)"
    )
    assert _resolve(root, "journal_row", pointer) == expected
    assert pr.journal_payload(_ctx(root), pointer) == expected


def test_an_archive_that_may_not_be_listed_is_named(root, monkeypatch):
    _journal(root, [_row("cccccccccccc", {"y": 2})], archive="2026-10-01.yaml")
    archive = fx.state(root) / "journal-archive"
    deny_listing(monkeypatch, archive)
    pointer = {"home": "bgp", "event_id": "cccccccccccc"}

    expected = pr.Unresolvable(
        f"journal_row unreadable: {archive} cannot be read or entered. "
        "Change its permissions."
    )
    assert _resolve(root, "journal_row", pointer) == expected
    assert pr.journal_payload(_ctx(root), pointer) == expected


@pytest.mark.parametrize(
    ("said", "given"),
    [
        ("Input/output error", "Input/output error: '{archive}'"),
        ("Input/output error\non the second disk", "Input/output error"),
    ],
)
def test_an_archive_that_fails_for_another_cause_gives_it_and_no_remedy(
    root, monkeypatch, said, given
):
    """The first line of it, when the system says more."""
    _journal(root, [_row("cccccccccccc", {"y": 2})], archive="2026-10-01.yaml")
    archive = fx.state(root) / "journal-archive"

    def broken(folder):
        raise OSError(errno.EIO, said, folder)

    monkeypatch.setattr(os, "listdir", broken)
    pointer = {"home": "bgp", "event_id": "cccccccccccc"}

    expected = pr.Unresolvable(
        f"journal_row unreadable: [Errno 5] {given.format(archive=archive)}"
    )
    assert _resolve(root, "journal_row", pointer) == expected
    assert pr.journal_payload(_ctx(root), pointer) == expected


def test_payload_bytes_is_independent_of_key_order():
    assert pr.payload_bytes({"a": 1, "b": 2}) == pr.payload_bytes({"b": 2, "a": 1})


# ---------------------------------------------------------------------------
# Preserved outputs
# ---------------------------------------------------------------------------


def _preserve(root: Path, sub_kind: str, content: bytes, home: str = "bgp") -> dict:
    digest = hashlib.sha256(content).hexdigest()
    folder = fx.state(root, home) / "preserved" / sub_kind
    folder.mkdir(parents=True, exist_ok=True)
    (folder / digest).write_bytes(content)
    return {"digest": digest, "size": len(content), "sub_kind": sub_kind}


def test_a_preserved_output_resolves_to_its_bytes_in_the_citing_home(root):
    pointer = _preserve(root, "agent_reply", b"VERDICT: SOUND\n")
    assert _resolve(root, "preserved_output", pointer) == b"VERDICT: SOUND\n"
    assert isinstance(
        _resolve(root, "preserved_output", pointer, home="quic"), pr.Unresolvable
    )


def test_a_preserved_output_whose_bytes_changed_does_not_resolve(root):
    pointer = _preserve(root, "tool_output", b"PASS\n")
    path = fx.state(root) / "preserved" / "tool_output" / pointer["digest"]
    path.write_bytes(b"FAIL\n")
    got = _resolve(root, "preserved_output", pointer)
    assert isinstance(got, pr.Unresolvable) and "digest" in got.reason


def test_a_preserved_output_whose_size_disagrees_does_not_resolve(root):
    pointer = dict(_preserve(root, "prompt", b"hello"), size=6)
    got = _resolve(root, "preserved_output", pointer)
    assert isinstance(got, pr.Unresolvable) and "size" in got.reason


def test_an_unknown_sub_kind_does_not_resolve(root):
    got = _resolve(
        root,
        "preserved_output",
        {"digest": "a" * 64, "size": 1, "sub_kind": "../tickets"},
    )
    assert isinstance(got, pr.Unresolvable)
    assert "is not a preserved sub-kind" in got.reason


# ---------------------------------------------------------------------------
# Determinations
# ---------------------------------------------------------------------------


def test_a_determination_resolves_to_its_record_file(root):
    fx.determination(root, "d-000000000001", home="quic")
    path = fx.state(root, "quic") / "determinations" / "d-000000000001.yaml"
    assert (
        _resolve(root, "determination", {"home": "quic", "id": "d-000000000001"})
        == path.read_bytes()
    )


def test_a_missing_determination_does_not_resolve(root):
    got = _resolve(root, "determination", {"home": "bgp", "id": "d-0000000000ff"})
    assert isinstance(got, pr.Unresolvable)


def test_a_malformed_determination_id_does_not_resolve(root):
    got = _resolve(root, "determination", {"home": "bgp", "id": "../../etc"})
    assert isinstance(got, pr.Unresolvable)


def test_a_determination_in_a_closed_folder_names_that_folder(root, monkeypatch):
    fx.determination(root, "d-000000000001")
    folder = fx.state(root) / "determinations"
    deny_entering(monkeypatch, folder)

    got = _resolve(root, "determination", {"home": "bgp", "id": "d-000000000001"})

    assert got == pr.Unresolvable(
        f"determination unreadable: {folder} cannot be read or entered. "
        "Change its permissions."
    )


def test_a_determination_that_is_a_folder_gives_the_systems_own_reason(root):
    path = fx.state(root) / "determinations" / "d-000000000001.yaml"
    path.mkdir(parents=True)

    got = _resolve(root, "determination", {"home": "bgp", "id": "d-000000000001"})

    assert got == pr.Unresolvable(
        f"determination unreadable: [Errno 21] Is a directory: '{path}'"
    )


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def repo(root):
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "t@example.org")
    _git(root, "config", "user.name", "t")
    model = root / "protocol-testing" / "bgp" / "bgp_fsm.ivy"
    model.write_text("one\ntwo\nthree\nfour\n")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "one")
    return root, _git(root, "rev-parse", "HEAD"), model


def test_a_file_at_its_commit_resolves_to_its_line_range(repo):
    root, commit, model = repo
    model.write_text("changed\n")
    got = _resolve(
        root,
        "file",
        {"path": "protocol-testing/bgp/bgp_fsm.ivy", "commit": commit, "lines": "2-3"},
    )
    assert got == b"two\nthree\n"


def test_a_file_without_a_commit_resolves_to_todays_bytes(repo):
    root, _, model = repo
    model.write_text("today\n")
    assert (
        _resolve(root, "file", {"path": "protocol-testing/bgp/bgp_fsm.ivy"})
        == b"today\n"
    )


def test_a_single_line_resolves(repo):
    root, commit, _ = repo
    assert (
        _resolve(
            root,
            "file",
            {
                "path": "protocol-testing/bgp/bgp_fsm.ivy",
                "commit": commit,
                "lines": "4",
            },
        )
        == b"four\n"
    )


def test_a_file_at_a_commit_that_is_gone_does_not_resolve(repo):
    root, _, _ = repo
    got = _resolve(
        root, "file", {"path": "protocol-testing/bgp/bgp_fsm.ivy", "commit": "0" * 40}
    )
    assert isinstance(got, pr.Unresolvable)


def test_a_dirty_file_resolves_only_while_its_digest_matches(repo):
    root, _, model = repo
    model.write_text("dirty\n")
    digest = hashlib.sha256(b"dirty\n").hexdigest()
    pointer = {
        "path": "protocol-testing/bgp/bgp_fsm.ivy",
        "dirty": True,
        "digest": digest,
    }
    assert _resolve(root, "file", pointer) == b"dirty\n"
    model.write_text("dirtier\n")
    assert isinstance(_resolve(root, "file", pointer), pr.Unresolvable)


def test_malformed_lines_do_not_resolve(repo):
    root, commit, _ = repo
    got = _resolve(
        root,
        "file",
        {
            "path": "protocol-testing/bgp/bgp_fsm.ivy",
            "commit": commit,
            "lines": "three to four",
        },
    )
    assert isinstance(got, pr.Unresolvable) and "lines" in got.reason


def test_a_missing_file_does_not_resolve(root):
    assert isinstance(
        _resolve(root, "file", {"path": "nowhere/x.ivy"}), pr.Unresolvable
    )


# ---------------------------------------------------------------------------
# Question rows
# ---------------------------------------------------------------------------


def _sessions(tmp_path: Path) -> Path:
    folder = tmp_path / "sessions"
    (folder / "me").mkdir(parents=True)
    return folder


def test_a_question_record_row_resolves_in_the_session_its_log_names(root, tmp_path):
    sessions = _sessions(tmp_path)
    (sessions / "other").mkdir()
    row = {"id": "q-0123456789ab", "question": "Which?"}
    (sessions / "other" / "questions.jsonl").write_text(
        json.dumps({"id": "q-000000000000"}) + "\n" + json.dumps(row) + "\n"
    )
    got = _resolve(
        root,
        "question_record",
        {"row_id": "q-0123456789ab", "log": "other"},
        session_folder=sessions / "me",
    )
    assert json.loads(got) == row


def test_a_question_row_in_a_rotated_record_resolves(root, tmp_path):
    sessions = _sessions(tmp_path)
    (sessions / "other").mkdir()
    (sessions / "other" / "questions.jsonl.1").write_text(
        json.dumps({"id": "q-0123456789ab"}) + "\n"
    )
    got = _resolve(
        root,
        "question_record",
        {"row_id": "q-0123456789ab", "log": "other"},
        session_folder=sessions / "me",
    )
    assert not isinstance(got, pr.Unresolvable)


def test_a_question_row_with_no_visible_session_folder_does_not_resolve(root):
    got = _resolve(
        root,
        "question_record",
        {"row_id": "q-0123456789ab", "log": "other"},
        session_folder=None,
    )
    assert isinstance(got, pr.Unresolvable) and "Session folder" in got.reason


def test_a_log_that_is_not_a_session_id_does_not_resolve(root, tmp_path):
    got = _resolve(
        root,
        "question_record",
        {"row_id": "q-1", "log": "../../x"},
        session_folder=_sessions(tmp_path) / "me",
    )
    assert isinstance(got, pr.Unresolvable)
    assert "is not a session id" in got.reason


def test_a_question_history_row_resolves_in_its_home(root):
    state = fx.state(root)
    state.mkdir(parents=True)
    (state / "askuserquestion-log.jsonl").write_text(json.dumps({"id": "q-9"}) + "\n")
    got = _resolve(root, "question_record", {"row_id": "q-9", "home": "bgp"})
    assert json.loads(got) == {"id": "q-9"}


# ---------------------------------------------------------------------------
# Never raises
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kind, pointer",
    [
        ("journal_row", {"home": "nosuch", "event_id": "x"}),
        ("journal_row", {}),
        ("determination", None),
        ("certification_check", {"check": "b1"}),
        ("nonsense", {"a": 1}),
    ],
)
def test_a_bad_pointer_is_unresolvable_never_an_exception(root, kind, pointer):
    assert isinstance(_resolve(root, kind, pointer), pr.Unresolvable)
