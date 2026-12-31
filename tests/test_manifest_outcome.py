"""Tests for the outcome ``ivy_manifest`` gives its replies.

Validate reads FAIL ``check_failed`` when some manifest is not valid, PASS when
every manifest it checked is valid, ERROR ``environment_missing`` when no
manifest could be checked, and VACUOUS when no manifest matched: ``empty_scope``
for a filter that names no protocol folder, ``no_obligations`` for a known
protocol, or the whole workspace, with no manifest. Its evidence counts
manifests, and a manifest whose texts could not be checked is listed as
unevaluated.

Staleness is a report: PASS when at least one manifest was measured, whatever
the measurement says, the stale ones named in the witness; VACUOUS when no
manifest records anything to measure; ERROR ``environment_missing`` when
nothing could be measured or there is no RFC service. A manifest is measured
when its content hash was compared, or the RFC Editor answered about its RFC.

info and refresh keep the floor outcome.

Hermetic: synthetic manifests in the test's temporary workspace, the synthetic
RFC in a temporary local RFC directory, and ``urlopen`` patched in every test.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
from unittest.mock import patch

import pytest

from ivy_lsp.core.rfc.service import RFC_OFFLINE_REFUSAL
from ivy_lsp.infra.config import reset_config
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import McpServerState, create_mcp_app
from ivy_lsp.mcp.tools.recovery import workspace_stamp
from tests.helpers.access_denied import deny_entering, deny_listing, deny_reading
from tests.helpers.fake_urlopen import URLOPEN, respond_with
from tests.helpers.mcp_helpers import CapturingMcp, extract_text, get_mcp_app
from tests.helpers.reply import http_ctx, reply_header
from tests.helpers.unreadable_yaml import UNREADABLE_VALUES, kind_said

RFC_TEXT = """\
Request for Comments: 9999

1.  Introduction

   The sender MUST send data promptly.

2.  Summary

   Next text.
"""
RFC_HASH = hashlib.sha256(RFC_TEXT.encode("utf-8")).hexdigest()
RECORD = f"""\
metadata:
  source: "https://www.rfc-editor.org/rfc/rfc9999.txt"
  content_hash: "{RFC_HASH}"
"""
FOUND = "The sender MUST send data promptly."
NOT_FOUND = "The sender MUST send data slowly."


def _must_not_fetch(*_args, **_kwargs):
    pytest.fail("a network fetch was attempted")


def _unreachable(*_args, **_kwargs):
    raise OSError("network unreachable")


def _requirement(rid: str, text: str, level: str = "MUST") -> str:
    return (
        f"  {rid}:\n    text: {json.dumps(text)}\n"
        f"    section: '1'\n    level: {level}\n"
    )


def _manifest(*requirements: str, rfc: str = "RFC9999", record: str = RECORD) -> str:
    return f"rfc: {rfc}\n{record}requirements:\n" + "".join(requirements)


def _path(protocol: str) -> str:
    return f"protocol-testing/{protocol}/{protocol}_requirements.yaml"


@pytest.fixture
def manifest_tool(monkeypatch, tmp_path):
    """Return a coroutine that writes manifests and calls ``ivy_manifest`` once.

    ``manifests`` maps a protocol folder to its manifest's text or bytes; ``folders``
    adds protocol folders with no manifest. ``network`` is the patched
    ``urlopen``'s side effect; with none, any fetch fails the test.
    """

    async def run(
        manifests: dict[str, str | bytes],
        arguments: dict,
        *,
        folders: tuple[str, ...] = (),
        offline: bool = False,
        network=None,
    ) -> dict:
        rfc_dir = tmp_path / "rfcs"
        rfc_dir.mkdir(exist_ok=True)
        (rfc_dir / "rfc9999.txt").write_text(RFC_TEXT, encoding="utf-8")
        (tmp_path / "protocol-testing").mkdir(exist_ok=True)
        for protocol, text in manifests.items():
            path = tmp_path / _path(protocol)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(text if isinstance(text, bytes) else text.encode())
        for folder in folders:
            (tmp_path / "protocol-testing" / folder).mkdir(exist_ok=True)
        monkeypatch.setenv("IVY_LSP_RFC_LOCAL_DIR", str(rfc_dir))
        monkeypatch.setenv("IVY_LSP_RFC_OFFLINE", "1" if offline else "0")
        reset_config()
        app = get_mcp_app(str(tmp_path))
        with patch(URLOPEN, side_effect=network or _must_not_fetch) as urlopen:
            result = await app.call_tool("ivy_manifest", arguments)
        if network is None:
            urlopen.assert_not_called()
        return json.loads(extract_text(result))

    yield run
    reset_config()


def _local_source(tmp_path, text: str = "A source document.\n") -> str:
    """Write a local source file and return its metadata block."""
    source = tmp_path / "source.txt"
    source.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return f'metadata:\n  source: "{source}"\n  content_hash: "{digest}"\n'


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------


class TestValidateOutcome:
    @pytest.mark.asyncio
    async def test_a_manifest_not_valid_beside_a_valid_one_is_a_fail(
        self, manifest_tool
    ):
        payload = await manifest_tool(
            {
                "a": _manifest(_requirement("rfc9999:1:a", FOUND)),
                "b": _manifest(_requirement("rfc9999:1:b", NOT_FOUND)),
            },
            {"mode": "validate"},
        )
        assert payload["all_valid"] is False
        outcome = payload["outcome"]
        assert (outcome["tool"], outcome["status"], outcome["reason"]) == (
            "ivy_manifest",
            "FAIL",
            "check_failed",
        )
        assert outcome["detail"] == "1 of 2 manifest(s) not valid"
        evidence = outcome["evidence"]
        assert evidence["kind"] == "files"
        assert (
            evidence["evaluated"],
            evidence["discharged"],
            evidence["refuted"],
        ) == (2, 1, 1)
        assert evidence["subjects"] == [_path("a"), _path("b")]
        assert evidence["unevaluated"] == []

    @pytest.mark.asyncio
    async def test_a_structural_warning_alone_is_a_fail(self, manifest_tool):
        # A text found in its section, so the one warning is the level's.
        payload = await manifest_tool(
            {"a": _manifest(_requirement("rfc9999:1:a", FOUND, level="FOO"))},
            {"mode": "validate"},
        )
        (result,) = payload["results"]
        (warning,) = result["warnings"]
        assert warning.startswith("rfc9999:1:a: invalid level 'FOO'.")
        outcome = payload["outcome"]
        assert (outcome["status"], outcome["reason"]) == ("FAIL", "check_failed")
        assert outcome["detail"] == "1 of 1 manifest(s) not valid"

    @UNREADABLE_VALUES
    @pytest.mark.asyncio
    async def test_a_manifest_yaml_cannot_build_says_the_kind_of_error(
        self, manifest_tool, value
    ):
        payload = await manifest_tool(
            {"a": b"requirements: " + value}, {"mode": "validate"}
        )
        (result,) = payload["results"]
        (warning,) = result["warnings"]
        assert warning.startswith(f"Failed to load: {kind_said(value)}")
        assert payload["outcome"]["status"] == "FAIL"

    @pytest.mark.asyncio
    async def test_a_level_synonym_is_information_and_a_pass(self, manifest_tool):
        payload = await manifest_tool(
            {"a": _manifest(_requirement("rfc9999:1:a", FOUND, level="SHALL"))},
            {"mode": "validate"},
        )
        (result,) = payload["results"]
        assert result["warnings"] == []
        assert result["info"] == [
            "Level normalized: rfc9999:1:a: 'SHALL' reads as 'MUST'"
        ]
        assert result["valid"] is True
        outcome = payload["outcome"]
        assert (outcome["status"], outcome["reason"]) == ("PASS", None)
        assert outcome["detail"] == "1 manifest(s) valid"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "level_line",
        ["", "    level:\n", "    level: ''\n"],
        ids=["missing", "null", "empty"],
    )
    async def test_a_missing_level_is_a_fail(self, manifest_tool, level_line):
        requirement = (
            f"  rfc9999:1:a:\n    text: {json.dumps(FOUND)}\n    section: '1'\n"
            + level_line
        )
        payload = await manifest_tool(
            {"a": _manifest(requirement)}, {"mode": "validate"}
        )
        (result,) = payload["results"]
        assert result["warnings"] == ["rfc9999:1:a: missing or empty 'level' field"]
        outcome = payload["outcome"]
        assert (outcome["status"], outcome["reason"]) == ("FAIL", "check_failed")
        assert outcome["detail"] == "1 of 1 manifest(s) not valid"

    @pytest.mark.asyncio
    async def test_a_manifest_with_no_rfc_still_names_its_level_synonym(
        self, manifest_tool
    ):
        manifest = f"{RECORD}requirements:\n" + _requirement(
            "rfc9999:1:a", FOUND, level="SHALL"
        )
        payload = await manifest_tool({"a": manifest}, {"mode": "validate"})
        (result,) = payload["results"]
        assert result["warnings"] == ["Missing or empty 'rfc' field"]
        assert result["info"] == [
            "Level normalized: rfc9999:1:a: 'SHALL' reads as 'MUST'"
        ]
        assert payload["outcome"]["status"] == "FAIL"

    @pytest.mark.asyncio
    async def test_requirements_not_a_mapping_is_a_fail_with_no_level_line(
        self, manifest_tool
    ):
        payload = await manifest_tool(
            {"a": f"rfc: RFC9999\n{RECORD}requirements:\n  - 1\n  - 2\n"},
            {"mode": "validate"},
        )
        (result,) = payload["results"]
        assert result["warnings"] == ["'requirements' field is not a mapping"]
        assert result["info"] == []
        outcome = payload["outcome"]
        assert (outcome["status"], outcome["reason"]) == ("FAIL", "check_failed")

    @pytest.mark.asyncio
    async def test_every_manifest_valid_is_a_pass_counting_manifests(
        self, manifest_tool
    ):
        payload = await manifest_tool(
            {
                "a": _manifest(_requirement("rfc9999:1:a", FOUND)),
                "b": _manifest(_requirement("rfc9999:1:b", FOUND)),
            },
            {"mode": "validate"},
        )
        outcome = payload["outcome"]
        assert (outcome["status"], outcome["reason"]) == ("PASS", None)
        assert outcome["detail"] == "2 manifest(s) valid"
        evidence = outcome["evidence"]
        assert (
            evidence["kind"],
            evidence["evaluated"],
            evidence["discharged"],
            evidence["refuted"],
        ) == ("files", 2, 2, 0)
        assert evidence["subjects"] == [_path("a"), _path("b")]

    @pytest.mark.asyncio
    async def test_a_manifest_not_checked_beside_a_valid_one_is_a_pass_naming_it(
        self, manifest_tool
    ):
        # RFC offline mode: the local RFC 9999 is served, RFC 9998 is not.
        payload = await manifest_tool(
            {
                "a": _manifest(_requirement("rfc9999:1:a", FOUND)),
                "b": _manifest(_requirement("rfc9998:1:b", FOUND), rfc="RFC9998"),
            },
            {"mode": "validate"},
            offline=True,
        )
        assert payload["all_valid"] is True
        outcome = payload["outcome"]
        assert (outcome["status"], outcome["reason"]) == ("PASS", None)
        evidence = outcome["evidence"]
        assert (
            evidence["evaluated"],
            evidence["discharged"],
            evidence["refuted"],
        ) == (1, 1, 0)
        assert evidence["subjects"] == [_path("a")]
        assert evidence["unevaluated"] == [_path("b")]
        assert outcome["detail"].startswith("1 manifest(s) valid; 1 not checked: ")
        assert _path("b") in outcome["detail"]
        assert RFC_OFFLINE_REFUSAL in outcome["detail"]

    @pytest.mark.asyncio
    async def test_no_manifest_checked_is_an_environment_error(self, manifest_tool):
        payload = await manifest_tool(
            {"b": _manifest(_requirement("rfc9998:1:b", FOUND), rfc="RFC9998")},
            {"mode": "validate"},
            offline=True,
        )
        assert payload["all_valid"] is True
        outcome = payload["outcome"]
        assert (outcome["status"], outcome["reason"]) == (
            "ERROR",
            "environment_missing",
        )
        assert RFC_OFFLINE_REFUSAL in outcome["detail"]
        evidence = outcome["evidence"]
        assert evidence["evaluated"] == 0
        assert evidence["unevaluated"] == [_path("b")]

    @pytest.mark.asyncio
    async def test_no_rfc_service_checks_no_manifest(self, tmp_path):
        path = tmp_path / _path("a")
        path.parent.mkdir(parents=True)
        path.write_text(_manifest(_requirement("rfc9999:1:a", FOUND)), encoding="utf-8")
        app = create_mcp_app(ToolContext(root=str(tmp_path)))
        with patch(URLOPEN, side_effect=_must_not_fetch):
            payload = json.loads(
                extract_text(await app.call_tool("ivy_manifest", {"mode": "validate"}))
            )
        outcome = payload["outcome"]
        assert (outcome["status"], outcome["reason"]) == (
            "ERROR",
            "environment_missing",
        )
        assert "RFC service not initialized" in outcome["detail"]

    @pytest.mark.asyncio
    async def test_a_document_that_is_not_an_rfc_alone_is_a_pass(self, manifest_tool):
        payload = await manifest_tool(
            {
                "m": _manifest(
                    _requirement("minip:1:x", "Anything at all."),
                    rfc="MINIP-1",
                    record="",
                )
            },
            {"mode": "validate"},
        )
        outcome = payload["outcome"]
        assert (outcome["status"], outcome["reason"]) == ("PASS", None)
        assert (
            outcome["evidence"]["evaluated"],
            outcome["evidence"]["discharged"],
        ) == (
            1,
            1,
        )

    @pytest.mark.asyncio
    async def test_a_fail_beside_an_unchecked_manifest_says_how_many_went_unchecked(
        self, manifest_tool
    ):
        payload = await manifest_tool(
            {
                "a": _manifest(_requirement("rfc9999:1:a", NOT_FOUND)),
                "b": _manifest(_requirement("rfc9998:1:b", FOUND), rfc="RFC9998"),
            },
            {"mode": "validate"},
            offline=True,
        )
        outcome = payload["outcome"]
        assert (outcome["status"], outcome["reason"]) == ("FAIL", "check_failed")
        assert outcome["detail"] == "1 of 1 manifest(s) not valid; 1 not checked"
        evidence = outcome["evidence"]
        assert (
            evidence["evaluated"],
            evidence["discharged"],
            evidence["refuted"],
        ) == (1, 0, 1)
        assert evidence["unevaluated"] == [_path("b")]

    @pytest.mark.asyncio
    async def test_a_filter_naming_no_protocol_folder_is_an_empty_scope(
        self, manifest_tool
    ):
        payload = await manifest_tool(
            {"a": _manifest(_requirement("rfc9999:1:a", NOT_FOUND))},
            {"mode": "validate", "protocol": "bpg"},
        )
        assert payload["results"] == []
        assert payload["all_valid"] is True
        outcome = payload["outcome"]
        assert (outcome["status"], outcome["reason"]) == ("VACUOUS", "empty_scope")
        assert "protocol-testing/bpg" in outcome["detail"]
        assert outcome["evidence"]["evaluated"] == 0

    @pytest.mark.asyncio
    async def test_a_known_protocol_with_no_manifest_has_no_obligations(
        self, manifest_tool
    ):
        payload = await manifest_tool(
            {"a": _manifest(_requirement("rfc9999:1:a", NOT_FOUND))},
            {"mode": "validate", "protocol": "c"},
            folders=("c",),
        )
        assert payload["results"] == []
        assert payload["all_valid"] is True
        outcome = payload["outcome"]
        assert (outcome["status"], outcome["reason"]) == ("VACUOUS", "no_obligations")
        assert "protocol-testing/c" in outcome["detail"]

    @pytest.mark.asyncio
    async def test_a_workspace_with_no_manifest_has_no_obligations(self, manifest_tool):
        payload = await manifest_tool({}, {"mode": "validate"}, folders=("c",))
        assert payload["results"] == []
        outcome = payload["outcome"]
        assert (outcome["status"], outcome["reason"]) == ("VACUOUS", "no_obligations")


# ---------------------------------------------------------------------------
# staleness
# ---------------------------------------------------------------------------


class TestStalenessOutcome:
    @pytest.mark.asyncio
    async def test_a_measured_fresh_manifest_is_a_pass(self, manifest_tool, tmp_path):
        payload = await manifest_tool(
            {
                "a": _manifest(
                    _requirement("rfc9999:1:a", FOUND), record=_local_source(tmp_path)
                )
            },
            {"mode": "staleness"},
        )
        (report,) = payload["reports"]
        assert report["content_hash_match"] is True
        outcome = payload["outcome"]
        assert (outcome["status"], outcome["reason"]) == ("PASS", None)
        evidence = outcome["evidence"]
        assert (
            evidence["kind"],
            evidence["evaluated"],
            evidence["discharged"],
            evidence["refuted"],
        ) == ("files", 1, 1, 0)
        assert evidence["subjects"] == [_path("a")]
        assert evidence["witness"]["stale"] == []

    @pytest.mark.asyncio
    async def test_a_measured_stale_manifest_is_a_pass_naming_it(
        self, manifest_tool, tmp_path
    ):
        record = _local_source(tmp_path)
        (tmp_path / "source.txt").write_text("A later source.\n", encoding="utf-8")
        payload = await manifest_tool(
            {"a": _manifest(_requirement("rfc9999:1:a", FOUND), record=record)},
            {"mode": "staleness"},
        )
        (report,) = payload["reports"]
        assert report["is_stale"] is True
        outcome = payload["outcome"]
        assert (outcome["status"], outcome["reason"]) == ("PASS", None)
        evidence = outcome["evidence"]
        assert (evidence["evaluated"], evidence["discharged"], evidence["refuted"]) == (
            1,
            1,
            0,
        )
        assert evidence["witness"]["stale"] == [_path("a")]

    @pytest.mark.asyncio
    async def test_every_manifest_without_metadata_has_no_obligations(
        self, manifest_tool
    ):
        payload = await manifest_tool(
            {
                "a": _manifest(_requirement("rfc9999:1:a", FOUND), record=""),
                "b": _manifest(_requirement("rfc9999:1:b", FOUND), record=""),
            },
            {"mode": "staleness"},
        )
        assert [r["status"] for r in payload["reports"]] == ["no_metadata"] * 2
        outcome = payload["outcome"]
        assert (outcome["status"], outcome["reason"]) == ("VACUOUS", "no_obligations")
        evidence = outcome["evidence"]
        assert evidence["evaluated"] == 0
        assert evidence["witness"]["no_obligations"] == [_path("a"), _path("b")]
        assert evidence["unevaluated"] == []

    @UNREADABLE_VALUES
    @pytest.mark.asyncio
    async def test_a_manifest_it_cannot_read_says_why_beside_one_with_no_metadata(
        self, manifest_tool, value
    ):
        payload = await manifest_tool(
            {
                "a": b"requirements: " + value,
                "b": _manifest(_requirement("rfc9999:1:b", FOUND), record=""),
            },
            {"mode": "staleness"},
        )
        unread, *no_metadata = payload["reports"]
        assert (unread["path"], unread["status"]) == (_path("a"), "unreadable")
        [error] = unread["info"]
        assert error.startswith(f"Failed to load: {kind_said(value)}")
        assert [(r["status"], r["info"]) for r in no_metadata] == [
            ("no_metadata", ["No metadata section; cannot check staleness."])
        ]
        outcome = payload["outcome"]
        assert (outcome["status"], outcome["reason"], outcome["detail"]) == (
            "ERROR",
            "environment_missing",
            error,
        )
        evidence = outcome["evidence"]
        assert evidence["unevaluated"] == [_path("a")]
        assert evidence["witness"]["no_obligations"] == [_path("b")]

    @pytest.mark.asyncio
    async def test_a_manifest_it_cannot_read_is_not_measured_beside_one_it_can(
        self, manifest_tool, tmp_path
    ):
        payload = await manifest_tool(
            {
                "a": "requirements: [unclosed\n",
                "b": _manifest(
                    _requirement("rfc9999:1:b", FOUND), record=_local_source(tmp_path)
                ),
            },
            {"mode": "staleness"},
        )
        outcome = payload["outcome"]
        assert (outcome["status"], outcome["reason"]) == ("PASS", None)
        assert outcome["detail"] == "1 manifest(s) measured, 0 stale; 1 not measured"
        evidence = outcome["evidence"]
        assert (evidence["subjects"], evidence["unevaluated"]) == (
            [_path("b")],
            [_path("a")],
        )

    @pytest.mark.asyncio
    async def test_metadata_recording_nothing_to_measure_has_no_obligations(
        self, manifest_tool
    ):
        record = 'metadata:\n  generated_at: "2026-10-27"\n'
        payload = await manifest_tool(
            {"a": _manifest(_requirement("rfc9999:1:a", FOUND), record=record)},
            {"mode": "staleness"},
        )
        outcome = payload["outcome"]
        assert (outcome["status"], outcome["reason"]) == ("VACUOUS", "no_obligations")
        assert outcome["evidence"]["witness"]["no_obligations"] == [_path("a")]

    @pytest.mark.asyncio
    async def test_every_source_fetch_failed_is_an_environment_error(
        self, manifest_tool
    ):
        payload = await manifest_tool(
            {"a": _manifest(_requirement("rfc9999:1:a", FOUND))},
            {"mode": "staleness"},
            network=_unreachable,
        )
        (report,) = payload["reports"]
        assert report["content_hash_match"] is None
        outcome = payload["outcome"]
        assert (outcome["status"], outcome["reason"]) == (
            "ERROR",
            "environment_missing",
        )
        assert outcome["detail"].startswith("Could not verify content hash")
        evidence = outcome["evidence"]
        assert evidence["evaluated"] == 0
        assert evidence["unevaluated"] == [_path("a")]

    @pytest.mark.asyncio
    async def test_an_rfc_editor_that_did_not_answer_measured_nothing(
        self, manifest_tool
    ):
        record = 'metadata:\n  generated_at: "2026-10-27"\n'
        payload = await manifest_tool(
            {"a": _manifest(_requirement("rfc9999:1:a", FOUND), record=record)},
            {"mode": "staleness", "check_online": True},
            network=_unreachable,
        )
        outcome = payload["outcome"]
        assert (outcome["status"], outcome["reason"]) == (
            "ERROR",
            "environment_missing",
        )
        assert outcome["detail"] == "The RFC Editor did not answer about RFC9999"
        assert outcome["evidence"]["unevaluated"] == [_path("a")]

    @pytest.mark.asyncio
    async def test_an_rfc_editor_that_answered_measured_the_manifest(
        self, manifest_tool
    ):
        record = 'metadata:\n  generated_at: "2026-10-27"\n'
        answer = json.dumps({"obsoleted_by": [], "updated_by": []})
        payload = await manifest_tool(
            {"a": _manifest(_requirement("rfc9999:1:a", FOUND), record=record)},
            {"mode": "staleness", "check_online": True},
            network=respond_with(answer),
        )
        outcome = payload["outcome"]
        assert (outcome["status"], outcome["reason"]) == ("PASS", None)
        assert outcome["evidence"]["subjects"] == [_path("a")]

    @pytest.mark.asyncio
    async def test_the_rfc_asked_about_comes_from_the_one_read_of_the_file(
        self, manifest_tool, monkeypatch
    ):
        opened: list[str] = []
        open_file = open

        def noting_open(file, *args, **kwargs):
            opened.append(str(file))
            return open_file(file, *args, **kwargs)

        monkeypatch.setattr("builtins.open", noting_open)
        record = 'metadata:\n  generated_at: "2026-10-27"\n'
        payload = await manifest_tool(
            {"a": _manifest(_requirement("rfc9999:1:a", FOUND), record=record)},
            {"mode": "staleness", "check_online": True},
            network=respond_with(json.dumps({"obsoleted_by": ["10000"]})),
        )
        [report] = payload["reports"]
        assert report["obsoleted_by"] == "RFC10000"
        assert len([name for name in opened if name.endswith(_path("a"))]) == 1

    @pytest.mark.asyncio
    async def test_no_rfc_service_is_an_environment_error(self, tmp_path):
        path = tmp_path / _path("a")
        path.parent.mkdir(parents=True)
        path.write_text(_manifest(_requirement("rfc9999:1:a", FOUND)), encoding="utf-8")
        app = create_mcp_app(ToolContext(root=str(tmp_path)))
        payload = json.loads(
            extract_text(await app.call_tool("ivy_manifest", {"mode": "staleness"}))
        )
        assert payload["success"] is False
        assert payload["message"] == "RFC service not initialized."
        outcome = payload["outcome"]
        assert (outcome["status"], outcome["reason"]) == (
            "ERROR",
            "environment_missing",
        )

    @pytest.mark.asyncio
    async def test_a_filter_naming_no_protocol_folder_is_an_empty_scope(
        self, manifest_tool, tmp_path
    ):
        payload = await manifest_tool(
            {
                "a": _manifest(
                    _requirement("rfc9999:1:a", FOUND), record=_local_source(tmp_path)
                )
            },
            {"mode": "staleness", "protocol": "bpg"},
        )
        assert payload["reports"] == []
        outcome = payload["outcome"]
        assert (outcome["status"], outcome["reason"]) == ("VACUOUS", "empty_scope")

    @pytest.mark.asyncio
    async def test_a_known_protocol_with_no_manifest_has_no_obligations(
        self, manifest_tool
    ):
        payload = await manifest_tool(
            {}, {"mode": "staleness", "protocol": "c"}, folders=("c",)
        )
        outcome = payload["outcome"]
        assert (outcome["status"], outcome["reason"]) == ("VACUOUS", "no_obligations")


# ---------------------------------------------------------------------------
# refresh
# ---------------------------------------------------------------------------


class TestRefresh:
    @pytest.mark.parametrize("spoiled", [True, False])
    @pytest.mark.asyncio
    async def test_a_manifest_it_cannot_read_is_named(self, manifest_tool, spoiled):
        readable = _manifest(_requirement("rfc9999:1:b", FOUND))
        payload = await manifest_tool(
            {
                "a": "requirements: [\n  unclosed\n" if spoiled else readable,
                "b": readable,
            },
            {"mode": "refresh", "rfc_source": "RFC9999"},
        )
        assert payload["current_manifest_ids"] == 1
        assert ("warnings" in payload) is spoiled
        warnings = payload.get("warnings", [])
        assert len(warnings) == spoiled
        for warning in warnings:
            assert warning.startswith(
                f"manifest left out, {_path('a')}: Failed to load: "
            )
            assert "\n" not in warning

    @pytest.mark.asyncio
    async def test_an_entry_it_leaves_out_is_named(self, manifest_tool):
        """In the words of every other reply that reads the manifests."""
        good = _requirement("rfc9999:1:b", FOUND)
        payload = await manifest_tool(
            {
                "a": _manifest(good, "  rfc9999:1:c: a text\n"),
                "b": _manifest(good, "  r:1: [x]\n", "  r:2: y\n"),
            },
            {"mode": "refresh", "rfc_source": "RFC9999"},
        )
        assert payload["current_manifest_ids"] == 1
        assert payload["warnings"] == [
            f"Requirement entry not read: {_path('a')}: rfc9999:1:c is not a mapping",
            f"Requirement entries not read: {_path('b')}: r:1, r:2 are not mappings",
        ]


# ---------------------------------------------------------------------------
# a manifest that may not be read
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("closed", ["folder", "file"])
@pytest.mark.parametrize("mode", ["validate", "staleness", "refresh"])
async def test_a_manifest_that_may_not_be_read_names_what_is_closed(
    manifest_tool, monkeypatch, tmp_path, mode, closed
):
    """The folder that may not be entered, never a path below it; else the file."""
    path = tmp_path / _path("a")
    await manifest_tool(
        {"a": _manifest(_requirement("rfc9999:1:a", FOUND))}, {"mode": "info"}
    )
    if closed == "folder":
        deny_entering(monkeypatch, path.parent)
    else:
        deny_reading(monkeypatch, path)

    payload = await manifest_tool({}, {"mode": mode, "rfc_source": "RFC9999"})

    shut = path.parent if closed == "folder" else path
    reason = f"{shut} cannot be read or entered. Change its permissions."
    found = {
        "validate": lambda: payload["results"][0]["warnings"],
        "staleness": lambda: payload["reports"][0]["info"],
        "refresh": lambda: payload["warnings"],
    }[mode]()
    assert [text.endswith(f"Failed to load: {reason}") for text in found] == [True]


# ---------------------------------------------------------------------------
# a folder that may not be read
# ---------------------------------------------------------------------------

EVERY_MODE = pytest.mark.parametrize(
    "mode", ["info", "validate", "staleness", "refresh"]
)
IN_DOUBT = pytest.mark.parametrize("mode", ["validate", "staleness"])


def _shut(folder) -> str:
    """What every mode says of a *folder* the system does not let it read."""
    return (
        f"Folder not searched for manifests: {folder} cannot be read or entered. "
        "Change its permissions."
    )


@pytest.fixture
def closed_folder(manifest_tool, monkeypatch, tmp_path):
    """Return a coroutine that calls the tool beside a folder it may not list.

    ``a`` and ``b`` each hold a manifest and ``c`` holds none. ``shut`` is the one
    folder closed, relative to the workspace.
    """

    async def run(shut: str, mode: str, **arguments) -> dict:
        record = _local_source(tmp_path)
        held = {
            name: _manifest(
                _requirement(f"rfc9999:1:{name}", FOUND), rfc="DOC", record=record
            )
            for name in "ab"
        }
        await manifest_tool(held, {"mode": "info"}, folders=("c",))
        deny_listing(monkeypatch, tmp_path / shut)
        return await manifest_tool(
            {}, {"mode": mode, "rfc_source": "RFC9999", **arguments}
        )

    return run


@pytest.fixture
def client_text(monkeypatch, tmp_path):
    """Return a coroutine that gives the formatted reply of the tool as text."""
    monkeypatch.setenv("IVY_LSP_RAW_JSON", "0")
    reset_config()

    async def run(**arguments) -> str:
        app = get_mcp_app(str(tmp_path))
        return extract_text(await app.call_tool("ivy_manifest", arguments))

    yield run
    reset_config()


class TestAFolderThatMayNotBeRead:
    @EVERY_MODE
    async def test_each_mode_names_it_and_reads_the_others(
        self, closed_folder, tmp_path, mode
    ):
        payload = await closed_folder("protocol-testing/a", mode)

        assert payload["warnings"] == [_shut(tmp_path / "protocol-testing" / "a")]
        read = {
            "info": lambda: [m["path"] for m in payload["manifests"]],
            "validate": lambda: [r["path"] for r in payload["results"]],
            "staleness": lambda: [r["path"] for r in payload["reports"]],
            "refresh": lambda: [_path("b")] * payload["current_manifest_ids"],
        }[mode]()
        assert read == [_path("b")]

    async def test_info_does_not_say_that_it_holds_no_manifest(self, closed_folder):
        payload = await closed_folder("protocol-testing/a", "info")
        assert payload["protocols_without_manifests"] == ["c"]

    @IN_DOUBT
    async def test_a_pass_of_the_others_lists_it_as_not_evaluated(
        self, closed_folder, mode
    ):
        outcome = (await closed_folder("protocol-testing/a", mode))["outcome"]
        assert outcome["status"] == "PASS"
        assert outcome["evidence"]["subjects"] == [_path("b")]
        assert outcome["evidence"]["unevaluated"] == ["protocol-testing/a"]

    @IN_DOUBT
    @pytest.mark.parametrize("shut", ["protocol-testing/a", "protocol-testing"])
    async def test_alone_it_is_an_environment_error(
        self, closed_folder, tmp_path, mode, shut
    ):
        """Neither "no manifest" nor "no such protocol": neither is known."""
        outcome = (await closed_folder(shut, mode, protocol="a"))["outcome"]
        assert (outcome["status"], outcome["reason"], outcome["detail"]) == (
            "ERROR",
            "environment_missing",
            _shut(tmp_path / shut),
        )

    @EVERY_MODE
    async def test_the_folder_of_every_protocol(self, closed_folder, tmp_path, mode):
        payload = await closed_folder("protocol-testing", mode)
        assert payload["warnings"] == [_shut(tmp_path / "protocol-testing")]

    @EVERY_MODE
    async def test_a_call_about_another_protocol_says_nothing_of_it(
        self, closed_folder, mode
    ):
        payload = await closed_folder("protocol-testing/a", mode, protocol="b")
        assert "warnings" not in payload

    async def test_info_about_another_protocol_does_not_say_so_either(
        self, closed_folder
    ):
        """No warning names the folder, and its protocol is still not listed."""
        payload = await closed_folder("protocol-testing/a", "info", protocol="b")
        assert payload["protocols_without_manifests"] == ["c"]

    async def test_info_about_one_protocol_lists_no_other_that_has_one(
        self, manifest_tool
    ):
        held = {name: _manifest(_requirement("rfc9999:1:a", FOUND)) for name in "ab"}
        payload = await manifest_tool(
            held, {"mode": "info", "protocol": "a"}, folders=("c",)
        )
        assert payload["protocols_without_manifests"] == ["c"]

    @EVERY_MODE
    @pytest.mark.parametrize("shut, asked", [("a", "ab"), ("ab", "a")])
    async def test_a_name_that_begins_another_is_not_that_protocol(
        self, manifest_tool, monkeypatch, tmp_path, mode, shut, asked
    ):
        for name in (shut, asked):
            (tmp_path / "protocol-testing" / name).mkdir(parents=True)
        deny_listing(monkeypatch, tmp_path / "protocol-testing" / shut)

        payload = await manifest_tool(
            {}, {"mode": mode, "protocol": asked, "rfc_source": "RFC9999"}
        )

        assert "warnings" not in payload

    @EVERY_MODE
    async def test_a_call_about_a_protocol_names_a_folder_inside_its_own(
        self, manifest_tool, monkeypatch, tmp_path, mode
    ):
        shut = tmp_path / "protocol-testing" / "a" / "deep"
        shut.mkdir(parents=True)
        deny_listing(monkeypatch, shut)

        payload = await manifest_tool(
            {}, {"mode": mode, "protocol": "a", "rfc_source": "RFC9999"}
        )

        assert payload["warnings"] == [_shut(shut)]

    @EVERY_MODE
    async def test_one_line_names_a_folder_that_closes_several(
        self, manifest_tool, monkeypatch, tmp_path, mode
    ):
        """Its subfolders are listed by name, and none of them can be reached."""
        shut = tmp_path / "protocol-testing" / "a"
        for name in ("one", "two"):
            (shut / name).mkdir(parents=True)
        deny_entering(monkeypatch, shut)

        payload = await manifest_tool({}, {"mode": mode, "rfc_source": "RFC9999"})

        assert payload["warnings"] == [_shut(shut)]

    @pytest.mark.parametrize("gone", [False, True])
    async def test_another_cause_is_told_in_the_systems_words(
        self, manifest_tool, monkeypatch, tmp_path, gone
    ):
        """A folder removed while the search ran holds nothing, so it is not told."""
        (tmp_path / "protocol-testing" / "a").mkdir(parents=True)
        folder = str(tmp_path / "protocol-testing" / "a")
        scandir = os.scandir

        def _broken(path="."):
            if str(path) == folder:
                raise OSError(errno.ENOENT if gone else errno.EIO, "Broken", folder)
            return scandir(path)

        monkeypatch.setattr(os, "scandir", _broken)
        payload = await manifest_tool({}, {"mode": "info"})

        told = f"Folder not searched for manifests: [Errno 5] Broken: '{folder}'"
        assert payload.get("warnings", []) == ([] if gone else [told])

    @EVERY_MODE
    async def test_a_client_reads_it(self, client_text, monkeypatch, tmp_path, mode):
        """In the formatted reply, beside a manifest that is not valid."""
        shut = tmp_path / "protocol-testing" / "a"
        shut.mkdir(parents=True)
        other = tmp_path / _path("b")
        other.parent.mkdir()
        other.write_text(
            _manifest(
                _requirement("rfc9999:1:b", FOUND, level=""),
                rfc="DOC",
                record=_local_source(tmp_path, RFC_TEXT),
            ),
            encoding="utf-8",
        )
        deny_listing(monkeypatch, shut)
        reply = await client_text(mode=mode, rfc_source=str(tmp_path / "source.txt"))
        said = reply.split(f"> **Warning**: {_shut(shut)}")
        assert len(said) == 2
        # Above the table: a long body is cut at its end.
        assert mode == "refresh" or said[1].startswith(r"\n\n| ")

    @pytest.mark.parametrize("closed", [True, False])
    async def test_validate_does_not_call_nothing_valid(
        self, client_text, monkeypatch, tmp_path, closed
    ):
        """The heading above no result, beside ERROR or VACUOUS."""
        folder = tmp_path / "protocol-testing" / "a"
        folder.mkdir(parents=True)
        if closed:
            deny_listing(monkeypatch, folder)
        reply = await client_text(mode="validate")
        assert "## Manifest Validation: Nothing checked" in reply

    async def test_a_repeat_after_it_is_opened_is_a_new_search(
        self, monkeypatch, tmp_path
    ):
        """A kept answer that named it closed must not stand once it is open."""
        shut = tmp_path / "protocol-testing" / "a"
        shut.mkdir(parents=True)
        ctx = McpServerState(root=str(tmp_path)).build_tool_context()
        try:
            with monkeypatch.context() as closed:
                deny_listing(closed, shut)
                before = workspace_stamp(ctx)
                assert workspace_stamp(ctx) == before is not None
            assert workspace_stamp(ctx) != before
        finally:
            ctx.tool_executor.shutdown(wait=False)


# ---------------------------------------------------------------------------
# info and refresh keep the floor
# ---------------------------------------------------------------------------


@pytest.fixture
def client_reply(monkeypatch, tmp_path):
    """Return a coroutine calling the registered ``ivy_manifest`` as a client reads it.

    The production path: the reply is formatted, and ``safe_tool`` adds the
    floor outcome only to the formatted reply, never to a raw JSON one. On
    stdio the client reads the reply header; with ``over_http=True`` the call
    is answered as on the delegated hop, whose dict the delegator reads. The
    context has no RFC service.
    """
    from ivy_lsp.mcp.tools.traceability_extraction import register_extraction_tools

    async def run(*, over_http: bool = False, **arguments) -> dict:
        path = tmp_path / _path("a")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            _manifest(_requirement("rfc9999:1:a", NOT_FOUND)), encoding="utf-8"
        )
        monkeypatch.setenv("IVY_LSP_RAW_JSON", "0")
        reset_config()
        mcp = CapturingMcp()
        register_extraction_tools(mcp, ToolContext(root=str(tmp_path)))
        if over_http:
            result = await mcp.tools["ivy_manifest"](mcp_ctx=http_ctx(), **arguments)
            return result.structuredContent
        return reply_header(await mcp.tools["ivy_manifest"](**arguments))

    yield run
    reset_config()


class TestTheOutcomeReachesTheClient:
    @pytest.mark.asyncio
    async def test_validates_outcome_is_kept_over_the_floor(self, client_reply):
        outcome = (await client_reply(mode="validate"))["outcome"]
        assert (outcome["status"], outcome["reason"]) == (
            "ERROR",
            "environment_missing",
        )


class TestInfoAndRefresh:
    @pytest.mark.asyncio
    async def test_info_reads_pass(self, client_reply):
        outcome = (await client_reply(mode="info"))["outcome"]
        assert (outcome["status"], outcome["reason"]) == ("PASS", None)
        assert outcome["evidence"]["kind"] == "none"

    @pytest.mark.asyncio
    async def test_info_matching_nothing_still_reads_pass(self, client_reply):
        assert (await client_reply(mode="info", protocol="bpg"))["outcome"][
            "status"
        ] == "PASS"
        data = await client_reply(over_http=True, mode="info", protocol="bpg")
        assert data["total_manifests"] == 0
        assert data["outcome"]["status"] == "PASS"

    @pytest.mark.asyncio
    async def test_refresh_without_a_source_is_the_callers_mistake(self, client_reply):
        outcome = (await client_reply(mode="refresh"))["outcome"]
        assert (outcome["status"], outcome["reason"]) == ("ERROR", "invalid_argument")
        assert "rfc_source" in outcome["detail"]


# ---------------------------------------------------------------------------
# a manifest that can be read and holds no mapping
# ---------------------------------------------------------------------------

NOT_A_MAPPING = "Manifest root is not a mapping"


@pytest.mark.parametrize(
    ("held", "said"),
    [
        ("- a list\n", NOT_A_MAPPING),
        ("a text\n", NOT_A_MAPPING),
        ("", NOT_A_MAPPING),
        (
            f"rfc: RFC9999\n{RECORD}requirements: [a]\n",
            "'requirements' field is not a mapping",
        ),
    ],
    ids=["list", "text", "empty", "requirements-list"],
)
class TestAManifestThatHoldsNoMapping:
    @pytest.mark.asyncio
    async def test_staleness_does_not_say_that_it_has_no_metadata(
        self, manifest_tool, held, said
    ):
        payload = await manifest_tool({"a": held}, {"mode": "staleness"})
        assert payload["reports"] == [
            {"path": _path("a"), "status": "unreadable", "info": [said]}
        ]
        outcome = payload["outcome"]
        assert (outcome["status"], outcome["reason"], outcome["detail"]) == (
            "ERROR",
            "environment_missing",
            said,
        )
        assert outcome["evidence"]["unevaluated"] == [_path("a")]

    @pytest.mark.asyncio
    async def test_refresh_names_it(self, manifest_tool, held, said):
        payload = await manifest_tool(
            {"a": held, "b": _manifest(_requirement("rfc9999:1:b", FOUND))},
            {"mode": "refresh", "rfc_source": "RFC9999"},
        )
        assert payload["current_manifest_ids"] == 1
        assert payload["warnings"] == [f"manifest left out, {_path('a')}: {said}"]
