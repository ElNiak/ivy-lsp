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

import hashlib
import json
from unittest.mock import patch

import pytest

from ivy_lsp.core.rfc.service import RFC_OFFLINE_REFUSAL
from ivy_lsp.infra.config import reset_config
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import create_mcp_app
from tests.helpers.fake_urlopen import URLOPEN, respond_with
from tests.helpers.mcp_helpers import extract_text, get_mcp_app
from tests.helpers.reply import http_ctx, reply_header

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
    return f"  {rid}:\n    text: {json.dumps(text)}\n    section: '1'\n    level: {level}\n"


def _manifest(*requirements: str, rfc: str = "RFC9999", record: str = RECORD) -> str:
    return f"rfc: {rfc}\n{record}requirements:\n" + "".join(requirements)


def _path(protocol: str) -> str:
    return f"protocol-testing/{protocol}/{protocol}_requirements.yaml"


@pytest.fixture
def manifest_tool(monkeypatch, tmp_path):
    """Return a coroutine that writes manifests and calls ``ivy_manifest`` once.

    ``manifests`` maps a protocol folder to its manifest's text; ``folders``
    adds protocol folders with no manifest. ``network`` is the patched
    ``urlopen``'s side effect; with none, any fetch fails the test.
    """

    async def run(
        manifests: dict[str, str],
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
            path.write_text(text, encoding="utf-8")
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
# info and refresh keep the floor
# ---------------------------------------------------------------------------


class _FakeMcp:
    """Captures the handlers ``register_extraction_tools`` registers."""

    def __init__(self) -> None:
        self.tools: dict = {}

    def tool(self, *args, **kwargs):
        def _decorator(fn):
            self.tools[fn.__name__] = fn
            return fn

        return _decorator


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
        mcp = _FakeMcp()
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


class TestInfoAndRefreshKeepTheFloor:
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
    async def test_refresh_without_a_source_keeps_its_internal_error(
        self, client_reply
    ):
        outcome = (await client_reply(mode="refresh"))["outcome"]
        assert (outcome["status"], outcome["reason"]) == ("ERROR", "internal_error")
