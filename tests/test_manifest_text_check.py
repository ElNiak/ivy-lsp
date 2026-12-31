"""Tests for ``ivy_manifest(mode="validate")``'s check of each requirement's text.

A requirement's text is a copy of one passage of its RFC section: validate checks
that the text, whitespace collapsed and case kept, is in the section's text as
``ivy_rfc`` serves it for the manifest's ``rfc:`` document, and compares the
served text's content hash with the one the manifest records. A miss is a
warning, so the manifest is not valid; a check that cannot run is information.
``validate_manifest()`` stays structural and offline.

Hermetic: the synthetic RFC is served from a temporary local RFC directory, the
fetcher's one network call is patched to fail in every test, and each app's
workspace root is the test's own temporary directory.
"""

from __future__ import annotations

import hashlib
import json
from unittest.mock import patch

import pytest

from ivy_lsp.core.rfc.service import RFC_OFFLINE_REFUSAL
from ivy_lsp.infra.config import reset_config
from tests.helpers.fake_urlopen import URLOPEN
from tests.helpers.mcp_helpers import extract_text, get_mcp_app

# Section 2 is a bare heading; section 3's sentence crosses a page break.
RFC_TEXT = """\
Request for Comments: 9999

1.  Introduction

   The sender MUST send data promptly.
   The receiver SHOULD acknowledge
   every packet it receives.

2.  Terminology

3.  Routing

   It is common for a single AS to




Author                      Standards Track                     [Page 1]
\f
RFC 9999                         Test                       October 2026


   use several IGPs.

4.  Summary

   Next text.
"""
RFC_HASH = hashlib.sha256(RFC_TEXT.encode("utf-8")).hexdigest()
RECORD = f"""\
metadata:
  source: "https://www.rfc-editor.org/rfc/rfc9999.txt"
  content_hash: "{RFC_HASH}"
"""
FOUND = "The sender MUST send data promptly."
UNRECORDED = "Source unrecorded: no metadata records the source and content hash"


def _must_not_fetch(*_args, **_kwargs):
    pytest.fail("a network fetch was attempted")


def _requirement(rid: str, text: str, section: str) -> str:
    return (
        f"  {rid}:\n"
        f"    text: {json.dumps(text)}\n"
        f"    section: '{section}'\n"
        f"    level: MUST\n"
    )


def _manifest(*requirements: str, rfc: str = "RFC9999", record: str = RECORD) -> str:
    return f"rfc: {rfc}\n{record}requirements:\n" + "".join(requirements)


@pytest.fixture
def validate(monkeypatch, tmp_path):
    """Return a coroutine that writes one manifest and runs validate on it.

    The synthetic RFC sits in a local RFC directory the RFC service reads
    first, unless ``local=False``; RFC offline mode follows ``offline``.
    """

    async def run(manifest: str, *, offline: bool = False, local: bool = True) -> dict:
        rfc_dir = tmp_path / "rfcs"
        rfc_dir.mkdir(exist_ok=True)
        if local:
            (rfc_dir / "rfc9999.txt").write_text(RFC_TEXT, encoding="utf-8")
        protocol_dir = tmp_path / "protocol-testing" / "t"
        protocol_dir.mkdir(parents=True, exist_ok=True)
        (protocol_dir / "t_requirements.yaml").write_text(manifest, encoding="utf-8")
        monkeypatch.setenv("IVY_LSP_RFC_LOCAL_DIR", str(rfc_dir))
        monkeypatch.setenv("IVY_LSP_RFC_OFFLINE", "1" if offline else "0")
        reset_config()
        app = get_mcp_app(str(tmp_path))
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            result = await app.call_tool("ivy_manifest", {"mode": "validate"})
        network.assert_not_called()
        return json.loads(extract_text(result))

    yield run
    reset_config()


def _only(payload: dict) -> dict:
    (result,) = payload["results"]
    return result


class TestRequirementTextCheck:
    @pytest.mark.asyncio
    async def test_a_copied_text_is_valid_with_nothing_to_say(self, validate):
        payload = await validate(_manifest(_requirement("rfc9999:1:send", FOUND, "1")))
        result = _only(payload)
        assert result["warnings"] == []
        assert result["info"] == []
        assert result["valid"] is True
        assert payload["all_valid"] is True

    @pytest.mark.asyncio
    async def test_a_text_not_in_its_section_is_a_warning(self, validate):
        payload = await validate(
            _manifest(
                _requirement("rfc9999:1:send", "The sender MUST send data slowly.", "1")
            )
        )
        result = _only(payload)
        assert result["warnings"] == [
            "rfc9999:1:send: text not found in section 1 of RFC9999"
        ]
        assert result["valid"] is False
        assert payload["all_valid"] is False

    @pytest.mark.asyncio
    async def test_whitespace_differences_are_collapsed_on_both_sides(self, validate):
        # The manifest doubles a space; the RFC breaks the line after "acknowledge".
        text = "The receiver SHOULD  acknowledge every packet it receives."
        payload = await validate(_manifest(_requirement("rfc9999:1:ack", text, "1")))
        result = _only(payload)
        # An empty info list says the check ran: nothing was "Not checked".
        assert result["info"] == []
        assert result["warnings"] == []
        assert result["valid"] is True

    @pytest.mark.asyncio
    async def test_case_is_kept(self, validate):
        text = "the sender MUST send data promptly."
        payload = await validate(_manifest(_requirement("rfc9999:1:send", text, "1")))
        assert _only(payload)["warnings"] == [
            "rfc9999:1:send: text not found in section 1 of RFC9999"
        ]

    @pytest.mark.asyncio
    async def test_a_served_text_unlike_the_recorded_one_is_a_warning(self, validate):
        record = f'metadata:\n  content_hash: "{"0" * 64}"\n'
        payload = await validate(
            _manifest(_requirement("rfc9999:1:send", FOUND, "1"), record=record)
        )
        result = _only(payload)
        assert result["warnings"] == [
            f"RFC9999: served text's content hash {RFC_HASH[:12]}... differs from "
            f"the recorded {'0' * 12}..."
        ]
        assert result["valid"] is False

    @pytest.mark.asyncio
    async def test_no_record_is_information_and_the_texts_are_still_checked(
        self, validate
    ):
        payload = await validate(
            _manifest(
                _requirement("rfc9999:1:send", FOUND, "1"),
                _requirement("rfc9999:1:late", "The sender MAY wait.", "1"),
                record="",
            )
        )
        result = _only(payload)
        assert result["info"] == [UNRECORDED]
        assert result["warnings"] == [
            "rfc9999:1:late: text not found in section 1 of RFC9999"
        ]

    @pytest.mark.asyncio
    async def test_no_record_alone_leaves_the_manifest_valid(self, validate):
        payload = await validate(
            _manifest(_requirement("rfc9999:1:send", FOUND, "1"), record="")
        )
        result = _only(payload)
        assert result["info"] == [UNRECORDED]
        assert result["valid"] is True

    @pytest.mark.asyncio
    async def test_a_document_that_is_not_an_rfc_is_not_checked(self, validate):
        payload = await validate(
            _manifest(
                _requirement("minip:1:x", "Anything at all.", "1"),
                rfc="MINIP-1",
                record="",
            )
        )
        result = _only(payload)
        assert result["info"] == ["Not checked: not an RFC"]
        assert result["warnings"] == []
        assert result["valid"] is True

    @pytest.mark.asyncio
    async def test_rfc_offline_mode_with_nothing_served_is_not_checked(self, validate):
        payload = await validate(
            _manifest(_requirement("rfc9999:1:send", "Not in any text.", "1")),
            offline=True,
            local=False,
        )
        result = _only(payload)
        assert result["info"] == [f"Not checked: {RFC_OFFLINE_REFUSAL}"]
        assert result["warnings"] == []
        assert result["valid"] is True

    @pytest.mark.asyncio
    async def test_a_missing_section_and_an_empty_one_name_their_cause(self, validate):
        payload = await validate(
            _manifest(
                _requirement("rfc9999:7:x", FOUND, "7"),
                _requirement("rfc9999:2:y", FOUND, "2"),
            )
        )
        assert _only(payload)["warnings"] == [
            "rfc9999:7:x: section 7 is not in RFC9999",
            "rfc9999:2:y: section 2 of RFC9999 has no text",
        ]

    @pytest.mark.asyncio
    async def test_a_text_across_a_page_break_is_found_in_the_served_text(
        self, validate
    ):
        text = "It is common for a single AS to use several IGPs."
        payload = await validate(_manifest(_requirement("rfc9999:3:igp", text, "3")))
        result = _only(payload)
        assert result["info"] == []
        assert result["warnings"] == []
        assert result["valid"] is True

    @pytest.mark.asyncio
    async def test_the_section_field_names_the_section_not_the_id(self, validate):
        payload = await validate(_manifest(_requirement("rfc9999:4:send", FOUND, "1")))
        result = _only(payload)
        assert result["info"] == []
        assert result["warnings"] == []

    @pytest.mark.asyncio
    async def test_no_rfc_service_is_information(self):
        from ivy_lsp.core.rfc.manifest_texts import check_requirement_texts

        check = await check_requirement_texts(
            "RFC9999",
            {"rfc9999:1:send": {"text": FOUND, "section": "1"}},
            RFC_HASH,
            rfc_service=None,
        )
        assert check.warnings == []
        assert check.info == ["Not checked: RFC service not initialized."]


class TestTheStructuralCheckStaysOffline:
    def test_loading_a_manifest_never_reads_an_rfc(self, tmp_path):
        from ivy_lsp.core.semantic.rfc_annotations import (
            load_manifest_with_metadata,
            validate_manifest,
        )

        path = tmp_path / "t_requirements.yaml"
        path.write_text(
            _manifest(_requirement("rfc9999:1:x", "Not in any text.", "1")),
            encoding="utf-8",
        )
        with (
            patch(
                "ivy_lsp.core.rfc.service.RfcService.get_rfc",
                side_effect=AssertionError("get_rfc called"),
            ),
            patch(
                "ivy_lsp.core.rfc.service.RfcService.fetch_source",
                side_effect=AssertionError("fetch_source called"),
            ),
            patch(URLOPEN, side_effect=_must_not_fetch),
        ):
            result = load_manifest_with_metadata(str(path))
        assert result.warnings == []
        assert validate_manifest({"rfc": "RFC9999", "requirements": {}}) == []


class TestStalenessAsksOnlyAboutAnRfc:
    @pytest.mark.asyncio
    async def test_a_document_that_is_not_an_rfc_gets_no_rfc_editor_query(
        self, monkeypatch, tmp_path
    ):
        source = tmp_path / "minip1.txt"
        source.write_text("MINIP-1\n", encoding="utf-8")
        digest = hashlib.sha256(b"MINIP-1\n").hexdigest()
        protocol_dir = tmp_path / "protocol-testing" / "minip"
        protocol_dir.mkdir(parents=True)
        (protocol_dir / "minip1_requirements.yaml").write_text(
            "rfc: MINIP-1\n"
            "metadata:\n"
            f'  source: "{source}"\n'
            f'  content_hash: "{digest}"\n'
            "requirements:\n" + _requirement("minip:1:x", "Anything.", "1"),
            encoding="utf-8",
        )
        monkeypatch.setenv("IVY_LSP_RFC_OFFLINE", "0")
        reset_config()
        app = get_mcp_app(str(tmp_path))
        try:
            with patch(URLOPEN, side_effect=_must_not_fetch) as network:
                result = await app.call_tool(
                    "ivy_manifest", {"mode": "staleness", "check_online": True}
                )
            network.assert_not_called()
        finally:
            reset_config()
        (report,) = json.loads(extract_text(result))["reports"]
        assert report["content_hash_match"] is True
        assert report["is_stale"] is False
        assert report["info"] == ["Content hash matches source document."]


class TestRfcNumber:
    @pytest.mark.parametrize(
        ("name", "number"),
        [
            ("RFC4271", "4271"),
            ("rfc9000", "9000"),
            ("9000", "9000"),
            (" RFC9000 ", "9000"),
            ("MINIP-1", None),
            ("draft-ietf-quic-transport-34", None),
            ("RFC9000bis", None),
            ("", None),
        ],
    )
    def test_names_an_rfc_only_when_the_whole_name_is_one(self, name, number):
        from ivy_lsp.core.rfc.fetcher import rfc_number

        assert rfc_number(name) == number
