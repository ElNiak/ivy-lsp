"""Tests for RFC-analyzer-routed manifest generation.

Covers the routing of ``ivy_extract_requirements``, in its two modes, through
``RfcAnalyzer`` for stable, per-section requirement identity (replacing the
global positional counter and the period-blind ``_RFC_REQ_PATTERN`` regex), plus the
abbreviation-hardening fix to the analyzer's sentence splitting.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ivy_lsp.core.rfc.analyzer import RfcAnalyzer
from ivy_lsp.core.rfc.parser import RfcSection
from tests.helpers.mcp_helpers import extract_text, get_mcp_app

# RFC-shaped text with two real section headers, matching the parser's
# "N.  Title" + blank-line-before signal, so RfcAnalyzer sees real sections.
RFC4271_EXCERPT = """\
4.2.  OPEN Message Format

   The first message sent by each side after the transport connection
   is completed MUST be an OPEN message.

6.2.  Received OPEN Message Error Handling

   If the Hold Time field is unacceptable (negative, or greater than
   65535), then the local system MUST send a NOTIFICATION message
   with the Error Code OPEN Message Error.

   If the version number in the OPEN message is not supported, then
   the local system MUST send a NOTIFICATION message with Error Code
   OPEN Message Error and Error Subcode Unsupported Version Number.
"""


async def _extracted(root: Path, rfc_name: str, rfc_text: str) -> dict:
    """The structured reply: the requirements of *rfc_text*, one by one."""
    result = await get_mcp_app(workspace_root=str(root)).call_tool(
        "ivy_extract_requirements",
        {"mode": "structured", "rfc_name": rfc_name, "rfc_text": rfc_text},
    )
    return json.loads(extract_text(result))


async def _manifest(root: Path, rfc_name: str, rfc_text: str, protocol: str) -> dict:
    """The manifest reply: the requirements of *rfc_text* as a manifest's YAML."""
    result = await get_mcp_app(workspace_root=str(root)).call_tool(
        "ivy_extract_requirements",
        {
            "mode": "manifest",
            "rfc_name": rfc_name,
            "rfc_text": rfc_text,
            "protocol": protocol,
        },
    )
    return json.loads(extract_text(result))


class TestManifestSectionIdentity:
    """Property 1 & 2 from the task brief: real per-section IDs."""

    @pytest.mark.asyncio
    async def test_id_begins_with_real_section_not_global_ordinal(self, tmp_path):
        result = await _manifest(tmp_path, "RFC4271", RFC4271_EXCERPT, "bgp")
        yaml_text = result["yaml"]
        assert "rfc4271:6.2" in yaml_text
        # There is exactly one requirement in section 4.2 and two in 6.2, so a
        # global ordinal counter (the old, broken behaviour) would have
        # numbered the two 6.2 requirements "2" and "3" -- i.e. produced a tag
        # "rfc4271:3" with no section relationship at all.
        assert "rfc4271:3:" not in yaml_text

    @pytest.mark.asyncio
    async def test_two_requirements_same_section_share_prefix_and_field(self, tmp_path):
        result = await _manifest(tmp_path, "RFC4271", RFC4271_EXCERPT, "bgp")
        yaml_text = result["yaml"]
        # First requirement in 6.2 keeps the bare section id (curated
        # convention: rfc4271:6.2, rfc4271:6.2.2 both carry section: '6.2').
        assert "  rfc4271:6.2:" in yaml_text
        assert "  rfc4271:6.2.2:" in yaml_text
        # Both requirements from section 6.2 must record the TRUE section.
        assert yaml_text.count("section: '6.2'") == 2

    @pytest.mark.asyncio
    async def test_structured_mode_carries_id_and_section(self, tmp_path):
        result = await _extracted(tmp_path, "RFC4271", RFC4271_EXCERPT)
        reqs = result["requirements"]
        assert len(reqs) == 3
        sixdottwo = [r for r in reqs if r["section"] == "6.2"]
        assert len(sixdottwo) == 2
        ids = {r["id"] for r in sixdottwo}
        assert ids == {"rfc4271:6.2", "rfc4271:6.2.2"}
        for r in sixdottwo:
            assert r["section"] == "6.2"
            assert r["keyword"] == "MUST"


NOT_RECOMMENDED_TEXT = "It is NOT RECOMMENDED that a peer reuse the key."


class TestNotRecommendedLevel:
    """The extractor writes ``NOT RECOMMENDED`` at level SHOULD NOT, never SHOULD.

    RFC 2119 section 4: NOT RECOMMENDED is SHOULD NOT's synonym.
    """

    @pytest.mark.asyncio
    async def test_structured_mode_reads_should_not(self, tmp_path):
        result = await _extracted(tmp_path, "RFC9999", NOT_RECOMMENDED_TEXT)
        (req,) = result["requirements"]
        assert (req["keyword"], req["level"]) == ("NOT RECOMMENDED", "SHOULD NOT")
        assert result["by_level"] == {"SHOULD NOT": 1}

    @pytest.mark.asyncio
    async def test_the_generated_manifest_writes_should_not(self, tmp_path):
        result = await _manifest(tmp_path, "RFC9999", NOT_RECOMMENDED_TEXT, "x")
        assert "    level: SHOULD NOT\n" in result["yaml"]


class TestSplitSentencesAbbreviations:
    """Property 3 from the task brief.

    No split inside Section N.N / 0.5-RTT, plus the abbreviation hazard
    the task calls out explicitly.

    The analyzer keeps only sentences that hold an RFC 2119 keyword, so every
    sentence below holds one: a wrong split shows as a statement cut short at
    the abbreviation, or as a statement too few or too many.
    """

    @staticmethod
    def _statements(text: str) -> list[str]:
        section = RfcSection(number="1", title="Test", start_line=0, text=text)
        found = RfcAnalyzer().extract_normative_statements(section, "rfc9000")
        return [s.text for s in found]

    def test_section_reference_not_split(self):
        text = (
            "This behavior MUST follow Section 4.7 of the base "
            "specification. A second sentence SHOULD follow."
        )
        parts = self._statements(text)
        assert len(parts) == 2
        assert "Section 4.7 of the base specification" in parts[0]

    def test_decimal_rtt_value_not_split(self):
        text = (
            "A server MAY accept 0.5-RTT data before completing the "
            "handshake. Doing so MAY carry replay risk."
        )
        parts = self._statements(text)
        assert len(parts) == 2
        assert "0.5-RTT data before completing the handshake" in parts[0]

    def test_abbreviation_not_split_before_capitalized_word(self):
        text = "Some fields are OPTIONAL, i.e. Early Data is not required."
        parts = self._statements(text)
        assert len(parts) == 1
        assert "Early Data" in parts[0]

    def test_eg_abbreviation_not_split_before_capitalized_word(self):
        text = "Some errors MAY be recoverable, e.g. Connection Migration failures."
        parts = self._statements(text)
        assert len(parts) == 1
        assert "Connection Migration" in parts[0]

    def test_etc_abbreviation_not_split_before_capitalized_word(self):
        text = (
            "Many fields MUST exist, headers, trailers, etc. Padding is one such field."
        )
        parts = self._statements(text)
        assert len(parts) == 1
        assert "Padding" in parts[0]

    def test_real_sentence_boundary_still_splits(self):
        text = "The sender MUST validate the token. The receiver MUST reject it."
        parts = self._statements(text)
        assert len(parts) == 2


class TestSuggestedPathNeverCollidesWithCurated:
    """Hard constraint: the generator must never point at a curated manifest."""

    @pytest.mark.asyncio
    async def test_suggested_path_is_not_the_curated_filename(self, tmp_path):
        result = await _manifest(tmp_path, "RFC4271", RFC4271_EXCERPT, "bgp")
        curated_path = "protocol-testing/bgp/rfc4271_requirements.yaml"
        assert result["suggested_path"] != curated_path
        assert result["suggested_path"].startswith("protocol-testing/bgp/")

    @pytest.mark.asyncio
    async def test_suggested_path_is_not_the_quic_curated_filename(self, tmp_path):
        result = await _manifest(
            tmp_path, "RFC9000", "9.  Test\n\n   The sender MUST do X.\n", "quic"
        )
        curated_path = "protocol-testing/quic/rfc9000_requirements.yaml"
        assert result["suggested_path"] != curated_path
        assert result["suggested_path"].startswith("protocol-testing/quic/")
