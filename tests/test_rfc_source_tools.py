"""Tests for the tool paths that take an RFC source, in and out of RFC offline mode.

``ivy_extract_requirements``, ``ivy_manifest(mode="refresh")`` and
``ivy_manifest(mode="staleness")`` reach an RFC through the RFC service, so
RFC offline mode covers them as it covers ``ivy_rfc``. Hermetic: the
fetcher's one network call is patched in every test, and each app's
workspace root is the test's own temporary directory.
"""

from __future__ import annotations

import hashlib
import json
from unittest.mock import patch

import pytest

from ivy_lsp.core.rfc.service import RFC_OFFLINE_REFUSAL
from ivy_lsp.infra.config import reset_config
from tests.helpers.fake_urlopen import URLOPEN, respond_with
from tests.helpers.mcp_helpers import extract_text, get_mcp_app

RFC_URL = "https://www.rfc-editor.org/rfc/rfc9000.txt"

RFC_TEXT = """\
Request for Comments: 9000

1.  Introduction

   The sender MUST send data promptly.
   The receiver SHOULD acknowledge it.
"""
RFC_HASH = hashlib.sha256(RFC_TEXT.encode("utf-8")).hexdigest()

MANIFEST = f"""\
rfc: RFC9000
metadata:
  generated_at: "2026-03-17T12:00:00Z"
  generator_version: "ivy-lsp"
  source: "{RFC_URL}"
  content_hash: "{RFC_HASH}"
requirements:
  rfc9000:1:
    text: "The sender MUST send data promptly."
    section: "1"
    level: MUST
    layer: frame
    testable: true
"""

HASH_LINE = f"Could not verify content hash: {RFC_OFFLINE_REFUSAL}"
EDITOR_LINE = f"Could not check RFC editor metadata: {RFC_OFFLINE_REFUSAL}"


def _must_not_fetch(*_args, **_kwargs):
    pytest.fail("a network fetch was attempted")


@pytest.fixture
def app_with_mode(monkeypatch, tmp_path):
    """Return a builder of MCP apps over *tmp_path*, RFC offline mode on or off.

    Each app builds its own RFC service, with an empty memory tier, over the
    one disk cache under the workspace root.
    """

    def build(offline: bool):
        monkeypatch.setenv("IVY_LSP_RFC_OFFLINE", "1" if offline else "0")
        reset_config()
        return get_mcp_app(str(tmp_path))

    return build


async def _call(app, tool: str, **arguments) -> dict:
    """Call *tool* through the app and return its payload."""
    return json.loads(extract_text(await app.call_tool(tool, arguments)))


def _assert_refused(payload: dict, tool: str) -> None:
    assert payload["success"] is False
    assert payload["message"] == RFC_OFFLINE_REFUSAL
    assert payload["outcome"]["tool"] == tool
    assert payload["outcome"]["status"] == "ERROR"
    assert payload["outcome"]["reason"] == "environment_missing"


def _age_cached_texts(root) -> None:
    """Move every cached text's fetch time two hours back, in the cache's own files."""
    for meta_path in (root / ".ivy-cache" / "rfc").glob("*/meta.json"):
        meta = json.loads(meta_path.read_text())
        meta["fetch_time"] -= 7200
        meta_path.write_text(json.dumps(meta))


class TestExtractRequirementsFromASource:
    @pytest.mark.asyncio
    async def test_offline_miss_is_the_typed_refusal(self, app_with_mode):
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            payload = await _call(
                app_with_mode(offline=True),
                "ivy_extract_requirements",
                rfc_source="9000",
            )
        network.assert_not_called()
        _assert_refused(payload, "ivy_extract_requirements")
        assert "requirements" not in payload

    @pytest.mark.asyncio
    async def test_offline_serves_an_aged_cached_text(self, app_with_mode, tmp_path):
        with patch(URLOPEN, side_effect=respond_with(RFC_TEXT)):
            online = await _call(
                app_with_mode(offline=False),
                "ivy_extract_requirements",
                rfc_source="9000",
            )
        _age_cached_texts(tmp_path)
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            offline = await _call(
                app_with_mode(offline=True),
                "ivy_extract_requirements",
                rfc_source="9000",
            )
        network.assert_not_called()
        assert online["total"] >= 1
        assert offline["requirements"] == online["requirements"]

    @pytest.mark.asyncio
    async def test_online_second_server_reads_the_disk_cache(self, app_with_mode):
        with patch(URLOPEN, side_effect=respond_with(RFC_TEXT)) as network:
            for _ in range(2):
                await _call(
                    app_with_mode(offline=False),
                    "ivy_extract_requirements",
                    rfc_source="9000",
                )
        assert network.call_count == 1

    @pytest.mark.asyncio
    async def test_local_path_is_read_with_the_mode_on(self, app_with_mode, tmp_path):
        local = tmp_path / "rfc9000.txt"
        local.write_text(RFC_TEXT)
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            payload = await _call(
                app_with_mode(offline=True),
                "ivy_extract_requirements",
                rfc_source=str(local),
            )
        network.assert_not_called()
        assert payload["total"] >= 1

    @pytest.mark.asyncio
    async def test_manifest_metadata_names_the_source_fetched_or_cached(
        self, app_with_mode
    ):
        payloads = []
        with patch(URLOPEN, side_effect=respond_with(RFC_TEXT)):
            for _ in range(2):
                payloads.append(
                    await _call(
                        app_with_mode(offline=False),
                        "ivy_extract_requirements",
                        mode="manifest",
                        rfc_name="RFC9000",
                        rfc_source="9000",
                    )
                )
        for payload in payloads:
            assert payload["metadata"]["source"] == RFC_URL
            assert payload["metadata"]["content_hash"] == RFC_HASH


class TestManifestRefresh:
    @pytest.mark.asyncio
    async def test_offline_miss_is_the_typed_refusal(self, app_with_mode):
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            payload = await _call(
                app_with_mode(offline=True),
                "ivy_manifest",
                mode="refresh",
                rfc_source="9000",
            )
        network.assert_not_called()
        _assert_refused(payload, "ivy_manifest")
        assert "new_requirements_found" not in payload

    @pytest.mark.asyncio
    async def test_offline_serves_an_aged_cached_text(self, app_with_mode, tmp_path):
        with patch(URLOPEN, side_effect=respond_with(RFC_TEXT)):
            await _call(
                app_with_mode(offline=False),
                "ivy_manifest",
                mode="refresh",
                rfc_source="9000",
            )
        _age_cached_texts(tmp_path)
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            payload = await _call(
                app_with_mode(offline=True),
                "ivy_manifest",
                mode="refresh",
                rfc_source="9000",
            )
        network.assert_not_called()
        assert payload["new_requirements_found"] >= 1
        assert payload["source_hash"] == RFC_HASH

    @pytest.mark.asyncio
    async def test_local_path_is_read_with_the_mode_on(self, app_with_mode, tmp_path):
        local = tmp_path / "rfc9000.txt"
        local.write_text(RFC_TEXT)
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            payload = await _call(
                app_with_mode(offline=True),
                "ivy_manifest",
                mode="refresh",
                rfc_source=str(local),
            )
        network.assert_not_called()
        assert payload["new_requirements_found"] >= 1


class TestManifestStaleness:
    @pytest.fixture(autouse=True)
    def _manifest(self, tmp_path):
        protocol_dir = tmp_path / "protocol-testing" / "quic"
        protocol_dir.mkdir(parents=True)
        (protocol_dir / "quic_requirements.yaml").write_text(MANIFEST)

    @pytest.mark.asyncio
    async def test_offline_report_says_neither_check_ran(self, app_with_mode):
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            payload = await _call(
                app_with_mode(offline=True),
                "ivy_manifest",
                mode="staleness",
                check_online=True,
            )
        network.assert_not_called()
        (report,) = payload["reports"]
        assert report["info"] == [HASH_LINE, EDITOR_LINE]
        assert report["content_hash_match"] is None
        assert report["is_stale"] is False
        assert report["reasons"] == []

    @pytest.mark.asyncio
    async def test_offline_report_omits_the_editor_line_when_not_asked(
        self, app_with_mode
    ):
        with patch(URLOPEN, side_effect=_must_not_fetch) as network:
            payload = await _call(
                app_with_mode(offline=True), "ivy_manifest", mode="staleness"
            )
        network.assert_not_called()
        (report,) = payload["reports"]
        assert report["info"] == [HASH_LINE]

    @pytest.mark.asyncio
    async def test_online_report_compares_a_fresh_fetch(self, app_with_mode):
        with patch(URLOPEN, side_effect=respond_with(RFC_TEXT)):
            same = await _call(
                app_with_mode(offline=False), "ivy_manifest", mode="staleness"
            )
        with patch(
            URLOPEN, side_effect=respond_with(RFC_TEXT + "\nA later erratum.\n")
        ):
            changed = await _call(
                app_with_mode(offline=False), "ivy_manifest", mode="staleness"
            )
        assert same["reports"][0]["content_hash_match"] is True
        assert same["reports"][0]["is_stale"] is False
        assert changed["reports"][0]["content_hash_match"] is False
        assert changed["reports"][0]["is_stale"] is True
