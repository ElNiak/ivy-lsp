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
from http.client import InvalidURL
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import pytest

from ivy_lsp.core.rfc.service import RFC_OFFLINE_REFUSAL
from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.progress import progress
from tests.helpers.access_denied import deny_reading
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


class TestASourceThatIsNotHad:
    """A failed ``rfc_source`` is typed by who can put it right."""

    TOOLS = pytest.mark.parametrize(
        "tool, mode",
        [("ivy_extract_requirements", "structured"), ("ivy_manifest", "refresh")],
    )

    @staticmethod
    def _outcome(payload: dict) -> tuple[str, str]:
        assert payload["success"] is False
        assert payload["outcome"]["detail"].startswith(payload["message"])
        return payload["outcome"]["status"], payload["outcome"]["reason"]

    @TOOLS
    @pytest.mark.parametrize(
        "failure",
        [
            URLError("no route to host"),
            TimeoutError("timed out"),
            HTTPError(RFC_URL, 503, "Service Unavailable", None, None),
        ],
        ids=["no-network", "no-answer", "a-server-error"],
    )
    async def test_a_failed_fetch_is_a_lack_of_the_environment(
        self, app_with_mode, tool, mode, failure
    ):
        with patch(URLOPEN, side_effect=failure):
            payload = await _call(
                app_with_mode(offline=False), tool, mode=mode, rfc_source="9000"
            )
        assert self._outcome(payload) == ("ERROR", "environment_missing")
        assert str(failure) in payload["message"]

    @TOOLS
    @pytest.mark.parametrize("shape", ["a folder", "a file of no text"])
    async def test_a_path_no_text_can_be_read_from_is_the_callers(
        self, app_with_mode, tmp_path, tool, mode, shape
    ):
        source = tmp_path / "rfcs"
        if shape == "a folder":
            source.mkdir()
        else:
            source.write_bytes(b"\x89PNG\xff\xfe")
        payload = await _call(
            app_with_mode(offline=False), tool, mode=mode, rfc_source=str(source)
        )
        assert self._outcome(payload) == ("ERROR", "invalid_argument")
        assert "'rfc_source' takes" in payload["outcome"]["detail"]

    @TOOLS
    async def test_an_address_no_request_can_be_made_of_is_the_callers(
        self, app_with_mode, tool, mode
    ):
        malformed = InvalidURL("URL can't contain control characters. '/an rfc.txt'")
        with patch(URLOPEN, side_effect=malformed):
            payload = await _call(
                app_with_mode(offline=False),
                tool,
                mode=mode,
                rfc_source="http://example.org/an rfc.txt",
            )
        assert self._outcome(payload) == ("ERROR", "invalid_argument")
        assert str(malformed) in payload["message"]

    @TOOLS
    @pytest.mark.parametrize("kind", ["a file", "an address"])
    async def test_a_source_over_the_size_limit_is_the_callers(
        self, app_with_mode, tmp_path, tool, mode, kind
    ):
        text = "A speaker MUST answer.\n" * 100_000
        source = tmp_path / "long.txt"
        source.write_text(text)
        with patch(URLOPEN, side_effect=respond_with(text)):
            payload = await _call(
                app_with_mode(offline=False),
                tool,
                mode=mode,
                rfc_source=str(source) if kind == "a file" else RFC_URL,
            )
        assert self._outcome(payload) == ("ERROR", "invalid_argument")
        assert "exceeds 2097152 bytes limit" in payload["message"]

    @TOOLS
    async def test_a_file_that_may_not_be_read_is_a_lack_of_the_environment(
        self, app_with_mode, tmp_path, monkeypatch, tool, mode
    ):
        source = tmp_path / "rfc.txt"
        source.write_text(RFC_TEXT)
        app = app_with_mode(offline=False)
        deny_reading(monkeypatch, source)
        payload = await _call(app, tool, mode=mode, rfc_source=str(source))
        assert self._outcome(payload) == ("ERROR", "environment_missing")
        assert "Permission denied" in payload["message"]

    @TOOLS
    async def test_a_fault_of_the_server_is_no_lack_of_the_environment(
        self, app_with_mode, tool, mode
    ):
        app = app_with_mode(offline=False)
        with patch(
            "ivy_lsp.core.rfc.service.RfcService.fetch_source",
            side_effect=RuntimeError("a fault of the server"),
        ):
            payload = await _call(app, tool, mode=mode, rfc_source="9000")
        # Untyped, so the reply's header gives it the general floor.
        assert payload["success"] is False
        assert "outcome" not in payload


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
    async def test_a_repeat_inside_the_window_is_answered_from_the_first_fetch(
        self, app_with_mode
    ):
        """A repeat online call does not fetch again.

        Inside progress_retention the same call is answered from the first
        run's record, so an RFC changed upstream in that window is not seen.
        """
        app = app_with_mode(offline=False)
        with patch(URLOPEN, side_effect=respond_with(RFC_TEXT)) as fetch:
            first = await _call(app, "ivy_manifest", mode="staleness")
            fetched = fetch.call_count
            second = await _call(app, "ivy_manifest", mode="staleness")

        assert fetched >= 1
        assert fetch.call_count == fetched
        assert "recovered_from" not in first
        assert second["recovered_from"].startswith("ivy_manifest-")
        assert second["reports"] == first["reports"]

    @pytest.mark.asyncio
    async def test_online_report_compares_a_fresh_fetch(self, app_with_mode):
        with patch(URLOPEN, side_effect=respond_with(RFC_TEXT)):
            same = await _call(
                app_with_mode(offline=False), "ivy_manifest", mode="staleness"
            )
        # Past progress_retention: inside it the same call is answered from the
        # first run's record, whatever the network now says: a fetch dates no
        # kept answer.
        progress.clear()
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
