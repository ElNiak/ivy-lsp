"""Regression test for the silent-empty MCP payload bug.

Observed in session 5611907a-131f-422f-a908-e07a141fc452 (2026-05-04),
debug-log lines 3879, 3889, 4130, 4230. Diagnostic memo at
.claude/plans/brainstorm-analyse-deeply-effervescent-lightning.md §4.

Every read-only MCP tool must return either a non-empty dict on success or an
explicit error envelope (success=False, message=...) on failure. None and {}
are forbidden return values.

The conftest sets IVY_LSP_RAW_JSON=1 (autouse `_raw_json_for_legacy_tests`),
so safe_tool's `_format_result` returns the handler dict unchanged and FastMCP
serializes it to a TextContent block — there is no CallToolResult.structuredContent
in this test setup. We therefore parse the JSON text payload via the existing
`extract_text` helper, matching the pattern used by every other MCP test
(test_mcp_traceability.py, test_mcp_lint_diagnostics.py, test_mcp_visualization.py).
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from tests.helpers.mcp_helpers import extract_text, get_mcp_app  # noqa: E402
from tests.helpers.reply import reply_header, reply_text

READ_ONLY_TOOLS_AND_ARGS = [
    ("ivy_workspace", {"action": "get"}),
    ("ivy_workspace", {"action": "list"}),
    ("ivy_status", {"mode": "health"}),
    ("ivy_status", {"mode": "capabilities"}),
    ("ivy_coverage", {"mode": "stats"}),
    ("ivy_manifest", {}),
    ("ivy_search", {"q": "x"}),
]


@pytest.mark.parametrize("tool_name,kwargs", READ_ONLY_TOOLS_AND_ARGS)
async def test_tool_returns_non_empty_payload_or_explicit_error(
    tmp_path: Path,
    tool_name: str,
    kwargs: dict[str, str],
) -> None:
    """Pin the honest-payload contract on every read-only MCP tool.

    Every read-only tool must return either a non-empty success payload or
    an explicit error envelope. None and {} are forbidden.
    """
    mcp = get_mcp_app(workspace_root=str(tmp_path))
    result = await mcp.call_tool(tool_name, kwargs)

    assert (
        result is not None
    ), f"{tool_name}({kwargs}) returned None — silent data loss."

    text = extract_text(result)
    assert text and text.strip() not in ("", "{}", "null"), (
        f"{tool_name}({kwargs}) returned an empty/null text payload "
        f"(extract_text -> {text!r})."
    )

    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError) as exc:
        pytest.fail(
            f"{tool_name}({kwargs}) returned non-JSON payload: {text!r} ({exc})"
        )

    assert isinstance(parsed, dict), (
        f"{tool_name}({kwargs}) returned a non-dict JSON payload: "
        f"{type(parsed).__name__} = {parsed!r}"
    )
    assert parsed != {}, (
        f"{tool_name}({kwargs}) returned an empty dict — the silent-empty "
        "payload bug. Either the handler returned None/{} or the wrapper "
        "discarded the payload."
    )

    if parsed.get("success") is False:
        assert "message" in parsed, (
            f"{tool_name}({kwargs}) returned success=False without a message: "
            f"{parsed!r}"
        )
    else:
        informative_keys = set(parsed) - {"success", "_context"}
        assert informative_keys, (
            f"{tool_name}({kwargs}) returned success=True with no informative "
            f"keys (only {sorted(set(parsed))!r})."
        )


@pytest.mark.parametrize("tool_name,kwargs", READ_ONLY_TOOLS_AND_ARGS)
async def test_the_reply_survives_the_production_format_path(
    tmp_path: Path,
    tool_name: str,
    kwargs: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Production-path counterpart to the test above.

    The session-5611907a debug log showed empty {} payloads to PostToolUse
    hooks. In the production code path (IVY_LSP_RAW_JSON unset), ``safe_tool``
    calls ``_format_result``, which converts the handler's dict into markdown
    opening with its reply header. On stdio the reply carries that text alone,
    and the hooks read its header; on the delegated HTTP hop it also carries
    the raw dict as ``structuredContent``, which the delegator re-renders. This
    test asserts that neither is empty.

    A failure of this test (combined with the other test passing) localises
    the bug to ``_format_result`` / ``format_reply``. A pass would push the
    investigation downstream to FastMCP, the MCP transport, or the PostToolUse
    hook.
    """
    monkeypatch.delenv("IVY_LSP_RAW_JSON", raising=False)
    mcp = get_mcp_app(workspace_root=str(tmp_path))
    result = await mcp.call_tool(tool_name, kwargs)

    assert (
        result is not None
    ), f"{tool_name}({kwargs}) returned None from production path."

    header = reply_header(result)
    assert header["outcome"]["status"], (
        f"{tool_name}({kwargs}) production path: the reply header states no "
        f"outcome: {extract_text(result)!r}"
    )
    if header.get("success") is False:
        assert "message" in header, (
            f"{tool_name}({kwargs}) production path: success=False without "
            f"a message line: {extract_text(result)!r}"
        )
    body = reply_text(result).split("\n\n", 1)[-1]
    assert body.strip(), (
        f"{tool_name}({kwargs}) production path: the reply has a header and " "no body."
    )

    with patch(
        "ivy_lsp.mcp.tools.full_output.arrived_from_another_process",
        return_value=True,
    ):
        over_http = await mcp.call_tool(tool_name, kwargs)
    structured = over_http.structuredContent
    assert structured, (
        f"{tool_name}({kwargs}) production path: structuredContent is empty "
        "dict. Bug is in _format_result or format_tool_result discarding the "
        "handler payload."
    )

    if structured.get("success") is False:
        assert "message" in structured, (
            f"{tool_name}({kwargs}) production path: success=False without "
            f"message: {structured!r}"
        )
    else:
        informative_keys = set(structured) - {"success", "_context"}
        assert informative_keys, (
            f"{tool_name}({kwargs}) production path: success=True with no "
            f"informative keys (only {sorted(set(structured))!r})."
        )
