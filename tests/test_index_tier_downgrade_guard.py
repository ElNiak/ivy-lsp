"""A fast rebuild must not silently replace a full-parse index.

``default_parse_tier`` records build *policy*, not capability: a ``--fast``
build writes ``lexer`` even where the parser was available. Because
``write_index_artifacts`` replaces ``manifest.json`` unconditionally, a fast
rebuild used to overwrite a healthy ``ast`` index with a strictly worse one and
say nothing -- and since ``build_mcp_model`` requires ``ast`` for the cached
graph, the whole workspace then fell back to the full rebuild that the 600s
timeout kills.

Measured on apt, 2026-09-08: the merged semantic model dropped from 23,304
nodes to 16,937, a 27% loss, with no error raised anywhere. The operator most
likely to reach for ``fast`` is the one whose full build just timed out, which
is exactly when a warning goes unread -- so the write is refused rather than
warned about, with an explicit opt-in to override.
"""

from __future__ import annotations

import json
import logging
import os
import shlex
import sys
from pathlib import Path

import pytest

from ivy_lsp.lsp.index_builder import IndexBuilder  # noqa: E402

pytestmark = pytest.mark.unit


def _write_manifest(index_dir: Path, tier: str) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "manifest.json").write_text(
        json.dumps({"version": 2, "default_parse_tier": tier, "files": {}})
    )


class TestExistingTierLookup:
    def test_reads_the_recorded_tier(self, tmp_path):
        _write_manifest(tmp_path / ".ivy-index", "ast")
        assert (
            IndexBuilder._existing_default_tier(str(tmp_path / ".ivy-index")) == "ast"
        )

    def test_absent_manifest_reads_as_none(self, tmp_path):
        assert IndexBuilder._existing_default_tier(str(tmp_path)) is None

    def test_unreadable_manifest_reads_as_none(self, tmp_path):
        """A damaged index must stay rebuildable, so this must not raise."""
        index_dir = tmp_path / ".ivy-index"
        index_dir.mkdir()
        (index_dir / "manifest.json").write_text("{ not json")
        assert IndexBuilder._existing_default_tier(str(index_dir)) is None


SAMPLE_IVY = (
    "#lang ivy1.7\n\ntype packet\n\nrelation seen(P:packet)\n\n"
    "after init {\n    seen(P) := false\n}\n"
)


@pytest.fixture
def workspace(tmp_path):
    """A real one-file protocol, so the guard is exercised through the builder."""
    from ivy_lsp.core.workspace.detection import WorkspaceConfig

    proto_dir = tmp_path / "protocol-testing" / "demo"
    proto_dir.mkdir(parents=True)
    (proto_dir / "types.ivy").write_text(SAMPLE_IVY)
    config = WorkspaceConfig(workspace_root=str(tmp_path), detected_by="test")
    return str(tmp_path), str(proto_dir), config


def _tier_on_disk(proto_dir: str):
    return IndexBuilder._existing_default_tier(os.path.join(proto_dir, ".ivy-index"))


class TestDowngradeIsRefusedThroughTheBuilder:
    """Drives build_protocol, so deleting the guard fails these."""

    def test_fast_over_an_ast_index_is_refused_and_writes_nothing(self, workspace):
        ws_root, proto_dir, config = workspace
        IndexBuilder(ws_root, config, fast=False).build_protocol(proto_dir)
        assert _tier_on_disk(proto_dir) == "ast"

        summary = IndexBuilder(ws_root, config, fast=True, force=True).build_protocol(
            proto_dir
        )

        assert summary["status"] == "refused_tier_downgrade"
        assert "ast" in summary["errors"][0]
        assert _tier_on_disk(proto_dir) == "ast", "the index was overwritten anyway"

    def test_the_opt_in_permits_it(self, workspace):
        ws_root, proto_dir, config = workspace
        IndexBuilder(ws_root, config, fast=False).build_protocol(proto_dir)

        summary = IndexBuilder(
            ws_root, config, fast=True, force=True, allow_tier_downgrade=True
        ).build_protocol(proto_dir)

        assert summary["status"] == "ok"
        assert _tier_on_disk(proto_dir) == "lexer"

    def test_a_first_fast_build_is_not_blocked(self, workspace):
        """Nothing to protect when no index exists."""
        ws_root, proto_dir, config = workspace
        summary = IndexBuilder(ws_root, config, fast=True).build_protocol(proto_dir)
        assert summary["status"] == "ok"
        assert _tier_on_disk(proto_dir) == "lexer"

    def test_upgrading_a_lexer_index_is_not_blocked(self, workspace):
        ws_root, proto_dir, config = workspace
        IndexBuilder(ws_root, config, fast=True).build_protocol(proto_dir)
        assert _tier_on_disk(proto_dir) == "lexer"

        summary = IndexBuilder(ws_root, config, fast=False, force=True).build_protocol(
            proto_dir
        )
        assert summary["status"] == "ok"
        assert _tier_on_disk(proto_dir) == "ast"


# The refusal names no override: the MCP tool takes no allow_tier_downgrade, and
# the plugin tells an agent never to reach for one. The builder's texts are the
# same on every route; only ivy_index's reply adds the full build in a shell, the
# escape for a caller whose full build did not fit the call's timeout.
REFUSAL_TEXT = (
    "A fast build would replace this protocol's existing 'ast' index with "
    "'lexer'. Nothing was written. Re-run without fast to keep full-parse "
    "fidelity."
)
REFUSAL_LOG = (
    "[demo] refusing fast rebuild: would downgrade an existing 'ast' index to "
    "'lexer'. Re-run without fast."
)
FULL_BUILD_POINTER = (
    "If a full build does not finish within this tool call's timeout, run it in "
    "a shell, where no timeout applies: "
)


def _full_build_words(proto_dir: str) -> list[str]:
    return [sys.executable, "-m", "ivy_lsp", "index", os.path.abspath(proto_dir)]


def _mcp_refusal(proto_dir: str) -> str:
    return (
        f"{REFUSAL_TEXT} {FULL_BUILD_POINTER}{shlex.join(_full_build_words(proto_dir))}"
    )


def _protocols(root: Path, names: list[str]):
    """One-file protocols under ``root``, with the config the builder takes."""
    from ivy_lsp.core.workspace.detection import WorkspaceConfig

    dirs = {}
    for name in names:
        proto_dir = root / "protocol-testing" / name
        proto_dir.mkdir(parents=True)
        (proto_dir / "types.ivy").write_text(SAMPLE_IVY)
        dirs[name] = str(proto_dir)
    return dirs, WorkspaceConfig(workspace_root=str(root), detected_by="test")


async def _ivy_index(root: str, args: dict) -> dict:
    """Call the registered ``ivy_index`` tool; return its payload."""
    from ivy_lsp.mcp.context import ToolContext
    from ivy_lsp.mcp.server import create_mcp_app
    from tests.helpers.mcp_helpers import extract_text

    ctx = ToolContext(root=root, staging_dir=None)
    result = await create_mcp_app(ctx).call_tool("ivy_index", args)
    return json.loads(extract_text(result))


class TestTheRefusalNamesNoOverride:
    def test_the_builder_error_says_the_cause_and_to_rerun_without_fast(
        self, workspace
    ):
        ws_root, proto_dir, config = workspace
        IndexBuilder(ws_root, config, fast=False).build_protocol(proto_dir)

        summary = IndexBuilder(ws_root, config, fast=True).build_protocol(proto_dir)

        assert summary["status"] == "refused_tier_downgrade"
        assert summary["errors"] == [REFUSAL_TEXT]

    def test_the_log_line_follows_the_error(self, workspace, caplog):
        ws_root, proto_dir, config = workspace
        IndexBuilder(ws_root, config, fast=False).build_protocol(proto_dir)

        with caplog.at_level(logging.ERROR, logger="ivy_lsp.lsp.index_builder"):
            IndexBuilder(ws_root, config, fast=True).build_protocol(proto_dir)

        refusals = [
            r.getMessage()
            for r in caplog.records
            if r.name == "ivy_lsp.lsp.index_builder" and r.levelno == logging.ERROR
        ]
        assert refusals == [REFUSAL_LOG]

    def test_the_cli_prints_the_builders_text_alone(
        self, workspace, capsys, monkeypatch
    ):
        from ivy_lsp.lsp.index_builder import cli_index

        ws_root, proto_dir, config = workspace
        IndexBuilder(ws_root, config, fast=False).build_protocol(proto_dir)
        monkeypatch.setattr(
            "ivy_lsp.lsp.index_builder.detect_ivy_workspace",
            lambda start_dir: config,
        )

        assert cli_index([proto_dir, "--fast"]) == 1

        summary = json.loads(capsys.readouterr().out)
        assert summary["status"] == "refused_tier_downgrade"
        assert summary["errors"] == [REFUSAL_TEXT]


class TestTheMcpRefusalNamesTheFullBuildInAShell:
    async def test_a_named_protocol(self, workspace):
        ws_root, proto_dir, config = workspace
        IndexBuilder(ws_root, config, fast=False).build_protocol(proto_dir)

        reply = await _ivy_index(ws_root, {"protocol": "demo", "fast": True})

        (summary,) = reply["summaries"]
        assert summary["status"] == "refused_tier_downgrade"
        assert summary["errors"] == [_mcp_refusal(proto_dir)]
        assert reply["outcome"]["status"] == "ERROR"
        assert reply["outcome"]["reason"] == "schema_downgrade"
        assert reply["outcome"]["detail"] == summary["errors"][0]
        command = summary["errors"][0].split(FULL_BUILD_POINTER, 1)[1]
        assert shlex.split(command) == _full_build_words(proto_dir)

    async def test_all_protocols_each_name_their_own_directory(self, tmp_path):
        dirs, config = _protocols(tmp_path, ["demo", "fresh", "other"])
        for name in ("demo", "other"):
            IndexBuilder(str(tmp_path), config, fast=False).build_protocol(dirs[name])
        # A build that succeeds can still report a file error; it is no refusal.
        unreadable = Path(dirs["fresh"]) / "unreadable.ivy"
        unreadable.write_text(SAMPLE_IVY)
        unreadable.chmod(0)

        reply = await _ivy_index(
            str(tmp_path), {"protocol": "all", "fast": True, "force": True}
        )

        by_name = {s["protocol"]: s for s in reply["summaries"]}
        assert set(by_name) == {"demo", "fresh", "other"}
        for name in ("demo", "other"):
            assert by_name[name]["status"] == "refused_tier_downgrade"
            assert by_name[name]["errors"] == [_mcp_refusal(dirs[name])]
        assert by_name["fresh"]["status"] == "ok"
        (file_error,) = by_name["fresh"]["errors"]
        assert file_error.startswith("read error: unreadable.ivy: ")
        assert FULL_BUILD_POINTER not in file_error
        assert reply["outcome"]["detail"] == _mcp_refusal(dirs["demo"])

    async def test_a_directory_with_a_space_is_quoted(self, tmp_path):
        root = tmp_path / "a workspace"
        dirs, config = _protocols(root, ["demo"])
        IndexBuilder(str(root), config, fast=False).build_protocol(dirs["demo"])

        reply = await _ivy_index(str(root), {"protocol": "demo", "fast": True})

        (summary,) = reply["summaries"]
        assert summary["errors"] == [_mcp_refusal(dirs["demo"])]
        command = summary["errors"][0].split(FULL_BUILD_POINTER, 1)[1]
        assert shlex.split(command) == _full_build_words(dirs["demo"])


class TestDefaultWorkers:
    """Refusing `fast` only helps if the full build can actually finish.

    Indexing defaulted to one worker, so a large protocol's full parse could not
    complete inside any timeout it runs under -- which is what pushed callers
    onto `fast` in the first place. A pool that cannot start falls back to
    sequential, so a parallel default is safe where it cannot be honoured.
    """

    def test_is_parallel_where_cores_allow(self):
        from ivy_lsp.lsp.index_builder import default_workers

        assert default_workers() >= 1
        if (os.cpu_count() or 1) >= 4:
            assert default_workers() > 1, "a batch indexer should not default to serial"

    def test_leaves_headroom_and_is_capped(self):
        from ivy_lsp.lsp.index_builder import default_workers

        cpus = os.cpu_count() or 2
        assert default_workers() <= max(1, cpus - 2)
        assert default_workers() <= 8

    def test_the_mcp_index_tool_requests_them(self):
        """The tool builds under a call timeout, so it must not run serial."""
        import inspect

        from ivy_lsp.mcp.tools import analysis

        src = inspect.getsource(analysis)
        assert "workers=default_workers()" in src


class TestBuilderWiring:
    def test_guard_is_on_by_default(self):
        b = IndexBuilder(workspace_root=os.sep, workspace_config=None, fast=True)
        assert b.allow_tier_downgrade is False

    def test_opt_in_is_carried(self):
        b = IndexBuilder(
            workspace_root=os.sep,
            workspace_config=None,
            fast=True,
            allow_tier_downgrade=True,
        )
        assert b.allow_tier_downgrade is True
