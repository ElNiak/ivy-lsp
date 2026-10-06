"""Engine Landing ticket 13 (ticket 49 rulings 2, 3, 6; map #9 ticket 04 ruling A).

A protocol directory with no ``.ivy`` source (``patterns/``, ``http/``,
``system/``) is ``empty``: the loader leaves it out of ``protocol_indexes`` (one
skipped protocol made ``build_mcp_model`` discard the whole offline merge and
rebuild 645 files), quarantines a leftover ``.ivy-index/`` whole, once, and logs
one INFO line per empty directory per load. Both staleness surfaces say
``empty``, ``build_all`` neither builds nor reports it, and the model write-back
that used to re-create the leftover skips it.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import re
import shutil

import pytest
from _protocol_tree import IVY_SOURCE, build_protocol_tree

from ivy_lsp.core.workspace import context as context_module
from ivy_lsp.core.workspace.context import WorkspaceContext
from ivy_lsp.core.workspace.detection import WorkspaceConfig
from ivy_lsp.lsp.index_builder import IndexBuilder

pytestmark = pytest.mark.unit

_LOGGER_NAME = context_module.logger.name
_STAMP = r"\d{8}T\d{6}"
_PATTERNS_WITH_CLAUSE = re.compile(
    r"Excluded protocol directory patterns: no \.ivy sources \(empty\); "
    rf"leftover index quarantined to \.ivy-index\.corrupt-({_STAMP})"
)
_PATTERNS_PLAIN = "Excluded protocol directory patterns: no .ivy sources (empty)"
_HTTP_PLAIN = "Excluded protocol directory http: no .ivy sources (empty)"


@pytest.fixture
def tree(tmp_path):
    return build_protocol_tree(tmp_path)


def _info_lines(caplog) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.INFO and r.getMessage().startswith("Excluded")
    ]


def _leftover_dirs(patterns_dir) -> list[str]:
    return sorted(
        p.name for p in patterns_dir.iterdir() if p.name.startswith(".ivy-index")
    )


class TestLoaderExcludesAndQuarantines:
    def test_empty_directories_are_not_protocol_indexes(self, tree):
        ctx = WorkspaceContext.load(str(tree))

        assert sorted(ctx.protocol_indexes) == ["bgp"]

    def test_first_load_moves_the_leftover_whole_and_logs_the_clause(
        self, tree, caplog
    ):
        patterns = tree / "protocol-testing" / "patterns"

        with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
            WorkspaceContext.load(str(tree))

        lines = _info_lines(caplog)
        clause = [m for m in lines if _PATTERNS_WITH_CLAUSE.fullmatch(m)]
        assert len(clause) == 1, lines
        stamp = _PATTERNS_WITH_CLAUSE.fullmatch(clause[0]).group(1)
        assert _leftover_dirs(patterns) == [f".ivy-index.corrupt-{stamp}"]
        moved = patterns / f".ivy-index.corrupt-{stamp}"
        assert (moved / ".gitignore").read_text() == "*\n"
        assert (moved / "manifest.json").is_file()
        assert (moved / "symbols.json").is_file()
        assert (moved / "semantic_model.pickle.gz").is_file()

    def test_http_logs_the_line_without_a_clause(self, tree, caplog):
        with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
            WorkspaceContext.load(str(tree))

        assert _info_lines(caplog).count(_HTTP_PLAIN) == 1, _info_lines(caplog)
        http = tree / "protocol-testing" / "http"
        assert sorted(p.name for p in http.iterdir()) == [".gitkeep"]

    def test_the_exclusion_line_is_logged_at_info(self, tree, caplog):
        with caplog.at_level(logging.DEBUG, logger=_LOGGER_NAME):
            WorkspaceContext.load(str(tree))

        levels = {
            r.levelno
            for r in caplog.records
            if r.getMessage().startswith("Excluded protocol directory")
        }
        assert levels == {logging.INFO}

    def test_a_second_load_logs_both_lines_without_the_clause_and_moves_nothing(
        self, tree, caplog
    ):
        patterns = tree / "protocol-testing" / "patterns"
        WorkspaceContext.load(str(tree))
        after_first = _leftover_dirs(patterns)
        assert len(after_first) == 1, after_first

        caplog.clear()
        with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
            WorkspaceContext.load(str(tree))

        lines = _info_lines(caplog)
        assert lines.count(_PATTERNS_PLAIN) == 1, lines
        assert lines.count(_HTTP_PLAIN) == 1, lines
        assert not [m for m in lines if "quarantined" in m], lines
        assert _leftover_dirs(patterns) == after_first

    def test_a_hidden_directory_and_a_stray_file_are_not_reported(self, tree, caplog):
        with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
            WorkspaceContext.load(str(tree))

        joined = "\n".join(_info_lines(caplog))
        assert ".hidden" not in joined
        assert "README" not in joined

    def test_a_directory_with_sources_and_no_manifest_is_still_not_an_index(self, tree):
        ctx = WorkspaceContext.load(str(tree))

        assert "quic" not in ctx.protocol_indexes


class TestQuarantineRenameFailures:
    def test_a_directory_that_is_already_gone_raises_nothing(
        self, tree, caplog, monkeypatch
    ):
        def _gone(*_args, **_kwargs):
            raise FileNotFoundError("already moved")

        monkeypatch.setattr(os, "rename", _gone)
        with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
            ctx = WorkspaceContext.load(str(tree))

        assert sorted(ctx.protocol_indexes) == ["bgp"]
        assert _PATTERNS_PLAIN in _info_lines(caplog)

    def test_any_other_oserror_warns_and_moves_nothing(self, tree, caplog, monkeypatch):
        def _refuse(*_args, **_kwargs):
            raise PermissionError("rename refused")

        monkeypatch.setattr(os, "rename", _refuse)
        with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
            WorkspaceContext.load(str(tree))

        patterns = tree / "protocol-testing" / "patterns"
        assert _leftover_dirs(patterns) == [".ivy-index"]
        warned = [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
        ]
        assert any(
            "rename refused" in m and str(patterns / ".ivy-index") in m for m in warned
        ), warned
        assert _PATTERNS_PLAIN in _info_lines(caplog)


class TestAWalkErrorNeverLeadsToARename:
    def test_a_directory_that_cannot_be_scanned_keeps_its_index(
        self, tree, caplog, monkeypatch
    ):
        bgp = str(tree / "protocol-testing" / "bgp")
        real_scandir = os.scandir

        def _exhausted_for_bgp(path=".", *args, **kwargs):
            if os.fspath(path).rstrip(os.sep) == bgp:
                raise OSError(errno.EMFILE, "Too many open files", bgp)
            return real_scandir(path, *args, **kwargs)

        monkeypatch.setattr(os, "scandir", _exhausted_for_bgp)
        with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
            ctx = WorkspaceContext.load(str(tree))

        bgp_dir = tree / "protocol-testing" / "bgp"
        assert _leftover_dirs(bgp_dir) == [".ivy-index"]
        assert "bgp" in ctx.protocol_indexes
        warned = [
            r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
        ]
        assert any("bgp" in m and "Too many open files" in m for m in warned), warned
        assert not [m for m in _info_lines(caplog) if "bgp" in m]

    def test_an_unlistable_protocol_testing_directory_warns_and_loads_nothing(
        self, tree, caplog, monkeypatch
    ):
        real_listdir = os.listdir
        pt_root = str(tree / "protocol-testing")

        def _fail_for_the_root(path="."):
            if os.fspath(path) == pt_root:
                raise OSError(errno.EMFILE, "Too many open files", pt_root)
            return real_listdir(path)

        monkeypatch.setattr(os, "listdir", _fail_for_the_root)
        with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
            ctx = WorkspaceContext.load(str(tree))

        assert ctx.protocol_indexes == {}
        assert any(
            pt_root in r.getMessage() and r.levelno == logging.WARNING
            for r in caplog.records
        )


class TestBothStalenessSurfacesSayEmpty:
    @staticmethod
    def _builder(root) -> IndexBuilder:
        config = WorkspaceConfig(workspace_root=str(root), detected_by="test")
        return IndexBuilder(str(root), config)

    def test_context_surface_with_an_empty_manifest(self, tmp_path):
        proto = tmp_path / "protocol-testing" / "patterns"
        proto.mkdir(parents=True)

        info = WorkspaceContext._check_staleness({"files": {}}, str(proto))

        assert info.status == "empty"

    def test_context_surface_with_no_manifest_keys(self, tmp_path):
        proto = tmp_path / "protocol-testing" / "patterns"
        proto.mkdir(parents=True)

        assert WorkspaceContext._check_staleness({}, str(proto)).status == "empty"

    def test_builder_surface_with_an_empty_manifest(self, tree):
        proto = tree / "protocol-testing" / "patterns"

        status = self._builder(tree).check_status(str(proto))

        assert status == {
            "protocol": "patterns",
            "status": "empty",
            "changed_files": 0,
            "total_files": 0,
        }

    def test_builder_surface_with_no_manifest(self, tree):
        proto = tree / "protocol-testing" / "http"

        status = self._builder(tree).check_status(str(proto))

        assert status["status"] == "empty"
        assert status["total_files"] == 0

    def test_builder_surface_grades_source_less_before_reading_the_manifest(
        self, tmp_path
    ):
        """A leftover manifest that lists files is still ``empty`` without sources."""
        proto = tmp_path / "protocol-testing" / "patterns"
        (proto / ".ivy-index").mkdir(parents=True)
        (proto / ".ivy-index" / "manifest.json").write_text(
            json.dumps({"version": 2, "files": {"gone.ivy": {"mtime": 1.0}}})
        )

        assert self._builder(tmp_path).check_status(str(proto))["status"] == "empty"

    def test_a_directory_with_sources_and_no_manifest_stays_stale_major(self, tree):
        proto = tree / "protocol-testing" / "quic"

        assert self._builder(tree).check_status(str(proto))["status"] == "stale_major"


class TestBuildAllLeavesSourceLessDirectoriesOut:
    @pytest.mark.parametrize("force", [True, False], ids=["force", "no-force"])
    def test_build_all_neither_builds_nor_reports_them(self, tree, force):
        config = WorkspaceConfig(workspace_root=str(tree), detected_by="test")
        builder = IndexBuilder(str(tree), config, force=force)

        summaries = builder.build_all()

        assert sorted(s["protocol"] for s in summaries) == ["bgp", "quic"]

    def test_build_all_does_not_touch_the_leftover(self, tree):
        patterns = tree / "protocol-testing" / "patterns" / ".ivy-index"
        before = sorted(p.name for p in patterns.iterdir())
        config = WorkspaceConfig(workspace_root=str(tree), detected_by="test")

        IndexBuilder(str(tree), config, force=True).build_all()

        assert sorted(p.name for p in patterns.iterdir()) == before


async def test_ivy_index_status_all_reports_them_empty(tree):
    from ivy_lsp.mcp.context import ToolContext
    from ivy_lsp.mcp.server import create_mcp_app
    from tests.helpers.mcp_helpers import extract_text

    ctx = ToolContext(root=str(tree), staging_dir=None, executor=None, base_path=None)
    app = create_mcp_app(ctx)

    result = await app.call_tool("ivy_index", {"status": True, "protocol": "all"})

    reports = {
        r["protocol"]: r["status"]
        for r in json.loads(extract_text(result))["status_reports"]
    }
    assert reports == {
        "bgp": "fresh",
        "http": "empty",
        "patterns": "empty",
        "quic": "stale_major",
    }


class TestWritersSkipSourceLessDirectories:
    def test_the_model_bootstrap_creates_no_index_in_a_source_less_directory(
        self, tmp_path, monkeypatch
    ):
        from ivy_lsp.core.semantic.model import SemanticModel
        from ivy_lsp.core.semantic.nodes import RfcRequirement
        from ivy_lsp.mcp import model_builder

        root = build_protocol_tree(tmp_path)
        pt = root / "protocol-testing"
        # Bootstrap runs when no index is loaded: drop the leftover and the real index.
        shutil.rmtree(pt / "patterns" / ".ivy-index")
        shutil.rmtree(pt / "bgp" / ".ivy-index")

        def _find(search_root):
            found = []
            for dirpath, _dirs, files in os.walk(search_root):
                found += [
                    os.path.relpath(os.path.join(dirpath, f), search_root)
                    for f in files
                    if f.endswith(".ivy")
                ]
            return found

        def _fake_build(root, find_files_fn, **kwargs):
            model = SemanticModel()
            model.add_node(
                RfcRequirement(
                    id=root, rfc="RFC9000", section="4.1", text="...", level="MUST"
                )
            )
            return model

        monkeypatch.setattr(
            "ivy_lsp.core.semantic.model_builder.build_semantic_model", _fake_build
        )

        model_builder.build_mcp_model(
            workspace_context=None,
            root=str(root),
            include_paths=[],
            exclude_dirs=frozenset(),
            resolver=None,
            find_ivy_files_fn=_find,
            write_model_fn=lambda models: model_builder.write_protocol_models(
                str(root), models, _find
            ),
        )

        assert not (pt / "patterns" / ".ivy-index").exists()
        assert not (pt / "http" / ".ivy-index").exists()
        assert (pt / "quic" / ".ivy-index" / "manifest.json").is_file()
        assert (pt / "quic" / ".ivy-index" / "semantic_model.pickle.gz").is_file()


def test_fixture_sources_are_what_the_tests_assume(tree):
    """Guard the fixture itself: ``patterns`` has no ``.ivy`` file, ``bgp`` has one."""
    pt = tree / "protocol-testing"
    assert not list((pt / "patterns").rglob("*.ivy"))
    assert (pt / "bgp" / "bgp_types.ivy").read_text() == IVY_SOURCE
