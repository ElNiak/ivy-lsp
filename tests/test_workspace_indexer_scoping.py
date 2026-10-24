"""Tests for WorkspaceIndexer scoping integration (Task 06)."""

import logging
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

import pytest

from ivy_lsp.core.analysis.mirror import MirrorRole
from ivy_lsp.core.analysis.requirement_graph import RequirementGraph
from ivy_lsp.core.analysis.test_scope import (
    ExportImportInfo,
    ScopedRequirementModel,
    TestScope,
)
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_indexer(workspace_root="/fake/workspace"):
    """Create a WorkspaceIndexer with mocked parser and resolver."""
    parser = MagicMock()
    resolver = MagicMock()
    resolver.find_all_ivy_files.return_value = []
    resolver.resolve.return_value = None
    indexer = WorkspaceIndexer(workspace_root, parser, resolver)
    return indexer, parser, resolver


def _make_parse_result(success=True, ast=None):
    """Create a mock parse result."""
    result = MagicMock()
    result.success = success
    result.ast = ast
    return result


def _make_export_import_info(filepath, exports=None, imports=None):
    """Create an ExportImportInfo with given exports/imports."""
    exports = exports or []
    imports = imports or []
    return ExportImportInfo(
        file=filepath,
        exports=exports,
        imports=imports,
        export_lines={e: i for i, e in enumerate(exports)},
        import_lines={im: i for i, im in enumerate(imports)},
    )


# ===================================================================
# TestInitializationWithScopedModel
# ===================================================================


class TestInitializationWithScopedModel:
    """Verify WorkspaceIndexer uses ScopedRequirementModel."""

    def test_requirement_graph_is_scoped_model(self):
        indexer, _, _ = _make_indexer()
        assert isinstance(indexer.requirement_graph, ScopedRequirementModel)

    def test_requirement_graph_is_still_a_requirement_graph(self):
        indexer, _, _ = _make_indexer()
        assert isinstance(indexer.requirement_graph, RequirementGraph)

    def test_file_export_imports_dict_exists(self):
        indexer, _, _ = _make_indexer()
        assert hasattr(indexer, "_file_export_imports")
        assert indexer._file_export_imports == {}

    def test_index_workspace_resets_to_fresh_scoped_model(self):
        indexer, _, resolver = _make_indexer()
        resolver.find_all_ivy_files.return_value = []
        indexer.requirement_graph._test_scopes["stale"] = "data"
        indexer.index_workspace()
        assert isinstance(indexer.requirement_graph, ScopedRequirementModel)
        assert indexer.requirement_graph.list_test_files() == []

    def test_index_workspace_clears_file_export_imports(self):
        indexer, _, resolver = _make_indexer()
        resolver.find_all_ivy_files.return_value = []
        indexer._file_export_imports["/old.ivy"] = _make_export_import_info("/old.ivy")
        indexer.index_workspace()
        assert indexer._file_export_imports == {}


# ===================================================================
# TestExportImportExtraction
# ===================================================================


class TestExportImportExtraction:
    """Verify _extract_file_exports_imports() delegates and stores correctly."""

    def test_full_mode_on_successful_parse(self):
        indexer, _, _ = _make_indexer()
        result = _make_parse_result(success=True, ast=MagicMock())
        filepath = "/fake/test.ivy"
        source = "export quic.send\n"
        expected = _make_export_import_info(filepath, exports=["quic.send"])

        with patch(
            "ivy_lsp.core.indexer.scope_manager.extract_exports_imports_full",
            return_value=expected,
        ) as mock_full:
            indexer._extract_file_exports_imports(filepath, result, source)

        mock_full.assert_called_once_with(result.ast, filepath, source)
        assert indexer._file_export_imports[filepath] is expected

    def test_light_mode_when_success_but_no_ast(self):
        """F7(b): success alone is not enough -- ast must also be present.

        A parse can report success=True with ast=None. Using the
        AST-grade extractor there would silently no-op (it guards on
        ``ast_obj is None`` internally and returns an empty result), so
        the guard here must match the sibling requirement-extraction
        guard at _extract_file_requirements
        (``result.success and result.ast is not None``).
        """
        indexer, _, _ = _make_indexer()
        result = _make_parse_result(success=True, ast=None)
        filepath = "/fake/test.ivy"
        source = "export quic.send\n"
        expected = _make_export_import_info(filepath, exports=["quic.send"])

        with patch(
            "ivy_lsp.core.indexer.scope_manager.extract_exports_imports_light",
            return_value=expected,
        ) as mock_light:
            indexer._extract_file_exports_imports(filepath, result, source)

        mock_light.assert_called_once_with(source, filepath)
        assert indexer._file_export_imports[filepath] is expected

    def test_light_mode_on_failed_parse(self):
        indexer, _, _ = _make_indexer()
        result = _make_parse_result(success=False)
        filepath = "/fake/test.ivy"
        source = "export quic.send\n"
        expected = _make_export_import_info(filepath, exports=["quic.send"])

        with patch(
            "ivy_lsp.core.indexer.scope_manager.extract_exports_imports_light",
            return_value=expected,
        ) as mock_light:
            indexer._extract_file_exports_imports(filepath, result, source)

        mock_light.assert_called_once_with(source, filepath)
        assert indexer._file_export_imports[filepath] is expected

    def test_exception_logged_not_raised(self, caplog):
        indexer, _, _ = _make_indexer()
        result = _make_parse_result(success=False)

        with patch(
            "ivy_lsp.core.indexer.scope_manager.extract_exports_imports_light",
            side_effect=RuntimeError("boom"),
        ):
            with caplog.at_level(logging.WARNING):
                indexer._extract_file_exports_imports("/bad.ivy", result, "bad")

        assert "/bad.ivy" not in indexer._file_export_imports
        assert "Export/import extraction failed" in caplog.text

    def test_called_when_a_parsed_file_is_written(self, tmp_path):
        """After a file's parse is written, its ExportImportInfo is stored."""
        source = "export quic_send_event\ntype t\n"
        f = tmp_path / "test.ivy"
        f.write_text(source)
        filepath = str(f)

        indexer, parser, _ = _make_indexer(str(tmp_path))
        parser.parse.return_value = _make_parse_result(success=False)

        indexer._write_parsed_file(filepath, indexer._parse_for_index(filepath, source))

        assert filepath in indexer._file_export_imports
        info = indexer._file_export_imports[filepath]
        assert "quic_send_event" in info.exports


# ===================================================================
# TestScopeComputation
# ===================================================================


class TestScopeComputation:
    """Verify _compute_test_scopes() builds correct TestScope objects."""

    def _setup_indexer_with_graph(self, file_infos, include_edges):
        """Set up indexer with pre-populated export info and include graph."""
        indexer, _, _ = _make_indexer()
        indexer._file_export_imports = dict(file_infos)
        for from_file, to_file in include_edges:
            indexer.include_graph.add_edge(from_file, to_file)
        return indexer

    def test_file_with_exports_gets_scope(self):
        test_file = "/ws/test.ivy"
        info = _make_export_import_info(test_file, exports=["quic.send"])
        indexer = self._setup_indexer_with_graph({test_file: info}, [])

        indexer._compute_test_scopes()

        assert indexer.requirement_graph.has_test_scope(test_file)

    def test_file_without_exports_gets_no_scope(self):
        lib_file = "/ws/lib.ivy"
        info = _make_export_import_info(lib_file)  # no exports
        indexer = self._setup_indexer_with_graph({lib_file: info}, [])

        indexer._compute_test_scopes()

        assert not indexer.requirement_graph.has_test_scope(lib_file)

    def test_include_closure_contains_self_and_transitive(self):
        test_f = "/ws/test.ivy"
        mid_f = "/ws/mid.ivy"
        base_f = "/ws/base.ivy"
        indexer = self._setup_indexer_with_graph(
            {
                test_f: _make_export_import_info(test_f, exports=["quic.send"]),
                mid_f: _make_export_import_info(mid_f),
                base_f: _make_export_import_info(base_f),
            },
            [(test_f, mid_f), (mid_f, base_f)],
        )

        indexer._compute_test_scopes()

        scope = indexer.requirement_graph.get_test_scope(test_f)
        assert scope.include_closure == frozenset({test_f, mid_f, base_f})

    def test_exports_unioned_across_closure(self):
        test_f = "/ws/test.ivy"
        helper_f = "/ws/helper.ivy"
        indexer = self._setup_indexer_with_graph(
            {
                test_f: _make_export_import_info(test_f, exports=["quic.send"]),
                helper_f: _make_export_import_info(helper_f, exports=["quic.recv"]),
            },
            [(test_f, helper_f)],
        )

        indexer._compute_test_scopes()

        scope = indexer.requirement_graph.get_test_scope(test_f)
        assert scope.exported_actions == frozenset({"quic.send", "quic.recv"})

    def test_imports_unioned_across_closure(self):
        test_f = "/ws/test.ivy"
        helper_f = "/ws/helper.ivy"
        indexer = self._setup_indexer_with_graph(
            {
                test_f: _make_export_import_info(
                    test_f, exports=["quic.send"], imports=["tls.handshake"]
                ),
                helper_f: _make_export_import_info(
                    helper_f, imports=["quic.connection"]
                ),
            },
            [(test_f, helper_f)],
        )

        indexer._compute_test_scopes()

        scope = indexer.requirement_graph.get_test_scope(test_f)
        assert scope.imported_actions == frozenset({"tls.handshake", "quic.connection"})

    def test_role_from_server_behavior_file(self):
        test_f = "/ws/test.ivy"
        behavior_f = "/ws/quic_server_behavior.ivy"
        indexer = self._setup_indexer_with_graph(
            {
                test_f: _make_export_import_info(test_f, exports=["quic.send"]),
                behavior_f: _make_export_import_info(behavior_f),
            },
            [(test_f, behavior_f)],
        )

        indexer._compute_test_scopes()

        assert indexer.requirement_graph.get_test_scope(test_f).tester_role == "server"

    def test_role_and_mirror_from_speaker_behavior_file(self):
        test_f = "/ws/test.ivy"
        behavior_f = "/ws/ivy_bgp_speaker_behavior.ivy"
        indexer = self._setup_indexer_with_graph(
            {
                test_f: _make_export_import_info(test_f, exports=["bgp.send"]),
                behavior_f: _make_export_import_info(behavior_f),
            },
            [(test_f, behavior_f)],
        )

        indexer._compute_test_scopes()

        assert indexer.requirement_graph.get_test_scope(test_f).tester_role == "peer"
        mirror = indexer.mirror_registry.get_by_entry_file(test_f)
        assert mirror is not None
        assert mirror.role is MirrorRole.PEER

    def test_unknown_role_without_behavior_file(self):
        test_f = "/ws/test.ivy"
        indexer = self._setup_indexer_with_graph(
            {test_f: _make_export_import_info(test_f, exports=["quic.send"])},
            [],
        )

        indexer._compute_test_scopes()

        assert indexer.requirement_graph.get_test_scope(test_f).tester_role == "unknown"

    def test_diamond_include_shape(self):
        """Test -> A, test -> B, A -> shared, B -> shared."""
        test_f = "/ws/test.ivy"
        a_f = "/ws/a.ivy"
        b_f = "/ws/b.ivy"
        shared_f = "/ws/shared.ivy"
        indexer = self._setup_indexer_with_graph(
            {
                test_f: _make_export_import_info(test_f, exports=["quic.send"]),
                a_f: _make_export_import_info(a_f, exports=["quic.recv"]),
                b_f: _make_export_import_info(b_f, imports=["tls.hs"]),
                shared_f: _make_export_import_info(
                    shared_f, exports=["quic.close"], imports=["quic.open"]
                ),
            },
            [(test_f, a_f), (test_f, b_f), (a_f, shared_f), (b_f, shared_f)],
        )

        indexer._compute_test_scopes()

        scope = indexer.requirement_graph.get_test_scope(test_f)
        assert scope.include_closure == frozenset({test_f, a_f, b_f, shared_f})
        assert scope.exported_actions == frozenset(
            {"quic.send", "quic.recv", "quic.close"}
        )
        assert scope.imported_actions == frozenset({"tls.hs", "quic.open"})

    def test_empty_workspace_no_scopes(self):
        indexer = self._setup_indexer_with_graph({}, [])
        indexer._compute_test_scopes()
        assert indexer.requirement_graph.list_test_files() == []

    def test_file_in_closure_but_not_in_export_map(self):
        """File in include graph but missing from _file_export_imports (e.g. deleted)."""
        test_f = "/ws/test.ivy"
        missing_f = "/ws/deleted.ivy"
        indexer = self._setup_indexer_with_graph(
            {test_f: _make_export_import_info(test_f, exports=["quic.send"])},
            [(test_f, missing_f)],
        )

        indexer._compute_test_scopes()

        scope = indexer.requirement_graph.get_test_scope(test_f)
        assert missing_f in scope.include_closure
        assert scope.exported_actions == frozenset({"quic.send"})

    def test_multiple_test_files_each_get_scope(self):
        test_a = "/ws/test_a.ivy"
        test_b = "/ws/test_b.ivy"
        shared = "/ws/shared.ivy"
        indexer = self._setup_indexer_with_graph(
            {
                test_a: _make_export_import_info(test_a, exports=["quic.send"]),
                test_b: _make_export_import_info(test_b, exports=["quic.recv"]),
                shared: _make_export_import_info(shared),
            },
            [(test_a, shared), (test_b, shared)],
        )

        indexer._compute_test_scopes()

        test_files = indexer.requirement_graph.list_test_files()
        assert test_a in test_files
        assert test_b in test_files
        assert shared not in test_files

    def test_called_after_wire_coverage_in_index_workspace(self):
        indexer, _, resolver = _make_indexer()
        resolver.find_all_ivy_files.return_value = []
        call_order = []

        orig_wire = indexer._wire_coverage_edges

        def track_wire(*args):
            call_order.append("wire_coverage")
            orig_wire(*args)

        def track_compute():
            call_order.append("compute_scopes")

        with patch.object(indexer, "_wire_coverage_edges", track_wire):
            with patch.object(indexer, "_compute_test_scopes", track_compute):
                indexer.index_workspace()

        assert call_order.index("wire_coverage") < call_order.index("compute_scopes")


class TestScopeKindAtTheLiveBuild:
    """Each scope's kind comes from placement below the protocol root and exports."""

    @staticmethod
    def _indexer_over(workspace, protocol_dir, rows, edges=()):
        """Return an indexer whose scopes were computed over *rows*.

        Args:
            workspace: The workspace root (a pathlib.Path).
            protocol_dir: The directory the rows' relative paths are under.
            rows: Relative path -> the file's own exports.
            edges: (includer, included) pairs of relative paths.
        """
        protocol_dir.mkdir(parents=True, exist_ok=True)
        indexer, _, _ = _make_indexer(str(workspace))
        indexer._file_export_imports = {
            str(protocol_dir / rel): _make_export_import_info(
                str(protocol_dir / rel), exports=exports
            )
            for rel, exports in rows.items()
        }
        for src, dst in edges:
            indexer.include_graph.add_edge(
                str(protocol_dir / src), str(protocol_dir / dst)
            )
        indexer._compute_test_scopes()
        return indexer

    @staticmethod
    def _kind(indexer, path):
        scope = indexer.requirement_graph.get_test_scope(str(path))
        return None if scope is None else scope.kind

    def test_placed_test_whose_base_has_exports_is_an_entry_point(self, tmp_path):
        quic = tmp_path / "protocol-testing" / "quic"
        stream = "quic_tests/server_tests/quic_server_test_stream.ivy"
        base = "quic_tests/server_tests/quic_server_test.ivy"
        indexer = self._indexer_over(
            tmp_path, quic, {stream: [], base: ["quic.send"]}, [(stream, base)]
        )

        assert self._kind(indexer, quic / stream) == "entry_point"
        assert self._kind(indexer, quic / base) == "entry_point"
        assert indexer.requirement_graph.get_test_scope(
            str(quic / stream)
        ).exported_actions == frozenset({"quic.send"})

    def test_unplaced_name_with_own_exports_is_a_harness(self, tmp_path):
        bgp = tmp_path / "protocol-testing" / "bgp"
        harness = "bgp_tests/verification/bgp_verify_error_queue.ivy"
        indexer = self._indexer_over(tmp_path, bgp, {harness: ["bgp.step"]})

        assert self._kind(indexer, bgp / harness) == "harness"

    def test_test_name_outside_a_tests_folder_is_a_harness(self, tmp_path):
        tls = tmp_path / "protocol-testing" / "tls"
        indexer = self._indexer_over(tmp_path, tls, {"tls_stack/tls_test.ivy": ["x"]})

        assert self._kind(indexer, tls / "tls_stack/tls_test.ivy") == "harness"

    def test_a_harness_keeps_its_mirror(self, tmp_path):
        bgp = tmp_path / "protocol-testing" / "bgp"
        harness = bgp / "bgp_tests/verification/bgp_verify_error_queue.ivy"
        indexer = self._indexer_over(
            tmp_path, bgp, {"bgp_tests/verification/bgp_verify_error_queue.ivy": ["s"]}
        )

        assert indexer.mirror_registry.get_by_entry_file(str(harness)) is not None

    def test_placed_test_without_exports_anywhere_has_no_scope(self, tmp_path):
        quic = tmp_path / "protocol-testing" / "quic"
        lone = "quic_tests/server_tests/quic_server_test_lone.ivy"
        indexer = self._indexer_over(
            tmp_path,
            quic,
            {lone: [], "quic_stack/lib.ivy": []},
            [(lone, "quic_stack/lib.ivy")],
        )

        assert self._kind(indexer, quic / lone) is None

    def test_tests_folders_at_or_above_the_protocol_root_do_not_count(self, tmp_path):
        workspace = tmp_path / "outer_tests" / "ws"
        proto = workspace / "protocol-testing" / "proto_tests"
        indexer = self._indexer_over(workspace, proto, {"stack/stack_test.ivy": ["x"]})

        assert self._kind(indexer, proto / "stack/stack_test.ivy") == "harness"

    def test_file_under_no_protocol_directory_is_placed_from_the_workspace_root(
        self, tmp_path
    ):
        (tmp_path / "protocol-testing" / "quic").mkdir(parents=True)
        indexer = self._indexer_over(
            tmp_path, tmp_path / "scratch_tests", {"probe_test.ivy": ["x"]}
        )

        assert self._kind(indexer, tmp_path / "scratch_tests/probe_test.ivy") == (
            "entry_point"
        )


class TestTheIndexAnswersTheSavePathsQuestions:
    """Whether the index holds a file's row, and whether its path is placed."""

    def test_a_file_with_a_row_is_held_even_when_the_row_has_no_exports(self, tmp_path):
        indexer, _, _ = _make_indexer(str(tmp_path))
        held = str(tmp_path / "frame.ivy")
        indexer._file_export_imports = {held: _make_export_import_info(held)}

        assert indexer.holds_export_row(held)
        assert not indexer.holds_export_row(str(tmp_path / "new.ivy"))

    def test_placement_is_read_below_the_protocol_directory(self, tmp_path):
        quic = tmp_path / "protocol-testing" / "quic"
        quic.mkdir(parents=True)
        indexer, _, _ = _make_indexer(str(tmp_path))

        assert indexer.is_file_placed_as_test(
            str(quic / "quic_tests/server_tests/quic_server_test_new.ivy")
        )
        assert not indexer.is_file_placed_as_test(str(quic / "quic_stack/frame.ivy"))
        assert not indexer.is_file_placed_as_test(str(quic / "quic_stack/x_test.ivy"))

    def test_tests_folders_at_or_above_the_protocol_root_do_not_place(self, tmp_path):
        workspace = tmp_path / "outer_tests" / "ws"
        proto = workspace / "protocol-testing" / "proto_tests"
        proto.mkdir(parents=True)
        indexer, _, _ = _make_indexer(str(workspace))

        assert not indexer.is_file_placed_as_test(str(proto / "stack/stack_test.ivy"))

    def test_a_file_under_no_protocol_directory_is_placed_from_the_workspace_root(
        self, tmp_path
    ):
        (tmp_path / "protocol-testing" / "quic").mkdir(parents=True)
        indexer, _, _ = _make_indexer(str(tmp_path))

        assert indexer.is_file_placed_as_test(
            str(tmp_path / "scratch_tests/probe_test.ivy")
        )


# ===================================================================
# TestReindexInvalidation
# ===================================================================


class TestReindexInvalidation:
    """Verify a re-index invalidates caches and recomputes scopes."""

    @staticmethod
    def _indexer_over(tmp_path, files):
        """Return an indexer over real files whose parser never succeeds.

        A failed parse sends each file down the fallback scan, so the re-index
        runs every step of its own without the Ivy parser.
        """
        for name, content in files.items():
            (tmp_path / name).write_text(content)
        parser = MagicMock()
        parser.parse.return_value = MagicMock(success=False, ast=None, errors=[])
        resolver = MagicMock()
        resolver.find_all_ivy_files.return_value = [str(tmp_path / n) for n in files]
        resolver.resolve.return_value = None
        resolver.collision_map = {}
        return WorkspaceIndexer(str(tmp_path), parser, resolver)

    def test_reindex_clears_scope_cache_for_affected_tests(self, tmp_path):
        """Scope cache entries for tests including the reindexed file are cleared."""
        indexer = self._indexer_over(
            tmp_path, {"shared.ivy": "type t\n", "test.ivy": "include shared\n"}
        )
        target = str(tmp_path / "shared.ivy")
        test_f = str(tmp_path / "test.ivy")

        scope = TestScope(
            test_file=test_f,
            include_closure=frozenset({test_f, target}),
            exported_actions=frozenset({"quic.send"}),
            imported_actions=frozenset(),
            tester_role="client",
            kind="entry_point",
        )
        indexer.requirement_graph.register_test_scope(scope)
        indexer.requirement_graph.get_scoped_requirements(test_f)
        assert (test_f, False) in indexer.requirement_graph._scope_cache

        indexer.reindex_file_with_dependents(
            target, indexer.next_reindex_generation(target)
        )

        assert (test_f, False) not in indexer.requirement_graph._scope_cache

    def test_reindex_preserves_other_file_export_imports(self, tmp_path):
        indexer = self._indexer_over(
            tmp_path, {"target.ivy": "type t\n", "other.ivy": "type u\n"}
        )
        target = str(tmp_path / "target.ivy")
        other = str(tmp_path / "other.ivy")
        indexer._file_export_imports[other] = _make_export_import_info(
            other, exports=["keep.this"]
        )

        indexer.reindex_file_with_dependents(
            target, indexer.next_reindex_generation(target)
        )

        assert other in indexer._file_export_imports
        assert indexer._file_export_imports[other].exports == ["keep.this"]

    def test_reindex_calls_compute_test_scopes(self, tmp_path):
        indexer = self._indexer_over(tmp_path, {"file.ivy": "type t\n"})
        path = str(tmp_path / "file.ivy")

        with patch.object(indexer, "_compute_test_scopes") as mock_compute:
            indexer.reindex_file_with_dependents(
                path, indexer.next_reindex_generation(path)
            )

        mock_compute.assert_called_once()


# ===================================================================
# TestInlineT1T2DuringDeepIndex
# ===================================================================


class TestInlineT1T2DuringDeepIndex:
    """Verify inline T1/T2 analysis during _deep_index_serial()."""

    def test_set_analysis_pipeline_stored(self):
        """set_analysis_pipeline() stores the pipeline reference."""
        indexer, _, _ = _make_indexer()
        assert indexer._analysis_pipeline is None
        mock_pipeline = MagicMock()
        indexer.set_analysis_pipeline(mock_pipeline)
        assert indexer._analysis_pipeline is mock_pipeline

    def test_inline_t1_t2_called_and_no_compile_on_successful_parse(self, tmp_path):
        """When pipeline is set and parse succeeds, T1+T2 run inline; none compiles."""
        source = "type cid\nexport quic_send_event\n"
        f = tmp_path / "test.ivy"
        f.write_text(source)

        indexer, parser, _ = _make_indexer(str(tmp_path))

        result = _make_parse_result(success=True, ast=MagicMock())
        result.errors = []
        parser.parse.return_value = result

        mock_pipeline = MagicMock()
        indexer.set_analysis_pipeline(mock_pipeline)

        indexer._deep_index_serial([str(f)])

        mock_pipeline.run_tier1.assert_called_once_with(source, str(f))
        mock_pipeline.run_tier2.assert_called_once_with(
            source,
            str(f),
            parse_result=result,
            rfc_annotations=mock_pipeline.run_tier1.return_value,
        )
        mock_pipeline.run_tier3_background.assert_not_called()

    def test_inline_t1_only_on_failed_parse(self, tmp_path):
        """When parse fails but pipeline is set, only T1 (regex) is called."""
        source = "broken syntax !!!\n"
        f = tmp_path / "bad.ivy"
        f.write_text(source)

        indexer, parser, _ = _make_indexer(str(tmp_path))

        result = _make_parse_result(success=False)
        result.ast = None
        result.errors = []
        parser.parse.return_value = result

        mock_pipeline = MagicMock()
        indexer.set_analysis_pipeline(mock_pipeline)

        indexer._deep_index_serial([str(f)])

        mock_pipeline.run_tier1.assert_called_once_with(source, str(f))
        mock_pipeline.run_tier2.assert_not_called()
        mock_pipeline.run_tier3_background.assert_not_called()

    def test_no_pipeline_no_inline_calls(self, tmp_path):
        """When no pipeline is set, _deep_index_serial works without T1/T2."""
        source = "type cid\nexport quic_send_event\n"
        f = tmp_path / "test.ivy"
        f.write_text(source)

        indexer, parser, _ = _make_indexer(str(tmp_path))
        result = _make_parse_result(success=True, ast=MagicMock())
        result.errors = []
        parser.parse.return_value = result

        # No pipeline set — should not raise
        indexer._deep_index_serial([str(f)])
        assert indexer._analysis_pipeline is None

    def test_inline_t1_t2_exception_does_not_crash_deep_index(self, tmp_path):
        """If T1/T2 raises, deep indexing continues without crashing."""
        source = "type cid\nexport quic_send_event\n"
        f = tmp_path / "test.ivy"
        f.write_text(source)

        indexer, parser, _ = _make_indexer(str(tmp_path))
        result = _make_parse_result(success=True, ast=MagicMock())
        result.errors = []
        parser.parse.return_value = result

        mock_pipeline = MagicMock()
        mock_pipeline.run_tier1.side_effect = RuntimeError("T1 boom")
        indexer.set_analysis_pipeline(mock_pipeline)

        # Should not raise
        indexer._deep_index_serial([str(f)])

    def test_inline_t1_exception_on_failed_parse_does_not_crash(self, tmp_path):
        """If T1 raises on a failed-parse file, deep indexing continues."""
        source = "broken\n"
        f = tmp_path / "bad.ivy"
        f.write_text(source)

        indexer, parser, _ = _make_indexer(str(tmp_path))
        result = _make_parse_result(success=False)
        result.ast = None
        result.errors = []
        parser.parse.return_value = result

        mock_pipeline = MagicMock()
        mock_pipeline.run_tier1.side_effect = RuntimeError("T1 boom")
        indexer.set_analysis_pipeline(mock_pipeline)

        # Should not raise
        indexer._deep_index_serial([str(f)])
