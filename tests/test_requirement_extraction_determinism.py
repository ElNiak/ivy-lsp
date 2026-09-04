"""Tests for requirement-extraction tier stamping and stale-artifact gates.

Phase 4 determinism work: every ``RequirementNode`` records which extractor
tier produced it (``extraction_tier``: ``"ast"`` | ``"lexer"`` | ``"regex"``),
``RequirementNode.to_dict()``/``from_dict()`` round-trip the full node, and
two stale-artifact gates (a pickled ``RequirementGraph``, an old-format
``requirements.json``/``manifest.json``) reject pre-stamp data instead of
silently upgrading it.
"""

from __future__ import annotations

import gzip
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

from ivy_lsp.core.analysis.light_mode_extractor import (
    _LEXER_AVAILABLE,
    _extract_requirements_regex,
    extract_requirements_light,
)
from ivy_lsp.core.analysis.requirement_graph import (
    REQUIREMENT_GRAPH_FORMAT,
    RequirementGraph,
    RequirementNode,
)

FILEPATH = "test_monitor.ivy"

IVY_ROOT = Path(__file__).resolve().parent.parent

# A require statement wrapped across two physical lines *inside* the formula
# (between "require" and the terminating ";"). REQUIRE_RE's capture group
# uses "." (no DOTALL), so it cannot span the embedded newline -- the line
# based regex extractor is blind to this statement even though both the
# lexer and the real Ivy parser handle it without issue. This is the
# concrete case the tier stamp exists to make observable.
WRAPPED_REQUIRE_SOURCE = "before foo.step {\n" "    require x ~=\n" "        y;\n" "}\n"

SINGLE_LINE_REQUIRE_SOURCE = "before foo.step {\n    require x ~= y;\n}\n"


# ---------------------------------------------------------------------------
# Step 1(1): in-memory tier stamping -- each extractor stamps its own tier,
# and the "" sentinel (meaning "nobody recorded this") is never emitted.
# ---------------------------------------------------------------------------


class TestExtractionTierStamping:
    def test_light_dispatch_on_wrapped_require_stamps_lexer_when_available(self):
        """A wrapped require is invisible to the regex fallback.

        extract_requirements_light must have dispatched to the lexer path
        to find it at all -- its nodes are stamped "lexer", never "regex"
        or "" (when the PLY lexer is importable in this environment).
        """
        reqs, _writes = extract_requirements_light(WRAPPED_REQUIRE_SOURCE, FILEPATH)

        if _LEXER_AVAILABLE:
            assert len(reqs) == 1, "wrapped require must be visible via the lexer path"
            tiers = {r.extraction_tier for r in reqs}
            assert tiers <= {"lexer"}
        for r in reqs:
            assert r.extraction_tier != ""

    def test_regex_extraction_stamps_regex(self):
        reqs, _writes = _extract_requirements_regex(
            SINGLE_LINE_REQUIRE_SOURCE, FILEPATH
        )
        assert len(reqs) == 1
        assert {r.extraction_tier for r in reqs} == {"regex"}

    def test_full_extraction_stamps_ast(self):
        pytest.importorskip("ivy")
        from ivy_lsp.core.analysis.requirement_extractor import (
            extract_requirements_full,
        )
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        source = (
            "#lang ivy1.7\n\n"
            "type t\n"
            "interpret t -> int\n\n"
            "action send(x:t) = {\n"
            "    require x > 0;\n"
            "}\n"
        )
        wrapper = IvyParserWrapper()
        result = wrapper.parse(source, "ast_tier.ivy")
        assert result.success, f"Parse failed: {result.errors}"

        reqs, _writes = extract_requirements_full(result.ast, "ast_tier.ivy", source)
        assert len(reqs) >= 1
        assert {r.extraction_tier for r in reqs} == {"ast"}


# ---------------------------------------------------------------------------
# Step 1(2): RequirementNode.to_dict()/from_dict() round trip.
# ---------------------------------------------------------------------------


class TestRequirementNodeDictRoundTrip:
    def test_round_trip_with_nondefault_optional_fields(self):
        node = RequirementNode(
            id="/f:1",
            kind="assert",
            formula_text="y = 0",
            line=1,
            col=5,
            file="/f",
            monitor_action="act",
            mixin_kind="after",
            bracket_tags=["4", "rfc9000:8.1"],
            extraction_tier="lexer",
            end_col=42,
        )
        assert RequirementNode.from_dict(node.to_dict()) == node

    def test_from_dict_requires_extraction_tier_key(self):
        """A pre-stamp dict (missing extraction_tier) must raise KeyError.

        It must not silently default to "" -- that is how a stale
        requirements.json entry is detected by callers (see
        index_builder.py's reader).
        """
        node = RequirementNode(
            id="/f:1",
            kind="require",
            formula_text="true",
            line=0,
            col=0,
            file="/f",
            monitor_action="act",
            mixin_kind="before",
        )
        stale_dict = node.to_dict()
        del stale_dict["extraction_tier"]
        with pytest.raises(KeyError):
            RequirementNode.from_dict(stale_dict)


# ---------------------------------------------------------------------------
# Step 1(3): pickling a RequirementGraph keeps extraction_tier and _format.
# ---------------------------------------------------------------------------


class TestRequirementGraphPickleRoundTrip:
    def test_pickle_roundtrip_keeps_tier_and_format(self):
        graph = RequirementGraph()
        node = RequirementNode(
            id="/f:1",
            kind="require",
            formula_text="true",
            line=1,
            col=0,
            file="/f",
            monitor_action="act",
            mixin_kind="before",
            extraction_tier="ast",
        )
        graph.add_requirement(node)

        restored = pickle.loads(pickle.dumps(graph))

        assert restored.requirements["/f:1"].extraction_tier == "ast"
        assert restored._format == REQUIREMENT_GRAPH_FORMAT


# ---------------------------------------------------------------------------
# Step 1(4): stale pickle gate -- a graph pickled under an old _format must
# load as None, not raise out to the caller and not silently upgrade.
# ---------------------------------------------------------------------------


class TestStalePickleGate:
    def test_stale_format_pickle_loads_as_none(self, tmp_path):
        from ivy_lsp.core.workspace.context import _load_pickle

        graph = RequirementGraph()
        graph._format = REQUIREMENT_GRAPH_FORMAT - 1  # simulate a pre-stamp graph

        path = tmp_path / "requirement_graph.pickle.gz"
        with gzip.open(str(path), "wb") as f:
            pickle.dump(graph, f, protocol=pickle.HIGHEST_PROTOCOL)

        result = _load_pickle(str(path), "requirement_graph", "quic")
        assert result is None


# ---------------------------------------------------------------------------
# Step 1(5): stale JSON gate -- an old manifest "version" forces every file
# to be treated as a cache miss, so a pre-stamp requirements.json entry is
# never fed into RequirementNode.from_dict().
# ---------------------------------------------------------------------------


class TestStaleJsonGate:
    def test_stale_manifest_version_forces_full_reextraction(self, tmp_path):
        from ivy_lsp.lsp.index_cache import CachedIndex, classify_files

        ivy_files = [str(tmp_path / "a.ivy"), str(tmp_path / "b.ivy")]
        cached = CachedIndex(
            manifest={"version": 1, "files": {}},
            symbols={},
            includes_raw={},
            exports={},
            requirements={},
        )

        result = classify_files(
            ivy_files=ivy_files,
            protocol_dir=str(tmp_path),
            cached=cached,
            force=False,
        )

        assert result.cache_hits == 0
        assert result.cache_misses == len(ivy_files)
        assert result.files_to_extract == ivy_files


# ---------------------------------------------------------------------------
# Task 2b: the shared ast-vs-light dispatcher.
# ---------------------------------------------------------------------------


class TestExtractRequirementsDispatcher:
    def test_ast_none_dispatches_to_light(self):
        from ivy_lsp.core.analysis.requirement_extractor import extract_requirements

        reqs, _writes = extract_requirements(
            SINGLE_LINE_REQUIRE_SOURCE, FILEPATH, ast=None
        )
        assert len(reqs) == 1
        assert reqs[0].extraction_tier in {"lexer", "regex"}

    def test_ast_provided_dispatches_to_full(self):
        pytest.importorskip("ivy")
        from ivy_lsp.core.analysis.requirement_extractor import extract_requirements
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        source = (
            "#lang ivy1.7\n\n"
            "type t\n"
            "interpret t -> int\n\n"
            "action send(x:t) = {\n"
            "    require x > 0;\n"
            "}\n"
        )
        wrapper = IvyParserWrapper()
        result = wrapper.parse(source, "dispatch_ast.ivy")
        assert result.success, f"Parse failed: {result.errors}"

        reqs, _writes = extract_requirements(source, "dispatch_ast.ivy", ast=result.ast)
        assert len(reqs) >= 1
        assert {r.extraction_tier for r in reqs} == {"ast"}


class TestExtractRequirementsImportableWithoutIvy:
    def test_module_importable_without_ivy(self):
        """requirement_extractor.py must stay importable without ivy.

        It only imports ivy lazily inside function bodies. Exercised via
        a subprocess (rather than monkeypatch + importlib.reload) so the
        block is real and no reloaded module object leaks into the rest
        of this process's test session.
        """
        script = (
            "import sys\n"
            "sys.modules['ivy'] = None\n"
            "import ivy_lsp.core.analysis.requirement_extractor\n"
            "print('OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=30,
            cwd=str(IVY_ROOT),
        )
        assert proc.returncode == 0, proc.stderr
        assert "OK" in proc.stdout


# ---------------------------------------------------------------------------
# R3: extraction tier flips on test-file count (deep_indexer.py:108-130).
#
# `use_parallel = num_workers != 1 and len(test_files) > 3` means a require
# statement whose content never changes is stamped "ast" when its protocol
# has 3 test files and "lexer" the moment a fourth, otherwise-irrelevant
# export-only test file is added to the SAME protocol -- with no parameter
# controlling the switch. This is pinned below as a discriminating,
# self-removing xfail(strict=True): Task 4a's fix must make the assertion
# hold, which turns this into a hard failure the moment it lands.
#
# The two configurations are built INCREMENTALLY under one shared
# ``proto_dir`` (not via separate ``tmp_path``-parametrised runs) so that
# ``RequirementNode.id`` -- which embeds the absolute file path
# (``f"{filepath}:{line}"``, requirement_extractor.py / light_mode_extractor.py)
# -- is byte-identical for the three unchanged files across both views.
# Without that, comparing two independently-rooted fixtures would make the
# id sets differ trivially by path prefix, masking whether the tier flip is
# the *only* thing that changed.
# ---------------------------------------------------------------------------


def _write_deep_index_test_file(
    proto_dir: Path, name: str, n: int, *, with_require: bool
) -> None:
    """Write ``<name>_test_<n>.ivy``: self-contained, no ``include``.

    ``has_exports`` (test_scope.py:30) requires an ``export action`` for
    the deep indexer to treat this file as a test entry point at all
    (``deep_indexer.py:81-83``: ``test_files = [f for f, info in
    self._file_export_imports.items() if info.has_exports]``). When
    ``with_require`` is True the file also carries a ``require`` wrapped
    over 2+ physical lines with an ``# [rfc...]`` tag, inside the file
    itself -- never via ``include`` -- so Tier 1's include-origin skip
    (``requirement_extractor.py:49-50``) never excludes it, and the
    single-physical-line regex tier can't see it either.
    """
    action = f"step_{n}"
    decl = f"action {action}(x:cid, y:cid) = {{ }}\n\n"
    if with_require:
        decl += (
            f"before {action} {{\n"
            "    require x ~=\n"
            f"        y; # [rfc9999:{n}]\n"
            "}\n\n"
        )
    decl += f"export action {action}\n"
    source = "#lang ivy1.7\n\ntype cid\n\n" + decl
    (proto_dir / f"{name}_test_{n}.ivy").write_text(source)


def _requirement_view(proto_dir: Path) -> set:
    """Index ``proto_dir`` via the real dispatch; return ``{(id, tier)}``.

    Drives the exact code the defect lives in
    (``deep_indexer.py:108-130``): Phase 1 (``_fast_index_all_files``)
    populates ``_file_export_imports`` from the real files on disk, then
    ``_deep_index_from_tests()`` -- called synchronously here rather than
    via ``index_workspace()``'s background thread, matching the pattern
    already established in ``test_deep_index_progress.py`` -- runs the
    real serial-vs-parallel dispatch and its extractor calls.
    """
    from ivy_lsp.core.indexer.include_resolver import IncludeResolver
    from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
    from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

    parser = IvyParserWrapper()
    resolver = IncludeResolver(str(proto_dir))
    indexer = WorkspaceIndexer(str(proto_dir), parser, resolver)
    indexer._fast_index_all_files()
    indexer._deep_index_from_tests()
    return {
        (node.id, node.extraction_tier)
        for node in indexer.requirement_graph.requirements.values()
    }


class TestExtractionTierStableAcrossTestFileCount:
    """R3: deep_indexer.py:108-130's dispatch must not flip tier by count."""

    def test_extraction_tier_stable_across_test_file_count(self, tmp_path, monkeypatch):
        pytest.importorskip("ivy")
        from ivy_lsp.infra.config import get_config, reset_config

        # Pin worker count: parse_workers defaults to 0 ("!= 1", so the
        # parallel branch is reachable), but a dev shell exporting
        # IVY_LSP_PARSE_WORKERS=1 would force BOTH configurations serial
        # (both "ast"), hiding the switch this test targets for the wrong
        # reason.
        monkeypatch.setenv("IVY_LSP_PARSE_WORKERS", "0")
        reset_config()
        try:
            assert get_config().parse_workers != 1

            name = "detproto"
            proto_dir = tmp_path / "protocol-testing" / name / f"{name}_tests"
            proto_dir.mkdir(parents=True)

            # n_test_files=3: exactly 3 requirement-bearing test files.
            # len(test_files) == 3, "3 > 3" is False -> serial dispatch,
            # Tier 1 (AST) extraction.
            for n in range(3):
                _write_deep_index_test_file(proto_dir, name, n, with_require=True)
            view_3 = _requirement_view(proto_dir)

            # n_test_files=4: the same 3 files, UNCHANGED, plus a 4th test
            # file that has an export (so it counts toward test_files) but
            # no require of its own (so it contributes zero nodes to the
            # graph -- it exists only to flip the switch). len(test_files)
            # == 4, "4 > 3" is True -> parallel dispatch, light-mode
            # (lexer) extraction for ALL FOUR files, including the three
            # whose content never changed.
            _write_deep_index_test_file(proto_dir, name, 3, with_require=False)
            view_4 = _requirement_view(proto_dir)

            assert view_3, "fixture produced no requirements at n=3; proves nothing"
            assert view_4, "fixture produced no requirements at n=4; proves nothing"

            ids_3 = {req_id for req_id, _tier in view_3}
            ids_4 = {req_id for req_id, _tier in view_4}
            id_diff = ids_3 ^ ids_4

            assert view_3 == view_4, (
                "extraction tier is not stable across test-file count "
                "(R3, deep_indexer.py:108-130):\n"
                f"view_3 (n=3 test files, serial dispatch)   = {sorted(view_3)!r}\n"
                f"view_4 (n=4 test files, parallel dispatch) = {sorted(view_4)!r}\n"
                f"id/line symmetric difference = {sorted(id_diff)!r} -- "
                + (
                    "only extraction_tier differs (ids and lines are identical)"
                    if not id_diff
                    else "the SET of requirement ids/lines differs too, "
                    "not just the tier"
                )
            )
        finally:
            reset_config()


# ---------------------------------------------------------------------------
# Task 4b: Tier-1 formula_text must be a pure function of the source file.
#
# ivy_parser.py's `label_counter`/`newlabel('asrt')`/`addlabel` attaches a
# process-global, monotonically increasing "[asrtN]" label to every
# unlabelled require/assert/ensure, and `_formula_to_text` used to render it
# verbatim via `str(formula)`. So byte-identical source produced different
# formula_text depending on how many formulas the process had already
# parsed -- silently breaking `coverage_hints.py:239`'s
# `formula_text.strip() == "false"` check for every Tier-1 node.
# ---------------------------------------------------------------------------


class TestFormulaTextPureFunctionOfSource:
    """Task 4b: formula_text must not depend on process-parse history."""

    def test_repeat_parse_of_identical_source_yields_equal_formula_text(self, tmp_path):
        """Parse the same wrapped-require + export-action source twice.

        Reuses `_write_deep_index_test_file` (the Task 4a fixture builder)
        so the source is byte-identical to what the real deep indexer
        writes: one require wrapped across two physical lines, plus an
        `export action`.
        """
        pytest.importorskip("ivy")
        from ivy_lsp.core.analysis.requirement_extractor import (
            extract_requirements_full,
        )
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        _write_deep_index_test_file(tmp_path, "purity", 0, with_require=True)
        source = (tmp_path / "purity_test_0.ivy").read_text()

        texts = []
        for _ in range(2):
            wrapper = IvyParserWrapper()
            result = wrapper.parse(source, "purity_test_0.ivy")
            assert result.success, f"Parse failed: {result.errors}"
            reqs, _writes = extract_requirements_full(
                result.ast, "purity_test_0.ivy", source
            )
            assert reqs, "fixture produced no requirements; proves nothing"
            texts.append(reqs[0].formula_text)

        assert not texts[0].startswith("[asrt"), texts[0]
        assert not texts[1].startswith("[asrt"), texts[1]
        assert texts[0] == texts[1], (
            "formula_text differs between two in-process parses of "
            f"byte-identical source: {texts[0]!r} != {texts[1]!r}"
        )

    def test_require_false_formula_text_strips_to_bare_false(self):
        """The exact comparison `coverage_hints.py:239` performs."""
        pytest.importorskip("ivy")
        from ivy_lsp.core.analysis.requirement_extractor import (
            extract_requirements_full,
        )
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        source = (
            "#lang ivy1.7\n\n"
            "action send = {\n"
            "    require false;\n"
            "}\n"
            "export action send\n"
        )
        wrapper = IvyParserWrapper()
        result = wrapper.parse(source, "false_req.ivy")
        assert result.success, f"Parse failed: {result.errors}"

        reqs, _writes = extract_requirements_full(result.ast, "false_req.ivy", source)
        assert len(reqs) == 1
        assert reqs[0].formula_text.strip() == "false"


# ---------------------------------------------------------------------------
# Task 4a: the worker must extract requirements/exports with the AST it
# already has, instead of the parent falling back to light-mode extraction
# once symbols cross the process boundary as plain dicts.
#
# Drives ``_deep_index_serial``/``_deep_index_parallel`` directly on two
# fresh indexers over the SAME on-disk protocol (rather than relying on the
# >3-file-count threshold inside ``_deep_index_from_tests_impl``), so the
# parallel branch's real ``ProcessPoolExecutor`` dispatch (4 files >
# ``ParallelDeepIndexer.SERIAL_THRESHOLD`` == 3) is exercised
# deterministically regardless of ``IVY_LSP_PARSE_WORKERS``.
#
# ``RequirementNode.formula_text`` is compared with plain dataclass
# equality (Task 4b made it a pure function of source, so the underlying
# ``ivy`` library's process-global "[asrtN]" assertion-label counter no
# longer leaks into the text -- see requirement_extractor.py's
# ``_formula_to_text`` and its module-level ``_ASRT_LABEL_RE``).
# ---------------------------------------------------------------------------


def _build_indexer(proto_dir: Path):
    """Create a fresh ``WorkspaceIndexer`` over ``proto_dir`` and fast-index it."""
    from ivy_lsp.core.indexer.include_resolver import IncludeResolver
    from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
    from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

    parser = IvyParserWrapper()
    resolver = IncludeResolver(str(proto_dir))
    indexer = WorkspaceIndexer(str(proto_dir), parser, resolver)
    indexer._fast_index_all_files()
    return indexer


class TestWorkerExtractsRequirementsAndExports:
    """Task 4a: serial and parallel deep indexing must be extraction-identical."""

    def test_serial_and_parallel_produce_identical_requirements_and_exports(
        self, tmp_path
    ):
        pytest.importorskip("ivy")

        name = "parityproto"
        proto_dir = tmp_path / "protocol-testing" / name / f"{name}_tests"
        proto_dir.mkdir(parents=True)
        for n in range(4):
            _write_deep_index_test_file(proto_dir, name, n, with_require=True)

        indexer_a = _build_indexer(proto_dir)
        indexer_b = _build_indexer(proto_dir)

        with indexer_a._exports_lock:
            test_files_a = sorted(
                f
                for f, info in indexer_a._file_export_imports.items()
                if info.has_exports
            )
        with indexer_b._exports_lock:
            test_files_b = sorted(
                f
                for f, info in indexer_b._file_export_imports.items()
                if info.has_exports
            )
        assert test_files_a == test_files_b
        assert len(test_files_a) == 4, "fixture must exceed SERIAL_THRESHOLD (3)"

        indexer_a._deep_index_serial(test_files_a)
        indexer_b._deep_index_parallel(test_files_b, num_workers=2)

        reqs_a = sorted(
            indexer_a.requirement_graph.requirements.values(), key=lambda r: r.id
        )
        reqs_b = sorted(
            indexer_b.requirement_graph.requirements.values(), key=lambda r: r.id
        )

        assert reqs_a, "fixture produced no requirements; proves nothing"
        assert reqs_a == reqs_b, (
            "serial and parallel requirement graphs diverge:\n"
            f"serial   = {reqs_a!r}\n"
            f"parallel = {reqs_b!r}"
        )
        assert {r.extraction_tier for r in reqs_a} == {"ast"}
        assert {r.extraction_tier for r in reqs_b} == {"ast"}

        with indexer_a._exports_lock:
            exports_a = dict(indexer_a._file_export_imports)
        with indexer_b._exports_lock:
            exports_b = dict(indexer_b._file_export_imports)
        assert exports_a == exports_b


# ---------------------------------------------------------------------------
# Task 7: Tier-1 requirements must be attributed to the file their statement
# lives in, not to whichever file happens to be the extraction root.
#
# ``is_from_included_file`` (ast_to_symbols.py) is a decl-level pre-filter
# keyed on ``ActionDecl.defines()``'s location. For a mixin ("before"/
# "after") action nested inside an ``object`` block, the mixer's mangled,
# dotted name (e.g. ``spec.lib_step[before2]``) carries no location at all --
# ``defines()`` returns ``[(name, None)]`` for it -- so the pre-filter cannot
# tell it is foreign and lets it through. Measured on the real bgp workspace:
# 405 of 1818 post-include ActionDecls carry no ``lineno.filename`` this way.
# The requirement *statement* inside that body (the ``RequiresAction`` node
# itself) always keeps its own correct ``lineno.filename`` regardless --
# confirmed by probing this exact fixture -- which is what the
# statement-level check must key on instead.
# ---------------------------------------------------------------------------


_INCLUDE_LIB_SOURCE = (
    "#lang ivy1.7\n\n"
    "type cid\n\n"
    "object spec = {\n"
    "    action lib_step(x:cid, y:cid) = { }\n\n"
    "    before lib_step {\n"
    "        require x ~=\n"
    "            y; # [rfc4271:6.2]\n"
    "    }\n"
    "}\n\n"
    "export spec.lib_step\n"
)

_INCLUDE_MAIN_SOURCE = (
    "#lang ivy1.7\n\n"
    "include lib\n\n"
    "action main_step(x:cid, y:cid) = { }\n\n"
    "before main_step {\n"
    "    require x ~=\n"
    "        y; # [rfc9999:0]\n"
    "}\n\n"
    "export action main_step\n"
)


class TestIncludedRequirementsNotAttributedToIncludingFile:
    """Task 7: a requirement statement belongs to the file it is written in."""

    def test_main_file_gets_only_its_own_requirement(self, tmp_path):
        pytest.importorskip("ivy")
        from ivy_lsp.core.analysis.requirement_extractor import (
            extract_requirements_full,
        )
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        lib_path = tmp_path / "lib.ivy"
        main_path = tmp_path / "main.ivy"
        lib_path.write_text(_INCLUDE_LIB_SOURCE)
        main_path.write_text(_INCLUDE_MAIN_SOURCE)

        def resolver(name, from_file):
            return str(lib_path) if name == "lib" else None

        wrapper = IvyParserWrapper(resolve_callback=resolver)
        result = wrapper.parse(_INCLUDE_MAIN_SOURCE, str(main_path))
        assert result.success, f"Parse failed: {result.errors}"

        reqs, _writes = extract_requirements_full(
            result.ast, str(main_path), _INCLUDE_MAIN_SOURCE
        )
        assert len(reqs) == 1, (
            "expected exactly the one requirement written in main.ivy itself, "
            f"got {[(r.file, r.line) for r in reqs]}"
        )
        assert reqs[0].file == str(main_path)
        assert reqs[0].line == 7

    def test_lib_file_parsed_standalone_still_yields_its_own_requirement(
        self, tmp_path
    ):
        """Proves the fix is attribution, not loss: lib.ivy alone finds it."""
        pytest.importorskip("ivy")
        from ivy_lsp.core.analysis.requirement_extractor import (
            extract_requirements_full,
        )
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        lib_path = tmp_path / "lib.ivy"
        lib_path.write_text(_INCLUDE_LIB_SOURCE)

        wrapper = IvyParserWrapper()
        result = wrapper.parse(_INCLUDE_LIB_SOURCE, str(lib_path))
        assert result.success, f"Parse failed: {result.errors}"

        reqs, _writes = extract_requirements_full(
            result.ast, str(lib_path), _INCLUDE_LIB_SOURCE
        )
        assert len(reqs) == 1
        assert reqs[0].file == str(lib_path)
        assert reqs[0].line == 8
