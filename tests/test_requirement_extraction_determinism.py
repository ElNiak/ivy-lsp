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
