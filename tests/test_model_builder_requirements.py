"""Tests for the MCP requirement graph's AST-aware live route.

Also covers the offline-index acceptance predicate. Task 5A:
``build_requirement_graph`` parses each file with the real Ivy
parser when Tier 1 is available, extracts requirements from the AST via
the ``extract_requirements(..., ast=...)`` dispatcher, and accepts a
cached offline graph only when its manifest proves it was built the same
way this process could build it. See ``ivy_lsp/mcp/model_builder.py``.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import ivy  # noqa: F401
import pytest

from ivy_lsp.core.workspace.context import StalenessInfo
from ivy_lsp.lsp.index_builder import INDEX_FORMAT_VERSION
from tests.helpers.unreadable_yaml import UNREADABLE_VALUES

# A minimal but syntactically valid Ivy module: one export action with a
# require statement wrapped across two physical lines (between "require"
# and the terminating ";"), reusing the shape of WRAPPED_REQUIRE_SOURCE in
# tests/test_requirement_extraction_determinism.py. Wrapping matters here
# because it is the concrete case that distinguishes the AST/lexer tiers
# from the regex fallback.
REQUIREMENT_SOURCE = """#lang ivy1.7

type t
interpret t -> int

export action send(x:t) = {
    require x >
        0;
}
"""


def _write_workspace(tmp_path):
    """Create a tmp_path workspace with one .ivy file; return its relative path."""
    (tmp_path / "reqtest.ivy").write_text(REQUIREMENT_SOURCE)
    return "reqtest.ivy"


def _resolver(tmp_path):
    """A real resolver over the workspace: a no-resolver build attempts no tier 1."""
    from ivy_lsp.core.indexer.include_resolver import IncludeResolver

    return IncludeResolver(workspace_root=str(tmp_path))


@pytest.mark.unit
class TestLiveRouteUsesAst:
    def test_ast_tier_when_parser_available(self, tmp_path):
        """(a) With the real parser, every node is stamped 'ast'."""
        from ivy_lsp.mcp.model_builder import build_requirement_graph

        rel = _write_workspace(tmp_path)
        graph = build_requirement_graph(
            root=str(tmp_path),
            ivy_files=[rel],
            resolver=_resolver(tmp_path),
            include_paths=[],
            exclude_dirs=frozenset(),
        )

        assert graph is not None
        assert graph.requirements, "expected at least one requirement node"
        for req in graph.requirements.values():
            assert req.extraction_tier == "ast"

    def test_parse_exception_falls_back_to_light_tier(self, tmp_path, monkeypatch):
        """(b) A parse exception must not escape and must fall back.

        A TimeoutError from the parser falls back to the light-mode tier
        for that file, not 'ast'.
        """
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
        from ivy_lsp.mcp.model_builder import build_requirement_graph

        def _raise(self, source, filename="<string>", timeout=None, holder=None):
            raise TimeoutError("simulated parser lock timeout")

        monkeypatch.setattr(IvyParserWrapper, "parse", _raise)

        rel = _write_workspace(tmp_path)
        graph = build_requirement_graph(
            root=str(tmp_path),
            ivy_files=[rel],
            resolver=_resolver(tmp_path),
            include_paths=[],
            exclude_dirs=frozenset(),
        )

        assert graph is not None
        assert graph.requirements, "expected at least one requirement node"
        for req in graph.requirements.values():
            assert req.extraction_tier != "ast"
            assert req.extraction_tier != ""

    def test_parse_exception_is_visible_in_the_warning_summary(
        self, tmp_path, monkeypatch, caplog
    ):
        """F3: a degraded-tier fallback is visible without debug logging.

        Parser-lock contention (or any other per-file parse exception)
        silently demoted a file to the light tier at DEBUG level, so a
        degraded run was invisible by default. The build's one WARNING
        summary carries it by cause and names the file; the per-file line
        is DEBUG.
        """
        import logging

        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
        from ivy_lsp.mcp.model_builder import build_requirement_graph

        def _raise(self, source, filename="<string>", timeout=None, holder=None):
            raise TimeoutError("simulated parser lock timeout")

        monkeypatch.setattr(IvyParserWrapper, "parse", _raise)

        rel = _write_workspace(tmp_path)
        with caplog.at_level(logging.DEBUG, logger="ivy_lsp.mcp.model_builder"):
            graph = build_requirement_graph(
                root=str(tmp_path),
                ivy_files=[rel],
                resolver=_resolver(tmp_path),
                include_paths=[],
                exclude_dirs=frozenset(),
            )

        assert graph is not None
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        matching = [
            r for r in warnings if rel in r.message and "lock_timeout 1" in r.message
        ]
        assert matching, (
            f"expected a WARNING naming {rel!r} and lock_timeout 1; "
            f"got: {[r.message for r in warnings]}"
        )
        per_file = [
            r
            for r in caplog.records
            if "degraded to tier" in r.message and "simulated" in r.message
        ]
        assert per_file and all(r.levelno == logging.DEBUG for r in per_file)

    def test_tier1_unavailable_skips_parse_entirely(self, tmp_path, monkeypatch):
        """(c) tier1_available() False means the parser is never invoked.

        Not even attempted and caught.
        """
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
        from ivy_lsp.mcp import model_builder

        def _must_not_be_called(
            self, source, filename="<string>", timeout=None, holder=None
        ):
            raise AssertionError("must not be called")

        monkeypatch.setattr(IvyParserWrapper, "parse", _must_not_be_called)
        monkeypatch.setattr(model_builder, "tier1_available", lambda: False)

        rel = _write_workspace(tmp_path)
        graph = model_builder.build_requirement_graph(
            root=str(tmp_path),
            ivy_files=[rel],
            resolver=None,
            include_paths=[],
            exclude_dirs=frozenset(),
        )

        assert graph is not None
        assert graph.requirements, "expected at least one requirement node"
        for req in graph.requirements.values():
            assert req.extraction_tier != "ast"


@pytest.mark.unit
class TestResolverParity:
    def test_resolver_dot_resolve_is_what_the_wrapper_receives(
        self, tmp_path, monkeypatch
    ):
        """(d) The parser wrapper is wired to ``resolver.resolve``."""
        from ivy_lsp.core.parsing import parser_session
        from ivy_lsp.mcp import model_builder

        monkeypatch.setattr(model_builder, "tier1_available", lambda: True)

        captured = {}
        real_init = parser_session.IvyParserWrapper.__init__

        def _record_init(self, resolve_callback=None, stdlib_resolve_callback=None):
            captured["resolve_callback"] = resolve_callback
            captured["stdlib_resolve_callback"] = stdlib_resolve_callback
            real_init(
                self,
                resolve_callback=resolve_callback,
                stdlib_resolve_callback=stdlib_resolve_callback,
            )

        monkeypatch.setattr(parser_session.IvyParserWrapper, "__init__", _record_init)

        def _bound_resolve(inc_name, from_file):
            return None

        resolver = SimpleNamespace(resolve=_bound_resolve)
        rel = _write_workspace(tmp_path)
        model_builder.build_requirement_graph(
            root=str(tmp_path),
            ivy_files=[rel],
            resolver=resolver,
            include_paths=[],
            exclude_dirs=frozenset(),
        )

        assert captured["resolve_callback"] is _bound_resolve


@pytest.mark.unit
class TestOfflineGraphIsAcceptable:
    def test_matching_manifest_accepted_when_tier1_here(self):
        from ivy_lsp.mcp.model_builder import _offline_graph_is_acceptable

        manifest = {
            "version": INDEX_FORMAT_VERSION,
            "default_parse_tier": "ast",
            "tier1_available": True,
        }
        assert (
            _offline_graph_is_acceptable(
                manifest, tier1_here=lambda: True, staleness_status="fresh"
            )
            is True
        )

    def test_lexer_default_tier_rejected_when_tier1_here(self):
        from ivy_lsp.mcp.model_builder import _offline_graph_is_acceptable

        manifest = {
            "version": INDEX_FORMAT_VERSION,
            "default_parse_tier": "lexer",
            "tier1_available": True,
        }
        assert (
            _offline_graph_is_acceptable(
                manifest, tier1_here=lambda: True, staleness_status="fresh"
            )
            is False
        )

    def test_builder_without_tier1_rejected_when_tier1_here(self):
        from ivy_lsp.mcp.model_builder import _offline_graph_is_acceptable

        manifest = {
            "version": INDEX_FORMAT_VERSION,
            "default_parse_tier": "ast",
            "tier1_available": False,
        }
        assert (
            _offline_graph_is_acceptable(
                manifest, tier1_here=lambda: True, staleness_status="fresh"
            )
            is False
        )

    def test_wrong_version_rejected_when_tier1_here(self):
        from ivy_lsp.mcp.model_builder import _offline_graph_is_acceptable

        manifest = {"version": 1, "default_parse_tier": "ast", "tier1_available": True}
        assert (
            _offline_graph_is_acceptable(
                manifest, tier1_here=lambda: True, staleness_status="fresh"
            )
            is False
        )

    @pytest.mark.parametrize(
        "manifest",
        [
            {"version": 1, "default_parse_tier": "ast", "tier1_available": True},
            {
                "version": INDEX_FORMAT_VERSION,
                "default_parse_tier": "lexer",
                "tier1_available": True,
            },
            {
                "version": INDEX_FORMAT_VERSION,
                "default_parse_tier": "ast",
                "tier1_available": False,
            },
        ],
    )
    def test_any_manifest_accepted_when_tier1_not_here(self, manifest):
        """The MCP process cannot do better than the pickle anyway."""
        from ivy_lsp.mcp.model_builder import _offline_graph_is_acceptable

        assert (
            _offline_graph_is_acceptable(
                manifest, tier1_here=lambda: False, staleness_status="fresh"
            )
            is True
        )

    @pytest.mark.parametrize("staleness_status", ["fresh", "stale_minor"])
    def test_matching_manifest_accepted_at_acceptable_staleness(self, staleness_status):
        from ivy_lsp.mcp.model_builder import _offline_graph_is_acceptable

        manifest = {
            "version": INDEX_FORMAT_VERSION,
            "default_parse_tier": "ast",
            "tier1_available": True,
        }
        assert (
            _offline_graph_is_acceptable(
                manifest, tier1_here=lambda: True, staleness_status=staleness_status
            )
            is True
        )

    def test_stale_major_rejected_even_with_matching_manifest(self):
        """F2: staleness is an independent gate, not folded into provenance.

        A provenance-valid manifest (would otherwise be accepted) must
        still be rejected once its source files have all changed.
        """
        from ivy_lsp.mcp.model_builder import _offline_graph_is_acceptable

        manifest = {
            "version": INDEX_FORMAT_VERSION,
            "default_parse_tier": "ast",
            "tier1_available": True,
        }
        assert (
            _offline_graph_is_acceptable(
                manifest, tier1_here=lambda: True, staleness_status="stale_major"
            )
            is False
        )

    def test_stale_major_rejected_even_when_tier1_not_here(self):
        """Staleness must gate the ``not tier1_here`` escape hatch too."""
        from ivy_lsp.mcp.model_builder import _offline_graph_is_acceptable

        manifest = {
            "version": 1,
            "default_parse_tier": "lexer",
            "tier1_available": False,
        }
        assert (
            _offline_graph_is_acceptable(
                manifest, tier1_here=lambda: False, staleness_status="stale_major"
            )
            is False
        )


@pytest.mark.unit
class TestOfflineRouteEndToEnd:
    def _fake_context(
        self,
        manifest,
        requirement_graph,
        index_dir="/fake/protocol-testing/p/.ivy-index",
        staleness_status="fresh",
    ):
        idx = SimpleNamespace(
            manifest=manifest,
            requirement_graph=requirement_graph,
            index_dir=index_dir,
            staleness=StalenessInfo(staleness_status, 0, 0),
        )
        return SimpleNamespace(
            has_index=lambda: True,
            protocol_indexes={"p": idx},
        )

    def test_acceptable_manifest_returns_cached_graph_without_reading_a_source(
        self, tmp_path, monkeypatch
    ):
        """(f) An acceptable cached graph is served without reading a source.

        The offline route merges every protocol into a fresh container, so
        the result is no longer the cached object itself. The ``_fail_open``
        guard below is what enforces the claim that matters here: an
        acceptable cache reads no source. This workspace has no RFC manifest,
        the one kind of file the route does read.
        """
        from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
        from ivy_lsp.mcp import model_builder

        monkeypatch.setattr(model_builder, "tier1_available", lambda: True)

        def _fail_open(*args, **kwargs):
            raise AssertionError("must not read a source for an acceptable cache")

        monkeypatch.setattr("builtins.open", _fail_open)

        # remap_paths() only touches in-memory paths (os.path.realpath), so
        # an empty ScopedRequirementModel exercises the "reads no source" claim
        # while still being a legitimate target for the F1 remap call below.
        sentinel = ScopedRequirementModel()
        manifest = {
            "version": INDEX_FORMAT_VERSION,
            "default_parse_tier": "ast",
            "tier1_available": True,
        }
        ctx = self._fake_context(manifest, sentinel)

        graph = model_builder.build_requirement_graph(
            root=str(tmp_path),
            ivy_files=[],
            resolver=None,
            include_paths=[],
            exclude_dirs=frozenset(),
            workspace_context=ctx,
        )

        assert graph is not None
        assert isinstance(graph, ScopedRequirementModel)
        assert graph.requirements == sentinel.requirements

    def test_accepted_offline_graph_is_remapped_to_absolute_paths(
        self, tmp_path, monkeypatch
    ):
        """F1: the accepted graph's node paths/ids are canonicalized to absolute form.

        ``IndexBuilder._build_models`` stores a relative ``file`` and ``id`` on
        every node of the graph that is pickled, and
        ``merge_stored_requirement_graphs`` makes them absolute. The
        live route below builds with absolute paths, so a caller looking for a
        file's requirements by its absolute path in an un-remapped cached graph
        would silently find nothing.
        """
        from ivy_lsp.core.analysis.requirement_graph import RequirementNode
        from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
        from ivy_lsp.mcp import model_builder

        monkeypatch.setattr(model_builder, "tier1_available", lambda: True)

        proto_dir = tmp_path / "protocol-testing" / "p"
        proto_dir.mkdir(parents=True)
        index_dir = str(proto_dir / ".ivy-index")

        graph = ScopedRequirementModel()
        graph.add_requirement(
            RequirementNode(
                id="reqtest.ivy:10",
                kind="require",
                formula_text="x > 0",
                line=10,
                start_col=0,
                file="reqtest.ivy",  # relative, as IndexBuilder stores it
                monitor_action="send",
                mixin_kind="before",
                extraction_tier="ast",
            )
        )

        manifest = {
            "version": INDEX_FORMAT_VERSION,
            "default_parse_tier": "ast",
            "tier1_available": True,
        }
        ctx = self._fake_context(manifest, graph, index_dir=index_dir)

        result = model_builder.build_requirement_graph(
            root=str(tmp_path),
            ivy_files=[],
            resolver=None,
            include_paths=[],
            exclude_dirs=frozenset(),
            workspace_context=ctx,
        )

        # Not `result is graph`: the route merges into a fresh container, so
        # this also pins that the remap survives the merge.
        abs_path = os.path.join(str(proto_dir), "reqtest.ivy")
        assert [(rid, r.id, r.file) for rid, r in result.requirements.items()] == [
            (f"{abs_path}:10", f"{abs_path}:10", abs_path)
        ]

    def test_unacceptable_manifest_falls_through_to_live_build(
        self, tmp_path, monkeypatch
    ):
        """(f) A --fast manifest with tier1_available here falls through.

        The live build runs for real rather than returning the stale
        cached graph.
        """
        from ivy_lsp.mcp import model_builder

        monkeypatch.setattr(model_builder, "tier1_available", lambda: True)

        sentinel = object()
        manifest = {
            "version": INDEX_FORMAT_VERSION,
            "default_parse_tier": "lexer",
            "tier1_available": True,
        }
        ctx = self._fake_context(manifest, sentinel)

        rel = _write_workspace(tmp_path)
        graph = model_builder.build_requirement_graph(
            root=str(tmp_path),
            ivy_files=[rel],
            resolver=None,
            include_paths=[],
            exclude_dirs=frozenset(),
            workspace_context=ctx,
        )

        assert graph is not None
        assert graph is not sentinel

    def test_stale_major_offline_graph_falls_through_to_live_build(
        self, tmp_path, monkeypatch
    ):
        """F2: a provenance-valid but stale_major cached graph is not served.

        Unlike test_unacceptable_manifest_falls_through_to_live_build (bad
        provenance), this manifest would otherwise pass every provenance
        check -- only staleness makes it unacceptable.
        """
        from ivy_lsp.mcp import model_builder

        monkeypatch.setattr(model_builder, "tier1_available", lambda: True)

        sentinel = object()
        manifest = {
            "version": INDEX_FORMAT_VERSION,
            "default_parse_tier": "ast",
            "tier1_available": True,
        }
        ctx = self._fake_context(manifest, sentinel, staleness_status="stale_major")

        rel = _write_workspace(tmp_path)
        graph = model_builder.build_requirement_graph(
            root=str(tmp_path),
            ivy_files=[rel],
            resolver=None,
            include_paths=[],
            exclude_dirs=frozenset(),
            workspace_context=ctx,
        )

        assert graph is not None
        assert graph is not sentinel
        assert graph.requirements

    @staticmethod
    def _graph_of(tmp_path, ctx, source):
        """Build the graph of the one source, as a server does for *ctx*."""
        from ivy_lsp.mcp import model_builder

        return model_builder.build_requirement_graph(
            root=str(tmp_path),
            ivy_files=[os.path.relpath(source, tmp_path)],
            resolver=None,
            include_paths=[],
            exclude_dirs=frozenset(),
            workspace_context=ctx,
        )

    def _workspace_with_a_manifest(self, tmp_path, stored_tier):
        """Write one source and one RFC manifest; return the context and source."""
        from ivy_lsp.core.analysis.requirement_graph import RequirementNode
        from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel

        proto_dir = tmp_path / "protocol-testing" / "p"
        proto_dir.mkdir(parents=True)
        (proto_dir / "p_requirements.yaml").write_text(
            'rfc: "RFC9000"\n'
            "requirements:\n"
            "  rfc9000:4.1:\n"
            '    text: "Senders MUST NOT send data in excess of a limit."\n'
            '    section: "4.1"\n'
            "    level: MUST\n"
        )
        source = proto_dir / "reqtest.ivy"
        source.write_text(
            "#lang ivy1.7\n"
            "before send(x:t) {\n"
            "    require x > 0;  # [rfc9000:4.1]\n"
            "}\n"
        )
        stored = ScopedRequirementModel()
        stored.add_requirement(
            RequirementNode(
                id="reqtest.ivy:3",
                kind="require",
                formula_text="x > 0",
                line=3,
                start_col=0,
                file="reqtest.ivy",  # relative, as a stored graph holds it
                monitor_action="send",
                mixin_kind="before",
                bracket_tags=["rfc9000:4.1"],
                extraction_tier="ast",
            )
        )
        manifest = {
            "version": INDEX_FORMAT_VERSION,
            "default_parse_tier": stored_tier,
            "tier1_available": True,
        }
        ctx = self._fake_context(
            manifest, stored, index_dir=str(proto_dir / ".ivy-index")
        )
        return ctx, source

    @pytest.mark.parametrize(
        ("stored_tier", "built_from"),
        [("ast", "stored_indexes"), ("lexer", "light_build")],
        ids=["offline", "live"],
    )
    def test_each_route_loads_the_manifests_and_wires_covers_once(
        self, tmp_path, monkeypatch, caplog, stored_tier, built_from
    ):
        """Both routes' graphs hold the manifests' RFC entries and COVERS edges.

        A stored graph holds no RFC entry, so the offline route has to load the
        manifests as the live one does, or its readers find no description.
        """
        from ivy_lsp.core.analysis.requirement_graph import EdgeType, RequirementGraph
        from ivy_lsp.mcp import model_builder

        monkeypatch.setattr(model_builder, "tier1_available", lambda: True)
        caplog.set_level("INFO", logger=model_builder.__name__)

        ctx, source = self._workspace_with_a_manifest(tmp_path, stored_tier)

        wirings = []
        wire = RequirementGraph.wire_coverage_edges

        def _recording_wire(graph, requirements=None):
            wirings.append(requirements)
            wire(graph, requirements)

        monkeypatch.setattr(RequirementGraph, "wire_coverage_edges", _recording_wire)

        graph = self._graph_of(tmp_path, ctx, source)

        assert graph.built_from == built_from
        assert set(graph.rfc_requirements) == {"rfc9000:4.1"}
        (req_id,) = graph.requirements
        covers = [edge for edge in graph.edges if edge[1] == EdgeType.COVERS]
        assert covers == [(req_id, EdgeType.COVERS, "rfc9000:4.1")]
        assert wirings == [None]
        assert "1 RFC requirements loaded from manifests" in caplog.text

    @pytest.mark.parametrize(
        ("stored_tier", "built_from"),
        [("ast", "stored_indexes"), ("lexer", "light_build")],
        ids=["offline", "live"],
    )
    @UNREADABLE_VALUES
    def test_a_manifest_that_cannot_be_read_is_left_out_alone(
        self, tmp_path, monkeypatch, caplog, value, stored_tier, built_from
    ):
        """The readable manifest beside it keeps its entry and its COVERS edge."""
        from ivy_lsp.core.analysis.requirement_graph import EdgeType
        from ivy_lsp.mcp import model_builder

        monkeypatch.setattr(model_builder, "tier1_available", lambda: True)
        ctx, source = self._workspace_with_a_manifest(tmp_path, stored_tier)
        bad = source.parent / "z_requirements.yaml"
        bad.write_bytes(b"requirements: " + value)

        graph = self._graph_of(tmp_path, ctx, source)

        assert graph.built_from == built_from
        assert set(graph.rfc_requirements) == {"rfc9000:4.1"}
        (req_id,) = graph.requirements
        covers = [edge for edge in graph.edges if edge[1] == EdgeType.COVERS]
        assert covers == [(req_id, EdgeType.COVERS, "rfc9000:4.1")]
        assert f"Failed to load manifest {bad}" in caplog.text

    def test_an_error_while_manifests_are_read_costs_the_stored_graph_nothing(
        self, tmp_path, monkeypatch, caplog
    ):
        """The stored graph is served as it was, and a WARNING says why.

        The manifest read before the error adds nothing either: its entry without
        the COVERS edges would read as an uncovered requirement.
        """
        from ivy_lsp.core.semantic import rfc_annotations
        from ivy_lsp.mcp import model_builder

        monkeypatch.setattr(model_builder, "tier1_available", lambda: True)
        ctx, source = self._workspace_with_a_manifest(tmp_path, "ast")
        (source.parent / "z_requirements.yaml").write_text("requirements: {}\n")
        load = rfc_annotations.load_requirement_manifest
        read = []

        def _fail_on_the_second(path):
            read.append(path)
            if len(read) == 2:
                raise RuntimeError("no manifest reader")
            return load(path)

        monkeypatch.setattr(
            rfc_annotations, "load_requirement_manifest", _fail_on_the_second
        )

        graph = self._graph_of(tmp_path, ctx, source)

        assert len(read) == 2
        assert graph.built_from == "stored_indexes"
        assert len(graph.requirements) == 1
        assert not graph.rfc_requirements
        assert "RFC manifests could not be loaded" in caplog.text
