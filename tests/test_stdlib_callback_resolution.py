"""Tests for include resolution that must hand back loadable paths.

There is one include chain, ``IncludeResolver.resolve``; the MCP resolve
callback (``McpServerState.make_resolve_callback`` and its ``ToolContext``
twin) is that method's own bound ``resolve`` or ``None``. Its answer serves
two very different consumers:

  * structural lint, which only asks "does this include resolve at all?"
  * the Ivy parser, which is handed the result and must ``open()`` it

An answer must therefore be a real, openable path (never a truthy marker such
as ``"<stdlib>/<name>.ivy"``, which satisfied lint while suppressing the
parser's own search and then failed ``os.path.isfile``). These tests pin the
resolver's stdlib answers as real paths, and the parser degrading to its
built-in search rather than aborting when a callback hands back something
unopenable. Both model builders load includes through that same ``resolve``
(and consult no callback when there is no resolver).

Also pins how far ``depends_on`` reaches in layered staging — the layer's whole
``depends_on`` closure and nothing outside it — which governs how
``.ivyworkspace`` must declare cross-protocol dependencies.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ivy_lsp.core.indexer.include_resolver import IncludeResolver

pytestmark = pytest.mark.unit

_SENTINEL = "network_implementation.ivy"


def _make_stdlib(root: Path) -> Path:
    """Build a panther_ivy-shaped checkout with a minimal stdlib.

    Returns the protocol directory to use as the resolver's workspace root.
    """
    inc = root / "ivy" / "include" / "1.7"
    inc.mkdir(parents=True)
    (inc / _SENTINEL).write_text("# stub network_implementation\n")
    (inc / "order.ivy").write_text("# stub order\n")

    proto_dir = root / "protocol-testing" / "myprotocol"
    proto_dir.mkdir(parents=True)
    return proto_dir


class TestResolveStdlibReturnsLoadablePath:
    """``resolve_stdlib`` is the callbacks' source of stdlib paths."""

    def test_known_module_resolves_to_an_existing_file(self, tmp_path: Path) -> None:
        """A stdlib module resolves to a path that can actually be opened.

        Regression for the ``<stdlib>/order.ivy`` marker: a truthy answer is
        not enough, because the parser opens whatever it is handed.
        """
        proto_dir = _make_stdlib(tmp_path)
        resolver = IncludeResolver(str(proto_dir))

        result = resolver.resolve_stdlib("order")

        assert result is not None
        assert Path(result).is_file()
        assert Path(result).name == "order.ivy"

    def test_unknown_module_returns_none(self, tmp_path: Path) -> None:
        """A name absent from the resolved stdlib returns None, not a path.

        The runtime stdlib *name set* is discovered from the installed ivy
        package while paths resolve against the workspace copy, so the two can
        disagree. When they do, the callback must fall through to its other
        tiers instead of asserting a path that does not exist.
        """
        proto_dir = _make_stdlib(tmp_path)
        resolver = IncludeResolver(str(proto_dir))

        assert resolver.resolve_stdlib("not_a_real_stdlib_module") is None


class TestParserFallsBackOnUnloadableCallbackResult:
    """The parser must not abort when a callback returns a non-file path."""

    def test_marker_result_falls_back_to_builtin_search(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A ``<stdlib>/…`` style marker degrades to the same-dir search.

        Before the repair this raised ``module helper.ivy not found`` even
        though ``helper.ivy`` sat next to the including file.
        """
        pytest.importorskip("ivy.ivy_parser")

        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        (tmp_path / "helper.ivy").write_text("#lang ivy1.7\ntype helper_t\n")
        main = tmp_path / "main.ivy"
        main.write_text("#lang ivy1.7\ninclude helper\n")

        def marker_callback(inc_name: str, from_file: str) -> str:
            return f"<stdlib>/{inc_name}.ivy"

        wrapper = IvyParserWrapper(resolve_callback=marker_callback)
        with caplog.at_level("WARNING"):
            result = wrapper.parse(main.read_text(), filename=str(main))

        assert (
            result.success is True
        ), f"parse failed: {[str(e) for e in result.errors]}"
        assert any(
            "non-file path" in record.message for record in caplog.records
        ), "the degradation must be logged, not silent"

    def test_none_result_still_falls_back(self, tmp_path: Path) -> None:
        """The pre-existing ``None`` path is unchanged by the repair."""
        pytest.importorskip("ivy.ivy_parser")

        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        (tmp_path / "helper.ivy").write_text("#lang ivy1.7\ntype helper_t\n")
        main = tmp_path / "main.ivy"
        main.write_text("#lang ivy1.7\ninclude helper\n")

        wrapper = IvyParserWrapper(resolve_callback=lambda n, f: None)
        result = wrapper.parse(main.read_text(), filename=str(main))

        assert (
            result.success is True
        ), f"parse failed: {[str(e) for e in result.errors]}"


class TestBothBuildersResolveIncludesIdentically:
    """Both builders load includes through the layer-aware resolver, or not at all.

    ``build_mcp_model`` (semantic model) and ``build_requirement_graph`` once
    had *opposite* precedence: the former preferred ``resolver.resolve``, the
    latter preferred the lint callback. Because that callback resolved by
    basename and returned the first match in sort order, the two builders
    disagreed on 765 include sites in this workspace — quic tests loading APT
    variants, quic files loading bgp's ``random_value`` — which is the
    cross-protocol leakage ``_resolve_via_layers`` refuses fallback to prevent.
    The callback fallback is gone: with no resolver neither builder attempts
    tier 1 (map #9 ticket 29, ruling 4).
    """

    @staticmethod
    def _spies(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[dict[str, Any]]]:
        """Replace both builders' tier-1 collaborators with constructor spies."""
        from ivy_lsp.core.parsing import tiered_extractor
        from ivy_lsp.mcp import model_builder

        built: dict[str, list[dict[str, Any]]] = {"wrapper": [], "extractor": []}

        class _SpyWrapper:
            def __init__(self, resolve_callback=None, stdlib_resolve_callback=None):
                built["wrapper"].append(
                    {"callback": resolve_callback, "stdlib": stdlib_resolve_callback}
                )

        class _SpyExtractor(tiered_extractor.TieredExtractor):
            def __init__(self, resolve_callback=None, skip_tier1=False, holder=None):
                built["extractor"].append(
                    {"callback": resolve_callback, "skip_tier1": skip_tier1}
                )
                super().__init__(
                    resolve_callback=resolve_callback,
                    skip_tier1=skip_tier1,
                    holder=holder,
                )

        monkeypatch.setattr(model_builder, "IvyParserWrapper", _SpyWrapper)
        monkeypatch.setattr(model_builder, "tier1_available", lambda: True)
        monkeypatch.setattr(tiered_extractor, "tier1_available", lambda: True)
        monkeypatch.setattr(tiered_extractor, "TieredExtractor", _SpyExtractor)
        return built

    def _build_both(self, tmp_path: Path, resolver: Any) -> list:
        from ivy_lsp.core.semantic.model_builder import build_semantic_model
        from ivy_lsp.mcp import model_builder

        (tmp_path / "m.ivy").write_text("#lang ivy1.7\n")
        records: list = []
        model_builder.build_requirement_graph(
            root=str(tmp_path),
            ivy_files=["m.ivy"],
            resolver=resolver,
            include_paths=[],
            exclude_dirs=frozenset(),
            file_records=records,
        )
        build_semantic_model(
            str(tmp_path),
            lambda _r: ["m.ivy"],
            include_resolver=resolver.resolve if resolver is not None else None,
            file_records=records,
        )
        return records

    def test_both_builders_load_includes_through_the_resolvers_resolve(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With a resolver, the parser and the extractor get ``resolver.resolve``."""
        built = self._spies(monkeypatch)
        resolver = IncludeResolver(workspace_root=str(tmp_path))

        self._build_both(tmp_path, resolver)

        assert built["wrapper"] == [
            {"callback": resolver.resolve, "stdlib": resolver.resolve_stdlib}
        ]
        assert built["extractor"] == [
            {"callback": resolver.resolve, "skip_tier1": False}
        ]

    def test_with_no_resolver_neither_builder_consults_any_callback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With none, no parser is built and every file says ``resolver_unavailable``."""
        built = self._spies(monkeypatch)

        records = self._build_both(tmp_path, None)

        assert built["wrapper"] == []
        assert built["extractor"] == [{"callback": None, "skip_tier1": True}]
        assert [(r.cause, r.detail) for r in records] == [
            ("not_attempted", "resolver_unavailable")
        ] * 2


class TestLayerDependsOnReachesTheWholeClosure:
    """``depends_on`` resolution reaches every layer in a layer's closure.

    ``build_layered_staging`` injects the whole ``depends_on`` closure
    (breadth-first, own > direct > transitive, first-wins; map #9 ticket 01
    ruling 1), so a layer resolves every layer it reaches through
    ``depends_on`` from its OWN staging directory. A layer outside its closure
    stays unreachable, because layered ``resolve()`` skips flat staging and the
    workspace root. These tests pin the boundary so it cannot drift silently in
    either direction.
    """

    _CHAIN = ("l1", "l2", "l3", "l4", "l5")

    @classmethod
    def _build(cls, tmp_path: Path):
        from ivy_lsp.core.workspace.detection import WorkspaceLayer

        for name in cls._CHAIN:
            layer_dir = tmp_path / name
            layer_dir.mkdir()
            (layer_dir / f"{name}_mod.ivy").write_text(f"# {name}\n")

        layers = [
            WorkspaceLayer(id="l1", include_paths=["l1"], priority=1),
            WorkspaceLayer(
                id="l2", include_paths=["l2"], priority=2, depends_on=["l1"]
            ),
            WorkspaceLayer(
                id="l3", include_paths=["l3"], priority=3, depends_on=["l2"]
            ),
            WorkspaceLayer(
                id="l4", include_paths=["l4"], priority=4, depends_on=["l3"]
            ),
            WorkspaceLayer(id="l5", include_paths=["l5"], priority=5),
        ]
        resolver = IncludeResolver(str(tmp_path), workspace_layers=layers)
        resolver.create_staging_directory()
        resolver.build_layered_staging()
        return resolver

    def _resolve_from(self, resolver, tmp_path: Path, module: str, layer: str):
        return resolver.resolve(module, str(tmp_path / layer / f"{layer}_mod.ivy"))

    def test_direct_dependency_is_reachable(self, tmp_path: Path) -> None:
        """One hop: ``l4`` reaches ``l3``, which it names in depends_on."""
        resolver = self._build(tmp_path)
        try:
            result = self._resolve_from(resolver, tmp_path, "l3_mod", "l4")
            assert result is not None
            assert Path(result).name == "l3_mod.ivy"
        finally:
            resolver.cleanup_staging()

    def test_grandparent_dependency_is_reachable(self, tmp_path: Path) -> None:
        """Two hops: ``l4`` reaches ``l2``, which is in ``l4``'s closure.

        ``l4`` never names ``l2``. It resolves because ``l2`` is injected into
        ``l4``'s own staging directory, no longer via ``l3``'s directory.
        """
        resolver = self._build(tmp_path)
        try:
            result = self._resolve_from(resolver, tmp_path, "l2_mod", "l4")
            assert result is not None
            assert Path(result).name == "l2_mod.ivy"
        finally:
            resolver.cleanup_staging()

    def test_great_grandparent_dependency_is_reachable(self, tmp_path: Path) -> None:
        """Three hops: ``l4`` reaches ``l1``, the far end of its closure."""
        resolver = self._build(tmp_path)
        try:
            result = self._resolve_from(resolver, tmp_path, "l1_mod", "l4")
            assert result is not None
            assert Path(result).name == "l1_mod.ivy"
        finally:
            resolver.cleanup_staging()

    def test_layer_outside_the_closure_is_not_reachable(self, tmp_path: Path) -> None:
        """``l5`` is in no dependency chain of ``l4``, so ``l5_mod`` is unreachable."""
        resolver = self._build(tmp_path)
        try:
            assert self._resolve_from(resolver, tmp_path, "l5_mod", "l4") is None
        finally:
            resolver.cleanup_staging()
