"""Tests for include-callback results that must be loadable paths.

The MCP resolve callback (``McpServerState.make_resolve_callback`` and its
``ToolContext`` twin) serves two very different consumers:

  * structural lint, which only asks "does this include resolve at all?"
  * the Ivy parser, which is handed the result and must ``open()`` it

It used to answer the first question with the marker string
``"<stdlib>/<name>.ivy"``. That marker is truthy, so it satisfied lint while
suppressing the parser's own same-dir/stdlib search and then failing
``os.path.isfile``, aborting every parse at its first stdlib include. These
tests pin both halves of the repair: callbacks hand back real paths, and the
parser degrades to its built-in search rather than aborting when a callback
hands back something unopenable.

Also pins how far ``depends_on`` reaches in layered staging — two hops, an
emergent depth rather than a declared one — which governs how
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
    """The requirement graph must load files through the layer-aware resolver.

    ``build_mcp_model`` (semantic model) and ``build_requirement_graph`` once
    had *opposite* precedence: the former preferred ``resolver.resolve``, the
    latter preferred the lint callback. Because that callback resolves by
    basename and returns the first match in sort order, the two builders
    disagreed on 765 include sites in this workspace — quic tests loading APT
    variants, quic files loading bgp's ``random_value`` — which is the
    cross-protocol leakage ``_resolve_via_layers`` refuses fallback to prevent.
    """

    def test_requirement_graph_prefers_the_resolver(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When both are supplied, the parser is wired to ``resolver.resolve``."""
        from types import SimpleNamespace

        from ivy_lsp.mcp import model_builder

        captured: dict[str, Any] = {}

        class _SpyWrapper:
            def __init__(self, resolve_callback=None, stdlib_resolve_callback=None):
                captured["callback"] = resolve_callback
                captured["stdlib"] = stdlib_resolve_callback

        monkeypatch.setattr(model_builder, "IvyParserWrapper", _SpyWrapper)
        monkeypatch.setattr(model_builder, "tier1_available", lambda: True)

        model_builder.build_requirement_graph(
            root=str(tmp_path),
            ivy_files=[],
            resolver=SimpleNamespace(resolve=lambda name, frm: "FROM_RESOLVER"),
            include_paths=[],
            exclude_dirs=frozenset(),
            resolve_callback=lambda name, frm: "FROM_LINT_CALLBACK",
        )

        wired = captured.get("callback")
        assert wired is not None
        assert wired("anything", "anywhere") == "FROM_RESOLVER"

    def test_callback_is_used_when_there_is_no_resolver(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The callback remains the fallback for resolver-less callers."""
        from ivy_lsp.mcp import model_builder

        captured: dict[str, Any] = {}

        class _SpyWrapper:
            def __init__(self, resolve_callback=None, stdlib_resolve_callback=None):
                captured["callback"] = resolve_callback
                captured["stdlib"] = stdlib_resolve_callback

        monkeypatch.setattr(model_builder, "IvyParserWrapper", _SpyWrapper)
        monkeypatch.setattr(model_builder, "tier1_available", lambda: True)

        model_builder.build_requirement_graph(
            root=str(tmp_path),
            ivy_files=[],
            resolver=None,
            include_paths=[],
            exclude_dirs=frozenset(),
            resolve_callback=lambda name, frm: "FROM_LINT_CALLBACK",
        )

        wired = captured.get("callback")
        assert wired is not None
        assert wired("anything", "anywhere") == "FROM_LINT_CALLBACK"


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
