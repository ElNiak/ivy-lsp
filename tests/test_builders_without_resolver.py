"""Both MCP model builders without an include resolver (Engine Landing 24, Task 2).

Map #9 ticket 29 ruling 4: the builders lose ``resolve_callback``. With no
resolver, tier 1 is not attempted and every file's record is ``not_attempted``
with the detail ``resolver_unavailable``; with no parser either, the parser
check runs first and the detail stays ``parser_unavailable``.
"""

from __future__ import annotations

import ast
import inspect
import logging

import pytest

from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.parsing import tiered_extractor
from ivy_lsp.core.semantic import model_builder as smb
from ivy_lsp.mcp import model_builder as mb

pytestmark = pytest.mark.unit

_SOURCE = "#lang ivy1.7\n\ntype t\nexport action send(x:t) = {\n    require true;\n}\n"
_NAMES = ["a.ivy", "b.ivy"]


def _workspace(tmp_path):
    for name in _NAMES:
        (tmp_path / name).write_text(_SOURCE)
    return str(tmp_path)


class _SpyWrapper:
    """Records every construction; a parse through it would be tier-1 work."""

    built: list[dict] = []

    def __init__(self, resolve_callback=None, stdlib_resolve_callback=None):
        type(self).built.append(
            {"callback": resolve_callback, "stdlib": stdlib_resolve_callback}
        )

    def parse(self, source, filename="<string>", timeout=None, holder=None):
        raise AssertionError("tier 1 must not be attempted")


@pytest.fixture
def spy_wrapper(monkeypatch):
    _SpyWrapper.built = []
    monkeypatch.setattr(mb, "IvyParserWrapper", _SpyWrapper)
    return _SpyWrapper


class _SpyExtractor(tiered_extractor.TieredExtractor):
    """The real extractor, recording the arguments the builder constructed it with."""

    built: list[dict] = []

    def __init__(self, resolve_callback=None, skip_tier1=False, holder=None):
        type(self).built.append(
            {"resolve_callback": resolve_callback, "skip_tier1": skip_tier1}
        )
        super().__init__(
            resolve_callback=resolve_callback, skip_tier1=skip_tier1, holder=holder
        )


@pytest.fixture
def spy_extractor(monkeypatch):
    _SpyExtractor.built = []
    monkeypatch.setattr(tiered_extractor, "TieredExtractor", _SpyExtractor)
    return _SpyExtractor


def _graph(root, resolver, records):
    return mb.build_requirement_graph(
        root=root,
        ivy_files=list(_NAMES),
        resolver=resolver,
        include_paths=[],
        exclude_dirs=frozenset(),
        file_records=records,
    )


def _semantic(root, resolver, records):
    return smb.build_semantic_model(
        root,
        lambda _r: list(_NAMES),
        include_resolver=resolver.resolve if resolver is not None else None,
        file_records=records,
    )


def _detail(records):
    return [(r.file, r.cause, r.detail) for r in records]


class TestNoResolverAttemptsNoTierOne:
    def test_graph_records_every_file_resolver_unavailable(
        self, tmp_path, monkeypatch, spy_wrapper
    ):
        monkeypatch.setattr(mb, "tier1_available", lambda: True)
        records: list = []
        graph = _graph(_workspace(tmp_path), None, records)

        assert graph is not None
        assert spy_wrapper.built == []
        assert _detail(records) == [
            (n, "not_attempted", "resolver_unavailable") for n in _NAMES
        ]

    def test_graph_warns_once_that_tier_one_was_not_attempted(
        self, tmp_path, monkeypatch, spy_wrapper, caplog
    ):
        monkeypatch.setattr(mb, "tier1_available", lambda: True)
        with caplog.at_level(logging.WARNING, logger=mb.__name__):
            _graph(_workspace(tmp_path), None, [])

        named = [
            r
            for r in caplog.records
            if r.levelno == logging.WARNING and "resolver_unavailable" in r.getMessage()
        ]
        assert len(named) == 1
        assert "tier 1" in named[0].getMessage()

    def test_graph_with_a_resolver_does_not_warn_about_one(
        self, tmp_path, monkeypatch, spy_wrapper, caplog
    ):
        monkeypatch.setattr(mb, "tier1_available", lambda: True)
        root = _workspace(tmp_path)
        resolver = IncludeResolver(workspace_root=root)
        with caplog.at_level(logging.WARNING, logger=mb.__name__):
            _graph(root, resolver, [])
        assert spy_wrapper.built == [
            {"callback": resolver.resolve, "stdlib": resolver.resolve_stdlib}
        ]
        assert "resolver_unavailable" not in caplog.text

    def test_semantic_builder_records_every_file_resolver_unavailable(
        self, tmp_path, monkeypatch, spy_extractor
    ):
        monkeypatch.setattr(tiered_extractor, "tier1_available", lambda: True)
        records: list = []
        assert _semantic(_workspace(tmp_path), None, records) is not None

        assert [b["skip_tier1"] for b in spy_extractor.built] == [True]
        assert spy_extractor.built[0]["resolve_callback"] is None
        assert _detail(records) == [
            (n, "not_attempted", "resolver_unavailable") for n in _NAMES
        ]

    def test_semantic_builder_warns_once_that_tier_one_was_not_attempted(
        self, tmp_path, monkeypatch, spy_extractor, caplog
    ):
        monkeypatch.setattr(tiered_extractor, "tier1_available", lambda: True)
        with caplog.at_level(logging.WARNING, logger=smb.__name__):
            _semantic(_workspace(tmp_path), None, [])

        named = [
            r
            for r in caplog.records
            if r.levelno == logging.WARNING
            and "resolver_unavailable" in r.getMessage()
            and "[MIL:" not in r.getMessage()
        ]
        assert len(named) == 1
        assert "tier 1" in named[0].getMessage()

    def test_semantic_builder_with_a_resolver_does_not_warn_about_one(
        self, tmp_path, monkeypatch, spy_extractor, caplog
    ):
        monkeypatch.setattr(tiered_extractor, "tier1_available", lambda: True)
        root = _workspace(tmp_path)
        with caplog.at_level(logging.WARNING, logger=smb.__name__):
            _semantic(root, IncludeResolver(workspace_root=root), [])
        assert "resolver_unavailable" not in caplog.text

    def test_semantic_builder_without_a_parser_does_not_blame_the_resolver(
        self, tmp_path, monkeypatch, spy_extractor, caplog
    ):
        monkeypatch.setattr(tiered_extractor, "tier1_available", lambda: False)
        with caplog.at_level(logging.WARNING, logger=smb.__name__):
            _semantic(_workspace(tmp_path), None, [])
        assert "resolver_unavailable" not in caplog.text

    def test_semantic_builder_with_a_resolver_does_not_skip_tier_one(
        self, tmp_path, monkeypatch, spy_extractor
    ):
        monkeypatch.setattr(tiered_extractor, "tier1_available", lambda: True)
        root = _workspace(tmp_path)
        resolver = IncludeResolver(workspace_root=root)
        _semantic(root, resolver, [])

        assert [b["skip_tier1"] for b in spy_extractor.built] == [False]
        assert spy_extractor.built[0]["resolve_callback"] == resolver.resolve


class TestParserCheckRunsFirst:
    def test_graph_with_neither_is_parser_unavailable(
        self, tmp_path, monkeypatch, spy_wrapper
    ):
        monkeypatch.setattr(mb, "tier1_available", lambda: False)
        records: list = []
        _graph(_workspace(tmp_path), None, records)
        assert _detail(records) == [
            (n, "not_attempted", "parser_unavailable") for n in _NAMES
        ]

    def test_semantic_builder_with_neither_is_parser_unavailable(
        self, tmp_path, monkeypatch, spy_extractor
    ):
        monkeypatch.setattr(tiered_extractor, "tier1_available", lambda: False)
        records: list = []
        _semantic(_workspace(tmp_path), None, records)
        assert _detail(records) == [
            (n, "not_attempted", "parser_unavailable") for n in _NAMES
        ]

    def test_graph_with_a_resolver_but_no_parser_is_parser_unavailable(
        self, tmp_path, monkeypatch, spy_wrapper
    ):
        monkeypatch.setattr(mb, "tier1_available", lambda: False)
        root = _workspace(tmp_path)
        records: list = []
        _graph(root, IncludeResolver(workspace_root=root), records)
        assert {r.detail for r in records} == {"parser_unavailable"}

    def test_semantic_builder_with_a_resolver_but_no_parser_is_parser_unavailable(
        self, tmp_path, monkeypatch, spy_extractor
    ):
        monkeypatch.setattr(tiered_extractor, "tier1_available", lambda: False)
        root = _workspace(tmp_path)
        records: list = []
        _semantic(root, IncludeResolver(workspace_root=root), records)
        assert {r.detail for r in records} == {"parser_unavailable"}


class TestResolveCallbackIsGone:
    def test_build_requirement_graph_rejects_the_parameter(self, tmp_path):
        with pytest.raises(TypeError, match="resolve_callback"):
            mb.build_requirement_graph(
                root=str(tmp_path),
                ivy_files=[],
                resolver=None,
                include_paths=[],
                exclude_dirs=frozenset(),
                resolve_callback=lambda n, f: None,
            )

    def test_build_mcp_model_rejects_the_parameter(self):
        with pytest.raises(TypeError, match="resolve_callback"):
            mb.build_mcp_model(
                workspace_context=None,
                root="/nonexistent",
                exclude_dirs=frozenset(),
                resolver=None,
                find_ivy_files_fn=lambda _r: [],
                resolve_callback=lambda n, f: None,
            )

    def test_rebuild_protocol_model_has_no_such_parameter(self):
        params = inspect.signature(mb._rebuild_protocol_model).parameters
        assert "resolve_callback" not in params


class TestTheBuildersTakeOnlyWhatTheyRead:
    @pytest.mark.parametrize("name", ["build_mcp_model", "build_requirement_graph"])
    def test_every_parameter_is_read(self, name):
        """A caller's value that a builder never reads is lost in silence."""
        builder = inspect.unwrap(getattr(mb, name))
        [function] = ast.parse(inspect.getsource(builder)).body
        read = {
            node.id
            for node in ast.walk(function)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
        }
        assert set(inspect.signature(builder).parameters) - read == set()

    @pytest.mark.parametrize(
        ("folders", "named"),
        [(["quic"], "include_paths=['quic']"), ([], "include_paths=(all)")],
        ids=["one-folder", "whole-root"],
    )
    def test_the_graphs_log_names_the_folders_the_files_come_from(
        self, tmp_path, caplog, folders, named
    ):
        with caplog.at_level(logging.INFO, logger=mb.logger.name):
            mb.build_requirement_graph(
                root=_workspace(tmp_path),
                ivy_files=_NAMES,
                resolver=None,
                include_paths=folders,
                exclude_dirs=(),
            )
        [line] = [m for m in caplog.messages if "discovered 2 .ivy files" in m]
        assert named in line


@pytest.fixture
def spy_build_semantic_model(monkeypatch):
    """Replace ``build_semantic_model`` where both wrappers import it from."""
    calls: list[dict] = []

    def _spy(**kwargs):
        calls.append(kwargs)
        return None

    monkeypatch.setattr(smb, "build_semantic_model", _spy)
    return calls


class TestWrappersHandOverTheResolversResolve:
    """Both wrappers pass ``resolver.resolve`` on, or ``None`` with no resolver.

    Dropping the argument silently turns every file into ``resolver_unavailable``
    (the semantic builder reads ``None`` as "no resolver in this process").
    """

    def _full_rebuild(self, resolver):
        return mb.build_mcp_model(
            workspace_context=None,
            root="/ws",
            exclude_dirs=frozenset(),
            resolver=resolver,
            find_ivy_files_fn=lambda _root: [],
        )

    def test_protocol_rebuild_passes_the_resolvers_resolve(
        self, tmp_path, spy_build_semantic_model
    ):
        resolver = IncludeResolver(str(tmp_path))

        mb._rebuild_protocol_model(str(tmp_path), ["a.ivy"], resolver, ())

        assert [c["include_resolver"] for c in spy_build_semantic_model] == [
            resolver.resolve
        ]

    def test_protocol_rebuild_without_a_resolver_passes_none(
        self, tmp_path, spy_build_semantic_model
    ):
        mb._rebuild_protocol_model(str(tmp_path), ["a.ivy"], None, ())

        assert [c["include_resolver"] for c in spy_build_semantic_model] == [None]

    def test_full_rebuild_passes_the_resolvers_resolve(
        self, tmp_path, spy_build_semantic_model
    ):
        resolver = IncludeResolver(str(tmp_path))

        self._full_rebuild(resolver)

        assert [c["include_resolver"] for c in spy_build_semantic_model] == [
            resolver.resolve
        ]

    def test_full_rebuild_without_a_resolver_passes_none(
        self, spy_build_semantic_model
    ):
        self._full_rebuild(None)

        assert [c["include_resolver"] for c in spy_build_semantic_model] == [None]
