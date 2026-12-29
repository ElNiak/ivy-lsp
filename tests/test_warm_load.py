"""Tests for warm-loading index from persistent cache."""

import os
import sqlite3
from unittest.mock import MagicMock, patch

import pytest

from ivy_lsp.core.indexer.file_cache import FileCache, PersistentFileCache
from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
from ivy_lsp.core.parsing import fallback_scanner
from ivy_lsp.core.parsing.fallback_parser import FallbackOnlyParser
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.core.parsing.token_stream import reserved_words
from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.engine_code import running_engine


@pytest.fixture(autouse=True)
def engine(monkeypatch):
    """Tell this process it runs a pinned engine commit; a test may name another."""

    def told(commit):
        monkeypatch.setenv("IVY_ENGINE_MODE", "pinned")
        monkeypatch.setenv("IVY_ENGINE_COMMIT", commit)
        running_engine.cache_clear()

    told("a" * 40)
    yield told
    running_engine.cache_clear()


@pytest.fixture
def scanned(monkeypatch):
    """The names of the files the fast scan read, in place of the store."""
    names = []
    scan = fallback_scanner.fallback_scan

    def noting(source, filepath, *args, **kwargs):
        names.append(os.path.basename(filepath))
        return scan(source, filepath, *args, **kwargs)

    monkeypatch.setattr(fallback_scanner, "fallback_scan", noting)
    return names


class TestWarmLoad:
    def test_warm_load_skips_fallback_scan(self, tmp_path, scanned):
        f = tmp_path / "a.ivy"
        f.write_text("#lang ivy1.7\ntype t\n")

        parser = MagicMock()
        parser.parse.return_value = MagicMock(success=False, ast=None, errors=[])
        resolver = MagicMock()
        resolver.find_all_ivy_files.return_value = [str(f)]
        resolver.resolve.return_value = None

        # First run: cold index (populates persistent cache)
        idx1 = WorkspaceIndexer(
            str(tmp_path),
            parser,
            resolver,
            persistent_cache=True,
            cache_dir=str(tmp_path / ".cache"),
        )
        idx1.index_workspace()
        symbols_after_cold = idx1.get_symbols(str(f))
        assert len(symbols_after_cold) > 0
        idx1._cache.close()
        assert scanned == ["a.ivy"]

        # Second run: warm load (should use cache)
        idx2 = WorkspaceIndexer(
            str(tmp_path),
            parser,
            resolver,
            persistent_cache=True,
            cache_dir=str(tmp_path / ".cache"),
        )
        idx2.index_workspace()
        symbols_after_warm = idx2.get_symbols(str(f))
        assert symbols_after_warm == symbols_after_cold
        idx2._cache.close()
        assert scanned == ["a.ivy"]

    def test_persistent_false_uses_memory_cache(self, tmp_path):
        parser = MagicMock()
        parser.parse.return_value = MagicMock(success=False, ast=None, errors=[])
        resolver = MagicMock()
        resolver.find_all_ivy_files.return_value = []

        idx = WorkspaceIndexer(str(tmp_path), parser, resolver)

        assert isinstance(idx._cache, FileCache)


# With these the workspace has more files than the scan reads one after another,
# so it runs in threads.
_FILLERS = [f"filler{i}.ivy" for i in range(6)]


def _keep_time(path, text):
    before = os.stat(path)
    path.write_text(text)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


def _change(root):
    (root / "b.ivy").write_text("#lang ivy1.7\ntype b_two\naction b_act\n")
    return ["b.ivy"]


def _remove(root):
    (root / "b.ivy").unlink()
    return []


def _rename(root):
    (root / "b.ivy").rename(root / "d.ivy")
    return ["d.ivy"]


def _add_an_include(root):
    text = "#lang ivy1.7\ninclude b\ninclude c\ntype a_one\n"
    (root / "a.ivy").write_text(text)
    return ["a.ivy"]


def _edit_with_the_time_unchanged(root):
    _keep_time(root / "b.ivy", "#lang ivy1.7\ntype b_new\n")
    return ["b.ivy"]


def _nothing(root):
    return []


class _EditedWhileParsed(FallbackOnlyParser):
    """A parser during whose every parse *path* gets another text."""

    def __init__(self, path):
        self._path = path

    def parse(self, source, filename="<string>"):
        self._path.write_text("#lang ivy1.7\ntype b_three\n")
        return super().parse(source, filename)


class TestAWarmStartEqualsAColdOne:
    @pytest.fixture(params=[[], _FILLERS], ids=["3 files", "9 files"])
    def root(self, tmp_path, request):
        root = tmp_path / "ws"
        root.mkdir()
        (root / "a.ivy").write_text("#lang ivy1.7\ninclude b\ntype a_one\n")
        (root / "b.ivy").write_text("#lang ivy1.7\ntype b_one\n")
        (root / "c.ivy").write_text(
            "#lang ivy1.7\naction act\nbefore act {\n    require true\n}\n"
        )
        for name in request.param:
            (root / name).write_text(f"#lang ivy1.7\ntype {name[:-4]}\n")
        return root

    def _start(self, root, scanned, parser=None, then=None, **options):
        """One start's whole index, and the files it scanned.

        *parser* makes the parser from the resolver; *then* gets the indexer once
        the workspace is indexed.
        """
        del scanned[:]
        resolver = IncludeResolver(str(root))
        resolver.create_staging_directory()
        try:
            indexer = WorkspaceIndexer(
                str(root),
                parser(resolver) if parser else FallbackOnlyParser(),
                resolver,
                **options,
            )
            indexer.index_workspace()
            read = sorted(scanned)
            if then:
                then(indexer)
            files = sorted(root.glob("*.ivy"))
            graph = indexer.requirement_graph
            seen = {
                "symbols": sorted(repr(s) for s in indexer.lookup_all_symbols()),
                "rows": {f.name: indexer.get_symbols(str(f)) for f in files},
                "includes": {
                    f.name: sorted(
                        indexer.include_graph.get_transitive_includes(str(f))
                    )
                    for f in files
                },
                "requirements": sorted(repr(r) for r in graph.requirements.values()),
            }
            if options:
                indexer._cache.close()
        finally:
            resolver.cleanup_staging()
        return seen, read

    @pytest.mark.parametrize(
        "edit",
        [
            _nothing,
            _change,
            _remove,
            _rename,
            _add_an_include,
            _edit_with_the_time_unchanged,
        ],
        ids=lambda edit: edit.__name__.strip("_"),
    )
    def test_after_an_edit_between_the_two(self, root, tmp_path, scanned, edit):
        stored = {"persistent_cache": True, "cache_dir": str(tmp_path / "cache")}
        self._start(root, scanned, **stored)
        assert len(scanned) == len(list(root.iterdir()))
        edited = edit(root)

        warm, read_again = self._start(root, scanned, **stored)
        cold, _all = self._start(root, scanned)

        assert warm == cold
        assert read_again == edited

    def test_after_a_parsed_files_included_file_changed(self, root, tmp_path, scanned):
        """The parse's rows show the included file's module, which has changed."""
        module = "#lang ivy1.7\nmodule m = {{\n    action {}\n}}\n"
        (root / "a.ivy").write_text("#lang ivy1.7\ninclude b\ninstance x : m\n")
        (root / "b.ivy").write_text(module.format("go"))
        stored = {"persistent_cache": True, "cache_dir": str(tmp_path / "cache")}
        first, _all = self._start(
            root,
            scanned,
            parser=lambda r: IvyParserWrapper(resolve_callback=r.resolve),
            then=lambda ix: ix.deep_parse_on_demand(str(root / "a.ivy")),
            **stored,
        )
        assert "name='go'" in repr(first["rows"]["a.ivy"])
        (root / "b.ivy").write_text(module.format("stop"))

        warm, read_again = self._start(root, scanned, **stored)
        cold, _all = self._start(root, scanned)

        assert warm == cold
        assert read_again == ["a.ivy", "b.ivy"]

    def test_after_a_save_whose_file_changed_again_while_it_was_parsed(
        self, root, tmp_path, scanned
    ):
        """The parse's rows are of the text saved, not of the one now on disk."""
        path = root / "b.ivy"

        def save(indexer):
            path.write_text("#lang ivy1.7\ntype b_two\n")
            generation = indexer.next_reindex_generation(str(path))
            assert indexer.reindex_own_file(str(path), generation).written

        stored = {"persistent_cache": True, "cache_dir": str(tmp_path / "cache")}
        first, _all = self._start(
            root,
            scanned,
            parser=lambda _resolver: _EditedWhileParsed(path),
            then=save,
            **stored,
        )
        assert [s.name for s in first["rows"]["b.ivy"]] == ["b_two"]

        warm, _again = self._start(root, scanned, **stored)
        cold, _all = self._start(root, scanned)

        assert warm == cold
        assert [s.name for s in warm["rows"]["b.ivy"]] == ["b_three"]

    @pytest.mark.parametrize("parses", [1, 2])
    def test_a_parse_that_finds_no_entry_stores_no_empty_include_list(
        self, root, tmp_path, parses
    ):
        """An empty list would take the file's include edge from the next start.

        A second parse finds the entry the first one put in memory.
        """
        cache_dir = str(tmp_path / "cache")
        path = str(root / "a.ivy")
        resolver = IncludeResolver(str(root))
        resolver.create_staging_directory()
        try:
            for parse in (True, False):
                indexer = WorkspaceIndexer(
                    str(root),
                    IvyParserWrapper(resolve_callback=resolver.resolve),
                    resolver,
                    persistent_cache=True,
                    cache_dir=cache_dir,
                )
                indexer.index_workspace()
                included = indexer.include_graph.get_transitive_includes(path)
                assert [os.path.basename(f) for f in included] == ["b.ivy"]
                if parse:
                    indexer._cache.invalidate(path)
                    statuses = indexer.get_deep_index_progress()["file_statuses"]
                    for _ in range(parses):
                        statuses[path].deep_parse_attempted = False
                        assert indexer.deep_parse_on_demand(path)
                indexer._cache.close()
        finally:
            resolver.cleanup_staging()

    def test_after_an_engine_upgrade_every_file_is_read_again(
        self, root, tmp_path, scanned, engine
    ):
        stored = {"persistent_cache": True, "cache_dir": str(tmp_path / "cache")}
        self._start(root, scanned, **stored)
        engine("b" * 40)

        warm, read_again = self._start(root, scanned, **stored)
        cold, read_cold = self._start(root, scanned)

        assert warm == cold
        assert read_again == read_cold
        assert len(read_cold) == len(list(root.iterdir()))

    def test_after_an_edit_of_ivys_lexer_every_file_is_read_again(
        self, root, tmp_path, scanned, monkeypatch
    ):
        """The lexer no longer reserves ``type``, in its file and as loaded."""
        import ivy.ivy_lexer as ivy_lexer

        stored = {"persistent_cache": True, "cache_dir": str(tmp_path / "cache")}
        first, _all = self._start(root, scanned, **stored)
        reserved_words()  # Kept for the process: read before the word goes.
        with open(ivy_lexer.__spec__.origin, encoding="utf-8") as fh:
            source = fh.read()
        edited = tmp_path / "ivy_lexer.py"
        edited.write_text(source.replace("   'type' : 'TYPE',\n", ""))
        assert edited.read_text() != source
        monkeypatch.setattr(ivy_lexer.__spec__, "origin", str(edited))
        monkeypatch.delitem(ivy_lexer.all_reserved, "type")

        warm, read_again = self._start(root, scanned, **stored)
        cold, read_cold = self._start(root, scanned)

        assert cold["symbols"] != first["symbols"]
        assert warm == cold
        assert read_again == read_cold


class TestTheServerSettings:
    @pytest.fixture
    def settings(self, tmp_path, monkeypatch):
        """Set the two settings for one test, with the home folder moved away."""
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.delenv("IVY_LSP_PERSISTENT_CACHE", raising=False)
        monkeypatch.delenv("IVY_LSP_CACHE_DIR", raising=False)

        def set_them(on, cache_dir=None):
            if on is not None:
                monkeypatch.setenv("IVY_LSP_PERSISTENT_CACHE", on)
            if cache_dir is not None:
                monkeypatch.setenv("IVY_LSP_CACHE_DIR", str(cache_dir))
            reset_config()

        set_them(None)
        return set_them

    def _server_cache(self, tmp_path):
        """The file cache of a Language Server started on a one-file workspace."""
        from ivy_lsp.lsp.server import IvyLanguageServer

        root = tmp_path / "ws"
        root.mkdir()
        (root / "a.ivy").write_text("#lang ivy1.7\ntype t\n")
        resolver = IncludeResolver(str(root))
        resolver.create_staging_directory()
        server = IvyLanguageServer()
        server._parser = FallbackOnlyParser()
        try:
            with (
                patch.object(server, "make_progress_callback", return_value=None),
                patch.object(server, "window_log_message"),
                patch.object(server, "window_show_message"),
                patch.object(server, "_send_model_ready_notification"),
            ):
                assert server._create_indexer(str(root), resolver)
        finally:
            resolver.cleanup_staging()
        assert server._indexer.get_symbols(str(root / "a.ivy"))
        return server._indexer._cache

    @pytest.mark.parametrize("on", [None, "0"])
    def test_off_keeps_the_memory_cache_and_makes_no_folder(
        self, tmp_path, settings, on
    ):
        settings(on, tmp_path / "cache")
        assert type(self._server_cache(tmp_path)) is FileCache
        assert not (tmp_path / "cache").exists()
        assert not (tmp_path / "home").exists()

    def test_on_stores_in_the_named_folder(self, tmp_path, settings):
        settings("1", tmp_path / "cache")
        cache = self._server_cache(tmp_path)
        assert isinstance(cache, PersistentFileCache)
        cache.close()
        (path,) = (tmp_path / "cache").glob("*/index.db")
        db = sqlite3.connect(path)
        assert db.execute("SELECT count(*) FROM file_cache").fetchone() == (1,)
        db.close()
        assert not (tmp_path / "home").exists()

    def test_on_without_a_folder_stores_under_the_home_folder(self, tmp_path, settings):
        settings("1")
        self._server_cache(tmp_path).close()
        assert list((tmp_path / "home/.cache/ivy-lsp").glob("*/index.db"))

    def test_a_broken_folder_does_not_cost_the_server_its_indexer(
        self, tmp_path, settings, caplog
    ):
        (tmp_path / "cache").write_text("a file, not a folder")
        settings("1", tmp_path / "cache")
        cache = self._server_cache(tmp_path)
        (path,) = (tmp_path / "ws").glob("*.ivy")
        assert cache.get(str(path)) is not None
        warned = [r for r in caplog.records if r.name.endswith("file_cache")]
        assert len(warned) == 1
