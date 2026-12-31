"""Tests for PersistentFileCache with SQLite backend."""

import importlib
import json
import logging
import os
import shutil
import sqlite3
import sys
import time

import pytest
from lsprotocol.types import SymbolKind

from ivy_lsp.core.indexer import file_cache
from ivy_lsp.core.indexer.file_cache import PersistentFileCache
from ivy_lsp.core.parsing.symbols import IncludeGraph, IvySymbol
from ivy_lsp.infra.engine_code import running_engine

_COMMIT = "a" * 40
_OTHER_COMMIT = "b" * 40


@pytest.fixture(autouse=True)
def engine(monkeypatch):
    """Tell this process which engine code it runs; a pinned commit to start with."""

    def told(mode="pinned", commit=_COMMIT, uncommitted="0"):
        values = {
            "IVY_ENGINE_MODE": mode,
            "IVY_ENGINE_COMMIT": commit,
            "IVY_ENGINE_UNCOMMITTED": uncommitted,
        }
        for name, value in values.items():
            if value is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, value)
        running_engine.cache_clear()

    told()
    yield told
    running_engine.cache_clear()


def _symbol(name, path):
    return IvySymbol(
        name=name, kind=SymbolKind.Variable, range=(0, 0, 0, 5), file_path=str(path)
    )


def _open(root):
    return PersistentFileCache(str(root), cache_dir=str(root / ".cache"))


def _warnings(caplog):
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno >= logging.WARNING and r.name.endswith("file_cache")
    ]


class TestPersistentFileCacheBasic:
    def test_put_and_get(self, tmp_path):
        f = tmp_path / "a.ivy"
        f.write_text("#lang ivy1.7\ntype t\n")
        sym = IvySymbol(
            name="t",
            kind=SymbolKind.Class,
            range=(1, 0, 1, 6),
            file_path=str(f),
        )
        cache = PersistentFileCache(str(tmp_path), cache_dir=str(tmp_path / ".cache"))
        cache.put(
            str(f), result=None, symbols=[sym], includes=["quic_types"], requirements=[]
        )
        entry = cache.get(str(f))
        assert entry is not None
        assert len(entry.symbols) == 1
        assert entry.symbols[0].name == "t"
        assert entry.includes == ["quic_types"]
        cache.close()

    def test_get_nonexistent_returns_none(self, tmp_path):
        cache = PersistentFileCache(str(tmp_path), cache_dir=str(tmp_path / ".cache"))
        assert cache.get(str(tmp_path / "nope.ivy")) is None
        cache.close()


class TestPersistentFileCachePersistence:
    def test_survives_new_instance(self, tmp_path):
        f = tmp_path / "a.ivy"
        f.write_text("v1")
        sym = IvySymbol(
            name="x",
            kind=SymbolKind.Variable,
            range=(0, 0, 0, 5),
            file_path=str(f),
        )
        cache1 = PersistentFileCache(str(tmp_path), cache_dir=str(tmp_path / ".cache"))
        cache1.put(str(f), result=None, symbols=[sym], includes=[], requirements=[])
        cache1.close()

        cache2 = PersistentFileCache(str(tmp_path), cache_dir=str(tmp_path / ".cache"))
        entry = cache2.get(str(f))
        assert entry is not None
        assert entry.symbols[0].name == "x"
        cache2.close()

    def test_stale_mtime_invalidates(self, tmp_path):
        f = tmp_path / "a.ivy"
        f.write_text("v1")
        cache = PersistentFileCache(str(tmp_path), cache_dir=str(tmp_path / ".cache"))
        cache.put(str(f), result=None, symbols=[], includes=[], requirements=[])
        time.sleep(0.05)
        f.write_text("v2")
        assert cache.get(str(f)) is None
        cache.close()


class TestPersistentFileCacheInvalidation:
    def test_invalidate_removes_entry(self, tmp_path):
        f = tmp_path / "a.ivy"
        f.write_text("v1")
        cache = PersistentFileCache(str(tmp_path), cache_dir=str(tmp_path / ".cache"))
        cache.put(str(f), result=None, symbols=[], includes=[], requirements=[])
        cache.invalidate(str(f))
        assert cache.get(str(f)) is None
        cache.close()

    def test_clear_all_removes_everything(self, tmp_path):
        files = []
        for i in range(5):
            f = tmp_path / f"{i}.ivy"
            f.write_text(f"v{i}")
            files.append(f)
        cache = PersistentFileCache(str(tmp_path), cache_dir=str(tmp_path / ".cache"))
        for f in files:
            cache.put(str(f), result=None, symbols=[], includes=[], requirements=[])
        cache.clear_all()
        for f in files:
            assert cache.get(str(f)) is None
        cache.close()


class TestAStoredEntryIsTrustedOnlyWhenContentAndEngineMatch:
    @staticmethod
    def _store(root):
        """Write a file under *root*, store one row for it, and return its path."""
        f = root / "a.ivy"
        f.write_text("v1")
        cache = _open(root)
        cache.put(
            str(f),
            result=None,
            symbols=[_symbol("x", f)],
            includes=["b"],
            requirements=[],
        )
        cache.close()
        return f

    @pytest.fixture
    def stored(self, tmp_path):
        """A file with one stored row, its cache closed."""
        return self._store(tmp_path)

    def _found(self, f):
        cache = _open(f.parent)
        try:
            return cache.get(str(f))
        finally:
            cache.close()

    def test_an_edit_that_keeps_the_modification_time_is_a_miss(self, stored):
        before = os.stat(stored)
        stored.write_text("v2")
        os.utime(stored, ns=(before.st_atime_ns, before.st_mtime_ns))
        assert os.stat(stored).st_mtime_ns == before.st_mtime_ns
        assert self._found(stored) is None

    def test_the_same_content_with_a_new_modification_time_is_a_hit(self, stored):
        os.utime(stored, (1, 1))
        entry = self._found(stored)
        assert entry is not None
        assert [s.name for s in entry.symbols] == ["x"]
        assert entry.includes == ["b"]
        assert entry.mtime == 1

    def test_a_row_of_another_engine_commit_is_a_miss(self, stored, engine):
        engine(commit=_OTHER_COMMIT)
        assert self._found(stored) is None
        engine()
        assert self._found(stored) is not None

    @pytest.mark.parametrize("module", ["ivy.ivy_lexer", "ivy.ivy_utils", "ply.lex"])
    def test_a_row_of_another_lexer_is_a_miss(self, tmp_path, monkeypatch, module):
        """The content of the lexer's files decides, not their modification time.

        An edit in a source checkout of Ivy leaves the package's version.
        """
        spec = importlib.import_module(module).__spec__
        lexer = tmp_path / "lexer.py"
        shutil.copyfile(spec.origin, lexer)
        monkeypatch.setattr(spec, "origin", str(lexer))
        source = lexer.read_bytes()
        before = os.stat(lexer)
        stored = self._store(tmp_path)

        lexer.write_bytes(source + b"# edited\n")
        os.utime(lexer, ns=(before.st_atime_ns, before.st_mtime_ns))
        assert os.stat(lexer).st_mtime_ns == before.st_mtime_ns
        assert self._found(stored) is None

        lexer.write_bytes(source)
        os.utime(lexer, (1, 1))
        assert self._found(stored) is not None

    def test_a_row_that_names_the_engine_commit_alone_is_a_miss(self, stored):
        """A row stored before its lexer was named, under this very commit."""
        (path,) = (stored.parent / ".cache").glob("*/index.db")
        db = sqlite3.connect(path)
        db.execute("UPDATE file_cache SET engine_commit = ?", (_COMMIT,))
        db.commit()
        db.close()
        assert self._found(stored) is None

    @pytest.mark.parametrize("why", ["not installed", "no file", "broken"])
    def test_a_lexer_that_cannot_be_read_keeps_to_memory_until_it_can(
        self, tmp_path, monkeypatch, caplog, why
    ):
        f = tmp_path / "a.ivy"
        f.write_text("v1")
        rows = ([_symbol("x", f)], [], [])
        with monkeypatch.context() as patch:
            if why == "not installed":
                patch.setitem(sys.modules, "ivy.ivy_lexer", None)
            elif why == "no file":
                spec = importlib.import_module("ivy.ivy_lexer").__spec__
                patch.setattr(spec, "origin", str(tmp_path / "gone.py"))
            else:
                # A loaded module with no spec: find_spec raises ValueError.
                lexer = importlib.import_module("ivy.ivy_lexer")
                patch.setattr(lexer, "__spec__", None)
            cache = _open(tmp_path)
        cache.put(str(f), None, *rows)
        assert cache.get(str(f)) is not None
        cache.close()
        (line,) = _warnings(caplog)
        assert "lexer" in line
        assert not (tmp_path / ".cache").exists()

        # The next start finds the lexer.
        assert self._found(f) is None
        cache = _open(tmp_path)
        cache.put(str(f), None, *rows)
        cache.close()
        assert self._found(f) is not None

    @pytest.mark.parametrize("mode", ["live-optin", "live-fallback"])
    def test_a_live_engine_with_nothing_uncommitted_is_trusted(
        self, stored, engine, mode
    ):
        engine(mode=mode)
        assert self._found(stored) is not None

    def test_a_pinned_engine_runs_none_of_the_uncommitted_files(self, stored, engine):
        engine(uncommitted="3")
        assert self._found(stored) is not None

    @pytest.mark.parametrize(
        "told",
        [
            {"mode": None},
            {"commit": None},
            {"mode": "live-optin", "commit": None},
            {"mode": "live-optin", "uncommitted": "1"},
            {"mode": "live-fallback", "uncommitted": "unknown"},
            {"mode": "live-optin", "uncommitted": None},
            {"mode": "another"},
        ],
        ids=lambda told: "-".join(f"{k}={v}" for k, v in told.items()),
    )
    def test_an_unidentified_engine_keeps_to_memory_and_says_so_once(
        self, tmp_path, engine, caplog, told
    ):
        """Unknown never equals unknown: such an engine stores no row either."""
        engine(**told)
        f = tmp_path / "a.ivy"
        f.write_text("v1")
        for _ in range(2):
            caplog.clear()
            cache = _open(tmp_path)
            assert cache.get(str(f)) is None
            cache.put(
                str(f),
                result=None,
                symbols=[_symbol("x", f)],
                includes=[],
                requirements=[],
            )
            assert cache.get(str(f)) is not None
            cache.close()
            (line,) = _warnings(caplog)
            assert "engine" in line
        assert not (tmp_path / ".cache").exists()

    @pytest.mark.parametrize("asked_again", [False, True])
    def test_a_file_changed_while_it_was_read_is_not_stored(
        self, tmp_path, asked_again
    ):
        """The rows are of the text the miss was about, not of the later one."""
        f = tmp_path / "a.ivy"
        f.write_text("v1")
        cache = _open(tmp_path)
        assert cache.get(str(f)) is None
        f.write_text("v2")
        if asked_again:
            assert cache.get(str(f)) is None
        cache.put(
            str(f), result=None, symbols=[_symbol("x", f)], includes=[], requirements=[]
        )
        cache.close()
        assert self._found(f) is None

    def test_a_file_refused_once_is_stored_by_the_next_scan(self, tmp_path):
        """A change while it was read costs one store, not every later one."""
        f = tmp_path / "a.ivy"
        f.write_text("v1")
        cache = _open(tmp_path)
        assert cache.get(str(f)) is None
        f.write_text("v2")
        cache.put(str(f), None, [_symbol("x", f)], [], [])
        cache.invalidate(str(f))
        assert cache.get(str(f)) is None
        cache.put(str(f), None, [_symbol("y", f)], [], [])
        cache.close()
        assert self._found(f) is not None

    # The parallel background parse puts its rows without a result.
    @pytest.mark.parametrize("result", ["a parse", None])
    def test_a_parses_rows_are_not_stored_and_take_the_stored_row_away(
        self, stored, result
    ):
        """They hold what the included files declare, which nothing here checks."""
        cache = _open(stored.parent)
        assert cache.get(str(stored)) is not None
        cache.put(str(stored), result, [_symbol("parsed", stored)], ["b"])
        entry = cache.get(str(stored))
        assert entry is not None
        assert [s.name for s in entry.symbols] == ["parsed"]
        cache.close()
        assert self._found(stored) is None

    def test_an_includers_stored_row_goes_when_its_included_file_changes(self, stored):
        included = stored.parent / "b.ivy"
        graph = IncludeGraph()
        graph.add_edge(str(stored), str(included))
        cache = _open(stored.parent)
        cache.invalidate_dependents(str(included), graph)
        cache.close()
        assert self._found(stored) is None

    def test_rows_put_without_an_include_list_are_not_stored(self, tmp_path):
        """No list is not an empty one: the next start would lose the includes."""
        f = tmp_path / "a.ivy"
        f.write_text("v1")
        cache = _open(tmp_path)
        cache.put(str(f), result=None, symbols=[_symbol("x", f)], requirements=[])
        assert cache.get(str(f)) is not None
        cache.close()
        assert self._found(f) is None

    def test_a_database_of_the_first_layout_is_replaced(self, tmp_path):
        f = tmp_path / "a.ivy"
        f.write_text("v1")
        _open(tmp_path).close()
        (path,) = (tmp_path / ".cache").glob("*/index.db")
        path.unlink()
        db = sqlite3.connect(path)
        db.execute("CREATE TABLE cache_meta (key TEXT PRIMARY KEY, value TEXT)")
        db.execute("INSERT INTO cache_meta VALUES ('schema_version', '1')")
        db.execute(
            "CREATE TABLE file_cache (filepath TEXT PRIMARY KEY, mtime REAL NOT NULL,"
            " symbols_json TEXT NOT NULL, includes_json TEXT NOT NULL,"
            " cached_at REAL NOT NULL)"
        )
        rows = json.dumps([_symbol("old", f).to_dict()])
        db.execute(
            "INSERT INTO file_cache VALUES (?, ?, ?, '[]', 0)",
            (str(f), os.path.getmtime(f), rows),
        )
        db.commit()
        db.close()

        cache = _open(tmp_path)
        assert cache.get(str(f)) is None
        cache.put(
            str(f),
            result=None,
            symbols=[_symbol("new", f)],
            includes=[],
            requirements=[],
        )
        cache.close()
        entry = self._found(f)
        assert entry is not None
        assert [s.name for s in entry.symbols] == ["new"]


class TestAPathThatIsNotUtf8:
    """Linux allows such a name; the database cannot take it as a key."""

    def test_the_file_stays_in_memory_and_the_others_are_stored(
        self, tmp_path, monkeypatch, caplog
    ):
        # Not made on disk, as macOS refuses the name: only what is read of it.
        odd = str(tmp_path / "\udcff.ivy")
        getmtime, digest = os.path.getmtime, file_cache.file_sha256
        monkeypatch.setattr(
            os.path, "getmtime", lambda p: 1.0 if p == odd else getmtime(p)
        )
        monkeypatch.setattr(
            file_cache, "file_sha256", lambda p: "d" if p == odd else digest(p)
        )
        plain = tmp_path / "a.ivy"
        plain.write_text("v1")
        graph = IncludeGraph()
        graph.add_edge(odd, str(plain))
        cache = _open(tmp_path)
        assert cache.get(odd) is None
        for requirements in ([], None):  # the scan's rows, then a parse's
            cache.put(odd, None, [_symbol("x", odd)], [], requirements)
            entry = cache.get(odd)
            assert entry is not None
            assert [s.name for s in entry.symbols] == ["x"]
        cache.invalidate_dependents(str(plain), graph)
        assert cache.get(odd) is None
        cache.invalidate(odd)

        cache.put(str(plain), None, [_symbol("y", plain)], [], [])
        cache.close()
        assert not _warnings(caplog)
        cache = _open(tmp_path)
        assert cache.get(str(plain)) is not None
        cache.close()

    def test_a_workspace_folder_of_such_a_name_has_a_store(self, tmp_path, caplog):
        cache = PersistentFileCache(
            str(tmp_path / "\udcff"), cache_dir=str(tmp_path / ".cache")
        )
        cache.close()
        assert list((tmp_path / ".cache").glob("*/index.db"))
        assert not _warnings(caplog)


class TestABrokenCacheFolderFallsBackToMemory:
    def _use(self, cache, f):
        """Every call a server makes on its cache, twice."""
        for _ in range(2):
            cache.put(
                str(f),
                result=None,
                symbols=[_symbol("x", f)],
                includes=[],
                requirements=[],
            )
            entry = cache.get(str(f))
            assert entry is not None
            assert [s.name for s in entry.symbols] == ["x"]
            cache.invalidate(str(f))
            assert cache.get(str(f)) is None
        cache.clear_all()
        cache.close()

    def test_a_folder_that_cannot_be_made(self, tmp_path, caplog):
        f = tmp_path / "a.ivy"
        f.write_text("v1")
        (tmp_path / ".cache").write_text("a file, not a folder")
        self._use(_open(tmp_path), f)
        (line,) = _warnings(caplog)
        assert str(tmp_path / ".cache") in line

    def test_a_folder_name_the_system_cannot_take(self, tmp_path, caplog):
        f = tmp_path / "a.ivy"
        f.write_text("v1")
        self._use(PersistentFileCache(str(tmp_path), cache_dir="/a\0b"), f)
        assert len(_warnings(caplog)) == 1

    @pytest.mark.skipif(os.geteuid() == 0, reason="root writes anywhere")
    def test_a_folder_that_cannot_be_written(self, tmp_path, caplog):
        f = tmp_path / "a.ivy"
        f.write_text("v1")
        (tmp_path / ".cache").mkdir(mode=0o500)
        self._use(_open(tmp_path), f)
        assert len(_warnings(caplog)) == 1

    @pytest.mark.skipif(os.geteuid() == 0, reason="root writes anywhere")
    def test_a_database_that_cannot_be_written(self, tmp_path, caplog):
        f = tmp_path / "a.ivy"
        f.write_text("v1")
        _open(tmp_path).close()
        (path,) = (tmp_path / ".cache").glob("*/index.db")
        path.chmod(0o400)
        path.parent.chmod(0o500)
        try:
            self._use(_open(tmp_path), f)
        finally:
            path.parent.chmod(0o700)
        assert len(_warnings(caplog)) == 1

    def test_a_file_that_is_no_database(self, tmp_path, caplog):
        f = tmp_path / "a.ivy"
        f.write_text("v1")
        _open(tmp_path).close()
        (path,) = (tmp_path / ".cache").glob("*/index.db")
        path.write_bytes(b"not a database" * 100)
        self._use(_open(tmp_path), f)
        assert len(_warnings(caplog)) == 1

    @pytest.mark.parametrize(
        "column,text",
        [
            ("symbols_json", "{"),
            ("symbols_json", "null"),
            ("symbols_json", '["x"]'),
            ("symbols_json", '[{"name": "x", "kind": 999, "range": [0, 0, 0, 1]}]'),
            ("includes_json", "{"),
            ("includes_json", "null"),
        ],
    )
    def test_a_row_that_cannot_be_read_is_a_miss(self, tmp_path, column, text):
        f = tmp_path / "a.ivy"
        f.write_text("v1")
        cache = _open(tmp_path)
        cache.put(
            str(f), result=None, symbols=[_symbol("x", f)], includes=[], requirements=[]
        )
        cache.close()
        (path,) = (tmp_path / ".cache").glob("*/index.db")
        db = sqlite3.connect(path)
        db.execute(f"UPDATE file_cache SET {column} = ?", (text,))
        db.commit()
        db.close()
        cache = _open(tmp_path)
        assert cache.get(str(f)) is None
        cache.close()

    # A scan asks the store before it puts anything there.
    @pytest.mark.parametrize("asked_first", [False, True])
    def test_a_table_that_goes_away_while_the_server_runs(
        self, tmp_path, caplog, asked_first
    ):
        f = tmp_path / "a.ivy"
        f.write_text("v1")
        cache = _open(tmp_path)
        (path,) = (tmp_path / ".cache").glob("*/index.db")
        db = sqlite3.connect(path)
        db.execute("DROP TABLE file_cache")
        db.commit()
        db.close()
        if asked_first:
            assert cache.get(str(f)) is None
        self._use(cache, f)
        assert len(_warnings(caplog)) == 1
