"""A protocol's stored index keeps the standard library's declarations apart.

Ivy's parse of a protocol file places the declarations of every standard-library
file the protocol includes, and of every library module a protocol type
instantiates (``vector[t]``), in that library file. The index build stores
them apart from the protocol's own rows, once per protocol, under the library
file at the line Ivy's parse gives, and vouches for every library file of the
protocol's include closure. Only navigation reads them: go-to-definition,
hover and references resolve into them after the protocol's own declarations,
one location per distinct ``file:line``, and workspace symbols list them after
the protocol's own, with a cap of their own, marked ``library``. Nothing that
counts reads them, and a Language Server reads them from the loaded stored
index whichever way its start went.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import pytest

# Ivy's own parse places the library's declarations; without Ivy there are none.
pytest.importorskip("ivy")

from lsprotocol import types as lsp  # noqa: E402

from ivy_lsp.core.environment import ivy_stdlib_dir  # noqa: E402
from ivy_lsp.core.indexer.include_resolver import IncludeResolver  # noqa: E402
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer  # noqa: E402
from ivy_lsp.core.parsing.fallback_parser import FallbackOnlyParser  # noqa: E402
from ivy_lsp.core.parsing.tiered_extractor import tier1_available  # noqa: E402
from ivy_lsp.core.workspace.context import WorkspaceContext  # noqa: E402
from ivy_lsp.core.workspace.detection import (  # noqa: E402
    WorkspaceConfig,
    WorkspaceLayer,
)
from ivy_lsp.infra.config import reset_config  # noqa: E402
from ivy_lsp.infra.utils.hashing import file_sha256  # noqa: E402
from ivy_lsp.lsp.index_builder import IndexBuilder  # noqa: E402
from ivy_lsp.lsp.library_index import without_ivy_numbers  # noqa: E402
from ivy_lsp.lsp.navigation.definition import goto_definition  # noqa: E402
from ivy_lsp.lsp.navigation.hover import get_hover_info  # noqa: E402
from ivy_lsp.lsp.navigation.library_lookup import LibraryLookup  # noqa: E402
from ivy_lsp.lsp.navigation.references import find_references  # noqa: E402
from ivy_lsp.lsp.offline_index_loader import populate_from_offline_index  # noqa: E402
from ivy_lsp.lsp.workspace_symbols import (  # noqa: E402
    MAX_RESULTS,
    compute_workspace_symbols,
)
from ivy_lsp.mcp.model_builder import merge_stored_requirement_graphs  # noqa: E402

pytestmark = pytest.mark.unit

STDLIB = "ivy/include/1.7"
# collections.ivy includes these two, and they include nothing: the protocol
# includes only collections, so order.ivy is a second-level library file.
_LIBRARY = ("collections.ivy", "order.ivy", "collections_impl.ivy")
COLLECTIONS = f"../../{STDLIB}/collections.ivy"
ORDER = f"../../{STDLIB}/order.ivy"
IMPL = f"../../{STDLIB}/collections_impl.ivy"
# 1-based line 160 of collections.ivy is ``instantiate array(domain,range)``,
# the body of ``module vector(range)``: Ivy places every vector[X] expansion's
# ``append`` there, whatever X is.
_APPEND_LINE = 159

_LAYERS = [WorkspaceLayer(id="p", include_paths=["protocol-testing/p"], priority=1)]

# Both using files instantiate vector[t]; the second also vector[u]. Each
# writes it as a struct field's type, as quic's tls_record.ivy writes
# vector[extension], so Ivy places the expansion in collections.ivy. (Written
# in an action's body or as an individual's type, it is placed at that
# statement, in the using file, and is that file's own.)
_FILES = {
    "protocol-testing/p/p_types.ivy": "include collections\ntype t\ntype u\n",
    "protocol-testing/p/p_use_a.ivy": (
        "include p_types\ntype rec_a = struct {\n    fa : vector[t]\n}\n"
    ),
    "protocol-testing/p/p_use_b.ivy": (
        "include p_types\ntype rec_b = struct {\n"
        "    fb : vector[t],\n    fu : vector[u]\n}\n"
    ),
}
_OWN_APPEND = {
    "protocol-testing/p/p_own.ivy": "include p_types\naction append(x:t) = {}\n",
}
_ASKED = "    var w := va.append(x);"


@pytest.fixture(autouse=True)
def _fresh_config():
    reset_config()
    yield
    reset_config()


def _write(root: Path, files: Dict[str, str]) -> None:
    for relative, body in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#lang ivy1.7\n" + body)


def _config(root: Path) -> WorkspaceConfig:
    return WorkspaceConfig(
        workspace_root=str(root),
        detected_by="test",
        exclude_paths=["ivy"],
        workspace_layers=list(_LAYERS),
    )


def _p_dir(root: Path) -> Path:
    return root / "protocol-testing" / "p"


def _build(root: Path, force: bool = False) -> None:
    builder = IndexBuilder(str(root), _config(root), force=force)
    summary = builder.build_protocol(str(_p_dir(root)))
    assert summary["status"] == "ok", summary


def _stored(root: Path, name: str):
    with open(_p_dir(root) / ".ivy-index" / name) as fh:
        return json.load(fh)


def _library(root: Path) -> Dict[str, list]:
    return _stored(root, "library_declarations.json")


def _walk(rows: list, prefix: str = "") -> Iterator[Tuple[str, dict]]:
    for row in rows:
        name = row["name"]
        qualified = f"{prefix}.{name}" if prefix else name
        yield qualified, row
        yield from _walk(row.get("children") or [], qualified)


def _lines_of(rows: list, qualified: str) -> List[int]:
    return [row["range"][0] for name, row in _walk(rows) if name == qualified]


def _numberless(library: Dict[str, list]) -> Dict[str, list]:
    """The stored rows with the numbers Ivy's label counter gave them left out.

    Ivy numbers a monitor or a definition from one counter per process, so two
    builds in one process name the same declaration differently.
    """

    def strip(rows: list) -> list:
        return [
            {
                **row,
                "name": without_ivy_numbers(row["name"]),
                "children": strip(row.get("children") or []),
            }
            for row in rows
        ]

    return {path: strip(rows) for path, rows in library.items()}


def _context(root: Path) -> WorkspaceContext:
    context = WorkspaceContext(
        workspace_root=str(root),
        project_type="fallback",
        workspace_config=_config(root),
    )
    context.load_indexes()
    return context


def _server_resolver(root: Path) -> IncludeResolver:
    resolver = IncludeResolver(
        str(root),
        ivy_include_path=str(root / STDLIB),
        exclude_paths=["ivy"],
        workspace_layers=list(_LAYERS),
    )
    resolver.create_staging_directory()
    resolver.build_layered_staging()
    return resolver


def _stored_indexer(root: Path) -> WorkspaceIndexer:
    """An indexer filled as a Language Server's stored start fills it."""
    indexer = WorkspaceIndexer(str(root), FallbackOnlyParser(), _server_resolver(root))
    context = _context(root)
    merge = merge_stored_requirement_graphs(
        context.protocol_indexes, str(root), tier1_available()
    )
    assert merge.graph is not None, merge.skipped
    populate_from_offline_index(context, indexer, requirement_graph=merge.graph)
    return indexer


def _cold_indexer(root: Path) -> WorkspaceIndexer:
    indexer = WorkspaceIndexer(str(root), FallbackOnlyParser(), _server_resolver(root))
    indexer.index_workspace()
    return indexer


def _workspace(tmp_path: Path, monkeypatch, files: Dict[str, str]) -> Path:
    root = tmp_path.resolve() / "workspace"
    _write(root, files)
    real_library = Path(ivy_stdlib_dir())
    (root / STDLIB).mkdir(parents=True, exist_ok=True)
    for name in _LIBRARY:
        shutil.copyfile(real_library / name, root / STDLIB / name)
    monkeypatch.setattr(
        "ivy_lsp.core.indexer.include_resolver.ivy_stdlib_dir",
        lambda: str(root / STDLIB),
    )
    return root


@pytest.fixture
def built(tmp_path, monkeypatch):
    """P with two files instantiating vector[t], its stored index built."""
    root = _workspace(tmp_path, monkeypatch, _FILES)
    _build(root)
    return root


@pytest.fixture
def owned(tmp_path, monkeypatch):
    """As ``built``, and P declares an ``append`` of its own."""
    root = _workspace(tmp_path, monkeypatch, {**_FILES, **_OWN_APPEND})
    _build(root)
    return root


def _cache_hits(caplog) -> int:
    hits = [
        int(m.group(1))
        for r in caplog.records
        for m in [re.search(r"(\d+) from cache", r.getMessage())]
        if m
    ]
    assert hits, "the build logged no cache hit rate"
    return hits[-1]


# -- What is stored -----------------------------------------------------------


def test_an_expansion_is_stored_once_under_the_library_file_at_ivys_line(built):
    library = _library(built)

    assert COLLECTIONS in library
    assert set(library) <= {COLLECTIONS, ORDER, IMPL}
    rows = library[COLLECTIONS]
    t_lines = _lines_of(rows, "vector[t].append")
    u_lines = _lines_of(rows, "vector[u].append")
    # The action and its monitors' rows, all on Ivy's line.
    assert set(t_lines) == set(u_lines) == {_APPEND_LINE}
    # Two files instantiate vector[t], one vector[u]: each expansion is
    # stored once for the protocol, so neither has more rows than the other.
    assert len(t_lines) == len(u_lines)


def test_a_declaration_ivy_numbers_is_stored_once_for_every_parse_naming_it(built):
    rows = _library(built)[COLLECTIONS]

    # Each using file's parse numbers vector[t]'s ``after`` monitor of append
    # anew; the protocol stores it once.
    monitors = [
        name
        for name, _ in _walk(rows)
        if without_ivy_numbers(name) == "vector[t].spec.append[after]"
    ]
    assert len(monitors) == 1


def test_the_protocols_own_rows_hold_no_library_declaration(built):
    symbols = _stored(built, "symbols.json")

    assert set(symbols) == {"p_types.ivy", "p_use_a.ivy", "p_use_b.ivy"}
    # A using file keeps the bare vector[t] container Ivy locates nowhere, as
    # every file does today, and none of the expansion's members.
    own = [(name, row) for rows in symbols.values() for name, row in _walk(rows)]
    assert not [
        name
        for name, row in own
        if "vector[" in name and ("]." in name or row.get("children"))
    ]


def test_a_second_level_library_files_declarations_are_stored_and_vouched(built):
    library = _library(built)
    manifest = _stored(built, "manifest.json")

    assert library.get(ORDER)
    assert set(manifest["foreign_files"]) == {COLLECTIONS, ORDER, IMPL}
    for relative, entry in manifest["foreign_files"].items():
        path = os.path.normpath(os.path.join(str(_p_dir(built)), relative))
        assert entry["sha256"] == file_sha256(path)


def test_the_vouch_adds_no_include_edge(built):
    edges = _stored(built, "includes.json")

    assert edges == {
        "p_types.ivy": [COLLECTIONS],
        "p_use_a.ivy": ["p_types.ivy"],
        "p_use_b.ivy": ["p_types.ivy"],
    }


def test_nothing_that_counts_reads_library_declarations(built):
    symbols = _stored(built, "symbols.json")
    indexer = _stored_indexer(built)

    stats = indexer.get_stats()

    assert stats.symbol_count == sum(len(rows) for rows in symbols.values())
    assert stats.file_count == len(symbols)
    library_dir = str(built / STDLIB)
    assert not [
        s
        for s in indexer.lookup_all_symbols()
        if (s.file_path or "").startswith(library_dir)
    ]


# -- The build's cache --------------------------------------------------------


def test_an_incremental_build_stores_what_a_forced_build_stores(built, caplog):
    caplog.set_level(logging.INFO)
    _write(built, {"protocol-testing/p/p_use_b.ivy": "include p_types\ntype other\n"})

    _build(built)
    incremental = _library(built)
    assert _cache_hits(caplog) == 2
    _build(built, force=True)

    assert _numberless(incremental) == _numberless(_library(built))
    # vector[t] is still used by the cached file; vector[u] by no file.
    assert set(_lines_of(incremental[COLLECTIONS], "vector[t].append")) == {
        _APPEND_LINE
    }
    assert _lines_of(incremental[COLLECTIONS], "vector[u].append") == []


def test_an_expansion_no_file_uses_any_more_leaves_on_an_incremental_build(
    built, caplog
):
    caplog.set_level(logging.INFO)
    _write(
        built,
        {
            "protocol-testing/p/p_use_a.ivy": "include p_types\ntype other_a\n",
            "protocol-testing/p/p_use_b.ivy": "include p_types\ntype other_b\n",
        },
    )

    _build(built)

    assert _cache_hits(caplog) == 1
    rows = _library(built)[COLLECTIONS]
    assert not [name for name, _ in _walk(rows) if name.startswith("vector[")]


def test_a_changed_library_file_makes_every_file_reparse(built, caplog):
    caplog.set_level(logging.INFO)
    path = built / STDLIB / "collections.ivy"
    lines = path.read_text().split("\n")
    path.write_text("\n".join(lines[:1] + ["# one line more"] + lines[1:]))

    _build(built)

    assert _cache_hits(caplog) == 0
    rows = _library(built)[COLLECTIONS]
    assert set(_lines_of(rows, "vector[t].append")) == {_APPEND_LINE + 1}


def test_a_missing_contribution_record_makes_every_file_reparse(built, caplog):
    caplog.set_level(logging.INFO)
    before = _library(built)
    os.remove(_p_dir(built) / ".ivy-index" / "library_contributions.json")

    _build(built)

    assert _cache_hits(caplog) == 0
    assert _numberless(_library(built)) == _numberless(before)


# -- Navigation ---------------------------------------------------------------


def _ask(root: Path) -> Tuple[str, lsp.Position, List[str]]:
    filepath = str(_p_dir(root) / "p_use_a.ivy")
    return (
        filepath,
        lsp.Position(line=0, character=_ASKED.index("append") + 2),
        [_ASKED],
    )


def _where(location: lsp.Location) -> Tuple[str, int]:
    return os.path.basename(location.uri), location.range.start.line


def _as_list(result) -> List[lsp.Location]:
    if result is None:
        return []
    return result if isinstance(result, list) else [result]


def test_definition_answers_one_location_per_library_line(built):
    filepath, position, lines = _ask(built)

    result = goto_definition(
        _stored_indexer(built),
        filepath,
        position,
        lines,
        library=LibraryLookup(_context(built)),
    )

    # vector[t].append and vector[u].append both sit at collections.ivy:160.
    assert [_where(loc) for loc in _as_list(result)] == [
        ("collections.ivy", _APPEND_LINE)
    ]


def test_definition_lists_the_library_when_the_protocols_own_is_out_of_scope(owned):
    # p_use_a.ivy includes p_types and so collections, never p_own.ivy: the
    # library's append is in its file scope, P's own is not (engine-landing 392).
    filepath, position, lines = _ask(owned)

    result = goto_definition(
        _stored_indexer(owned),
        filepath,
        position,
        lines,
        library=LibraryLookup(_context(owned)),
    )

    assert [_where(loc) for loc in _as_list(result)] == [
        ("collections.ivy", _APPEND_LINE),
    ]


def test_definition_lists_the_protocols_own_in_scope_without_the_library(owned):
    _, position, lines = _ask(owned)

    result = goto_definition(
        _stored_indexer(owned),
        str(_p_dir(owned) / "p_own.ivy"),
        position,
        lines,
        library=LibraryLookup(_context(owned)),
    )

    assert [_where(loc) for loc in _as_list(result)] == [("p_own.ivy", 2)]


def test_a_live_start_reads_library_declarations_from_the_loaded_stored_index(
    built,
):
    filepath, position, lines = _ask(built)

    result = goto_definition(
        _cold_indexer(built),
        filepath,
        position,
        lines,
        library=LibraryLookup(_context(built)),
    )

    assert ("collections.ivy", _APPEND_LINE) in [
        _where(loc) for loc in _as_list(result)
    ]


def test_hover_reads_a_library_declaration_when_the_protocol_has_none(built):
    filepath, position, lines = _ask(built)

    hover = get_hover_info(
        _stored_indexer(built),
        filepath,
        position,
        lines,
        library=LibraryLookup(_context(built)),
    )

    assert hover is not None
    assert "collections.ivy" in hover.contents.value


def test_hover_reads_the_library_when_the_protocols_own_is_out_of_scope(owned):
    filepath, position, lines = _ask(owned)

    hover = get_hover_info(
        _stored_indexer(owned),
        filepath,
        position,
        lines,
        library=LibraryLookup(_context(owned)),
    )

    assert hover is not None
    assert "collections.ivy" in hover.contents.value
    assert "p_own.ivy" not in hover.contents.value


def test_hover_reads_the_protocols_own_declaration_in_scope_first(owned):
    _, position, lines = _ask(owned)

    hover = get_hover_info(
        _stored_indexer(owned),
        str(_p_dir(owned) / "p_own.ivy"),
        position,
        lines,
        library=LibraryLookup(_context(owned)),
    )

    assert hover is not None
    assert "collections.ivy" not in hover.contents.value


def test_references_add_the_library_declarations_after_the_text_matches(owned):
    filepath, position, lines = _ask(owned)
    indexer = _stored_indexer(owned)
    library = LibraryLookup(_context(owned))

    with_declarations = find_references(
        indexer, filepath, position, lines, True, library=library
    )
    without = find_references(
        indexer, filepath, position, lines, False, library=library
    )

    found = [_where(loc) for loc in with_declarations]
    assert found[-1] == ("collections.ivy", _APPEND_LINE)
    assert found.count(("collections.ivy", _APPEND_LINE)) == 1
    assert ("p_own.ivy", 2) in found[:-1]
    assert "collections.ivy" not in [name for name, _ in map(_where, without)]


def test_workspace_symbols_list_library_matches_after_the_protocols_own(owned):
    symbols = compute_workspace_symbols(
        _stored_indexer(owned),
        "append",
        str(_p_dir(owned) / "p_use_a.ivy"),
        None,
        library=LibraryLookup(_context(owned)),
    )

    marks = [s.container_name for s in symbols]
    first_library = marks.index("library")
    assert first_library >= 1
    assert all(mark != "library" for mark in marks[:first_library])
    assert all(mark == "library" for mark in marks[first_library:])
    library_names = {s.name for s in symbols[first_library:]}
    assert {"vector[t].append", "vector[u].append"} <= library_names
    assert all(
        os.path.basename(s.location.uri) in _LIBRARY for s in symbols[first_library:]
    )


def test_library_matches_keep_a_cap_of_their_own(tmp_path, monkeypatch):
    many = "".join(f"action append{i}(x:t) = {{}}\n" for i in range(MAX_RESULTS + 1))
    root = _workspace(
        tmp_path,
        monkeypatch,
        {**_FILES, "protocol-testing/p/p_many.ivy": "include p_types\n" + many},
    )
    _build(root)

    symbols = compute_workspace_symbols(
        _stored_indexer(root),
        "append",
        str(_p_dir(root) / "p_use_a.ivy"),
        None,
        library=LibraryLookup(_context(root)),
    )

    own = [s for s in symbols if s.container_name != "library"]
    library = [s for s in symbols if s.container_name == "library"]
    assert len(own) == MAX_RESULTS
    assert {"vector[t].append", "vector[u].append"} <= {s.name for s in library}
