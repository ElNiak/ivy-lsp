"""A protocol's stored index keeps the standard library's declarations apart.

Ivy's parse of a protocol file places the declarations of every standard-library
file the protocol includes, and of every library module a protocol type
instantiates (``vector[t]``), in that library file. The index build stores
them apart from the protocol's own rows, once per protocol, under the library
file at the line Ivy's parse gives, and vouches for every library file of the
protocol's include closure. Navigation reads them: go-to-definition, hover and
references resolve into them after the protocol's own declarations, one
location per distinct ``file:line``, and workspace symbols list them after the
protocol's own, with a cap of their own, marked ``library``. The stored model's
module-copy step reads their ``module`` declarations, so a protocol file's copy
of a library module gives its body's calls, as the parser path does; no library
row becomes a node, and no library file's line is read as a copy. Nothing that
counts reads them, and a Language Server reads them from the loaded stored
index whichever way its start went.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import pickle
import re
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

# Ivy's own parse places the library's declarations; without Ivy there are none.
import ivy  # noqa: F401
import pytest
from lsprotocol import types as lsp

from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
from ivy_lsp.core.parsing.fallback_parser import FallbackOnlyParser
from ivy_lsp.core.parsing.reference_extraction import extract_copy_references
from ivy_lsp.core.parsing.symbols import IvySymbol
from ivy_lsp.core.semantic.edges import SemanticEdgeType
from ivy_lsp.core.semantic.model_builder import build_semantic_model
from ivy_lsp.core.semantic.nodes import SymbolNode
from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.utils.hashing import file_sha256
from ivy_lsp.lsp.library_index import without_ivy_numbers
from ivy_lsp.lsp.navigation.definition import goto_definition
from ivy_lsp.lsp.navigation.hover import get_hover_info
from ivy_lsp.lsp.navigation.library_lookup import LibraryLookup
from ivy_lsp.lsp.navigation.references import find_references
from ivy_lsp.lsp.workspace_symbols import MAX_RESULTS, compute_workspace_symbols
from tests.helpers.library_index import (
    APPEND_LINE,
    LIBRARY_FILES,
    P_LAYERS,
    VECTOR_USERS,
    build_library_index,
    library_context,
    library_workspace,
    p_folder,
    stored_indexer,
)
from tests.helpers.two_protocols import STDLIB, server_resolver, write_ivy_files

pytestmark = pytest.mark.unit

COLLECTIONS = f"../../{STDLIB}/collections.ivy"
ORDER = f"../../{STDLIB}/order.ivy"
IMPL = f"../../{STDLIB}/collections_impl.ivy"


_OWN_APPEND = {
    "protocol-testing/p/p_own.ivy": "include p_types\naction append(x:t) = {}\n",
}
# A variant's struct field instantiates vector[u], as quic's
# quic_transport_parameters.ivy:217-223 writes ``transport_parameters :
# vector[transport_parameter]``, and only a test file includes the holder. It is
# the protocol's only vector[u]: neither using file of ``VECTOR_USERS`` is here.
_VARIANT_HOLDER = {
    "protocol-testing/p/p_types.ivy": VECTOR_USERS["protocol-testing/p/p_types.ivy"],
    "protocol-testing/p/p_holder.ivy": (
        "include p_types\nobject holder = {\n"
        "    variant this of t = struct {\n        items : vector[u]\n    }\n}\n"
    ),
    "protocol-testing/p/p_tests/p_holder_test.ivy": "include p_holder\n",
}
_ASKED = "    var w := va.append(x);"


@pytest.fixture(autouse=True)
def _fresh_config():
    reset_config()
    yield
    reset_config()


def _stored(root: Path, name: str):
    with open(p_folder(root) / ".ivy-index" / name) as fh:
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


def _cold_indexer(root: Path) -> WorkspaceIndexer:
    indexer = WorkspaceIndexer(
        str(root), FallbackOnlyParser(), server_resolver(root, P_LAYERS)
    )
    indexer.index_workspace()
    return indexer


@pytest.fixture
def built(tmp_path, monkeypatch):
    """P with two files instantiating vector[t], its stored index built."""
    root = library_workspace(tmp_path, monkeypatch, VECTOR_USERS)
    build_library_index(root)
    return root


@pytest.fixture
def owned(tmp_path, monkeypatch):
    """As ``built``, and P declares an ``append`` of its own."""
    root = library_workspace(tmp_path, monkeypatch, {**VECTOR_USERS, **_OWN_APPEND})
    build_library_index(root)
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
    assert set(t_lines) == set(u_lines) == {APPEND_LINE}
    # Two files instantiate vector[t], one vector[u]: each expansion is
    # stored once for the protocol, so neither has more rows than the other.
    assert len(t_lines) == len(u_lines)


def test_an_autoinstance_in_a_variants_struct_field_keeps_its_members(
    tmp_path, monkeypatch
):
    """Engine-landing 414's R2: a regression pin, green on the base, not red first.

    The premise found that the stored library rows keep every member of the
    corpus's autoinstances (the user's ruling P6); this pins it for the corpus's
    shape, a ``vector`` field of a ``variant this`` struct reached from a test file.
    """
    root = library_workspace(tmp_path, monkeypatch, _VARIANT_HOLDER)
    build_library_index(root)

    rows = _library(root)[COLLECTIONS]
    assert set(_lines_of(rows, "vector[u].append")) == {APPEND_LINE}
    # The control: no other file instantiates a vector.
    assert not _lines_of(rows, "vector[t].append")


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
        path = os.path.normpath(os.path.join(str(p_folder(built)), relative))
        assert entry["sha256"] == file_sha256(path)


def test_a_stored_row_names_its_file_from_the_protocols_folder(built):
    """Every row, a nested one too, holds the path its artifact keys it under."""
    for artifact in (_library(built), _stored(built, "symbols.json")):
        for path, rows in artifact.items():
            assert {row["file_path"] for _, row in _walk(rows)} == {path}


def test_the_vouch_adds_no_include_edge(built):
    edges = _stored(built, "includes.json")

    assert edges == {
        "p_types.ivy": [COLLECTIONS],
        "p_use_a.ivy": ["p_types.ivy"],
        "p_use_b.ivy": ["p_types.ivy"],
    }


def test_nothing_that_counts_reads_library_declarations(built):
    symbols = _stored(built, "symbols.json")
    indexer = stored_indexer(built)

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
    write_ivy_files(
        built, {"protocol-testing/p/p_use_b.ivy": "include p_types\ntype other\n"}
    )

    build_library_index(built)
    incremental = _library(built)
    assert _cache_hits(caplog) == 2
    build_library_index(built, force=True)

    assert _numberless(incremental) == _numberless(_library(built))
    # vector[t] is still used by the cached file; vector[u] by no file.
    assert set(_lines_of(incremental[COLLECTIONS], "vector[t].append")) == {APPEND_LINE}
    assert _lines_of(incremental[COLLECTIONS], "vector[u].append") == []


def test_an_expansion_no_file_uses_any_more_leaves_on_an_incremental_build(
    built, caplog
):
    caplog.set_level(logging.INFO)
    write_ivy_files(
        built,
        {
            "protocol-testing/p/p_use_a.ivy": "include p_types\ntype other_a\n",
            "protocol-testing/p/p_use_b.ivy": "include p_types\ntype other_b\n",
        },
    )

    build_library_index(built)

    assert _cache_hits(caplog) == 1
    rows = _library(built)[COLLECTIONS]
    assert not [name for name, _ in _walk(rows) if name.startswith("vector[")]


def test_a_changed_library_file_makes_every_file_reparse(built, caplog):
    caplog.set_level(logging.INFO)
    path = built / STDLIB / "collections.ivy"
    lines = path.read_text().split("\n")
    path.write_text("\n".join(lines[:1] + ["# one line more"] + lines[1:]))

    build_library_index(built)

    assert _cache_hits(caplog) == 0
    rows = _library(built)[COLLECTIONS]
    assert set(_lines_of(rows, "vector[t].append")) == {APPEND_LINE + 1}


def test_a_missing_contribution_record_makes_every_file_reparse(built, caplog):
    caplog.set_level(logging.INFO)
    before = _library(built)
    os.remove(p_folder(built) / ".ivy-index" / "library_contributions.json")

    build_library_index(built)

    assert _cache_hits(caplog) == 0
    assert _numberless(_library(built)) == _numberless(before)


# -- Navigation ---------------------------------------------------------------


def _ask(root: Path) -> Tuple[str, lsp.Position, List[str]]:
    filepath = str(p_folder(root) / "p_use_a.ivy")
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
        stored_indexer(built),
        filepath,
        position,
        lines,
        library=LibraryLookup(library_context(built)),
    )

    # vector[t].append and vector[u].append both sit at collections.ivy:160.
    assert [_where(loc) for loc in _as_list(result)] == [
        ("collections.ivy", APPEND_LINE)
    ]


def test_definition_lists_the_library_when_the_protocols_own_is_out_of_scope(owned):
    # p_use_a.ivy includes p_types and so collections, never p_own.ivy: the
    # library's append is in its file scope, P's own is not (engine-landing 392).
    filepath, position, lines = _ask(owned)

    result = goto_definition(
        stored_indexer(owned),
        filepath,
        position,
        lines,
        library=LibraryLookup(library_context(owned)),
    )

    assert [_where(loc) for loc in _as_list(result)] == [
        ("collections.ivy", APPEND_LINE),
    ]


def test_definition_lists_the_protocols_own_in_scope_without_the_library(owned):
    _, position, lines = _ask(owned)

    result = goto_definition(
        stored_indexer(owned),
        str(p_folder(owned) / "p_own.ivy"),
        position,
        lines,
        library=LibraryLookup(library_context(owned)),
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
        library=LibraryLookup(library_context(built)),
    )

    assert ("collections.ivy", APPEND_LINE) in [_where(loc) for loc in _as_list(result)]


def test_hover_reads_a_library_declaration_when_the_protocol_has_none(built):
    filepath, position, lines = _ask(built)

    hover = get_hover_info(
        stored_indexer(built),
        filepath,
        position,
        lines,
        library=LibraryLookup(library_context(built)),
    )

    assert hover is not None
    assert "collections.ivy" in hover.contents.value


def test_hover_reads_the_library_when_the_protocols_own_is_out_of_scope(owned):
    filepath, position, lines = _ask(owned)

    hover = get_hover_info(
        stored_indexer(owned),
        filepath,
        position,
        lines,
        library=LibraryLookup(library_context(owned)),
    )

    assert hover is not None
    assert "collections.ivy" in hover.contents.value
    assert "p_own.ivy" not in hover.contents.value


def test_hover_reads_the_protocols_own_declaration_in_scope_first(owned):
    _, position, lines = _ask(owned)

    hover = get_hover_info(
        stored_indexer(owned),
        str(p_folder(owned) / "p_own.ivy"),
        position,
        lines,
        library=LibraryLookup(library_context(owned)),
    )

    assert hover is not None
    assert "collections.ivy" not in hover.contents.value


def test_references_add_the_library_declarations_after_the_text_matches(owned):
    filepath, position, lines = _ask(owned)
    indexer = stored_indexer(owned)
    library = LibraryLookup(library_context(owned))

    with_declarations = find_references(
        indexer, filepath, position, lines, True, library=library
    )
    without = find_references(
        indexer, filepath, position, lines, False, library=library
    )

    found = [_where(loc) for loc in with_declarations]
    assert found[-1] == ("collections.ivy", APPEND_LINE)
    assert found.count(("collections.ivy", APPEND_LINE)) == 1
    assert ("p_own.ivy", 2) in found[:-1]
    assert "collections.ivy" not in [name for name, _ in map(_where, without)]


def test_workspace_symbols_list_library_matches_after_the_protocols_own(owned):
    symbols = compute_workspace_symbols(
        stored_indexer(owned),
        "append",
        str(p_folder(owned) / "p_use_a.ivy"),
        None,
        library=LibraryLookup(library_context(owned)),
    )

    marks = [s.container_name for s in symbols]
    first_library = marks.index("library")
    assert first_library >= 1
    assert all(mark != "library" for mark in marks[:first_library])
    assert all(mark == "library" for mark in marks[first_library:])
    library_names = {s.name for s in symbols[first_library:]}
    assert {"vector[t].append", "vector[u].append"} <= library_names
    assert all(
        os.path.basename(s.location.uri) in LIBRARY_FILES
        for s in symbols[first_library:]
    )


def test_library_matches_keep_a_cap_of_their_own(tmp_path, monkeypatch):
    many = "".join(f"action append{i}(x:t) = {{}}\n" for i in range(MAX_RESULTS + 1))
    root = library_workspace(
        tmp_path,
        monkeypatch,
        {**VECTOR_USERS, "protocol-testing/p/p_many.ivy": "include p_types\n" + many},
    )
    build_library_index(root)

    symbols = compute_workspace_symbols(
        stored_indexer(root),
        "append",
        str(p_folder(root) / "p_use_a.ivy"),
        None,
        library=LibraryLookup(library_context(root)),
    )

    own = [s for s in symbols if s.container_name != "library"]
    library = [s for s in symbols if s.container_name == "library"]
    assert len(own) == MAX_RESULTS
    assert {"vector[t].append", "vector[u].append"} <= {s.name for s in library}


# -- Calls in a library module's body -----------------------------------------

# A library module with the network shims' shape (udp_impl.ivy:15,
# network_implementation.ivy:15): a host parameter; module-level ``header`` and
# ``impl`` native blocks holding C++ braces; a parameterized object with a
# nested empty object, ``member`` and ``init`` native blocks naming members in
# backticks, and a handler calling its sibling action (as handle_accept calls
# show_handle_accept) and the module-level, bodiless callback; module-level
# actions calling the object's members, ``me`` a formal of one
# (network_implementation.ivy:1261) as it is the object's parameter; and
# ``attribute test = impl``, which the build stores as a copy-qualified row
# under the library file, at its line inside the module's body.
_SHIM_FILE = f"{STDLIB}/shim_impl.ivy"
SHIM = f"../../{_SHIM_FILE}"
_SHIM = """
module shim_impl(host) = {

    type socket

<<< header
    class shim_callbacks;
    struct shim_config { int port; };
>>>

<<< impl
    struct shim_callbacks {
        int fd;
        void run() { if (fd > 0) { fd = 0; } }
    };
>>>

    object impl(me:host) = {

        object cb = {}

        <<< member
            shim_callbacks *`cb`;
        >>>

        <<< init
            `cb` = new shim_callbacks(`handle_recv`);
        >>>

        action handle_recv(s:socket) = {
            call show_handle_recv(s);
            call recv(me,s)
        }

        action show_handle_recv(s:socket) = {
        }

        action open(x:bool) returns (s:socket) = {
            <<< impure
            { int fd = 0; if (fd) { fd = 1; } }
            >>>
        }
    }

    action open(me:host,x:bool) returns (s:socket) = {
        s := impl.open(me,x)
    }

    action close(me:host,s:socket) = {
        call impl.show_handle_recv(me,s)
    }

    action recv(me:host,s:socket)

    trusted isolate iso = this

    attribute test = impl
}
"""
_NET = "include shim_impl\ntype node\ninstance net : shim_impl(node)\n"
_SHIM_NET = {_SHIM_FILE: _SHIM, "protocol-testing/p/p_net.ivy": _NET}
_SHIM_TWO = {
    _SHIM_FILE: _SHIM,
    "protocol-testing/p/p_a.ivy": "include shim_impl\ntype node\n"
    "instance a : shim_impl(node)\n",
    "protocol-testing/p/p_b.ivy": "include shim_impl\ntype peer\n"
    "instance b : shim_impl(peer)\n",
}


def _net_call(source: str, target: str):
    return ((source, "p_net.ivy"), (target, "p_net.ivy"))


# The copy's calls, as Ivy's parser gives them.
_SHIM_EDGES = {
    _net_call("net.impl.handle_recv", "net.impl.show_handle_recv"),
    _net_call("net.impl.handle_recv", "net.recv"),
    _net_call("net.open", "net.impl.open"),
    _net_call("net.close", "net.impl.show_handle_recv"),
}

# A protocol file declares a module of the library module's name, with another
# body, and the instance file includes it; the test's closure holds the library
# file too, through another protocol file, so the instance file's File scope
# holds both declarations.
_OWN_SHIM = """
module shim_impl(host) = {
    action own_recv(me:host)
    action go(me:host) = {
        call own_recv(me)
    }
}
"""
_PROTOCOL_AND_LIBRARY = {
    _SHIM_FILE: _SHIM,
    "protocol-testing/p/p_own.ivy": _OWN_SHIM,
    "protocol-testing/p/p_inst.ivy": "include p_own\ntype node\n"
    "instance net : shim_impl(node)\n",
    "protocol-testing/p/p_other.ivy": "include shim_impl\ntype peer\n",
    "protocol-testing/p/p_tests/p_go_test.ivy": "include p_inst\ninclude p_other\n"
    "export net.go\n",
}

# One module name declared by two library files with other bodies, as tls.ivy
# and tls_msg.ivy both declare tls_intf. Each is stored, as a protocol file
# includes each; the test's closure, the instance file's File scope, holds only
# dup_a.ivy.
_DUP_A = """
module dup_intf(host) = {
    action recv_a(me:host)
    action go(me:host) = {
        call recv_a(me)
    }
}
"""
_TWO_LIBRARIES = {
    f"{STDLIB}/dup_a.ivy": _DUP_A,
    f"{STDLIB}/dup_b.ivy": _DUP_A.replace("recv_a", "recv_b"),
    "protocol-testing/p/p_inst.ivy": "include dup_a\ntype node\n"
    "instance d : dup_intf(node)\n",
    "protocol-testing/p/p_other.ivy": "include dup_b\ntype peer\n",
    "protocol-testing/p/p_tests/p_go_test.ivy": "include p_inst\nexport d.go\n",
}

# One end of a call: (qualified name, path relative to the protocol directory).
_End = Tuple[str, str]


def _shim_line(text: str) -> int:
    """The 0-based line of *text* in the library file as written."""
    return ("#lang ivy1.7\n" + _SHIM).splitlines().index(text)


def _stored_model(root: Path):
    """The protocol's stored model, placed in its folder as a reader places it."""
    with gzip.open(
        str(p_folder(root) / ".ivy-index" / "semantic_model.pickle.gz")
    ) as fh:
        return pickle.load(fh).placed_in(str(p_folder(root)))


def _live_model(root: Path):
    """The protocol's model built on the parser path, which reads each copy itself."""
    resolver = server_resolver(root, P_LAYERS)
    p_dir = str(p_folder(root))
    files = sorted(
        os.path.relpath(f, p_dir) for f in resolver.find_all_ivy_files(root=p_dir)
    )
    return build_semantic_model(
        root=p_dir, find_files_fn=lambda _root: files, include_resolver=resolver.resolve
    )


def _model_calls(model, root: Path) -> set:
    p_dir = os.path.realpath(p_folder(root))

    def end(node) -> _End:
        file = os.path.realpath(node.file)  # A stored model's file is a real path.
        return (node.qualified_name, os.path.relpath(file, p_dir))

    return {
        (end(node), end(model.get_node(target)))
        for node in model.get_nodes_by_type(SymbolNode)
        for etype, target in model.get_outgoing(node.id)
        if etype == SemanticEdgeType.CALLS
    }


def _rows_of(root: Path, stored: Dict[str, list]) -> Dict[str, tuple]:
    """Stored rows by absolute path, with each file's text, as the build reads them."""
    files = {}
    for relative, rows in stored.items():
        path = os.path.normpath(os.path.join(str(p_folder(root)), relative))
        files[path] = (Path(path).read_text(), [IvySymbol.from_dict(r) for r in rows])
    return files


def _linked_workspace(tmp_path: Path, monkeypatch, files: Dict[str, str]) -> Path:
    """As :func:`library_workspace`, reached through a symbolic link to it.

    A library file's real path then differs from its protocol-relative path
    joined to the protocol directory, the form a File scope names it by.
    """
    real = library_workspace(tmp_path, monkeypatch, files)
    linked = tmp_path.resolve() / "linked"
    linked.symlink_to(real, target_is_directory=True)
    monkeypatch.setattr(
        "ivy_lsp.core.indexer.include_resolver.ivy_stdlib_dir",
        lambda: str(linked / STDLIB),
    )
    return linked


def test_a_copy_of_a_library_module_gives_its_calls_on_the_stored_path(
    tmp_path, monkeypatch
):
    root = library_workspace(tmp_path, monkeypatch, _SHIM_NET)
    build_library_index(root)

    # The fixture has the shims' stored shape: the module's row, and the copy's
    # attribute row at its line inside the module's body.
    library = _library(root)
    assert _lines_of(library[SHIM], "shim_impl") == [
        _shim_line("module shim_impl(host) = {")
    ]
    assert _lines_of(library[SHIM], "net.test") == [
        _shim_line("    attribute test = impl")
    ]
    calls = _model_calls(_stored_model(root), root)
    assert _net_call("net.impl.handle_recv", "net.recv") in calls
    assert _net_call("net.impl.handle_recv", "net.impl.show_handle_recv") in calls
    assert _net_call("net.open", "net.impl.open") in calls
    assert _net_call("net.close", "net.impl.show_handle_recv") in calls


def test_the_stored_calls_of_a_library_modules_copy_are_the_parser_paths(
    tmp_path, monkeypatch
):
    root = library_workspace(tmp_path, monkeypatch, _SHIM_NET)
    build_library_index(root)

    live = _model_calls(_live_model(root), root)
    # The parser is the reference: it gives exactly the copy's four calls.
    assert live == _SHIM_EDGES
    assert _model_calls(_stored_model(root), root) == live


def test_each_copy_of_one_library_module_calls_its_own_members(tmp_path, monkeypatch):
    root = library_workspace(tmp_path, monkeypatch, _SHIM_TWO)
    build_library_index(root)

    calls = _model_calls(_stored_model(root), root)
    assert {dst for src, dst in calls if src[0] == "a.impl.handle_recv"} == {
        ("a.recv", "p_a.ivy"),
        ("a.impl.show_handle_recv", "p_a.ivy"),
    }
    assert {dst for src, dst in calls if src[0] == "b.impl.handle_recv"} == {
        ("b.recv", "p_b.ivy"),
        ("b.impl.show_handle_recv", "p_b.ivy"),
    }
    assert {dst for src, dst in calls if src[0] == "a.open"} == {
        ("a.impl.open", "p_a.ivy")
    }
    assert {dst for src, dst in calls if src[0] == "b.open"} == {
        ("b.impl.open", "p_b.ivy")
    }


def test_a_library_modules_copy_gives_no_other_edge_and_no_library_node(
    tmp_path, monkeypatch
):
    root = library_workspace(tmp_path, monkeypatch, _SHIM_NET)
    build_library_index(root)

    model = _stored_model(root)
    assert _model_calls(model, root) == _SHIM_EDGES
    library_dir = str(root / STDLIB)
    assert not [
        node
        for node in model.get_nodes_by_type(SymbolNode)
        if (node.file or "").startswith(library_dir)
    ]


def test_a_cached_files_copy_of_a_library_module_keeps_its_calls(
    tmp_path, monkeypatch, caplog
):
    caplog.set_level(logging.INFO)
    root = library_workspace(
        tmp_path,
        monkeypatch,
        {**_SHIM_NET, "protocol-testing/p/p_extra.ivy": "type extra\n"},
    )
    build_library_index(root)
    write_ivy_files(root, {"protocol-testing/p/p_extra.ivy": "type other\n"})

    build_library_index(root)

    # p_net.ivy, and the library rows its parse placed, came from the cache.
    assert _cache_hits(caplog) == 1
    assert _model_calls(_stored_model(root), root) == _SHIM_EDGES


def test_a_protocols_module_is_read_before_a_library_module_of_its_name(
    tmp_path, monkeypatch
):
    root = library_workspace(tmp_path, monkeypatch, _PROTOCOL_AND_LIBRARY)
    build_library_index(root)
    assert _lines_of(_library(root)[SHIM], "shim_impl") == [
        _shim_line("module shim_impl(host) = {")
    ]

    expected = {(("net.go", "p_inst.ivy"), ("net.own_recv", "p_inst.ivy"))}
    assert _model_calls(_live_model(root), root) == expected
    assert _model_calls(_stored_model(root), root) == expected


def test_of_two_library_modules_of_one_name_a_copy_reads_its_file_scopes(
    tmp_path, monkeypatch
):
    root = _linked_workspace(tmp_path, monkeypatch, _TWO_LIBRARIES)
    assert os.path.realpath(root) != str(root)
    build_library_index(root)
    library = _library(root)
    for name in ("dup_a.ivy", "dup_b.ivy"):
        assert _lines_of(library[f"../../{STDLIB}/{name}"], "dup_intf") == [2]

    expected = {(("d.go", "p_inst.ivy"), ("d.recv_a", "p_inst.ivy"))}
    assert _model_calls(_live_model(root), root) == expected
    assert _model_calls(_stored_model(root), root) == expected


def test_a_library_files_own_copy_lines_give_no_reference(tmp_path, monkeypatch):
    # collections.ivy:158 is ``instance domain : unbounded_sequence`` in
    # vector's body, and the build stores each vector[X] expansion's
    # ``vector[X].domain`` instance row, with children, on that line. Read as a
    # protocol file's line, it would be a copy whose calls name collections.ivy.
    root = library_workspace(tmp_path, monkeypatch, {**VECTOR_USERS, **_SHIM_NET})
    build_library_index(root)
    library = _library(root)
    assert _lines_of(library[COLLECTIONS], "vector[t].domain") == [157]

    library_files = _rows_of(root, library)
    references = extract_copy_references(
        _rows_of(root, _stored(root, "symbols.json")),
        library_files=library_files,
    )

    net = str(p_folder(root) / "p_net.ivy")
    assert ("net.impl.handle_recv", "net.recv", net) in {
        (r.source_name, r.target_name, r.file_path) for r in references
    }
    assert not [r for r in references if r.file_path in library_files]
