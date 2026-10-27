"""A file on an include cycle is parsed once, as itself.

Ivy's include guard skips an ``include`` whose bare name is already in an
``included`` set on its parse stack, and the file being parsed never puts its
own name there. So when ``cyc_a`` includes ``cyc_b`` and ``cyc_b`` includes
``cyc_a``, parsing ``cyc_a`` read it a second time through ``cyc_b``, and every
declaration and requirement written in it arrived twice. The parse wrapper now
refuses an include whose real path is the file being parsed, as Ivy reads a
module a test includes.

The tests count what a parse holds by where each declaration is written, before
any reader filters an included file's rows, because that filter compares path
spellings and drops the second copy only when the root was named through a
symlink.
"""

from __future__ import annotations

import collections
import json
import os
import re

import pytest

pytest.importorskip("ivy")

from ivy_lsp.core.analysis.requirement_extractor import (  # noqa: E402
    extract_requirements_full,
)
from ivy_lsp.core.indexer.include_resolver import IncludeResolver  # noqa: E402
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer  # noqa: E402
from ivy_lsp.core.parsing.ast_to_symbols import ast_to_symbols  # noqa: E402
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper  # noqa: E402
from ivy_lsp.core.workspace.detection import WorkspaceConfig  # noqa: E402
from ivy_lsp.lsp import index_builder  # noqa: E402

pytestmark = pytest.mark.unit

HDR = "#lang ivy1.7\n\ntype t\n\n"

# Two requirement statements, one inside a module the file instantiates.
CYC_A = (
    HDR
    + """include cyc_b

module mm = {
    action go(x:t)
    before go {
        require x ~= x;
    }
}

instance bar : mm

action plain(x:t)

before plain {
    require x = x;
}
"""
)
CYC_B_BACK = "#lang ivy1.7\n\ninclude cyc_a\n\naction other(x:t)\n"

# What cyc_a.ivy writes, read once: its requirements' targets, and how many of
# its declarations carry its location.
ONCE = ["bar.go", "plain"]
ONCE_DECLS = 4


def _write(directory, files):
    """Write *files* (name -> text) into *directory*; return its real path."""
    os.makedirs(directory, exist_ok=True)
    for name, text in files.items():
        with open(os.path.join(directory, name), "w") as fh:
            fh.write(text)
    return os.path.realpath(directory)


def _same_dir(directory):
    """A resolver that finds an include beside the file that names it."""

    def resolve(name, from_file):
        candidate = os.path.join(os.path.dirname(from_file), name + ".ivy")
        return candidate if os.path.isfile(candidate) else None

    return resolve


def _parse(root, resolve):
    with open(root) as fh:
        source = fh.read()
    result = IvyParserWrapper(resolve_callback=resolve).parse(source, root)
    assert result.success, result.errors
    return result, source


def _written_in(ast, path):
    """How many of *ast*'s declarations are written in *path*, by real path."""
    real = os.path.realpath(path)
    count = 0
    for decl in ast.decls:
        filename = getattr(getattr(decl, "lineno", None), "filename", None)
        if filename and os.path.realpath(filename) == real:
            count += 1
    return count


def _targets(ast, root, source):
    reqs, _ = extract_requirements_full(ast, root, source)
    return [r.monitor_action for r in reqs]


def _names(symbols):
    """Top-level symbol names, without Ivy's process-global counter labels."""
    return sorted(s.name for s in symbols if "[" not in s.name)


@pytest.fixture
def parses(monkeypatch):
    """Every parse a route makes through the wrapper: (filename, result)."""
    seen = []
    real_parse = IvyParserWrapper.parse

    def spy(self, source, filename="<string>", timeout=None, holder=None):
        result = real_parse(self, source, filename, timeout=timeout, holder=holder)
        seen.append((filename, result))
        return result

    monkeypatch.setattr(IvyParserWrapper, "parse", spy)
    return seen


def _parse_of(parses, path):
    real = os.path.realpath(path)
    found = [r for f, r in parses if os.path.realpath(f) == real]
    assert found, f"the route never parsed {path}"
    assert found[-1].success, found[-1].errors
    return found[-1]


class TestTheWrapper:
    def test_a_two_file_cycle_reads_its_root_once(self, tmp_path):
        d = _write(tmp_path / "two", {"cyc_a.ivy": CYC_A, "cyc_b.ivy": CYC_B_BACK})
        root = os.path.join(d, "cyc_a.ivy")
        result, source = _parse(root, _same_dir(d))
        assert _targets(result.ast, root, source) == ONCE
        assert _written_in(result.ast, root) == ONCE_DECLS

    def test_a_three_file_cycle_reads_its_root_once(self, tmp_path):
        d = _write(
            tmp_path / "three",
            {
                "cyc_a.ivy": CYC_A,
                "cyc_b.ivy": "#lang ivy1.7\n\ninclude cyc_c\n\naction other(x:t)\n",
                "cyc_c.ivy": "#lang ivy1.7\n\ninclude cyc_a\n\naction third(x:t)\n",
            },
        )
        root = os.path.join(d, "cyc_a.ivy")
        result, source = _parse(root, _same_dir(d))
        assert _targets(result.ast, root, source) == ONCE
        assert _written_in(result.ast, root) == ONCE_DECLS

    def test_a_root_named_through_a_symlink_is_read_once(self, tmp_path):
        """The resolver answers real paths; the root may be named another way."""
        real = _write(tmp_path / "real", {"cyc_a.ivy": CYC_A, "cyc_b.ivy": CYC_B_BACK})
        link = tmp_path / "link"
        os.symlink(real, link)
        resolver = IncludeResolver(workspace_root=real)
        root = os.path.join(str(link), "cyc_a.ivy")
        with open(root) as fh:
            source = fh.read()
        result = IvyParserWrapper(
            resolve_callback=resolver.resolve,
            stdlib_resolve_callback=resolver.resolve_stdlib,
        ).parse(source, root)
        assert result.success, result.errors
        assert _written_in(result.ast, root) == ONCE_DECLS

    def test_a_same_named_file_elsewhere_is_still_included(self, tmp_path):
        """Only the file being parsed is refused, never another file of its name."""
        p1 = _write(
            tmp_path / "p1",
            {"foo.ivy": HDR + "include bar\n\naction mine(x:t)\n"},
        )
        p2 = _write(
            tmp_path / "p2",
            {
                "bar.ivy": "#lang ivy1.7\n\ninclude foo\n\naction middle(x:t)\n",
                "foo.ivy": "#lang ivy1.7\n\naction theirs(x:t)\n",
            },
        )

        def resolve(name, from_file):
            for directory in (os.path.dirname(from_file), p2):
                candidate = os.path.join(directory, name + ".ivy")
                if os.path.isfile(candidate):
                    return candidate
            return None

        root = os.path.join(p1, "foo.ivy")
        result, _ = _parse(root, resolve)
        assert _written_in(result.ast, os.path.join(p2, "foo.ivy")) == 1
        assert _written_in(result.ast, root) == 1

    def test_a_cycle_that_does_not_pass_through_the_root_is_read_once(self, tmp_path):
        """Ivy's own guard already reads cyc_a once when the root includes it."""
        d = _write(
            tmp_path / "beside",
            {
                "top.ivy": HDR
                + "include cyc_a\n\naction own(x:t)\n\nbefore own {\n"
                + "    require x = x;\n}\n",
                "cyc_a.ivy": CYC_A,
                "cyc_b.ivy": CYC_B_BACK,
            },
        )
        root = os.path.join(d, "top.ivy")
        result, source = _parse(root, _same_dir(d))
        assert _targets(result.ast, root, source) == ["own"]
        assert _written_in(result.ast, os.path.join(d, "cyc_a.ivy")) == ONCE_DECLS
        assert _written_in(result.ast, root) == 2

    def test_a_file_on_no_cycle_parses_as_before(self, tmp_path):
        d = _write(tmp_path / "flat", {"cyc_a.ivy": CYC_A, "cyc_b.ivy": HDR})
        root = os.path.join(d, "cyc_a.ivy")
        result, source = _parse(root, _same_dir(d))
        assert _targets(result.ast, root, source) == ONCE
        assert _written_in(result.ast, root) == ONCE_DECLS
        assert _names(ast_to_symbols(result.ast, root, source)) == [
            "bar",
            "mm",
            "plain",
            "plain",
            "t",
        ]


class TestEveryRoute:
    """The index build, the one-file re-index and the MCP model builder."""

    def test_the_index_build_stores_the_cycle_files_rows_once(self, tmp_path, parses):
        proto = _write(
            tmp_path / "protocol-testing" / "cyc",
            {"cyc_a.ivy": CYC_A, "cyc_b.ivy": CYC_B_BACK},
        )
        ws_root = str(tmp_path)
        builder = index_builder.IndexBuilder(
            ws_root, WorkspaceConfig(workspace_root=ws_root, detected_by="test")
        )
        builder.build_protocol(proto)

        with open(os.path.join(proto, ".ivy-index", "requirements.json")) as fh:
            stored = json.load(fh)["cyc_a.ivy"]
        assert {r["extraction_tier"] for r in stored} == {"ast"}
        assert [r["monitor_action"] for r in stored] == ONCE
        with open(os.path.join(proto, ".ivy-index", "symbols.json")) as fh:
            rows = json.load(fh)["cyc_a.ivy"]
        names = collections.Counter(r["name"] for r in rows if "[" not in r["name"])
        assert names == {"bar": 1, "mm": 1, "plain": 2, "t": 1}
        root = os.path.join(proto, "cyc_a.ivy")
        assert _written_in(_parse_of(parses, root).ast, root) == ONCE_DECLS

    def test_the_one_file_reindex_reads_the_cycle_file_once(self, tmp_path, parses):
        root_dir = _write(
            tmp_path / "ws", {"cyc_a.ivy": CYC_A, "cyc_b.ivy": CYC_B_BACK}
        )
        resolver = IncludeResolver(root_dir)
        indexer = WorkspaceIndexer(
            root_dir,
            IvyParserWrapper(
                resolve_callback=resolver.resolve,
                stdlib_resolve_callback=resolver.resolve_stdlib,
            ),
            resolver,
        )
        a = os.path.join(root_dir, "cyc_a.ivy")
        indexer.reindex_own_file(a, indexer.next_reindex_generation(a))

        assert _names(indexer.get_symbols(a)) == ["bar", "mm", "plain", "plain", "t"]
        assert _written_in(_parse_of(parses, a).ast, a) == ONCE_DECLS

    def test_the_model_builder_parses_the_cycle_file_once(self, tmp_path, parses):
        from ivy_lsp.mcp.model_builder import build_requirement_graph

        root_dir = _write(
            tmp_path / "ws", {"cyc_a.ivy": CYC_A, "cyc_b.ivy": CYC_B_BACK}
        )
        graph = build_requirement_graph(
            root=root_dir,
            ivy_files=["cyc_a.ivy", "cyc_b.ivy"],
            resolver=IncludeResolver(workspace_root=root_dir),
            include_paths=[],
            exclude_dirs=frozenset(),
        )

        a = os.path.join(root_dir, "cyc_a.ivy")
        assert _written_in(_parse_of(parses, a).ast, a) == ONCE_DECLS
        assert graph is not None
        assert (
            sorted(
                r.monitor_action
                for r in graph.requirements.values()
                if os.path.realpath(r.file) == a
            )
            == ONCE
        )


def test_the_stored_index_format_records_the_cycle_read_once():
    """Format 11 is the first at which a file on an include cycle stores its rows once."""
    assert index_builder.INDEX_FORMAT_VERSION >= 11
    with open(index_builder.__file__) as fh:
        history = fh.read()
    assert re.search(
        r"^# 11: a file on an include cycle through itself is parsed once",
        history,
        re.M,
    )
