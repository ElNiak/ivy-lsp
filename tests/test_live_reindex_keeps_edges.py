"""A live re-index of unchanged content leaves the requirement graph's edges as they were.

A save re-indexes the saved file, then the files that include it. Each file's re-add
removes the file's own rows and adds them again; another file's ``CONSTRAINS`` and
``WRITES`` edges into the nodes the file declares, and the file's own requirements'
``COVERS`` edges, are the graph's as before the pass.

Each fixture is read on both parse tiers: the lexer scan, where no deep pass runs, and
Ivy's parser, once the deep pass of the test entry points has ended. Either way every
file is re-indexed once before the edges are read, so that the pass compared reads
each file on the tier it read it on before.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, Set, Tuple

import pytest

from ivy_lsp.core.analysis.requirement_graph import EdgeType
from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
from ivy_lsp.core.parsing.fallback_parser import FallbackOnlyParser

PROTOCOL = "protocol-testing/bgp"

# The tiers a file's rows can come from: the lexer scan, or Ivy's parser.
TIERS = ["lexer", "parser"]

MANIFEST = (
    "rfc: RFC4271\n"
    "requirements:\n"
    "  rfc4271:6.1:\n"
    "    text: A speaker MUST check the header.\n"
    "    section: '6.1'\n"
    "    level: MUST\n"
    "    layer: message\n"
    "    testable: true\n"
    "  rfc4271:6.2:\n"
    "    text: A speaker MUST check the open message.\n"
    "    section: '6.2'\n"
    "    level: MUST\n"
    "    layer: message\n"
    "    testable: true\n"
    "  rfc4271:6.3:\n"
    "    text: A speaker MUST check the update message.\n"
    "    section: '6.3'\n"
    "    level: MUST\n"
    "    layer: message\n"
    "    testable: true\n"
)

# A state variable, an action, and a tagged requirement of the file's own.
DECL = """#lang ivy1.7

type t

individual v : t

action act(x:t) = {}

after act {
    require x = x # [rfc4271:6.1]
}
"""

# A file that includes it, writes its variable and monitors its action.
USER = """#lang ivy1.7

include decl

action w(y:t) = {
    v := y
}

before act {
    require x = x # [rfc4271:6.2]
}
"""

# A test entry point over both, with a tagged requirement of its own.
TEST = """#lang ivy1.7

include user

before w {
    require y = y # [rfc4271:6.3]
}

export act
export w
"""

Edge = Tuple[str, EdgeType, str]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parser(tier: str) -> Any:
    if tier == "parser":
        pytest.importorskip("ivy")
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        return IvyParserWrapper()
    return FallbackOnlyParser()


def _workspace(tmp_path: Path) -> Dict[str, str]:
    """Write the fixture's files and manifest; return name -> real path.

    The three files share one folder, where Ivy's parser finds an include; only
    the test's name holds ``_test``, so only it is placed as a test.
    """
    root = Path(os.path.realpath(tmp_path)) / "ws"
    proto = root / PROTOCOL
    tests = proto / "bgp_tests"
    tests.mkdir(parents=True)
    (proto / "bgp_requirements.yaml").write_text(MANIFEST)
    files = {
        "decl": tests / "decl.ivy",
        "user": tests / "user.ivy",
        "test": tests / "bgp_edges_test.ivy",
    }
    for name, body in (("decl", DECL), ("user", USER), ("test", TEST)):
        files[name].write_text(body)
    return {name: str(path) for name, path in files.items()}


def _settled(tmp_path: Path, tier: str, paths: Dict[str, str]) -> WorkspaceIndexer:
    """The Language Server's scan, the deep pass where one runs, then one re-index of each file.

    The parser arm first checks that Ivy's parser takes every file, so it cannot
    pass on the lexer's rows.
    """
    root = Path(os.path.realpath(tmp_path)) / "ws"
    std = root.parent / "std"
    std.mkdir(exist_ok=True)
    parser = _parser(tier)
    indexer = WorkspaceIndexer(
        str(root), parser, IncludeResolver(str(root), ivy_include_path=str(std))
    )
    indexer.index_workspace()
    if tier == "parser":
        for path in paths.values():
            assert parser.parse(Path(path).read_text(), path).success, path
        deadline = time.monotonic() + 120
        while indexer.get_deep_index_progress()["running"]:
            assert time.monotonic() < deadline, "the deep pass did not end"
            time.sleep(0.05)
        assert indexer.get_deep_index_progress()["completed_test_files"] == 1
    for path in sorted(paths.values()):
        indexer.reindex_own_file(path, indexer.next_reindex_generation(path))
    return indexer


def _edges(indexer: WorkspaceIndexer) -> Set[Edge]:
    return set(indexer.requirement_graph.edges)


def _of(edges: Set[Edge], edge_type: EdgeType, source_file: str) -> Set[Edge]:
    return {
        e for e in edges if e[1] == edge_type and e[0].startswith(source_file + ":")
    }


def _assert_the_edges_a_pass_could_lose(
    edges: Set[Edge], paths: Dict[str, str], tier: str
) -> None:
    """The edges a re-index of ``decl.ivy`` and its includers could drop are there to lose."""
    decl, user, test = paths["decl"], paths["user"], paths["test"]
    into_act = {
        e for e in _of(edges, EdgeType.CONSTRAINS, user) if e[2].endswith("/act")
    }
    assert into_act, "user.ivy's monitor constrains decl.ivy's action"
    assert {
        e for e in _of(edges, EdgeType.WRITES, user) if e[2].endswith("/v")
    }, "user.ivy writes decl.ivy's variable"
    for own in (decl, user):
        assert _of(edges, EdgeType.COVERS, own), f"{own}'s own COVERS edge"
    if tier == "parser":
        assert _of(
            edges, EdgeType.COVERS, test
        ), "the test entry point's own COVERS edge"
        assert {
            e for e in _of(edges, EdgeType.CONSTRAINS, test) if e[2].endswith("/w")
        }, "the test's monitor constrains user.ivy's action"


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tier", TIERS)
def test_a_re_index_of_the_declaring_file_leaves_the_edges_as_they_were(tmp_path, tier):
    paths = _workspace(tmp_path)
    indexer = _settled(tmp_path, tier, paths)
    before = _edges(indexer)
    _assert_the_edges_a_pass_could_lose(before, paths, tier)

    decl = paths["decl"]
    done = indexer.reindex_own_file(decl, indexer.next_reindex_generation(decl))

    assert done.written == (decl,)
    assert _edges(indexer) == before


@pytest.mark.parametrize("tier", TIERS)
def test_the_includer_pass_leaves_the_edges_as_they_were(tmp_path, tier):
    paths = _workspace(tmp_path)
    indexer = _settled(tmp_path, tier, paths)
    before = _edges(indexer)
    _assert_the_edges_a_pass_could_lose(before, paths, tier)

    decl = paths["decl"]
    done = indexer.reindex_includers(decl, indexer.next_reindex_generation(decl))

    assert set(done.written) == {paths["user"], paths["test"]}
    assert _edges(indexer) == before
