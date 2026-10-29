"""Hover shows the row the rule puts first (engine-landing 388, 379's R1, R2, R4).

First the declaration on the cursor's own line, so each of three same-named
declarations in merged objects (bgp's ``bgp_error_code.ivy`` shape) shows itself,
even when a top-level namesake in another file hides them from the lookup; at a
monitor's ``after send`` line, the declaration of ``send`` rather than the
monitor's statement row, although that row is in the cursor's own file.
"""

from __future__ import annotations

from pathlib import Path

from lsprotocol.types import Position

from ivy_lsp.lsp.navigation.hover import get_hover_info

# Three blocks of one object: Ivy merges them, so each ``handle`` is a nested
# row, at lines 4, 9 and 14 (0-based), its name at character 15.
MERGED = (
    "#lang ivy1.7\n"
    "type t\n"
    "object err = {\n"
    "    object a = {\n"
    "        action handle(x:t)\n"
    "    }\n"
    "}\n"
    "object err = {\n"
    "    object b = {\n"
    "        action handle(y:t, z:t)\n"
    "    }\n"
    "}\n"
    "object err = {\n"
    "    object c = {\n"
    "        action handle(w:t)\n"
    "    }\n"
    "}\n"
)
HANDLES = {4: "handle(x:t)", 9: "handle(y:t, z:t)", 14: "handle(w:t)"}
PROTO = "#lang ivy1.7\ntype cid\naction send(src:cid, dst:cid) returns (ok:bool)\n"
# ``send`` at line 2, character 6.
MONITOR = "#lang ivy1.7\ninclude proto\nafter send {\n}\n"
TOP_LEVEL_HANDLE = "#lang ivy1.7\ntype t\naction handle(q:t)\n"


def _index(tmp_path: Path, files: dict):
    from ivy_lsp.core.indexer.include_resolver import IncludeResolver
    from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
    from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

    for name, content in files.items():
        (tmp_path / name).write_text(content)
    indexer = WorkspaceIndexer(
        str(tmp_path), IvyParserWrapper(), IncludeResolver(str(tmp_path))
    )
    indexer.index_workspace()
    return indexer


def _hover(indexer, path: Path, line: int, character: int) -> str:
    lines = path.read_text().split("\n")
    hover = get_hover_info(indexer, str(path), Position(line, character), lines)
    assert hover is not None
    return hover.contents.value


class TestTheCursorsDeclaration:
    def test_each_merged_declaration_shows_itself(self, tmp_path):
        indexer = _index(tmp_path, {"merged.ivy": MERGED})

        for line, signature in HANDLES.items():
            value = _hover(indexer, tmp_path / "merged.ivy", line, 15)
            others = [s for n, s in HANDLES.items() if n != line]
            assert signature in value, (line, value)
            assert not any(other in value for other in others), (line, value)

    def test_a_top_level_namesake_elsewhere_does_not_hide_it(self, tmp_path):
        indexer = _index(
            tmp_path, {"merged.ivy": MERGED, "other.ivy": TOP_LEVEL_HANDLE}
        )
        assert [loc.filepath for loc in indexer.lookup_symbol("handle")] == [
            str(tmp_path / "other.ivy")
        ]

        value = _hover(indexer, tmp_path / "merged.ivy", 9, 15)

        assert "handle(y:t, z:t)" in value
        assert "handle(q:t)" not in value


class TestAStatementLine:
    def test_an_after_line_shows_the_declaration(self, tmp_path):
        indexer = _index(tmp_path, {"proto.ivy": PROTO, "mon.ivy": MONITOR})

        value = _hover(indexer, tmp_path / "mon.ivy", 2, 6)

        assert "send(src:cid, dst:cid) returns (ok:bool)" in value
        assert "after send" not in value
