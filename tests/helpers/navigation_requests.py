"""Go-to-definition and hover asked of an indexer over a few written files."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Union

from lsprotocol import types as lsp

from ivy_lsp.infra.utils.position_utils import make_range, word_at_position
from ivy_lsp.infra.utils.scope_ranking import FileScope
from ivy_lsp.infra.utils.symbol_resolver import ensure_deep_parsed
from ivy_lsp.lsp.navigation.definition import goto_definition, jump_rows
from ivy_lsp.lsp.navigation.hover import get_hover_info

Answer = Optional[Union[lsp.Location, List[lsp.Location]]]


def index_files(tmp_path: Path, files: dict):
    """Write files and index them with Ivy's own parser.

    Args:
        tmp_path: The workspace root.
        files: Each file's text, by its name.

    Returns:
        The indexer.
    """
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


def hover_text(indexer, path: Path, line: int, character: int) -> str:
    """Return the text hover shows at a place in a file.

    Args:
        indexer: The workspace indexer.
        path: The file.
        line: The 0-based line.
        character: The column.

    Returns:
        The hover's markdown.

    Raises:
        AssertionError: Hover answers nothing there.
    """
    lines = path.read_text().split("\n")
    hover = get_hover_info(indexer, str(path), lsp.Position(line, character), lines)
    assert hover is not None
    return hover.contents.value


def definition_at(indexer, path: Path, position: lsp.Position) -> Answer:
    """Return go-to-definition's answer at *position* in *path*.

    Args:
        indexer: The workspace indexer.
        path: The file the cursor is in.
        position: The cursor.

    Returns:
        What ``goto_definition`` answers: one location, a list of them, or None.
    """
    lines = path.read_text().split("\n")
    return goto_definition(indexer, str(path), position, lines)


def as_locations(rows: list) -> Answer:
    """Write rows as the locations ``goto_definition`` gives for them.

    Args:
        rows: The rows, each with ``filepath`` and ``range``.

    Returns:
        One location for one row, else the list of them, in the rows' order.
    """
    found = [
        lsp.Location(uri=Path(row.filepath).as_uri(), range=make_range(*row.range))
        for row in rows
    ]
    return found[0] if len(found) == 1 else found


def row_location(indexer, path: Path, qualified_name: str) -> Answer:
    """Return the location of the one row the indexer holds by *qualified_name*.

    Args:
        indexer: The workspace indexer.
        path: The file holding the row; it is parsed in full first, as a
            navigation request parses it.
        qualified_name: The row's qualified name (``stream_data.append``).

    Returns:
        The row's location, as ``goto_definition`` writes it.
    """
    ensure_deep_parsed(indexer, str(path))
    rows = indexer.lookup_symbol(qualified_name)
    assert len(rows) == 1, (qualified_name, rows)
    return as_locations(rows)


def cursor_at(text: str, statement: str, member: str) -> lsp.Position:
    """Return the position of a call's member in *text*.

    Args:
        text: The file's text.
        statement: The call's statement, as its line reads without indentation.
        member: The member's name, written after the receiver and a dot.

    Returns:
        The 0-based line of the statement and the column of the member's name.
    """
    lines = text.split("\n")
    line = next(i for i, each in enumerate(lines) if each.strip() == statement)
    return lsp.Position(line, lines[line].index("." + member) + 1)


def definition_of(indexer, path: Path, text: str, statement: str, member: str):
    """Return go-to-definition's answer at *member* in *statement* of *path*.

    Args:
        indexer: The workspace indexer.
        path: The file.
        text: Its text.
        statement: The call's statement, as its line reads without indentation.
        member: The member's name, written after the receiver and a dot.

    Returns:
        What ``goto_definition`` answers.
    """
    return definition_at(indexer, path, cursor_at(text, statement, member))


def word_rows(indexer, path: Path, position: lsp.Position) -> list:
    """Return what go-to-definition's lookup by the word lists at *position*.

    Args:
        indexer: The workspace indexer.
        path: The file.
        position: The cursor.

    Returns:
        The rows, in the lookup's order.
    """
    ensure_deep_parsed(indexer, str(path))
    word = word_at_position(path.read_text().split("\n"), position)
    return jump_rows(
        indexer, word, str(path), position.line, FileScope.of(indexer, str(path))
    )
