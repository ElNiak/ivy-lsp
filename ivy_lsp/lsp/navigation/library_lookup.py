"""The library declarations a navigation request resolves into.

A protocol's stored index keeps the standard library's declarations apart from
the protocol's own (:mod:`ivy_lsp.lsp.library_index`), and the workspace
context loads them with the stored indexes, whichever way a Language Server's
start went. Only navigation reads them, and always after the protocol's own
declarations: go-to-definition, hover and references take one location per
distinct ``file:line``, and workspace symbols list them marked
:data:`LIBRARY_CONTAINER`.

A library declaration keeps its dotted name when Ivy gives its parent no place
in the library (``vector[t].append``, whose ``vector[t]`` stays the using
file's), so a word is matched against qualified names, not walked down a tree.
"""

from __future__ import annotations

import os
from typing import Any, Iterable, Iterator, List, Optional, Set, Tuple

from ivy_lsp.core.indexer.workspace_indexer import SymbolLocation
from ivy_lsp.core.parsing.symbols import IvySymbol, SymbolTable

#: The ``containerName`` a workspace symbol from the library carries.
LIBRARY_CONTAINER = "library"


def _flatten(
    symbols: List[IvySymbol], prefix: str = ""
) -> Iterator[Tuple[str, IvySymbol]]:
    for sym in symbols:
        qualified = f"{prefix}.{sym.name}" if prefix else sym.name
        yield qualified, sym
        yield from _flatten(sym.children, qualified)


def _matches(qualified: str, name: str) -> bool:
    """Match as a workspace lookup: a dotted name whole, a plain one at any depth."""
    if "." in name:
        return qualified == name
    return qualified == name or qualified.endswith("." + name)


def _line_key(filepath: str, line: int) -> Tuple[str, int]:
    return (os.path.normpath(filepath), line)


class LibraryLookup:
    """The library declarations of a workspace's loaded stored indexes."""

    def __init__(self, workspace_context: Any) -> None:
        """Read the library declarations *workspace_context* has loaded.

        Args:
            workspace_context: A :class:`WorkspaceContext`; its
                ``protocol_indexes`` may still be filling in.
        """
        self._context = workspace_context

    @classmethod
    def of_server(cls, server: Any) -> Optional["LibraryLookup"]:
        """Return the lookup over *server*'s workspace context, if it has one."""
        context = getattr(server, "workspace_context", None)
        return cls(context) if context is not None else None

    def _tables(self, filepath: Optional[str]) -> List[SymbolTable]:
        """Return the library table of *filepath*'s protocol, else every one's."""
        indexes = list(getattr(self._context, "protocol_indexes", {}).values())
        if filepath:
            real = os.path.realpath(filepath)
            for index in indexes:
                directory = os.path.realpath(os.path.dirname(index.index_dir))
                if real.startswith(directory + os.sep):
                    return [index.library_table]
        return [index.library_table for index in indexes]

    def find(
        self,
        word: str,
        filepath: Optional[str],
        listed: Iterable[Tuple[str, int]] = (),
        *,
        suffixes: bool = True,
    ) -> List[SymbolLocation]:
        """Return the library declarations *word* names, one per ``file:line``.

        The word is read as go-to-definition reads it, whole, then each shorter
        dotted suffix until one matches, on the library alone, so the
        protocol's own matches never stop it.

        Args:
            word: The word under the cursor.
            filepath: The file the request comes from; its protocol's library
                declarations are read, or every protocol's when it is in none.
            listed: ``(file, 0-based line)`` pairs already answered, left out.
            suffixes: Whether a word no declaration names whole is read by its
                shorter suffixes; False reads it whole alone, as a method call's
                resolved member (``vector[t].append``) is read, whose last part
                alone names any sort's member of that name.

        Returns:
            The first declaration at each distinct file and line.
        """
        flat = [
            pair
            for table in self._tables(filepath)
            for pair in _flatten(table.all_symbols())
        ]
        parts = word.split(".")
        hits: List[IvySymbol] = []
        for i in range(len(parts) if suffixes else 1):
            suffix = ".".join(parts[i:])
            hits = [sym for qualified, sym in flat if _matches(qualified, suffix)]
            if hits:
                break
        seen: Set[Tuple[str, int]] = {_line_key(f, line) for f, line in listed}
        found = []
        for sym in hits:
            key = _line_key(sym.file_path or "", sym.range[0])
            if key in seen:
                continue
            seen.add(key)
            found.append(
                SymbolLocation(
                    symbol=sym, filepath=sym.file_path or "", range=sym.range
                )
            )
        return found

    def symbols(self, filepath: Optional[str]) -> List[IvySymbol]:
        """Return the top-level library declarations *filepath*'s protocol reads.

        Args:
            filepath: The active file, or None for every protocol's.
        """
        return [sym for table in self._tables(filepath) for sym in table.all_symbols()]
