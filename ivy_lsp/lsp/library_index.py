"""A protocol's library declarations, as its stored index keeps them.

A parse of each protocol file places the declarations of the standard-library
files the file reaches, and of the library modules its types instantiate
(``vector[t]``), in those library files. The index build stores their union
once per protocol, keyed by library file (:data:`LIBRARY_DECLARATIONS`), apart
from the protocol's own rows. Beside it, it records which stored rows each
protocol file placed and the digest of every library file
(:data:`LIBRARY_CONTRIBUTIONS`), so that a later build which takes a file from
its cache takes that file's rows back without parsing it, and parses every file
again when a library file has changed. Only the build reads the record.

A row is the stored symbol dictionary (``IvySymbol.to_dict``). Ivy names a
monitor, an ``implement`` block, a definition and a few other declarations from
one counter per process (``append[after133]``, ``def107``), so one declaration
parsed twice carries two names. Rows are therefore one row when their names
match with those numbers left out, with the same kind, first line, and place
among such siblings in Ivy's order; children merge the same way, and the first
name seen is kept.
"""

from __future__ import annotations

import copy
import os
from typing import Dict, List, Optional, Tuple

from ivy_lsp.core.patterns import IVY_NUMBERED_LABEL_RE
from ivy_lsp.infra.utils.hashing import file_sha256

#: The stored library declarations: library path (relative to the protocol
#: directory) -> its top-level rows.
LIBRARY_DECLARATIONS = "library_declarations.json"
#: The build's record of each protocol file's rows and each library file's digest.
LIBRARY_CONTRIBUTIONS = "library_contributions.json"

Rows = Dict[str, List[dict]]
# (name without Ivy's numbers, kind, first line, place among siblings so keyed)
_RowKey = Tuple[str, int, int, int]


def without_ivy_numbers(name: str) -> str:
    """Return *name* with the numbers Ivy's label counter put in it left out.

    Args:
        name: A declaration's name, as Ivy's parse gave it.

    Returns:
        ``vector[t].spec.append[after]`` for ``vector[t].spec.append[after133]``.
    """
    return IVY_NUMBERED_LABEL_RE.sub(
        lambda m: f"[{m.group(1)}]" if m.group(1) else m.group(2), name
    )


def _keys(rows: List[dict]) -> List[_RowKey]:
    """Return each row's key, numbering same-keyed rows in their given order."""
    seen: Dict[Tuple[str, int, int], int] = {}
    keys = []
    for row in rows:
        base = (
            without_ivy_numbers(row["name"]),
            int(row["kind"]),
            int(row["range"][0]),
        )
        place = seen.get(base, 0)
        seen[base] = place + 1
        keys.append(base + (place,))
    return keys


class _Node:
    """One merged row and its children, by row key."""

    __slots__ = ("row", "children")

    def __init__(self, row: dict) -> None:
        self.row = {k: v for k, v in row.items() if k != "children"}
        self.children: Dict[_RowKey, _Node] = {}

    def merge(self, rows: List[dict]) -> List[_RowKey]:
        keys = _keys(rows)
        for key, row in zip(keys, rows):
            node = self.children.get(key)
            if node is None:
                node = self.children[key] = _Node(row)
            node.merge(row.get("children") or [])
        return keys

    def ordered(self) -> List[Tuple[_RowKey, "_Node"]]:
        """Return the children in stored order: by line, then by key.

        Same-keyed rows keep their places' order, so a file the cache gives
        back in this order is keyed as its parse keyed it.
        """
        return sorted(
            self.children.items(),
            key=lambda item: (item[0][2], item[0], list(item[1].row["range"])),
        )

    def to_rows(self) -> List[dict]:
        rows = []
        for _, node in self.ordered():
            row = copy.deepcopy(node.row)
            row["children"] = node.to_rows()
            rows.append(row)
        return rows


class LibraryRows:
    """The library declarations a build gathers from its protocol's files."""

    def __init__(self) -> None:
        """Start with no library declaration and no file's record."""
        self._by_library: Dict[str, _Node] = {}
        self._placed: Dict[str, Dict[str, List[_RowKey]]] = {}

    def add(self, protocol_file: str, rows: Rows) -> None:
        """Merge the rows *protocol_file*'s parse placed, and record them as its.

        Args:
            protocol_file: The protocol file, relative to the protocol directory.
            rows: Library path -> the top-level rows the file's parse placed,
                in Ivy's order (or in stored order, for a file the cache gives
                back).
        """
        placed = self._placed.setdefault(protocol_file, {})
        for library_path in sorted(rows):
            root = self._by_library.setdefault(library_path, _Node({}))
            placed.setdefault(library_path, []).extend(root.merge(rows[library_path]))

    def library_paths(self) -> List[str]:
        """Return every library path with a stored row, sorted."""
        return sorted(self._by_library)

    def stored(self) -> Rows:
        """Return the rows to store, each library's in stored order."""
        return {path: self._by_library[path].to_rows() for path in self.library_paths()}

    def record(self, library_files: Dict[str, str]) -> dict:
        """Return the record of what each protocol file placed.

        Args:
            library_files: Every library file the protocol's stored index vouches
                for, protocol-relative path -> absolute path.

        Returns:
            ``{"libraries", "sets", "files", "library_files"}``: the library
            paths; each distinct set of placed rows, as ``[library index, row
            index]`` pairs into the stored rows; each protocol file's set; each
            library file's digest.
        """
        libraries = self.library_paths()
        positions = {
            (lib_i, key): row_i
            for lib_i, path in enumerate(libraries)
            for row_i, (key, _node) in enumerate(self._by_library[path].ordered())
        }
        sets: Dict[str, List[List[int]]] = {}
        set_ids: Dict[Tuple[Tuple[int, int], ...], str] = {}
        files: Dict[str, str] = {}
        for protocol_file in sorted(self._placed):
            members = tuple(
                sorted(
                    (lib_i, positions[(lib_i, key)])
                    for lib_i, path in enumerate(libraries)
                    for key in set(self._placed[protocol_file].get(path, []))
                )
            )
            set_id = set_ids.get(members)
            if set_id is None:
                set_id = set_ids[members] = str(len(set_ids))
                sets[set_id] = [list(pair) for pair in members]
            files[protocol_file] = set_id
        return {
            "libraries": libraries,
            "sets": sets,
            "files": files,
            "library_files": {
                path: _digest(absolute)
                for path, absolute in sorted(library_files.items())
            },
        }


def _digest(path: str) -> str:
    try:
        return file_sha256(path)
    except OSError:
        return ""


class CachedLibrary:
    """A previous build's library declarations and record, as its cache reads them."""

    def __init__(self, stored: Optional[Rows], record: Optional[dict]) -> None:
        """Hold a previous build's two library files, as loaded.

        Args:
            stored: Its stored library declarations, or None.
            record: Its record of them, or None; a malformed one counts as None.
        """
        self._stored = stored if isinstance(stored, dict) else None
        self._record = record if _well_formed(record) else None

    def usable(self, protocol_dir: str) -> bool:
        """Return whether a cache hit may take its library rows from here.

        False when the stored rows or the record are missing or malformed, or
        when a library file the record names has changed or gone: its rows'
        lines may have moved, so every file must be parsed again.

        Args:
            protocol_dir: The protocol directory. The record's paths start where its
                files lie, as the build writes them, also when the folder is a link.
        """
        if self._stored is None or self._record is None:
            return False
        real_dir = os.path.realpath(protocol_dir)
        for path, digest in self._record["library_files"].items():
            absolute = os.path.normpath(os.path.join(real_dir, path))
            if not digest or _digest(absolute) != digest:
                return False
        return True

    def rows_for(self, protocol_file: str) -> Optional[Rows]:
        """Return the rows *protocol_file* placed at the previous build.

        Args:
            protocol_file: The protocol file, relative to the protocol directory.

        Returns:
            Library path -> top-level rows in stored order, or None when the
            record does not name the file or names a row the stored file
            lacks; the file must then be parsed again.
        """
        if self._record is None or self._stored is None:
            return None
        set_id = self._record["files"].get(protocol_file)
        members = self._record["sets"].get(set_id) if set_id is not None else None
        if not isinstance(members, list):
            return None
        libraries = self._record["libraries"]
        rows: Rows = {}
        for pair in members:
            try:
                lib_i, row_i = pair
                path = libraries[lib_i]
                row = self._stored[path][row_i]
            except (TypeError, ValueError, IndexError, KeyError):
                return None
            if not isinstance(row, dict):
                return None
            rows.setdefault(path, []).append(row)
        return rows


def _well_formed(record: object) -> bool:
    return (
        isinstance(record, dict)
        and isinstance(record.get("libraries"), list)
        and isinstance(record.get("sets"), dict)
        and isinstance(record.get("files"), dict)
        and isinstance(record.get("library_files"), dict)
    )
