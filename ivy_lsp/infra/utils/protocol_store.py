"""Whether what the engine keeps for a protocol lies in the protocol's two stores.

The engine writes below ``.ivy-index`` and ``.panther-ivy`` in a protocol's folder, and
removes and reads files there. A repository can hold a symbolic link in place of such a
folder or of a file in it, and what is done through the link is done to the folder that
it leads to. So each of these steps asks here first. A store is a folder of its own, no
link, and what is in it leads nowhere but into the same store.

The protocol's folder may be a link itself, and so may ``protocol-testing/``: what
counts is then the folder that it leads to. One that the repository brought along may
not lead out of the workspace (:mod:`ivy_lsp.infra.utils.brought_links`).
"""

from __future__ import annotations

import errno
import os

from ivy_lsp.infra.utils.brought_links import brought_link_out, stays_below

_PROTOCOLS = "protocol-testing"
_STORES = frozenset({".ivy-index", ".panther-ivy"})


class LeadsOut(OSError):
    """A path leads out of the folder that it has to stay in; the text says how."""

    def __init__(self, why: str) -> None:
        """Keep the reason, a clause, as the error's own text."""
        super().__init__(errno.EPERM, why)

    def __str__(self) -> str:
        """Return the reason alone, without the number of the error."""
        return str(self.strerror)


def way_out(path: str) -> str | None:
    """Say how a path below one of a protocol's two stores leaves that store.

    Args:
        path: The path of a store, or of a file or folder in one. It need not exist.

    Returns:
        A clause that names the link and where it leads. None when the path stays in
        the store, and for a path that lies in no store.
    """
    parts = os.path.abspath(path).split(os.sep)
    below = next((i for i in reversed(range(len(parts))) if parts[i] in _STORES), None)
    if below is None:
        return None
    place = os.sep.join(parts[:below]) or os.sep
    brought = _brought_away(place)
    if brought is not None:
        return brought
    store = os.path.join(os.path.realpath(place), parts[below])
    for name in parts[below:]:
        place = os.path.join(place, name)
        # Asked of each folder on the way, so that the text names the link itself.
        real = os.path.realpath(place)
        if not stays_below(real, store):
            return (
                f"{place} is a link that leads out of the protocol's own "
                f"{parts[below]}, to {real}"
            )
    return None


def _brought_away(protocol_dir: str) -> str | None:
    """Say how the repository leads a protocol's folder out of the workspace, if so."""
    root, name = os.path.split(protocol_dir)
    if os.path.basename(root) == _PROTOCOLS:
        root, name = os.path.dirname(root), os.path.join(_PROTOCOLS, name)
    found = brought_link_out(root, name)
    if found is None:
        return None
    link, what = found
    return f"{link}, {what}, leads out of the workspace, to {os.path.realpath(link)}"


def in_its_protocol(path: str) -> str:
    """Return a path below one of a protocol's stores, once it is seen to stay there.

    Args:
        path: As :func:`way_out` takes it.

    Returns:
        *path*, to be written, removed or read.

    Raises:
        LeadsOut: The path leaves the store through a link, or the workspace through
            one that the repository brought along.
    """
    why = way_out(path)
    if why is not None:
        raise LeadsOut(why)
    return path


def no_link_opener(path: str, flags: int) -> int:
    """Open *path* for ``open(..., opener=no_link_opener)``, unless it is a link.

    Args:
        path: The file.
        flags: The flags that ``open`` chose.

    Returns:
        The file's descriptor.

    Raises:
        OSError: The file cannot be opened, or a symbolic link stands in its place.
    """
    return os.open(path, flags | os.O_NOFOLLOW, 0o666)
