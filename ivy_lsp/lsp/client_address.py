"""The address by which the client knows a file.

The index names a file by its real path. A client that opened the workspace through a
link, or whose workspace holds a protocol's folder as a link, writes another path for
it. An answer that names a file is given at the client's address, so that the editor
finds the tab it has open and opens no second one.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Callable, Optional

from lsprotocol import types as lsp

from ivy_lsp.infra.utils import path_as_written
from ivy_lsp.infra.utils.folder_exclusion import is_excluded_path
from ivy_lsp.infra.utils.linked_folders import (
    Links,
    linked_folder_of,
    linked_protocol_folders,
)
from ivy_lsp.lsp.diagnostics.included_files import spelled_like


def client_path(
    server: Any,
    path: str,
    document: Optional[str] = None,
    links: Optional[Links] = None,
) -> str:
    """Return the client's path of a file.

    Args:
        server: The language server.
        path: The file's real path.
        document: The document a request comes from, as the client writes its path.
        links: What ``linked_protocol_folders`` lists for the workspace root, from a
            caller that asks for many files; None to read it here.

    Returns:
        For a file behind the link that *document* is behind too, the path below the
        name *document* was opened by. Else the file's place below the workspace
        folder, as the client writes that folder, or below the folder's real path
        when *document* was opened there. That is *path* itself when the client's
        path holds no link.
    """
    root = getattr(server, "workspace_root", "")  # "" before set-up is done
    if links is None:
        links = linked_protocol_folders(root)
    linked = linked_folder_of(path, root, links)
    # All that the link holds: every protocol when it is protocol-testing/ itself.
    behind = [folder for folder, _ in links if is_excluded_path(path, [folder])][:1]
    if document is not None and (
        linked is None or is_excluded_path(os.path.realpath(document), behind)
    ):
        spelled = spelled_like(path, document)
        if spelled != path or linked is not None:
            return spelled
    spelled = path
    if linked is not None:
        folder, place = linked
        # The place may be the file's own, and the way to it from there is ".".
        spelled = os.path.normpath(
            os.path.join(root, place, os.path.relpath(path, folder))
        )
    opened = _workspace_folder(server)
    if opened is not None:
        real = os.path.realpath(opened)
        # A client that wrote the document's path below the folder's real path gets
        # the other files there too.
        by_real_path = document is not None and is_excluded_path(document, [real])
        if real != opened and not by_real_path and is_excluded_path(spelled, [real]):
            spelled = os.path.join(opened, os.path.relpath(spelled, real))
    return spelled if os.path.realpath(spelled) == path else path


def _workspace_folder(server: Any) -> Optional[str]:
    """Return the client's first workspace folder, as the client writes it.

    A client that names no folder may still give the workspace a root.
    """
    workspace = getattr(server, "workspace", None)
    for folder in (getattr(workspace, "folders", None) or {}).values():
        return os.path.normpath(path_as_written(folder.uri))
    root = getattr(workspace, "root_path", None)
    return os.path.normpath(root) if root else None


def at_client_addresses(server: Any, answer: Any, document_uri: Optional[str]) -> Any:
    """Give each file that an answer names the client's address.

    Args:
        server: The language server.
        answer: A location, a call-hierarchy item or call, a workspace symbol, a
            workspace edit, a list of them, or None.
        document_uri: The URI of the document the request comes from, if any.

    Returns:
        The same answer when the client writes every file by its real path, else a
        copy with the client's addresses.
    """
    document = None if document_uri is None else path_as_written(document_uri)
    addresses: dict[str, str] = {}
    links: Optional[Links] = None  # Read once, when the answer names a file.

    def address(uri: str) -> str:
        nonlocal links
        if uri not in addresses:
            path = spelled = path_as_written(uri)
            if uri:
                if links is None:
                    links = linked_protocol_folders(
                        getattr(server, "workspace_root", "")
                    )
                spelled = client_path(server, path, document, links)
            addresses[uri] = uri if spelled == path else Path(spelled).as_uri()
        return addresses[uri]

    return _readdressed(answer, address)


def _readdressed(answer: Any, address: Callable[[str], str]) -> Any:
    if isinstance(answer, list):
        return [_readdressed(each, address) for each in answer]
    if isinstance(answer, lsp.WorkspaceEdit):
        answer = copy.copy(answer)
        changes = answer.changes or {}
        answer.changes = {address(uri): edits for uri, edits in changes.items()}
        return answer
    if isinstance(answer, (lsp.Location, lsp.CallHierarchyItem)):
        answer = copy.copy(answer)
        answer.uri = address(answer.uri)
        return answer
    for part in ("location", "from_", "to"):
        named = getattr(answer, part, None)
        if named is not None:
            answer = copy.copy(answer)
            setattr(answer, part, _readdressed(named, address))
            return answer
    return answer
