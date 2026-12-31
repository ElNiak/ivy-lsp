"""The errors that open documents report in the files they include.

The parser reads a document's includes, so the document's list can hold an error
of a file that no editor has open. That error is published on its own file too. It
goes when no open document reports it any more.

A file is known here by its real path. A client that reaches it through a link has
another address for it, and one file's errors stand at one address at a time.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from lsprotocol import types as lsp

from ivy_lsp.core.diagnostics.rich_diagnostic import IvyDiagnostic
from ivy_lsp.infra.utils import path_as_written, uri_to_path


def is_open(server: Any, uri: str) -> bool:
    """Return whether the client has the document *uri* open.

    Args:
        server: The language server.
        uri: The document's URI, as the client writes it.

    Returns:
        True while the document is open.
    """
    return any(doc.uri == uri for doc in server.workspace.text_documents.values())


def spelled_like(path: str, document: str) -> str:
    """Return the client's path of a file that one of its documents includes.

    Args:
        path: The file's path, as the parser knows it.
        document: The including document's path, as the client knows it.

    Returns:
        *path* below the folder link that *document* was opened through; *path*
        itself when there is none, or when it does not lead to the file.
    """
    link, real = os.path.abspath(document), os.path.realpath(document)
    if link == real:
        return path
    while os.path.basename(link) == os.path.basename(real):
        link, real = os.path.dirname(link), os.path.dirname(real)
    target = os.path.realpath(path)
    spelled = os.path.normpath(os.path.join(link, os.path.relpath(target, real)))
    return spelled if os.path.realpath(spelled) == target else path


def _errors_by_file(
    diagnostics: List[lsp.Diagnostic],
) -> Dict[str, List[lsp.Diagnostic]]:
    """Return the included files' errors that *diagnostics* point at, by real path."""
    by_file: Dict[str, List[lsp.Diagnostic]] = {}
    for diagnostic in diagnostics:
        # Only the parser's errors have this code, and only one that stands for an
        # included file's points anywhere.
        if diagnostic.code != "ivy.syntax.unexpectedToken":
            continue
        for place in diagnostic.related_information or ():
            by_file.setdefault(uri_to_path(place.location.uri), []).append(
                IvyDiagnostic(
                    code="ivy.syntax.unexpectedToken",
                    message=place.message,
                    line=place.location.range.start.line,
                    severity=lsp.DiagnosticSeverity.Error,
                    source="ivy",
                ).to_lsp()
            )
    return by_file


class IncludedFileErrors:
    """The errors that the open documents' last full lists report in included files.

    Files are named by their real paths. Read and written on the event loop only.

    Attributes:
        addresses: The URI at which each file's errors stand now; a file with
            none, or with a list of its own because it is open, is not in it.
    """

    def __init__(self) -> None:
        """Start with no document."""
        self._by_document: Dict[str, Dict[str, List[lsp.Diagnostic]]] = {}
        self.addresses: Dict[str, str] = {}

    def of_file(self, path: str) -> List[lsp.Diagnostic]:
        """Return the errors reported in one file, each once.

        Args:
            path: The file's real path.

        Returns:
            The errors, in the order the documents reported them.
        """
        errors: List[lsp.Diagnostic] = []
        for by_file in self._by_document.values():
            errors.extend(e for e in by_file.get(path, ()) if e not in errors)
        return errors

    def documents_reporting(self, path: str) -> List[str]:
        """Return the documents whose last list holds an error of one file.

        Args:
            path: The file's real path.

        Returns:
            Their URIs.
        """
        return [uri for uri, by_file in self._by_document.items() if path in by_file]

    def replace(self, uri: str, diagnostics: List[lsp.Diagnostic]) -> List[str]:
        """Take a document's new list in the place of its last one.

        Args:
            uri: The document's URI.
            diagnostics: Its full list; an empty one when it was closed.

        Returns:
            The files whose errors, as this document reports them, changed.
        """
        before = self._by_document.pop(uri, {})
        now = _errors_by_file(diagnostics)
        if now:
            self._by_document[uri] = now
        return [
            path
            for path in sorted({*before, *now})
            if before.get(path) != now.get(path)
        ]


def _show(server: Any, path: str, address: str) -> None:
    """Publish the errors reported in the file *path*, unless it is open.

    They stay at the address they stand at, and stand at *address* when they are
    new. An open file has a list of its own, so what stood elsewhere is cleared.
    """
    included = server.diagnostic_cache.included_errors
    errors = included.of_file(path)
    stood_at: Optional[str] = included.addresses.pop(path, None)
    if not errors and stood_at is None:
        return
    documents = [doc.uri for doc in server.workspace.text_documents.values()]
    open_at = [uri for uri in documents if uri_to_path(uri) == path]
    if open_at:
        if stood_at is None or stood_at in open_at:
            return
        errors = []
    if errors:
        included.addresses[path] = stood_at or address
    server.text_document_publish_diagnostics(
        lsp.PublishDiagnosticsParams(uri=stood_at or address, diagnostics=errors)
    )


def publish_included_errors(
    server: Any, uri: str, diagnostics: List[lsp.Diagnostic]
) -> None:
    """Publish the errors a document's list reports in the files it includes.

    A file that is open is left alone: its own list holds its errors. A document
    that is not open reports nothing: one that was closed while its list was made
    has nothing that would take its errors away again.

    Args:
        server: The language server.
        uri: The document's URI.
        diagnostics: The full list made for it.
    """
    reported = diagnostics if is_open(server, uri) else []
    for path in server.diagnostic_cache.included_errors.replace(uri, reported):
        _show(server, path, Path(spelled_like(path, path_as_written(uri))).as_uri())


def show_opened_or_closed_file(server: Any, uri: str) -> bool:
    """Leave an opened file to its own list, or show a closed one's errors again.

    Args:
        server: The language server.
        uri: The file's URI, as the client writes it.

    Returns:
        Whether errors that open documents report in it now stand at *uri*.
    """
    path = uri_to_path(uri)
    _show(server, path, uri)
    return server.diagnostic_cache.included_errors.addresses.get(path) == uri
