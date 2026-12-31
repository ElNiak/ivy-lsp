"""An editor with real documents and handlers, for errors shown on included files.

The server is a mock. Its workspace of documents, its index, its parser and its
handlers are real, and the editor keeps the last list pushed for each address.
"""

from __future__ import annotations

import asyncio
import functools
import os
from pathlib import Path
from unittest.mock import MagicMock

from lsprotocol import types as lsp
from pygls.workspace import Workspace

from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
from ivy_lsp.core.ivy_run import ProcessRun
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.infra.utils import uri_to_path
from ivy_lsp.lsp.diagnostics.compute import compute_diagnostics
from ivy_lsp.lsp.ui import monitoring
from tests.helpers.lsp_commands import namedtuple_params, registered_handlers
from tests.helpers.pull_diagnostics import diagnostics_handlers
from tests.helpers.scripted_interpreter import ScriptedInterpreter


class _RunDuringWhich(ScriptedInterpreter):
    """An Ivy that says OK, and lets the editor act once while it runs."""

    def __init__(self) -> None:
        super().__init__("OK")
        self.meanwhile = None

    async def run(self, argv, **kwargs) -> ProcessRun:
        act, self.meanwhile = self.meanwhile, None
        if act is not None:
            await act()
        return await super().run(argv, **kwargs)


def errors_of(diagnostics) -> list[tuple[int, str]]:
    """The line, from 1, and the message of each error in a list.

    Args:
        diagnostics: LSP diagnostics.

    Returns:
        ``(line, message)`` pairs, in the list's order.
    """
    return [
        (d.range.start.line + 1, d.message)
        for d in diagnostics
        if d.severity == lsp.DiagnosticSeverity.Error
    ]


class IncludeEditor:
    """The files of one folder in an editor that takes pushes.

    A context manager: its end removes the folder that the server stages into.

    Attributes:
        folder: The folder, as the editor names it: through a link, or not.
        server: The server.
        ivy: The Ivy that a verify runs.
        pushed: The errors of each list pushed for each address, in order.
    """

    def __init__(self, folder: Path, indexed: Path | None = None) -> None:
        """Index *folder*, or *indexed* that it links to, with no document open."""
        root = str(indexed or folder)
        self.folder = folder
        self.ivy = _RunDuringWhich()
        self.server, commands, _ = registered_handlers(self.ivy)
        self.server.workspace = Workspace(folder.as_uri())
        self.server.semantic_model = None
        self.server.analysis_pipeline = None
        resolver = IncludeResolver(root)
        # As a server's start does; the walk is what a look at the folders is
        # compared with.
        resolver.create_staging_directory()
        self.server.parser = IvyParserWrapper(resolver.resolve)
        self.server.indexer = WorkspaceIndexer(root, self.server.parser, resolver)
        self.server.indexer.index_workspace()
        self.pushed: dict[str, list[list[tuple[int, str]]]] = {}
        self._ids: dict[str, str] = {}
        self.server.text_document_publish_diagnostics.side_effect = self._show
        self._handlers = {**commands, **diagnostics_handlers(self.server)[0]}
        self.server.feature = lambda method: functools.partial(
            self._handlers.setdefault, method
        )
        monitoring.register(self.server)

    def __enter__(self) -> IncludeEditor:
        """Return the editor."""
        return self

    def __exit__(self, *_exc) -> None:
        """Remove the staging folder."""
        self.server.indexer.resolver.cleanup_staging()

    def _show(self, params: lsp.PublishDiagnosticsParams) -> None:
        self.pushed.setdefault(params.uri, []).append(errors_of(params.diagnostics))

    def uri(self, name: str) -> str:
        """Return the address the editor has for the file *name*."""
        return (self.folder / name).as_uri()

    def lists(self, name: str) -> list[list[tuple[int, str]]]:
        """Return the errors of each list pushed for the file *name*, in order."""
        return self.pushed.get(self.uri(name), [])

    async def settle(self) -> None:
        """Wait until the server's background work has ended."""
        while running := asyncio.all_tasks() - {asyncio.current_task()}:
            await asyncio.wait(running)

    async def _send(self, method: str, name: str):
        params = MagicMock()
        params.text_document.uri = self.uri(name)
        answer = self._handlers[method](params)
        return await answer if asyncio.iscoroutine(answer) else answer

    async def open_now(self, name: str, text: str | None = None) -> None:
        """Open *name* with *text*, else its file's, and let what runs go on."""
        if text is None:
            text = (self.folder / name).read_text()
        self.server.workspace.put_text_document(
            lsp.TextDocumentItem(self.uri(name), "ivy", 1, text)
        )
        await self._send(lsp.TEXT_DOCUMENT_DID_OPEN, name)

    async def open(self, name: str, text: str | None = None) -> None:
        """Open *name* with *text*; with its file's text when none is given."""
        await self.open_now(name, text)
        await self.settle()

    async def edit_now(self, name: str, text: str) -> None:
        """Put *text* in the open document *name*, and let what runs go on."""
        document = self.server.workspace.get_text_document(self.uri(name))
        self.server.workspace.update_text_document(
            lsp.VersionedTextDocumentIdentifier(document.version + 1, document.uri),
            lsp.TextDocumentContentChangeWholeDocument(text),
        )
        await self._send(lsp.TEXT_DOCUMENT_DID_CHANGE, name)

    async def edit(self, name: str, text: str) -> None:
        """Put *text* in the open document *name*."""
        await self.edit_now(name, text)
        await self.settle()

    async def save_now(self, name: str) -> None:
        """Write the open document *name*, save it, and let what runs go on."""
        document = self.server.workspace.get_text_document(self.uri(name))
        (self.folder / name).write_text(document.source)
        await self._send(lsp.TEXT_DOCUMENT_DID_SAVE, name)

    async def save(self, name: str) -> None:
        """Write the open document *name* to its file, and save it."""
        await self.save_now(name)
        await self.settle()

    async def close_now(self, name: str) -> None:
        """Close the document *name*, and let what runs go on."""
        self.server.workspace.remove_text_document(self.uri(name))
        await self._send(lsp.TEXT_DOCUMENT_DID_CLOSE, name)

    async def close(self, name: str) -> None:
        """Close the document *name*."""
        await self.close_now(name)
        await self.settle()

    async def verify_now(self, name: str) -> dict:
        """Verify *name*, let what runs go on, and return the reply."""
        params = {"textDocument": {"uri": self.uri(name)}, "workDoneToken": None}
        return await self._handlers["ivy/verify"](namedtuple_params(params))

    async def verify(self, name: str, meanwhile=None) -> None:
        """Verify *name*; *meanwhile* is awaited while Ivy runs."""
        self.ivy.meanwhile = meanwhile
        await self.verify_now(name)
        await self.settle()

    async def refresh_now(self) -> None:
        """Choose no test, as ``refresh`` does, and let what runs go on."""
        await self._handlers["ivy/setActiveTest"](namedtuple_params({"testFile": None}))

    async def refresh(self) -> None:
        """Choose no test, which publishes the open documents again."""
        await self.refresh_now()
        await self.settle()

    async def reindex(self, request: str = "ivy/reindex") -> dict:
        """Have the server read the workspace again, and return its reply."""
        reply = await self._handlers[request]()
        await self.settle()
        return reply

    async def ask(self, feature, method: str, params):
        """Send a request that a feature's own ``register`` handles.

        Args:
            feature: The module that registers the handler.
            method: The request's method.
            params: Its params.

        Returns:
            The answer.
        """
        feature.register(self.server)
        return await self._handlers[method](params)

    async def pull(self, name: str) -> list[tuple[int, str]]:
        """Return the errors that a pull of the document *name* answers."""
        report = await self._send(lsp.TEXT_DOCUMENT_DIAGNOSTIC, name)
        return errors_of(report.items)

    async def pull_workspace(self) -> dict[str, list[tuple[int, str]]]:
        """Return what a pull of the workspace answers: each address's errors."""
        self._ids = {}
        return await self.poll_workspace()

    async def poll_workspace(self) -> dict[str, list[tuple[int, str]]]:
        """Pull the workspace again, with the ids of the lists given before.

        Returns:
            Each address's errors. One whose list is still the given one is left out.
        """
        ids = [lsp.PreviousResultId(uri, value) for uri, value in self._ids.items()]
        params = lsp.WorkspaceDiagnosticParams(previous_result_ids=ids)
        report = await self._handlers[lsp.WORKSPACE_DIAGNOSTIC](params)
        self._ids.update({item.uri: item.result_id for item in report.items})
        full = lsp.WorkspaceFullDocumentDiagnosticReport
        return {
            item.uri: errors_of(item.items)
            for item in report.items
            if isinstance(item, full)
        }

    def after_next_list_is_made(self, name: str, act) -> None:
        """Await *act* once the server has parsed *name* for its next list."""
        path = os.path.realpath(self.folder / name)
        text = self.server.workspace.get_text_document(self.uri(name)).source
        parser, parse = self.server.parser, self.server.parser.parse

        loop = asyncio.get_running_loop()

        def parse_then_act(source, filename):
            result = parse(source, filename)
            if filename == path and source == text:
                parser.parse = parse
                asyncio.run_coroutine_threadsafe(act(), loop).result()
            return result

        parser.parse = parse_then_act

    def when_published_again(self, name: str, act) -> None:
        """Run *act* while the server computes *name*'s list from its cached parse."""
        path = os.path.realpath(self.folder / name)
        indexer, answer = self.server.indexer, self.server.indexer.indexed_parse
        loop = asyncio.get_running_loop()

        def answer_and_act(filepath, text):
            if filepath == path:
                indexer.indexed_parse = answer
                loop.create_task(act())
            return answer(filepath, text)

        indexer.indexed_parse = answer_and_act

    def is_open(self, name: str) -> bool:
        """Return whether the editor has *name* open."""
        documents = self.server.workspace.text_documents.values()
        return self.uri(name) in {document.uri for document in documents}

    def is_unsaved(self, name: str) -> bool:
        """Return whether the open document *name* holds another text than its file."""
        document = self.server.workspace.get_text_document(self.uri(name))
        return document.source != (self.folder / name).read_text()

    def shown_on(self, name: str) -> dict[str, list[tuple[int, str]]]:
        """Return the errors shown on the file *name*, by each address with any."""
        real = os.path.realpath(self.folder / name)
        return {
            uri: lists[-1]
            for uri, lists in self.pushed.items()
            if lists[-1] and os.path.realpath(uri_to_path(uri)) == real
        }

    def errors_now(self, name: str) -> list[tuple[int, str]]:
        """Return the errors a list made now for the open document *name* holds."""
        document = self.server.workspace.get_text_document(self.uri(name))
        path = uri_to_path(document.uri)
        parser = IvyParserWrapper(IncludeResolver(str(self.folder)).resolve)
        made = compute_diagnostics(parser, document.source, path, self.server.indexer)
        return errors_of(made)

    def reported_in(self, name: str) -> list[tuple[int, str]]:
        """Return the errors the open documents, as they are now, report in *name*.

        Each open document's text is parsed anew by a parser of its own, whatever
        the server has stored or pushed.
        """
        real = os.path.realpath(self.folder / name)
        parser = IvyParserWrapper(IncludeResolver(str(self.folder)).resolve)
        found: set[tuple[int, str]] = set()
        for document in self.server.workspace.text_documents.values():
            path = uri_to_path(document.uri)
            for diagnostic in compute_diagnostics(parser, document.source, path):
                for place in diagnostic.related_information or ():
                    if os.path.realpath(uri_to_path(place.location.uri)) == real:
                        line = place.location.range.start.line + 1
                        found.add((line, place.message))
        return sorted(found)
