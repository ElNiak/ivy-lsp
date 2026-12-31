"""An answer names a file by the address the client has for it.

The index knows each file by its real path. The client may have opened the workspace
through a link, or a protocol's folder may be one: what it is told then names the file
as the client does, so the editor finds the tab it has open.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from lsprotocol import types as lsp

from ivy_lsp.lsp import rename, workspace_symbols
from ivy_lsp.lsp.navigation import (
    call_hierarchy,
    definition,
    implementation,
    references,
)
from tests.helpers.include_editor import IncludeEditor
from tests.helpers.two_protocols import write_ivy_files

pytestmark = pytest.mark.unit

_LOW = "type t\naction go(x:t)\n"
_USES_LOW = "include low\naction top(x:t) = {\n    call go(x);\n}\n"
_P, _Q = "protocol-testing/p", "protocol-testing/q"


@pytest.fixture(
    params=["the folder itself", "a link to the folder", "a link, named as the root"]
)
def editor(request, tmp_path):
    """An editor on a workspace whose protocol P is a link to ``specs/p_src``."""
    root = tmp_path.resolve() / "ws"
    write_ivy_files(
        root,
        {
            "specs/p_src/low.ivy": _LOW,
            "specs/p_src/m.ivy": _USES_LOW,
            f"{_Q}/k.ivy": _USES_LOW.replace("top", "other"),
        },
    )
    (root / _P).symlink_to(root / "specs/p_src")
    opened = root
    if request.param.startswith("a link"):
        opened = tmp_path.resolve() / "link"
        opened.symlink_to(root)
    with IncludeEditor(opened, root) as made:
        if not request.param.endswith("as the root"):
            made.server.workspace.add_folder(lsp.WorkspaceFolder(opened.as_uri(), "ws"))
        made.server.workspace_root = str(root)
        yield made


def _at(editor: IncludeEditor, name: str, line: int, column: int) -> dict:
    return {
        "text_document": lsp.TextDocumentIdentifier(editor.uri(name)),
        "position": lsp.Position(line, column),
    }


def _uris(answer) -> set[str]:
    found = answer if isinstance(answer, list) else [answer]
    return {place.uri for place in found}


# The document a request comes from, and the folder its answers name P's files below:
# the link, which is their place in the workspace, unless the client has the document
# open by its real path.
_FROM = pytest.mark.parametrize(
    "document, folder",
    [
        (f"{_P}/m.ivy", _P),
        (f"{_Q}/k.ivy", _P),
        ("specs/p_src/m.ivy", "specs/p_src"),
    ],
)


@_FROM
async def test_a_look_up_answers_with_the_clients_addresses(editor, document, folder):
    await editor.open(document)
    at_the_call = _at(editor, document, 3, 10)

    defined = await editor.ask(
        definition,
        lsp.TEXT_DOCUMENT_DEFINITION,
        lsp.DefinitionParams(**at_the_call),
    )
    used = await editor.ask(
        references,
        lsp.TEXT_DOCUMENT_REFERENCES,
        lsp.ReferenceParams(context=lsp.ReferenceContext(True), **at_the_call),
    )
    implemented = await editor.ask(
        implementation,
        lsp.TEXT_DOCUMENT_IMPLEMENTATION,
        lsp.ImplementationParams(**at_the_call),
    )

    low = editor.uri(f"{folder}/low.ivy")
    assert _uris(defined) == {low}
    assert _uris(used) == {
        *(low, editor.uri(f"{folder}/m.ivy"), editor.uri(f"{_Q}/k.ivy"))
    }
    assert implemented is None or _uris(implemented) <= _uris(used)


@pytest.mark.parametrize("name", [f"{_Q}/k.ivy", f"{_P}/m.ivy"])
async def test_a_document_opened_below_the_real_folder_is_answered_there(editor, name):
    root = editor.folder.resolve()
    document = root / name
    editor.server.workspace.put_text_document(
        lsp.TextDocumentItem(document.as_uri(), "ivy", 1, document.read_text())
    )

    used = await editor.ask(
        references,
        lsp.TEXT_DOCUMENT_REFERENCES,
        lsp.ReferenceParams(
            text_document=lsp.TextDocumentIdentifier(document.as_uri()),
            position=lsp.Position(3, 10),
            context=lsp.ReferenceContext(True),
        ),
    )

    names = (f"{_P}/low.ivy", f"{_P}/m.ivy", f"{_Q}/k.ivy")
    assert _uris(used) == {(root / name).as_uri() for name in names}


@_FROM
async def test_a_rename_edits_the_clients_files(editor, document, folder):
    await editor.open(document)

    edit = await editor.ask(
        rename,
        lsp.TEXT_DOCUMENT_RENAME,
        lsp.RenameParams(new_name="come", **_at(editor, document, 3, 10)),
    )

    assert set(edit.changes) == {
        editor.uri(f"{folder}/low.ivy"),
        editor.uri(f"{folder}/m.ivy"),
        editor.uri(f"{_Q}/k.ivy"),
    }


@_FROM
async def test_a_call_hierarchy_names_the_clients_files(editor, document, folder):
    await editor.open(document)

    [item] = await editor.ask(
        call_hierarchy,
        lsp.TEXT_DOCUMENT_PREPARE_CALL_HIERARCHY,
        lsp.CallHierarchyPrepareParams(**_at(editor, document, 3, 10)),
    )
    calls = await editor.ask(
        call_hierarchy,
        lsp.CALL_HIERARCHY_INCOMING_CALLS,
        lsp.CallHierarchyIncomingCallsParams(item=item),
    )

    assert item.uri == editor.uri(f"{folder}/low.ivy")
    called_in = {editor.uri(f"{folder}/m.ivy"), editor.uri(f"{_Q}/k.ivy")}
    assert {call.from_.uri for call in calls} == called_in

    [top] = [call.from_ for call in calls if call.from_.name == "top"]
    outgoing = await editor.ask(
        call_hierarchy,
        lsp.CALL_HIERARCHY_OUTGOING_CALLS,
        lsp.CallHierarchyOutgoingCallsParams(item=top),
    )
    assert {call.to.uri for call in outgoing} == {item.uri}


async def test_a_symbol_search_names_the_clients_files(editor):
    editor.server.last_active_uri = None
    editor.server.workspace_context = None

    found = await editor.ask(
        workspace_symbols, lsp.WORKSPACE_SYMBOL, lsp.WorkspaceSymbolParams(query="go")
    )

    assert {symbol.location.uri for symbol in found} == {editor.uri(f"{_P}/low.ivy")}


async def test_the_list_of_a_removed_file_goes_at_the_clients_address(editor):
    """Whichever address it stood at: a list kept for a closed file goes too."""
    name = f"{_P}/low.ivy"
    await editor.open(name, "#lang ivy1.7\nrelation r\nrelation = q\n")
    held = editor.server.diagnostic_cache
    _id, errors = held.get_merged(editor.uri(name))
    await editor.close(name)
    pushed = len(editor.lists(name))
    held.update_fast(editor.uri(name), "relation = q", errors)
    Path(os.path.realpath(editor.folder / name)).unlink()

    await editor.reindex()

    assert errors
    assert editor.lists(name)[pushed:] == [[]]
    assert held.get_merged(editor.uri(name)) is None
