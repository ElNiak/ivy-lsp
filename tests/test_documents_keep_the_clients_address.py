"""The documents that the server goes through by itself keep the client's address.

A republish after another file's save, the refresh after a new active test and a
pull of the workspace read the open documents from the server's own store. A
folder's name may need quoting in an address, or be a link.
"""

from __future__ import annotations

import pytest

from tests.helpers import save_targets
from tests.helpers.include_editor import IncludeEditor

pytestmark = pytest.mark.unit

BROKEN = "#lang ivy1.7\nrelation r\nrelation = q\n"
SAID = (3, "syntax error (unexpected token '=')")
FINE = "#lang ivy1.7\n"


@pytest.fixture(params=["plain", "with a space", "sharp #1", "percent 100%25"])
def editor(request, tmp_path):
    """An editor on a folder with ``low.ivy`` and a document that includes it."""
    folder = tmp_path.resolve() / request.param
    folder.mkdir()
    (folder / "low.ivy").write_text(FINE)
    (folder / "m.ivy").write_text("#lang ivy1.7\ninclude low\n")
    with IncludeEditor(folder) as made:
        yield made


@pytest.mark.parametrize("cause", ["save", "refresh"])
@pytest.mark.asyncio
async def test_a_document_is_published_again_at_its_own_address(cause, editor):
    await editor.open("m.ivy")
    if cause == "save":
        await editor.open("low.ivy")
        await editor.edit("low.ivy", BROKEN)
        before = len(editor.lists("m.ivy"))
        await editor.save("low.ivy")
    else:
        (editor.folder / "low.ivy").write_text(BROKEN)
        before = len(editor.lists("m.ivy"))
        await editor.refresh()
    assert len(editor.lists("m.ivy")) == before + 1
    assert editor.lists("m.ivy")[-1] != []
    assert set(editor.pushed) == {editor.uri("m.ivy"), editor.uri("low.ivy")}


def _put_in_a_test(editor) -> None:
    """Have a pull of the workspace ask for both files: a test reaches them."""
    test, low = (str(editor.folder / name) for name in ("m.ivy", "low.ivy"))
    editor.server.indexer.requirement_graph.register_test_scope(
        save_targets.scope(test, (low,), "entry_point")
    )


@pytest.mark.asyncio
async def test_a_pull_of_the_workspace_answers_for_the_open_text(editor):
    """Each file has one report, at the client's address, of its text as it is now."""
    await editor.open("low.ivy", BROKEN)
    _put_in_a_test(editor)
    m, low = editor.uri("m.ivy"), editor.uri("low.ivy")
    assert await editor.pull_workspace() == {m: [], low: [SAID]}
    await editor.edit("low.ivy", FINE)
    assert await editor.pull_workspace() == {m: [], low: []}


@pytest.mark.asyncio
async def test_a_document_has_one_report_when_the_client_quotes_less(
    tmp_path, monkeypatch
):
    """A client may leave the brackets of a folder's name as they are."""
    folder = tmp_path.resolve() / "models (copy)"
    folder.mkdir()
    (folder / "low.ivy").write_text(FINE)
    (folder / "m.ivy").write_text("#lang ivy1.7\ninclude low\n")
    with IncludeEditor(folder) as editor:
        closed = editor.uri("m.ivy")
        monkeypatch.setattr(editor, "uri", lambda name: f"file://{folder / name}")
        await editor.open("low.ivy", BROKEN)
        _put_in_a_test(editor)
        shown = await editor.pull_workspace()
    assert shown == {closed: [], editor.uri("low.ivy"): [SAID]}
