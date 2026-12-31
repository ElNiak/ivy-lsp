"""What the engine keeps for a protocol never goes through a link out of its store.

A repository can hold a symbolic link in place of a protocol's ``.ivy-index`` or
``.panther-ivy``, or of a file or folder in one. What the engine wrote, removed or read
through it was then what the link led to, anywhere on the disk of the person who opened
the workspace. The protocol's folder may be a link when the user made it, and not when
the repository brought it.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import pickle
import subprocess
from pathlib import Path

import pytest

import tests.record_fixtures as fx
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.readback import save_readbacks
from ivy_lsp.core.workspace.context import WorkspaceContext
from ivy_lsp.core.workspace.detection import WorkspaceConfig
from ivy_lsp.infra.utils.protocol_store import way_out
from ivy_lsp.infra.utils.serialization import write_locked_pickle
from ivy_lsp.lsp.index_builder import IndexBuilder, cli_index
from ivy_lsp.lsp.index_cache import load_cached_index
from ivy_lsp.mcp.model_builder import write_protocol_models
from ivy_lsp.mcp.tools import pointer_resolver
from ivy_lsp.mcp.tools.journal_locking import journal_lock, record_lock
from ivy_lsp.mcp.tools.verification_cache import (
    CacheEntry,
    append_fingerprint,
    load_fingerprints,
)
from tests.helpers.workflow_state_tool import MockToolContext, registered_workflow_state

pytestmark = pytest.mark.unit

T1 = "t-000000000001"
STORES = (".ivy-index", ".panther-ivy")


@pytest.fixture
def ws(tmp_path, monkeypatch) -> Path:
    """The current folder, a workspace with one protocol, ``bgp``, of one file."""
    root = tmp_path / "ws"
    folder = root / "protocol-testing" / "bgp"
    folder.mkdir(parents=True)
    (folder / "bgp.ivy").write_text("#lang ivy1.7\n\ntype cid\n")
    monkeypatch.chdir(root)
    return root


@pytest.fixture
def outside(tmp_path) -> Path:
    """A folder of the user's, with names that the engine removes or overwrites."""
    folder = tmp_path / "outside"
    for name in ("scopes/a.txt", "manifest.json", "notes.txt"):
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("mine\n")
    return folder


def _held(folder: Path) -> dict[str, str | None]:
    """Every name below *folder*, with the text of each file."""
    return {
        str(path.relative_to(folder)): path.read_text() if path.is_file() else None
        for path in folder.rglob("*")
    }


def _link(ws: Path, name: str, target: Path) -> Path:
    link = ws / "protocol-testing" / "bgp" / name
    link.parent.mkdir(exist_ok=True)
    link.symlink_to(os.path.relpath(target, link.parent))
    return link


def _says(link: Path, target: Path) -> str:
    store = next(name for name in STORES if f"/{name}" in str(link))
    return f"{link} is a link that leads out of the protocol's own {store}, to {target}"


# --- the index ------------------------------------------------------------------------


@pytest.mark.parametrize("option", [[], ["--force"]])
def test_a_build_leaves_the_folder_behind_the_link_as_it_is(
    ws, outside, capsys, option
):
    link, before = _link(ws, ".ivy-index", outside), _held(outside)

    code = cli_index(["--all", *option])

    assert _held(outside) == before
    assert code == 1
    assert _says(link, outside) in "".join(capsys.readouterr())


def test_the_status_names_the_link(ws, outside):
    link = _link(ws, ".ivy-index", outside)
    config = WorkspaceConfig(workspace_root=str(ws), detected_by="test")

    status = IndexBuilder(str(ws), config).check_status(str(link.parent))

    assert status["refusal"] == _says(link, outside)


def test_a_stored_index_behind_the_link_is_refused_and_not_unpickled(
    ws, outside, tmp_path, monkeypatch
):
    ran = tmp_path / "ran"
    link = _link(ws, ".ivy-index", outside)

    class _Runs:
        def __reduce__(self):
            return os.mkdir, (str(ran),)

    (outside / "index.pickle.gz").write_bytes(gzip.compress(pickle.dumps(_Runs())))
    (outside / "semantic_model.pickle.gz").write_bytes(
        gzip.compress(pickle.dumps(_Runs()))
    )

    context = WorkspaceContext.load(str(ws))

    assert _says(link, outside) in context.index_refusals["bgp"]
    assert not ran.exists()


def test_a_semantic_model_is_not_stored_behind_the_link(ws, outside, caplog):
    link, before = _link(ws, ".ivy-index", outside), _held(outside)

    write_protocol_models(
        str(ws), {str(link.parent): SemanticModel()}, lambda _root: []
    )

    assert _held(outside) == before
    assert _says(link, outside) in caplog.text


def test_neither_a_pickle_nor_its_lock_is_made_behind_the_link(ws, outside, caplog):
    """Whoever writes one may not have asked before."""
    link, before = _link(ws, ".ivy-index", outside), _held(outside)

    written = write_locked_pickle(
        str(link), "semantic_model.pickle.gz", {}, logging.getLogger(__name__)
    )

    assert _held(outside) == before
    assert not written
    assert _says(link, outside) in caplog.text


def test_read_backs_are_not_stored_behind_the_link(ws, outside):
    link, before = _link(ws, ".ivy-index", outside), _held(outside)

    with pytest.raises(OSError, match="leads out of the protocol's own .ivy-index"):
        save_readbacks(str(link), {})

    assert _held(outside) == before


# --- the records ----------------------------------------------------------------------


async def _every_write(ws: Path) -> list[dict]:
    """One call of each action that writes below ``.panther-ivy``."""
    fn = registered_workflow_state(MockToolContext(root=str(ws)))
    asked = {"decider": "model", "question": "Which?", "answer": "A", "summary": "s"}
    calls = [
        {"action": "set", "workflow": "refine", "phase": "verify"},
        {"action": "clear"},
        {"action": "set_build", "state": {"phase": "1"}},
        {"action": "append_journal", "event_type": "progress", "state": {"note": "a"}},
        {"action": "record", "act": "determine", "state": {**asked, "ai_output": "x"}},
        {"action": "record", "act": "claim", "state": {"ticket_id": T1}},
        {"action": "dossier"},
    ]
    return [await fn(protocol="bgp", **call) for call in calls]


FOLDERS = ("determinations", "tickets", "preserved", "journal-archive", "dossiers")
FILES = (
    "active-workflow",
    "workflow-journal.yaml",
    "workflow-journal.yaml.lock",
    "records.lock",
)


@pytest.mark.parametrize(
    "name, target",
    [(name, "") for name in ("", *FOLDERS)]
    + [(name, "notes.txt") for name in ("build-state.yaml", *FILES)]
    + [(name, "new") for name in ("journal-archive", *FILES)],
)
async def test_no_action_writes_through_a_link_that_leads_out(
    ws, outside, name, target
):
    """A file that is not there yet would be made where the link leads."""
    link = _link(ws, os.path.join(".panther-ivy", name).rstrip("/"), outside / target)
    if name not in ("", "tickets"):
        fx.ticket(ws, T1)
    before = _held(outside)

    replies = await _every_write(ws)

    assert _held(outside) == before
    assert link.is_symlink()
    assert any(str(link) in str(reply) for reply in replies)


@pytest.mark.parametrize("lock", ["records.lock", "workflow-journal.yaml.lock"])
def test_a_lock_that_is_a_link_is_not_made_where_it_leads(ws, outside, lock):
    """The last look at the lock, for a link that came after every other one."""
    _link(ws, f".panther-ivy/{lock}", outside / "new")
    state = fx.state(ws)
    held = (
        record_lock(str(state))
        if lock == "records.lock"
        else journal_lock(str(state / "workflow-journal.yaml"))
    )

    with pytest.raises(OSError), held:
        pass

    assert not (outside / "new").exists()


async def test_nothing_is_read_through_such_a_link(ws, outside):
    fx.determination(ws, "d-000000000001", question="A private question?")
    state = fx.state(ws)
    (state / "determinations").rename(outside / "determinations")
    link = _link(ws, ".panther-ivy/determinations", outside / "determinations")
    fn = registered_workflow_state(MockToolContext(root=str(ws)))

    reply = await fn(action="standing", protocol="bgp")

    assert "A private question?" not in str(reply)
    assert _says(link, outside / "determinations") in str(reply)


# --- one file of a store --------------------------------------------------------------


def _resolved(ws: Path, kind: str, **pointer) -> object:
    context = MockToolContext(root=str(ws))
    return pointer_resolver.resolve(
        context, kind, {"home": "bgp", **pointer}, home="bgp"
    )


def _loaded(ws: Path, what: str) -> object:
    return getattr(WorkspaceContext.load(str(ws)).protocol_indexes["bgp"], what)


def _index_of(ws: Path) -> str:
    return str(ws / "protocol-testing" / "bgp" / ".ivy-index")


#: For each file or folder of a store that is read by itself, its reader.
_READERS = {
    ".ivy-index/symbols.json": lambda ws: _loaded(ws, "symbols"),
    ".ivy-index/symbols.json, for a build": lambda ws: (
        load_cached_index(_index_of(ws)).symbols
    ),
    ".ivy-index/semantic_model.pickle.gz": lambda ws: vars(
        _loaded(ws, "semantic_model") or SemanticModel()
    ),
    ".ivy-index/result_fingerprints.jsonl": lambda ws: (
        load_fingerprints(_index_of(ws))
    ),
    ".panther-ivy/determinations/d-000000000001.yaml": lambda ws: _resolved(
        ws, "determination", id="d-000000000001"
    ),
    ".panther-ivy/journal-archive": lambda ws: _resolved(
        ws, "journal_row", event_id="e-1"
    ),
    ".panther-ivy/askuserquestion-log.jsonl": lambda ws: _resolved(
        ws, "question_record", row_id="q-1"
    ),
}


@pytest.mark.parametrize("name", _READERS)
def test_one_file_of_a_store_is_not_read_through_a_link(ws, outside, name):
    """The name of what lies behind the link is not told either."""
    model = ws / "protocol-testing" / "bgp" / "bgp.ivy"
    model.write_text(model.read_text().replace("cid", "hidden_cid"))
    assert cli_index(["--all"]) == 0
    append_fingerprint(
        _index_of(ws),
        ("hidden.ivy", None, None, 0),
        CacheEntry(result={}, file_mtime=0.0, include_mtimes={}),
        tool="ivy_verify",
        status="PASS",
    )
    fx.determination(ws, "d-000000000001", question="A hidden question?")
    archive = fx.state(ws) / "journal-archive"
    archive.mkdir()
    (archive / "hidden.yaml").write_text("- event_id: e-1\n  payload: hidden\n")
    (fx.state(ws) / "askuserquestion-log.jsonl").write_text(
        json.dumps({"id": "q-1", "answer": "hidden"}) + "\n"
    )
    file = ws / "protocol-testing" / "bgp" / name.partition(",")[0]
    assert "hidden" in str(_READERS[name](ws)), "it is read where it belongs"

    file.rename(outside / "stored")
    file.symlink_to(outside / "stored")

    assert "hidden" not in str(_READERS[name](ws))


# --- what goes on as before -----------------------------------------------------------


@pytest.fixture
def linked_protocol(ws, tmp_path) -> Path:
    """The user's own link in place of the protocol's folder; the folder it leads to."""
    place, real = ws / "protocol-testing" / "bgp", tmp_path / "models" / "bgp"
    real.parent.mkdir()
    place.rename(real)
    place.symlink_to(real)
    return real


async def test_a_protocol_that_is_a_link_keeps_its_stores(ws, linked_protocol, capsys):
    fx.ticket(ws, T1)

    replies = await _every_write(ws)
    code = cli_index(["--all"])

    assert [r for r in replies if not r.get("success", True)] == []
    assert code == 0, capsys.readouterr()
    assert (linked_protocol / ".ivy-index" / "manifest.json").is_file()
    assert (linked_protocol / ".panther-ivy" / "workflow-journal.yaml").is_file()


def test_a_link_inside_a_store_leads_nowhere_out(ws):
    state = fx.state(ws)
    (state / "kept").mkdir(parents=True)
    (state / "determinations").symlink_to("kept")

    assert way_out(str(state / "determinations" / "a.yaml")) is None
    assert way_out(str(ws / "elsewhere")) is None


# --- a store that leads to another place of the workspace -----------------------------


@pytest.mark.parametrize("behind", ["protocol-testing/bgp/.git", "models"])
def test_a_store_is_no_other_folder_of_the_workspace(ws, behind):
    """A protocol can be a repository of its own, and git takes its data from there."""
    subprocess.run(["git", "init", "-q", "protocol-testing/bgp"], cwd=ws, check=True)
    (ws / behind).mkdir(exist_ok=True)
    before = _held(ws)
    link = _link(ws, ".ivy-index", ws / behind)

    code = cli_index(["--all", "--force"])

    assert code == 1
    link.unlink()
    assert _held(ws) == before


# --- a protocol's folder that the repository brought as a link ------------------------


@pytest.fixture(params=["protocol-testing", "protocol-testing/bgp"])
def brought(request, ws, outside) -> tuple[Path, Path]:
    """The place, a link that leads out of the workspace; and the protocol there."""
    place = ws / request.param
    place.rename(outside / place.name)
    place.symlink_to(outside / place.name)
    subprocess.run(["git", "init", "-q", str(ws)], check=True)
    subprocess.run(["git", "add", "-A"], cwd=ws, check=True)
    return place, (ws / "protocol-testing" / "bgp").resolve()


async def test_nothing_is_kept_in_a_protocol_that_the_repository_leads_out(
    ws, brought, outside, capsys
):
    place, real = brought
    said = f"{place}, a link that the repository holds, leads out of the workspace"
    before = _held(outside)

    replies = await _every_write(ws)
    code = cli_index(["--all"])

    assert _held(outside) == before
    assert all(said in str(reply) for reply in replies[2:]), replies
    assert code == 1
    assert said in "".join(capsys.readouterr())


async def test_nor_is_what_stands_there_read(ws, brought):
    real = brought[1]
    fx.determination(ws, "d-000000000001", question="A private question?")
    (real / ".ivy-index").mkdir()
    (real / ".ivy-index" / "manifest.json").write_text("{}")

    reply = await registered_workflow_state(MockToolContext(root=str(ws)))(
        action="standing", protocol="bgp"
    )
    context = WorkspaceContext.load(str(ws))

    assert "A private question?" not in str(reply)
    assert "leads out of the workspace" in context.index_refusals["bgp"]


def test_a_load_moves_no_index_out_of_a_folder_there_without_a_model(
    ws, brought, outside
):
    """Such a leftover is set aside in a protocol's own folder."""
    real = brought[1]
    (real / "bgp.ivy").unlink()
    (real / ".ivy-index").mkdir()
    (real / ".ivy-index" / "manifest.json").write_text("{}")
    before = _held(outside)

    context = WorkspaceContext.load(str(ws))

    assert _held(outside) == before
    assert "leads out of the workspace" in context.index_refusals["bgp"]


async def test_the_same_links_of_the_users_go_on_working(ws, brought, capsys):
    subprocess.run(["git", "rm", "-rq", "--cached", "."], cwd=ws, check=True)
    place, real = brought
    place.unlink()  # What git said of a link is kept as long as the link is the same.
    place.symlink_to(real if place.name == "bgp" else real.parent)

    replies = await _every_write(ws)
    code = cli_index(["--all"])

    assert [r for r in replies[2:-2] if not r.get("success", True)] == []
    assert code == 0, capsys.readouterr()
    assert WorkspaceContext.load(str(ws)).index_refusals == {}
    assert (real / ".ivy-index" / "manifest.json").is_file()
    assert (real / ".panther-ivy" / "workflow-journal.yaml").is_file()


def test_behind_a_link_of_the_users_the_other_repositorys_links_stay_in_it(
    ws, outside, tmp_path, capsys
):
    """It works as when that repository is opened itself."""
    other, place = tmp_path / "other", ws / "protocol-testing"
    link = other / "protocol-testing" / "bgp"
    link.parent.mkdir(parents=True)
    (other / "models").mkdir()
    (place / "bgp").rename(other / "models" / "bgp")
    link.symlink_to("../models/bgp")
    for repository in (other, ws):
        subprocess.run(["git", "init", "-q", str(repository)], check=True)
        subprocess.run(["git", "add", "-A"], cwd=repository, check=True)
    place.rmdir()
    place.symlink_to(link.parent)

    code = cli_index(["--all"])

    assert code == 0, capsys.readouterr()
    assert (other / "models" / "bgp" / ".ivy-index" / "manifest.json").is_file()

    # Back into the workspace is no way out.
    link.unlink()
    (ws / "models" / "bgp").mkdir(parents=True)
    link.symlink_to(ws / "models" / "bgp")
    assert way_out(str(place / "bgp" / ".ivy-index")) is None

    # Once it leads out of that repository too, it leads the engine nowhere.
    link.unlink()
    link.symlink_to(outside)
    said = f"{place / 'bgp'}, a link that the repository holds, leads out of the"
    assert said in (way_out(str(place / "bgp" / ".ivy-index")) or "")
