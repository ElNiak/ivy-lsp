"""What the user answered is reported beside tag coverage, never instead of it."""

import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from ivy_lsp.core.adapters.null_adapter import (
    NullAstEnrichmentAdapter,
    NullCompilerAdapter,
)
from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.indexer.workspace_indexer import DeepIndexWindow
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.readback import (
    ReadbackReading,
    ReadbackRecord,
    read_stored_readbacks,
    save_readbacks,
    witness_hash,
)
from ivy_lsp.core.workspace.context import WorkspaceContext
from ivy_lsp.infra.observability.core import get_call_id
from ivy_lsp.infra.progress import progress
from ivy_lsp.mcp import client as sidecar_client
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import create_mcp_app
from ivy_lsp.mcp.tools.readback import resolve_index_dir_anywhere
from tests.helpers.bgp_section_tree import BGP
from tests.helpers.fresh_index import write_fresh_index
from tests.helpers.http_host import served
from tests.helpers.mcp_helpers import extract_text, get_mcp_app
from tests.helpers.null_parser import NullParserAdapter
from tests.helpers.rfc_section_call import (
    app_and_context,
    section_result,
    set_workspace,
    stored_section_graph,
)


@pytest.mark.unit
@pytest.mark.parametrize(
    "answers, counted",
    [
        ([], "unconfirmed"),
        ([None], "unconfirmed"),
        (["unsure"], "unconfirmed"),
        (["matches"], "confirmed"),
        (["matches", "matches"], "confirmed"),
        (["matches", None], "unconfirmed"),
        (["matches", "unsure"], "unconfirmed"),
        (["does_not_match"], "disputed"),
        (["matches", "does_not_match"], "disputed"),
        ([None, "does_not_match"], "disputed"),
    ],
)
def test_a_covered_requirement_is_what_its_current_readbacks_were_answered(
    answers, counted
):
    """Confirmed when each of them matches; disputed when one of them does not."""
    req_id = "rfc4271:4.2"
    records = {
        str(n): _record(str(n), [req_id], answer) for n, answer in enumerate(answers)
    }
    records["stale"] = _record("stale", [req_id], "does_not_match")
    records["other"] = _record("other", ["rfc4271:9.9"], "matches")
    tags = {key: (req_id,) for key in records if key != "stale"}
    tags["other"] = ("rfc4271:9.9",)

    counts = ReadbackReading(records, tags).counts({req_id})

    assert counts == {"confirmed": 0, "disputed": 0, "unconfirmed": 0} | {counted: 1}


def _record(witness, req_ids=(), answer=None):
    return ReadbackRecord(
        witness_hash=witness,
        rendering="Asserts something literal.",
        model="claude-opus-5",
        created_at="2026-09-09T00:00:00+00:00",
        req_ids=list(req_ids),
        answers={
            req_id: {"answer": answer, "answered_at": "2026-09-10T00:00:00+00:00"}
            for req_id in req_ids
            if answer is not None
        },
    )


@pytest.mark.unit
def test_a_null_req_ids_on_disk_does_not_take_coverage_down_with_it(tmp_path):
    """``"req_ids": null`` must not reach the consumers that iterate it.

    A ``default_factory`` does not fire for a key that is present and null,
    and `read_stored_readbacks` reconstructs with ``ReadbackRecord(**value)``,
    catching only a construction-time ``TypeError`` -- so a null passes the
    forgiving filter intact and then raises ``'NoneType' object is not
    iterable`` in the first reader that walks the list.

    That is not a cosmetic failure. ``ivy_coverage`` runs under
    ``@safe_tool``, so the exception would come back as an error response and
    the caller would lose ``covered`` and ``coverage_percent`` entirely --
    exactly the outcome "beside, never instead of" exists to prevent -- and
    the ``gaps`` and ``diff`` modes share the handler, so all three would go
    down together.
    """
    (tmp_path / "readbacks.json").write_text(
        json.dumps(
            {
                "w1": {
                    "witness_hash": "w1",
                    "rendering": "Asserts something literal.",
                    "model": "claude-opus-5",
                    "created_at": "2026-09-09T00:00:00+00:00",
                    "req_ids": None,
                },
                "w2": {
                    "witness_hash": "w2",
                    "rendering": "Asserts something else.",
                    "model": "claude-opus-5",
                    "created_at": "2026-09-09T00:00:00+00:00",
                    "req_ids": ["rfc4271:4.3"],
                },
            }
        )
    )

    records = read_stored_readbacks(str(tmp_path))[0]

    assert records["w1"].req_ids == []
    # The well-formed sibling still counts: normalising the bad entry must
    # not cost the good one, which is the whole reason that reader skips
    # rather than aborts.
    assert records["w2"].req_ids == ["rfc4271:4.3"]


# ---------------------------------------------------------------------------
# The wire: ivy_coverage(mode="stats") carries the figure
# ---------------------------------------------------------------------------


def _answers(data) -> tuple[int, int, int]:
    return data["confirmed"], data["disputed"], data["unconfirmed"]


def _not_consulted(data) -> list[str]:
    said = "Read-backs were not consulted: "
    return [w for w in data.get("warnings", []) if w.startswith(said)]


@pytest.fixture
def tagged_workspace(tmp_path):
    """Two manifest requirements, exactly one of them covered by an exact tag.

    The second requirement is uncovered on purpose. With only the covered one
    present, ``covered_ids`` and the full manifest id set are the same set, so
    wiring the call site to the manifest ids instead -- the over-crediting
    this whole feature exists to prevent -- would leave both tool-level tests
    green. The uncovered requirement is what makes that substitution fail.
    """
    (tmp_path / "test_requirements.yaml").write_text(
        "rfc: RFC9000\n"
        "requirements:\n"
        "  rfc9000:8.1:\n"
        "    text: Receiver SHOULD validate address.\n"
        "    section: '8.1'\n"
        "    level: SHOULD\n"
        "    layer: transport\n"
        "    testable: true\n"
        "  rfc9000:8.2:\n"
        "    text: Receiver MUST discard an invalid token.\n"
        "    section: '8.2'\n"
        "    level: MUST\n"
        "    layer: transport\n"
        "    testable: true\n"
    )
    (tmp_path / "types.ivy").write_text("#lang ivy1.7\n\ntype cid\n")
    (tmp_path / "monitor.ivy").write_text(
        "#lang ivy1.7\n"
        "\n"
        "include types\n"
        "\n"
        "action send(src:cid, dst:cid)\n"
        "\n"
        "before send {\n"
        "    require src ~= dst; # [rfc9000:8.1]\n"
        "}\n"
    )
    return tmp_path


@pytest.mark.mcp
async def test_stats_reports_the_answers_beside_covered_without_disturbing_it(
    tagged_workspace,
):
    """The figure reaches the tool's own output, and ``covered`` is untouched.

    ``ivy_coverage`` does not call ``compute_coverage``; it credits inline.
    Counts wired only into ``compute_coverage`` would leave this
    assertion failing, which is the whole point of asserting on the tool.
    """
    mcp = get_mcp_app(workspace_root=str(tagged_workspace))
    result = await mcp.call_tool("ivy_coverage", {"mode": "stats"})
    data = json.loads(extract_text(result))

    assert data["total"] == 2
    assert data["covered"] == 1
    assert data["coverage_percent"] == 50.0
    # Over the *covered* id, not over both manifest ids: an uncovered
    # requirement is not waiting for a rendering, it is waiting for a witness.
    assert _answers(data) == (0, 0, 1)
    assert not {"judged", "unjudged"} & set(data)


@pytest.mark.mcp
async def test_a_figure_the_lookup_never_produced_is_flagged(tagged_workspace):
    """The tool says when ``unconfirmed`` means "could not look".

    This workspace has no loaded protocol index, so the lookup really does
    degrade -- no substitution needed. The figure still ships (a caller must
    not have to tell a missing key from a zero), and ``covered`` is still
    real, which is precisely why the zero beside it needs saying out loud.
    """
    mcp = get_mcp_app(workspace_root=str(tagged_workspace))
    result = await mcp.call_tool("ivy_coverage", {"mode": "stats"})
    data = json.loads(extract_text(result))

    assert _answers(data) == (0, 0, 1)
    assert data["covered"] == 1
    assert len(_not_consulted(data)) == 1


# ---------------------------------------------------------------------------
# The wire: the read-backs come from the protocol's stored index
# ---------------------------------------------------------------------------

_BGP_REQUIREMENTS = ("4.2", "4.3", "4.4", "4.5")


@pytest.fixture
def bgp_workspace(tmp_path):
    """A bgp folder whose manifest lists four requirements, three of them tagged."""
    bgp = tmp_path / "protocol-testing" / "bgp"
    bgp.mkdir(parents=True)
    entries = [
        f"  rfc4271:{section}:\n    text: A speaker MUST do {section}.\n"
        f"    section: '{section}'\n    level: MUST\n    layer: transport\n"
        for section in _BGP_REQUIREMENTS
    ]
    (bgp / "bgp_requirements.yaml").write_text(
        "rfc: RFC4271\nrequirements:\n" + "".join(entries)
    )
    checks = "".join(
        f"    require ok{section[-1]}(src); # [rfc4271:{section}]\n"
        for section in _BGP_REQUIREMENTS[:3]
    )
    (bgp / "bgp_monitor.ivy").write_text(
        "#lang ivy1.7\n\ntype cid\naction send(src:cid, dst:cid)\n\n"
        f"before send {{\n{checks}}}\n"
    )
    return tmp_path


async def _bgp(app, tool, mode, **args) -> dict:
    result = await app.call_tool(tool, {"mode": mode, "protocol": "bgp", **args})
    # A reply of another server is one object, with its route's line above the result.
    text = extract_text(getattr(result, "content", result))
    return json.loads(text[text.index("{") :])


async def _bgp_stats(root) -> dict:
    """Return the stats of bgp alone; a server started now reads the stored index."""
    return await _bgp(get_mcp_app(workspace_root=str(root)), "ivy_coverage", "stats")


async def _bgp_report(root) -> dict:
    return await _bgp(get_mcp_app(workspace_root=str(root)), "ivy_readback", "report")


def _store_readbacks(root, protocol, records) -> None:
    write_fresh_index(root, protocol)
    save_readbacks(str(root / "protocol-testing" / protocol / ".ivy-index"), records)


def _kept(**answers) -> dict:
    """A read-back of the bgp monitor's ``ok2``, ``ok3`` and so on, with its answer."""
    keys = {
        name: witness_hash(f"{name}(src)", "require", event="before send")
        for name in answers
    }
    return {
        key: _record(key, [f"rfc4271:4.{name[-1]}"], answers[name])
        for name, key in keys.items()
    }


@pytest.mark.mcp
async def test_an_answer_counts_while_the_assertion_it_is_about_stands(bgp_workspace):
    """The report and coverage read one state, and ``covered`` does not move."""
    _store_readbacks(bgp_workspace, "bgp", _kept(ok2="matches", ok3="does_not_match"))
    monitor = bgp_workspace / "protocol-testing" / "bgp" / "bgp_monitor.ivy"

    before = await _bgp_stats(bgp_workspace)
    report = await _bgp_report(bgp_workspace)
    monitor.write_text(monitor.read_text().replace("ok3(src)", "ok3(dst)"))
    after = await _bgp_stats(bgp_workspace)
    monitor.write_text(monitor.read_text().replace("before send", "after send"))
    moved = await _bgp_stats(bgp_workspace)

    assert _answers(before) == _answers(report) == (1, 1, 1)
    assert _answers(after) == (1, 0, 2)
    assert _answers(moved) == (0, 0, 3)
    for data in (before, after, moved):
        assert (data["total"], data["covered"]) == (4, 3)
        assert data["coverage_percent"] == 75.0
        assert _not_consulted(data) == []


@pytest.mark.mcp
async def test_a_source_that_cannot_be_read_is_named_beside_the_figure(bgp_workspace):
    """Its assertions are not known, so the figure may be too low."""
    _store_readbacks(bgp_workspace, "bgp", _kept(ok2="matches"))
    gone = bgp_workspace / "protocol-testing" / "bgp" / "gone.ivy"
    gone.symlink_to(bgp_workspace / "nowhere.ivy")

    data = await _bgp_stats(bgp_workspace)

    assert (_answers(data), data["covered"]) == ((1, 0, 2), 3)
    (warning,) = [w for w in data["warnings"] if w.startswith("Ivy source not read")]
    assert "protocol-testing/bgp/gone.ivy" in warning


@pytest.mark.mcp
async def test_a_lookup_that_ran_and_found_nothing_does_not_warn(bgp_workspace):
    """An empty index is an honest zero, and must not be flagged as a failure.

    The warning distinguishes "could not look" from "looked and found none";
    it is worthless if it also fires on the latter.
    """
    write_fresh_index(bgp_workspace, "bgp")

    data = await _bgp_stats(bgp_workspace)

    assert (_answers(data), data["covered"]) == ((0, 0, 3), 3)
    assert _not_consulted(data) == []


@pytest.mark.mcp
async def test_a_protocol_without_an_index_keeps_its_coverage_and_says_so(
    bgp_workspace,
):
    """The answers are additive, so a missing index must not raise or error.

    An error in place of the tag-coverage numbers is the one thing this feature
    must never do. But a bare ``unconfirmed`` beside a real ``covered`` would read as
    "nobody compared", and here it means "nothing was consulted": coverage comes
    from the manifests on disk, not from the index. So the reply says why. Another
    protocol's index does not stand in for the missing one.
    """
    quic = bgp_workspace / "protocol-testing" / "quic"
    quic.mkdir()
    (quic / "quic_types.ivy").write_text("#lang ivy1.7\n\ntype cid\n")
    _store_readbacks(bgp_workspace, "quic", _kept(ok2="matches"))

    data = await _bgp_stats(bgp_workspace)

    assert (_answers(data), data["covered"]) == ((0, 0, 3), 3)
    (warning,) = _not_consulted(data)
    assert warning == (
        "Read-backs were not consulted: No loaded index for protocol 'bgp'; run "
        "ivy_index first. Tag coverage is unaffected; every covered requirement "
        "reads as unconfirmed for this reason alone."
    )


@pytest.mark.mcp
async def test_a_repeated_stats_call_says_what_was_answered_since(bgp_workspace):
    """No Ivy file moves with an answer, and an unmoved repeat is not run again."""
    kept = _kept(ok2=None)
    _store_readbacks(bgp_workspace, "bgp", kept)
    app = get_mcp_app(workspace_root=str(bgp_workspace))
    (key,) = kept

    first = await _bgp(app, "ivy_coverage", "stats")
    repeat = await _bgp(app, "ivy_coverage", "stats")
    said = {"witness_hash": key, "req_ids": ["rfc4271:4.2"], "answer": "matches"}
    await _bgp(app, "ivy_readback", "answer", **said)
    after = await _bgp(app, "ivy_coverage", "stats")

    assert (_answers(first), _answers(after)) == ((0, 0, 3), (1, 0, 2))
    assert "recovered_from" in repeat and "recovered_from" not in after


@pytest.mark.mcp
async def test_a_repeated_call_is_given_back_though_the_first_made_an_index_folder(
    bgp_workspace,
):
    """The model that a first call builds is stored, also of another protocol."""
    quic = bgp_workspace / "protocol-testing" / "quic"
    quic.mkdir()
    (quic / "quic_types.ivy").write_text("#lang ivy1.7\n\ntype cid\n")
    _store_readbacks(bgp_workspace, "bgp", _kept(ok2="matches"))
    app = get_mcp_app(workspace_root=str(bgp_workspace))
    assert not (quic / ".ivy-index").exists()

    await _bgp(app, "ivy_coverage", "stats")
    made = (quic / ".ivy-index" / "manifest.json").exists()
    repeat = await _bgp(app, "ivy_coverage", "stats")

    assert (made, "recovered_from" in repeat) == (True, True)


# ---------------------------------------------------------------------------
# The wire: a session whose calls go to its running Language Server
# ---------------------------------------------------------------------------


def _language_server_app(root):
    """The tools of a Language Server over *root*, its model filled by Tier 1.

    A Language Server builds its tools before it knows its workspace, so they hold no
    loaded copy of the stored indexes for the server's whole life.
    """
    model = SemanticModel()
    server = MagicMock(
        indexer=None, initializing=False, workspace_context=None, semantic_model=model
    )
    server.analysis_pipeline = AnalysisPipeline(
        model=model,
        parser_adapter=NullParserAdapter(),
        enrichment_adapter=NullAstEnrichmentAdapter(),
        compiler_adapter=NullCompilerAdapter(),
    )
    ctx = ToolContext.from_lsp_server(server)
    finished = DeepIndexWindow(
        run=1, open=False, files=frozenset(), attempted=frozenset(), reread=1, of=1
    )
    server.indexer = SimpleNamespace(
        resolver=IncludeResolver(str(root)),
        workspace_root=str(root),
        requirement_graph=ScopedRequirementModel(),
        deep_index_window=lambda: finished,
    )
    ctx.root = str(root)
    for source in root.rglob("*.ivy"):
        server.analysis_pipeline.run_tier1(source.read_text(), str(source))
    assert ctx.workspace_context is None
    return create_mcp_app(ctx)


@pytest.fixture
async def language_server(bgp_workspace, monkeypatch):
    """A running Language Server that every call the test's own server sends goes to."""
    before = sidecar_client.get_sidecar_route()
    here = threading.current_thread()
    async with served(_language_server_app(bgp_workspace)) as port:
        sidecar_client.set_sidecar_route((port, sidecar_client.ROUTE_OWN))
        sidecar_client.set_sidecar_host_selection(port, {"group": None, "layers": []})
        # It runs in a thread of this process, and passes no call on itself.
        for reader in ("ivy_lsp.mcp.tools", "ivy_lsp.mcp.client"):
            monkeypatch.setattr(
                f"{reader}.get_sidecar_port",
                lambda: port if threading.current_thread() is here else None,
            )
        yield port
    sidecar_client.set_sidecar_route(before)
    sidecar_client.set_sidecar_host_selection(None, None)


def _tools_run_by_the_language_server() -> set[str]:
    """The tools of the calls that a server passed on to another one."""
    return {r["name"] for r in progress.records() if r["extra"].get("caller_call_id")}


_OK2 = {
    "relative_path": "protocol-testing/bgp/bgp_monitor.ivy",
    "line": 7,
    "formula_text": "ok2(src)",
}


@pytest.mark.mcp
async def test_a_readback_works_beside_a_running_language_server(
    bgp_workspace, language_server
):
    """Made, answered and reported here; counted by the Language Server's coverage."""
    write_fresh_index(bgp_workspace, "bgp")
    app = get_mcp_app(workspace_root=str(bgp_workspace))

    first = await _bgp(app, "ivy_coverage", "stats")
    prepared = await _bgp(app, "ivy_readback", "prepare", **_OK2)
    key = {"witness_hash": prepared["witness_hash"]}
    said = {"rendering": "The source satisfies ok2.", "model": "m"}
    recorded = await _bgp(app, "ivy_readback", "record", **key, **said)
    compared = {**key, "req_ids": ["rfc4271:4.2"], "answer": "matches"}
    answered = await _bgp(app, "ivy_readback", "answer", **compared)
    report = await _bgp(app, "ivy_readback", "report")
    after = await _bgp(app, "ivy_coverage", "stats")

    assert (recorded.get("total"), answered.get("answered")) == (1, *key.values())
    assert _answers(report) == _answers(after) == (1, 0, 2)
    assert (_answers(first), first["covered"]) == ((0, 0, 3), 3)
    assert _not_consulted(first) == _not_consulted(after) == []
    assert _tools_run_by_the_language_server() == {"ivy_coverage"}


@pytest.mark.mcp
async def test_a_language_server_says_what_would_give_it_readbacks_to_read(
    bgp_workspace, language_server
):
    """The remedy it names is true there: it works from the next call on."""
    app = get_mcp_app(workspace_root=str(bgp_workspace))
    ends = (
        " Tag coverage is unaffected; every covered requirement reads as unconfirmed "
        "for this reason alone."
    )

    unnamed = await _bgp(app, "ivy_coverage", "stats", protocol=None)
    without = await _bgp(app, "ivy_coverage", "stats")
    _store_readbacks(bgp_workspace, "bgp", _kept(ok2="matches"))
    after = await _bgp(app, "ivy_coverage", "stats")

    assert _not_consulted(unnamed) == [
        "Read-backs were not consulted: No protocol resolved; pass protocol= "
        "explicitly." + ends
    ]
    assert _not_consulted(without) == [
        "Read-backs were not consulted: No stored index for protocol 'bgp'; run "
        "ivy_index first." + ends
    ]
    assert (_answers(without), _answers(after)) == ((0, 0, 3), (1, 0, 2))
    assert _not_consulted(after) == []
    assert _tools_run_by_the_language_server() == {"ivy_coverage"}


@pytest.mark.mcp
async def test_an_index_that_appears_beside_a_stats_call_is_read_by_the_repeat(
    bgp_workspace, language_server, monkeypatch
):
    """The reply says that there is none, and that is no longer so."""
    app = get_mcp_app(workspace_root=str(bgp_workspace))

    def look_then_build(ctx, protocol):
        found = resolve_index_dir_anywhere(ctx, protocol)
        write_fresh_index(bgp_workspace, "bgp")
        return found

    with monkeypatch.context() as patched:
        patched.setattr(
            "ivy_lsp.mcp.tools.readback.resolve_index_dir_anywhere", look_then_build
        )
        first = await _bgp(app, "ivy_coverage", "stats")
    second = await _bgp(app, "ivy_coverage", "stats")
    third = await _bgp(app, "ivy_coverage", "stats")

    assert len(_not_consulted(first)) == 1
    assert _not_consulted(second) == _not_consulted(third) == []
    assert "recovered_from" not in second and "recovered_from" in third


@pytest.mark.mcp
async def test_an_answer_stored_while_stats_reads_is_read_by_the_repeat(
    bgp_workspace, monkeypatch
):
    _store_readbacks(bgp_workspace, "bgp", _kept(ok2=None))
    app = get_mcp_app(workspace_root=str(bgp_workspace))

    def load_then_answer(index_dir):
        found = read_stored_readbacks(index_dir)
        save_readbacks(index_dir, _kept(ok2="matches"))
        return found

    with monkeypatch.context() as patched:
        patched.setattr(
            "ivy_lsp.mcp.tools.readback.read_stored_readbacks", load_then_answer
        )
        first = await _bgp(app, "ivy_coverage", "stats")
    second = await _bgp(app, "ivy_coverage", "stats")

    assert (_answers(first), _answers(second)) == ((0, 0, 3), (1, 0, 2))


@pytest.mark.mcp
async def test_coverage_counts_the_answers_also_where_the_stored_indexes_did_not_load(
    bgp_workspace,
):
    """The answers lie beside the index, and need nothing of it."""
    _store_readbacks(bgp_workspace, "bgp", _kept(ok2="matches"))
    with patch.object(WorkspaceContext, "load", side_effect=RuntimeError("boom")):
        app = get_mcp_app(workspace_root=str(bgp_workspace))

    data = await _bgp(app, "ivy_coverage", "stats")
    report = await _bgp(app, "ivy_readback", "report")

    assert (_answers(data), _not_consulted(data)) == ((1, 0, 2), [])
    assert report["outcome"]["reason"] == "no_stored_index"


# ---------------------------------------------------------------------------
# The server answers other calls while the sources are read
# ---------------------------------------------------------------------------


@pytest.fixture
def slow_reading(monkeypatch):
    """Hold each reading of the stored read-backs until ``free`` is set.

    ``by`` lists the call that each one belongs to, and ``freed`` whether each one was
    freed while it waited.
    """
    held = SimpleNamespace(
        begun=threading.Event(), free=threading.Event(), by=[], freed=[]
    )

    def load_when_free(index_dir):
        held.by.append(get_call_id())
        held.begun.set()
        # A reading on the event loop would hold up the test itself: it goes on alone.
        held.freed.append(held.free.wait(10))
        return read_stored_readbacks(index_dir)

    monkeypatch.setattr(
        "ivy_lsp.mcp.tools.readback.read_stored_readbacks", load_when_free
    )
    yield held
    held.free.set()


async def _answered_during(held, app, reading) -> bool:
    """Whether *app* answers another call while the call *reading* still reads."""
    task = asyncio.create_task(reading)
    assert await asyncio.to_thread(held.begun.wait, 20)
    await app.call_tool("ivy_status", {"mode": "progress"})
    held.free.set()
    await task
    # What the call notes and shows from there is noted under its own id.
    assert held.by and None not in held.by
    # Not whether the call is done by now: it has more to wait for after its reading.
    return all(held.freed)


@pytest.mark.mcp
@pytest.mark.parametrize(
    "tool, args",
    [
        ("ivy_readback", {"mode": "report"}),
        ("ivy_readback", {"mode": "record", "rendering": "It is so.", "model": "m"}),
        (
            "ivy_readback",
            {"mode": "answer", "req_ids": ["rfc4271:4.2"], "answer": "matches"},
        ),
        ("ivy_coverage", {"mode": "stats"}),
    ],
    ids=["report", "record", "answer", "coverage"],
)
async def test_another_call_is_answered_while_the_sources_are_read(
    bgp_workspace, slow_reading, tool, args
):
    kept = _kept(ok2=None)
    _store_readbacks(bgp_workspace, "bgp", kept)
    app = get_mcp_app(workspace_root=str(bgp_workspace))
    if "rendering" in args or "answer" in args:
        args = {**args, "witness_hash": next(iter(kept))}

    call = _bgp(app, tool, args["mode"], **{k: args[k] for k in args if k != "mode"})

    assert await _answered_during(slow_reading, app, call)


@pytest.mark.mcp
async def test_another_call_is_answered_while_a_section_reads_the_sources(
    bgp_section_tree, slow_reading
):
    index = bgp_section_tree / BGP / ".ivy-index"
    index.mkdir()
    (index / "manifest.json").write_text("{}")
    app, _ctx = app_and_context(
        bgp_section_tree, stored_section_graph(bgp_section_tree)
    )
    await set_workspace(app, group="bgp")

    assert await _answered_during(slow_reading, app, section_result(app))
