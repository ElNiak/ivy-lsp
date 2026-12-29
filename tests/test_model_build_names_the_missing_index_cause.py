"""A model build with no stored index for a protocol says why, per protocol.

The build used to label every such protocol ``no index`` and, when a manifest
it never read sat on disk, log that it would rebuild that protocol "again at
every start until re-indexed". That is false when the index exists but this
process had not loaded it, or when the load itself failed. The load now records
each stored index it refuses (``WorkspaceContext.index_refusals``), and the
build names one of four causes:

- ``no stored index``: the load ran and recorded no refusal for the protocol;
- ``stored index refused: <reason>``: the load refused its stored index;
- ``the stored-index load failed: <error>``: the load failed, so no context;
- ``stored indexes not loaded``: no context, and no load failed.

Only a refused index (and a loaded index's own fault) keeps the every-start
line: the next start refuses or faults that same index again.
"""

from __future__ import annotations

import json
import logging
import os
from types import SimpleNamespace

import pytest

from ivy_lsp import __version__
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.nodes import RfcRequirement
from ivy_lsp.core.workspace.context import StalenessInfo, WorkspaceContext
from ivy_lsp.lsp.index_builder import INDEX_FORMAT_VERSION
from ivy_lsp.mcp import model_builder
from tests.helpers.log_records import without_session_notice

pytestmark = pytest.mark.unit

_OTHER_FORMAT = INDEX_FORMAT_VERSION - 1
_OTHER_FORMAT_REASON = (
    f"its format version is {_OTHER_FORMAT!r}; this engine reads {INDEX_FORMAT_VERSION}"
)
_CORRUPT_REASON = "manifest.json is corrupt or unreadable"
_MEMORY_ONLY = "Rebuilt in memory only"
_EVERY_START = "again at every start"
_ADVICE = (
    'rebuild it with ivy_index(protocol="quic"), or `ivy_lsp index <protocol dir>` '
    "in a shell"
)


@pytest.fixture
def ws(tmp_path, monkeypatch):
    """A workspace with a ``.ivyworkspace`` marker, so detection is not guessed."""
    marker = {
        "version": 3,
        "workspace_layers": [{"id": "default", "include_paths": ["protocol-testing"]}],
    }
    (tmp_path / ".ivyworkspace").write_text(json.dumps(marker))
    monkeypatch.delenv("IVY_WORKSPACE_ROOT", raising=False)
    return tmp_path


def _protocol(root, name: str):
    proto_dir = root / "protocol-testing" / name
    proto_dir.mkdir(parents=True, exist_ok=True)
    (proto_dir / f"{name}.ivy").write_text("#lang ivy1.7\n")
    return proto_dir


def _manifest(proto_dir, text: str) -> None:
    index_dir = proto_dir / ".ivy-index"
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "manifest.json").write_text(text)


def _good_manifest(proto_dir) -> None:
    source = proto_dir / f"{proto_dir.name}.ivy"
    _manifest(
        proto_dir,
        json.dumps(
            {
                "version": INDEX_FORMAT_VERSION,
                "files": {source.name: {"mtime": os.path.getmtime(source)}},
            }
        ),
    )


def _requirement(req_id: str) -> RfcRequirement:
    return RfcRequirement(
        id=req_id, rfc="RFC9000", section="4.1", text="...", level="MUST"
    )


# --- the load records each refusal ------------------------------------------


def test_the_load_records_why_it_refused_each_stored_index(ws):
    corrupt = _protocol(ws, "corrupt")
    _manifest(corrupt, "not valid json {{{")
    old = _protocol(ws, "old")
    _manifest(old, json.dumps({"version": _OTHER_FORMAT, "files": {}}))
    unversioned = _protocol(ws, "unversioned")
    _manifest(unversioned, json.dumps({"files": {}}))
    spelled = _protocol(ws, "spelled")
    _manifest(spelled, json.dumps({"version": str(INDEX_FORMAT_VERSION), "files": {}}))
    _protocol(ws, "unindexed")
    _good_manifest(_protocol(ws, "good"))

    ctx = WorkspaceContext.load(str(ws))

    assert sorted(ctx.protocol_indexes) == ["good"]
    assert ctx.index_refusals == {
        "corrupt": _CORRUPT_REASON,
        "old": _OTHER_FORMAT_REASON,
        "spelled": (
            f"its format version is '{INDEX_FORMAT_VERSION}'; "
            f"this engine reads {INDEX_FORMAT_VERSION}"
        ),
        "unversioned": (
            f"it records no format version; this engine reads {INDEX_FORMAT_VERSION}"
        ),
    }


def test_a_context_holds_no_refusal_until_a_load_records_one(ws):
    assert WorkspaceContext.detect_only(str(ws)).index_refusals == {}


# --- the build names each protocol's cause ----------------------------------


@pytest.fixture
def rebuilds(monkeypatch):
    """Make every protocol rebuild return a one-node model; record the roots."""
    roots: list[str] = []

    def _fake_build(root, find_files_fn, **kwargs):
        roots.append(root)
        model = SemanticModel()
        model.add_node(_requirement(f"rebuilt:{os.path.basename(root)}"))
        return model

    monkeypatch.setattr(
        "ivy_lsp.core.semantic.model_builder.build_semantic_model", _fake_build
    )
    return roots


def _build(root, rebuilds, ctx, caplog, **kwargs):
    """Build the model of *root*; return what was written and the INFO lines.

    Only ``quic`` is rebuilt, from its own directory, whatever the cause.

    Returns:
        ``(model, written, rebuilt_line, memory_only_lines)``.
    """
    written: list[dict] = []
    with caplog.at_level(logging.INFO, logger=model_builder.logger.name):
        model = model_builder.build_mcp_model(
            workspace_context=ctx,
            root=str(root),
            exclude_dirs=frozenset(),
            resolver=None,
            find_ivy_files_fn=lambda _r: ["protocol-testing/quic/quic.ivy"],
            write_model_fn=written.append,
            **kwargs,
        )
    assert rebuilds == [str(root / "protocol-testing" / "quic")]
    lines = [
        r.getMessage()
        for r in caplog.records
        if r.name == model_builder.logger.name and r.levelno == logging.INFO
    ]
    loaded = [m for m in lines if m.startswith("Loaded semantic model")]
    assert len(loaded) == 1, lines
    return model, written, loaded[0], [m for m in lines if _MEMORY_ONLY in m]


def _loaded_index(proto_dir, semantic_model, staleness: str, reason=None):
    return SimpleNamespace(
        manifest={"builder_version": __version__},
        semantic_model=semantic_model,
        index_dir=str(proto_dir / ".ivy-index"),
        staleness=StalenessInfo(staleness, 0, 0, reason=reason),
    )


def _loaded_context():
    """A context whose load ran, loaded no index and refused none."""
    return SimpleNamespace(
        has_index=lambda: False, protocol_indexes={}, index_refusals={}
    )


def test_a_protocol_the_load_found_no_manifest_for_reads_no_stored_index(
    tmp_path, rebuilds, caplog
):
    proto_dir = _protocol(tmp_path, "quic")

    model, written, rebuilt, memory_only = _build(
        tmp_path, rebuilds, _loaded_context(), caplog
    )

    assert model.get_node("rebuilt:quic") is not None
    assert rebuilt.endswith("(rebuilt quic(no stored index))"), rebuilt
    assert [list(w) for w in written] == [[str(proto_dir)]]
    assert memory_only == []


def test_a_refused_stored_index_is_named_with_its_reason(ws, rebuilds, caplog):
    """A workspace whose every manifest was refused has no index, but refusals."""
    proto_dir = _protocol(ws, "quic")
    _manifest(proto_dir, json.dumps({"version": _OTHER_FORMAT, "files": {}}))
    ctx = WorkspaceContext.load(str(ws))
    assert not ctx.has_index()

    _, written, rebuilt, memory_only = _build(ws, rebuilds, ctx, caplog)

    assert rebuilt.endswith(
        f"(rebuilt quic(stored index refused: {_OTHER_FORMAT_REASON}))"
    ), rebuilt
    assert written == []
    assert len(memory_only) == 1, memory_only
    assert _EVERY_START in memory_only[0]
    assert memory_only[0].endswith(f": quic ({_ADVICE}).")
    records = without_session_notice(caplog.records)
    [warning] = [r.getMessage() for r in records if r.levelname == "WARNING"]
    assert warning.endswith(f"was not loaded: {_OTHER_FORMAT_REASON}; {_ADVICE}")


def test_no_call_is_named_for_a_protocol_that_no_build_reads(ws, rebuilds, caplog):
    proto_dir = _protocol(ws, "quic")
    (proto_dir / "test").mkdir()
    (proto_dir / "quic.ivy").rename(proto_dir / "test" / "quic.ivy")
    _manifest(proto_dir, json.dumps({"version": _OTHER_FORMAT, "files": {}}))
    ctx = WorkspaceContext.load(str(ws))

    _, _, _, memory_only = _build(ws, rebuilds, ctx, caplog)

    assert len(memory_only) == 1 and memory_only[0].endswith(": quic.")
    assert _OTHER_FORMAT_REASON in caplog.text
    assert "rebuild it with" not in caplog.text


def test_a_closed_protocol_is_named_as_absent_from_the_model(ws, caplog):
    _protocol(ws, "quic")
    closed = _protocol(ws, "closed")
    closed.chmod(0)
    try:
        model_builder.build_mcp_model(
            workspace_context=None,
            root=str(ws),
            exclude_dirs=frozenset(),
            resolver=None,
            find_ivy_files_fn=lambda _r: ["protocol-testing/quic/quic.ivy"],
        )
    finally:
        closed.chmod(0o755)

    assert (
        f"Protocol closed is absent from the semantic model: {closed} cannot be "
        "read or entered. Change its permissions."
    ) in caplog.text


def test_a_refusal_is_read_beside_another_protocols_loaded_index(
    tmp_path, rebuilds, caplog
):
    fresh_dir = _protocol(tmp_path, "fresh")
    quic_dir = _protocol(tmp_path, "quic")
    _manifest(quic_dir, "not valid json {{{")
    cached = SemanticModel()
    cached.add_node(_requirement("cached:1"))
    ctx = SimpleNamespace(
        has_index=lambda: True,
        protocol_indexes={"fresh": _loaded_index(fresh_dir, cached, "fresh")},
        index_refusals={"quic": _CORRUPT_REASON},
    )

    model, _, rebuilt, memory_only = _build(tmp_path, rebuilds, ctx, caplog)

    assert model.get_node("cached:1") is not None
    assert rebuilt.endswith(
        f"(rebuilt quic(stored index refused: {_CORRUPT_REASON}))"
    ), rebuilt
    assert len(memory_only) == 1 and _EVERY_START in memory_only[0]


def test_a_failed_load_is_named_and_predicts_nothing(tmp_path, rebuilds, caplog):
    _good_manifest(_protocol(tmp_path, "quic"))

    _, written, rebuilt, memory_only = _build(
        tmp_path, rebuilds, None, caplog, stored_index_load_error="RuntimeError: boom"
    )

    assert rebuilt.endswith(
        "(rebuilt quic(the stored-index load failed: RuntimeError: boom))"
    ), rebuilt
    assert written == []
    assert len(memory_only) == 1, memory_only
    line = memory_only[0]
    assert "quic" in line and "RuntimeError: boom" in line
    assert _EVERY_START not in line
    assert "ivy_index" not in line


def test_a_state_that_never_loads_reads_not_loaded_and_predicts_nothing(
    tmp_path, rebuilds, caplog
):
    _good_manifest(_protocol(tmp_path, "quic"))

    _, written, rebuilt, memory_only = _build(tmp_path, rebuilds, None, caplog)

    assert rebuilt.endswith("(rebuilt quic(stored indexes not loaded))"), rebuilt
    assert written == []
    assert len(memory_only) == 1, memory_only
    line = memory_only[0]
    assert "quic" in line
    assert _EVERY_START not in line
    assert "ivy_index" not in line


def test_a_manifest_the_load_never_read_predicts_nothing(tmp_path, rebuilds, caplog):
    """The load ran, recorded no refusal, and yet a manifest is on disk now.

    The next start reads that manifest, so "again at every start" is not true.
    """
    _good_manifest(_protocol(tmp_path, "quic"))

    _, written, rebuilt, memory_only = _build(
        tmp_path, rebuilds, _loaded_context(), caplog
    )

    assert rebuilt.endswith("(rebuilt quic(no stored index))"), rebuilt
    assert written == []
    assert len(memory_only) == 1, memory_only
    assert "quic" in memory_only[0] and _EVERY_START not in memory_only[0]


@pytest.mark.parametrize("reason", [None, "it was built with other folders"])
def test_a_stale_loaded_index_keeps_its_label_and_the_every_start_line(
    tmp_path, rebuilds, caplog, reason
):
    proto_dir = _protocol(tmp_path, "quic")
    ctx = SimpleNamespace(
        has_index=lambda: True,
        protocol_indexes={
            "quic": _loaded_index(proto_dir, None, "stale_major", reason)
        },
        index_refusals={},
    )

    _, written, rebuilt, memory_only = _build(tmp_path, rebuilds, ctx, caplog)

    label = "stale_major" if reason is None else f"stale_major: {reason}"
    assert rebuilt.endswith(f"(rebuilt quic({label}))"), rebuilt
    assert written == []
    assert len(memory_only) == 1 and _EVERY_START in memory_only[0]
    assert "ivy_index" in memory_only[0]
