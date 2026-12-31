"""Engine Landing ticket 13 (tickets 49 rulings 1, 5, 7; map #9 tickets 03, 04).

``_load_pickle`` answered every unreadable artifact with ``None`` and left the
file where it was, so a truncated, garbage or stale pickle was rediscovered
every session (the ``patterns`` requirement graph cost a 645-file rebuild at
every start). Every exception from loading a pickle -- ``OSError`` included --
now renames the file to ``<name>.corrupt-<stamp>``, logs one WARNING that names
the shape, and returns ``None`` so the rebuild follows.

Shapes: ``truncated gzip`` (``EOFError`` "end-of-stream"), ``truncated pickle``
(``EOFError`` "Ran out of input"), ``garbage`` (``gzip.BadGzipFile``), ``stale``
(``StalePickleFormat``), and ``unloadable (<ExcType>: <msg>)`` for the rest.

Engine Landing ticket 450 gives the semantic model a format stamp of its own,
checked on unpickling as the requirement graph's is. Both guards raise one
exception, ``StalePickleFormat``, and ``stale`` is told by that type, not by the
graph's message. The stale shapes are a model with no stamp, a model with
another stamp, and a graph with no stamp. Since an index of another format is
refused whole before a pickle is read, the one place a stale pickle meets the
loader is beside a manifest of this engine's format: such a pickle is
quarantined there and the rest of the protocol's index is kept.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import pickle
import re
import sys
import types

import pytest
from _protocol_tree import IVY_SOURCE, write_gzip_pickle

from ivy_lsp.core.analysis.requirement_graph import (
    REQUIREMENT_GRAPH_FORMAT,
    RequirementGraph,
    RequirementNode,
)
from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
from ivy_lsp.core.semantic import model as model_module
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.nodes import RfcRequirement
from ivy_lsp.core.workspace import context as context_module
from ivy_lsp.core.workspace.context import WorkspaceContext, _load_pickle
from ivy_lsp.infra.utils import serialization
from ivy_lsp.lsp.index_builder import INDEX_FORMAT_VERSION
from tests.helpers.module_table import packages_dropped

pytestmark = pytest.mark.unit

_STAMP = r"\d{8}T\d{6}"
_LOGGER_NAME = context_module.logger.name


def _truncated_gzip(path):
    payload = pickle.dumps({f"key-{i}": os.urandom(16).hex() for i in range(600)})
    whole = gzip.compress(payload)
    path.write_bytes(whole[: len(whole) // 2])


def _truncated_pickle(path):
    path.write_bytes(gzip.compress(b""))


def _garbage(path):
    path.write_bytes(b"not a pickle")


def _stale(path):
    graph = ScopedRequirementModel()
    del graph.__dict__["_format"]  # 04's `got None`: a graph that predates the stamp
    with gzip.open(str(path), "wb") as f:
        pickle.dump(graph, f, protocol=pickle.HIGHEST_PROTOCOL)


def _unstamped_model(path):
    model = model_module.SemanticModel()
    # Every model stored at format 29 or before carries no stamp.
    del model.__dict__["_format"]
    write_gzip_pickle(path, model)


def _wrong_stamp_model(path):
    # Another engine's model format: built while the number is the next one,
    # then loaded under the current one.
    with pytest.MonkeyPatch.context() as m:
        m.setattr(
            model_module,
            "SEMANTIC_MODEL_FORMAT",
            model_module.SEMANTIC_MODEL_FORMAT + 1,
        )
        model = model_module.SemanticModel()
    write_gzip_pickle(path, model)


def _current_model():
    model = model_module.SemanticModel()
    model.add_node(
        RfcRequirement(
            id="rfc4271:4.1", rfc="RFC4271", section="4.1", text="", level="MUST"
        )
    )
    return model


def _current_graph():
    graph = ScopedRequirementModel()
    graph.add_requirement(
        RequirementNode(
            id="/f:1",
            kind="require",
            formula_text="true",
            line=1,
            start_col=0,
            file="/f",
            monitor_action="act",
            mixin_kind="before",
            extraction_tier="ast",
        )
    )
    return graph


def _model_kept(model):
    return (
        type(model) is model_module.SemanticModel
        and model.get_node("rfc4271:4.1") is not None
    )


def _graph_kept(graph):
    return type(graph) is ScopedRequirementModel and list(graph.requirements) == [
        "/f:1"
    ]


def _model_error(got):
    return (
        "Stale SemanticModel pickle format: expected "
        f"{model_module.SEMANTIC_MODEL_FORMAT!r}, got {got}"
    )


def _graph_error(got):
    return (
        "Stale RequirementGraph pickle format: expected "
        f"{REQUIREMENT_GRAPH_FORMAT!r}, got {got}"
    )


def _unloadable(path, module_name="ivy_lsp.vanished_module"):
    module = types.ModuleType(module_name)
    ghost = type("Ghost", (), {})
    ghost.__module__ = module_name
    module.Ghost = ghost
    with packages_dropped(module_name):
        sys.modules[module_name] = module
        with gzip.open(str(path), "wb") as f:
            pickle.dump(ghost(), f)


def _foreign(path):
    # The name of a module of the engine starts with "ivy_lsp.", this one's does not.
    _unloadable(path, "ivy_lsp_vanished_module")


# (id, fixture writer, text the log must carry for that shape)
_CASES = [
    ("truncated-gzip", _truncated_gzip, "truncated gzip"),
    ("truncated-pickle", _truncated_pickle, "truncated pickle"),
    ("garbage", _garbage, "garbage"),
    ("stale", _stale, "stale"),
    (
        "unloadable",
        _unloadable,
        "unloadable (UnpicklingError: it names ivy_lsp.vanished_module.Ghost,",
    ),
    ("foreign", _foreign, "unloadable (UnpicklingError:"),
]

# (id, fixture writer, artifact the pickle holds, the error its guard raises)
_STALE_SHAPES = [
    (
        "model-unstamped",
        _unstamped_model,
        "semantic_model",
        lambda: _model_error("None"),
    ),
    (
        "model-wrong-stamp",
        _wrong_stamp_model,
        "semantic_model",
        lambda: _model_error(repr(model_module.SEMANTIC_MODEL_FORMAT + 1)),
    ),
    ("graph-unstamped", _stale, "requirement_graph", lambda: _graph_error("None")),
]


def _siblings(path):
    return sorted(
        p
        for p in path.parent.iterdir()
        if re.fullmatch(rf"{re.escape(path.name)}\.corrupt-{_STAMP}", p.name)
    )


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.parametrize(
    "write_fixture,shape",
    [(w, s) for _i, w, s in _CASES],
    ids=[i for i, _w, _s in _CASES],
)
def test_a_bad_pickle_is_quarantined_by_rename_and_named(
    tmp_path, caplog, write_fixture, shape
):
    path = tmp_path / "semantic_model.pickle.gz"
    write_fixture(path)
    original = path.read_bytes()

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        result = _load_pickle(str(path), "semantic_model", "quic")

    assert result is None
    assert not path.exists(), "the bad pickle was left in place"
    moved = _siblings(path)
    assert len(moved) == 1, [p.name for p in tmp_path.iterdir()]
    assert moved[0].read_bytes() == original
    logged = _warnings(caplog)
    assert any(
        shape in m and "semantic_model" in m and "quic" in m and moved[0].name in m
        for m in logged
    ), logged
    assert any(str(path) in m for m in logged), logged


def test_an_oserror_from_opening_the_pickle_is_quarantined_too(
    tmp_path, caplog, monkeypatch
):
    path = tmp_path / "requirement_graph.pickle.gz"
    path.write_bytes(gzip.compress(pickle.dumps({"fine": True})))

    def _denied(*_args, **_kwargs):
        raise PermissionError("permission denied")

    monkeypatch.setattr("ivy_lsp.core.workspace.context.gzip.GzipFile", _denied)
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        result = _load_pickle(str(path), "requirement_graph", "quic")

    assert result is None
    assert not path.exists()
    assert len(_siblings(path)) == 1
    assert any(
        "unloadable (PermissionError:" in m and "requirement_graph" in m
        for m in _warnings(caplog)
    ), _warnings(caplog)


def test_a_rename_that_finds_the_file_gone_is_not_an_error(
    tmp_path, caplog, monkeypatch
):
    """Another process quarantined it first (``workflow_state.py``'s precedent)."""
    path = tmp_path / "semantic_model.pickle.gz"
    path.write_bytes(b"not a pickle")

    def _vanish_then_fail(*_args, **_kwargs):
        os.unlink(path)
        raise EOFError("Compressed file ended before the end-of-stream marker")

    monkeypatch.setattr(
        "ivy_lsp.core.workspace.context.gzip.GzipFile", _vanish_then_fail
    )
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        result = _load_pickle(str(path), "semantic_model", "quic")

    assert result is None
    assert _siblings(path) == []
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert not [r for r in caplog.records if r.exc_info is not None]


def test_any_other_rename_failure_warns_and_returns_none(tmp_path, caplog, monkeypatch):
    path = tmp_path / "semantic_model.pickle.gz"
    path.write_bytes(b"not a pickle")

    def _refuse(*_args, **_kwargs):
        raise PermissionError("rename refused")

    monkeypatch.setattr(os, "rename", _refuse)
    monkeypatch.setattr(os, "replace", _refuse)
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        result = _load_pickle(str(path), "semantic_model", "quic")

    assert result is None
    assert path.exists()
    assert any(
        ".corrupt-" in m and "rename refused" in m for m in _warnings(caplog)
    ), _warnings(caplog)


def test_a_missing_pickle_is_none_without_a_rename_or_a_warning(tmp_path, caplog):
    path = tmp_path / "semantic_model.pickle.gz"

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        assert _load_pickle(str(path), "semantic_model", "quic") is None

    assert list(tmp_path.iterdir()) == []
    assert _warnings(caplog) == []


def test_a_good_pickle_still_loads_and_stays_put(tmp_path):
    path = tmp_path / "semantic_model.pickle.gz"
    path.write_bytes(gzip.compress(pickle.dumps(SemanticModel())))

    loaded = _load_pickle(str(path), "semantic_model", "quic")

    assert isinstance(loaded, SemanticModel)
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


def test_the_loader_quarantines_a_truncated_model_and_keeps_the_protocol(tmp_path):
    """Through ``WorkspaceContext.load``: the rebuild is triggered by ``None``."""
    import json
    import time

    proto_dir = tmp_path / "protocol-testing" / "quic"
    index_dir = proto_dir / ".ivy-index"
    index_dir.mkdir(parents=True)
    source = proto_dir / "types.ivy"
    source.write_text("#lang ivy1.7\ntype t\n")
    (index_dir / "manifest.json").write_text(
        json.dumps(
            {
                "version": INDEX_FORMAT_VERSION,
                "created": time.time(),
                "files": {"types.ivy": {"mtime": os.path.getmtime(source)}},
            }
        )
    )
    _truncated_gzip(index_dir / "semantic_model.pickle.gz")

    ctx = WorkspaceContext.load(str(tmp_path))

    assert "quic" in ctx.protocol_indexes
    assert ctx.protocol_indexes["quic"].semantic_model is None
    assert not (index_dir / "semantic_model.pickle.gz").exists()
    assert len(_siblings(index_dir / "semantic_model.pickle.gz")) == 1


def test_a_file_replaced_during_the_read_is_not_quarantined(
    tmp_path, caplog, monkeypatch
):
    """A writer's atomic replace lands after the reader opened the bad inode."""
    path = tmp_path / "semantic_model.pickle.gz"
    write_gzip_pickle(path, _current_graph())
    good = gzip.compress(pickle.dumps({"fresh": "from the writer"}))

    def _replace_then_fail(_graph, _state):
        replacement = tmp_path / "incoming.tmp"
        replacement.write_bytes(good)
        os.replace(replacement, path)
        raise EOFError("Ran out of input")

    monkeypatch.setattr(RequirementGraph, "__setstate__", _replace_then_fail)
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        result = _load_pickle(str(path), "semantic_model", "quic")

    assert result is None
    assert path.read_bytes() == good
    assert _siblings(path) == []
    assert any(
        "changed during the read" in m and str(path) in m for m in _warnings(caplog)
    ), _warnings(caplog)


# --- the format stamps (Engine Landing ticket 450) ---------------------------


@pytest.mark.parametrize(
    "write_fixture,artifact,error",
    [(w, a, e) for _i, w, a, e in _STALE_SHAPES],
    ids=[i for i, _w, _a, _e in _STALE_SHAPES],
)
def test_a_stale_pickle_is_quarantined_and_named_stale(
    tmp_path, caplog, write_fixture, artifact, error
):
    path = tmp_path / f"{artifact}.pickle.gz"
    write_fixture(path)
    original = path.read_bytes()

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        result = _load_pickle(str(path), artifact, "quic")

    assert result is None
    assert not path.exists(), "the stale pickle was left in place"
    moved = _siblings(path)
    assert len(moved) == 1, [p.name for p in tmp_path.iterdir()]
    assert moved[0].read_bytes() == original
    logged = _warnings(caplog)
    assert len(logged) == 1, logged
    assert f"{artifact} pickle for protocol quic (stale): {error()}" in logged[0]
    assert moved[0].name in logged[0]


@pytest.mark.parametrize(
    "write_fixture,error",
    [(w, e) for _i, w, _a, e in _STALE_SHAPES],
    ids=[i for i, _w, _a, _e in _STALE_SHAPES],
)
def test_unpickling_a_stale_shape_raises_the_shared_stale_signal(
    tmp_path, write_fixture, error
):
    path = tmp_path / "artifact.pickle.gz"
    write_fixture(path)

    with gzip.open(str(path), "rb") as f:
        with pytest.raises(serialization.StalePickleFormat, match=re.escape(error())):
            pickle.load(f)  # noqa: S301


def _load_raising(tmp_path, monkeypatch, caplog, exc):
    """Load a pickle whose unpickling raises *exc*; return the WARNINGs logged."""
    path = tmp_path / "requirement_graph.pickle.gz"
    write_gzip_pickle(path, _current_graph())

    def _raise(_graph, _state):
        raise exc

    monkeypatch.setattr(RequirementGraph, "__setstate__", _raise)
    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        assert _load_pickle(str(path), "requirement_graph", "quic") is None
    assert len(_siblings(path)) == 1
    return _warnings(caplog)


def test_a_plain_value_error_with_the_graph_guard_message_is_not_stale(
    tmp_path, monkeypatch, caplog
):
    message = _graph_error("None")

    logged = _load_raising(tmp_path, monkeypatch, caplog, ValueError(message))

    assert any(
        f"requirement_graph pickle for protocol quic (unloadable (ValueError: "
        f"{message})): {message}" in m
        for m in logged
    ), logged
    assert not any("(stale)" in m for m in logged), logged


def test_a_stale_pickle_format_with_any_message_is_named_stale(
    tmp_path, monkeypatch, caplog
):
    assert issubclass(serialization.StalePickleFormat, ValueError)
    exc = serialization.StalePickleFormat("any text at all")

    logged = _load_raising(tmp_path, monkeypatch, caplog, exc)

    assert any(
        "requirement_graph pickle for protocol quic (stale): any text at all" in m
        for m in logged
    ), logged


@pytest.mark.parametrize(
    "build,artifact,kept",
    [
        (_current_model, "semantic_model", _model_kept),
        (_current_graph, "requirement_graph", _graph_kept),
    ],
    ids=["model", "graph"],
)
def test_a_current_format_pickle_round_trips_and_stays_put(
    tmp_path, caplog, build, artifact, kept
):
    path = tmp_path / f"{artifact}.pickle.gz"
    write_gzip_pickle(path, build())
    original = path.read_bytes()

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        loaded = _load_pickle(str(path), artifact, "quic")

    assert kept(loaded), loaded
    assert [p.name for p in tmp_path.iterdir()] == [path.name]
    assert path.read_bytes() == original
    assert _warnings(caplog) == []


# --- a stale pickle beside a manifest of this engine's format -----------------

_SYMBOLS = {"bgp_types.ivy": [{"name": "t", "kind": 5, "range": [1, 5, 1, 6]}]}


def _index_beside_a_current_manifest(tmp_path, monkeypatch):
    """A ``bgp`` index whose manifest is of this engine's format."""
    marker = {
        "version": 3,
        "workspace_layers": [{"id": "default", "include_paths": ["protocol-testing"]}],
    }
    (tmp_path / ".ivyworkspace").write_text(json.dumps(marker))
    monkeypatch.delenv("IVY_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("IVY_LSP_WORKSPACE_HINT", raising=False)
    home = tmp_path / "protocol-testing" / "bgp"
    index_dir = home / ".ivy-index"
    index_dir.mkdir(parents=True)
    source = home / "bgp_types.ivy"
    source.write_text(IVY_SOURCE)
    (index_dir / "manifest.json").write_text(
        json.dumps(
            {
                "version": INDEX_FORMAT_VERSION,
                "protocol": "bgp",
                "files": {"bgp_types.ivy": {"mtime": os.path.getmtime(source)}},
            }
        )
    )
    (index_dir / "symbols.json").write_text(json.dumps(_SYMBOLS))
    return index_dir


# (id, stale writer, its artifact, the other artifact, that one's builder and check)
_BESIDE = [
    (
        "model-unstamped",
        _unstamped_model,
        "semantic_model",
        "requirement_graph",
        _current_graph,
        _graph_kept,
    ),
    (
        "model-wrong-stamp",
        _wrong_stamp_model,
        "semantic_model",
        "requirement_graph",
        _current_graph,
        _graph_kept,
    ),
    (
        "graph-unstamped",
        _stale,
        "requirement_graph",
        "semantic_model",
        _current_model,
        _model_kept,
    ),
]


@pytest.mark.parametrize(
    "write_stale,stale,other,build_other,other_kept",
    [row[1:] for row in _BESIDE],
    ids=[row[0] for row in _BESIDE],
)
def test_a_stale_pickle_beside_a_current_manifest_is_quarantined_and_named_stale(
    tmp_path, monkeypatch, caplog, write_stale, stale, other, build_other, other_kept
):
    """Through ``WorkspaceContext.load``: the protocol loads, the pickle reads None."""
    index_dir = _index_beside_a_current_manifest(tmp_path, monkeypatch)
    stale_path = index_dir / f"{stale}.pickle.gz"
    other_path = index_dir / f"{other}.pickle.gz"
    write_stale(stale_path)
    write_gzip_pickle(other_path, build_other())
    stale_bytes = stale_path.read_bytes()
    other_bytes = other_path.read_bytes()

    with caplog.at_level(logging.INFO, logger=_LOGGER_NAME):
        ctx = WorkspaceContext.load(str(tmp_path))

    assert "bgp" not in ctx.index_refusals, ctx.index_refusals
    idx = ctx.protocol_indexes["bgp"]
    assert getattr(idx, stale) is None
    assert not stale_path.exists(), "the stale pickle was left in place"
    moved = _siblings(stale_path)
    assert len(moved) == 1, [p.name for p in index_dir.iterdir()]
    assert moved[0].read_bytes() == stale_bytes
    assert any(
        f"{stale} pickle for protocol bgp (stale)" in m and moved[0].name in m
        for m in _warnings(caplog)
    ), _warnings(caplog)
    # The rest of the protocol's index is kept, read and in place.
    assert other_kept(getattr(idx, other)), getattr(idx, other)
    assert other_path.read_bytes() == other_bytes
    assert idx.symbols == _SYMBOLS
    assert sorted(p.name for p in index_dir.iterdir()) == sorted(
        ["manifest.json", "symbols.json", other_path.name, moved[0].name]
    )
