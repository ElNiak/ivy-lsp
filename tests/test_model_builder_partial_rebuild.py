"""One stale protocol must not cost a whole-workspace rebuild.

Strategy 1 merged every protocol's cached model and then threw the result
away unless *all* of them were usable, so a single stale protocol out of
seven forced a full rebuild -- the measured 600s model-build stall. It now
rebuilds only the protocols the cache could not supply.

Each protocol's model is also stored on its own (map #9 ticket 15 ruling 3).
The write-back used to put the one merged workspace model into every
protocol's ``.ivy-index/``: measured 2026-10-06, six directories held six
copies of a model with no node at all for two of the six protocols.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import pickle
from types import SimpleNamespace

import pytest

from ivy_lsp import __version__
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.nodes import RfcRequirement, SymbolNode
from ivy_lsp.core.workspace.context import StalenessInfo
from ivy_lsp.mcp import model_builder

pytestmark = pytest.mark.unit


def _node(req_id: str) -> RfcRequirement:
    return RfcRequirement(
        id=req_id, rfc="RFC9000", section="4.1", text="...", level="MUST"
    )


def _model(req_id: str) -> SemanticModel:
    model = SemanticModel()
    model.add_node(_node(req_id))
    return model


def _index(proto_dir, semantic_model, staleness="fresh"):
    return SimpleNamespace(
        manifest={"builder_version": __version__},
        semantic_model=semantic_model,
        index_dir=str(proto_dir / ".ivy-index"),
        staleness=StalenessInfo(staleness, 0, 0),
    )


# --- the file-scoping helper -----------------------------------------------


def test_protocol_files_are_filtered_and_rebased():
    files = ["protocol-testing/a/x.ivy", "protocol-testing/b/y.ivy"]

    scoped = model_builder._protocol_files(files, "/ws", "/ws/protocol-testing/a")

    assert scoped == ["x.ivy"]


def test_protocol_files_at_the_root_returns_everything():
    files = ["x.ivy", "sub/y.ivy"]

    assert model_builder._protocol_files(files, "/ws", "/ws") == files


# --- the partial rebuild ----------------------------------------------------


def _run(tmp_path, monkeypatch, staleness="stale_major", cached=True, indexed=True):
    """Two protocols, one usable and one not; record every rebuild call.

    Args:
        tmp_path: The workspace root.
        monkeypatch: Replaces the semantic-model builder with a recorder.
        staleness: The second protocol's manifest staleness.
        cached: Whether the second protocol's index holds a model pickle.
        indexed: Whether the second protocol's index was loaded at all.

    Returns:
        ``(model, calls, written, stale_dir)``.
    """
    fresh_dir = tmp_path / "protocol-testing" / "fresh"
    stale_dir = tmp_path / "protocol-testing" / "stale"
    for d in (fresh_dir, stale_dir):
        d.mkdir(parents=True, exist_ok=True)
    (stale_dir / "s.ivy").write_text("#lang ivy1.7\n")
    (fresh_dir / "f.ivy").write_text("#lang ivy1.7\n")

    calls: list[tuple[str, list[str]]] = []

    def _fake_build(root, find_files_fn, **kwargs):
        calls.append((root, list(find_files_fn(root))))
        return _model("rebuilt:1")

    monkeypatch.setattr(
        "ivy_lsp.core.semantic.model_builder.build_semantic_model", _fake_build
    )

    written: list[dict] = []
    indexes = {"fresh": _index(fresh_dir, _model("cached:1"))}
    if indexed:
        indexes["stale"] = _index(
            stale_dir, _model("stale:1") if cached else None, staleness=staleness
        )
    ctx = SimpleNamespace(
        has_index=lambda: True, protocol_indexes=indexes, index_refusals={}
    )

    model = model_builder.build_mcp_model(
        workspace_context=ctx,
        root=str(tmp_path),
        exclude_dirs=frozenset(),
        resolver=None,
        find_ivy_files_fn=lambda _r: [
            "protocol-testing/fresh/f.ivy",
            "protocol-testing/stale/s.ivy",
        ],
        write_model_fn=written.append,
    )
    return model, calls, written, stale_dir


def test_only_the_stale_protocol_is_rebuilt(tmp_path, monkeypatch):
    """The rebuild is scoped to the stale protocol, not the workspace root.

    Passing the workspace root here would rebuild everything while looking
    like a targeted rebuild -- the exact failure `_protocol_files` exists to
    prevent, since the cached file finder ignores the root it is given.
    """
    _, calls, _, stale_dir = _run(tmp_path, monkeypatch)

    assert len(calls) == 1, "expected exactly one protocol rebuild"
    root, files = calls[0]
    assert root == str(stale_dir)
    assert files == ["s.ivy"]


def test_the_cached_protocol_survives_the_rebuild(tmp_path, monkeypatch):
    model, _, _, _ = _run(tmp_path, monkeypatch)

    assert model is not None
    assert model.get_node("cached:1") is not None, "fresh protocol was discarded"
    assert model.get_node("rebuilt:1") is not None, "rebuild was not merged in"


def test_a_stale_protocol_is_rebuilt_but_not_written(tmp_path, monkeypatch):
    """A model is never written under a manifest that describes other sources.

    The manifest is what the next start reads to decide the pickle is usable.
    It still says ``stale_major`` after a model-only write, so the pickle would
    be rejected again -- and would be served as fresh if the sources were ever
    reverted to what the manifest describes.
    """
    model, calls, written, _ = _run(tmp_path, monkeypatch, staleness="stale_major")

    assert len(calls) == 1
    assert model.get_node("rebuilt:1") is not None
    assert written == []


def test_a_missing_pickle_under_a_usable_manifest_is_rebuilt_and_written(
    tmp_path, monkeypatch
):
    """Otherwise the same protocol is rebuilt on every single startup."""
    _, calls, written, stale_dir = _run(
        tmp_path, monkeypatch, staleness="fresh", cached=False
    )

    assert len(calls) == 1
    assert len(written) == 1
    assert list(written[0]) == [str(stale_dir)]
    persisted = written[0][str(stale_dir)]
    assert persisted.get_node("rebuilt:1") is not None
    assert persisted.get_node("cached:1") is None, "another protocol was written"


def test_a_protocol_with_no_index_is_rebuilt_and_bootstrapped(tmp_path, monkeypatch):
    """A sourced protocol that was never indexed is in the model, not dropped."""
    model, calls, written, stale_dir = _run(tmp_path, monkeypatch, indexed=False)

    assert calls == [(str(stale_dir), ["s.ivy"])]
    assert model.get_node("cached:1") is not None
    assert model.get_node("rebuilt:1") is not None
    assert [list(models) for models in written] == [[str(stale_dir)]]


def test_an_unloaded_index_with_a_manifest_on_disk_is_not_written(
    tmp_path, monkeypatch
):
    """A manifest nobody read cannot vouch for a model either."""
    index_dir = tmp_path / "protocol-testing" / "stale" / ".ivy-index"
    index_dir.mkdir(parents=True)
    (index_dir / "manifest.json").write_text(json.dumps({"version": 2, "files": {}}))

    model, calls, written, _ = _run(tmp_path, monkeypatch, indexed=False)

    assert len(calls) == 1
    assert model.get_node("rebuilt:1") is not None
    assert written == []


def test_a_sourced_protocol_the_finder_misses_is_reported(
    tmp_path, monkeypatch, caplog
):
    """A protocol with sources that discovery returns none of is named, loudly.

    It was skipped as though it had no sources, so its nodes were silently
    absent from the model.
    """
    fresh_dir = tmp_path / "protocol-testing" / "fresh"
    missed_dir = tmp_path / "protocol-testing" / "missed"
    for d in (fresh_dir, missed_dir):
        d.mkdir(parents=True)
    (missed_dir / "m.ivy").write_text("#lang ivy1.7\n")

    def _fail(*args, **kwargs):
        raise AssertionError("nothing was discovered to rebuild")

    monkeypatch.setattr(
        "ivy_lsp.core.semantic.model_builder.build_semantic_model", _fail
    )
    ctx = SimpleNamespace(
        has_index=lambda: True,
        index_refusals={},
        protocol_indexes={
            "fresh": _index(fresh_dir, _model("cached:1")),
            "missed": _index(missed_dir, None, staleness="stale_major"),
        },
    )

    with caplog.at_level(logging.WARNING, logger=model_builder.logger.name):
        model = model_builder.build_mcp_model(
            workspace_context=ctx,
            root=str(tmp_path),
            exclude_dirs=frozenset(),
            resolver=None,
            find_ivy_files_fn=lambda _r: ["protocol-testing/fresh/f.ivy"],
        )

    assert model.get_node("cached:1") is not None
    warnings = [
        r.getMessage()
        for r in caplog.records
        if r.name == model_builder.logger.name and r.levelno == logging.WARNING
    ]
    assert len(warnings) == 1
    assert "missed" in warnings[0]


def test_nothing_is_rebuilt_or_written_when_every_protocol_is_usable(
    tmp_path, monkeypatch
):
    _, calls, written, _ = _run(tmp_path, monkeypatch, staleness="fresh")

    assert calls == []
    assert written == []


def test_a_failed_rebuild_falls_through_to_the_full_build(tmp_path, monkeypatch):
    """A partial model is never served: better slow than quietly incomplete."""
    fresh_dir = tmp_path / "protocol-testing" / "fresh"
    stale_dir = tmp_path / "protocol-testing" / "stale"
    for d in (fresh_dir, stale_dir):
        d.mkdir(parents=True)

    roots: list[str] = []

    def _fake_build(root, find_files_fn, **kwargs):
        roots.append(root)
        # Fail the scoped rebuild; succeed for the whole-workspace fallback.
        return None if root != str(tmp_path) else _model("full:1")

    monkeypatch.setattr(
        "ivy_lsp.core.semantic.model_builder.build_semantic_model", _fake_build
    )

    ctx = SimpleNamespace(
        has_index=lambda: True,
        index_refusals={},
        protocol_indexes={
            "fresh": _index(fresh_dir, _model("cached:1")),
            "stale": _index(stale_dir, _model("stale:1"), staleness="stale_major"),
        },
    )

    written: list[dict] = []
    model = model_builder.build_mcp_model(
        workspace_context=ctx,
        root=str(tmp_path),
        exclude_dirs=frozenset(),
        resolver=None,
        find_ivy_files_fn=lambda _r: ["protocol-testing/stale/s.ivy"],
        write_model_fn=written.append,
    )

    assert roots[-1] == str(tmp_path), "expected the full-workspace fallback"
    assert model is not None
    assert model.get_node("full:1") is not None
    assert model.get_node("cached:1") is None, "a partial merge must not be served"
    assert written == [], "a whole-workspace model belongs to no protocol"


def test_a_protocol_with_no_sources_is_not_a_failure(tmp_path, monkeypatch):
    """`patterns` holds no .ivy files permanently; that must not block the merge."""
    fresh_dir = tmp_path / "protocol-testing" / "fresh"
    empty_dir = tmp_path / "protocol-testing" / "empty"
    for d in (fresh_dir, empty_dir):
        d.mkdir(parents=True)

    def _fail(*args, **kwargs):
        raise AssertionError("must not rebuild a protocol with no sources")

    monkeypatch.setattr(
        "ivy_lsp.core.semantic.model_builder.build_semantic_model", _fail
    )

    ctx = SimpleNamespace(
        has_index=lambda: True,
        index_refusals={},
        protocol_indexes={
            "fresh": _index(fresh_dir, _model("cached:1")),
            "empty": _index(empty_dir, None),
        },
    )

    model = model_builder.build_mcp_model(
        workspace_context=ctx,
        root=str(tmp_path),
        exclude_dirs=frozenset(),
        resolver=None,
        find_ivy_files_fn=lambda _r: [
            os.path.join("protocol-testing", "fresh", "f.ivy")
        ],
    )

    assert model is not None
    assert model.get_node("cached:1") is not None


# --- per-protocol storage ---------------------------------------------------

_PROTOCOLS = ("alpha", "beta")


def _symbol(root: str, name: str) -> SymbolNode:
    path = os.path.join(root, f"{name}.ivy")
    return SymbolNode(
        id=f"{path}:{name}",
        name=name,
        qualified_name=name,
        kind="action",
        file=path,
        line=1,
    )


def _unindexed_workspace(tmp_path, monkeypatch):
    """Two sourced protocols with no index, and a builder that reads its root.

    The stand-in builder returns one symbol per file it is handed, located
    under the root it is handed, so a model's ``files`` say which build made it.

    Args:
        tmp_path: The workspace root.
        monkeypatch: Replaces the semantic-model builder.

    Returns:
        ``(protocol_dirs, roots)``; *roots* records each build's root in order.
    """
    dirs = []
    for name in _PROTOCOLS:
        proto_dir = tmp_path / "protocol-testing" / name
        proto_dir.mkdir(parents=True)
        (proto_dir / f"{name}.ivy").write_text("#lang ivy1.7\n")
        dirs.append(proto_dir)

    roots: list[str] = []

    def _fake_build(root, find_files_fn, **kwargs):
        roots.append(root)
        model = SemanticModel()
        for rel in find_files_fn(root):
            model.add_node(_symbol(root, os.path.splitext(os.path.basename(rel))[0]))
        return model

    monkeypatch.setattr(
        "ivy_lsp.core.semantic.model_builder.build_semantic_model", _fake_build
    )
    return dirs, roots


def _discovered(_root):
    return [f"protocol-testing/{name}/{name}.ivy" for name in _PROTOCOLS]


def _build_unindexed(tmp_path, find_ivy_files_fn, write_model_fn):
    return model_builder.build_mcp_model(
        workspace_context=None,
        root=str(tmp_path),
        exclude_dirs=frozenset(),
        resolver=None,
        find_ivy_files_fn=find_ivy_files_fn,
        write_model_fn=write_model_fn,
    )


def test_with_no_index_each_protocol_is_built_on_its_own(tmp_path, monkeypatch):
    """A checkout with no index builds per protocol, never one workspace model."""
    dirs, roots = _unindexed_workspace(tmp_path, monkeypatch)
    hidden = tmp_path / "protocol-testing" / ".hidden"
    hidden.mkdir()
    (hidden / "h.ivy").write_text("#lang ivy1.7\n")
    written: list[dict] = []

    model = _build_unindexed(tmp_path, _discovered, written.append)

    assert roots == [str(d) for d in dirs]
    assert model.node_count() == len(_PROTOCOLS)
    assert len(written) == 1
    assert sorted(written[0]) == [str(d) for d in dirs]
    for proto_dir in dirs:
        assert written[0][str(proto_dir)].node_count() == 1


def test_no_protocol_index_holds_another_protocols_nodes(tmp_path, monkeypatch):
    """Each ``.ivy-index/`` holds its own protocol's model and nothing else.

    What is written names the file from the protocol's folder; the model that is
    served, which holds the same nodes, keeps the files' full paths.
    """
    dirs, _ = _unindexed_workspace(tmp_path, monkeypatch)

    served = _build_unindexed(
        tmp_path,
        _discovered,
        lambda models: model_builder.write_protocol_models(
            str(tmp_path), models, _discovered
        ),
    )

    for name, proto_dir in zip(_PROTOCOLS, dirs):
        index_dir = proto_dir / ".ivy-index"
        with gzip.open(index_dir / "semantic_model.pickle.gz", "rb") as fh:
            stored = pickle.load(fh)  # noqa: S301
        assert stored.files == {f"{name}.ivy"}
        manifest = json.loads((index_dir / "manifest.json").read_text())
        assert list(manifest["files"]) == [f"{name}.ivy"]
    assert served.files == {str(d / f"{n}.ivy") for n, d in zip(_PROTOCOLS, dirs)}


def test_files_outside_every_protocol_are_built_and_never_written(
    tmp_path, monkeypatch
):
    """A file under no protocol directory is in the model and in no index."""
    dirs, roots = _unindexed_workspace(tmp_path, monkeypatch)
    (tmp_path / "loose").mkdir()
    (tmp_path / "loose" / "extra.ivy").write_text("#lang ivy1.7\n")
    written: list[dict] = []

    model = _build_unindexed(
        tmp_path,
        lambda root: _discovered(root) + ["loose/extra.ivy"],
        written.append,
    )

    assert roots == [str(d) for d in dirs] + [str(tmp_path)]
    assert model.get_node(f"{tmp_path / 'extra.ivy'}:extra") is not None
    assert sorted(written[0]) == [str(d) for d in dirs]
