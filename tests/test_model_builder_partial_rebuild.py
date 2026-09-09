"""One stale protocol must not cost a whole-workspace rebuild.

Strategy 1 merged every protocol's cached model and then threw the result
away unless *all* of them were usable, so a single stale protocol out of
seven forced a full rebuild -- the measured 600s model-build stall. It now
rebuilds only the protocols the cache could not supply.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from ivy_lsp import __version__
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.nodes import RfcRequirement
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
        staleness=SimpleNamespace(status=staleness),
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


def _run(tmp_path, monkeypatch, staleness="stale_major"):
    """Two protocols, one usable and one not; record every rebuild call."""
    fresh_dir = tmp_path / "protocol-testing" / "fresh"
    stale_dir = tmp_path / "protocol-testing" / "stale"
    for d in (fresh_dir, stale_dir):
        d.mkdir(parents=True)
    (stale_dir / "s.ivy").write_text("#lang ivy1.7\n")
    (fresh_dir / "f.ivy").write_text("#lang ivy1.7\n")

    calls: list[tuple[str, list[str]]] = []

    def _fake_build(root, find_files_fn, **kwargs):
        calls.append((root, list(find_files_fn(root))))
        return _model("rebuilt:1")

    monkeypatch.setattr(
        "ivy_lsp.core.semantic.model_builder.build_semantic_model", _fake_build
    )

    written: list[object] = []
    ctx = SimpleNamespace(
        has_index=lambda: True,
        protocol_indexes={
            "fresh": _index(fresh_dir, _model("cached:1")),
            "stale": _index(stale_dir, _model("stale:1"), staleness=staleness),
        },
    )

    model = model_builder.build_mcp_model(
        workspace_context=ctx,
        root=str(tmp_path),
        include_paths=[],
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


def test_a_rebuilt_protocol_is_persisted(tmp_path, monkeypatch):
    """Otherwise the same protocol is rebuilt on every single startup."""
    _, _, written, _ = _run(tmp_path, monkeypatch)

    assert len(written) == 1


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
        protocol_indexes={
            "fresh": _index(fresh_dir, _model("cached:1")),
            "stale": _index(stale_dir, _model("stale:1"), staleness="stale_major"),
        },
    )

    model = model_builder.build_mcp_model(
        workspace_context=ctx,
        root=str(tmp_path),
        include_paths=[],
        exclude_dirs=frozenset(),
        resolver=None,
        find_ivy_files_fn=lambda _r: ["protocol-testing/stale/s.ivy"],
    )

    assert roots[-1] == str(tmp_path), "expected the full-workspace fallback"
    assert model is not None
    assert model.get_node("full:1") is not None
    assert model.get_node("cached:1") is None, "a partial merge must not be served"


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
        protocol_indexes={
            "fresh": _index(fresh_dir, _model("cached:1")),
            "empty": _index(empty_dir, None),
        },
    )

    model = model_builder.build_mcp_model(
        workspace_context=ctx,
        root=str(tmp_path),
        include_paths=[],
        exclude_dirs=frozenset(),
        resolver=None,
        find_ivy_files_fn=lambda _r: [
            os.path.join("protocol-testing", "fresh", "f.ivy")
        ],
    )

    assert model is not None
    assert model.get_node("cached:1") is not None
