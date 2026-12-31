"""Engine Landing ticket 26, slice A: the parser lock's holder stamp.

Covers the holder record on ``_ivy_state_lock`` and the new ``_ivy_build_lock``
primitive, the ``TimeoutError`` that names the holder (32 r1/r5, 68 Q9), the
removal of the three 5 s parser-wait literals, and the holder label each caller
passes.
"""

import dataclasses
import re
import sys
import threading
import time

import pytest
from _ivy_samples import SAMPLE_IVY_TYPES

from ivy_lsp.core.parsing import parser_session
from ivy_lsp.core.parsing.parser_session import (
    ParseResult,
    ParserSession,
    acquire_build_lock,
    build_lock_holder,
    parser_lock_holder,
    release_build_lock,
)
from ivy_lsp.core.semantic.summaries import classify_degradation
from tests.helpers.build_lock import (
    assert_fixture_asks_for_the_lock,
    build_lock_is_free,
)


@pytest.fixture(autouse=True)
def _release_leaked_locks():
    """Start with the build lock free; release either lock if this test leaked it.

    A build lock held with no holder's name fails the test that left it so. While
    the lock cannot be freed, each later test fails at set-up after a short wait.
    """
    # A named holder may be an earlier file's build that is still ending.
    wait = 2.0 if build_lock_holder() is None else 10.0
    if not build_lock_is_free(wait):
        pytest.fail(
            "the build lock was not free when this test started "
            f"(holder: {build_lock_holder()})"
        )
    parser_was = parser_session._ivy_state_lock.locked()
    yield
    if parser_session._ivy_state_lock.locked() and not parser_was:
        parser_session._parser_lock_holder = None
        parser_session._ivy_state_lock.release()
    if build_lock_holder() is not None:
        release_build_lock()
    elif not build_lock_is_free():
        release_build_lock()
        pytest.fail("this test left the build lock held with no holder's name")


def _hold_parser_lock(holder, entered, release):
    """Hold the parser lock in a thread until *release* is set."""

    def run():
        with ParserSession(holder=holder):
            entered.set()
            release.wait(timeout=10)

    thread = threading.Thread(target=run, name=f"hold-{holder}")
    thread.start()
    assert entered.wait(timeout=5)
    return thread


def _configure_lock_timeout(monkeypatch, seconds):
    """Make the parser session's ``get_config`` answer ``lock_timeout=seconds``.

    A copy of the configuration, because the loader floors the setting at 5 s.
    """
    config = dataclasses.replace(parser_session.get_config(), lock_timeout=seconds)
    monkeypatch.setattr(parser_session, "get_config", lambda: config)


# -- lock miss -----------------------------------------------------------------


def test_lock_miss_is_a_builtin_timeout_error_naming_the_holder():
    entered, release = threading.Event(), threading.Event()
    thread = _hold_parser_lock("semantic_model", entered, release)
    try:
        with pytest.raises(TimeoutError) as info:
            ParserSession(timeout=0.05).__enter__()
    finally:
        release.set()
        thread.join(timeout=5)
    exc = info.value
    assert type(exc) is TimeoutError
    assert exc.holder == "semantic_model"
    assert exc.held_s >= 0
    rec = classify_degradation("a.ivy", 0, exc=exc)
    assert rec.cause == "lock_timeout"
    assert re.match(r"^holder=semantic_model held=\d+\.\ds$", rec.detail)


def test_lock_miss_with_no_recorded_holder_says_unknown(monkeypatch):
    with ParserSession(timeout=5, holder="another"):
        # As when the holder clears its stamp between the miss and the look-up.
        monkeypatch.setattr(parser_session, "parser_lock_holder", lambda: None)
        with pytest.raises(TimeoutError) as info:
            ParserSession(timeout=0.05).__enter__()
    assert info.value.holder == "unknown"
    assert info.value.held_s == 0.0


def test_classifier_keeps_the_text_for_a_timeout_without_a_holder():
    rec = classify_degradation("a.ivy", 0, exc=TimeoutError("lock busy"))
    assert (rec.cause, rec.detail) == ("lock_timeout", "lock busy")


# -- the holder record ---------------------------------------------------------


def test_parser_holder_is_stamped_while_held_and_cleared_on_exit():
    assert parser_lock_holder() is None
    with ParserSession(holder="probe"):
        name, held = parser_lock_holder()
        assert name == "probe"
        assert held >= 0
    assert parser_lock_holder() is None


def test_parser_holder_is_cleared_on_the_guard_path(monkeypatch):
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "ivy.ivy_ast", None)
        with pytest.raises(ImportError):
            with ParserSession(timeout=1.0, holder="doomed"):
                pytest.fail("__enter__ should have raised")
        assert parser_lock_holder() is None
    with ParserSession(timeout=1.0):
        pass


def test_parser_holder_falls_back_to_the_thread_name():
    seen = []

    def run():
        with ParserSession():
            seen.append(parser_lock_holder())

    thread = threading.Thread(target=run, name="holder-probe")
    thread.start()
    thread.join(timeout=5)
    assert seen[0][0] == "holder-probe"


def test_build_lock_primitives_stamp_and_clear_the_holder():
    def take_and_release():
        acquire_build_lock("index")
        release_build_lock()

    # Waits while the lock is held and gets it once it is released: the stamp
    # alone would not show that the lock itself was taken or freed.
    second = threading.Thread(target=take_and_release, name="second", daemon=True)
    assert build_lock_holder() is None
    acquire_build_lock("semantic_model")
    try:
        name, held = build_lock_holder()
        assert name == "semantic_model"
        assert held >= 0
        second.start()
        second.join(timeout=0.1)
        assert second.is_alive(), "a second build took the lock while it was held"
        assert build_lock_holder()[0] == "semantic_model"
    finally:
        release_build_lock()
    second.join(timeout=5)
    assert not second.is_alive(), "the released lock was not free"
    assert build_lock_holder() is None


def test_a_held_build_lock_is_not_free():
    """The control of the check this file's fixture makes."""
    acquire_build_lock("x")
    try:
        assert not build_lock_is_free(timeout=0.1)
    finally:
        release_build_lock()
    assert build_lock_is_free()


def test_the_fixture_fails_a_test_that_meets_or_leaves_a_held_lock(request):
    assert_fixture_asks_for_the_lock(request, _release_leaked_locks)


def test_build_lock_is_not_the_parser_lock():
    acquire_build_lock("x")
    try:
        with ParserSession(timeout=1.0, holder="interactive"):
            assert parser_lock_holder()[0] == "interactive"
    finally:
        release_build_lock()


# -- one wait (32 r1) ----------------------------------------------------------


def test_tiered_extractor_has_no_five_second_default(monkeypatch):
    from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor

    seen = {}

    def fake_parse(self, source, filename="<string>", timeout=None, holder=None):
        seen.update(timeout=timeout, holder=holder)
        return ParseResult(success=False, errors=[], filename=filename)

    monkeypatch.setattr(parser_session.IvyParserWrapper, "parse", fake_parse)
    TieredExtractor(holder="probe").extract("type t\n", "a.ivy")
    assert seen == {"timeout": None, "holder": "probe"}


def test_tiered_extractor_keeps_an_explicit_zero_timeout(monkeypatch):
    from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor

    seen = {}

    def fake_parse(self, source, filename="<string>", timeout=None, holder=None):
        seen["timeout"] = timeout
        return ParseResult(success=False, errors=[], filename=filename)

    monkeypatch.setattr(parser_session.IvyParserWrapper, "parse", fake_parse)
    TieredExtractor(parser_timeout=0.0).extract("type t\n", "a.ivy")
    assert seen["timeout"] == 0.0


def test_mcp_model_builder_has_no_parse_lock_literal():
    from ivy_lsp.mcp import model_builder

    assert not hasattr(model_builder, "_PARSE_LOCK_TIMEOUT_S")


def _protocol_workspace(tmp_path):
    proto = tmp_path / "protocol-testing" / "quic"
    proto.mkdir(parents=True)
    (proto / "types.ivy").write_text(SAMPLE_IVY_TYPES)
    return str(tmp_path)


def test_index_sequential_path_hands_none_timeout_and_index_holder(
    tmp_path, monkeypatch
):
    from ivy_lsp.core.workspace.detection import WorkspaceConfig
    from ivy_lsp.lsp import index_builder

    captured = []
    real = index_builder._extract_one_file

    def spy(*args, **kwargs):
        captured.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(index_builder, "_extract_one_file", spy)
    ws = _protocol_workspace(tmp_path)
    builder = index_builder.IndexBuilder(
        ws, WorkspaceConfig(workspace_root=ws, detected_by="test"), fast=True
    )
    builder.build_protocol(str(tmp_path / "protocol-testing" / "quic"))
    assert captured, "the sequential path never reached _extract_one_file"
    assert all(kw["parser_timeout"] is None for kw in captured)
    assert not hasattr(index_builder, "parser_timeout")


def test_extract_one_file_passes_its_holder_to_the_extractor(tmp_path, monkeypatch):
    from ivy_lsp.core.indexer.include_resolver import IncludeResolver
    from ivy_lsp.core.parsing import tiered_extractor
    from ivy_lsp.lsp import index_builder

    seen = []
    real_init = tiered_extractor.TieredExtractor.__init__

    def spy_init(self, *args, **kwargs):
        seen.append(kwargs.get("holder"))
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(tiered_extractor.TieredExtractor, "__init__", spy_init)
    proto = tmp_path / "p"
    proto.mkdir()
    path = proto / "t.ivy"
    path.write_text(SAMPLE_IVY_TYPES)
    resolver = IncludeResolver(
        workspace_root=str(tmp_path),
        exclude_paths=[],
        include_paths=["p"],
        workspace_layers=[],
    )
    index_builder._extract_one_file(
        str(path), str(proto), resolver.to_config_dict(), True, None
    )
    assert seen == ["index"]


# -- holder labels per caller --------------------------------------------------


def test_build_semantic_model_hands_its_holder_to_the_extractor(tmp_path, monkeypatch):
    from ivy_lsp.core.parsing import tiered_extractor
    from ivy_lsp.core.semantic.model_builder import build_semantic_model

    seen = []
    real_init = tiered_extractor.TieredExtractor.__init__

    def spy_init(self, *args, **kwargs):
        seen.append(kwargs.get("holder"))
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(tiered_extractor.TieredExtractor, "__init__", spy_init)
    (tmp_path / "a.ivy").write_text(SAMPLE_IVY_TYPES)
    build_semantic_model(
        root=str(tmp_path),
        find_files_fn=lambda _root: ["a.ivy"],
        include_resolver=lambda name, frm: None,
        holder="x",
    )
    assert seen and set(seen) == {"x"}


def test_mcp_model_builds_label_themselves_semantic_model(monkeypatch):
    from ivy_lsp.mcp import model_builder

    seen = []

    def fake_build(**kwargs):
        seen.append(kwargs.get("holder"))
        return None

    monkeypatch.setattr(
        "ivy_lsp.core.semantic.model_builder.build_semantic_model", fake_build
    )
    model_builder._rebuild_protocol_model("/p", ["a.ivy"], None, ())
    model_builder.build_mcp_model(
        None,
        "/w",
        frozenset(),
        None,
        lambda root: [],
    )
    assert seen == ["semantic_model", "semantic_model"]


def test_requirement_graph_build_parses_as_requirement_graph(tmp_path, monkeypatch):
    from ivy_lsp.mcp import model_builder

    (tmp_path / "a.ivy").write_text(SAMPLE_IVY_TYPES)
    calls = []

    def fake_parse(self, source, filename="<string>", timeout=None, holder=None):
        calls.append({"timeout": timeout, "holder": holder})
        return ParseResult(success=False, errors=[], filename=filename)

    monkeypatch.setattr(parser_session.IvyParserWrapper, "parse", fake_parse)
    monkeypatch.setattr(model_builder, "tier1_available", lambda: True)

    class _Resolver:
        def resolve(self, name, frm):
            return None

        def resolve_stdlib(self, name):
            return None

    model_builder.build_requirement_graph(
        str(tmp_path),
        ["a.ivy"],
        _Resolver(),
        [],
        frozenset(),
        find_ivy_files_cached_fn=lambda root: ["a.ivy"],
    )
    assert calls == [{"timeout": None, "holder": "requirement_graph"}]


def test_a_compile_never_takes_the_parser_lock(monkeypatch):
    """A compile runs in a child process, so it never waits on this lock.

    Another thread holds the parser lock throughout; the compile through a
    real ``CompilerManager`` (its child faked) still completes, and no
    ``ParserSession`` is opened for it.
    """
    from ivy_lsp.core.adapters.compiler_adapter import CompilerAdapter
    from tests.helpers.compile_queue import compile_queue

    entered, release = threading.Event(), threading.Event()
    thread = _hold_parser_lock("requirement_graph", entered, release)
    opened = []
    real_init = ParserSession.__init__

    def spy_init(self, timeout=None, holder=None):
        opened.append(holder)
        real_init(self, timeout=timeout, holder=holder)

    monkeypatch.setattr(ParserSession, "__init__", spy_init)
    try:
        with compile_queue(timeout=5.0) as (mgr, h):
            h.plan("/w/t.ivy", finish_after=0.0)
            result = CompilerAdapter(mgr).compile("#lang ivy1.7\ntype t\n", "/w/t.ivy")
        assert parser_lock_holder()[0] == "requirement_graph"
    finally:
        release.set()
        thread.join(timeout=5)

    assert result.success is True
    assert opened == []


def test_semantic_build_lock_timeout_record_names_the_holder(tmp_path, monkeypatch):
    """The real build path keeps ``holder``/``held_s`` down to the file record."""
    from ivy_lsp.core.semantic.model_builder import build_semantic_model

    _configure_lock_timeout(monkeypatch, 0.05)
    (tmp_path / "a.ivy").write_text(SAMPLE_IVY_TYPES)
    entered, release = threading.Event(), threading.Event()
    thread = _hold_parser_lock("requirement_graph", entered, release)
    recs = []
    try:
        build_semantic_model(
            root=str(tmp_path),
            find_files_fn=lambda _root: ["a.ivy"],
            include_resolver=lambda name, frm: None,
            file_records=recs,
            holder="semantic_model",
        )
    finally:
        release.set()
        thread.join(timeout=5)
    (rec,) = recs
    assert rec.cause == "lock_timeout"
    assert re.match(r"^holder=requirement_graph held=\d+\.\ds$", rec.detail), rec.detail


def test_a_session_waits_the_lock_timeout_configured_when_it_is_built(monkeypatch):
    """Each session reads ``lock_timeout`` when it is built; a passed timeout wins.

    Each entry runs in a worker joined within 5 s: a value read once, at import or
    by an earlier session, waits the 30 s default or a stale value instead.
    """

    def entry_error(session):
        errors = []

        def enter():
            try:
                with session:
                    pass
            except TimeoutError as exc:
                errors.append(str(exc))

        worker = threading.Thread(target=enter, name="lock-timeout-probe")
        worker.start()
        worker.join(timeout=5)
        assert not worker.is_alive(), "the session waited past 5 s"
        (message,) = errors
        return message

    entered, release = threading.Event(), threading.Event()
    thread = _hold_parser_lock("requirement_graph", entered, release)
    try:
        _configure_lock_timeout(monkeypatch, 0.05)
        assert "within 0.05s;" in entry_error(ParserSession())
        _configure_lock_timeout(monkeypatch, 0.1)
        assert "within 0.1s;" in entry_error(ParserSession())
        assert "within 0.07s;" in entry_error(ParserSession(timeout=0.07))
    finally:
        release.set()
        thread.join(timeout=5)


# -- interactive parse (32 r5) -------------------------------------------------


def test_an_interactive_parse_never_waits_for_a_build_loop_to_finish():
    stop = threading.Event()

    def build_loop():
        while not stop.is_set():
            with ParserSession(holder="semantic_model"):
                time.sleep(0.05)
            # The per-file work a real build does between two parses; a plain
            # threading.Lock is not fair, so a loop with no gap would starve
            # any waiter regardless of this slice.
            time.sleep(0.005)

    thread = threading.Thread(target=build_loop, name="build")
    thread.start()
    try:
        time.sleep(0.02)
        t0 = time.monotonic()
        with ParserSession(timeout=2.0, holder="tool:probe"):
            waited = time.monotonic() - t0
            assert parser_lock_holder()[0] == "tool:probe"
    finally:
        stop.set()
        thread.join(timeout=5)
    assert waited < 1.0
