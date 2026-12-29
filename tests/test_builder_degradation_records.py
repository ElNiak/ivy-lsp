"""Per-file degradation records in both model builders (Engine Landing 20, Task 3).

One shared classifier turns a file's failure into a ``FileRecord``; each build
logs one honest summary record rendered from its data.
"""

from __future__ import annotations

import contextlib
import importlib.abc
import importlib.util
import json
import logging
import os
import sys

import ivy.ivy_parser  # noqa: F401
import pytest

from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.parsing import tiered_extractor
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper, ParseResult
from ivy_lsp.core.parsing.tiered_extractor import (
    ExtractionResult,
    TieredExtractor,
    TierError,
    tier1_available,
)
from ivy_lsp.core.semantic import model_builder as smb
from ivy_lsp.core.semantic import summaries
from ivy_lsp.core.semantic.model_builder import (
    PrecomputedFileData,
    build_semantic_model,
)
from ivy_lsp.core.semantic.summaries import (
    DEGRADATION_CAUSES,
    FileRecord,
    classify_degradation,
    render_build_summary,
)
from ivy_lsp.mcp import model_builder as mb
from tests.helpers.module_table import packages_dropped

pytestmark = pytest.mark.unit

_SOURCE = "#lang ivy1.7\n\ntype t\nexport action send(x:t) = {\n    require true;\n}\n"


# -- the shared classifier ---------------------------------------------------


def test_file_record_is_frozen_and_full_tier_carries_no_cause():
    rec = FileRecord(file="a.ivy", tier=1, cause=None, detail="")
    assert rec.cause is None
    with pytest.raises(AttributeError):
        rec.tier = 2  # type: ignore[misc]


def test_classifier_oserror_is_unreadable():
    rec = classify_degradation("a.ivy", 0, exc=PermissionError("denied"))
    assert (rec.file, rec.tier, rec.cause) == ("a.ivy", 0, "unreadable")
    assert "denied" in rec.detail


def test_classifier_lock_timeout_detail_is_the_exception_text():
    rec = classify_degradation("a.ivy", 0, exc=TimeoutError("lock busy"))
    assert rec.cause == "lock_timeout"
    assert rec.detail == "lock busy"


def test_classifier_missing_module_is_unresolved_include_with_names():
    errors = [
        "a.ivy: error: module random_value.ivy not found",
        "a.ivy: error: module tls_api.ivy not found",
    ]
    rec = classify_degradation("a.ivy", 0, errors=errors)
    assert rec.cause == "unresolved_include"
    assert rec.detail == "random_value, tls_api"


def test_classifier_raised_exception_naming_a_missing_module_is_unresolved():
    exc = RuntimeError("Parse failed: module foo.ivy not found")
    assert classify_degradation("a.ivy", 0, exc=exc).cause == "unresolved_include"


def test_classifier_returned_failure_is_parse_error_with_first_error_line():
    rec = classify_degradation("a.ivy", 0, errors=["line one\nline two", "second"])
    assert rec.cause == "parse_error"
    assert rec.detail == "line one"


def test_classifier_returned_failure_without_errors_still_says_something():
    rec = classify_degradation("a.ivy", 0)
    assert rec.cause == "parse_error"
    assert rec.detail


def test_classifier_raised_exception_is_parse_error_with_type_and_first_line():
    rec = classify_degradation("a.ivy", 0, exc=RuntimeError("boom\nsecond line"))
    assert rec.cause == "parse_error"
    assert rec.detail == "RuntimeError: boom"


def test_classifier_detail_is_capped_at_300_characters():
    rec = classify_degradation("a.ivy", 0, exc=ValueError("x" * 1000))
    assert len(rec.detail) == 300


def test_classifier_from_a_tier_error_name_maps_builtin_types():
    assert (
        classify_degradation(
            "a.ivy", 2, error_type="TimeoutError", errors=["lock busy"]
        ).cause
        == "lock_timeout"
    )
    assert (
        classify_degradation(
            "a.ivy", 2, error_type="FileNotFoundError", errors=["x"]
        ).cause
        == "unreadable"
    )
    rec = classify_degradation(
        "a.ivy", 2, error_type="RuntimeError", errors=["Parse failed: bad"]
    )
    assert (rec.cause, rec.detail) == ("parse_error", "RuntimeError: Parse failed: bad")


def test_not_attempted_is_constructible_from_the_closed_set():
    rec = FileRecord("a.ivy", 0, "not_attempted", "resolver_unavailable")
    assert rec.cause in DEGRADATION_CAUSES


# -- the renderer -------------------------------------------------------------


def _records(n_ok=0, **causes):
    recs = [FileRecord(f"ok{i}.ivy", 1, None, "") for i in range(n_ok)]
    for cause, count in causes.items():
        recs += [FileRecord(f"{cause}{i}.ivy", 0, cause, "d") for i in range(count)]
    return recs


def _summary_events(caplog, phase):
    found = []
    for r in caplog.records:
        msg = r.getMessage()
        if msg.startswith(f"[MIL:{phase}]"):
            body, _, raw = msg.partition(" | ")
            found.append((r, body[len(f"[MIL:{phase}] ") :], json.loads(raw)))
    return found


def _emit(caplog, records, **kw):
    log = logging.getLogger("test.summary")
    with caplog.at_level(logging.DEBUG, logger="test.summary"):
        summaries.emit_build_summary(
            log,
            phase="probe",
            builder="Probe build",
            records=records,
            duration_s=1.25,
            **kw,
        )
    return _summary_events(caplog, "probe")


def test_clean_build_is_info_with_zero_failed(caplog):
    ((rec, msg, data),) = _emit(caplog, _records(n_ok=3))
    assert rec.levelno == logging.INFO
    assert (data["attempted"], data["succeeded"], data["failed"]) == (3, 3, 0)
    assert data["by_cause"] == {} and data["cancelled"] is False
    assert data["duration_s"] == round(1.25, 1)
    assert msg == render_build_summary(data)


def test_degraded_build_is_warning_and_failed_equals_sum_by_cause(caplog):
    ((rec, msg, data),) = _emit(
        caplog, _records(n_ok=2, parse_error=2, unreadable=1, lock_timeout=1)
    )
    assert rec.levelno == logging.WARNING
    assert data["failed"] == sum(data["by_cause"].values()) == 4
    assert data["attempted"] == 6 and data["succeeded"] == 2
    assert msg == render_build_summary(data)
    # digest in DEGRADATION_CAUSES order
    assert (
        msg.index("parse_error 2")
        < msg.index("lock_timeout 1")
        < msg.index("unreadable 1")
    )


def test_files_named_when_ten_or_fewer_not_when_more(caplog):
    ((_, msg10, _),) = _emit(caplog, _records(parse_error=10))
    assert all(f"parse_error{i}.ivy" in msg10 for i in range(10))
    caplog.clear()
    ((_, msg11, data11),) = _emit(caplog, _records(parse_error=11))
    assert "parse_error0.ivy" not in msg11
    assert msg11 == render_build_summary(data11)


def test_unresolved_top_names_keep_their_counts(caplog):
    recs = [
        FileRecord("a.ivy", 0, "unresolved_include", "random_value, tls_api"),
        FileRecord("b.ivy", 0, "unresolved_include", "random_value"),
    ]
    ((_, msg, data),) = _emit(caplog, recs)
    assert data["unresolved_top"][0] == ["random_value", 2]
    assert "random_value (2)" in msg and "tls_api (1)" in msg
    assert "2 distinct unresolved include(s)" in msg


def test_one_debug_line_per_degraded_file(caplog):
    _emit(caplog, _records(n_ok=1, parse_error=1))
    debug = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert debug == [
        "Probe build: parse_error0.ivy degraded to tier 0: parse_error (d)"
    ]


# -- the requirement-graph builder -------------------------------------------


def _write(tmp_path, names):
    for n in names:
        (tmp_path / n).write_text(_SOURCE)
    return list(names)


def _build_graph(tmp_path, files, *, with_resolver=True):
    """Build the graph; a build with no resolver attempts no tier 1 (ticket 29)."""
    return (
        mb.build_requirement_graph(
            root=str(tmp_path),
            ivy_files=files,
            resolver=(
                IncludeResolver(workspace_root=str(tmp_path)) if with_resolver else None
            ),
            include_paths=[],
            exclude_dirs=frozenset(),
            file_records=(records := []),
        ),
        records,
    )


def _by_file(records):
    return {r.file: r for r in records}


@pytest.fixture
def parser_on(monkeypatch):
    monkeypatch.setattr(mb, "tier1_available", lambda: True)


def test_graph_counts_unreadable_and_raised_parses(
    tmp_path, monkeypatch, caplog, parser_on
):
    files = _write(tmp_path, ["ok.ivy", "boom.ivy", "slow.ivy", "gone.ivy"])
    os.remove(tmp_path / "gone.ivy")

    def _parse(self, source, filename="<string>", timeout=None, holder=None):
        if filename.endswith("boom.ivy"):
            raise RuntimeError("Z3 missing")
        if filename.endswith("slow.ivy"):
            raise TimeoutError("lock busy")
        return ParseResult(ast=None, errors=[], success=True)

    monkeypatch.setattr(IvyParserWrapper, "parse", _parse)
    with caplog.at_level(logging.DEBUG, logger="ivy_lsp.mcp.model_builder"):
        graph, records = _build_graph(tmp_path, files)
    assert graph is not None
    by_file = _by_file(records)
    assert set(by_file) == set(files)
    assert by_file["ok.ivy"].cause is None and by_file["ok.ivy"].tier == 1
    assert by_file["boom.ivy"].cause == "parse_error"
    assert by_file["slow.ivy"].cause == "lock_timeout"
    assert by_file["gone.ivy"].cause == "unreadable"

    ((rec, msg, data),) = _summary_events(caplog, "graph_build")
    assert rec.levelno == logging.WARNING
    assert data["attempted"] == 4 and data["succeeded"] == 1
    assert data["failed"] == sum(data["by_cause"].values()) == 3
    assert data["by_cause"] == {"parse_error": 1, "lock_timeout": 1, "unreadable": 1}
    assert msg == render_build_summary(data)
    for name in ("boom.ivy", "slow.ivy", "gone.ivy"):
        assert name in msg


def test_graph_lock_timeout_per_file_line_is_debug_only(
    tmp_path, monkeypatch, caplog, parser_on
):
    files = _write(tmp_path, ["slow.ivy"])

    def _parse(self, source, filename="<string>", timeout=None, holder=None):
        raise TimeoutError("lock busy")

    monkeypatch.setattr(IvyParserWrapper, "parse", _parse)
    with caplog.at_level(logging.DEBUG, logger="ivy_lsp.mcp.model_builder"):
        _build_graph(tmp_path, files)
    per_file = [
        r
        for r in caplog.records
        if "slow.ivy" in r.getMessage()
        and not r.getMessage().startswith("[MIL:graph_build]")
    ]
    assert per_file and all(r.levelno == logging.DEBUG for r in per_file)


def test_graph_files_named_only_when_ten_or_fewer(
    tmp_path, monkeypatch, caplog, parser_on
):
    def _parse(self, source, filename="<string>", timeout=None, holder=None):
        return ParseResult(ast=None, errors=["boom"], success=False)

    monkeypatch.setattr(IvyParserWrapper, "parse", _parse)
    for n, expect_named in ((10, True), (11, False)):
        caplog.clear()
        d = tmp_path / f"w{n}"
        d.mkdir()
        files = _write(d, [f"f{i}.ivy" for i in range(n)])
        with caplog.at_level(logging.INFO, logger="ivy_lsp.mcp.model_builder"):
            _build_graph(d, files)
        ((_, msg, data),) = _summary_events(caplog, "graph_build")
        assert ("f0.ivy" in msg) is expect_named
        assert data["failed"] == n


def test_graph_top_unresolved_names_survive(tmp_path, monkeypatch, caplog, parser_on):
    files = _write(tmp_path, ["a.ivy", "b.ivy"])

    def _parse(self, source, filename="<string>", timeout=None, holder=None):
        return ParseResult(
            ast=None, errors=["module random_value.ivy not found"], success=False
        )

    monkeypatch.setattr(IvyParserWrapper, "parse", _parse)
    with caplog.at_level(logging.INFO, logger="ivy_lsp.mcp.model_builder"):
        _, records = _build_graph(tmp_path, files)
    assert {r.cause for r in records} == {"unresolved_include"}
    ((_, msg, data),) = _summary_events(caplog, "graph_build")
    assert "random_value (2)" in msg
    assert data["unresolved_top"] == [["random_value", 2]]


def test_graph_without_a_parser_records_not_attempted(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(mb, "tier1_available", lambda: False)
    files = _write(tmp_path, ["a.ivy"])
    with caplog.at_level(logging.INFO, logger="ivy_lsp.mcp.model_builder"):
        _, records = _build_graph(tmp_path, files, with_resolver=False)
    assert [(r.cause, r.detail) for r in records] == [
        ("not_attempted", "parser_unavailable")
    ]


def _failed_parse(self, source, filename="<string>", timeout=None, holder=None):
    return ParseResult(ast=None, errors=["boom"], success=False)


def _raised_parse(self, source, filename="<string>", timeout=None, holder=None):
    raise TimeoutError("lock busy")


@pytest.mark.parametrize(
    "tier1, parse, cause",
    [
        (True, _failed_parse, "parse_error"),
        (True, _raised_parse, "lock_timeout"),
        (False, None, "not_attempted"),
    ],
    ids=["returned-failure", "raised", "parser-unavailable"],
)
def test_graph_degraded_file_records_the_light_extraction_tier(
    tmp_path, monkeypatch, caplog, tier1, parse, cause
):
    monkeypatch.setattr(mb, "tier1_available", lambda: tier1)
    if parse is not None:
        monkeypatch.setattr(IvyParserWrapper, "parse", parse)
    files = _write(tmp_path, ["a.ivy"])
    with caplog.at_level(logging.DEBUG, logger="ivy_lsp.mcp.model_builder"):
        graph, records = _build_graph(tmp_path, files)

    (req,) = [
        r for r in graph.requirements.values() if r.file == str(tmp_path / "a.ivy")
    ]
    ((rec),) = records
    assert rec.cause == cause
    # FileRecord numbers tiers as TieredExtractor does: 1 parser, 2 lexer, 3 regex.
    assert rec.tier == {"lexer": 2, "regex": 3}[req.extraction_tier]
    debug = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert f"Requirement graph: a.ivy degraded to tier {rec.tier}" in "\n".join(debug)


def test_graph_degraded_file_on_the_regex_route_records_tier_3(
    tmp_path, monkeypatch, parser_on
):
    monkeypatch.setattr(IvyParserWrapper, "parse", _failed_parse)
    files = _write(tmp_path, ["a.ivy"])
    # Ivy's lexer refuses a backquote, so the light extraction reads by regex.
    (tmp_path / "a.ivy").write_text(_SOURCE + "`\n")
    graph, records = _build_graph(tmp_path, files)

    assert {r.extraction_tier for r in graph.requirements.values()} == {"regex"}
    assert [(r.tier, r.cause) for r in records] == [(3, "parse_error")]


def test_graph_requirement_free_file_is_one_record_at_tier_0(
    tmp_path, monkeypatch, caplog, parser_on
):
    """A light pass that extracts nothing still yields the file's one record."""
    monkeypatch.setattr(IvyParserWrapper, "parse", _failed_parse)
    (tmp_path / "bare.ivy").write_text("#lang ivy1.7\n\ntype t\n")
    files = [*_write(tmp_path, ["a.ivy"]), "bare.ivy"]
    with caplog.at_level(logging.INFO, logger="ivy_lsp.mcp.model_builder"):
        _, records = _build_graph(tmp_path, files)

    by_file = _by_file(records)
    assert set(by_file) == set(files) and len(records) == 2
    assert (by_file["bare.ivy"].tier, by_file["bare.ivy"].cause) == (0, "parse_error")
    assert by_file["a.ivy"].tier in (2, 3)
    ((_, _, data),) = _summary_events(caplog, "graph_build")
    assert data["attempted"] == 2 and data["failed"] == 2


def test_graph_old_summary_lines_are_gone(tmp_path, monkeypatch, caplog, parser_on):
    files = _write(tmp_path, ["a.ivy"])

    def _parse(self, source, filename="<string>", timeout=None, holder=None):
        return ParseResult(ast=None, errors=["boom"], success=False)

    monkeypatch.setattr(IvyParserWrapper, "parse", _parse)
    with caplog.at_level(logging.INFO, logger="ivy_lsp.mcp.model_builder"):
        _build_graph(tmp_path, files)
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "file indexing done" not in text
    assert "failed to parse and fell back" not in text


# -- the semantic-model builder ----------------------------------------------


class _FakeExtractor:
    """Stand-in for TieredExtractor returning canned results by file name."""

    results: dict = {}

    def __init__(self, resolve_callback=None, skip_tier1=False, holder=None):
        pass

    def extract(self, source, filepath, *, force_tier=0):
        return self.results[os.path.basename(filepath)]


def _sem_root(tmp_path, names):
    for n in names:
        (tmp_path / n).write_text(_SOURCE)
    return str(tmp_path)


def _result(tier, errors=()):
    return ExtractionResult(
        symbols=[], includes=[], references=[], tier_used=tier, errors=list(errors)
    )


def _build_semantic(root, files, monkeypatch, results=None, **kw):
    if results is not None:
        _FakeExtractor.results = results
        monkeypatch.setattr(
            "ivy_lsp.core.parsing.tiered_extractor.TieredExtractor", _FakeExtractor
        )
    return (
        build_semantic_model(
            root, lambda _r: files, file_records=(records := []), **kw
        ),
        records,
    )


def _built_cause(tmp_path, monkeypatch, result) -> str | None:
    """The cause a model build records for a file whose extraction gave *result*."""
    root = _sem_root(tmp_path, ["a.ivy"])
    resolver = IncludeResolver(workspace_root=root)
    _, (record,) = _build_semantic(
        root,
        ["a.ivy"],
        monkeypatch,
        {"a.ivy": result},
        include_resolver=resolver.resolve,
    )
    return record.cause


def test_semantic_tier0_file_is_recorded(tmp_path, monkeypatch, caplog):
    root = _sem_root(tmp_path, ["a.ivy"])
    with caplog.at_level(logging.INFO, logger=smb.__name__):
        _, records = _build_semantic(
            root, ["a.ivy"], monkeypatch, {"a.ivy": _result(0)}
        )
    assert [(r.file, r.tier, r.cause) for r in records] == [("a.ivy", 0, "parse_error")]
    ((_, msg, data),) = _summary_events(caplog, "model_build")
    assert data["failed"] == 1 and data["by_cause"] == {"parse_error": 1}
    assert msg == render_build_summary(data)


def test_semantic_tier2_file_carries_the_classified_tier1_cause(
    tmp_path, monkeypatch, caplog
):
    root = _sem_root(tmp_path, ["a.ivy", "b.ivy", "c.ivy"])
    results = {
        "a.ivy": _result(2, [TierError(1, "TimeoutError", "lock busy", 1.0)]),
        "b.ivy": _result(
            3,
            [TierError(1, "RuntimeError", "Parse failed: module x.ivy not found", 1.0)],
        ),
        "c.ivy": _result(1),
    }
    with caplog.at_level(logging.INFO, logger=smb.__name__):
        _, records = _build_semantic(
            root, ["a.ivy", "b.ivy", "c.ivy"], monkeypatch, results
        )
    by_file = _by_file(records)
    assert (by_file["a.ivy"].tier, by_file["a.ivy"].cause) == (2, "lock_timeout")
    assert (by_file["b.ivy"].tier, by_file["b.ivy"].cause) == (3, "unresolved_include")
    assert by_file["b.ivy"].detail == "x"
    assert by_file["c.ivy"].cause is None
    ((_, msg, data),) = _summary_events(caplog, "model_build")
    assert data["succeeded"] == 1 and data["failed"] == 2
    assert data["tiers"] == {"1": 1, "2": 1, "3": 1}
    assert msg == render_build_summary(data)
    assert "Model built" not in "\n".join(r.getMessage() for r in caplog.records)


def test_semantic_precomputed_degraded_file_says_cause_not_recorded(
    tmp_path, monkeypatch
):
    root = _sem_root(tmp_path, ["a.ivy", "b.ivy"])
    pre = {
        os.path.join(root, "a.ivy"): PrecomputedFileData([], 2),
        os.path.join(root, "b.ivy"): PrecomputedFileData([], 1),
    }
    _, records = _build_semantic(
        root, ["a.ivy", "b.ivy"], monkeypatch, precomputed_extractions=pre
    )
    by_file = _by_file(records)
    assert by_file["a.ivy"].cause == "parse_error"
    assert by_file["a.ivy"].detail == "precomputed tier 2; cause not recorded"
    assert by_file["b.ivy"].cause is None


def test_semantic_unreadable_file_is_recorded(tmp_path, monkeypatch):
    root = _sem_root(tmp_path, ["a.ivy"])
    _, records = _build_semantic(
        root, ["a.ivy", "gone.ivy"], monkeypatch, {"a.ivy": _result(1)}
    )
    assert _by_file(records)["gone.ivy"].cause == "unreadable"


def test_semantic_tier_only_extractor_error_without_tier1_error_is_explicit(
    tmp_path, monkeypatch
):
    root = _sem_root(tmp_path, ["a.ivy"])
    _, records = _build_semantic(root, ["a.ivy"], monkeypatch, {"a.ivy": _result(2)})
    assert records[0].cause == "parse_error"
    assert "no tier-1 error" in records[0].detail


# -- a real extractor whose parser is unavailable -----------------------------


def _import_error(self, source, filepath):
    raise ImportError("No module named 'ivy'")


def test_real_extractor_without_parser_records_every_file_not_attempted(
    tmp_path, monkeypatch, caplog
):
    """The extractor caches the ImportError, so files 2..N carry no tier-1 error.

    Every file, the first one included, is ``not_attempted`` /
    ``parser_unavailable``, as in the graph builder.
    """
    monkeypatch.setattr(TieredExtractor, "_try_parser", _import_error)
    names = ["a.ivy", "b.ivy", "c.ivy"]
    root = _sem_root(tmp_path, names)
    resolver = IncludeResolver(workspace_root=root)
    with caplog.at_level(logging.INFO, logger=smb.__name__):
        _, records = _build_semantic(
            root, names, monkeypatch, include_resolver=resolver.resolve
        )
    assert [(r.file, r.cause, r.detail) for r in records] == [
        (n, "not_attempted", "parser_unavailable") for n in names
    ]
    ((_, msg, data),) = _summary_events(caplog, "model_build")
    assert data["by_cause"] == {"not_attempted": 3} and data["failed"] == 3
    assert msg == render_build_summary(data)


def test_extractor_flags_only_the_parser_unavailable_state(monkeypatch):
    ext = TieredExtractor()
    monkeypatch.setattr(TieredExtractor, "_try_parser", _import_error)
    first = ext.extract(_SOURCE, "a.ivy")
    second = ext.extract(_SOURCE, "b.ivy")
    assert first.parser_unavailable and second.parser_unavailable
    assert first.errors and not second.errors

    def _boom(self, source, filepath):
        raise RuntimeError("Parse failed with 1 error(s): x")

    # The parser module imports: the failure came from parsing, not the import.
    monkeypatch.setattr(tiered_extractor, "tier1_available", lambda: True)
    monkeypatch.setattr(TieredExtractor, "_try_parser", _boom)
    failed = TieredExtractor().extract(_SOURCE, "c.ivy")
    assert not failed.parser_unavailable
    assert failed.errors[0].error_type == "RuntimeError"


# -- a process without Z3 ----------------------------------------------------
#
# Without Z3, ``import ivy.ivy_parser`` fails inside ``IvyParserWrapper.parse``,
# which re-raises it as ``RuntimeError('Z3 is required but not available...')``
# chained to the ImportError; ``_try_parser`` itself imports only ivy-lsp modules.


class _BlockZ3(importlib.abc.MetaPathFinder):
    """Refuse ``z3`` as a process without the Z3 bindings does."""

    def find_spec(self, name, path=None, target=None):
        if name == "z3" or name.startswith("z3."):
            raise ModuleNotFoundError(f"No module named {name!r}")
        return None


class Z3Exception(Exception):
    """Stand-in for ``z3.z3types.Z3Exception``, which is a plain ``Exception``."""


class _BrokenZ3Loader(importlib.abc.Loader):
    """Execute ``z3`` as an install whose libz3 cannot load (``z3core.py``)."""

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        raise Z3Exception("libz3.dylib not found.")


class _BreakZ3(importlib.abc.MetaPathFinder):
    """Serve a ``z3`` whose import raises ``Z3Exception``, not ``ImportError``."""

    def find_spec(self, name, path=None, target=None):
        if name == "z3" or name.startswith("z3."):
            return importlib.util.spec_from_loader(name, _BrokenZ3Loader())
        return None


@contextlib.contextmanager
def _z3_served_by(finder):
    """Serve ``z3`` through *finder*, then restore ``sys.modules`` as it was.

    An already-imported ``ivy``/``z3`` module would be served from the cache
    and mask the finder, so those leave ``sys.modules`` for the test; every
    module imported during it leaves afterwards.
    """
    with packages_dropped("ivy", "z3"):
        sys.meta_path.insert(0, finder)
        try:
            yield
        finally:
            sys.meta_path.remove(finder)


@pytest.fixture
def z3_blocked():
    """Run the test as a process without the Z3 bindings."""
    with _z3_served_by(_BlockZ3()):
        yield


@pytest.fixture
def z3_broken():
    """Run the test as a process whose Z3 install is broken (libz3 will not load)."""
    with _z3_served_by(_BreakZ3()):
        yield


def test_without_z3_both_builders_record_every_file_parser_unavailable(
    tmp_path, monkeypatch, z3_blocked
):
    assert tier1_available() is False
    names = ["a.ivy", "b.ivy", "c.ivy"]
    root = _sem_root(tmp_path, names)

    _, semantic = _build_semantic(root, names, monkeypatch)
    _, graph = _build_graph(tmp_path, names)

    expected = [(n, "not_attempted", "parser_unavailable") for n in names]
    assert [(r.file, r.cause, r.detail) for r in semantic] == expected
    assert [(r.file, r.cause, r.detail) for r in graph] == expected


def test_without_z3_the_extractor_alone_reports_the_parser_unavailable(
    tmp_path, monkeypatch, z3_blocked
):
    ext = TieredExtractor()
    first = ext.extract(_SOURCE, "a.ivy")
    second = ext.extract(_SOURCE, "b.ivy")

    assert first.parser_unavailable and second.parser_unavailable
    # The first file records the wrapped failure; later files do not retry it.
    (err,) = [e for e in first.errors if e.tier == 1]
    assert err.error_type == "RuntimeError" and "Z3" in err.message
    assert not [e for e in second.errors if e.tier == 1]
    assert _built_cause(tmp_path, monkeypatch, first) == "not_attempted"


def _raise_chained(chain: str, inner: BaseException):
    try:
        raise inner
    except BaseException as exc:
        if chain == "cause":
            raise RuntimeError("wrapped") from exc
        raise RuntimeError("wrapped")  # implicit chaining: __context__ only


@pytest.mark.parametrize("chain", ["cause", "context"])
def test_extractor_treats_a_runtime_error_over_an_import_error_as_unavailable(
    monkeypatch, chain
):
    def _wrapped(self, source, filepath):
        _raise_chained(chain, ImportError("No module named 'z3'"))

    monkeypatch.setattr(TieredExtractor, "_try_parser", _wrapped)
    ext = TieredExtractor()
    first = ext.extract(_SOURCE, "a.ivy")
    second = ext.extract(_SOURCE, "b.ivy")

    assert first.parser_unavailable and second.parser_unavailable
    assert not [e for e in second.errors if e.tier == 1]


def test_extractor_runtime_error_over_another_error_stays_a_parse_error(
    tmp_path, monkeypatch
):
    def _wrapped(self, source, filepath):
        _raise_chained("cause", ValueError("bad token"))

    monkeypatch.setattr(tiered_extractor, "tier1_available", lambda: True)
    monkeypatch.setattr(TieredExtractor, "_try_parser", _wrapped)
    ext = TieredExtractor()
    first = ext.extract(_SOURCE, "a.ivy")
    second = ext.extract(_SOURCE, "b.ivy")

    assert not first.parser_unavailable and not second.parser_unavailable
    assert [e.error_type for e in second.errors if e.tier == 1] == ["RuntimeError"]
    assert _built_cause(tmp_path, monkeypatch, first) == "parse_error"


@pytest.mark.parametrize(
    "precomputed", [None, {}], ids=["live-extractor", "lazy-extractor"]
)
def test_semantic_builder_probes_the_parser_before_building(
    tmp_path, monkeypatch, precomputed
):
    """As the graph builder does, one capability probe decides tier 1 is out."""

    def _must_not_run(self, source, filepath):
        raise AssertionError("tier 1 attempted after the probe said unavailable")

    monkeypatch.setattr(
        "ivy_lsp.core.parsing.tiered_extractor.tier1_available", lambda: False
    )
    monkeypatch.setattr(TieredExtractor, "_try_parser", _must_not_run)
    names = ["a.ivy", "b.ivy"]
    root = _sem_root(tmp_path, names)

    _, records = _build_semantic(
        root, names, monkeypatch, precomputed_extractions=precomputed
    )

    assert [(r.file, r.cause, r.detail) for r in records] == [
        (n, "not_attempted", "parser_unavailable") for n in names
    ]


def test_semantic_builder_parse_failure_after_the_import_stays_parse_error(
    tmp_path, monkeypatch
):
    (tmp_path / "bad.ivy").write_text("#lang ivy1.7\n\naction broken(x:t) = {\n")

    resolver = IncludeResolver(workspace_root=str(tmp_path))
    _, records = _build_semantic(
        str(tmp_path), ["bad.ivy"], monkeypatch, include_resolver=resolver.resolve
    )

    ((rec),) = records
    assert rec.cause == "parse_error"
    assert rec.detail.startswith("RuntimeError: Parse failed")


# -- a tier forced by the setting ---------------------------------------------


@pytest.fixture
def forced_tier_setting(monkeypatch):
    """Return a function that sets the ``force_tier`` setting for one test."""
    from ivy_lsp.infra.config import reset_config

    def set_tier(tier: int) -> None:
        monkeypatch.setenv("IVY_LSP_FORCE_TIER", str(tier))
        reset_config()

    return set_tier


@pytest.mark.parametrize("tier", [2, 3])
def test_a_forced_tier_records_that_the_parser_was_not_tried(
    tmp_path, monkeypatch, caplog, forced_tier_setting, tier
):
    root = _sem_root(tmp_path, ["a.ivy"])
    resolver = IncludeResolver(workspace_root=root)
    forced_tier_setting(tier)

    with caplog.at_level(logging.INFO, logger=smb.__name__):
        _, records = _build_semantic(
            root, ["a.ivy"], monkeypatch, include_resolver=resolver.resolve
        )

    assert [(r.tier, r.cause, r.detail) for r in records] == [
        (tier, "not_attempted", f"force_tier is {tier}; the parser was not tried")
    ]
    ((_, _, data),) = _summary_events(caplog, "model_build")
    assert data["by_cause"] == {"not_attempted": 1}


@pytest.mark.parametrize("tier,cause", [(0, None), (2, "not_attempted")])
def test_an_index_builds_own_model_build_records_it_too(
    tmp_path, caplog, forced_tier_setting, tier, cause
):
    """The index build hands the model build its rows, each with its tier alone."""
    from ivy_lsp.core.workspace.detection import WorkspaceConfig
    from ivy_lsp.lsp.index_builder import IndexBuilder

    proto = tmp_path / "protocol-testing" / "demo"
    proto.mkdir(parents=True)
    _write(proto, ["a.ivy"])
    config = WorkspaceConfig(workspace_root=str(tmp_path), detected_by="test")
    forced_tier_setting(tier)

    with caplog.at_level(logging.INFO, logger=smb.__name__):
        summary = IndexBuilder(str(tmp_path), config).build_protocol(str(proto))

    assert summary["status"] == "ok"
    ((_, _, data),) = _summary_events(caplog, "model_build")
    assert data["by_cause"] == ({} if cause is None else {cause: 1})


def test_a_file_the_parser_refused_under_setting_1_stays_a_parse_error(
    tmp_path, caplog, forced_tier_setting
):
    """Setting 1 starts at the parser: a row at a lower tier is a refused parse."""
    from ivy_lsp.core.workspace.detection import WorkspaceConfig
    from ivy_lsp.lsp.index_builder import IndexBuilder

    proto = tmp_path / "protocol-testing" / "demo"
    proto.mkdir(parents=True)
    (proto / "a.ivy").write_text("#lang ivy1.7\n\ntype t\naction (\n")
    config = WorkspaceConfig(workspace_root=str(tmp_path), detected_by="test")
    forced_tier_setting(1)

    with caplog.at_level(logging.INFO, logger=smb.__name__):
        summary = IndexBuilder(str(tmp_path), config).build_protocol(str(proto))

    assert summary["parse_tiers"] == {"lexer": 1}
    ((_, _, data),) = _summary_events(caplog, "model_build")
    assert data["by_cause"] == {"parse_error": 1}


def test_a_forced_tier_leaves_a_missing_parser_named_as_the_cause(
    tmp_path, monkeypatch, forced_tier_setting
):
    """A build without the parser skips it whatever the setting says."""
    monkeypatch.setattr(
        "ivy_lsp.core.parsing.tiered_extractor.tier1_available", lambda: False
    )
    root = _sem_root(tmp_path, ["a.ivy"])
    resolver = IncludeResolver(workspace_root=root)
    forced_tier_setting(2)

    _, records = _build_semantic(
        root, ["a.ivy"], monkeypatch, include_resolver=resolver.resolve
    )

    assert [(r.cause, r.detail) for r in records] == [
        ("not_attempted", "parser_unavailable")
    ]


# -- a process whose Z3 install is broken -------------------------------------
#
# When libz3 cannot load, ``z3core.py`` raises ``Z3Exception`` (a plain
# ``Exception``) while ``import ivy.ivy_parser`` runs; ``ivy/z3_shim.py`` passes
# it through unwrapped, so ``IvyParserWrapper.parse`` does not wrap it either.


def test_with_a_broken_z3_both_builders_record_every_file_parser_unavailable(
    tmp_path, monkeypatch, z3_broken
):
    names = ["a.ivy", "b.ivy", "c.ivy"]
    root = _sem_root(tmp_path, names)

    _, semantic = _build_semantic(root, names, monkeypatch)
    _, graph = _build_graph(tmp_path, names)

    expected = [(n, "not_attempted", "parser_unavailable") for n in names]
    assert [(r.file, r.cause, r.detail) for r in semantic] == expected
    assert [(r.file, r.cause, r.detail) for r in graph] == expected


@pytest.mark.parametrize(
    "served, error_type",
    [(_BreakZ3, "Z3Exception"), (_BlockZ3, "ModuleNotFoundError")],
    ids=["broken-z3", "missing-z3"],
)
def test_the_probe_is_false_and_warns_once_with_the_type(
    monkeypatch, caplog, served, error_type
):
    monkeypatch.setattr(tiered_extractor, "_TIER1_PROBE_FAILURES_WARNED", set())
    with _z3_served_by(served()):
        with caplog.at_level(logging.WARNING, logger=tiered_extractor.__name__):
            assert tier1_available() is False
            assert tier1_available() is False

    warnings = [
        r
        for r in caplog.records
        if r.name == tiered_extractor.__name__ and r.levelno == logging.WARNING
    ]
    assert len(warnings) == 1
    assert f"{error_type}: " in warnings[0].getMessage()


def test_with_a_broken_z3_the_extractor_alone_reports_the_parser_unavailable(
    tmp_path, monkeypatch, z3_broken
):
    calls = []
    probe = tiered_extractor.tier1_available

    def _counting_probe():
        calls.append(1)
        return probe()

    monkeypatch.setattr(tiered_extractor, "tier1_available", _counting_probe)
    ext = TieredExtractor()
    first = ext.extract(_SOURCE, "a.ivy")
    second = ext.extract(_SOURCE, "b.ivy")

    assert first.parser_unavailable and second.parser_unavailable
    (err,) = [e for e in first.errors if e.tier == 1]
    assert err.error_type == "Z3Exception"
    # One probe, on the first failure; the second file does not retry tier 1.
    assert not [e for e in second.errors if e.tier == 1]
    assert len(calls) == 1
    assert _built_cause(tmp_path, monkeypatch, first) == "not_attempted"


def test_extractor_z3_exception_after_the_import_stays_a_parse_error(
    tmp_path, monkeypatch
):
    def _solver_error(self, source, filepath):
        raise Z3Exception("sort mismatch")

    # The parser module imports: the failure came from parsing, not the import.
    monkeypatch.setattr(tiered_extractor, "tier1_available", lambda: True)
    monkeypatch.setattr(TieredExtractor, "_try_parser", _solver_error)
    ext = TieredExtractor()
    first = ext.extract(_SOURCE, "a.ivy")
    second = ext.extract(_SOURCE, "b.ivy")

    assert not first.parser_unavailable and not second.parser_unavailable
    assert [e.error_type for e in second.errors if e.tier == 1] == ["Z3Exception"]
    assert _built_cause(tmp_path, monkeypatch, first) == "parse_error"


def test_parser_lock_timeout_is_the_builtin_the_classifier_maps():
    """The parser layer raises a plain ``TimeoutError`` when the lock is busy.

    Pins the type ``classify_degradation`` relies on: it maps recorded type
    names back to builtins only, and ``ParserSession`` raises no subclass.
    """
    from ivy_lsp.core.parsing import parser_session

    with parser_session.ParserSession(timeout=5, holder="another"):
        with pytest.raises(TimeoutError) as info:
            parser_session.ParserSession(timeout=0.05).__enter__()
    assert type(info.value) is TimeoutError
    rec = classify_degradation("a.ivy", 2, exc=info.value)
    assert rec.cause == "lock_timeout"
    via_name = classify_degradation(
        "a.ivy", 2, error_type=type(info.value).__name__, errors=[str(info.value)]
    )
    assert via_name.cause == "lock_timeout"


def test_real_extractor_lock_timeout_is_classified_lock_timeout(tmp_path, monkeypatch):
    from ivy_lsp.core.parsing import parser_session

    with parser_session.ParserSession(timeout=5, holder="another"):
        result = TieredExtractor(parser_timeout=0.05).extract(_SOURCE, "a.ivy")
    assert result.errors[0].error_type == "TimeoutError"
    assert _built_cause(tmp_path, monkeypatch, result) == "lock_timeout"


def test_file_record_rejects_a_cause_outside_the_closed_set():
    with pytest.raises(ValueError, match="bogus"):
        FileRecord("a.ivy", 0, "bogus", "")
