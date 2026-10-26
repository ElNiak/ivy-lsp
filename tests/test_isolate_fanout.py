"""isolate=None with fan_out verifies isolates individually, not whole-file.

``detect_isolates_for_file`` was defined and called from nowhere. These tests
pin the wiring: what fan-out runs, how N verdicts compose into the one result
shape callers expect, how the caller's ``timeout`` is divided, and what an
entry whose include closure could not be fully resolved is allowed to claim.
"""

import inspect
import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))


from ivy_lsp.core.adapters.null_adapter import (  # noqa: E402
    NullAstEnrichmentAdapter,
    NullCompilerAdapter,
)
from ivy_lsp.core.indexer.include_resolver import IncludeResolver  # noqa: E402
from ivy_lsp.core.semantic.analysis_pipeline import AnalysisPipeline  # noqa: E402
from ivy_lsp.core.semantic.model import SemanticModel  # noqa: E402
from ivy_lsp.core.verification import detect_isolates_for_file  # noqa: E402,F401
from ivy_lsp.infra.utils.ivy_output import find_ivy_files  # noqa: E402
from ivy_lsp.mcp import outcome as _outcome  # noqa: E402
from ivy_lsp.mcp.context import ToolContext  # noqa: E402
from ivy_lsp.mcp.tools import verification  # noqa: E402
from ivy_lsp.mcp.tools.verification_cache import IncludeClosure  # noqa: E402
from tests.helpers.null_parser import NullParserAdapter  # noqa: E402

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


class _Node:
    """A stand-in for a semantic-model SymbolNode."""

    def __init__(self, name: str, kind: str) -> None:
        self.name = name
        self.kind = kind


class _FakeModel:
    def __init__(self, nodes_by_file: dict) -> None:
        self._nodes_by_file = nodes_by_file

    def get_nodes_in_file(self, filepath: str) -> list:
        return self._nodes_by_file.get(filepath, [])

    def get_nodes_by_type(self, node_type: type) -> list:
        """Every file's nodes: each ``_Node`` stands in for a SymbolNode."""
        return [node for nodes in self._nodes_by_file.values() for node in nodes]


class _FakeMcp:
    """Captures the handlers ``register_verification_tools`` registers."""

    def __init__(self) -> None:
        self.tools: dict = {}

    def tool(self, *args, **kwargs):
        def _decorator(fn):
            self.tools[fn.__name__] = fn
            return fn

        return _decorator


class _Clock:
    """A monotonic clock the sub-run stub advances by hand."""

    def __init__(self) -> None:
        self.t = 0.0

    def monotonic(self) -> float:
        return self.t


def _register(tmp_path, isolates, source="#lang ivy1.7\n", model_state="ready"):
    """Register ivy_verify over a workspace whose model declares *isolates*.

    ``model_state`` is what ``get_model_status`` reports. It has to be set
    explicitly: a bare ``ToolContext`` defaults to ``not_built``, and
    ``_detect_isolates`` refuses to build a model on the verify path, so the
    default would make every fan-out degrade to a whole-file run.
    """
    entry = tmp_path / "entry.ivy"
    entry.write_text(source)
    abs_path = str(entry)
    nodes = [_Node(name, "isolate") for name in isolates]
    model = _FakeModel({abs_path: nodes, os.path.realpath(abs_path): nodes})

    ctx = ToolContext(root=str(tmp_path))
    # The MCP process's discovery, which isolate detection reads to know the
    # workspace files (the dataclass default takes no root); the default
    # analysis record answers every file analysed, as that process's is.
    ctx.find_ivy_files = find_ivy_files

    async def _get_model():
        return model

    ctx.get_model = _get_model
    ctx.get_model_status = lambda: {"state": model_state}
    mcp = _FakeMcp()
    verification.register_verification_tools(mcp, ctx)
    return mcp.tools["ivy_verify"], ctx


def _payload(result):
    """The structured dict ``safe_tool`` wraps in a CallToolResult."""
    return getattr(result, "structuredContent", result)


def _check_run(isolate, passed=1, failed=0):
    """A completed ``run_ivy_check`` result for one isolate."""
    summary = [{"name": isolate, "passed": passed, "failed": failed, "by_type": {}}]
    return {
        "success": failed == 0,
        "diagnostics": [],
        "diagnostic_count": 0,
        "error_summary": "" if not failed else f"{failed} checks failed",
        "check_results": {
            "total": passed + failed,
            "passed": passed,
            "failed": failed,
            "isolate_summary": summary,
            "failed_checks": [],
        },
        "raw_output": f"Isolate {isolate}:\n",
        "duration_seconds": 0.01,
    }


def _timeout_run(isolate):
    """A ``run_ivy_check`` result for an isolate that never finished."""
    return {
        "success": False,
        "timed_out": True,
        "diagnostics": [],
        "diagnostic_count": 0,
        "error_summary": f"Timed out. isolate {isolate}",
        "check_results": {
            "total": 0,
            "passed": 0,
            "failed": 0,
            "isolate_summary": [],
            "failed_checks": [],
        },
        "raw_output": "",
        "duration_seconds": 0.02,
    }


def _stub_checks(results_by_isolate, clock=None, spend=0.0):
    """An AsyncMock for ``shared_ivy_check`` dispatching on the isolate kwarg."""

    async def _run(**kwargs):
        if clock is not None:
            clock.t += spend
        return results_by_isolate[kwargs.get("isolate")]

    return AsyncMock(side_effect=_run)


# ---------------------------------------------------------------------------
# The brief's two source-level guards
# ---------------------------------------------------------------------------


def test_the_detector_is_actually_called():
    """It was dead code before this task."""
    assert "detect_isolates_for_file" in inspect.getsource(verification)


def test_fan_out_is_a_declared_parameter():
    assert "fan_out" in inspect.getsource(verification.register_verification_tools)


# ---------------------------------------------------------------------------
# What fan-out runs
# ---------------------------------------------------------------------------


async def test_fan_out_runs_one_check_per_isolate(tmp_path):
    """Two declared isolates become two ivy_check runs, not one whole-file run."""
    ivy_verify, _ = _register(tmp_path, ["iso_a", "iso_b"])
    stub = _stub_checks({"iso_a": _check_run("iso_a"), "iso_b": _check_run("iso_b")})
    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(verification, "ivy_entry_importable", return_value=True),
    ):
        data = _payload(await ivy_verify(relative_path="entry.ivy", fan_out=True))

    assert stub.await_count == 2
    assert [c.kwargs["isolate"] for c in stub.await_args_list] == ["iso_a", "iso_b"]
    assert data["fan_out"] is True
    assert data["isolates"] == ["iso_a", "iso_b"]


async def test_default_is_a_single_whole_file_run(tmp_path):
    """fan_out defaults off, so existing callers see exactly what they saw."""
    ivy_verify, _ = _register(tmp_path, ["iso_a", "iso_b"])
    stub = _stub_checks({None: _check_run("iso_a")})
    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(verification, "ivy_entry_importable", return_value=True),
    ):
        data = _payload(await ivy_verify(relative_path="entry.ivy"))

    assert stub.await_count == 1
    assert stub.await_args_list[0].kwargs["isolate"] is None
    assert not data.get("fan_out")


async def test_no_detected_isolates_falls_back_to_whole_file(tmp_path):
    """Fan-out degrades to the whole-file run rather than verifying nothing."""
    ivy_verify, _ = _register(tmp_path, [])
    stub = _stub_checks({None: _check_run("this")})
    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(verification, "ivy_entry_importable", return_value=True),
    ):
        data = _payload(await ivy_verify(relative_path="entry.ivy", fan_out=True))

    assert stub.await_count == 1
    assert stub.await_args_list[0].kwargs["isolate"] is None
    assert data.get("fan_out") is False
    reason = data["fan_out_skipped_reason"].lower()
    assert "no isolate is declared" in reason
    assert "not built" not in reason, "the model was read; say what it said"


async def test_the_detector_returns_the_declared_isolates(tmp_path):
    """Detection is asserted directly, not only through what fan-out ran."""
    _ivy_verify, ctx = _register(tmp_path, ["iso_a", "iso_b"])
    closure = verification.resolve_include_closure(
        str(tmp_path / "entry.ivy"), ctx.include_resolver
    )

    names = await verification._detect_isolates(
        ctx, str(tmp_path / "entry.ivy"), closure
    )

    assert names == ["iso_a", "iso_b"]


async def test_an_unbuilt_model_is_never_built_on_the_verify_path(tmp_path):
    """A cold build inside a verify is charged to no caller's budget."""
    built = []

    _ivy_verify, ctx = _register(tmp_path, ["iso_a"], model_state="not_built")
    real_get_model = ctx.get_model

    async def _tracking_get_model():
        built.append(True)
        return await real_get_model()

    ctx.get_model = _tracking_get_model
    closure = verification.resolve_include_closure(
        str(tmp_path / "entry.ivy"), ctx.include_resolver
    )

    names = await verification._detect_isolates(
        ctx, str(tmp_path / "entry.ivy"), closure
    )

    assert (
        names is verification.IsolatesUnread.MODEL_NOT_BUILT
    ), "an unread model must not answer 'declares none'"
    assert built == [], "the verify path built a semantic model"


async def test_an_unbuilt_model_degrades_the_fan_out_to_whole_file(tmp_path):
    """The end-to-end consequence of the gate: a run, not an empty verdict.

    The file here declares ``iso_a``, so a reason saying it declares none
    would be a claim about the file that nothing had checked.
    """
    ivy_verify, _ = _register(tmp_path, ["iso_a"], model_state="not_built")
    stub = _stub_checks({None: _check_run("this")})
    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(verification, "ivy_entry_importable", return_value=True),
    ):
        data = _payload(await ivy_verify(relative_path="entry.ivy", fan_out=True))

    assert stub.await_count == 1
    assert stub.await_args_list[0].kwargs["isolate"] is None
    assert data.get("fan_out") is False
    reason = data["fan_out_skipped_reason"].lower()
    assert "not built" in reason
    assert (
        "no isolate is declared" not in reason
    ), "the model was never read, so the file's isolates are unknown"


# ---------------------------------------------------------------------------
# A Language Server's model is read only where it has analysed the closure
# ---------------------------------------------------------------------------

# A deep index that has finished, as WorkspaceIndexer.get_deep_index_progress
# gives it: the record, not the phase, is what these tests vary.
_DEEP_INDEX_FINISHED = {
    "running": False,
    "total_test_files": 1,
    "completed_test_files": 1,
    "current_file": None,
    "started_at": 1.0,
    "file_status_count": 0,
    "file_statuses": {},
}


def _language_server_closure(tmp_path, isolates_by_file, model_type=None):
    """A Language Server's sidecar context over an entry and the stack it includes.

    The server's semantic model declares *isolates_by_file* (keyed ``entry`` and
    ``stack``, and ``elsewhere``: a workspace file the entry does not include,
    written only when that key is given); its analysis pipeline starts with
    nothing on record, and its resolver discovers the files under *tmp_path*.

    Args:
        tmp_path: The workspace root.
        isolates_by_file: Isolate names per file key.
        model_type: The semantic model's class, ``_FakeModel`` by default.

    Returns:
        ``(ctx, pipeline, entry, stack)``, the paths as strings.
    """
    entry = tmp_path / "entry.ivy"
    stack = tmp_path / "stack.ivy"
    entry.write_text("#lang ivy1.7\ninclude stack\n")
    stack.write_text("#lang ivy1.7\n")
    files = [("entry", entry), ("stack", stack)]
    if "elsewhere" in isolates_by_file:
        elsewhere = tmp_path / "elsewhere.ivy"
        elsewhere.write_text("#lang ivy1.7\n")
        files.append(("elsewhere", elsewhere))
    nodes_by_file = {}
    for key, path in files:
        nodes = [_Node(name, "isolate") for name in isolates_by_file.get(key, [])]
        nodes_by_file[str(path)] = nodes
        nodes_by_file[os.path.realpath(path)] = nodes
    pipeline = AnalysisPipeline(
        model=SemanticModel(),
        parser_adapter=NullParserAdapter(),
        enrichment_adapter=NullAstEnrichmentAdapter(),
        compiler_adapter=NullCompilerAdapter(),
    )
    server = MagicMock()
    server._indexer = SimpleNamespace(
        resolver=IncludeResolver(str(tmp_path)),
        _workspace_root=str(tmp_path),
        get_deep_index_progress=lambda: dict(_DEEP_INDEX_FINISHED),
    )
    server._semantic_model = (model_type or _FakeModel)(nodes_by_file)
    server._workspace_context = None
    server.analysis_pipeline = pipeline
    ctx = ToolContext.from_lsp_server(server)
    return ctx, pipeline, str(entry), str(stack)


async def test_a_closure_member_not_analysed_through_tier_2_is_not_read(
    tmp_path, caplog
):
    """A file the server has not analysed has empty rows, not "no isolate".

    The stack has had Tier 1 only, so its declarations are not in the model
    yet: reading it would answer for a file nothing has checked.
    """
    ctx, pipeline, entry, stack = _language_server_closure(
        tmp_path, {"stack": ["iso_a"]}
    )
    pipeline.mark_files_analyzed({entry})
    pipeline.run_tier1("#lang ivy1.7\n", stack)

    with caplog.at_level(logging.DEBUG, logger=verification.logger.name):
        names = await verification._detect_isolates(
            ctx, entry, IncludeClosure(mtimes={stack: 0.0})
        )

    assert (
        names is verification.IsolatesUnread.NOT_ANALYSED
    ), "an unanalysed closure must not be read as declaring"
    assert any(
        stack in rec.getMessage()
        for rec in caplog.records
        if rec.name == verification.logger.name and rec.levelno == logging.DEBUG
    ), [rec.getMessage() for rec in caplog.records]


async def test_an_analysed_closure_that_declares_no_isolate_reads_empty(tmp_path):
    """The model holds an isolate, in a file the entry does not include.

    So the model is one whose rows can say "none here", and the closure's
    empty rows are the answer: no isolate is declared by it.
    """
    ctx, pipeline, entry, stack = _language_server_closure(
        tmp_path, {"elsewhere": ["iso_far"]}
    )
    pipeline.mark_files_analyzed({entry, stack})

    names = await verification._detect_isolates(
        ctx, entry, IncludeClosure(mtimes={stack: 0.0})
    )

    assert names == []


async def test_an_analysed_closure_that_declares_isolates_reads_their_names(
    tmp_path,
):
    ctx, pipeline, entry, stack = _language_server_closure(
        tmp_path, {"entry": ["iso_a"], "stack": ["iso_b"]}
    )
    pipeline.mark_files_analyzed({entry, stack})

    names = await verification._detect_isolates(
        ctx, entry, IncludeClosure(mtimes={stack: 0.0})
    )

    assert names == ["iso_a", "iso_b"]


async def test_a_standard_library_member_no_pass_analyses_is_still_read(
    tmp_path, tmp_path_factory
):
    """The standard library is never analysed, so it never holds detection off."""
    library = tmp_path_factory.mktemp("include") / "collections.ivy"
    library.write_text("#lang ivy1.7\n")
    ctx, pipeline, entry, stack = _language_server_closure(
        tmp_path, {"stack": ["iso_a"]}
    )
    pipeline.mark_files_analyzed({entry, stack})

    names = await verification._detect_isolates(
        ctx, entry, IncludeClosure(mtimes={stack: 0.0, str(library): 0.0})
    )

    assert names == ["iso_a"]


async def test_the_mcp_process_never_walks_the_workspace_to_detect_isolates(
    tmp_path,
):
    """Its record names nothing unanalysed, so no file's membership is asked."""
    _ivy_verify, ctx = _register(tmp_path, ["iso_a"])
    walks = []
    ctx.find_ivy_files = lambda root: walks.append(root) or []

    names = await verification._detect_isolates(
        ctx, str(tmp_path / "entry.ivy"), IncludeClosure(mtimes={})
    )

    assert names == ["iso_a"]
    assert walks == []


async def test_an_unanalysed_entry_is_not_read(tmp_path):
    """The entry's own rows are empty too until the server analyses it."""
    ctx, pipeline, entry, stack = _language_server_closure(
        tmp_path, {"stack": ["iso_a"]}
    )
    pipeline.run_tier1("#lang ivy1.7\ninclude stack\n", entry)
    pipeline.mark_files_analyzed({stack})

    names = await verification._detect_isolates(
        ctx, entry, IncludeClosure(mtimes={stack: 0.0})
    )

    assert names is verification.IsolatesUnread.NOT_ANALYSED


def _refuse_the_record(_files, _tier):
    raise RuntimeError("record unreadable")


async def test_a_record_that_cannot_be_read_is_its_own_cause(tmp_path):
    ctx, pipeline, entry, stack = _language_server_closure(
        tmp_path, {"stack": ["iso_a"]}
    )
    pipeline.mark_files_analyzed({entry, stack})
    ctx.read_analysis_record = _refuse_the_record

    names = await verification._detect_isolates(
        ctx, entry, IncludeClosure(mtimes={stack: 0.0})
    )

    assert names is verification.IsolatesUnread.RECORD_UNREADABLE


async def test_a_workspace_discovery_that_fails_is_the_same_cause(tmp_path):
    """The record names a file, and which files are the workspace's is unknown."""
    ctx, pipeline, entry, stack = _language_server_closure(
        tmp_path, {"stack": ["iso_a"]}
    )
    pipeline.mark_files_analyzed({stack})

    def refuse_discovery(*_args, **_kwargs):
        raise RuntimeError("discovery failed")

    ctx.include_resolver.find_all_ivy_files = refuse_discovery

    names = await verification._detect_isolates(
        ctx, entry, IncludeClosure(mtimes={stack: 0.0})
    )

    assert names is verification.IsolatesUnread.RECORD_UNREADABLE


_NOT_BUILT_REASON = (
    "the semantic model is not built, so this file's isolates could not be read"
)
_NOT_ANALYSED_REASON = (
    "the server has not analysed this file and its includes yet, so this "
    "file's isolates could not be read"
)
_RECORD_UNREADABLE_REASON = (
    "the server could not tell whether it has analysed this file and its "
    "includes, so this file's isolates could not be read"
)
_NO_ISOLATE_ROW_REASON = (
    "the server's semantic model holds no isolate of any file, so this "
    "file's isolates could not be read"
)


async def _two_fan_outs(tmp_path, prepare, isolates_by_file=None):
    """Run two cached fan-outs of the entry over a Language Server's context.

    *prepare* receives ``(ctx, pipeline, entry, stack)`` before the calls, to
    set what the server has analysed and how its model and record read.
    The server's model declares *isolates_by_file*, as
    ``_language_server_closure`` reads it: ``iso_a`` in the stack by default.

    Returns:
        ``(first, second, stub)``: the two replies and the ``ivy_check`` stub.
    """
    if isolates_by_file is None:
        isolates_by_file = {"stack": ["iso_a"]}
    ctx, pipeline, entry, stack = _language_server_closure(tmp_path, isolates_by_file)
    prepare(ctx, pipeline, entry, stack)
    mcp = _FakeMcp()
    verification.register_verification_tools(mcp, ctx)
    ivy_verify = mcp.tools["ivy_verify"]
    stub = _stub_checks({None: _check_run("this")})
    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(verification, "ivy_entry_importable", return_value=True),
    ):
        first = _payload(
            await ivy_verify(relative_path="entry.ivy", fan_out=True, use_cache=True)
        )
        second = _payload(
            await ivy_verify(relative_path="entry.ivy", fan_out=True, use_cache=True)
        )
    return first, second, stub


async def test_a_fan_out_over_an_unanalysed_closure_says_so_and_is_not_kept(
    tmp_path,
):
    """The cause passes once the server analyses the files, so no cache keeps it."""

    def prepare(_ctx, pipeline, entry, _stack):
        pipeline.mark_files_analyzed({entry})

    first, second, stub = await _two_fan_outs(tmp_path, prepare)

    assert first["fan_out"] is False
    assert first["fan_out_skipped_reason"] == _NOT_ANALYSED_REASON
    assert stub.await_count == 2, "the degraded run was served from the cache"
    assert second["cached"] is False
    assert second["fan_out_skipped_reason"] == _NOT_ANALYSED_REASON


async def test_a_fan_out_whose_record_cannot_be_read_says_so_and_is_not_kept(
    tmp_path,
):
    def prepare(ctx, pipeline, entry, stack):
        pipeline.mark_files_analyzed({entry, stack})
        ctx.read_analysis_record = _refuse_the_record

    first, second, stub = await _two_fan_outs(tmp_path, prepare)

    assert first["fan_out"] is False
    assert first["fan_out_skipped_reason"] == _RECORD_UNREADABLE_REASON
    assert stub.await_count == 2, "the degraded run was served from the cache"
    assert second["cached"] is False


async def test_a_fan_out_over_a_model_with_no_isolate_row_says_so_and_is_not_kept(
    tmp_path,
):
    """The cause passes once the model holds isolate rows, so no cache keeps it."""

    def prepare(_ctx, pipeline, entry, stack):
        pipeline.mark_files_analyzed({entry, stack})

    first, second, stub = await _two_fan_outs(tmp_path, prepare, {})

    assert first["fan_out"] is False
    assert first["fan_out_skipped_reason"] == _NO_ISOLATE_ROW_REASON
    assert stub.await_count == 2, "the degraded run was served from the cache"
    assert second["cached"] is False
    assert second["fan_out_skipped_reason"] == _NO_ISOLATE_ROW_REASON


async def test_a_fan_out_over_an_unbuilt_model_says_so_and_is_kept(tmp_path):
    """An unbuilt model reads and caches as it always has.

    This also shows the closure here is cacheable, so the three tests above
    that see no cached reply are not vacuous.
    """

    def prepare(ctx, pipeline, entry, stack):
        pipeline.mark_files_analyzed({entry, stack})
        ctx.get_model_status = lambda: {"state": "not_built"}

    first, second, stub = await _two_fan_outs(tmp_path, prepare)

    assert first["fan_out"] is False
    assert first["fan_out_skipped_reason"] == _NOT_BUILT_REASON
    assert stub.await_count == 1
    assert second["cached"] is True
    assert second["fan_out_skipped_reason"] == _NOT_BUILT_REASON


# ---------------------------------------------------------------------------
# A Language Server whose semantic model holds no isolate row of any file
# ---------------------------------------------------------------------------


async def test_a_real_tier_2_analysis_writes_no_isolate_row_so_detection_says_so(
    bgp_protocol_dir,
):
    """The tripwire: a Language Server's own analysis of a real module.

    ``bgp_stack/bgp_header_message.ivy`` declares ``trusted isolate iso = this``.
    The server's Tier 2 parses it with the Ivy parser and writes its action and
    type rows, and no isolate row. So the server's model holds none, and
    detection must say so rather than that the file declares none.

    Once Tier 2 writes isolate rows this test goes red: the file is on Tier 2's
    record, so detection reads its rows and finds ``iso``. The change that makes
    Tier 2 write them removes the cause asserted here, its catalog rows and this
    test.
    """
    # Imported here, so a missing Ivy parser fails this test rather than skip it.
    from ivy_lsp.core.adapters.ast_enrichment_adapter import AstEnrichmentAdapter
    from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

    path = os.path.join(bgp_protocol_dir, "bgp_stack", "bgp_header_message.ivy")
    source = Path(path).read_text()
    assert "isolate iso = this" in source
    resolver = IncludeResolver(bgp_protocol_dir)
    model = SemanticModel()
    pipeline = AnalysisPipeline(
        model=model,
        parser_adapter=IvyParserWrapper(
            resolve_callback=resolver.resolve,
            stdlib_resolve_callback=resolver.resolve_stdlib,
        ),
        enrichment_adapter=AstEnrichmentAdapter(),
        compiler_adapter=NullCompilerAdapter(),
    )
    pipeline.run_tier1(source, path)
    pipeline.run_tier2(source, path)
    server = MagicMock()
    server._indexer = SimpleNamespace(
        resolver=resolver,
        _workspace_root=bgp_protocol_dir,
        get_deep_index_progress=lambda: dict(_DEEP_INDEX_FINISHED),
    )
    server._semantic_model = model
    server._workspace_context = None
    server.analysis_pipeline = pipeline
    ctx = ToolContext.from_lsp_server(server)

    # The premise: Tier 2 ran on the file and wrote its rows.
    assert ctx.read_analysis_record([path], 2)["unanalysed"] == []
    assert any(
        getattr(node, "kind", None) == "action"
        for node in model.get_nodes_in_file(path)
    )

    detected = await verification._detect_isolates(ctx, path, IncludeClosure(mtimes={}))

    assert getattr(detected, "reason", detected) == _NO_ISOLATE_ROW_REASON


async def test_a_model_with_no_isolate_row_says_so_before_reading_the_record(
    tmp_path,
):
    """No analysis would find an isolate in such a model, so none is promised.

    The stack is not analysed through Tier 2, which used to answer the
    not-analysed reason: a reason that says an analysis would help.
    """
    ctx, pipeline, entry, stack = _language_server_closure(tmp_path, {})
    pipeline.mark_files_analyzed({entry})

    detected = await verification._detect_isolates(
        ctx, entry, IncludeClosure(mtimes={stack: 0.0})
    )

    assert getattr(detected, "reason", detected) == _NO_ISOLATE_ROW_REASON
    assert detected is verification.IsolatesUnread.MODEL_HOLDS_NO_ISOLATE


class _ModelWhoseKindsCannotBeRead(_FakeModel):
    def get_nodes_by_type(self, node_type: type) -> list:
        raise RuntimeError("kinds unreadable")


async def test_a_model_whose_kinds_cannot_be_read_is_read_as_before(tmp_path, caplog):
    """A failed probe claims nothing about the model, so detection goes on.

    Here it reaches the analysis record, which names the stack unanalysed.
    """
    ctx, pipeline, entry, stack = _language_server_closure(
        tmp_path, {}, model_type=_ModelWhoseKindsCannotBeRead
    )
    pipeline.mark_files_analyzed({entry})

    with caplog.at_level(logging.WARNING, logger=verification.logger.name):
        detected = await verification._detect_isolates(
            ctx, entry, IncludeClosure(mtimes={stack: 0.0})
        )

    assert detected is verification.IsolatesUnread.NOT_ANALYSED
    assert any(
        rec.name == verification.logger.name and rec.levelno == logging.WARNING
        for rec in caplog.records
    ), [rec.getMessage() for rec in caplog.records]


async def test_an_explicit_isolate_with_fan_out_runs_its_public_actions(tmp_path):
    """With isolate= named, fan_out divides that isolate by its public actions.

    The isolate fan-out applies only when the caller named no isolate; with
    one, map #9's 33 ruling 5 makes the same flag the per-action fan-out
    (tests/test_action_fan_out.py), so the old skip is gone.
    """
    ivy_verify, _ = _register(tmp_path, ["iso_a", "iso_b"])
    stub = _stub_checks({"iso_a": _check_run("iso_a")})
    probe = {
        "status": "ok",
        "isolates": {
            "iso_a": {
                "actions": ["hit"],
                "skipped": None,
                "skip_detail": None,
                "error": None,
            }
        },
        "message": None,
        "diagnostics": [],
        "duration_seconds": 0.1,
        "raw_output_tail": "",
    }
    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(verification, "ivy_entry_importable", return_value=True),
        patch(
            "ivy_lsp.mcp.tools.verification_cache.probe_public_actions",
            AsyncMock(return_value=probe),
        ),
    ):
        data = _payload(
            await ivy_verify(relative_path="entry.ivy", isolate="iso_a", fan_out=True)
        )

    assert stub.await_count == 1
    assert stub.await_args.kwargs["isolate"] == "iso_a"
    assert stub.await_args.kwargs["action"] == "hit"
    assert data.get("fan_out") is True
    assert "fan_out_skipped_reason" not in data
    assert data["outcome"]["mode"] == "action_fan_out"


# ---------------------------------------------------------------------------
# Composition: N verdicts into one
# ---------------------------------------------------------------------------


async def test_every_isolate_passing_is_a_pass(tmp_path):
    ivy_verify, _ = _register(tmp_path, ["iso_a", "iso_b"])
    stub = _stub_checks({"iso_a": _check_run("iso_a"), "iso_b": _check_run("iso_b")})
    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(verification, "ivy_entry_importable", return_value=True),
    ):
        data = _payload(await ivy_verify(relative_path="entry.ivy", fan_out=True))

    assert data["success"] is True
    assert data["outcome"]["status"] == _outcome.PASS
    assert sorted(data["outcome"]["evidence"]["subjects"]) == ["iso_a", "iso_b"]
    assert data["outcome"]["evidence"]["evaluated"] == 2


async def test_a_refutation_is_not_collapsed_by_a_neighbours_timeout(tmp_path):
    """One isolate FAILs, another times out: FAIL stands, the timeout shows."""
    ivy_verify, _ = _register(tmp_path, ["iso_a", "iso_b"])
    stub = _stub_checks(
        {
            "iso_a": _check_run("iso_a", passed=0, failed=1),
            "iso_b": _timeout_run("iso_b"),
        }
    )
    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(verification, "ivy_entry_importable", return_value=True),
    ):
        data = _payload(await ivy_verify(relative_path="entry.ivy", fan_out=True))

    outcome = data["outcome"]
    assert outcome["status"] == _outcome.FAIL
    assert outcome["reason"] == "check_failed"
    assert "iso_a" in outcome["evidence"]["subjects"]
    assert "iso_b" in outcome["evidence"]["unevaluated"]
    assert data["success"] is False


async def test_every_isolate_timing_out_is_incomplete(tmp_path):
    ivy_verify, _ = _register(tmp_path, ["iso_a", "iso_b"])
    stub = _stub_checks(
        {"iso_a": _timeout_run("iso_a"), "iso_b": _timeout_run("iso_b")}
    )
    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(verification, "ivy_entry_importable", return_value=True),
    ):
        data = _payload(await ivy_verify(relative_path="entry.ivy", fan_out=True))

    outcome = data["outcome"]
    assert outcome["status"] == _outcome.INCOMPLETE
    assert outcome["reason"] == "timeout"
    assert sorted(outcome["evidence"]["unevaluated"]) == ["iso_a", "iso_b", "this"]
    assert outcome["partial"] is True


async def test_a_fan_out_pass_says_the_whole_file_scope_was_not_attempted(tmp_path):
    """A fan-out never runs the top-level scope, so it may not stay silent."""
    ivy_verify, _ = _register(tmp_path, ["iso_a", "iso_b"])
    stub = _stub_checks({"iso_a": _check_run("iso_a"), "iso_b": _check_run("iso_b")})
    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(verification, "ivy_entry_importable", return_value=True),
    ):
        data = _payload(await ivy_verify(relative_path="entry.ivy", fan_out=True))

    outcome = data["outcome"]
    assert outcome["status"] == _outcome.PASS
    assert (
        "this" in outcome["evidence"]["unevaluated"]
    ), "a fan-out PASS claimed a scope it never attempted"


async def test_a_ran_timeout_beside_a_pass_is_incomplete(tmp_path):
    """The sibling of the skipped-isolate case: it ran, and it did not finish."""
    ivy_verify, _ = _register(tmp_path, ["iso_a", "iso_b"])
    stub = _stub_checks({"iso_a": _check_run("iso_a"), "iso_b": _timeout_run("iso_b")})
    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(verification, "ivy_entry_importable", return_value=True),
    ):
        data = _payload(await ivy_verify(relative_path="entry.ivy", fan_out=True))

    outcome = data["outcome"]
    assert outcome["status"] == _outcome.INCOMPLETE
    assert outcome["reason"] == "timeout"
    assert data["success"] is False, "a PASS covered an isolate that never finished"
    assert "iso_a" in outcome["evidence"]["subjects"]
    assert "iso_b" in outcome["evidence"]["unevaluated"]


async def test_an_unevaluated_isolate_is_listed_in_check_results(tmp_path):
    """A timed-out isolate gets a 0/0 summary entry, never a mined PASS."""
    ivy_verify, _ = _register(tmp_path, ["iso_a", "iso_b"])
    stub = _stub_checks({"iso_a": _check_run("iso_a"), "iso_b": _timeout_run("iso_b")})
    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(verification, "ivy_entry_importable", return_value=True),
    ):
        data = _payload(await ivy_verify(relative_path="entry.ivy", fan_out=True))

    entries = {e["name"]: e for e in data["check_results"]["isolate_summary"]}
    assert entries["iso_b"]["passed"] == 0
    assert entries["iso_b"]["failed"] == 0
    assert data["check_results"]["passed"] == 1


# ---------------------------------------------------------------------------
# Budget
# ---------------------------------------------------------------------------


async def test_the_budget_is_shared_between_isolates(tmp_path):
    """Each isolate gets its fair share of the caller's own timeout."""
    ivy_verify, _ = _register(tmp_path, ["iso_a", "iso_b"])
    clock = _Clock()
    stub = _stub_checks(
        {"iso_a": _check_run("iso_a"), "iso_b": _check_run("iso_b")},
        clock=clock,
        spend=10.0,
    )
    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(verification, "time", clock),
        patch.object(verification, "ivy_entry_importable", return_value=True),
    ):
        data = _payload(
            await ivy_verify(relative_path="entry.ivy", fan_out=True, timeout=100.0)
        )

    budgets = [c.kwargs["timeout"] for c in stub.await_args_list]
    assert budgets[0] == pytest.approx(50.0)
    assert budgets[1] == pytest.approx(90.0)
    assert data["isolate_budgets"]["iso_a"] == pytest.approx(50.0)


async def test_an_exhausted_budget_stops_the_fan_out(tmp_path):
    """A stalling isolate cannot cost the rest their verdicts silently."""
    ivy_verify, _ = _register(tmp_path, ["iso_a", "iso_b", "iso_c"])
    clock = _Clock()
    stub = _stub_checks(
        {
            "iso_a": _timeout_run("iso_a"),
            "iso_b": _check_run("iso_b"),
            "iso_c": _check_run("iso_c"),
        },
        clock=clock,
        spend=100.0,
    )
    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(verification, "time", clock),
        patch.object(verification, "ivy_entry_importable", return_value=True),
    ):
        data = _payload(
            await ivy_verify(relative_path="entry.ivy", fan_out=True, timeout=100.0)
        )

    assert stub.await_count == 1
    unevaluated = data["outcome"]["evidence"]["unevaluated"]
    assert "iso_b" in unevaluated
    assert "iso_c" in unevaluated
    assert data["isolates_skipped"] == ["iso_b", "iso_c"]


async def test_a_skipped_isolate_denies_the_fan_out_a_pass(tmp_path):
    """Isolates nobody checked cannot ride an earlier isolate's PASS."""
    ivy_verify, _ = _register(tmp_path, ["iso_a", "iso_b", "iso_c"])
    clock = _Clock()
    stub = _stub_checks(
        {
            "iso_a": _check_run("iso_a"),
            "iso_b": _check_run("iso_b"),
            "iso_c": _check_run("iso_c"),
        },
        clock=clock,
        spend=100.0,
    )
    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(verification, "time", clock),
        patch.object(verification, "ivy_entry_importable", return_value=True),
    ):
        data = _payload(
            await ivy_verify(relative_path="entry.ivy", fan_out=True, timeout=100.0)
        )

    assert stub.await_count == 1
    assert data["outcome"]["status"] == _outcome.INCOMPLETE
    assert data["outcome"]["reason"] == "timeout"
    assert data["success"] is False, "a PASS covered two unchecked isolates"
    assert "iso_a" in data["outcome"]["evidence"]["subjects"]


# ---------------------------------------------------------------------------
# Journalling and caching
# ---------------------------------------------------------------------------


async def test_each_isolate_is_journalled_on_its_own(tmp_path):
    """Journalling the merged dict would drop every completed verdict."""
    from ivy_lsp.mcp.tools import verify_journal

    ivy_verify, _ = _register(tmp_path, ["iso_a", "iso_b"])
    stub = _stub_checks({"iso_a": _check_run("iso_a"), "iso_b": _timeout_run("iso_b")})
    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(
            verify_journal, "journal_verify_result", return_value=[]
        ) as journal,
        patch.object(verification, "ivy_entry_importable", return_value=True),
    ):
        await ivy_verify(relative_path="entry.ivy", fan_out=True)

    journalled = [c.args[2] for c in journal.call_args_list]
    assert journalled == ["iso_a", "iso_b"]


async def test_each_isolate_result_is_cached_under_its_own_key(tmp_path):
    """Per-isolate granularity is what makes a later single-isolate call cheap."""
    ivy_verify, ctx = _register(tmp_path, ["iso_a", "iso_b"])
    stub = _stub_checks({"iso_a": _check_run("iso_a"), "iso_b": _check_run("iso_b")})
    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(verification, "ivy_entry_importable", return_value=True),
    ):
        await ivy_verify(relative_path="entry.ivy", fan_out=True, use_cache=True)
        stub.reset_mock()
        data = _payload(
            await ivy_verify(relative_path="entry.ivy", isolate="iso_a", use_cache=True)
        )

    assert stub.await_count == 0, "a cached per-isolate result was re-verified"
    assert data["cached"] is True


# ---------------------------------------------------------------------------
# A fan-out result and a whole-file result are different verifications
# ---------------------------------------------------------------------------


async def test_a_fan_out_verdict_is_never_served_to_a_plain_request(tmp_path):
    """A fan-out never attempts the top-level scope the plain caller asked for."""
    ivy_verify, _ = _register(tmp_path, ["iso_a", "iso_b"])
    stub = _stub_checks(
        {
            "iso_a": _check_run("iso_a"),
            "iso_b": _check_run("iso_b"),
            None: _check_run("this"),
        }
    )
    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(verification, "ivy_entry_importable", return_value=True),
    ):
        await ivy_verify(relative_path="entry.ivy", fan_out=True, use_cache=True)
        assert stub.await_count == 2
        data = _payload(await ivy_verify(relative_path="entry.ivy", use_cache=True))

    assert stub.await_count == 3, "the plain request was answered from the fan-out"
    assert stub.await_args_list[-1].kwargs["isolate"] is None
    assert data.get("fan_out") is None
    assert data["cached"] is False


async def test_a_whole_file_verdict_is_never_served_to_a_fan_out_request(tmp_path):
    """The reverse direction of the same key collision."""
    ivy_verify, _ = _register(tmp_path, ["iso_a", "iso_b"])
    stub = _stub_checks(
        {
            None: _check_run("this"),
            "iso_a": _check_run("iso_a"),
            "iso_b": _check_run("iso_b"),
        }
    )
    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(verification, "ivy_entry_importable", return_value=True),
    ):
        await ivy_verify(relative_path="entry.ivy", use_cache=True)
        assert stub.await_count == 1
        data = _payload(
            await ivy_verify(relative_path="entry.ivy", fan_out=True, use_cache=True)
        )

    assert stub.await_count == 3, "the fan-out was answered from the whole-file run"
    assert data["fan_out"] is True
    assert data["cached"] is False


async def test_a_repeated_fan_out_hits_its_own_cache_entry(tmp_path):
    """Separating the keys must not cost the fan-out its own cache."""
    ivy_verify, _ = _register(tmp_path, ["iso_a", "iso_b"])
    stub = _stub_checks({"iso_a": _check_run("iso_a"), "iso_b": _check_run("iso_b")})
    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(verification, "ivy_entry_importable", return_value=True),
    ):
        await ivy_verify(relative_path="entry.ivy", fan_out=True, use_cache=True)
        data = _payload(
            await ivy_verify(relative_path="entry.ivy", fan_out=True, use_cache=True)
        )

    assert stub.await_count == 2
    assert data["cached"] is True
    assert data["fan_out"] is True


# ---------------------------------------------------------------------------
# An include closure that could not be fully resolved
# ---------------------------------------------------------------------------


async def test_an_unresolvable_include_is_named_in_the_result(tmp_path):
    """Otherwise a file that can never cache reports no reason why."""
    ivy_verify, _ = _register(tmp_path, [], source="#lang ivy1.7\ninclude ghost\n")
    stub = _stub_checks({None: _check_run("this")})
    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(verification, "ivy_entry_importable", return_value=True),
    ):
        data = _payload(await ivy_verify(relative_path="entry.ivy", use_cache=True))

    assert data["include_closure_complete"] is False
    assert data["unresolved_includes"] == ["ghost"]


def test_an_unresolvable_include_marks_the_closure_incomplete(tmp_path):
    from ivy_lsp.mcp.tools.verification_cache import resolve_include_closure

    src = tmp_path / "a.ivy"
    src.write_text("#lang ivy1.7\ninclude ghost\n")

    class _Resolver:
        def resolve(self, name, from_file):
            return None

    closure = resolve_include_closure(str(src), _Resolver())
    assert closure.complete is False
    assert closure.unresolved == ("ghost",)
    assert closure.mtimes == {}


def test_a_truncated_closure_is_incomplete(tmp_path):
    from ivy_lsp.mcp.tools.verification_cache import resolve_include_closure

    (tmp_path / "b.ivy").write_text("#lang ivy1.7\n")
    (tmp_path / "c.ivy").write_text("#lang ivy1.7\n")
    src = tmp_path / "a.ivy"
    src.write_text("#lang ivy1.7\ninclude b\ninclude c\n")

    class _Resolver:
        def resolve(self, name, from_file):
            return str(tmp_path / f"{name}.ivy")

    assert resolve_include_closure(str(src), _Resolver()).complete is True
    truncated = resolve_include_closure(str(src), _Resolver(), max_files=1)
    assert truncated.complete is False


def test_an_incomplete_closure_is_never_fresh(tmp_path):
    """An entry that cannot name its dependencies cannot claim they are unchanged."""
    from ivy_lsp.mcp.tools.verification_cache import (
        CacheEntry,
        cache_is_fresh,
        content_sha_for,
        get_file_mtime,
    )

    src = tmp_path / "a.ivy"
    src.write_text("#lang ivy1.7\n")
    entry = CacheEntry(
        result={"success": True},
        file_mtime=get_file_mtime(str(src)),
        include_mtimes={},
        content_sha=content_sha_for(str(src)),
    )
    assert cache_is_fresh(entry, str(src))

    entry.closure_complete = False
    assert not cache_is_fresh(entry, str(src)), "an unwatched include served a verdict"


async def test_an_incomplete_closure_is_not_served_across_a_verify(tmp_path):
    """The end-to-end consequence: no cache hit while an include is unwatched."""
    ivy_verify, _ = _register(tmp_path, [], source="#lang ivy1.7\ninclude ghost\n")
    stub = _stub_checks({None: _check_run("this")})
    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(verification, "ivy_entry_importable", return_value=True),
    ):
        await ivy_verify(relative_path="entry.ivy", use_cache=True)
        data = _payload(await ivy_verify(relative_path="entry.ivy", use_cache=True))

    assert stub.await_count == 2, "a stale-risk entry was served from cache"
    assert data["cached"] is False


# ---------------------------------------------------------------------------
# The in-flight slot the closure walk and the detector now run inside
# ---------------------------------------------------------------------------


async def test_a_raise_before_the_run_releases_the_in_flight_slot(tmp_path):
    """A leaked slot costs the next caller the whole 60-second dedup poll."""
    import asyncio

    ivy_verify, _ = _register(tmp_path, ["iso_a"])
    stub = _stub_checks({None: _check_run("this")})
    with (
        patch.object(verification, "shared_ivy_check", stub),
        patch.object(verification, "ivy_entry_importable", return_value=True),
    ):
        with patch.object(
            verification,
            "resolve_include_closure",
            side_effect=OSError("closure walk exploded"),
        ):
            failed = _payload(await ivy_verify(relative_path="entry.ivy"))
        assert failed["success"] is False
        # Five seconds is far under the ~60s a leaked slot would cost and far
        # over what this mocked run needs.
        data = _payload(
            await asyncio.wait_for(ivy_verify(relative_path="entry.ivy"), timeout=5)
        )

    assert data["success"] is True
    assert stub.await_count == 1
