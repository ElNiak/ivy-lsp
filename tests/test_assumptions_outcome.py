"""``ivy_assumptions`` attaches its own outcome for every reading.

An audit reads FAIL ``diagnostic_error`` when an axiom makes the generated
tester unsolvable and PASS otherwise, its evidence the audited file; list mode
reads PASS. With no module snapshot, a compile that reported errors reads FAIL
with those errors as evidence, a compile that stalled, timed out, crashed or
was withdrawn reads INCOMPLETE, and every other refusal keeps its untyped
reply. The suite runs with ``IVY_LSP_RAW_JSON=1``, so no floor outcome is
added: what each test reads is what the handler attached.
"""

from __future__ import annotations

import pytest

from ivy_lsp.core.compilation.ir import (
    CompiledModuleIR,
    LabeledFormulaIR,
    SortIR,
    SymbolIR,
)
from ivy_lsp.mcp import outcome as oc
from tests.helpers.assumptions_tool import (
    IRREFLEXIVITY,
    TOTALITY,
    TRANSITIVITY,
    OneResultManager,
    RecordingManager,
    assumptions,
    state_and_context,
)

pytestmark = pytest.mark.unit

_UNSOLVABLE = "1 of 3 axiom(s) make the generated tester unsolvable: "


def _bgp_ir(
    *, uninterpreted: bool, axioms: bool = True, labelled: bool = True
) -> CompiledModuleIR:
    """BGP's historical order axioms over ``bgp_id``, as a compile delivers them.

    A real compile labels each axiom; ``labelled=False`` builds them bare.
    """
    labels = ("irreflexive", "total", "transitive") if labelled else ("", "", "")
    formulas = (IRREFLEXIVITY, TOTALITY, TRANSITIVITY)
    labelled_axioms = (
        tuple(
            LabeledFormulaIR(label=label, formula_str=formula)
            for label, formula in zip(labels, formulas)
        )
        if axioms
        else ()
    )
    return CompiledModuleIR(
        success=True,
        sorts={"bgp_id": SortIR(name="bgp_id", is_uninterpreted=uninterpreted)},
        symbols={
            "bgp_id_lt": SymbolIR(
                name="bgp_id_lt",
                is_relation=True,
                domain_sorts=("bgp_id", "bgp_id"),
            )
        },
        labeled_axioms=labelled_axioms,
    )


async def _call(tmp_path, ir: CompiledModuleIR, mode: str) -> dict:
    """Call the tool on ``a.ivy`` with a manager that delivers *ir*."""
    (tmp_path / "a.ivy").write_text("#lang ivy1.7\ntype t\n")
    _, ctx = state_and_context(tmp_path)
    ctx.compiler_manager = OneResultManager(ir)
    return await assumptions(ctx, relative_path="a.ivy", mode=mode)


def _file_evidence(payload: dict, *, discharged: int, refuted: int) -> None:
    """The outcome's evidence is the one audited file."""
    ev = payload["outcome"]["evidence"]
    assert ev["kind"] == "files"
    assert ev["evaluated"] == 1
    assert ev["discharged"] == discharged
    assert ev["refuted"] == refuted
    assert ev["subjects"] == ["a.ivy"]


# -- a snapshot: the audit and the list --------------------------------------


@pytest.mark.parametrize(
    "labelled, printed",
    [(True, "[total] " + TOTALITY), (False, TOTALITY)],
    ids=["labelled", "unlabelled"],
)
async def test_an_untrusted_audit_reads_fail_on_the_file(tmp_path, labelled, printed):
    ir = _bgp_ir(uninterpreted=True, labelled=labelled)

    payload = await _call(tmp_path, ir, "audit")

    assert "outcome" in payload, payload
    out = payload["outcome"]
    oc.validate(out)
    assert out["tool"] == "ivy_assumptions"
    assert out["status"] == oc.FAIL
    assert out["reason"] == "diagnostic_error"
    assert out["partial"] is False
    _file_evidence(payload, discharged=0, refuted=1)
    # The axiom at fault, as the snapshot prints it (its "[label] " first when
    # it has one), and not the two harmless ones beside it.
    assert out["detail"] == _UNSOLVABLE + printed
    assert payload["trusted"] is False
    assert "success" not in payload


async def test_a_trusted_audit_reads_pass_on_the_file(tmp_path):
    payload = await _call(tmp_path, _bgp_ir(uninterpreted=False), "audit")

    assert "outcome" in payload, payload
    out = payload["outcome"]
    oc.validate(out)
    assert out["status"] == oc.PASS
    assert out["reason"] is None
    _file_evidence(payload, discharged=1, refuted=0)
    assert out["detail"] == payload["summary"]
    assert payload["trusted"] is True
    assert "success" not in payload


async def test_an_audit_of_no_axioms_reads_pass_on_the_file(tmp_path):
    payload = await _call(tmp_path, _bgp_ir(uninterpreted=True, axioms=False), "audit")

    assert "outcome" in payload, payload
    out = payload["outcome"]
    oc.validate(out)
    assert out["status"] == oc.PASS
    assert out["reason"] is None
    _file_evidence(payload, discharged=1, refuted=0)
    assert out["detail"] == payload["summary"]
    assert payload["axiom_count"] == 0
    assert "success" not in payload


async def test_list_mode_reads_pass_on_the_file(tmp_path):
    # Untrusted axioms: list mode renders no verdict, so it still reads PASS.
    payload = await _call(tmp_path, _bgp_ir(uninterpreted=True), "list")

    assert "outcome" in payload, payload
    out = payload["outcome"]
    oc.validate(out)
    assert out["status"] == oc.PASS
    assert out["reason"] is None
    _file_evidence(payload, discharged=1, refuted=0)
    assert "trusted" not in payload
    assert "success" not in payload


# -- no snapshot: why the compile gave none ----------------------------------


@pytest.mark.parametrize("mode", ["list", "audit"])
async def test_a_compile_that_reported_errors_reads_fail_on_its_errors(tmp_path, mode):
    errors = ["a.ivy(2): error: boom", "a.ivy(3): error: bang"]
    failed = CompiledModuleIR.empty("a.ivy", errors=errors, cause="compile_error")
    (tmp_path / "a.ivy").write_text("#lang ivy1.7\ntype t\n")
    _, ctx = state_and_context(tmp_path)
    ctx.compiler_manager = OneResultManager(failed)

    payload = await assumptions(ctx, relative_path="a.ivy", mode=mode)

    assert "outcome" in payload, payload
    out = payload["outcome"]
    oc.validate(out)
    assert out["status"] == oc.FAIL
    assert out["reason"] == "diagnostic_error"
    assert out["partial"] is False
    ev = out["evidence"]
    assert ev["kind"] == "diagnostics"
    assert ev["evaluated"] == 2
    assert ev["refuted"] == 2
    assert ev["discharged"] == 0
    # The adapter names each error's file by the full path it compiled.
    assert ev["subjects"] == [ctx.validate_path("a.ivy")]
    assert out["detail"] == payload["message"]
    assert payload["success"] is False
    assert "the file must compile" in payload["message"]
    assert errors[0] in payload["message"]


@pytest.mark.parametrize("mode", ["list", "audit"])
async def test_a_compile_error_that_lists_no_error_reads_incomplete_aborted(
    tmp_path, mode
):
    failed = CompiledModuleIR.empty("a.ivy", errors=[], cause="compile_error")

    payload = await _call(tmp_path, failed, mode)

    assert "outcome" in payload, payload
    out = payload["outcome"]
    oc.validate(out)
    assert out["status"] == oc.INCOMPLETE
    assert out["reason"] == "aborted"
    assert out["partial"] is True
    assert out["detail"] == payload["message"]
    assert payload["success"] is False
    assert "No compiler error reported." in payload["message"]


_STOPPED = [
    (["Compilation queue stalled"], {"cause": "queue_timeout"}, "queue_timeout"),
    (["Compilation timed out"], {"cause": "timed_out"}, "timeout"),
    (["EOF on the pipe"], {"cause": "crashed"}, "aborted"),
    (["Compilation superseded"], {"marker": "superseded"}, "cancelled"),
    (["Compilation cancelled"], {"marker": "cancelled"}, "cancelled"),
]


@pytest.mark.parametrize("mode", ["list", "audit"])
@pytest.mark.parametrize(
    "errors, fields, reason",
    _STOPPED,
    ids=["queue_timeout", "timed_out", "crashed", "superseded", "withdrawn"],
)
async def test_a_compile_that_did_not_finish_reads_incomplete(
    tmp_path, errors, fields, reason, mode
):
    stopped = CompiledModuleIR.empty("a.ivy", errors=errors, **fields)

    payload = await _call(tmp_path, stopped, mode)

    assert "outcome" in payload, payload
    out = payload["outcome"]
    oc.validate(out)
    assert out["status"] == oc.INCOMPLETE
    assert out["reason"] == reason
    assert out["partial"] is oc.is_partial(reason)
    assert out["detail"] == payload["message"]
    assert payload["success"] is False
    assert "nothing was audited" in payload["message"]
    assert errors[0] in payload["message"]


# -- the refusals that keep today's untyped reply ----------------------------


@pytest.mark.parametrize(
    "fields",
    [{}, {"cause": "stale"}],
    ids=["no-cause", "stale"],
)
async def test_a_compile_with_no_known_cause_keeps_its_untyped_reply(tmp_path, fields):
    unknown = CompiledModuleIR.empty("a.ivy", errors=["Compilation failed"], **fields)

    payload = await _call(tmp_path, unknown, "audit")

    assert payload["success"] is False
    assert "outcome" not in payload, payload
    assert "usable result" in payload["message"]


async def test_no_compile_manager_keeps_its_untyped_reply(tmp_path):
    (tmp_path / "a.ivy").write_text("#lang ivy1.7\ntype t\n")
    _, ctx = state_and_context(tmp_path)
    ctx.compiler_manager = None
    ctx.sidecar_compile_manager = None

    payload = await assumptions(ctx, relative_path="a.ivy")

    assert payload["success"] is False
    assert "outcome" not in payload, payload
    assert "no compile manager" in payload["message"]


async def test_an_unreadable_file_keeps_its_untyped_reply(tmp_path):
    top = tmp_path / "a.ivy"
    top.write_text("#lang ivy1.7\ntype t\n")
    top.chmod(0)
    try:
        _, ctx = state_and_context(tmp_path)
        ctx.compiler_manager = RecordingManager()

        payload = await assumptions(ctx, relative_path="a.ivy")
    finally:
        top.chmod(0o644)

    assert payload["success"] is False
    assert "outcome" not in payload, payload
    assert payload["message"].startswith("Could not read ")


async def test_a_missing_file_is_named_as_one(tmp_path):
    _, ctx = state_and_context(tmp_path)
    ctx.compiler_manager = RecordingManager()

    payload = await assumptions(ctx, relative_path="absent.ivy")

    assert payload["success"] is False
    assert payload["outcome"]["reason"] == "file_not_found"
    assert payload["outcome"]["detail"] == "File not found: absent.ivy"


# -- the description names what the tool reads -------------------------------


async def test_the_description_names_each_reading(tmp_path):
    from ivy_lsp.mcp.server import create_mcp_app

    _, ctx = state_and_context(tmp_path)
    tools = {t.name: t for t in await create_mcp_app(ctx).list_tools()}
    text = tools["ivy_assumptions"].description

    for word in (
        "PASS",
        "FAIL `diagnostic_error`",
        "INCOMPLETE",
        "`queue_timeout`",
        "`timeout`",
        "`aborted`",
        "`cancelled`",
        "ERROR",
        "outcome",
    ):
        assert word in text, word
