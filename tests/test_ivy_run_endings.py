"""How each way an Ivy child ends reads in the three tools that start one.

``ivy_verify``, ``ivy_compile`` and ``ivy_model_info`` run over an interpreter that
prints a scripted text, so what is read is what a run would hold. The crash text is
the shape Ivy prints on a file that is no UTF-8 text: the traceback of an exception
that Ivy's own code did not raise about the model.
"""

import pytest

from ivy_lsp.mcp import outcome as oc
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.tools import verification
from tests.helpers.leaving_ivy import payload
from tests.helpers.mcp_helpers import CapturingMcp
from tests.helpers.scripted_interpreter import ScriptedInterpreter

pytestmark = pytest.mark.unit

_HEADER = "Traceback (most recent call last):"
_FRAMES = [
    _HEADER,
    '  File "<string>", line 1, in <module>',
    '  File "/ivy/ivy_compiler.py", line 2272, in read_module',
    "    header = f.readline()",
    "             ^^^^^^^^^^^^",
]
_DECODE = "UnicodeDecodeError: 'utf-8' codec can't decode byte 0xff in position 22"
#: The checker's own first line is printed on the other stream, so it comes last.
_CRASH = [*_FRAMES, _DECODE, "starting ivy_check..."]
_TOOLS = ["ivy_verify", "ivy_compile", "ivy_model_info"]

_REJECTED = "model.ivy: line 3: error: unknown type: u"


async def _ended(monkeypatch, tmp_path, tool, *lines, timed_out=False, **arguments):
    """Call *tool* over an Ivy that prints *lines* and does not end well.

    Returns:
        ``(payload, interpreter)``.
    """
    (tmp_path / "model.ivy").write_text("#lang ivy1.7\n")
    interpreter = ScriptedInterpreter(
        *lines,
        ok=False,
        message="Timed out after 120.0s" if timed_out else "Exit code 1",
        timed_out=timed_out,
    )
    monkeypatch.setattr(verification, "ServerInterpreter", lambda: interpreter)
    mcp = CapturingMcp()
    verification.register_verification_tools(mcp, ToolContext(root=str(tmp_path)))
    result = await mcp.tools[tool](relative_path="model.ivy", **arguments)
    return payload(result), interpreter


def _verdict(data):
    return data["outcome"]["status"], data["outcome"]["reason"]


# -- ERROR ivy_crashed: a traceback, and no word of Ivy's on the model -------


@pytest.mark.parametrize("tool", _TOOLS)
async def test_a_traceback_alone_is_a_crash_named_by_its_exception(
    monkeypatch, tmp_path, tool
):
    data, _ = await _ended(monkeypatch, tmp_path, tool, *_CRASH)

    assert _verdict(data) == (oc.ERROR, "ivy_crashed")
    assert data["outcome"]["detail"] == _DECODE
    assert data["outcome"]["evidence"]["evaluated"] == 0
    assert data["outcome"]["partial"] is False


@pytest.mark.parametrize("tool", _TOOLS)
async def test_an_exception_with_no_message_is_still_named(monkeypatch, tmp_path, tool):
    data, _ = await _ended(
        monkeypatch, tmp_path, tool, *_FRAMES, "AssertionError", "starting ivy_check..."
    )

    assert _verdict(data) == (oc.ERROR, "ivy_crashed")
    assert data["outcome"]["detail"] == "AssertionError"


@pytest.mark.parametrize("tool", _TOOLS)
@pytest.mark.parametrize(
    "last", ["AssertionError", "KeyError: 'x'", "mod.make.<locals>.Bad: boom"]
)
async def test_a_chain_of_exceptions_is_named_by_its_last(
    monkeypatch, tmp_path, tool, last
):
    data, _ = await _ended(
        monkeypatch,
        tmp_path,
        tool,
        *_FRAMES,
        _DECODE,
        "",
        "During handling of the above exception, another exception occurred:",
        "",
        *_FRAMES,
        last,
        "starting ivy_check...",
    )

    assert _verdict(data) == (oc.ERROR, "ivy_crashed")
    assert data["outcome"]["detail"] == last


def _behind(margin, lines):
    return [margin + line for line in lines]


#: What Python prints for an exception group, up to the first of its exceptions.
_GROUP = [
    "  + Exception Group Traceback (most recent call last):",
    *_behind("  | ", _FRAMES[1:]),
    "  | ExceptionGroup: two (2 sub-exceptions)",
    "  +-+---------------- 1 ----------------",
    *_behind("    | ", [*_FRAMES, "KeyError: 'x'"]),
    "    +---------------- 2 ----------------",
]


@pytest.mark.parametrize("tool", _TOOLS)
@pytest.mark.parametrize(
    ("printed", "last"),
    [
        ([*_FRAMES, "OK", *_FRAMES[1:], _DECODE], _DECODE),
        (_behind("    ", [*_FRAMES, _DECODE]), _DECODE),
        (_behind("[worker] ", [*_FRAMES, "AssertionError"]), "AssertionError"),
        (
            [
                *_GROUP,
                *_behind("    | ", [*_FRAMES, "ValueError: y"]),
                "    +------------------------------------",
            ],
            "ValueError: y",
        ),
    ],
    ids=["a-word-between-two-frames", "indented", "behind-a-prefix", "a-group"],
)
async def test_a_crash_is_named_by_its_exception_wherever_it_stands(
    monkeypatch, tmp_path, tool, printed, last
):
    data, _ = await _ended(monkeypatch, tmp_path, tool, "", *printed, "")

    assert _verdict(data) == (oc.ERROR, "ivy_crashed")
    assert data["outcome"]["detail"] == last


async def test_a_crash_is_not_kept(monkeypatch, tmp_path):
    (tmp_path / "model.ivy").write_text("#lang ivy1.7\n")
    interpreter = ScriptedInterpreter(*_CRASH, ok=False, message="Exit code 1")
    monkeypatch.setattr(verification, "ServerInterpreter", lambda: interpreter)
    mcp = CapturingMcp()
    verification.register_verification_tools(mcp, ToolContext(root=str(tmp_path)))

    for _ in range(2):
        await mcp.tools["ivy_verify"](relative_path="model.ivy")

    assert len(interpreter.calls) == 2


@pytest.mark.parametrize(
    "arguments", [{}, {"isolate": "c"}], ids=["isolates", "actions"]
)
@pytest.mark.parametrize("frames", [1, 60], ids=["short", "longer-than-the-tail"])
async def test_a_fan_out_whose_probe_crashed_says_so(
    monkeypatch, tmp_path, arguments, frames
):
    deep = [_HEADER, *_FRAMES[1:] * frames, _DECODE]
    data, interpreter = await _ended(
        monkeypatch, tmp_path, "ivy_verify", *deep, fan_out=True, **arguments
    )

    assert _verdict(data) == (oc.ERROR, "ivy_crashed")
    assert data["outcome"]["detail"].endswith(_DECODE)
    assert any("Ivy died in the public-action probe" in w for w in data["warnings"])
    assert len(interpreter.calls) == 1


# -- a word of Ivy's on the model beside the traceback stays FAIL ------------


@pytest.mark.parametrize("tool", _TOOLS)
@pytest.mark.parametrize(
    "said",
    [
        [_REJECTED, *_CRASH],
        [*_FRAMES, "ivy.ivy_utils.IvyError: " + _REJECTED],
        [*_FRAMES, "ivy.logic.SortError: cannot unify t and u"],
        [*_FRAMES, "ivy.logic.sort_of.<locals>.SortError: cannot unify t and u"],
        _behind("    ", [*_FRAMES, "ivy.logic.SortError: cannot unify t and u"]),
        [
            *_GROUP,
            *_behind("    | ", [*_FRAMES, "ivy.logic.SortError: cannot unify t and u"]),
        ],
        [*_FRAMES, "OK", "ivy.logic.SortError: cannot unify t and u"],
    ],
    ids=[
        "a-diagnostic",
        "an-ivy-error",
        "an-ivy-sort-error",
        "a-local-ivy-error",
        "an-indented-ivy-error",
        "an-ivy-error-in-a-group",
        "an-ivy-error-after-a-word",
    ],
)
async def test_a_traceback_beside_ivys_word_on_the_model_is_a_failed_model(
    monkeypatch, tmp_path, tool, said
):
    data, _ = await _ended(monkeypatch, tmp_path, tool, *said)

    assert _verdict(data) == (oc.FAIL, "diagnostic_error")


_LOADING = [*_FRAMES, '  File "/ivy/ivy_compiler.py", line 2315, in ivy_load_file']
_BUILDING = [*_FRAMES, '  File "/ivy/ivy_isolate.py", line 1610, in create_isolate']
_IVY_ERROR = "ivy.ivy_utils.IvyError: " + _REJECTED
_IVY_ERROR_THEN_A_CRASH = [
    _IVY_ERROR,
    "During handling of the above exception, another exception occurred:",
    *_FRAMES,
    "KeyError: 'x'",
]
_A_CRASH_THEN = [
    "KeyError: 'x'",
    "During handling of the above exception, another exception occurred:",
    *_FRAMES,
]
_UNDEFINED = "ivy.ivy_utils.IvyUndefined"
#: A group that the load raised, which only its own frames say.
_LONG_GROUP = [
    _GROUP[0],
    *_behind("  | ", [*_LOADING[1:], *_FRAMES[1:] * 60]),
    *_GROUP[len(_FRAMES) :],
]
_STOPPED = "the public-action probe stopped on Ivy's error"


@pytest.mark.parametrize(
    ("ended", "said"),
    [
        ([_REJECTED, *_LOADING, "KeyError: 'x'"], "model.ivy:3: unknown type: u"),
        ([*_LOADING, _IVY_ERROR], "model.ivy:3: unknown type: u"),
        ([*_LOADING, *_IVY_ERROR_THEN_A_CRASH], "model.ivy:3: unknown type: u"),
        ([*_LOADING, "ivy.logic.SortError: boom"], "ivy.logic.SortError: boom"),
        (
            [*_LOADING, *_A_CRASH_THEN, "ivy.logic.SortError: boom"],
            "ivy.logic.SortError: boom",
        ),
        (
            ["model.ivy: line 2: warning: odd", *_LOADING, _IVY_ERROR],
            "model.ivy:3: unknown type: u",
        ),
        (
            [_REJECTED, *_LOADING, "ivy.logic.SortError: boom"],
            "model.ivy:3: unknown type: u",
        ),
        ([*_LOADING, _UNDEFINED + ": x"], _UNDEFINED + ": x"),
        (
            _behind("  ", [*_LOADING, *_FRAMES[1:] * 60, "ivy.logic.SortError: boom"]),
            "ivy.logic.SortError: boom",
        ),
        (
            [*_LONG_GROUP, *_behind("    | ", [*_FRAMES, "ivy.logic.SortError: boom"])],
            "ivy.logic.SortError: boom",
        ),
    ],
    ids=[
        "a-diagnostic",
        "an-ivy-error",
        "a-chain",
        "an-ivy-sort-error",
        "a-chain-that-ends-in-ivys",
        "after-a-warning",
        "the-first-of-two-of-ivys",
        "a-class-not-named-as-an-error",
        "indented-and-longer-than-the-tail",
        "in-a-group-longer-than-the-tail",
    ],
)
@pytest.mark.parametrize(
    ("arguments", "scope"),
    [({}, "fan-out"), ({"isolate": "c"}, "the public actions of isolate c")],
    ids=["isolates", "actions"],
)
async def test_a_fan_out_whose_probe_stopped_on_ivys_error_is_a_failed_model(
    monkeypatch, tmp_path, arguments, scope, ended, said
):
    """As a plain check of the same file reads, with no check run."""
    data, interpreter = await _ended(
        monkeypatch, tmp_path, "ivy_verify", *ended, fan_out=True, **arguments
    )

    assert _verdict(data) == (oc.FAIL, "diagnostic_error")
    assert data["outcome"]["detail"] == f"{scope}: {_STOPPED}: {said}"
    assert any(error["message"] in said for error in data["diagnostics"])
    assert any("could not load the file" in warning for warning in data["warnings"])
    assert len(interpreter.calls) == 1


async def test_a_fan_out_whose_probe_ended_on_a_class_alone_is_no_verdict(
    monkeypatch, tmp_path
):
    """Nothing says what is wrong with the model, so it is no FAIL either."""
    data, _ = await _ended(
        monkeypatch, tmp_path, "ivy_verify", *_LOADING, _UNDEFINED, fan_out=True
    )

    assert _verdict(data) == (oc.ERROR, "internal_error")


async def test_ivys_error_while_an_isolate_is_built_fails_the_file(
    monkeypatch, tmp_path
):
    """The file did load, so the warning does not say that it could not."""
    data, _ = await _ended(
        monkeypatch, tmp_path, "ivy_verify", *_BUILDING, _IVY_ERROR, fan_out=True
    )

    assert _verdict(data) == (oc.FAIL, "diagnostic_error")
    assert [w for w in data["warnings"] if w.endswith(f"no check ran: {_STOPPED}")]


async def test_an_error_of_no_known_origin_is_not_called_ivys(monkeypatch, tmp_path):
    """Nothing shows that Ivy raised it: no traceback, and no class of Ivy's."""
    data, _ = await _ended(
        monkeypatch, tmp_path, "ivy_verify", "OSError: disk full", fan_out=True
    )

    stopped = "the public-action probe stopped on an error"
    assert _verdict(data) == (oc.FAIL, "diagnostic_error")
    assert data["outcome"]["detail"] == f"fan-out: {stopped}: OSError: disk full"
    assert [w for w in data["warnings"] if w.endswith(f"no check ran: {stopped}")]


async def test_ivys_error_while_an_isolate_is_built_is_no_verdict_on_the_one_asked_for(
    monkeypatch, tmp_path
):
    """The probe builds every isolate, so the error may be another one's."""
    data, _ = await _ended(
        monkeypatch,
        tmp_path,
        "ivy_verify",
        *_BUILDING,
        _IVY_ERROR,
        fan_out=True,
        isolate="c",
    )

    assert _verdict(data) == (oc.ERROR, "internal_error")


@pytest.mark.parametrize("tool", _TOOLS)
async def test_an_ivy_exception_with_no_message_is_no_crash(
    monkeypatch, tmp_path, tool
):
    data, _ = await _ended(
        monkeypatch, tmp_path, tool, *_FRAMES, "ivy.ivy_utils.IvyUndefined"
    )

    # Nothing in the output says what is wrong with the model, so no FAIL either.
    assert _verdict(data) == (oc.INCOMPLETE, "aborted")


@pytest.mark.parametrize("tool", _TOOLS)
async def test_a_run_cut_at_its_limit_is_no_crash(monkeypatch, tmp_path, tool):
    data, _ = await _ended(monkeypatch, tmp_path, tool, *_CRASH, timed_out=True)

    assert _verdict(data) == (oc.INCOMPLETE, "timeout")
    assert data["outcome"]["partial"] is True


@pytest.mark.parametrize(
    "ended",
    [
        {"check_results": {"isolate_summary": [{"name": "c", "passed": 2}]}},
        {"timed_out": True},
        {"success": True},
    ],
    ids=["a-check-ran", "cut-at-its-limit", "ended-well"],
)
def test_a_traceback_is_no_crash_in_a_run_that(ended):
    crash = {"success": False, "raw_output": "\n".join(_CRASH)}

    assert oc.ivy_crashed(crash) is True
    assert oc.ivy_crashed({**crash, **ended}) is False


# -- ERROR invalid_argument: a name Ivy itself refuses -----------------------


@pytest.mark.parametrize("tool", _TOOLS)
async def test_an_isolate_ivy_does_not_find_is_the_callers_mistake(
    monkeypatch, tmp_path, tool
):
    data, _ = await _ended(
        monkeypatch,
        tmp_path,
        tool,
        "error: undefined isolate: nosuch",
        isolate="nosuch",
    )

    assert _verdict(data) == (oc.ERROR, "invalid_argument")
    assert "'isolate' 'nosuch'" in data["outcome"]["detail"]


@pytest.mark.parametrize("tool", _TOOLS)
async def test_another_isolates_name_is_not_the_one_asked_for(
    monkeypatch, tmp_path, tool
):
    data, _ = await _ended(
        monkeypatch,
        tmp_path,
        tool,
        "error: undefined isolate: nosuch2",
        isolate="nosuch",
    )

    assert _verdict(data) == (oc.INCOMPLETE, "aborted")


@pytest.mark.parametrize("tool", _TOOLS)
async def test_a_diagnostic_on_another_isolate_is_the_models(
    monkeypatch, tmp_path, tool
):
    data, _ = await _ended(
        monkeypatch,
        tmp_path,
        tool,
        "model.ivy: line 3: error: undefined isolate: nosuch2",
        isolate="nosuch",
    )

    assert _verdict(data) == (oc.FAIL, "diagnostic_error")


async def test_a_target_ivyc_does_not_take_is_the_callers_mistake(
    monkeypatch, tmp_path
):
    data, _ = await _ended(
        monkeypatch,
        tmp_path,
        "ivy_compile",
        "error: bad parameter value: target=nope",
        target="nope",
    )

    assert _verdict(data) == (oc.ERROR, "invalid_argument")
    detail = data["outcome"]["detail"]
    assert "'target' 'nope'" in detail and "impl, gen, repl, test or class" in detail


# -- ivy_model_info's other endings ------------------------------------------


async def test_a_model_the_show_rejects_names_its_file(monkeypatch, tmp_path):
    data, _ = await _ended(monkeypatch, tmp_path, "ivy_model_info", _REJECTED)

    assert _verdict(data) == (oc.FAIL, "diagnostic_error")
    assert data["outcome"]["detail"] == "model.ivy:3: unknown type: u"
    evidence = data["outcome"]["evidence"]
    assert (evidence["kind"], evidence["subjects"]) == ("diagnostics", ["model.ivy"])
    assert evidence["evaluated"] == evidence["refuted"] == 1


async def test_a_rejection_that_names_no_file_names_the_one_shown(
    monkeypatch, tmp_path
):
    error = "ivy.logic.SortError: cannot unify t and u"
    data, _ = await _ended(monkeypatch, tmp_path, "ivy_model_info", *_FRAMES, error)

    assert data["outcome"]["detail"] == f"model.ivy: {error}"
    assert data["outcome"]["evidence"]["subjects"] == ["model.ivy"]


async def test_a_show_cut_at_its_limit_keeps_the_flag(monkeypatch, tmp_path):
    data, _ = await _ended(
        monkeypatch, tmp_path, "ivy_model_info", "type t", timed_out=True
    )

    assert data["timed_out"] is True
    assert "Timed out after 120.0s" in data["outcome"]["detail"]


async def test_a_show_that_died_saying_nothing_reads_incomplete_aborted(
    monkeypatch, tmp_path
):
    data, _ = await _ended(monkeypatch, tmp_path, "ivy_model_info")

    assert _verdict(data) == (oc.INCOMPLETE, "aborted")
    assert "model.ivy" in data["outcome"]["detail"]
    assert "Exit code 1" in data["outcome"]["detail"]
    assert data["outcome"]["partial"] is True


async def test_a_clean_show_reads_pass_and_carries_no_time_limit_flag(
    monkeypatch, tmp_path
):
    (tmp_path / "model.ivy").write_text("#lang ivy1.7\n")
    monkeypatch.setattr(
        verification, "ServerInterpreter", lambda: ScriptedInterpreter("type t")
    )
    mcp = CapturingMcp()
    verification.register_verification_tools(mcp, ToolContext(root=str(tmp_path)))

    data = payload(await mcp.tools["ivy_model_info"](relative_path="model.ivy"))

    assert _verdict(data) == (oc.PASS, None)
    assert "timed_out" not in data
