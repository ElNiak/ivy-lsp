"""Ivy runs and readiness, through the runner's interface.

Every run here starts on a scripted interpreter that records its command line
and replies with scripted output; no Ivy needs to be installed. Only the
production interpreter's own tests start a real process.
"""

from __future__ import annotations

import os
import sys

import pytest

from ivy_lsp.core.environment import detect_z3_dir, ivy_entry_importable
from ivy_lsp.core.ivy_run import (
    IvyRunner,
    RunWorkspace,
    ServerInterpreter,
    document_diagnostics,
    readiness,
)
from tests.helpers.scripted_interpreter import ScriptedInterpreter

_PRELUDE = {
    "ivy_check": "import sys; from ivy.ivy_check import main; sys.exit(main())",
    "ivyc": "import sys; from ivy.ivy_to_cpp import ivyc; sys.exit(ivyc())",
    "ivy_show": "import sys; from ivy.ivy_show import main; sys.exit(main())",
}

_FAILED_CHECK = [
    "Isolate this:",
    "",
    "    The following program assertions are treated as guarantees:",
    "        in action foo when called from bar:",
    "            model.ivy: line 5: guarantee ... FAIL",
    "            model.ivy: line 6: guarantee ... PASS",
    "",
    "error: failed checks: 1",
]


def _runner(
    interpreter: ScriptedInterpreter,
    *,
    staging_dir: str | None = None,
) -> IvyRunner:
    return IvyRunner(interpreter, lambda: RunWorkspace(None, staging_dir))


def _model(tmp_path, name: str = "model.ivy") -> str:
    path = tmp_path / name
    path.write_text("#lang ivy1.7\n")
    return str(path)


# -- the command line each run starts -------------------------------------------


async def test_check_starts_the_checker_in_the_files_directory(tmp_path):
    interpreter = ScriptedInterpreter()
    model = _model(tmp_path)

    await _runner(interpreter).check(
        model, isolate="iso", action="send", seed=7, coi=False
    )

    (call,) = interpreter.calls
    assert call.argv == [
        "/scripted/bin/python",
        "-c",
        _PRELUDE["ivy_check"],
        "coi=false",
        "isolate=iso",
        "action=send",
        "seed=7",
        "model.ivy",
    ]
    assert call.cwd == str(tmp_path)
    assert (call.env, call.timeout, call.slot, call.name) == (
        None,
        120.0,
        True,
        "ivy_check",
    )


@pytest.mark.parametrize("seed", [0, None])
async def test_check_adds_no_argument_it_was_not_given(tmp_path, seed):
    interpreter = ScriptedInterpreter()

    await _runner(interpreter).check(_model(tmp_path), seed=seed)

    assert interpreter.calls[0].argv[3:] == ["model.ivy"]


async def test_compile_starts_the_compiler_with_its_target(tmp_path):
    interpreter = ScriptedInterpreter()
    z3_dir = detect_z3_dir()

    result = await _runner(interpreter).compile(
        _model(tmp_path), target="repl", isolate="iso", timeout=9.0
    )

    (call,) = interpreter.calls
    assert call.argv == [
        "/scripted/bin/python",
        "-c",
        _PRELUDE["ivyc"],
        "target=repl",
        "isolate=iso",
        "model.ivy",
    ]
    assert (call.timeout, call.slot, call.name) == (9.0, True, "ivyc")
    assert call.env == (None if not z3_dir else {**os.environ, "Z3DIR": z3_dir})
    # It ran in a compile folder, so nothing was written beside the model.
    assert call.cwd != str(tmp_path)
    assert not (tmp_path / "build").exists()
    assert result["target"] == "repl"


async def test_show_starts_the_model_display_without_a_slot(tmp_path):
    interpreter = ScriptedInterpreter()

    await _runner(interpreter).show(_model(tmp_path), isolate="iso", coi=False)

    (call,) = interpreter.calls
    assert call.argv[2:] == [
        _PRELUDE["ivy_show"],
        "coi=false",
        "isolate=iso",
        "model.ivy",
    ]
    assert (call.timeout, call.slot, call.name) == (30.0, False, "ivy_show")


async def test_a_run_opens_the_file_through_the_staging_root_read_at_its_start(
    tmp_path,
):
    first, second = tmp_path / "first", tmp_path / "second"
    for root in (first, second):
        root.mkdir()
        (root / "model.ivy").write_text("#lang ivy1.7\n")
    roots = iter([str(first), str(second)])
    interpreter = ScriptedInterpreter()
    runner = IvyRunner(interpreter, lambda: RunWorkspace(None, next(roots)))

    await runner.check(_model(tmp_path))
    await runner.show(_model(tmp_path))

    assert [call.cwd for call in interpreter.calls] == [str(first), str(second)]


# -- what a run returns ----------------------------------------------------------


async def test_each_diagnostic_keeps_the_file_ivy_named(tmp_path):
    interpreter = ScriptedInterpreter(
        "other.ivy:3: error: boom", "model.ivy:8: warning: hmm", ok=False
    )

    result = await _runner(interpreter).check(_model(tmp_path))

    assert [(d["file"], d["line"]) for d in result["diagnostics"]] == [
        ("other.ivy", 3),
        ("model.ivy", 8),
    ]
    assert result["diagnostic_count"] == 2
    assert result["success"] is False
    assert (result["timed_out"], result["cannot_run"]) == (False, False)


async def test_a_failed_check_is_no_success_even_on_a_clean_exit(tmp_path):
    result = await _runner(ScriptedInterpreter(*_FAILED_CHECK)).check(_model(tmp_path))

    assert result["success"] is False
    assert (result["check_results"]["passed"], result["check_results"]["failed"]) == (
        1,
        1,
    )
    assert "1/2 checks failed" in result["error_summary"]
    assert result["raw_output"] == "\n".join(_FAILED_CHECK).strip()


async def test_a_clean_run_succeeds(tmp_path):
    result = await _runner(ScriptedInterpreter("OK", duration=1.234)).show(
        _model(tmp_path)
    )

    assert result["success"] is True
    assert result["duration_seconds"] == 1.23
    assert (result["check_results"], result["target"]) == (None, None)


async def test_a_timed_out_check_says_so_and_keeps_its_partial_summary(tmp_path):
    interpreter = ScriptedInterpreter(
        *_FAILED_CHECK, ok=False, message="Timed out after 120.0s", timed_out=True
    )

    result = await _runner(interpreter).check(_model(tmp_path))

    assert result["timed_out"] is True
    assert result["error_summary"].startswith("Timed out after 120.0s. ")
    assert "1/2 checks failed" in result["error_summary"]


# -- readiness ------------------------------------------------------------------


@pytest.mark.parametrize(
    "run, module",
    [("check", "ivy_check"), ("compile", "ivy_to_cpp"), ("show", "ivy_show")],
)
async def test_a_run_that_is_not_ready_starts_nothing(tmp_path, run, module):
    interpreter = ScriptedInterpreter(missing={module})
    runner = _runner(interpreter)

    result = await getattr(runner, run)(_model(tmp_path))

    assert interpreter.calls == []
    assert result["cannot_run"] is True
    assert result["success"] is False
    assert result["error_summary"] == runner.readiness()["refusal"]
    assert f"ivy.{module}" in result["error_summary"]


def test_readiness_names_every_module_that_does_not_import():
    interpreter = ScriptedInterpreter(missing={"ivy_check", "ivy_show"})

    answer = _runner(interpreter).readiness()

    assert answer["ready"] == {"check": False, "compile": True, "show": False}
    assert answer["interpreter"] == "/scripted/bin/python"
    assert answer["refusal"] == (
        "Ivy cannot run here: ivy.ivy_check, ivy.ivy_show are not importable by "
        "this server's interpreter (/scripted/bin/python), and every Ivy run "
        "starts in that interpreter, so Ivy must be installed into it."
    )


def test_readiness_is_read_at_each_call():
    interpreter = ScriptedInterpreter()
    runner = _runner(interpreter)
    assert runner.readiness()["refusal"] is None

    interpreter.missing = {"ivy_to_cpp"}

    answer = runner.readiness()
    assert answer["ready"]["compile"] is False
    assert answer["refusal"].startswith(
        "Ivy cannot run here: ivy.ivy_to_cpp is not importable"
    )


def test_the_servers_readiness_is_its_own_interpreters():
    answer = readiness()

    assert answer["interpreter"] == sys.executable
    assert answer["ready"] == {
        "check": ivy_entry_importable("ivy_check"),
        "compile": ivy_entry_importable("ivy_to_cpp"),
        "show": ivy_entry_importable("ivy_show"),
    }


# -- the diagnostics that belong to a document ------------------------------------


def test_a_document_keeps_its_own_and_the_fileless_diagnostics():
    result = {
        "diagnostics": [
            {"file": "model.ivy", "line": 1},
            {"file": "/abs/path/model.ivy", "line": 2},
            {"file": "/tmp/ivy-lsp-stage-x/layer_p/model.ivy", "line": 3},
            {"file": "", "line": 4},
            {"file": "other.ivy", "line": 5},
            {"file": "/abs/path/other.ivy", "line": 6},
        ]
    }

    kept = document_diagnostics(result, "/work/proto/model.ivy")

    assert [d["line"] for d in kept] == [1, 2, 3, 4]


# -- the production interpreter ---------------------------------------------------


def test_the_server_interpreter_reads_importability_from_the_environment():
    interpreter = ServerInterpreter()

    assert interpreter.executable == sys.executable
    assert interpreter.importable("ivy_check") is ivy_entry_importable("ivy_check")


async def test_the_server_interpreter_reports_a_clean_run(tmp_path):
    run = await ServerInterpreter().run(
        [sys.executable, "-c", "print('hello')"],
        cwd=str(tmp_path),
        env=None,
        timeout=30.0,
        slot=False,
        name="hello",
    )

    assert (run.ok, run.output_lines, run.timed_out) == (True, ["hello"], False)


async def test_the_server_interpreter_reports_a_kill_at_the_timeout(tmp_path):
    run = await ServerInterpreter().run(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        cwd=str(tmp_path),
        env=None,
        timeout=0.5,
        slot=False,
        name="sleeper",
    )

    assert (run.ok, run.timed_out) == (False, True)
    assert run.message.startswith("Timed out after 0.5s")
