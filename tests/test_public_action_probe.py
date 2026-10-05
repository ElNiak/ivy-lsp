"""The public-action probe: Engine Landing 22, Slice A (67 R1, R3).

``probe_public_actions`` loads a file once under the canonical Ivy and runs
``ivy_check``'s own per-isolate loop (``with im.module.copy():
create_isolate(I)``) with no solver call, returning each isolate's public
actions (``ext:`` stripped) or why ``ivy_check`` would never check an action
there. Slice B consumes its return shape, so the shape is pinned here:

  * the command: the child module under ``sys.executable -c``, never ``-m``,
    staged exactly as ``run_ivy_check`` stages;
  * the four closed statuses -- ``ok``, ``timeout``, ``load_failed``,
    ``unparseable`` -- each carrying every key;
  * the closed skip vocabulary;
  * the probe against real Ivy on small fixtures;
  * the child module imports no Ivy at module level, and holds no silent
    broad handler (map #9's 16 ruling 1).
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from _silent_handlers import find_silent_broad_handlers

from ivy_lsp.core import public_action_probe
from ivy_lsp.core.public_action_probe import RESULT_MARKER, SKIP_REASONS
from ivy_lsp.core.verification import PROBE_STATUSES, probe_public_actions
from ivy_lsp.infra.utils.async_subprocess import SubprocessResult

pytestmark = pytest.mark.unit

_SHAPE_KEYS = {
    "status",
    "isolates",
    "message",
    "diagnostics",
    "duration_seconds",
    "raw_output_tail",
}
_PRELUDE = (
    "import sys; from ivy_lsp.core.public_action_probe import main; " "sys.exit(main())"
)


def _marker(payload: dict) -> str:
    return RESULT_MARKER + json.dumps(payload)


def _entry(actions=(), skipped=None, skip_detail=None, error=None) -> dict:
    """One isolate's entry, in the closed four-key shape."""
    return {
        "actions": list(actions),
        "skipped": skipped,
        "skip_detail": skip_detail,
        "error": error,
    }


def _skip(code: str, method: str | None = None) -> dict:
    return _entry(skipped=code, skip_detail=SKIP_REASONS[code].format(method=method))


async def _probe(result: SubprocessResult, **kwargs):
    """Run the probe on a mocked subprocess; return (response, the mock)."""
    with patch(
        "ivy_lsp.core.verification.run_ivy_subprocess", new_callable=AsyncMock
    ) as mock_run:
        mock_run.return_value = result
        response = await probe_public_actions(
            kwargs.pop("filepath", "/tmp/model.ivy"), **kwargs
        )
    return response, mock_run


def _ok_result(*lines: str, duration: float = 1.234) -> SubprocessResult:
    return SubprocessResult(
        success=True,
        message="OK",
        output_lines=list(lines),
        duration=duration,
        returncode=0,
    )


# -- the vocabulary -----------------------------------------------------------


def test_status_vocabulary_is_closed():
    assert PROBE_STATUSES == frozenset({"ok", "timeout", "load_failed", "unparseable"})


def test_skip_vocabulary_is_closed_and_quotable():
    """67 R1/R3's three reasons plus the controller's Ruling 6 (``method``).

    Each carries a phrase B can quote; ``method``'s names the method.
    """
    assert set(SKIP_REASONS) == {"extract", "trusted", "isolate_proof", "method"}
    for phrase in SKIP_REASONS.values():
        assert isinstance(phrase, str) and phrase.strip()
    assert (
        SKIP_REASONS["method"].format(method="mc")
        == "it is checked by method mc, which ignores action="
    )


# -- the command --------------------------------------------------------------


async def test_probe_runs_the_child_module_under_sys_executable():
    response, mock_run = await _probe(
        _ok_result(_marker({"status": "ok", "isolates": {}})), timeout=42.0
    )
    cmd = mock_run.call_args[0][0]
    assert cmd == [sys.executable, "-c", _PRELUDE, "model.ivy"]
    assert "-m" not in cmd
    assert mock_run.call_args.kwargs["cwd"] == "/tmp"
    assert mock_run.call_args.kwargs["timeout"] == 42.0
    assert mock_run.call_args.kwargs["name"] == "public_action_probe"
    assert response["status"] == "ok"


async def test_probe_stages_like_run_ivy_check(tmp_path):
    """The staged copy's directory is the cwd and its basename the argument."""
    staging = tmp_path / "staging"
    staging.mkdir()
    src = tmp_path / "model.ivy"
    src.write_text("#lang ivy1.7\n")
    (staging / "model.ivy").symlink_to(src)

    _, mock_run = await _probe(
        _ok_result(_marker({"status": "ok", "isolates": {}})),
        filepath=str(src),
        staging_dir=str(staging),
    )
    assert mock_run.call_args[0][0][-1] == "model.ivy"
    assert mock_run.call_args.kwargs["cwd"] == str(staging)


# -- the typed shapes ---------------------------------------------------------


async def test_ok_reads_the_last_marker_line_and_keeps_it_out_of_the_tail():
    stale = _marker({"status": "ok", "isolates": {"old": _entry()}})
    isolates = {"this": _entry(["a", "b"]), "x": _skip("extract")}
    fresh = _marker({"status": "ok", "isolates": isolates})
    response, _ = await _probe(_ok_result("starting ivy_check...", stale, fresh))

    assert set(response) == _SHAPE_KEYS
    assert response["status"] == "ok"
    assert response["isolates"] == isolates
    assert response["message"] is None
    assert response["diagnostics"] == []
    assert response["duration_seconds"] == 1.23
    assert response["raw_output_tail"] == "starting ivy_check..."


async def test_ok_keeps_an_isolate_error_beside_the_other_isolates():
    """Ruling 7: one isolate's ``create_isolate`` error is that isolate's alone."""
    isolates = {
        "a": _entry(error="m.ivy: line 18: error: Call out to b.poke may have ..."),
        "c": _entry(["c.hit"]),
        "this": _entry(["a.go", "c.hit"]),
    }
    response, _ = await _probe(
        _ok_result(_marker({"status": "ok", "isolates": isolates}))
    )
    assert response["status"] == "ok"
    assert response["isolates"] == isolates
    assert response["message"] is None


async def test_timeout_is_typed_and_carries_the_partial_output():
    result = SubprocessResult(
        success=False,
        message="Timed out after 5.0s",
        output_lines=["starting ivy_check...", "loading"],
        duration=5.01,
    )
    response, _ = await _probe(result, timeout=5.0)

    assert set(response) == _SHAPE_KEYS
    assert response["status"] == "timeout"
    assert response["isolates"] == {}
    assert "Timed out after 5.0s" in response["message"]
    assert response["duration_seconds"] == 5.01
    assert response["raw_output_tail"] == "starting ivy_check...\nloading"


async def test_timeout_wins_over_a_marker_printed_before_the_kill():
    """The documented rule: a run that hit ``timeout`` is a timeout."""
    result = SubprocessResult(
        success=False,
        message="Timed out after 5.0s",
        output_lines=[_marker({"status": "ok", "isolates": {}})],
        duration=5.0,
    )
    response, _ = await _probe(result, timeout=5.0)
    assert response["status"] == "timeout"
    assert response["isolates"] == {}


async def test_load_failure_carries_the_message_and_one_clean_diagnostic():
    """The marker line's JSON is never parsed as a diagnostic itself."""
    ivy_error = "bad.ivy: line 5: error: unknown symbol: nosuch"
    result = SubprocessResult(
        success=False,
        message="Exit code 1",
        output_lines=[
            "starting ivy_check...",
            ivy_error,
            _marker({"status": "load_failed", "message": ivy_error}),
        ],
        duration=0.5,
        returncode=1,
    )
    response, _ = await _probe(result)

    assert set(response) == _SHAPE_KEYS
    assert response["status"] == "load_failed"
    assert response["isolates"] == {}
    assert ivy_error in response["message"]
    assert [(d["file"], d["line"], d["message"]) for d in response["diagnostics"]] == [
        ("bad.ivy", 5, "unknown symbol: nosuch")
    ]
    assert RESULT_MARKER not in response["raw_output_tail"]


async def test_no_marker_line_is_unparseable_never_an_empty_success():
    result = SubprocessResult(
        success=False,
        message="Exit code 1",
        output_lines=[
            "starting ivy_check...",
            "Traceback (most recent call last):",
            "KeyError: 'x'",
        ],
        duration=0.7,
        returncode=1,
    )
    response, _ = await _probe(result)

    assert set(response) == _SHAPE_KEYS
    assert response["status"] == "unparseable"
    assert response["isolates"] == {}
    assert "no result line" in response["message"]
    assert "Exit code 1" in response["message"]
    assert [d["message"] for d in response["diagnostics"]] == ["KeyError: 'x'"]
    assert response["raw_output_tail"].endswith("KeyError: 'x'")


async def test_a_clean_exit_with_no_marker_is_still_unparseable():
    response, _ = await _probe(_ok_result("starting ivy_check...", "OK"))
    assert response["status"] == "unparseable"
    assert response["isolates"] == {}


@pytest.mark.parametrize(
    "line",
    [
        RESULT_MARKER + "{not json",
        RESULT_MARKER + "[]",
        _marker({"status": "done", "isolates": {}}),
        _marker({"status": "ok"}),
        _marker({"status": "ok", "isolates": {"this": ["a"]}}),
        _marker(
            {"status": "ok", "isolates": {"this": {"actions": [], "skipped": None}}}
        ),
        _marker({"status": "ok", "isolates": {"this": {**_entry(), "extra": 1}}}),
        _marker({"status": "ok", "isolates": {"this": {**_entry(), "actions": "a"}}}),
        _marker({"status": "ok", "isolates": {"this": _entry([1])}}),
        _marker(
            {
                "status": "ok",
                "isolates": {"this": _entry(skipped="unknown", skip_detail="x")},
            }
        ),
        _marker(
            {"status": "ok", "isolates": {"this": _entry(skipped=[], skip_detail="x")}}
        ),
        _marker({"status": "ok", "isolates": {"this": _entry(skipped="extract")}}),
        _marker({"status": "ok", "isolates": {"this": _entry(skip_detail="x")}}),
        _marker(
            {
                "status": "ok",
                "isolates": {"this": {**_skip("extract"), "actions": ["a"]}},
            }
        ),
        _marker({"status": "ok", "isolates": {"this": _entry(error=1)}}),
        _marker({"status": "ok", "isolates": {"this": _entry(["a"], error="e")}}),
        _marker(
            {"status": "ok", "isolates": {"this": {**_skip("trusted"), "error": "e"}}}
        ),
        _marker({"status": "load_failed"}),
    ],
    ids=[
        "not-json",
        "not-an-object",
        "unknown-status",
        "ok-without-isolates",
        "entry-not-an-object",
        "entry-keys-missing",
        "entry-keys-extra",
        "actions-not-a-list",
        "actions-not-names",
        "unknown-skip-reason",
        "unhashable-skip-reason",
        "skipped-without-detail",
        "detail-without-skip",
        "skipped-with-actions",
        "error-not-a-string",
        "error-with-actions",
        "error-with-skip",
        "load-failed-without-message",
    ],
)
async def test_a_malformed_marker_line_is_unparseable(line):
    """A child from another tree (or a broken one) never reads as success."""
    response, _ = await _probe(_ok_result("starting ivy_check...", line))
    assert set(response) == _SHAPE_KEYS
    assert response["status"] == "unparseable"
    assert response["isolates"] == {}
    assert response["message"]


# -- against real Ivy ---------------------------------------------------------


def _ivy_check_importable() -> bool:
    # `ivy` alone is a PEP 420 namespace package that may import with no Ivy
    # behind it, so look for the module the probe's child imports.
    try:
        return importlib.util.find_spec("ivy.ivy_check") is not None
    except ImportError:
        return False


requires_ivy = pytest.mark.skipif(
    not _ivy_check_importable(), reason="Ivy's ivy_check is not importable"
)


@pytest.fixture
def _child_env(monkeypatch):
    """Strip the keys that would steer the child.

    The venv's pytest-cov ``.pth`` starts coverage in any child inheriting
    ``COV_CORE_*`` / ``COVERAGE_*``, and the suite's coverage combine then
    raises INTERNALERROR (as ``test_canonical_ivy_entry.py`` records); a
    plugin option from a live session would steer the child engine.
    Production passes ``env=None`` and inherits; only the test's env changes.
    """
    for key in list(os.environ):
        if key.startswith(("COV_CORE_", "COVERAGE_", "CLAUDE_PLUGIN_OPTION_")):
            monkeypatch.delenv(key)


_PLAIN_MODEL = """\
#lang ivy1.7

type t

isolate counter = {
    relation seen(X:t)
    after init {
        seen(X) := false
    }
    export action mark(x:t) = {
        seen(x) := true
    }
    export action clear(x:t) = {
        seen(x) := false
    }
    invariant seen(X) | ~seen(X)
}

extract counter_impl = counter

trusted isolate helper = {
    relation flag
    after init {
        flag := false
    }
    export action poke = {
        flag := true
    }
}
"""

_PROOF_MODEL = """\
#lang ivy1.7

type t

isolate counter = {
    relation seen(X:t)
    after init {
        seen(X) := false
    }
    export action mark(x:t) = {
        seen(x) := true
    }
    invariant seen(X) | ~seen(X)
}

proof [counter] {
    showgoals
}
"""

_BAD_MODEL = """\
#lang ivy1.7

type t
export action mark(x:t) = {
    nosuch(x) := true
}
"""

# The task reviewer's fixture: `create_isolate(a)` raises (a calls out to b,
# which is not in a's scope), while `ivy_check isolate=c action=c.hit` on the
# same file passes.
_ISOLATE_ERROR_MODEL = """\
#lang ivy1.7

object b = {
    relation q
    after init {
        q := false
    }
    action poke = {
        q := true
    }
}

isolate a = {
    relation r
    after init {
        r := false
    }
    export action go = {
        r := b.q;
        call b.poke
    }
    invariant r | ~r
}

isolate c = {
    relation s
    after init {
        s := false
    }
    export action hit = {
        s := true
    }
    invariant s | ~s
}
"""

# `attribute I.method = mc` sends I to the model checker (ivy_check.py:924-937),
# which never reads `action=`. Only loaded here: no checker runs.
_METHOD_MODEL = """\
#lang ivy1.7

isolate counter = {
    relation seen
    after init {
        seen := false
    }
    export action mark = {
        seen := true
    }
    invariant seen | ~seen
}

isolate plain = {
    relation s
    after init {
        s := false
    }
    export action hit = {
        s := true
    }
    invariant s | ~s
}

attribute counter.method = mc
"""


@requires_ivy
async def test_probe_against_real_ivy(tmp_path, _child_env):
    """A plain isolate, an extract, a trusted isolate, and ``this``."""
    model = tmp_path / "probe_model.ivy"
    model.write_text(_PLAIN_MODEL)

    response = await probe_public_actions(str(model), timeout=120.0)

    assert response["status"] == "ok", response
    assert response["isolates"] == {
        "counter": _entry(["counter.clear", "counter.mark"]),
        "counter_impl": _skip("extract"),
        "helper": _skip("trusted"),
        # `#lang ivy1.7` always adds `this` (ivy_compiler.py:2224-2227).
        "this": _entry(["counter.clear", "counter.mark", "helper.poke"]),
    }
    assert response["message"] is None
    assert response["duration_seconds"] > 0


@requires_ivy
async def test_probe_marks_an_isolate_proof_on_real_ivy(tmp_path, _child_env):
    """An isolate with a proof is checked by proof, never action by action."""
    model = tmp_path / "probe_model.ivy"
    model.write_text(_PROOF_MODEL)

    response = await probe_public_actions(str(model), timeout=120.0)

    assert response["status"] == "ok", response
    assert response["isolates"] == {
        "counter": _skip("isolate_proof"),
        "this": _entry(["counter.mark"]),
    }


@requires_ivy
async def test_probe_keeps_other_isolates_when_one_fails_on_real_ivy(
    tmp_path, _child_env
):
    """Ruling 7: ``create_isolate(a)`` raising is ``a``'s error entry alone."""
    model = tmp_path / "probe_model.ivy"
    model.write_text(_ISOLATE_ERROR_MODEL)

    response = await probe_public_actions(str(model), timeout=120.0)

    assert response["status"] == "ok", response
    isolates = response["isolates"]
    assert set(isolates) == {"a", "c", "this"}
    assert isolates["a"]["actions"] == []
    assert isolates["a"]["skipped"] is None
    assert isolates["a"]["skip_detail"] is None
    assert "Call out to b.poke may have visible effect on b.q" in isolates["a"]["error"]
    assert isolates["c"] == _entry(["c.hit"])
    assert isolates["this"] == _entry(["a.go", "c.hit"])
    # The isolate's error lives in its entry, never in the file's diagnostics.
    assert not any(d["severity"] == "error" for d in response["diagnostics"])


@requires_ivy
async def test_probe_marks_a_model_checking_method_on_real_ivy(tmp_path, _child_env):
    """Ruling 6: a non-``ic`` method never reads ``action=``, so it is skipped."""
    model = tmp_path / "probe_model.ivy"
    model.write_text(_METHOD_MODEL)

    response = await probe_public_actions(str(model), timeout=120.0)

    assert response["status"] == "ok", response
    assert response["isolates"] == {
        "counter": _entry(
            skipped="method",
            skip_detail="it is checked by method mc, which ignores action=",
        ),
        "plain": _entry(["plain.hit"]),
        "this": _entry(["counter.mark", "plain.hit"]),
    }


@requires_ivy
async def test_probe_reports_a_load_failure_on_real_ivy(tmp_path, _child_env):
    model = tmp_path / "probe_model.ivy"
    model.write_text(_BAD_MODEL)

    response = await probe_public_actions(str(model), timeout=120.0)

    assert response["status"] == "load_failed", response
    assert response["isolates"] == {}
    assert "unknown symbol: nosuch" in response["message"]
    assert [(d["file"], d["line"], d["message"]) for d in response["diagnostics"]] == [
        ("probe_model.ivy", 5, "unknown symbol: nosuch")
    ]


# -- the child module ---------------------------------------------------------

_IMPORT_CHECK = """
import sys

import ivy_lsp.core.public_action_probe

print(sorted(n for n in sys.modules if n == "ivy" or n.startswith("ivy.")))
"""


def test_importing_the_child_module_imports_no_ivy():
    """The server imports the marker and vocabulary from this module.

    A module-level ``import ivy.ivy_check`` would print ``starting
    ivy_check...`` to the server's stdout and register Ivy's Parameters in the
    server process, so every Ivy import lives inside ``main()``. Checked in a
    fresh interpreter, because this test process may already hold Ivy.
    """
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("COV_CORE_", "COVERAGE_", "CLAUDE_PLUGIN_OPTION_"))
    }
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    proc = subprocess.run(
        [sys.executable, "-c", _IMPORT_CHECK],
        cwd=os.getcwd(),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.splitlines()[-1] == "[]"


def test_child_module_has_no_silent_broad_handler():
    """Map #9's 16 ruling 1, for the file this slice creates."""
    assert find_silent_broad_handlers(str(Path(public_action_probe.__file__))) == []
