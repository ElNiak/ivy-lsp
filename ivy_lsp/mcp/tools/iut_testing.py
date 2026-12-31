"""MCP tool for running Ivy tests against IUTs via PANTHER."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import yaml

from ivy_lsp.core.workspace.detection import may_be_another_users
from ivy_lsp.infra.config import get_config
from ivy_lsp.infra.observability import ensure_call_id, get_logger
from ivy_lsp.infra.progress import progress
from ivy_lsp.infra.utils.async_subprocess import (
    communicate_or_terminate,
    start_or_terminate,
    unregister_pid,
)
from ivy_lsp.infra.utils.ivy_output import last_nonempty_line
from ivy_lsp.infra.utils.protocol_names import identifier_problem
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.context import _validate_path
from ivy_lsp.mcp.tools import file_not_found, invalid_argument, preserved, whole_result

logger = get_logger(__name__)

_TOOL = "ivy_iut_test"

_CONFIG_TEMPLATE = {
    "logging": {"level": "INFO"},
    "docker": {"force_build_docker_image": False, "use_buildx": True},
}

_PANTHER_ROOT_SEARCH_LEVELS = 8

# The most that PANTHER takes for a test's ``iterations``.
_MOST_REPLAYS = 1000

# PANTHER's grades that count against the implementation. NO_VIOLATION_FOUND is
# its pass; every other grade says the run did not test the implementation.
_FAILING_GRADES = frozenset({"NON_COMPLIANT", "IUT_CRASH"})

# How the name of a replay's directory ends.
_REPLAY = re.compile(r"_replay_\d+_of_\d+\Z")

# The verdicts of replays, from the one that decides for them all.
_WORST_FIRST = ("fail", "timeout", "incomplete", "error", "pass")

# What Ivy's generated tester prints: the first after it finished its test, the
# second on a message the implementation sent that broke a requirement. The
# third is also a generator guard's, the tester's own limit.
_FINISH_LINE = "test_completed"
_VIOLATION_LINE = "assertion_failed("
_ASSUMPTION_LINE = "assumption_failed("


def _discovered_protocols(protocols_dir: str) -> list[str]:
    """List the protocol directories under *protocols_dir*, sorted.

    Names starting with ``_`` or ``.`` (``__pycache__``) and plain files
    (``__init__.py``) are not protocols.

    Args:
        protocols_dir: ``<panther_root>/panther/plugins/protocols/client_server``.

    Returns:
        The sorted protocol names; empty when the directory is missing.
    """
    try:
        entries = os.listdir(protocols_dir)
    except OSError:
        return []
    return sorted(
        name
        for name in entries
        if not name.startswith(("_", "."))
        and os.path.isdir(os.path.join(protocols_dir, name))
    )


def _validate_inputs(
    protocol: str, test_name: str, iut_name: str, root: str
) -> str | None:
    """Return a message naming the argument at fault, None if all are valid."""
    if not protocol or not protocol.strip():
        return "protocol is required"
    if not test_name or not test_name.strip():
        return "test_name is required"
    if not iut_name or not iut_name.strip():
        return "iut_name is required"

    protocol = protocol.strip().lower()
    problem = identifier_problem("protocol", protocol) or identifier_problem(
        "iut_name", iut_name
    )
    if problem:
        return problem

    protocols_dir = os.path.join(
        root, "panther", "plugins", "protocols", "client_server"
    )
    protocol_dir = os.path.join(protocols_dir, protocol)
    if not os.path.isdir(protocol_dir):
        known = _discovered_protocols(protocols_dir)
        hint = f" Known protocols: {', '.join(known)}" if known else ""
        return (
            f"Protocol '{protocol}' not found at {protocol_dir}. 'protocol' takes the "
            f"name of a folder beside it.{hint}"
        )

    iut_dir = os.path.join(
        root, "panther", "plugins", "services", "iut", protocol, iut_name
    )
    if not os.path.isdir(iut_dir):
        return (
            f"IUT plugin '{iut_name}' not found at {iut_dir}. 'iut_name' takes the "
            "name of a folder beside it."
        )

    return None


def _run_folder(call_id: str) -> str:
    """The folder a call's generated configuration writes to, below PANTHER's root.

    It is made from the call's id alone, so a process that sent the call elsewhere
    can name the folder without having had an answer.
    """
    return f"outputs/ivy-iut-{hashlib.sha256(call_id.encode()).hexdigest()[:8]}"


def _id_the_caller_knows() -> str:
    """The delegating process's id of this call; this one's own when made here."""
    call_id = ensure_call_id(_TOOL)
    view = progress.get(call_id)
    caller = view["extra"].get("caller_call_id") if view is not None else None
    return caller if isinstance(caller, str) else call_id


def where_it_writes(call_id: str, config_path: str | None) -> str:
    """Say where the experiment of a call writes, for a caller that got no answer.

    Args:
        call_id: The caller's id of the call.
        config_path: The call's ``config_path``. Such a configuration names its
            output folder itself, and only the process that runs it reads it.

    Returns:
        The folder, as a sentence continues after "writes to".
    """
    if config_path is None:
        return f"{_run_folder(call_id)} below the PANTHER root"
    return (
        "a new folder below its configuration's paths.output_dir, outputs/ when that "
        "is unset"
    )


def _build_experiment_config(
    protocol: str,
    test_name: str,
    iut_name: str,
    version: str,
    timeout: int,
    output_dir: str,
    extra_params: dict | None = None,
) -> dict:
    """Build a PANTHER experiment config dict with deterministic output dir."""
    config = copy.deepcopy(_CONFIG_TEMPLATE)
    config["paths"] = {
        "output_dir": output_dir,
        "plugin_dir": "panther/plugins",
    }

    iut_impl: dict[str, Any] = {"name": iut_name, "type": "iut"}
    tester_impl: dict[str, Any] = {
        "name": "panther_ivy",
        "type": "testers",
        "test": test_name,
    }

    if extra_params:
        iut_impl["version_config"] = extra_params
        tester_impl["version_config"] = extra_params

    iut_protocol: dict[str, Any] = {"name": protocol, "role": "server"}
    tester_protocol: dict[str, Any] = {
        "name": protocol,
        "role": "client",
        "target": "iut",
    }
    if version:
        iut_protocol["version"] = version
        tester_protocol["version"] = version

    config["tests"] = [
        {
            "name": f"IUT Test: {test_name} vs {iut_name}",
            "network_environment": {"type": "docker_compose"},
            "iterations": 1,
            "services": {
                "iut": {
                    "name": "iut",
                    "timeout": timeout,
                    "implementation": iut_impl,
                    "protocol": iut_protocol,
                },
                "ivy_tester": {
                    "name": "ivy_tester",
                    "timeout": timeout,
                    "implementation": tester_impl,
                    "protocol": tester_protocol,
                },
            },
        }
    ]
    return config


class _UnusableConfigError(ValueError):
    """A user config that cannot be run; the message quotes only its path."""


def _prepare_user_config(config_path: str, test_name: str, timeout: int) -> dict:
    """Load a user-provided config and override test_name and timeout.

    The test name goes to ``implementation.test`` of each tester service,
    the key PANTHER's service builder lifts onto ``PantherIvyConfig.test``.

    Args:
        config_path: Path of the experiment config YAML to load.
        test_name: Ivy test name; the caller has checked it is non-empty.
        timeout: Timeout in seconds, written onto every service.

    Returns:
        The loaded config dict with the overrides applied.

    Raises:
        FileNotFoundError: When ``config_path`` is not a file.
        _UnusableConfigError: When the config lists no tests, or when the
            ``iterations`` of the first one is no number of replays.
    """
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path) as f:
        config = yaml.safe_load(f)

    tests = config.get("tests", [])
    if not tests:
        raise _UnusableConfigError(f"No tests found in config at {config_path}")

    test_entry = tests[0]
    if _replay_count(test_entry) not in range(1, _MOST_REPLAYS + 1):
        raise _UnusableConfigError(
            "'iterations' of the first test is no whole number from 1 to "
            f"{_MOST_REPLAYS} in config at {config_path}"
        )
    services = test_entry.get("services", {})
    for svc in services.values():
        svc["timeout"] = timeout
        impl = svc.get("implementation", {})
        if impl.get("type") == "testers":
            impl["test"] = test_name

    return config


def _replay_count(test: dict) -> int | None:
    """How many times PANTHER runs a test of a configuration; None when unreadable."""
    try:
        return int(test.get("iterations") or 1)
    except (TypeError, ValueError, OverflowError):
        return None


def _newest_subdir(base: str, since: float = 0.0) -> str | None:
    """Return the newest child directory of *base* modified at or after *since*."""
    if not os.path.isdir(base):
        return None

    candidates: list[tuple[Path, float]] = []
    for entry in Path(base).iterdir():
        if not entry.is_dir():
            continue
        mtime = entry.stat().st_mtime
        if mtime >= since:
            candidates.append((entry, mtime))

    if not candidates:
        return None

    newest = max(candidates, key=lambda pair: pair[1])
    return str(newest[0])


def _find_output_dir_deterministic(root: str, output_dir: str) -> str | None:
    """Find the experiment directory PANTHER created for a generated config.

    The generated config sets ``paths.output_dir`` to the call's own folder
    (:func:`_run_folder`); PANTHER creates one ``<timestamp>`` experiment directory
    inside it, and that directory holds ``experiment_summary.json``.

    Args:
        root: The PANTHER root, the ``cwd`` of ``panther run``.
        output_dir: The generated config's ``paths.output_dir``.

    Returns:
        The newest child of the run's output directory, or None.
    """
    return _newest_subdir(os.path.join(root, output_dir))


def _find_output_dir_by_timestamp(
    root: str, start_time: float, output_dir: str = "outputs"
) -> str | None:
    """Find the newest output directory created after start_time.

    Args:
        root: The PANTHER root, the ``cwd`` of ``panther run``.
        start_time: Wall-clock timestamp from time.time(), compared against
            filesystem st_mtime. Do NOT pass time.monotonic().
        output_dir: The config's ``paths.output_dir``, joined onto *root*; an
            absolute value stays absolute.

    Returns:
        The newest directory under it created since *start_time*, or None.
    """
    return _newest_subdir(os.path.join(root, output_dir), start_time)


def _load_experiment_summary(output_dir: str | None) -> dict | None:
    """Load experiment_summary.json from the output directory."""
    if not output_dir:
        return None
    return _load_json(os.path.join(output_dir, "experiment_summary.json"))


def _load_json(path: str) -> Any:
    """Load one of PANTHER's JSON files; None when missing or unreadable."""
    if not os.path.isfile(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (ValueError, OSError) as exc:
        logger.warning("Failed to parse %s: %s", os.path.basename(path), exc)
        return None


def _replay_dirs(output_dir: str | None, config: dict) -> dict[str, Path | None]:
    """The directory of each run of the configuration's first test, in order.

    PANTHER names a test's directory ``<index>_<test name>``. A test with
    ``iterations: N`` runs N times, each time under a name that ends in
    ``replay <number> of <N>``, its number padded with zeros and each space an
    underscore in the directory's name. The index is the same for them all.

    Args:
        output_dir: The experiment directory, or None when none was found.
        config: The experiment configuration PANTHER ran.

    Returns:
        A directory for each run that the configuration asks for, by the run's
        name; None for one that PANTHER stopped before creating. An older PANTHER
        does not know ``iterations`` and runs the test once: that run alone is then
        returned.
    """
    found = sorted(Path(output_dir).glob("0_*")) if output_dir else []
    found = [d for d in found if d.is_dir()]
    count = _replay_count(config["tests"][0]) or 1
    if count == 1 or found and not any(_REPLAY.search(d.name) for d in found):
        return {"the run": next(iter(found), None)}
    runs = {}
    for number in range(1, count + 1):
        ending = f"_replay_{number:0{len(str(count))}d}_of_{count}"
        runs[f"replay {number} of {count}"] = next(
            (d for d in found if d.name.endswith(ending)), None
        )
    return runs


def _load_grade(test_dir: Path | None) -> dict[str, Any] | None:
    """Read how PANTHER graded a run, from ``analysis/analysis_results.json``.

    The file maps each tester to its ``results``: ``passed``, one row per
    service under ``detailed_results`` whose ``verdict`` is the grade, and
    ``failures``, whose first message is the cause of a grade that is no pass.

    Args:
        test_dir: The run's directory, or None when there is none.

    Returns:
        ``passed``, true when every tester passed, and None when PANTHER graded
        no tester; ``verdicts``, every row's verdict; and ``cause``. None when
        there is no readable file, or it says nothing.
    """
    testers = test_dir and _load_json(
        os.path.join(test_dir, "analysis", "analysis_results.json")
    )
    if not isinstance(testers, dict):
        return None
    # A tester whose analysis raised or returned nothing has null results, and
    # the reason under its own ``error``, or only a ``status``.
    graded = []
    ungraded = []
    for name, tester in testers.items():
        if not isinstance(tester, dict):
            continue
        if isinstance(tester.get("results"), dict):
            graded.append(tester["results"])
        elif reason := tester.get("error") or tester.get("status"):
            line = str(reason).strip().partition("\n")[0]
            ungraded.append(f"PANTHER did not grade {name} ({line})")
    if not graded and not ungraded:
        return None
    verdicts = [
        str(row.get("verdict"))
        for results in graded
        for row in (results.get("detailed_results") or {}).values()
    ]
    failures = [
        failure for results in graded for failure in results.get("failures") or []
    ] + ungraded
    named = ", ".join(verdicts) or "without a verdict"
    return {
        "passed": (
            len(graded) == len(testers)
            and all(results.get("passed") is True for results in graded)
            if graded
            else None
        ),
        "verdicts": verdicts,
        "cause": (
            str(failures[0])
            if failures
            else f"PANTHER graded the run {named} and named no cause"
        ),
    }


def _load_tester_outputs(test_dir: Path | None, config: dict) -> list[str]:
    """Read the stdout of each tester of one run of the configuration's first test.

    Args:
        test_dir: The run's directory, or None when there is none.
        config: The experiment configuration PANTHER ran.

    Returns:
        One text per tester, empty for a tester that left none.
    """
    outputs = []
    for key, service in config["tests"][0].get("services", {}).items():
        if service.get("implementation", {}).get("type") != "testers":
            continue
        name = str(service.get("name") or key)
        path = test_dir and test_dir / "logs" / name / "stdout.log"
        try:
            outputs.append(path.read_text(errors="replace") if path else "")
        except OSError:
            outputs.append("")
    return outputs


def _collect_iut_logs(output_dir: str | None) -> str:
    """Collect test.log content from test subdirectories."""
    if not output_dir or not os.path.isdir(output_dir):
        return ""

    logs: list[str] = []
    for entry in sorted(Path(output_dir).iterdir()):
        if not entry.is_dir():
            continue
        test_log = entry / "test.log"
        if test_log.is_file():
            try:
                content = test_log.read_text(errors="replace")
                logs.append(f"--- {entry.name}/test.log ---\n{content}")
            except OSError:
                pass

    return "\n".join(logs)


def _refine_verdict(
    subprocess_verdict: str,
    grade: dict[str, Any] | None,
    outputs: list[str],
    nothing_left: str,
) -> tuple[str, str | None]:
    """Decide the run's verdict from what PANTHER and the tester left.

    PANTHER's grade decides whenever the run left one, except that a pass also
    needs the tester's ``test_completed`` line. Without a grade, a printed
    ``assertion_failed(`` is a violation, and nothing is ever a pass.

    Args:
        subprocess_verdict: ``timeout`` when the tool stopped ``panther run``,
            ``error`` when it could not run it, any other word when it exited.
        grade: What :func:`_load_grade` found.
        outputs: What :func:`_load_tester_outputs` found.
        nothing_left: The cause of a run that left no grade and no output.

    Returns:
        The verdict, and its cause for ``incomplete`` and for a finished run's
        ``error``; None when the verdict needs none or stderr holds it.
    """
    if subprocess_verdict == "error":
        # The tool could not run it, so the folder may hold another run's.
        return "error", None
    finished = bool(outputs) and all(_FINISH_LINE in text for text in outputs)
    if grade is not None and grade["passed"] is not None:
        if _FAILING_GRADES.intersection(grade["verdicts"]):
            return "fail", None
        if not grade["passed"]:
            return "incomplete", grade["cause"]
        if finished:
            return "pass", None
        return "incomplete", (
            "PANTHER graded the run a pass, but the tester never printed "
            f"{_FINISH_LINE}"
        )

    if any(_VIOLATION_LINE in text for text in outputs):
        return "fail", None
    if subprocess_verdict == "timeout":
        return "timeout", None
    if not any(text.strip() for text in outputs):
        return "error", nothing_left
    ungraded = grade["cause"] if grade else "PANTHER left no grade"
    if any(_ASSUMPTION_LINE in text for text in outputs):
        return "incomplete", (
            f"{ungraded}, and the tester printed {_ASSUMPTION_LINE}...), "
            "which may be its own generator's limit"
        )
    if finished:
        return "incomplete", f"{ungraded}, although the tester printed {_FINISH_LINE}"
    return "incomplete", f"{ungraded}, and the tester never printed {_FINISH_LINE}"


def _verdict_of_all(
    runs: dict[str, tuple[str, str | None]], asked: int = 1
) -> tuple[str, str | None, list[str]]:
    """Decide one verdict for every replay of a test.

    A violation in one replay is a violation, and a pass needs a pass of each.

    Args:
        runs: What :func:`_refine_verdict` decided for each replay, by its name.
        asked: The number of replays that the configuration asks for.

    Returns:
        The verdict; its cause, which names the replay that decided it; and a line
        for each replay. A test that runs once keeps its own verdict and cause, and
        has no lines. Where one run stands for several, it is no pass, and the cause
        says so; a violation, and a run that the tool stopped, stay what they are.
    """
    if len(runs) == 1:
        [(verdict, cause)] = runs.values()
        # An error without a cause is one of the tool's own: nothing was run.
        ran = verdict in ("pass", "incomplete") or verdict == "error" and cause
        if asked == 1 or not ran:
            return verdict, cause, []
        once = (
            f"this PANTHER ran the test once, not {asked} times: iterations needs a "
            "newer PANTHER"
        )
        more = f". That run: {verdict} ({cause})" if cause else ""
        return "incomplete", once + more, []
    lines = {
        name: f"{name}: {verdict}" + (f" ({cause})" if cause else "")
        for name, (verdict, cause) in runs.items()
    }
    decides = min(runs, key=lambda name: _WORST_FIRST.index(runs[name][0]))
    verdict, cause = runs[decides]
    if verdict == "error" and any(word != "error" for word, _ in runs.values()):
        verdict = "incomplete"  # The run left something, though not of each replay.
    needs_none = verdict == "pass" or (verdict != "fail" and cause is None)
    return verdict, None if needs_none else lines[decides], list(lines.values())


def _verdict_outcome(result: dict[str, Any]) -> dict:
    """The outcome a finished IUT run's ``verdict`` implies.

    Derived from ``verdict`` rather than left to ``default_outcome``, which
    reads ``error`` -- left empty here for the pass and fail verdicts, so a
    ``fail`` carried ``error: None`` and a protocol test that failed against a
    real implementation reported PASS.

    ``evaluated=1`` counts **the run**, all replays of it together, and not the
    properties checked inside it:
    the tester exercises many during one test and reports no tally of them, so
    joining the two would assert a number this function cannot demonstrate it
    has. ``witness.granularity`` says so on the wire, where a consumer reading
    ``kind: "checks", evaluated: 1`` would otherwise take it for a single check.

    Args:
        result: The handler's payload, before ``outcome`` is attached.

    Returns:
        A validated outcome envelope.

    Raises:
        ContractViolation: If ``verdict`` is outside the closed vocabulary the
            handler and :func:`_refine_verdict` produce.
    """
    verdict = result.get("verdict")
    test_name = str(result.get("test_name") or "")
    detail = str(result.get("error") or "")
    witness = {
        "granularity": "test_run",
        "output_dir": result.get("output_dir") or "",
        "experiment_summary": result.get("experiment_summary") or {},
    }

    if verdict == "pass":
        out = _outcome.make(
            "ivy_iut_test",
            _outcome.PASS,
            evidence_=_outcome.evidence(
                "checks",
                evaluated=1,
                discharged=1,
                subjects=[test_name],
                witness=witness,
            ),
        )
    elif verdict == "fail":
        out = _outcome.make(
            "ivy_iut_test",
            _outcome.FAIL,
            reason="check_failed",
            detail=detail
            or f"{test_name} failed against {result.get('iut_name') or 'the IUT'}",
            evidence_=_outcome.evidence(
                "checks",
                evaluated=1,
                refuted=1,
                subjects=[test_name],
                witness=witness,
            ),
        )
    elif verdict == "incomplete":
        out = _outcome.make(
            "ivy_iut_test",
            _outcome.INCOMPLETE,
            reason="aborted",
            detail=detail or "the run did not test the implementation",
            evidence_=_outcome.evidence(
                "checks", unevaluated=[test_name], witness=witness
            ),
        )
    elif verdict == "timeout":
        out = _outcome.make(
            "ivy_iut_test",
            _outcome.INCOMPLETE,
            reason="timeout",
            detail=detail or "run timed out",
            evidence_=_outcome.evidence(
                "checks", unevaluated=[test_name], witness=witness
            ),
        )
    elif verdict == "error":
        # A catch-all ``except Exception`` around spawn/communicate produces
        # this verdict, and so does a run that left no grade and no tester
        # output. The exception class never reaches here; choosing
        # permission_denied or environment_missing would be a guess about
        # which one fired.
        out = _outcome.make(
            "ivy_iut_test",
            _outcome.ERROR,
            reason="internal_error",
            detail=detail or "the run raised before reaching a verdict",
            evidence_=_outcome.evidence(
                "checks", unevaluated=[test_name], witness=witness
            ),
        )
    else:
        raise _outcome.ContractViolation(f"unknown ivy_iut_test verdict {verdict!r}")

    out["partial"] = _outcome.is_partial(out["reason"])
    _outcome.validate(out)
    return out


def _resolve_panther_root(workspace_root: str) -> str | None:
    """Walk up from *workspace_root* to the PANTHER repository root.

    The MCP server's workspace root is the ``panther_ivy`` tester submodule,
    which itself lives at ``panther/plugins/services/testers/panther_ivy``.
    Joining ``panther/plugins/...`` onto it therefore yields
    ``panther_ivy/panther/plugins/...`` -- a path that can never exist. Plugin
    lookups and the ``panther run`` working directory both need the repository
    root above the submodule instead.

    This mirrors what :func:`_resolve_panther_bin` already does for the
    executable; the two must agree on which directory is "the repo".

    Args:
        workspace_root: The MCP context root, typically the tester submodule.

    Returns:
        The absolute path of the nearest ancestor (starting with
        *workspace_root* itself) that contains a ``panther/plugins``
        directory, or None when none is found within 8 levels. A folder that every
        user may write to is passed over, unless the user named it or one below or
        above it, and so is what another user may have put there
        (:func:`~ivy_lsp.core.workspace.detection.may_be_another_users`). It never
        returns the start directory as a stand-in: every later lookup is
        rooted here, so a wrong root would only fail somewhere less obvious.
    """
    candidate = os.path.realpath(workspace_root)
    for _ in range(_PANTHER_ROOT_SEARCH_LEVELS):
        inside = os.path.join("panther", "plugins")
        if os.path.isdir(os.path.join(candidate, inside)) and not may_be_another_users(
            candidate, inside=inside
        ):
            return candidate
        parent = os.path.dirname(candidate)
        if parent == candidate:
            break
        candidate = parent
    return None


def _panther_root_missing_message(workspace_root: str) -> str:
    """Describe a failed :func:`_resolve_panther_root` search.

    Args:
        workspace_root: The directory the search started from.

    Returns:
        A message naming the resolved start directory and the number of
        levels searched: 8, or fewer if the filesystem root came first.
    """
    start = os.path.realpath(workspace_root)
    levels = 1
    candidate = start
    while levels < _PANTHER_ROOT_SEARCH_LEVELS:
        parent = os.path.dirname(candidate)
        if parent == candidate:
            break
        candidate = parent
        levels += 1
    return (
        f"PANTHER root not found: no directory containing panther/plugins in "
        f"{levels} level(s) searched upward from {start}. A folder that every user of "
        "this computer may write to is passed over, unless IVY_WORKSPACE_ROOT or "
        "--workspace names it or a folder below or above it; what other users own in "
        "such a folder is still refused, with all that is below it, but for a real "
        "folder of root's."
    )


def _resolve_panther_bin(workspace_root: str) -> str | None:
    """Walk up from *workspace_root* looking for ``.venv/bin/panther``.

    Returns the absolute path to the binary, or ``None`` if not found
    within 8 ancestor directories. One that another user of the computer may
    have put there is passed over, as :func:`_resolve_panther_root` does.
    """
    candidate = os.path.realpath(workspace_root)
    for _ in range(_PANTHER_ROOT_SEARCH_LEVELS):
        inside = os.path.join(".venv", "bin", "panther")
        panther_bin = os.path.join(candidate, inside)
        if (
            os.path.isfile(panther_bin)
            and os.access(panther_bin, os.X_OK)
            and not may_be_another_users(candidate, inside=inside)
        ):
            return panther_bin
        parent = os.path.dirname(candidate)
        if parent == candidate:
            break
        candidate = parent
    return None


def register_iut_testing_tools(mcp: Any, ctx: Any) -> None:
    """Register IUT testing tools on the MCP server."""
    from ivy_lsp.mcp.tools import safe_tool

    @mcp.tool()
    @safe_tool(ctx=ctx)
    async def ivy_iut_test(
        protocol: str,
        test_name: str,
        iut_name: str,
        version: str = "",
        timeout: int = 120,
        extra_params: dict | None = None,
        config_path: str | None = None,
    ) -> dict[str, Any]:
        """Runs an Ivy test against an IUT via PANTHER's experiment pipeline.

        Returns: {verdict: pass|fail|incomplete|timeout|error, outcome — the contract \
envelope derived from verdict, test_name, iut_name, logs: str, duration_s, output_dir, \
experiment_summary, error, replays, preserved_output}

        incomplete: the run, or one of its replays, did not test the IUT; error \
names the cause. pass also needs the tester's test_completed line.

        A config_path whose first test has iterations: N is graded over all N \
replays: a fail in one is a fail, pass needs a pass of each, and replays holds a line \
for each. timeout covers all replays together, so raise it with N.

        The returned texts keep only their tails. preserved_output names the run's \
whole stdout, stderr and IUT logs, kept as one document in the protocol's \
preserved-output store ({digest, size, sub_kind, protocol}), or says why none was kept.

        Run ivy_compile first to verify the test compiles. Use ivy_diagnostics \
mode=full to check for model issues before testing.

        IMPORTANT: spawns Docker containers; takes 30s-3min. Requires PANTHER \
framework installed.

        Args:
            protocol: Protocol name (e.g., "bgp", "quic").
            test_name: Ivy test file name without .ivy extension.
            iut_name: Registered IUT plugin name (e.g., "frr_bgp").
            version: Protocol version (default: protocol's default version).
            timeout: Total timeout in seconds (default: 120). A value above
                     the tool's effective budget (360 s by default;
                     tool_timeouts.ivy_iut_test in .ivy-lsp.yaml raises it)
                     is refused.
            extra_params: Override version_config values.
            config_path: Path to existing experiment config YAML. Overrides
                         generated config when provided.
        """
        # ctx.root is the tester submodule, not the repository. Plugin lookups,
        # the `panther run` cwd and the output lookup all need the repo root
        # above it, so it is resolved before anything else.
        panther_root = _resolve_panther_root(ctx.root)
        if panther_root is None:
            message = _panther_root_missing_message(ctx.root)
            refusal_outcome = _outcome.make(
                "ivy_iut_test",
                _outcome.ERROR,
                reason="environment_missing",
                detail=message,
            )
            refusal_outcome["partial"] = _outcome.is_partial(refusal_outcome["reason"])
            _outcome.validate(refusal_outcome)
            return {"success": False, "error": message, "outcome": refusal_outcome}

        panther_bin = _resolve_panther_bin(ctx.root) or shutil.which("panther")
        if not panther_bin:
            return {
                "success": False,
                "error": (
                    "panther CLI not found. Looked for .venv/bin/panther "
                    "in ancestor directories of "
                    f"{ctx.root} and on PATH."
                ),
            }

        run_folder = _run_folder(_id_the_caller_knows())
        using_user_config = config_path is not None
        # The value _validate_inputs checks is the value PANTHER receives.
        protocol = protocol.strip().lower()

        if not using_user_config:
            validation_error = _validate_inputs(
                protocol, test_name, iut_name, panther_root
            )
            if validation_error:
                return invalid_argument(_TOOL, validation_error, key="error")

        if using_user_config:
            # _prepare_user_config writes test_name over the config's own
            # implementation.test, so an empty one would blank it and PANTHER
            # would compile ".ivy".
            if not test_name or not test_name.strip():
                return invalid_argument(_TOOL, "test_name is required", key="error")
            try:
                config_path = _validate_path(panther_root, config_path)
            except ValueError:
                return invalid_argument(
                    _TOOL,
                    "Invalid 'config_path': it must resolve under the "
                    f"PANTHER root {panther_root}.",
                    key="error",
                )

        tmp_dir = os.path.join(tempfile.gettempdir(), os.path.basename(run_folder))
        os.makedirs(tmp_dir, exist_ok=True)

        try:
            if using_user_config:
                config = _prepare_user_config(config_path, test_name, timeout)
            else:
                version = version or ""
                config = _build_experiment_config(
                    protocol=protocol,
                    test_name=test_name,
                    iut_name=iut_name,
                    version=version,
                    timeout=timeout,
                    output_dir=run_folder,
                    extra_params=extra_params,
                )
        except (FileNotFoundError, ValueError) as exc:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            logger.warning(
                "[ivy_iut_test] config_path=%r unusable (%s)",
                config_path,
                type(exc).__name__,
            )
            # _prepare_user_config's own messages carry only the path
            # ("Config file not found: <path>", "... in config at <path>").
            if isinstance(exc, FileNotFoundError):
                return file_not_found(_TOOL, str(exc), key="error")
            if isinstance(exc, _UnusableConfigError):
                return invalid_argument(_TOOL, str(exc), key="error")
            # Any other ValueError comes from reading the file: a decode error
            # quotes a byte and its offset, a YAML tag's constructor quotes the
            # tagged value. Name the argument and the type only.
            return invalid_argument(
                _TOOL,
                f"Config error in 'config_path': {type(exc).__name__}",
                key="error",
            )
        except Exception as exc:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            # The type only, never str(exc): a YAML problem mark quotes the
            # offending lines of the file.
            logger.warning(
                "[ivy_iut_test] config error (%s) preparing config_path=%r",
                type(exc).__name__,
                config_path,
            )
            if using_user_config and not isinstance(exc, OSError):
                # The file was read, and what it holds is no experiment config.
                return invalid_argument(
                    _TOOL,
                    f"Config error in 'config_path': {type(exc).__name__}",
                    key="error",
                )
            source = "'config_path'" if using_user_config else "the generated config"
            return {
                "success": False,
                "error": f"Config error in {source}: {type(exc).__name__}",
            }

        final_config_path = os.path.join(tmp_dir, "config.yaml")
        try:
            with open(final_config_path, "w") as f:
                yaml.dump(config, f, default_flow_style=False)
        except Exception as exc:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            logger.warning(
                "[ivy_iut_test] could not write the temporary config %s (%s)",
                final_config_path,
                type(exc).__name__,
            )
            return {
                "success": False,
                "error": (
                    "Config error: could not write the temporary config "
                    f"{final_config_path}: {type(exc).__name__}"
                ),
            }

        wall_start = time.time()
        t0 = time.monotonic()
        proc = None
        returncode = None
        try:
            command = [panther_bin, "run", "--config", final_config_path]
            # The grace is time for `panther run` to remove its containers.
            # They are the Docker daemon's children: no signal from here
            # reaches them, and they run on when it is killed before that.
            grace = get_config().iut_cancel_grace
            # Repo root, not ctx.root: the generated config's
            # `plugin_dir: panther/plugins` is relative to the cwd.
            # It leads a group of its own, so the signal past the timeout or
            # on a cancel reaches `panther run`'s children too.
            proc = await start_or_terminate(
                command, grace=grace, cwd=panther_root, cleans_up=True
            )
            stdout_bytes, stderr_bytes, timed_out = await communicate_or_terminate(
                proc, timeout=timeout, grace=grace
            )
            duration = time.monotonic() - t0
            if timed_out:
                stdout = ""
                stderr = "Timeout exceeded"
                verdict = "timeout"
            else:
                stdout = stdout_bytes.decode(errors="replace")
                stderr = stderr_bytes.decode(errors="replace")
                returncode = proc.returncode
                verdict = "pass" if returncode == 0 else "fail"
        except Exception as exc:
            duration = time.monotonic() - t0
            logger.warning(
                "[ivy_iut_test] could not run %s (%s): %s",
                panther_bin,
                type(exc).__name__,
                exc,
            )
            stdout = ""
            stderr = str(exc)
            verdict = "error"
        finally:
            # Only a child that has exited leaves the registry. One that even
            # SIGKILL did not end stays registered for the shutdown sweep.
            if proc is not None and proc.returncode is not None:
                unregister_pid(proc.pid)
            shutil.rmtree(tmp_dir, ignore_errors=True)

        # PANTHER writes relative to its cwd, the repo root.
        if not using_user_config:
            output_base = config["paths"]["output_dir"]
            output_dir = _find_output_dir_deterministic(panther_root, output_base)
        else:
            paths = config.get("paths")
            configured = paths.get("output_dir") if isinstance(paths, dict) else None
            output_base = (
                configured if isinstance(configured, str) and configured else "outputs"
            )
            output_dir = _find_output_dir_by_timestamp(
                panther_root, wall_start, output_base
            )

        summary = _load_experiment_summary(output_dir)
        iut_logs = _collect_iut_logs(output_dir)

        looked_in = output_dir or os.path.join(panther_root, output_base)
        verdict, cause, replays = _verdict_of_all(
            {
                name: _refine_verdict(
                    verdict,
                    _load_grade(run_dir),
                    _load_tester_outputs(run_dir, config),
                    f"no grade and no tester output in {looked_in}: PANTHER exited "
                    f"with code {returncode}",
                )
                for name, run_dir in _replay_dirs(output_dir, config).items()
            },
            _replay_count(config["tests"][0]) or 1,
        )

        payload = {
            "verdict": verdict,
            "test_name": test_name,
            "iut_name": iut_name,
            "protocol": protocol,
            "test_stdout": stdout[-5000:],
            "test_stderr": stderr[-2000:],
            "iut_logs": iut_logs[-3000:] if iut_logs else "",
            "duration_seconds": round(duration, 2),
            "output_dir": output_dir or "",
            "experiment_summary": summary,
            # One line, which the reply header states; the stderr itself is
            # stated once, as test_stderr's tail.
            "error": cause
            or (
                last_nonempty_line(stderr) if verdict in ("error", "timeout") else None
            ),
        }
        if replays:
            payload["replays"] = replays
        # A tail longer than its cut names the whole text's length; the whole
        # texts are remembered for the reply's whole result.
        for key, text, keep in (
            ("test_stdout", stdout, 5000),
            ("test_stderr", stderr, 2000),
            ("iut_logs", iut_logs or "", 3000),
        ):
            if len(text) > keep:
                payload[f"{key}_total"] = len(text)
                whole_result.remember_uncut(payload, key, text)
        preserved.keep_tool_output(
            payload, ctx, protocol, preserved.iut_document(stdout, stderr, iut_logs)
        )
        payload["outcome"] = _verdict_outcome(payload)
        return payload
