# Deterministic `verify_result` Producer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** After every completed `ivy_verify` run inside an active workflow, ivy-lsp itself appends one `verify_result` journal event per isolate, so PROJECT.md's `last_verify` and `open_counterexamples` no longer depend on a model instruction.

**Architecture:** A new module `ivy_lsp/mcp/tools/verify_journal.py` holds a pure derivation (`ivy_verify` result dict → list of `{"status", "isolate"}` payloads) and a writer that resolves the protocol, checks for an active workflow, and appends all events under one journal lock through a batch helper extracted from `workflow_state._handle_append_journal`. `ivy_verify` calls the writer at its single post-run point and merges the returned warnings into its result; the verify formatter renders them. The plugin's model-instructed producer is removed last.

**Tech Stack:** Python 3.10 (pyenv `python3`), pytest with `pytest-asyncio`, PyYAML, `fcntl` journal lock (`ivy_lsp/mcp/tools/journal_locking.py`), FastMCP app via `tests/helpers/mcp_helpers.get_mcp_app`.

**Spec:** `docs/superpowers/specs/2026-09-05-ivy-verify-result-design.md` (ivy-lsp `d6b2131`). Decisions D1–D5 there are binding.

## Global Constraints

- ivy-lsp root: `panther/plugins/services/testers/panther_ivy/submodules/ivy-lsp/`, branch `release/v0.12.0-package-redesign-and-workspace-features`, anchors at `029729c` (code) / `d6b2131` (spec). Plugin root: `.../submodules/panther-ivy-plugin/plugins/panther-ivy-plugin/`, branch `fix/nct-validate-ground-truth-and-scoping-docs`, at or after `980f01f`. **Never bump a submodule pointer; never merge; never push.**
- Peer dirty files, never staged: ivy-lsp `test.ivy`; plugin `.lsp.json`. `git status --short` before every `git add`; explicit paths only; never `-A`/`.`; never `--no-verify`; never `git stash` (WIP commit instead). Every git command plain, one per Bash call, `git -C <absolute repo root>`, literal paths (a worktree guard refuses `git` inside `&&`, `;`, `$(...)`, heredocs, loops).
- ivy-lsp tests: from the ivy-lsp root, `rm -f .coverage` first, then pyenv `python3 -m pytest -p no:cacheprovider -q <paths>`. Never the `.venv` interpreter for tests (no `ivyc`, no include path, no fixtures). Full-suite baseline at `5842956` was 1 failed (a collision-guard test), 11 errors from a stale `.coverage`; compare failing **names** against Task 0's saved file, never counts. Tests that reach a `ProcessPoolExecutor` (`tests/test_requirement_extraction_determinism.py`, `tests/test_index_builder.py`, `tests/test_parallel_indexer.py`, the deep indexer's parallel path) need the Bash sandbox off; say which runs were unsandboxed.
- Plugin tests: from the plugin root, pyenv `python3 -m pytest -p no:cacheprovider -q`; `tests/test_event_types_parity.py` reads the sibling ivy-lsp checkout on disk; a single red in `tests/test_workspace_detection.py` is re-run before believed; `tests/test_stale_pids.py` and `tests/test_cleanup_ivy_lsp.py` need `ps` and fail under the sandbox by design.
- Formatters for ivy-lsp are the pyenv shims `black`, `isort`, `ruff` at 88 columns (pre-commit runs them on commit). Never run bare `black` in the plugin. Google docstrings on public functions; comments only for a non-obvious WHY; no backward-compatibility shims; no new event types (`_VALID_EVENT_TYPES`, `_EVENT_PAYLOAD_SCHEMA`, `_OPEN_PAYLOAD_TYPES` untouched in both repos).
- Payloads carry exactly `status` and `isolate` (D5: no `duration_s`, no `cycle`). `isolate` is always `entry["name"]` from `parse_check_results`, never a file path.
- Never edit `rfc4271_requirements.yaml` / `rfc9000_requirements.yaml`; never touch a live `.panther-ivy/` journal except through the tools; never run `panther_builder.py package-dev`/`clean` or `panther docs build`.
- No agent edits `CLAUDE.md`. No MCP/LSP restart: a fresh Claude Code session is the only restart, run by the user.
- Deviation log: `docs/superpowers/plans/2026-09-05-ivy-verify-result-deviations.md` beside this plan, one numbered entry per deviation (what the plan said / what the code showed / what was done), committed with the task that produced it.
- Every commit message ends with the trailer line `Claude-Session: https://claude.ai/code/session_01W5jEEpe2aSZXgaRBj32Wda`.

---

## File Structure

ivy-lsp:
- Create `ivy_lsp/mcp/tools/verify_journal.py` — pure event derivation (`verify_result_events`) and the writer (`journal_verify_result`). One responsibility: turn a verify result into journal entries and append them safely.
- Modify `ivy_lsp/mcp/tools/workflow_state.py` — extract `_append_journal_entries` from `_handle_append_journal` (`:696-724` at `029729c`); handler behaviour unchanged.
- Modify `ivy_lsp/mcp/tools/verification.py` — call the writer at the single post-run point inside `ivy_verify` (`:229-232`; the identical four lines at `:387-390` belong to `ivy_compile` and stay untouched); fix the docstring's non-existent `status` key (`:50`).
- Modify `ivy_lsp/mcp/tools/formatters/verification.py` — render `warnings` in `_format_ivy_verify` (before its `return` at `:68`).
- Create `tests/test_verify_journal.py` — table tests for the derivation; filesystem tests for the writer and the batch helper.
- Modify `tests/test_tools_verification.py` — one handler-level test (journal written once; cache hit writes nothing).
- Modify `tests/test_formatters.py` — one `TestVerifyFormatter` case for the warnings section.
- Create `docs/superpowers/plans/2026-09-05-ivy-verify-result-deviations.md` — when the first deviation occurs.

plugin (Task 5 only):
- Modify `skills/refine-ops/SKILL.md:122-147` — replace the model-instructed producer block.
- Modify `.claude/rules/journaling-contract.md` §3 `verify_result` row — writer column.

---

### Task 0: Precondition and baselines

**Files:**
- Read only. Baseline artifacts under `.superpowers/sdd/2026-09-05-ivy-verify-result/` in the ivy-lsp root (gitignored).

**Interfaces:**
- Produces: `baseline-ivy-lsp-failing-names.txt`, `baseline-plugin-failing-names.txt`, a ledger `progress.md` whose first line is `# SDD ledger — plan: docs/superpowers/plans/2026-09-05-ivy-verify-result.md`.

- [ ] **Step 1: Confirm the checkouts and the prerequisite**

Run, each as its own command:
`git -C <ivy-lsp root> branch --show-current` → `release/v0.12.0-package-redesign-and-workspace-features`
`git -C <ivy-lsp root> log -1 --format='%h %s'` → `d6b2131` or a descendant
`git -C <ivy-lsp root> status --short` → only ` M test.ivy`
`git -C <plugin repo root> branch --show-current` → `fix/nct-validate-ground-truth-and-scoping-docs`
`git -C <plugin repo root> log --oneline -1 980f01f` → present (B3 landed; Task S landed)
`git -C <plugin repo root> status --short` → only ` M plugins/panther-ivy-plugin/.lsp.json`
Anything else modified or untracked: stop and report; do not continue.

- [ ] **Step 2: Confirm the anchors by symbol**

Run from the ivy-lsp root:
`grep -n "def _handle_append_journal\|with journal_lock(_journal_file(state_path))\|def _rotate_journal" ivy_lsp/mcp/tools/workflow_state.py`
Expected three hits (at `029729c`: 612, 702, 739). `grep -n "inject_scope_metadata(result, scope, _resolved_scope)" ivy_lsp/mcp/tools/verification.py` → two hits (229 inside `ivy_verify`, 387 inside `ivy_compile`). `grep -n "isolate_summary = \[" ivy_lsp/infra/utils/ivy_output.py` → one hit (275). If a line moved, note the new number in the ledger; if a symbol is gone, stop and report.

- [ ] **Step 3: ivy-lsp baseline**

From the ivy-lsp root: `rm -f .coverage`, then `python3 -m pytest -p no:cacheprovider -q -rfE 2>&1 | tee .superpowers/sdd/2026-09-05-ivy-verify-result/baseline-ivy-lsp.log | tail -20` with the Bash sandbox OFF (the suite reaches `ProcessPoolExecutor`). About four minutes. Save every `FAILED`/`ERROR` name to `baseline-ivy-lsp-failing-names.txt` with the command, interpreter and sandbox state in a header comment.

- [ ] **Step 4: plugin baseline**

From the plugin root: `python3 -m pytest -p no:cacheprovider -q -rfE 2>&1 | tail -20` (sandboxed is fine). Save failing names to `baseline-plugin-failing-names.txt`. Expected under the sandbox: the three `tests/test_stale_pids.py::test_phase_two_*`, `tests/test_hook_utils.py::TestHealthPidDirEnvVar::test_pid_dir_env_override_is_honoured`, and six `tests/test_cleanup_ivy_lsp.py` names — all `ps` artifacts; anything else is recorded as-is.

- [ ] **Step 5: Ledger**

Write `progress.md` with the identity line, both HEADs, the anchor check results, and the baseline summary lines. No commit (gitignored).

---

### Task 1: Pure event derivation

**Files:**
- Create: `ivy_lsp/mcp/tools/verify_journal.py`
- Create: `tests/test_verify_journal.py`

**Interfaces:**
- Produces: `verify_result_events(result: dict, requested_isolate: str | None) -> list[dict]` — each element `{"status": "PASS" | "FAIL" | "NOT_RUN", "isolate": str}`; module constant `EVENT_TYPE = "verify_result"`. Task 3 adds the writer to the same module.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_verify_journal.py`:

```python
"""Tests for the deterministic verify_result producer (spec 2026-09-05)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

IVY_ROOT = Path(__file__).resolve().parent.parent
if str(IVY_ROOT) not in sys.path:
    sys.path.insert(0, str(IVY_ROOT))

from ivy_lsp.mcp.tools.verify_journal import verify_result_events  # noqa: E402


def _result(summary: list[dict], *, timed_out: bool = False) -> dict:
    failed = sum(e.get("failed", 0) for e in summary)
    result = {
        "success": failed == 0 and not timed_out,
        "check_results": {
            "total": sum(e.get("passed", 0) + e.get("failed", 0) for e in summary),
            "passed": sum(e.get("passed", 0) for e in summary),
            "failed": failed,
            "isolate_summary": summary,
            "failed_checks": [],
        },
        "duration_seconds": 1.5,
    }
    if timed_out:
        result["timed_out"] = True
    return result


def test_all_pass_yields_one_pass_per_isolate() -> None:
    summary = [
        {"name": "iso_a", "passed": 3, "failed": 0, "by_type": {}},
        {"name": "iso_b", "passed": 1, "failed": 0, "by_type": {}},
    ]
    assert verify_result_events(_result(summary), None) == [
        {"status": "PASS", "isolate": "iso_a"},
        {"status": "PASS", "isolate": "iso_b"},
    ]


def test_failed_isolate_yields_fail_others_pass() -> None:
    summary = [
        {"name": "iso_a", "passed": 3, "failed": 0, "by_type": {}},
        {"name": "iso_b", "passed": 0, "failed": 2, "by_type": {}},
    ]
    assert verify_result_events(_result(summary), None) == [
        {"status": "PASS", "isolate": "iso_a"},
        {"status": "FAIL", "isolate": "iso_b"},
    ]


def test_empty_summary_yields_nothing() -> None:
    assert verify_result_events(_result([]), None) == []


def test_missing_check_results_yields_nothing() -> None:
    assert verify_result_events({"success": False, "error_summary": "boom"}, None) == []


def test_timeout_with_requested_isolate_yields_one_not_run() -> None:
    result = _result([], timed_out=True)
    assert verify_result_events(result, "iso_a") == [
        {"status": "NOT_RUN", "isolate": "iso_a"}
    ]


def test_timeout_without_requested_isolate_yields_nothing() -> None:
    assert verify_result_events(_result([], timed_out=True), None) == []


def test_timeout_ignores_partial_summary() -> None:
    """A PASS derived from partial output would close an open counterexample falsely."""
    partial = [{"name": "iso_a", "passed": 1, "failed": 0, "by_type": {}}]
    assert verify_result_events(_result(partial, timed_out=True), "iso_a") == [
        {"status": "NOT_RUN", "isolate": "iso_a"}
    ]
    assert verify_result_events(_result(partial, timed_out=True), None) == []


def test_entry_without_name_is_skipped() -> None:
    summary = [{"passed": 1, "failed": 0, "by_type": {}}]
    assert verify_result_events(_result(summary), None) == []
```

- [ ] **Step 2: Run the tests to verify they fail**

Run from the ivy-lsp root: `rm -f .coverage` then `python3 -m pytest -p no:cacheprovider -q tests/test_verify_journal.py`
Expected: collection error `ModuleNotFoundError: No module named 'ivy_lsp.mcp.tools.verify_journal'`. Paste the line into the report.

- [ ] **Step 3: Write the module**

Create `ivy_lsp/mcp/tools/verify_journal.py`:

```python
"""Deterministic ``verify_result`` journal producer for ``ivy_verify``.

Derives one event per isolate from a completed ``ivy_check`` run and, in
Task 3, appends them to the protocol's workflow journal under one lock. The
plugin's journaling contract (§3) fixes the payload to ``status`` and
``isolate``; this module is the event's only code producer.
"""

from __future__ import annotations

EVENT_TYPE = "verify_result"


def verify_result_events(result: dict, requested_isolate: str | None) -> list[dict]:
    """Derive ``verify_result`` payloads from an ``ivy_verify`` result dict.

    Args:
        result: The dict ``ivy_verify`` returns before formatting
            (``ivy_lsp/core/verification.py::run_ivy_check`` shape).
        requested_isolate: The run's ``isolate=`` argument, if any.

    Returns:
        One ``{"status", "isolate"}`` payload per isolate the run checked,
        in ``isolate_summary`` order; a single ``NOT_RUN`` for
        ``requested_isolate`` when the run timed out; an empty list when
        nothing was verified. A timed-out run's partial summary is never
        used: a PASS derived from partial output would close an open
        counterexample falsely.
    """
    if result.get("timed_out"):
        if requested_isolate:
            return [{"status": "NOT_RUN", "isolate": requested_isolate}]
        return []
    summary = (result.get("check_results") or {}).get("isolate_summary") or []
    events: list[dict] = []
    for entry in summary:
        name = entry.get("name")
        if not name:
            continue
        status = "FAIL" if entry.get("failed", 0) > 0 else "PASS"
        events.append({"status": status, "isolate": name})
    return events
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python3 -m pytest -p no:cacheprovider -q tests/test_verify_journal.py`
Expected: `8 passed`.

- [ ] **Step 5: Commit**

`git -C <ivy-lsp root> status --short` → ` M test.ivy` plus the two new files. Then:
`git -C <ivy-lsp root> add ivy_lsp/mcp/tools/verify_journal.py tests/test_verify_journal.py`
Commit message (via `-F` file):
```
feat(journal): derive verify_result events from an ivy_verify result

One PASS or FAIL per isolate_summary entry, a single NOT_RUN for the
requested isolate on timeout, nothing otherwise. Pure function; the
writer follows in the next commit.

Claude-Session: https://claude.ai/code/session_01W5jEEpe2aSZXgaRBj32Wda
```
Pre-commit runs black/isort/ruff; if it reformats, re-stage the same two paths and commit again.

---

### Task 2: Batch append helper in `workflow_state.py`

**Files:**
- Modify: `ivy_lsp/mcp/tools/workflow_state.py:696-724` (the critical section of `_handle_append_journal`) and add `_append_journal_entries` directly above `_rotate_journal` (`:739`).
- Test: `tests/test_verify_journal.py` (append a batch test); existing `tests/test_tool_workflow_state.py` and `tests/test_mcp_journal_payload_validation.py` must stay green unchanged.

**Interfaces:**
- Produces: `_append_journal_entries(state_path: str, new_entries: list[dict], warnings: list[str]) -> tuple[int, bool]` — appends under one `journal_lock`, returns `(journal_size_after, rotated)`; entries are complete envelopes (`ts`, `type`, `workflow`, `phase`, `payload`, `event_id`). Task 3 consumes it.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_verify_journal.py`:

```python
import os
import yaml
from unittest.mock import patch


def _state_dir(tmp_path: Path, protocol: str = "bgp") -> str:
    state = tmp_path / "protocol-testing" / protocol / ".panther-ivy"
    state.mkdir(parents=True)
    return str(state)


def _entry(status: str, isolate: str) -> dict:
    return {
        "ts": "2026-09-05T00:00:00+00:00",
        "type": "verify_result",
        "workflow": "refine",
        "phase": "verify",
        "payload": {"status": status, "isolate": isolate},
        "event_id": f"id-{isolate}",
    }


def test_append_journal_entries_writes_batch_under_one_lock(tmp_path: Path) -> None:
    from ivy_lsp.mcp.tools import workflow_state

    state_path = _state_dir(tmp_path)
    lock_calls: list[str] = []
    real_lock = workflow_state.journal_lock

    def counting_lock(journal_path: str):
        lock_calls.append(journal_path)
        return real_lock(journal_path)

    warnings: list[str] = []
    with patch.object(workflow_state, "journal_lock", counting_lock):
        size, rotated = workflow_state._append_journal_entries(
            state_path,
            [_entry("PASS", "iso_a"), _entry("FAIL", "iso_b"), _entry("PASS", "iso_c")],
            warnings,
        )

    assert (size, rotated) == (3, False)
    assert warnings == []
    assert lock_calls == [os.path.join(state_path, "workflow-journal.yaml")]
    with open(os.path.join(state_path, "workflow-journal.yaml")) as f:
        entries = yaml.safe_load(f)
    assert [e["payload"]["isolate"] for e in entries] == ["iso_a", "iso_b", "iso_c"]


def test_append_journal_entries_rotates_past_200(tmp_path: Path) -> None:
    from ivy_lsp.mcp.tools import workflow_state

    state_path = _state_dir(tmp_path)
    warnings: list[str] = []
    workflow_state._append_journal_entries(
        state_path, [_entry("PASS", f"iso_{i}") for i in range(199)], warnings
    )
    size, rotated = workflow_state._append_journal_entries(
        state_path, [_entry("PASS", "iso_x"), _entry("PASS", "iso_y")], warnings
    )
    assert rotated is True
    assert size == 101
    assert os.path.isdir(os.path.join(state_path, "journal-archive"))
```

Verify the exact loader the journal uses before relying on `yaml.safe_load` here: `grep -n "def _load_entries" -A12 ivy_lsp/mcp/tools/workflow_state.py`. If the journal file is a YAML list of dicts (it is at `029729c`), the assertion stands; if it is wrapped in a mapping, read the entries through `workflow_state._read_journal(state_path)` instead and record the swap in the deviation log.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python3 -m pytest -p no:cacheprovider -q tests/test_verify_journal.py -k append_journal_entries`
Expected: `AttributeError: module 'ivy_lsp.mcp.tools.workflow_state' has no attribute '_append_journal_entries'` (2 failed).

- [ ] **Step 3: Extract the helper**

In `ivy_lsp/mcp/tools/workflow_state.py`, add directly above `def _rotate_journal(`:

```python
def _append_journal_entries(
    state_path: str, new_entries: list[dict], warnings: list[str]
) -> tuple[int, bool]:
    """Append complete journal envelopes under one lock; return (size, rotated).

    One critical section spans read, write and rotate: a plugin hook
    appending between the read and the write would be silently dropped, and
    one landing mid-rotation would be archived and truncated in one step.
    ``journal_lock`` is not re-entrant, so ``_rotate_journal`` must not take it.

    Args:
        state_path: The protocol's ``.panther-ivy`` directory.
        new_entries: Envelopes with ``ts``, ``type``, ``workflow``, ``phase``,
            ``payload`` and ``event_id`` already set.
        warnings: Collector for quarantine and rotation warnings.

    Returns:
        The journal size after the write (post-rotation when it ran) and
        whether rotation ran.
    """
    rotated = False
    with journal_lock(_journal_file(state_path)):
        entries = _load_or_quarantine(state_path, warnings)
        entries.extend(new_entries)
        _write_journal(state_path, entries)
        journal_size = len(entries)
        if journal_size > 200:
            rotated = _rotate_journal(state_path, entries, warnings)
            if rotated:
                journal_size -= journal_size // 2
    return journal_size, rotated
```

Then replace, inside `_handle_append_journal`, the block from `ts = datetime.now(timezone.utc).isoformat()` through the end of the `with journal_lock(...)` block (`:696-724` at `029729c`; the four-line comment about the critical section moves into the helper's docstring above) with:

```python
    ts = datetime.now(timezone.utc).isoformat()
    # event_id mirrors hooks/scripts/lib/workflow_state/schema.py::new_event_id.
    # Deliberately duplicated rather than shared: separate packages, separate
    # processes. Cross-repo agreement is enforced by the plugin's
    # tests/test_event_types_parity.py envelope check.
    entry = {
        "ts": ts,
        "type": event_type,
        "workflow": workflow,
        "phase": phase,
        "payload": payload,
        "event_id": uuid4().hex[:12],
    }
    journal_size, rotated = _append_journal_entries(state_path, [entry], warnings)
```

The response dict below it (`success`, `protocol_dir`, `ts`, `journal_size`, `rotated`, `warnings`) is unchanged. Update `_rotate_journal`'s docstring sentence "its only caller, `_handle_append_journal`" to name `_append_journal_entries`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python3 -m pytest -p no:cacheprovider -q tests/test_verify_journal.py tests/test_tool_workflow_state.py tests/test_mcp_journal_payload_validation.py tests/test_journal_integrity.py tests/test_journal_cross_process_locking.py`
Expected: all pass; the two existing rotation tests in `test_tool_workflow_state.py` (`journal_size == 101`, `rotated is True`) unchanged. `test_journal_cross_process_locking.py` spawns processes: run it with the sandbox OFF if it fails sandboxed, and say so.

- [ ] **Step 5: Commit**

`git -C <ivy-lsp root> status --short` (only `test.ivy` foreign), then
`git -C <ivy-lsp root> add ivy_lsp/mcp/tools/workflow_state.py tests/test_verify_journal.py`
```
refactor(journal): extract the locked batch append from _handle_append_journal

_append_journal_entries takes one lock for any number of envelopes and
returns the post-write size and rotation flag; the append_journal action
now builds one envelope and calls it. Response shape unchanged.

Claude-Session: https://claude.ai/code/session_01W5jEEpe2aSZXgaRBj32Wda
```

---

### Task 3: The writer `journal_verify_result`

**Files:**
- Modify: `ivy_lsp/mcp/tools/verify_journal.py` (add the writer)
- Test: `tests/test_verify_journal.py`

**Interfaces:**
- Consumes: `verify_result_events` (Task 1); `_append_journal_entries`, `_resolve_protocol_dir(ctx, protocol)`, `_state_dir(protocol_dir)`, `_read_active_state(state_path)` from `workflow_state`; `resolve_effective_protocol(protocol, test_file, workspace_ctx)` from `_helpers` — its third argument is `ctx.workspace_context` (the object carrying `protocol_indexes`), not `ctx.active_workspace`.
- Produces: `journal_verify_result(ctx: Any, relative_path: str, requested_isolate: str | None, result: dict) -> list[str]` — returns warning strings (empty when events were written); never raises. Task 4 consumes it. Exact warning texts:
  - `verify_result not journalled: nothing verified (timed out, no isolate requested)`
  - `verify_result not journalled: isolate_summary is empty`
  - `verify_result not journalled: no protocol resolved for <relative_path>`
  - `verify_result not journalled: no active workflow for protocol <name>`
  - `verify_result not journalled: <ExceptionType>: <message>`

  (The first text is a refinement of the spec §3.1 list, which named only the empty-summary case; it is deviation entry 10 in the log: D2 distinguishes the two.)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_verify_journal.py`:

```python
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import MagicMock

from ivy_lsp.mcp.tools.verify_journal import journal_verify_result  # noqa: E402


@dataclass
class _Ctx:
    """Minimal ToolContext stand-in (mirrors tests/test_mcp_journal_payload_validation.py)."""

    root: str
    active_workspace: Any = None
    include_resolver: Any = field(default_factory=MagicMock)


def _activate(state_path: str, workflow: str = "refine", phase: str = "verify") -> None:
    with open(os.path.join(state_path, "active-workflow"), "w") as f:
        yaml.safe_dump({"workflow": workflow, "phase": phase}, f)


def _journal_entries(state_path: str) -> list[dict]:
    path = os.path.join(state_path, "workflow-journal.yaml")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return yaml.safe_load(f) or []


_TWO_ISOLATES = [
    {"name": "iso_a", "passed": 2, "failed": 0, "by_type": {}},
    {"name": "iso_b", "passed": 0, "failed": 1, "by_type": {}},
]


def test_writer_appends_one_event_per_isolate_with_workflow_and_phase(tmp_path: Path) -> None:
    from ivy_lsp.mcp.tools import workflow_state

    state_path = _state_dir(tmp_path)
    _activate(state_path)
    lock_calls: list[str] = []
    real_lock = workflow_state.journal_lock

    def counting_lock(journal_path: str):
        lock_calls.append(journal_path)
        return real_lock(journal_path)

    with patch.object(workflow_state, "journal_lock", counting_lock):
        warnings = journal_verify_result(
            _Ctx(root=str(tmp_path)),
            "protocol-testing/bgp/bgp_tests/x.ivy",
            None,
            _result(_TWO_ISOLATES),
        )

    assert warnings == []
    assert len(lock_calls) == 1
    entries = _journal_entries(state_path)
    assert [(e["type"], e["workflow"], e["phase"], e["payload"]) for e in entries] == [
        ("verify_result", "refine", "verify", {"status": "PASS", "isolate": "iso_a"}),
        ("verify_result", "refine", "verify", {"status": "FAIL", "isolate": "iso_b"}),
    ]
    assert len({e["event_id"] for e in entries}) == 2
    assert all(len(e["event_id"]) == 12 for e in entries)


def test_writer_without_active_workflow_writes_nothing_and_warns(tmp_path: Path) -> None:
    state_path = _state_dir(tmp_path)
    warnings = journal_verify_result(
        _Ctx(root=str(tmp_path)),
        "protocol-testing/bgp/bgp_tests/x.ivy",
        None,
        _result(_TWO_ISOLATES),
    )
    assert warnings == ["verify_result not journalled: no active workflow for protocol bgp"]
    assert _journal_entries(state_path) == []


def test_writer_with_unresolvable_protocol_warns(tmp_path: Path) -> None:
    (tmp_path / "protocol-testing").mkdir()
    warnings = journal_verify_result(
        _Ctx(root=str(tmp_path)), "scratch/x.ivy", None, _result(_TWO_ISOLATES)
    )
    assert warnings == ["verify_result not journalled: no protocol resolved for scratch/x.ivy"]


def test_writer_empty_summary_warns_without_touching_journal(tmp_path: Path) -> None:
    state_path = _state_dir(tmp_path)
    _activate(state_path)
    warnings = journal_verify_result(
        _Ctx(root=str(tmp_path)), "protocol-testing/bgp/x.ivy", None, _result([])
    )
    assert warnings == ["verify_result not journalled: isolate_summary is empty"]
    assert _journal_entries(state_path) == []


def test_writer_timeout_without_isolate_warns(tmp_path: Path) -> None:
    state_path = _state_dir(tmp_path)
    _activate(state_path)
    warnings = journal_verify_result(
        _Ctx(root=str(tmp_path)),
        "protocol-testing/bgp/x.ivy",
        None,
        _result([], timed_out=True),
    )
    assert warnings == [
        "verify_result not journalled: nothing verified "
        "(timed out, no isolate requested)"
    ]
    assert _journal_entries(state_path) == []


def test_writer_timeout_with_isolate_writes_not_run(tmp_path: Path) -> None:
    state_path = _state_dir(tmp_path)
    _activate(state_path)
    warnings = journal_verify_result(
        _Ctx(root=str(tmp_path)),
        "protocol-testing/bgp/x.ivy",
        "iso_a",
        _result([], timed_out=True),
    )
    assert warnings == []
    assert [e["payload"] for e in _journal_entries(state_path)] == [
        {"status": "NOT_RUN", "isolate": "iso_a"}
    ]


def test_writer_quarantines_unreadable_journal(tmp_path: Path) -> None:
    state_path = _state_dir(tmp_path)
    _activate(state_path)
    with open(os.path.join(state_path, "workflow-journal.yaml"), "w") as f:
        f.write("not: [a list\n")
    warnings = journal_verify_result(
        _Ctx(root=str(tmp_path)), "protocol-testing/bgp/x.ivy", None, _result(_TWO_ISOLATES)
    )
    assert any("started a fresh journal" in w for w in warnings), warnings
    assert len(_journal_entries(state_path)) == 2
    quarantined = [
        p for p in os.listdir(state_path)
        if p.startswith("workflow-journal.yaml.corrupt-")
    ]
    assert len(quarantined) == 1, os.listdir(state_path)


def test_writer_does_not_create_state_dir_when_no_workflow(tmp_path: Path) -> None:
    proto = tmp_path / "protocol-testing" / "bgp"
    proto.mkdir(parents=True)
    warnings = journal_verify_result(
        _Ctx(root=str(tmp_path)), "protocol-testing/bgp/x.ivy", None, _result(_TWO_ISOLATES)
    )
    assert warnings == ["verify_result not journalled: no active workflow for protocol bgp"]
    assert not (proto / ".panther-ivy").exists()


def test_writer_never_raises(tmp_path: Path) -> None:
    from ivy_lsp.mcp.tools import verify_journal

    state_path = _state_dir(tmp_path)
    _activate(state_path)
    with patch.object(
        verify_journal, "_append_journal_entries", side_effect=OSError("disk full")
    ):
        warnings = journal_verify_result(
            _Ctx(root=str(tmp_path)), "protocol-testing/bgp/x.ivy", None, _result(_TWO_ISOLATES)
        )
    assert warnings == ["verify_result not journalled: OSError: disk full"]
```

The quarantine wording and filename come from `_load_or_quarantine` (`workflow_state.py:295-323`): the warning is `[ivy-journal] <exc>; moved to workflow-journal.yaml.corrupt-<UTC stamp> and started a fresh journal -- recover it by hand`, and the lock file `workflow-journal.yaml.lock` always exists beside the journal, which is why the assertion matches the `.corrupt-` prefix and not a bare `workflow-journal` prefix.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python3 -m pytest -p no:cacheprovider -q tests/test_verify_journal.py -k writer`
Expected: `ImportError: cannot import name 'journal_verify_result'` (collection error for the module).

- [ ] **Step 3: Write the writer**

Append to `ivy_lsp/mcp/tools/verify_journal.py` (extend the imports at the top accordingly):

```python
import logging
import os
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from ivy_lsp.mcp.tools._helpers import resolve_effective_protocol
from ivy_lsp.mcp.tools.workflow_state import (
    _append_journal_entries,
    _read_active_state,
    _resolve_protocol_dir,
    _state_dir,
)

logger = logging.getLogger(__name__)

_NOT_JOURNALLED = "verify_result not journalled: "


def journal_verify_result(
    ctx: Any, relative_path: str, requested_isolate: str | None, result: dict
) -> list[str]:
    """Append the run's ``verify_result`` events when a workflow is active.

    Args:
        ctx: The MCP ToolContext (``root``, ``active_workspace``).
        relative_path: The verified file, workspace-relative.
        requested_isolate: The run's ``isolate=`` argument, if any.
        result: The dict ``ivy_verify`` is about to return.

    Returns:
        Warnings explaining why nothing (or less) was journalled; empty when
        every event was written. Never raises: a journaling failure must not
        turn a completed verification into a tool error.
    """
    try:
        return _journal(ctx, relative_path, requested_isolate, result)
    except Exception as exc:  # noqa: BLE001
        logger.warning("%s%s: %s", _NOT_JOURNALLED, type(exc).__name__, exc)
        return [f"{_NOT_JOURNALLED}{type(exc).__name__}: {exc}"]


def _journal(
    ctx: Any, relative_path: str, requested_isolate: str | None, result: dict
) -> list[str]:
    events = verify_result_events(result, requested_isolate)
    if not events:
        if result.get("timed_out"):
            return [
                f"{_NOT_JOURNALLED}nothing verified "
                "(timed out, no isolate requested)"
            ]
        return [f"{_NOT_JOURNALLED}isolate_summary is empty"]

    # resolve_effective_protocol's third argument is the WorkspaceContext
    # (it reads .protocol_indexes), not ActiveWorkspace -- see traceability.py:85.
    protocol = resolve_effective_protocol(
        None, relative_path, getattr(ctx, "workspace_context", None)
    )
    protocol_dir = _resolve_protocol_dir(ctx, protocol)
    if protocol_dir is None:
        return [f"{_NOT_JOURNALLED}no protocol resolved for {relative_path}"]

    # _state_dir, not _ensure_state_dir: an ad-hoc verify outside a workflow
    # must not leave a .panther-ivy/ behind. The directory exists whenever an
    # active-workflow file does.
    state_path = _state_dir(protocol_dir)
    active = _read_active_state(state_path)
    if active is None:
        name = protocol or os.path.basename(protocol_dir)
        return [f"{_NOT_JOURNALLED}no active workflow for protocol {name}"]

    ts = datetime.now(timezone.utc).isoformat()
    entries = [
        {
            "ts": ts,
            "type": EVENT_TYPE,
            "workflow": active.get("workflow"),
            "phase": active.get("phase"),
            "payload": payload,
            "event_id": uuid4().hex[:12],
        }
        for payload in events
    ]
    warnings: list[str] = []
    _append_journal_entries(state_path, entries, warnings)
    logger.info(
        "verify_result: %d event(s) appended for %s", len(entries), protocol_dir
    )
    return warnings
```

`ivy_lsp/mcp/tools/__init__.py` imports `verification` and `workflow_state` at its bottom (`:820-830`), after `error_response`/`safe_tool` are defined, so `verify_journal` importing `workflow_state` and `_helpers` at module level creates no cycle (verified by review 2026-09-05). Do not move the imports into `_journal`: `test_writer_never_raises` patches `verify_journal._append_journal_entries` and needs the module-level name.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python3 -m pytest -p no:cacheprovider -q tests/test_verify_journal.py`
Expected: all pass (8 derivation + 2 batch + 9 writer = 19).

- [ ] **Step 5: Commit**

`git -C <ivy-lsp root> status --short`, then
`git -C <ivy-lsp root> add ivy_lsp/mcp/tools/verify_journal.py tests/test_verify_journal.py docs/superpowers/plans/2026-09-05-ivy-verify-result-deviations.md` (the log exists from deviation entry 1; use `add -f` for the docs path — `docs/superpowers/` is gitignored but tracked).
```
feat(journal): write verify_result events from ivy_verify under one lock

journal_verify_result resolves the protocol from the verified path,
requires an active workflow, and appends every isolate's event in one
critical section. It never raises; every reason for not writing comes
back as a warning for the tool response.

Claude-Session: https://claude.ai/code/session_01W5jEEpe2aSZXgaRBj32Wda
```

---

### Task 4: Wire into `ivy_verify` and render warnings

**Files:**
- Modify: `ivy_lsp/mcp/tools/verification.py:50` (docstring) and `:229-232` (the post-run return inside `ivy_verify` only)
- Modify: `ivy_lsp/mcp/tools/formatters/verification.py:60-68` (`_format_ivy_verify` tail)
- Test: `tests/test_tools_verification.py` (new class), `tests/test_formatters.py` (`TestVerifyFormatter`)

**Interfaces:**
- Consumes: `journal_verify_result` (Task 3).
- Produces: `ivy_verify` results carry `warnings: list[str]` whenever the writer returned any; formatted markdown gains a `### Warnings` section.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_tools_verification.py` (`json`, `AsyncMock`, `patch`, `get_mcp_app`, `extract_text` and `pytest` are already imported there; add `import yaml` at the top — it is not imported yet):

```python
def _verify_result(summary):
    failed = sum(e["failed"] for e in summary)
    return {
        "success": failed == 0,
        "diagnostics": [],
        "diagnostic_count": 0,
        "error_summary": "",
        "check_results": {
            "total": sum(e["passed"] + e["failed"] for e in summary),
            "passed": sum(e["passed"] for e in summary),
            "failed": failed,
            "isolate_summary": summary,
            "failed_checks": [],
        },
        "raw_output": "",
        "duration_seconds": 0.5,
    }


class TestVerifyJournalsResult:
    def _workspace(self, tmp_path, active: bool):
        proto = tmp_path / "protocol-testing" / "bgp"
        (proto / "bgp_tests").mkdir(parents=True)
        (proto / "bgp_tests" / "t.ivy").write_text("#lang ivy1.7\n\ntype cid\n")
        state = proto / ".panther-ivy"
        state.mkdir()
        if active:
            (state / "active-workflow").write_text("workflow: refine\nphase: verify\n")
        return state

    @pytest.mark.asyncio
    async def test_completed_run_journals_once_and_cache_hit_journals_nothing(self, tmp_path):
        state = self._workspace(tmp_path, active=True)
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        summary = [
            {"name": "iso_a", "passed": 1, "failed": 0, "by_type": {}},
            {"name": "iso_b", "passed": 0, "failed": 1, "by_type": {}},
        ]
        with patch(
            "ivy_lsp.mcp.tools.verification.shared_ivy_check",
            new_callable=AsyncMock,
            return_value=_verify_result(summary),
        ):
            first = json.loads(extract_text(await mcp.call_tool(
                "ivy_verify", {"relative_path": "protocol-testing/bgp/bgp_tests/t.ivy"}
            )))
            second = json.loads(extract_text(await mcp.call_tool(
                "ivy_verify",
                {"relative_path": "protocol-testing/bgp/bgp_tests/t.ivy", "use_cache": True},
            )))
        assert "warnings" not in first or first["warnings"] == []
        assert second.get("cached") is True
        with open(state / "workflow-journal.yaml") as f:
            entries = yaml.safe_load(f)
        assert [e["payload"] for e in entries] == [
            {"status": "PASS", "isolate": "iso_a"},
            {"status": "FAIL", "isolate": "iso_b"},
        ]

    @pytest.mark.asyncio
    async def test_no_active_workflow_yields_warning_and_no_journal(self, tmp_path):
        state = self._workspace(tmp_path, active=False)
        mcp = get_mcp_app(workspace_root=str(tmp_path))
        summary = [{"name": "iso_a", "passed": 1, "failed": 0, "by_type": {}}]
        with patch(
            "ivy_lsp.mcp.tools.verification.shared_ivy_check",
            new_callable=AsyncMock,
            return_value=_verify_result(summary),
        ):
            data = json.loads(extract_text(await mcp.call_tool(
                "ivy_verify", {"relative_path": "protocol-testing/bgp/bgp_tests/t.ivy"}
            )))
        assert data["warnings"] == [
            "verify_result not journalled: no active workflow for protocol bgp"
        ]
        assert not (state / "workflow-journal.yaml").exists()
```

The cache assertions hold at `029729c`: Phase 3 (`verification.py:184-198`) populates `_verify_cache` even when the first call used `use_cache=False`, `cache_is_fresh` is mtime-only and `t.ivy` has no includes, so the second call with `use_cache=True` early-returns at `:118-123` with `cached: True` and never reaches the producer. `IVY_LSP_RAW_JSON=1` (set by `tests/conftest.py` for every module except `test_formatters`) makes `_format_result` return the raw dict before its `success` check (`__init__.py:365`), so `json.loads(extract_text(first))` works although `first["success"]` is False.

Add to `tests/test_formatters.py` inside `class TestVerifyFormatter`:

```python
    def test_warnings_section(self):
        md = format_tool_result(
            "ivy_verify",
            {
                "success": True,
                "duration_seconds": 1.0,
                "diagnostics": [],
                "warnings": [
                    "verify_result not journalled: no active workflow for protocol bgp"
                ],
            },
        )
        assert "### Warnings" in md
        assert "- verify_result not journalled: no active workflow for protocol bgp" in md
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python3 -m pytest -p no:cacheprovider -q tests/test_tools_verification.py -k VerifyJournalsResult tests/test_formatters.py -k warnings_section`
Expected: the journal test fails with `FileNotFoundError: .../workflow-journal.yaml` (nothing journalled yet), the no-active-workflow test with `KeyError: 'warnings'`, the formatter test with `assert '### Warnings' in md` failing.

- [ ] **Step 3: Wire the producer and the formatter**

In `ivy_lsp/mcp/tools/verification.py`, replace the return lines of **`ivy_verify`** (`:229-232`, the first occurrence, immediately after the `max_raw` truncation block at `:218-227`; the identical four lines at `:387-390` are `ivy_compile`'s and must not change — use an Edit anchored with the preceding `max_raw` context, never a global replace):

```python
            inject_scope_metadata(result, scope, _resolved_scope)

            _tt[0] = result
            return _tt[0]
```
with
```python
            inject_scope_metadata(result, scope, _resolved_scope)

            from ivy_lsp.mcp.tools.verify_journal import journal_verify_result

            journal_warnings = journal_verify_result(ctx, relative_path, isolate, result)
            if journal_warnings:
                result.setdefault("warnings", []).extend(journal_warnings)

            _tt[0] = result
            return _tt[0]
```
(The local import matches the file's existing `from ivy_lsp.infra.config import get_config` pattern at `:218`; a module-level import would also be cycle-free, the local one keeps the handler's imports where its siblings are.) The two cached early returns at `:120-123` and `:145-151` stay untouched.

In the same file, change the docstring line `Returns: {file, status: OK|FAIL, diagnostics: [...], cached: bool, duration_s — wall-clock seconds}` (`:50`) to `Returns: {success: bool, diagnostics: [{file, line, severity, message}], check_results, cached: bool, duration_seconds, warnings: [str] when the run could not be journalled}`.

In `ivy_lsp/mcp/tools/formatters/verification.py`, inside `_format_ivy_verify` immediately before its `return "\n".join(parts)`:

```python
    warnings = data.get("warnings", [])
    if warnings:
        parts.append("")
        parts.append(_section("Warnings"))
        for w in warnings:
            parts.append(f"- {w}")
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python3 -m pytest -p no:cacheprovider -q tests/test_tools_verification.py tests/test_formatters.py tests/test_verify_journal.py tests/test_mcp_verification_wiring.py tests/test_formatter_dispatch_integration.py`
Expected: all pass.

- [ ] **Step 5: Full ivy-lsp suite**

`rm -f .coverage` then `python3 -m pytest -p no:cacheprovider -q -rfE 2>&1 | tail -20` with the sandbox OFF. Compare failing names to `baseline-ivy-lsp-failing-names.txt`; any new name is reported, never skipped or weakened.

- [ ] **Step 6: Commit**

`git -C <ivy-lsp root> status --short`, then
`git -C <ivy-lsp root> add ivy_lsp/mcp/tools/verification.py ivy_lsp/mcp/tools/formatters/verification.py tests/test_tools_verification.py tests/test_formatters.py`
```
feat(verify): ivy_verify journals one verify_result per isolate

After a completed run inside an active workflow the handler appends the
events itself and returns any reason it could not as warnings, which the
verify formatter now renders. Cache hits journal nothing. The docstring's
promised status key never existed; it now names the real fields.

Claude-Session: https://claude.ai/code/session_01W5jEEpe2aSZXgaRBj32Wda
```

---

### Task 5: Remove the model-instructed producer (plugin, last)

**Files:**
- Modify: `skills/refine-ops/SKILL.md:122-147` (plugin root)
- Modify: `.claude/rules/journaling-contract.md` §3, the `verify_result` row (plugin root)
- Test: plugin `tests/test_event_types_parity.py` and the full plugin suite.

**Interfaces:**
- Consumes: Task 4 landed in ivy-lsp (the sibling checkout on disk is what `test_event_types_parity.py` reads).

- [ ] **Step 1: Ordering gate**

Check whether hooks-B slice B4 has landed: `git -C <plugin repo root> log --oneline -15` shows B4's commits when it has (at 2026-09-05 10:30 the log already carried `8812c78 docs(hooks): reconcile §9 ...` and `11ac8c6 style(hooks): keep B4's added lines within 88 columns`, so B4 is very likely landed). Then run `ListAgents`: if a session named `hooks-contract-repair` is listed, send it one factual note (SendMessage, no wait) that this task edits `skills/refine-ops/SKILL.md:122-147` and the `verify_result` row of `.claude/rules/journaling-contract.md` §3. If that session is busy AND its B4 commits are not in the log, stop this task and report it blocked on B4 with the exact edits below. Otherwise `git -C <plugin repo root> status --short` must show only `.lsp.json` before you edit.

- [ ] **Step 2: Write the failing test**

There is no plugin code path to test; the check is textual. Create `tests/test_refine_ops_no_manual_verify_result.py` in the plugin (`tests/test_manifests.py` has no `PLUGIN_ROOT`; it uses a `plugin_root` fixture from `tests/conftest.py:19`):

```python
"""The refine-ops skill must not instruct a manual verify_result append.

ivy_verify journals verify_result itself (ivy-lsp spec 2026-09-05); a
second, model-driven writer would double-write every isolate.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
SKILL = PLUGIN_ROOT / "skills" / "refine-ops" / "SKILL.md"


def test_refine_ops_does_not_instruct_a_manual_verify_result_append() -> None:
    text = SKILL.read_text()
    assert 'event_type="verify_result"' not in text
    assert "`ivy_verify` journals one `verify_result" in text
```
The second needle matches the replacement prose in Step 4 exactly (backticks included) and matches nothing in the current file.

- [ ] **Step 3: Run the test to verify it fails**

Run from the plugin root: `python3 -m pytest -p no:cacheprovider -q tests/test_refine_ops_no_manual_verify_result.py`
Expected: FAIL on the first assertion (the skill still contains `event_type="verify_result"`).

- [ ] **Step 4: Replace the block and the contract row**

In `skills/refine-ops/SKILL.md`, replace everything from the heading `#### Record the verify result` through the paragraph ending `... a wrong key silently poisons the open/close pairing for good.` (lines 122-147 at plugin `980f01f`) with:

```markdown
#### Verify result is journalled by the tool

`ivy_verify` journals one `verify_result{status, isolate}` per isolate it checked, itself, whenever a workflow is active for the file's protocol (PASS when the isolate's checks all passed, FAIL otherwise; NOT_RUN for the requested isolate on a timeout). Do not append `verify_result` by hand. If the tool output carries a `Warnings` section starting `verify_result not journalled:`, read it: it names the reason (no active workflow, no protocol resolved, nothing verified) and the fix is to set the workflow or the workspace, never to write the event manually.
```

In `.claude/rules/journaling-contract.md` §3, change the `verify_result` row's writer cell from `` `refine-ops/SKILL.md`, once per isolate after an `ivy_verify` run `` to `` `ivy_lsp/mcp/tools/verification.py::ivy_verify` via `verify_journal.journal_verify_result` — one per isolate on a completed run, `NOT_RUN` for the requested isolate on timeout, nothing on a cache hit or outside an active workflow (the tool returns a `verify_result not journalled:` warning instead) ``.

- [ ] **Step 5: Run the tests to verify they pass**

Run from the plugin root: `python3 -m pytest -p no:cacheprovider -q tests/test_event_types_parity.py tests/test_refine_ops_no_manual_verify_result.py` → all pass. Then the full plugin suite: failing names compared to `baseline-plugin-failing-names.txt` (the `ps` artifacts are expected under the sandbox).

- [ ] **Step 6: Commit**

`git -C <plugin repo root> status --short` (only `.lsp.json` foreign), then
`git -C <plugin repo root> add plugins/panther-ivy-plugin/skills/refine-ops/SKILL.md plugins/panther-ivy-plugin/.claude/rules/journaling-contract.md plugins/panther-ivy-plugin/tests/test_refine_ops_no_manual_verify_result.py`
```
docs(refine-ops): ivy_verify journals verify_result itself; drop the manual append

The contract's writer for verify_result is now ivy-lsp's ivy_verify
handler (one event per isolate under one lock). The skill no longer asks
the model to append the event, so a run cannot be journalled twice.

Claude-Session: https://claude.ai/code/session_01W5jEEpe2aSZXgaRBj32Wda
```

---

## Final verification (the track row's gate)

Run from the ivy-lsp root with the sandbox OFF (real `ivy_check` is not needed; the gate uses the handler with the real journal path):

1. Create a scratch workspace: `SCRATCH=$TMPDIR/verify-gate`, with `protocol-testing/gate/gate_tests/one.ivy` containing a one-isolate model that `ivyc`/`ivy_check` can verify if available. If `ivy_check` is not on PATH (it is not in the ivy-lsp venv or the pyenv interpreter), run the gate through the handler test pattern instead: a small script that builds the FastMCP app on `SCRATCH` (`tests/helpers/mcp_helpers.get_mcp_app`), patches `shared_ivy_check` with (a) a completed single-isolate PASS result, (b) a completed single-isolate FAIL result, (c) a `timed_out` result with no isolate requested, (d) an exception — and calls `ivy_verify` once per case with `active-workflow` present.
2. Expected journal after the four calls, read with `yaml.safe_load`: exactly two `verify_result` entries — `{"status": "PASS", "isolate": "<iso>"}` then `{"status": "FAIL", "isolate": "<iso>"}`; cases (c) and (d) add nothing. Paste the YAML into the report.
3. Repeat case (a) with `active-workflow` removed: journal unchanged; the response carries `verify_result not journalled: no active workflow for protocol gate`.
4. Plugin `tests/test_event_types_parity.py` green with both checkouts on disk.
5. Both full suites: ivy-lsp (sandbox off) and plugin (sandboxed), failing names diffed against the Task 0 files, pasted.
6. Report the manual follow-up the user runs in a fresh session: `ivy_workspace(action="set", target="bgp")`, `ivy_workflow_state(action="set", workflow="refine", phase="verify", protocol="bgp")`, one `ivy_verify` on a bgp test file, then `ivy_workflow_state(action="get_journal", protocol="bgp", last_n=5)` showing the new `verify_result` entries; then `action="clear"`.

## Self-review against the spec

- §2 D1–D5: Task 1 (D1, D2 statuses and timeout rule, D5 no duration), Task 3 (D3 gate and warnings), Task 4 (cache hit journals nothing; warnings rendered), Task 5 (D4 ordering last, peer note). Covered.
- §3.1–3.4 components: Tasks 1, 3 (verify_journal), 2 (batch helper), 4 (handler + formatter). §3.4's known limit (FAIL runs render through `format_error`) is out of scope and stays recorded in the spec.
- §5 error handling: `test_writer_never_raises`, quarantine test, partial-summary-on-timeout test.
- §7 testing: derivation table, filesystem writer tests including the one-lock assertion and the no-state-dir-created check, handler-level test with cache, formatter test, parity, gate. The spec's "handler response unchanged before/after extraction" is covered by the existing `test_tool_workflow_state.py` rotation and `journal_size` assertions staying green in Task 2.
- Names consistent across tasks: `verify_result_events`, `journal_verify_result`, `_append_journal_entries`, `EVENT_TYPE`, `_Ctx`, `_state_dir`, `_activate`, `_result`.
