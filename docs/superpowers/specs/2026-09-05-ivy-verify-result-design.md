# Deterministic `verify_result` producer in `ivy_verify` — design

Date 2026-09-05. Repositories: ivy-lsp (`release/v0.12.0-package-redesign-and-workspace-features`, anchors at `029729c`) and
panther-ivy-plugin (`fix/nct-validate-ground-truth-and-scoping-docs`, at or after `980f01f`). Track row: `ivy-verify-result`
in `docs/superpowers/plans/2026-09-05-plan-executor-prompt.md` (PANTHER `lsp-to-claude`, `75ab053cb`). Origin: the hooks
plan's Parked design A (`~/.claude/plans/explore-this-repository-previous-jiggly-crescent.md` § Parked).

## 1. Problem

The journaling contract (`panther-ivy-plugin/.claude/rules/journaling-contract.md` §3) defines a `verify_result` event —
required `status` (`PASS`/`FAIL`/`NOT_RUN`) and `isolate` (a real isolate name, never a file path); optional `cycle`,
`duration_s` — and names its writer as `refine-ops/SKILL.md`, "once per isolate after an `ivy_verify` run". That writer is a
model instruction (`skills/refine-ops/SKILL.md:124-147`), not code. No code path in ivy-lsp or the plugin writes the event
today (grep 2026-09-05: registries and tests only). The consumer, `scripts/render-project-md.py`, derives PROJECT.md's
`last_verify` from the latest `verify_result` and its `open_counterexamples` from per-isolate FAIL/PASS pairs
(`_collect_open_counterexamples`, `:105-141`). Because the producer is a request to a language model, the event lands only
when the model remembers; PROJECT.md's two verify fields are therefore unreliable.

`ivy_verify` already has everything a faithful producer needs: `check_results.isolate_summary`, built by
`ivy_lsp/infra/utils/ivy_output.py::parse_check_results` (`:177`, entries `{"name", "passed", "failed", "by_type"}` at
`:214-218`, list at `:275`), and the journal's locked, quarantining append path in
`ivy_lsp/mcp/tools/workflow_state.py::_handle_append_journal` (`:612`; critical section `:702-724`). A plugin-side hook
cannot do it: PASS results carry no isolate names on the wire (rejected in the Parked design).

## 2. Decisions (taken with the user, 2026-09-05)

| # | Question | Decision |
|---|---|---|
| D1 | Granularity | One `verify_result` per `isolate_summary` entry. The row's gate ("exactly one per successful run") holds for a single-isolate scratch file and is restated per isolate. |
| D2 | Which outcomes produce events | Completed runs only: per entry, `PASS` when at least one check was evaluated and `failed == 0`, `FAIL` when `failed > 0`. An entry with `passed == 0 and failed == 0` (the parser creates it on the isolate header line, before any check) yields nothing, and one warning names every such isolate. A timed-out run (`timed_out` key) and an aborted run (`success` is False with no `timed_out` and no entry with `failed > 0`) each yield one `NOT_RUN` for the requested isolate when `ivy_verify` was called with `isolate=`, else nothing, and ignore any partial `isolate_summary`. A tool exception yields nothing (it never reaches the producer). A cache hit yields nothing (nothing was verified). An empty `isolate_summary` on a completed run yields nothing plus a warning. *Amended 2026-09-07 after the branch review: the original "`PASS` when `failed == 0`" journalled a `PASS` for an isolate whose checks never ran, and a `PASS` closes an open counterexample.* |
| D3 | Gate | Active-workflow-only, else warn: append only when `.panther-ivy/active-workflow` exists for the resolved protocol; otherwise journal nothing and add one warning to the tool response naming why. |
| D4 | Plugin side | Same plan, ordered last: replace the refine-ops instruction block with a note that `ivy_verify` journals the result itself and surfaces a warning when it could not; change §3's writer column. Sequenced after the ivy-lsp commits and after the peer session's hooks-B slice B4 finishes its own §3 edits. |
| D5 | Details | No `duration_s` (`isolate_summary` has no per-isolate timing; the run-level `duration_seconds` attributed to N isolates would mislead). No `cycle`. PROJECT.md regeneration relies on the next `ivy_workflow_state` `set`/`clear`, which the refine-ops terminal HARD-GATE always performs. |

Approach chosen (over an inline per-isolate loop calling `_handle_append_journal`, and over a plugin hook): a pure event
derivation plus one locked batch append.

## 3. Components (ivy-lsp)

### 3.1 `ivy_lsp/mcp/tools/verify_journal.py` (new)

- `verify_result_events(result: dict, requested_isolate: str | None) -> list[dict]` — pure. Input is the dict `ivy_verify`
  returns before formatting (`core/verification.py:115-127` shape: `success`, `check_results`, `timed_out`, …). Rules are D2.
  Output payloads carry exactly `{"status": ..., "isolate": ...}`. Order follows `isolate_summary`.
- `unevaluated_isolates(result: dict) -> list[str]` — pure. The named entries of a completed run with `passed == 0 and failed == 0`,
  in summary order; empty for a timed-out or aborted run (their summary is not trusted at all). Feeds the warning that names them.
- `journal_verify_result(ctx, relative_path: str, requested_isolate: str | None, result: dict) -> list[str]` — the writer.
  Resolves the protocol with `ivy_lsp/mcp/tools/_helpers.py::resolve_effective_protocol` (`:132`; explicit → inferred from
  the path → sole indexed protocol), passing the workspace context the handler already holds (the plan pins the exact
  argument after reading the helper), then the protocol dir with `workflow_state._resolve_protocol_dir`
  (`:155`) and the state dir with `_ensure_state_dir` (`:184`). Reads `_read_active_state` (`:190`); when it returns `None`
  (D3) or the event list is empty (D2), returns one warning and writes nothing. Otherwise builds the envelopes
  (`ts`, `type: "verify_result"`, `workflow`, `phase`, `payload`, `event_id` = `uuid4().hex[:12]`, the same envelope the handler
  builds at `:709-717`) and calls the batch helper once. Never raises: any exception becomes a warning string and the verify
  result is returned to the caller unchanged.
- Warning texts (exact, so tests can pin them): `verify_result not journalled: no active workflow for protocol <p>`;
  `verify_result not journalled: no protocol resolved for <relative_path>`; `verify_result not journalled: isolate_summary is
  empty`; `verify_result not journalled: <ExceptionType>: <message>`; `verify_result not journalled: nothing verified (timed out, no
  isolate requested)`; `verify_result not journalled: nothing verified (run did not complete, no isolate requested)`;
  `verify_result not journalled: no evaluated checks for isolates <a, b>` (added alongside any events that were written).

### 3.2 `ivy_lsp/mcp/tools/workflow_state.py`

- New `_append_journal_entries(state_path: str, new_entries: list[dict], warnings: list[str]) -> tuple[int, bool]` extracted
  from `_handle_append_journal`'s critical section (`:702-724`): one `journal_lock`, `_load_or_quarantine`, extend, `_write_journal`,
  rotation when the journal exceeds 200 entries (`_rotate_journal`, which must not take the lock), returning the post-write
  size and whether rotation happened. `_handle_append_journal` becomes a one-entry caller with identical observable
  behaviour (response dict unchanged: `success`, `protocol_dir`, `ts`, `journal_size`, `rotated`, `warnings`).
- No change to `_VALID_EVENT_TYPES`, `_EVENT_PAYLOAD_SCHEMA` (`verify_result` is already registered at `:45` and `:144-147`
  as a closed type) or `_OPEN_PAYLOAD_TYPES`. The plugin's `tests/test_event_types_parity.py` therefore stays green.

### 3.3 `ivy_lsp/mcp/tools/verification.py`

- In `ivy_verify` (`:40`), at the single post-run point after `inject_scope_metadata` and before the return (`:220-225`):
  `result.setdefault("warnings", []).extend(journal_verify_result(ctx, relative_path, isolate, result))`. The two cached early
  returns (`:120-123`, `:145-151`) are untouched, so a cache hit journals nothing (D2). The producer runs before
  `_format_result` converts the dict, which is the only stage where `check_results` is still structured.
- The docstring's promised `status: OK|FAIL` key (`:50`) is not real (PASS/FAIL is derived at render time,
  `formatters/verification.py:21`); the producer derives status from `success`/`failed`, never from a `status` key. The plan
  corrects that docstring line while the file is open.

### 3.4 `ivy_lsp/mcp/tools/formatters/verification.py`

- `_format_ivy_verify` renders a `warnings` list as a `### Warnings` section with one bullet per entry, the way
  `formatters/traceability.py:92-97` does. Known limit, out of scope: `ivy_lsp/mcp/tools/__init__.py::_format_result`
  (`:353`) routes any `success: False` dict to `format_error`, so on a FAIL run the verify formatter (and therefore the
  warnings section) is not reached — the hooks-B ledger records this as ivy-lsp parked scope (B3a finding). The journal write
  itself is unaffected; only the warning's visibility on FAIL runs is.

## 4. Data flow

`ivy_verify(relative_path, isolate, …)` → `shared_ivy_check` → result dict → cache bookkeeping → compact/trim →
`inject_scope_metadata` → **`journal_verify_result`** (resolve protocol → active workflow? → `verify_result_events` →
`_append_journal_entries` under one lock) → warnings merged into the result → return → `_format_result` renders.

Envelope `workflow`/`phase` come from the active-workflow file at write time, as for every other event. `event_id` is minted
per event. Rotation semantics are unchanged (archive oldest half beyond 200 entries).

## 5. Error handling

- The writer is wrapped so that no exception escapes into the tool result: filesystem errors, an unreadable journal (already
  quarantined by `_load_or_quarantine`, which appends its own warning), an unresolvable protocol, a missing workspace — each
  ends as one warning string in `result["warnings"]`.
- A partial `isolate_summary` on timeout is ignored deliberately: a `PASS` derived from partial output would close an open
  counterexample falsely. A run that died without a timeout (`success` False, no failing check) is treated the same way, and an
  isolate that was enumerated but had no check evaluated is never `PASS` (amended D2).
- `isolate` is always `entry["name"]` from the parser, never `relative_path` (contract §3 HARD-GATE in refine-ops).

## 6. Plugin task (last)

- `skills/refine-ops/SKILL.md:120-147`: the "Record the verify result" block and its HARD-GATE are replaced by a short note:
  `ivy_verify` appends one `verify_result` per isolate itself when a workflow is active for the protocol; when it could not,
  its output carries a `Warnings` section saying why, and the model must not append the event by hand.
- `.claude/rules/journaling-contract.md` §3, `verify_result` row: writer becomes `ivy_lsp/mcp/tools/verification.py::ivy_verify`
  (via `verify_journal.journal_verify_result`), "one per isolate on a completed run; `NOT_RUN` for the requested isolate on
  timeout; nothing on cache hit or outside an active workflow".
- Ordering: after every ivy-lsp task is committed and after the peer session `hooks-contract-repair` reports slice B4 landed
  (it edits §3's `progress` rows); one factual note to that session before the edit.

## 7. Testing

- `tests/test_verify_journal.py` (ivy-lsp, new): table tests for `verify_result_events` — all PASS; all FAIL; mixed; empty
  summary; `timed_out` with `requested_isolate` → one `NOT_RUN`; `timed_out` without → nothing; `timed_out` with a partial
  summary → still only the NOT_RUN. Filesystem tests with a scratch `protocol-testing/<p>/.panther-ivy/` under `tmp_path`
  and a stub `ctx` whose `root` is `tmp_path`: active workflow present → journal gains exactly N entries with the right
  `workflow`/`phase`, one lock acquisition observed (the lock file's sibling `.lock` is taken once — assert via a counting
  wrapper around `journal_lock`); no active workflow → zero entries and the exact warning; unreadable journal → quarantined
  file appears, entries appended to a fresh journal, warning present; the writer's exception path → warning, no raise.
- `tests/test_mcp_workflow_state*.py` (existing): `_handle_append_journal`'s response is unchanged after the extraction (a
  before/after assertion on the response keys and `journal_size`).
- One handler-level test: `ivy_verify` with `shared_ivy_check` monkeypatched to return a fixed result dict; first call
  journals N entries, second call with `use_cache=True` journals nothing (D2 cache rule).
- Plugin: `tests/test_event_types_parity.py` green with both checkouts on disk (no schema change, so it must not move).
- Gate (from the track row): a scratch protocol dir gains exactly one `verify_result` per successful run of a single-isolate
  file and none on failure (tool error or timeout without a named isolate); pasted output in the executor's report.

## 8. Constraints carried

No `--no-verify`; explicit-path staging after `git status --short`; never stage `test.ivy` (ivy-lsp) or `.lsp.json`
(plugin); no submodule pointer bumps; no `CLAUDE.md` edits; no edits to `rfc*_requirements.yaml`; no live `.panther-ivy`
journal edits except through the tools; ivy-lsp tests run with pyenv `python3` from the ivy-lsp root with `rm -f .coverage`
first and `-p no:cacheprovider` always, sandbox off for any test reaching a `ProcessPoolExecutor`; formatters are the pyenv
shims `black`, `isort`, `ruff` (88 columns); Google docstrings on public functions; comments only for a non-obvious WHY.
