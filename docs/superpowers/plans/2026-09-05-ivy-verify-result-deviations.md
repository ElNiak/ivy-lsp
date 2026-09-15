# Deviation log — `2026-09-05-ivy-verify-result.md`

One entry per deviation: what the plan said / what the code showed / what was done. Entries 1–9 come from the
pre-execution review (2026-09-05, plan at ivy-lsp `def2eea`, code anchors at `029729c`); the plan file was corrected in
place before any task ran.

1. **Task 5 Step 2 (Critical).** Plan: test needle `"ivy_verify journals" in text`. Code/plan: the Step 4 replacement prose
   reads `` `ivy_verify` journals one `verify_result{...}` `` — the backticks break the substring, so the test could never
   pass. Done: needle is now `` "`ivy_verify` journals one `verify_result" ``; the test lives in a new
   `tests/test_refine_ops_no_manual_verify_result.py` with its own `PLUGIN_ROOT`.
2. **Task 4 Step 3 (Warning).** Plan: "replace the return lines (`:222-225`)". Code: the four lines
   `inject_scope_metadata(...)` … `return _tt[0]` occur at `verification.py:229-232` (`ivy_verify`) AND `:387-390`
   (`ivy_compile`); a global replace would patch both. Done: anchored on `ivy_verify`'s occurrence with the preceding
   `max_raw` context; `ivy_compile`'s copy named as untouchable.
3. **Task 3 Step 3 (Warning).** Plan: `resolve_effective_protocol(None, relative_path, getattr(ctx, "active_workspace", None))`.
   Code: the helper reads `workspace_ctx.protocol_indexes` (`_helpers.py:150-152`), an attribute of `WorkspaceContext`
   (`core/workspace/context.py:117`), and the one existing caller passes `ctx.workspace_context` (`traceability.py:85`).
   Done: third argument is `getattr(ctx, "workspace_context", None)`, with a WHY comment.
4. **Task 3 Step 1 (Warning).** Plan: `assert any("quarantin" in w …)`. Code: `_load_or_quarantine` (`workflow_state.py:317-321`)
   warns `[ivy-journal] <exc>; moved to <name> and started a fresh journal -- recover it by hand`. Done: needle
   `"started a fresh journal"`.
5. **Task 3 Step 1 (Warning).** Plan: quarantined-file check `startswith("workflow-journal") and != "workflow-journal.yaml"`.
   Code: `journal_lock` always creates `workflow-journal.yaml.lock` (`journal_locking.py:43-44`), so the check passed even
   without a quarantine. Done: `startswith("workflow-journal.yaml.corrupt-")` and exactly one match.
6. **Task 0 Step 2 (Warning).** Plan: the `inject_scope_metadata` grep yields "one hit (222)". Code: two hits, 229 and 387.
   Done: expectation is two hits, 229 named as `ivy_verify`'s.
7. **Task 5 Step 2 (Warning).** Plan: add the test to `tests/test_manifests.py` using `PLUGIN_ROOT`. Code: that file has no
   `PLUGIN_ROOT` (it uses the `plugin_root` fixture from `tests/conftest.py:19`). Done: new test file defines its own.
8. **Anchors (Info).** `verification.py` `:222-225` → `:229-232`, `:217` → `:218`; `workflow_state.py` `ts =` is `:696`
   not `:697`; refine-ops block is `:122-147` not `:120-147`. Done: corrected throughout.
9. **Task 3 Step 3 (Info, structural).** Plan: `_ensure_state_dir(protocol_dir)` before the active-workflow check. Code: that
   `makedirs` runs before the D3 gate, so every ad-hoc `ivy_verify` would create a `.panther-ivy/` directory as a side effect;
   the non-creating `_state_dir` exists at `:180`. Done: the writer uses `_state_dir`; a test asserts no directory is created
   when no workflow is active. Also removed the plan's circular-import fallback (no cycle exists — `mcp/tools/__init__.py`
   imports the tool modules at its bottom — and moving the imports would have broken `test_writer_never_raises`).
10. **Task 3 (plan vs spec §3.1).** Spec lists the warning `verify_result not journalled: isolate_summary is empty` for every
    empty-event case. D2 distinguishes a timed-out run with no requested isolate from an empty summary, so the plan adds
    `verify_result not journalled: nothing verified (timed out, no isolate requested)` for the former. Spec wording refined,
    decision unchanged. **Superseded 2026-09-10** (panther-ivy-plugin hook-tool-contract map, ticket 07): a run that reached
    no per-isolate verdict and had no isolate requested is now journalled once under the sentinel isolate
    `verify_journal.ALL_ISOLATES` (`*`) — `INCOMPLETE` with `timeout`/`aborted`, or `FAIL` with `diagnostic_error` — and the
    three "nothing verified (…, no isolate requested)" warnings are gone. Measured cause: 27 completed un-narrowed
    `ivy_verify` runs had produced zero `verify_result` events, so PROJECT.md's `last_verify` read NOT_RUN for protocols
    verified for hours and the plugin's drift cards had nothing to anchor on. D2 still holds: a `*` event is never a PASS,
    and `render-project-md.py` opens a counterexample only on a `check_failed` FAIL.
11. **Task 1 Step 1 (Info).** Plan: the Task 1 test module imports `pytest`. Code: no test in
    `tests/test_verify_journal.py` uses it, before or after the Task 3 writer tests (Task 1 review ruling R1).
    Done: `import pytest` removed in Task 3.
12. **Task 3 fix round (Info, structural).** Plan: `_journal` returns a warnings list and `journal_verify_result` returns a
    fresh one-element list on exception. Review: a quarantine or rotation warning collected by `_append_journal_entries`
    was dropped when the append raised afterwards. Done (9b9e99e): `journal_verify_result` owns one list, `_journal`
    appends to it and returns None, and the exception message is appended to that same list; the swallowed exception is
    logged with `exc_info=True`. Every warning string is unchanged; one test pins the ordering.
13. **Task 2 review follow-up (Info, parked).** Ruling R4: two test-strength items were not added — the rotation test in
    `tests/test_verify_journal.py` checks the returned size, not the on-disk journal, and the 199+2 rotating path has no
    lock-count assertion. `tests/test_journal_integrity.py` covers on-disk rotation. Candidate for a later test-hardening
    commit, outside this plan.
14. **Task 3 (Info, parked; found in the Task 4 review).** `_journal` derives the events before it checks for an active
    workflow, so an ad-hoc `ivy_verify` outside any workflow whose run enumerated no isolates returns
    `verify_result not journalled: isolate_summary is empty` rather than the no-active-workflow warning. Spec §3.1 names
    that warning for every empty-event case and the Task 3 tests pin "warn before any protocol resolution", so the
    ordering stays; an ad-hoc verify always gets one not-journalled line either way. Candidate follow-up: check the
    workflow first when the summary is empty, if the wording ever misleads.
15. **Task 5 Step 4 (Warning, prose).** Plan: the replacement paragraph in `skills/refine-ops/SKILL.md` is the whole
    new block. Review: the removed HARD-GATE also carried the lesson that library isolates passing while the protocol
    isolate went unchecked was once reported as a clean run, and no other line of the skill states it. Done (plugin
    7038b6b): the mandated paragraph is kept byte-identical (the new test's needle depends on it) and one paragraph
    follows it: read `check_results.isolate_summary` before reporting a run as clean.
16. **Spec §2 D2 (Critical, found by the whole-branch review; user decision 2026-09-07).** Spec: `PASS` when
    `failed == 0`. Code: `parse_check_results` creates an isolate entry on its header line, so an isolate whose checks
    never ran is `passed 0 / failed 0` and was journalled `PASS`, which closes an open counterexample in
    `render-project-md.py`; a run that died without a timeout was treated as completed. Decision: skip zero-check
    isolates and name them in one warning; treat the abort signature (`success` False, no `timed_out`, no failing
    check) like a timeout. Done (85e584f): `unevaluated_isolates`, the `_aborted` predicate, two new warning
    strings, nine tests; spec §2/§3.1/§5 amended in the same docs commit as this entry.
