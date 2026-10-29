# Changelog

All notable changes to ivy-lsp will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased] — Phase 1.5 MCP Diagnostic IR Migration

Closes the three-entry ALLOWLIST that Phase 1 deferred. The MCP-side
`ivy_diagnostics` tool now constructs `IvyDiagnostic` IR for every
diagnostic emission and converts at the boundary via `.to_mcp_dict()`,
matching the LSP path. The audit fence in
`tests/test_no_raw_dict_diagnostics.py` is now unconditional: no producer
module under `ivy_lsp/core/`, `ivy_lsp/lsp/diagnostics/`, or
`ivy_lsp/mcp/tools/` may emit diagnostic-shaped raw dicts.

### Changed
- Every ivy-tools reply is markdown that opens with its reply header, and a reply on stdio carries
  no `structuredContent`; the result dict travels on the delegated HTTP hop only, where the
  delegating server re-renders from it. Claude Code delivered the dict and dropped the text, so no
  formatter's markdown reached the model or a hook. The header states the outcome (`**Outcome**`,
  `**Reason**`, `**Detail**`, `**Evidence**`, `**Subjects**` and the rest), the context banner, the
  preserved output's pointer with the path of its file, and the values hooks read; its writer and
  reader are `format_reply_header` and `parse_reply_header` in `ivy_lsp/mcp/outcome.py`, so the
  plugin's vendored copy reads exactly what the engine writes. The `max_result_chars` cut now applies
  to the body only. A tool with no formatter renders a markdown body instead of a JSON fence;
  `ivy_iut_test` and `ivy_workflow_state` get formatters of their own, and the health check's body
  states the Ivy install record. `docs/adr/0009-an-ivy-tools-reply-is-markdown-that-opens-with-its-reply-header.md`
  records the decision, and `CONTEXT.md` defines **Reply header**.
- `ivy_compile` and the Language Server's `ivy/compile` run every compile in its own compile folder,
  and library staging is retired (`core/library_staging.py` goes). A compile folder is a fresh folder
  of links mirroring the folder the compile opens its file through (its layer's staging folder, the
  flat root, or the file's own folder), with an empty `build/`; the compiler runs and writes there,
  and the folder is removed when the compile ends, after a success, a failure, a timeout or a
  cancellation. So no compile writes Ivy's include folder (a staged copy travelled into a concurrent
  `panther run`, and two engine tests went red in every compile window) or the model tree (a file in
  no layer made `build/` beside itself), two compiles of one test no longer share a `build/`, and a
  relink while a compile runs changes nothing it reads. A folder lives under the server's staging
  root, in `compile/`, so the stale-root sweep takes what a killed server leaves; with no staging
  root, in the temporary folder. A file its workspace marker puts in a layer, with no layer folder
  linking it, is refused as ERROR `staging_failed` and the compiler never runs; the cause says the
  server's layer folders are not built yet, or that the layer folder does not link the file. A file
  the marker's `exclude_paths` or the walk's pruning excludes is a file in no layer and compiles from
  a mirror of its own folder. The Language Server's `ivy/compile` re-reads moved workspace folders
  first, as every MCP call does. `staging_failed` keeps its shape and now means the compile folder
  could not be prepared; `ivy_compile`'s detail reads "the compile folder could not be prepared, so
  nothing was compiled: <cause>". `staging_warnings` is gone from both results, and neither
  `run_ivy_compile` nor `RunWorkspace` takes a `workspace_root`. `ivy_compile`'s description says the
  compile keeps no binary and no longer sends a caller to compile before `ivy_iut_test`.
  `IncludeResolver.excluded_by`'s rule is now the module function `excluded_folder`, which a caller
  with no resolver asks with a marker's values. The glossary swaps **Library staging** for **Compile
  folder**. `CONTRACT_VERSION` stays 1.0.0.
- `ivy_compile` and the Language Server's `ivy/compile` stage a `target=test` compile's layer through
  one step, library staging (`core/library_staging.py`), and it changes four ways. A layer stages the
  union of its include paths minus the marker's `exclude_paths`, no longer their common ancestor:
  panther_ivy's `scaffolds` layer staged all of `protocol-testing/` (416 files, 127 of them
  overwritten by a namesake) and now stages 10; apt 222 now 192. A file in none of the layers or
  include paths its marker declares stages nothing, with a `staging_warnings` line naming the marker,
  and compiles against Ivy's standard library alone; it staged the bare workspace root, which is how
  `test/`'s 290 files reached Ivy's include folder and stayed. A name that would replace a file with
  different bytes, another file of the same staging or one already in the include folder, refuses
  the compile naming both paths; identical bytes are staged once, an identical file already there is
  used and never removed, and each copy is created exclusively, so staging never overwrites or
  deletes a file it did not create. A refusal or an OS error while copying removes every file the run
  copied, and the compiler never runs: `ivy_compile`'s result carries `staging_failed` (the cause and
  the paths) and reads the new ERROR `staging_failed` (next action `fix_environment`, never cached),
  where the raise read ERROR `internal_error`; the Language Server's compile returns a failed run with
  the cause in `error_summary` and never raises. Both callers log a staged file that will not be
  removed. `WorkspaceConfig` gains `marker_path`, the marker it was read from. The `_test`/`_tests`
  filter is unchanged, and `CONTRACT_VERSION` stays 1.0.0. The glossary defines **Library staging**.
- A Language Server gives every covered file Tier 1 beside each deep-index run, so its coverage readings
  leave the analysis window within moments of a start. A start, once its analysis pipeline exists (the
  end of `_setup_analysis_pipeline`; never at the deep index's start, which comes first), and an editor
  Re-index, once it has cleared the analysis record, run the pipeline's own pass over `covered_files()`
  with Tier 2 left out, on a worker of their own (`start_tier1_sweep()`; `run_bulk_t1_t2(sweep=True)`).
  Tier 1 costs about 2 ms a file; a session that selected no workspace waited 10 to 47 minutes for its
  deep index of every test entry point before its bulk pass gave any file Tier 1 (engine-landing 382).
  `ivy_coverage` and the semantic layer of `ivy_diagnostics` read Tier 1 only, so their window now
  closes with the sweep; their texts are unchanged. A bulk pass that starts during a sweep takes it
  over, and a sweep asked for while another pass runs gives way and analyses nothing. While the sweep
  runs, the record reads `analysing` with its k of n, so a reply in the window says "This server is
  still analysing its files (k of n done)" as during the bulk pass. The sweep logs a row and a summary
  of its own (`tier1_sweep`; "Tier 1 sweep finished: ..."), so a start still logs one `run_bulk_t1_t2`
  row; it sends no `ivy/modelReady`, opens no progress bar and leaves the bulk pass's stage counts
  alone. `IVY_LSP_BULK_ANALYSIS=0` turns it off with the bulk pass. The glossary's **Analysed file**
  names the start's and the Re-index's Tier 1 pass.
- A coverage reply for a protocol with no requirement to cover carries the window advice when it is in
  the analysis window: `stats` and `matrix`'s VACUOUS `no_obligations` reply whose
  `analysed.files < analysed.of` adds the advice any reply in the window carries. Its outcome, the
  outcome's detail and the outcome order are unchanged (engine-landing 383, 382's R3).
- `ivy_coverage`'s `coarse_matches` counts one unit in `stats` and `matrix` alike: one per RFC tag site
  that credits nothing, a coarse tag (it names no requirement exactly but reaches some by its id's prefix)
  or an unresolvable one (it reaches none), and on a protocol with no requirement every tag site. `matrix`
  counted coarse links instead, the requirements each coarse site reached, so bgp's matrix read 196 where
  `stats` read 34; it now reads 34, and a protocol with no requirement counts its tag sites in `matrix`
  too (apt 25, was 0). The matrix rows keep their coarse assertion records. Each distinct coarse or
  unresolvable tag of a reading gets one warning in place of one per site, naming its site count right
  after the bracketed tag ("(1 site)", "(15 sites)"), the warnings sorted by tag (bgp: 6 in place of 34).
  A coarse tag's warning tells the requirements it reaches that no tag in the reading credits from those
  an exact tag elsewhere in the same reading credits ("none credited by this tag. Credited by no tag in
  this reading: [...]; credited by an exact tag elsewhere in this reading: [...]"), and a tag every one of
  whose requirements is already credited reads "each already credited by an exact tag elsewhere in this
  reading: [...]. This tag adds no coverage." "Credited" is the reply's own covered set, after a trivial
  assertion's demotion, so a requirement credited only by `require true`, or only in a file outside a
  file-scoped call's reading, is listed as credited by no tag. The Language Server's monitoring panel
  shows the same warnings. A reading whose only such tags are unresolvable now carries the outcome's
  `coarse_tag_match` qualifier in `matrix` too, as in `stats`. The glossary defines **Coarse tag** and
  **Unresolvable tag**.
- `ivy_search`'s description says which records carry Ivy's printed form. A record's
  `formula_text` is the statement as written where the lexer scan read its file, and Ivy's printed
  form wherever Ivy's parser read it: a Language Server's test entry points and verification
  harnesses, and every file a stored index or the MCP process's own build could parse. The
  description shows one printed formula (`src = x` reads `=('fml:src', 'x')`), says that a name
  matches both forms while a formula with an operator or arguments may miss, and that the printed
  form is not Ivy source, so the file at the record's `file:line` is read before a result is
  reused; it asks for a word or name that would literally appear rather than a phrase. The `q`
  field's description, the reply, the stored rows and the matcher are unchanged.
  `tests/test_ivy_search.py` reads the registered description.
- `ivy_coverage`'s matrix lists each row's assertion sites exact first, then by file, then by line,
  in every reply (a `max_items=0` reply and the uncut copy kept in `preserved_output` included), and
  each row carries `assertions_total`, the number of its sites before any cut, 0 when it has none.
  When `max_items` is above 0 the reply also cuts each row's `assertions` to 4, whatever
  `max_items` is, so a cut keeps the exact sites; `max_items=0` cuts nothing. Every count
  (`covered`, `covered_raw`, `uncovered`, `coarse_matches`, `vacuous_requirements`, the warnings
  and the outcome) is still taken on the uncut lists, and the row cut's `matrix_truncated` and
  `matrix_total` are unchanged. `max_items`' description says so, and the markdown reply's `(+n)`
  counts from `assertions_total`.
- `ivy_manifest`'s validate and staleness replies say what their checks found. Every reply read
  PASS until now, validate's beside `all_valid: false` and a filter that matched nothing too.
  Validate's outcome counts manifests (`evidence.kind` `files`): a manifest with a warning is
  refuted, one whose every applicable check ran is discharged, and one whose text check could not
  run is listed in `evidence.unevaluated`, never discharged. It reads FAIL `check_failed` when a
  manifest is not valid ("K of N manifest(s) not valid"), PASS when none is and one was checked,
  ERROR `environment_missing` when no manifest's texts could be checked, and VACUOUS when no
  manifest matched: `empty_scope` for a `protocol` that names no folder under `protocol-testing/`,
  `no_obligations` for a known protocol, or the whole workspace, with no manifest. Staleness is a
  report, never a FAIL: PASS when a manifest was measured, its content hash compared or the RFC
  Editor's record for its RFC returned, whatever `is_stale` says, the stale ones in
  `evidence.witness.stale`; VACUOUS `no_obligations` when no manifest records anything to measure;
  ERROR `environment_missing` when nothing could be measured, and when there is no RFC service
  (it read ERROR `internal_error`). A failed fetch of the RFC Editor's record still leaves the
  report's selection empty, and the report now says whether the record came back
  (`StalenessReport.record_answered`). info and refresh keep the generic outcome, and the tool's
  description names the replies info, staleness and refresh return.
- A row's `synthetic` flag says exactly that Ivy's parser invented the row's name (the glossary's new
  **Generated name**), by one test that every converter of Ivy's parser's rows uses: the name's last
  dot-separated part is wholly one of Ivy's counter prefixes and digits (`axiom`, `conj`, `def`,
  `interp`, `invar`, `native`, `prop`, `sch`, `thm`), or the name ends with a bracketed
  `[<kind><digits>]` (`append[after12]`). A monitor's or an `implement`'s own row is marked only when
  its target's name is invented, so the monitors of a library module's expansion
  (`after vector[t].get`) are no longer marked; an unlabelled formula's counter name (`prop27`,
  `invar3`) is now marked, and a `[label]`ed one stays unmarked. `IVY_NUMBERED_LABEL_RE` learns
  `axiom`, `conj`, `sch` and `thm`, so the library index's row keys drop those numbers too. An
  unlabelled formula whose line cannot say its keyword (one expanded at an `instance` line) takes it
  from its counter prefix: an expanded `invariant` stores `invariant`, no longer `conjecture`. The
  flag's one reader, workspace symbols' empty query, lists invented rows after written ones. The
  stored index moves to format 17.
- The semantic model takes each node's kind from the keyword its row's declaration is written with, on
  every reading. A `relation` stays a relation and a `function` a function at every arity (Ivy's
  parser's rows had made n-ary relations actions and functions individuals with no parameters);
  `parameter` and `var` make an individual, `definition` and `derived` a function, `module`, `isolate`
  and `instance` their own kinds (no longer `object`), and `type` and `alias` a type node. A monitor's
  (`before`, `after`, `around`) or an `implement`'s own row, named by the action it watches, makes no
  node, so it no longer replaces that action's node and parameters; the action Ivy's parser generates
  for its body (`send[after3]`) keeps its node and its `MONITORS` edge. A row's detail is read by the
  reading that made it: a lexer-scan source line with the declaration patterns (three new:
  `PARAMETER_VAR_RE`, `ALIAS_RE`, `DEFINITION_RE`), only where the line states that row's
  declaration and its brackets close; Ivy's parser's and the regular-expression scan's
  `(X:t) : t` otherwise. A function records its range sort as its return sort, an action keeps
  `returns (…)` as written, a relation records none, a node's arity is the number of parameters
  read, and an alias's type node records the aliased sort from a lexer-scan line. `RETURNS_TYPE`
  reads the sort after a return clause's last colon (`pid:endpoint_id` now links `endpoint_id`),
  and hover's answer from the model writes Ivy's syntax (`action send(x:t) returns
  (pid:endpoint_id)`, `function f(X:t) : t`, `individual y : t`). Hover's statement readers moved to
  `ivy_lsp/core/parsing/statements.py`. A row with no recorded keyword converts as before. The
  stored index moves to format 15.
- A Language Server's search and its readings of the test scopes now wait for its deep index. A
  run of the deep index re-reads the active workspace's test entry points and verification
  harnesses from the server's start or a Re-index until its thread ends, however it ends (its
  end, an exception, a refused process pool or a stop). While it runs, `ivy_search`,
  `ivy_analysis`' scope mode, `ivy_coverage` given a test entry point or a verification harness
  the run is re-reading, and `ivy_model_info`'s redirect answer that they are still computing
  (INCOMPLETE `still_computing`; the redirect reads `pending`), naming how many of the run's files
  it has re-read; `ivy_diagnostics` keeps its coverage hints and adds a coverage-layer note
  counting the files they can depend on that the run has not read yet. After a run that ended
  with files unread, those replies carry `deep_index_ended_early: {reread, of}`. A run's state is
  one record per run (`WorkspaceIndexer.deep_index_window`): a Re-index starts a fresh one, a run
  it replaced stops at its next file and leaves the new run's window open, and the sidecar's
  requirement graph reads `building` while the Re-index scans. A run that raised, was refused its
  process pool or was stopped no longer leaves the deep index marked running, so the coverage
  record no longer reads `indexing` for good. The stdio MCP process runs no deep index, and its
  replies are unchanged.
- Every reading records the keyword a row's declaration is written with (`decl_keyword`: `relation`,
  `var`, `parameter`, `instance`, `derived`, `invariant`, …), one word of a closed vocabulary
  (`DECL_KEYWORDS`). Ivy's parser reads it on the declaration's own line wherever one parser class
  covers several keywords (`relation`, `function`, `individual` and `var`; `object`, a bodied `isolate`
  and `instance`; `invariant` and `conjecture`; an `around`'s two halves; `action`, `export action` and
  `import action`), and otherwise takes its class's word; the lexer scan stores the word it scanned,
  and the regular-expression scan its pattern's. A `relation` or `function` written with an `=` body
  stores `derived` on every reading. The action Ivy's parser generates for a monitor's body
  (`o_c[after5]`) stores its monitor's word and is marked synthetic, and a generated name nested
  under its container (`defN`, `interpN`) stays synthetic. Hover writes the keyword where it wrote
  the editor kind's word (`relation slept`, not `individual slept : bool`; `instance client`, not
  `object client`; `parameter bot_addr : ip.addr`); an action, an export, an import and a row read as
  its statement read as before. The outline shows the keyword as the detail of a row with none, and
  completion writes it before the detail (`relation (X:t) : bool`) unless the detail already states
  its declaration. A `parameter` with a default gets an individual's detail instead of a garbled one,
  and the regular-expression scan's function keeps its parameters and reads a dotted sort whole
  (`(X:t) : ip.addr`). `IvySymbol.from_dict` requires the field: the stored index moves to format
  14, and a cached row without the keyword is read as a miss.
- `ivy_manifest(mode="validate")` checks each requirement's text against its RFC section. A
  requirement's text is a copy of one passage of its section, so validate now looks for it in the
  section's text as `ivy_rfc` serves it for the manifest's `rfc:` document, with whitespace
  collapsed on both sides and case kept, and compares the served text's content hash with the one
  the manifest's `metadata:` records. A text not found, a section the RFC lacks or one with no text,
  and a hash that differs are each a warning, so the manifest is not valid. Each result gains an
  `info` list for what is information, never a warning and never a pass: "Source unrecorded" when
  no content hash is recorded, and "Not checked" when the check cannot run (RFC offline mode with
  nothing served, a fetch that failed) or the document is not an RFC. `validate_manifest()`, which
  every manifest load calls, stays structural and offline. Staleness asks the RFC Editor about a
  manifest's document only when its `rfc:` names an RFC; it read the first run of digits, so
  `MINIP-1` was asked about as RFC 1.
- A delegator keeps a busy sidecar host and drops a gone one. A held host, the session's own
  Language Server or the workspace slot's, whose `/health` gets no answer in time (the read or the
  connect times out) is now kept until it has been busy for longer than the longest runner deadline
  plus the delegation margin, read from the configuration (930 s with the defaults). It was dropped
  at the first check it missed, so while a session's own server ran a long call, the session's next
  calls, for up to 30 s, were answered by another session's server. A busy host that is not held is
  not adopted; a host that refuses the connection, gives no readable answer, or answers for another
  workspace or process is dropped at that poll, as before. While its parent is a confirmed Claude
  Code process and it does not hold its own host, the monitor polls every 2 s, reading the session
  slot each time (it polled every 30 s while another host was held, so a session's own server
  that started meanwhile waited up to 30 s), and reads a held workspace-slot host again every 30 s.
  A call that another
  session's server answers, in a session whose session slot names a port, carries one
  `slot_host_answered:` warning naming that server's session and port, this session's own port, and
  why its own server did not answer (`is not adopted yet`, or `failed its last check (…)`); the
  text shows it once, through the tool's formatter where it prints `warnings`, else as a line after
  the banner. A reply lost in flight carries none. `check_sidecar_host` replaces
  `fetch_qualifying_health` and answers `qualifies`, `busy`, `wrong` or `gone`. `CONTEXT.md` defines
  Busy host and Gone host, and ADR 0003 has an addendum.
- A protocol's stored index keeps the standard library's declarations apart. Every declaration Ivy
  places in a standard-library file of the protocol's include closure, a library module's expansion
  (`vector[t]`) included, is stored once per protocol in `library_declarations.json`, by library
  file, at the line Ivy's parse gives: an instantiated declaration sits on its instantiating
  statement, so `vector[t].append` reads `collections.ivy:160`, not the module body's
  `action append`. None is in a protocol file's own rows. The manifest's `foreign_files` vouches
  for every library file of that closure, the library's own includes too, so a changed `order.ivy`
  makes the index out of date; the include graph and the test scopes are unchanged. Only
  navigation reads them: go-to-definition and references add one location per distinct
  `file:line` after the protocol's own, hover falls back to one when the protocol answers nothing,
  and workspace symbols list up to 100 library matches after the protocol's own, each with
  containerName `library`. A Language Server reads them from its loaded stored index, whether its
  start took the stored index or the live scan. No count, census, dashboard, semantic model or
  graph reads them. Beside them the build keeps `library_contributions.json`, its record of the
  rows each file placed, so an incremental build stores what a forced build stores; a changed
  library file, or a missing record, makes every file parse again. The stored-index format is 13.
- An RFC tag can name an appendix section, exactly as the RFC parser numbers one: `[rfc9002:A]`,
  `[rfc9002:A.1]`, `[rfc9002:A.1.1]`, with named parts as a numbered tag may carry them
  (`[rfc4271:E:tcp_md5]`). Such a tag is kept at parse, so coverage credits it exactly and warns
  about a coarse one (`[rfc9002:A]` reaching `rfc9002:A.1` and `rfc9002:A.10`), and the
  requirement graph and the other tag readers see it as they see a numbered section; until now it
  was dropped, with no warning. A label that only looks like one is still no RFC tag:
  `rfc9002:A1`, `rfc9000:TODO`, `rfc9000:Note.x` and `rfc9002:a.1`. One regex changes,
  `_RFC_TAG_RE` in `core/semantic/rfc_annotations.py`, which every tag reader goes through. No
  stored-index format, manifest or reply field changes.
- An RFC section's text, as `ivy_rfc` serves it in get and section modes, holds no page furniture
  (the footer ending "[Page N]", the form feed and the running header): a page break closes to one
  line break, or to one blank line after a line ending in ".", ":" or ";", and at the end of a
  section it goes. A word the RFC breaks across two lines at a hyphen is rejoined, keeping the
  hyphen unless the RFC writes the word closed and never hyphenated, so RFC 4271's "Sub-" and
  "code" read "Subcode"; a dash or a figure's rule line at a line's end keeps its line break. The
  analyzer's statements and cross-reference contexts (`ivy_extract_requirements`,
  `ivy_manifest mode=refresh`, `ivy_rfc analyze=True`) read the same cleaned text, so no statement
  reads "Sub- code" any more, and a caller's bare `rfc_text` is cleaned against itself. One
  function, `clean_rfc_text` in `core/rfc/parser.py`, does both; the analyzer's own furniture strip
  is gone. No reply field, manifest, stored state or stored-index format changes.
- An `ivy_coverage` call that names a protocol, or infers one, and gives no `relative_path` now
  reads only that protocol's folder, `protocol-testing/<p>/`, as `relative_path="protocol-testing/<p>"`
  reads it, in every mode and on both routes, and names the reading `scope_reading`
  `{path: "protocol-testing/<p>", read_as: "protocol", files}` (the banner's
  "**Scope**: protocol-testing/<p> (protocol, <n> files)"). It read the whole model, so
  `ivy_coverage(mode="stats", protocol="quic")` checked every BGP `rfc4271` tag against quic's
  manifest and warned about each. A protocol that names no folder, a call with a path, and a call
  with neither read as before. On a protocol with requirements the folder answers as a directory
  does: VACUOUS `empty_scope` with its baseline once it is analysed and holds no RFC tag,
  INCOMPLETE while it fills. On a protocol none of whose manifests lists a requirement it answers
  VACUOUS `no_obligations` whatever its tags or analysis window, and the tags such a protocol's
  readings hold give one warning in place of one each: "<N> RFC tag sites (<documents>) name no
  requirement of <p>: no requirements manifest of <p> lists one.", the documents sorted and one
  site in the singular; `coarse_matches` still counts every site. The `protocol` field and the tool
  description name the new reading.
- `ivy_quality`'s description, its markdown and its suggestions name what each mode actually
  returns. The description said a suggestion is `{line, severity, message, category}` and the gate
  returns `failures[]`; neither ever held. Each mode line now names the keys its reply carries
  (suggestions: `type`, `name`, `protocol`, `file`, `line`, `reason`, `priority`, or `message` for a
  `pattern_hint`, with `context` and the optional `total` and `truncated`; gate: `checks` with each
  check's fields and the optional skipped-file keys), and the description names the three suggestion
  types the tool returns, the three priorities, and that an empty list with `context: null` means the
  requirement graph is not built yet or its build failed. Every suggestion about an action or a
  state variable now carries its line, counted from 1 at the tool and from 0 on the Language
  Server's `ivy/smartSuggestions` request; a `pattern_hint`, or a state variable with no symbol,
  shows 0. The tool's `line` argument now orders a file's suggestions by distance from it, line 1
  included. The markdown shows a count by type, a table of the action and state-variable suggestions
  (type, name, file, line, priority, reason; at most 50 rows) and each hint on its own line, in place
  of bare `[priority] reason` bullets. The `context` argument, which the tool ignored, is gone.
- No tool description makes `ivy_index` a prerequisite of another tool any more. Running it changes
  nothing that `ivy_coverage`, `ivy_visualize`, `ivy_diagnostics` or `ivy_analysis` read next, on a
  Language Server's route or the MCP process's, so "Run ivy_index first" leaves `ivy_visualize`'s
  and `ivy_diagnostics`' descriptions and "Run before ivy_coverage, ivy_visualize, or
  ivy_diagnostics mode=full" leaves `ivy_index`'s. `ivy_index`'s first line says what it does: it
  builds or checks a protocol's stored index (.ivy-index/) and never reloads a Language Server's
  model. `ivy_analysis` names the one case it changes: a .ivy file added since the server started
  resolves once `ivy_index` has run. `ivy_diagnostics` says its full mode's semantic and coverage
  layers read the semantic model and the requirement graph. `ivy_coverage` says its requirements
  come from the protocol directory's saved manifests (`ivy_manifest mode=info`), and
  `ivy_extract_requirements` that it writes nothing: a manifest's YAML is saved in the protocol
  directory for `ivy_coverage` to read it. `ivy_readback`'s "run ivy_index first" stays: on the
  route that reaches it, the stdio MCP process, it is true.
- A Language Server in a layered workspace whose session selected no workspace no longer
  compiles at start: its active test entry points are every layer's, so the start-up bulk
  compile would build every test of the workspace. It records the run skipped instead: the
  session's `run_bulk_tier3` phase row ends with status `skipped`, `files` 0 and the reason
  "no workspace selected", one milestone line says why and how to get a compile (start the
  session with a starting workspace, the plugin's `starting_workspace` option or
  `IVY_STARTING_WORKSPACE` for one launch, or send `ivy/recompileAll` from an editor that
  offers it), and no `ivy/compilationProgress` is sent. The analysis pipeline's state gains
  `bulkCompileSkipped`, and the compilation-progress reply `skipped`: the reason, or null, and
  null again once a bulk compile runs. An unlayered workspace, a selected workspace,
  `ivy/recompileAll`, the on-save compile and `IVY_LSP_BULK_COMPILE=0`, which is read first
  and records no skip, are unchanged.
- `ivy_coverage`'s tool description names `analysed` in every mode's return shape and says what a
  reply in the analysis window answers: `analysed.files < analysed.of` (a Language Server still
  analysing) answers INCOMPLETE `still_computing` over the analysed files only. It no longer
  advises running `ivy_index` first: `ivy_index` rewrites a protocol's stored index and never
  reloads a Language Server's model. The test-scope paragraph drops its restatement of how a
  directory and a file are read, which the `relative_path` parameter already gives, and the note
  that a protocol inferred from `relative_path` names no preserved-output home moves into the
  `protocol` parameter's description.
- `ivy_patterns(mode="scaffold")` names, for each file it generates, the template placeholders
  its call left unfilled. Each `files` entry gains `unfilled_placeholders`, always present: the
  `{name}` tokens the template uses, comments included, that the call does not fill, in first-use
  order, each with the description its template's header gives (`null` when no header line names
  it). They are read from the template before substitution, so a one-element enum such as
  `{{role}}` filled to `{speaker}` is never listed. The markdown reply says
  `**Unfilled placeholders**: none`, or lists them, under each file's template line. Scaffold no
  longer invents names: `variant_names` and `roles` fill only `{variant_name}` and `{role}`, from
  their first element, and when omitted those placeholders stay in the text and are listed, where
  they were filled with `type_a` and `client`; `{role_a}`, `{role_b}` and `{variant_N}`, which no
  template uses, are no longer filled. A template's `# Placeholders:` lines come back as written.
  The tool's description names the new field and the first-element rule. A corpus test pins each
  pattern template's header to declare exactly the placeholders it uses, and the glossary gains
  **Template placeholder**.
- `ivy_index`'s refusal of a fast build over a full-parse (`ast`) index names no override. It
  ended "or pass allow_tier_downgrade to overwrite", a parameter the MCP tool does not take and
  one the plugin tells an agent never to reach for; on the command line the flag is
  `--allow-tier-downgrade`, and it stays in `--help`. The refusal and its log line now say what
  the fast build would replace, that nothing was written (the refusal), and to re-run without
  `fast`. Through the MCP tool, each refused protocol's error, and so the outcome's detail, then
  names the full build in a shell, which no call timeout limits: the server's own interpreter
  running `-m ivy_lsp index` on the protocol's absolute directory, quoted so it runs as written.
- The readers of RFC tags speak only of RFC tags. `ivy_coverage`'s `stats` and `matrix` warn "The
  semantic model holds no RFC tag for this scope, so no requirement is credited." where they said
  "Semantic model contains no RFC annotations. Run ivy_index to build the workspace index and
  populate the model, then retry.": once the index is built a scope may simply hold no RFC tag, and
  the warning now states only what was read. The untagged-assertion hint
  `ivy.rfc.missingBracketTag` and its quick fix are gone from the Language Server and from
  `ivy_diagnostics`, since an assertion that only relates to a requirement carries no RFC tag;
  `ivy.rfc.tagDuplicate` and `ivy.rfc.tagGap` are gone too (two assertions may check one
  requirement, and the sections a file cites are not a numbered sequence), and so is the
  registered but never emitted `ivy.rfc.tagFormatError`. The orphaned-tag diagnostic is unchanged.
  The quality gate's `annotations_exist` check counts the RFC tags the coverage stores read
  (`parse_file_rfc_annotations`), its detail "N RFC tags found", so a local requirement label and
  the tag of a commented-out assertion count for nothing, and a protocol whose only brackets are
  local labels fails it at the comprehensive level. `ASSERTION_RE` and `BRACKET_TAG_RE` leave
  `core/patterns.py` with their last readers, and the engine's prose says "RFC tag" where it said
  "bracket tag".
- A Language Server's sidecar binds a loopback port the operating system picks, instead of
  searching 19847 to 19857, so it starts however many servers already hold ports on the
  machine. Before, a server that found those eleven ports taken logged "No available port
  found in range 19847-19857", wrote no slot and served no MCP tools for the rest of its
  life, which left its session with no route of its own. Both slots, the workspace slot and
  the session slot, carry the bound port, and every reader already takes the port from a
  slot.
- A model or graph build the standalone MCP process starts now waits for the stored-index
  load to end, success or failure, with no bound of its own, then reads what the load left.
  Before, a tool call that arrived while the process's background thread was still loading
  the stored indexes started a build that read no context and rebuilt every protocol from
  source (minutes, holding the build lock), and reported its protocols as "no index" to be
  rebuilt "again at every start until re-indexed" although the indexes existed. The log shows
  `[MCP-INDEX] <Subject> build waits for the stored-index load` and
  `[MCP-INDEX] <Subject> build waited <n.n> s for the stored-index load, which <loaded|failed>`;
  the build's reporting deadline still counts from when it takes the build lock. A tool call
  that needs the model during the load waits up to 5 s, then answers INCOMPLETE
  `still_computing`, message `Semantic model build is queued, waiting for the stored-index
  load`, note `The build reads the stored indexes once they have loaded. Try again shortly.`,
  and the model status reads `{"state": "queued", "waiting_for": "stored_index_load",
  "waited_s": <seconds>}`, where `waited_s` is the seconds the stored-index load has run so far
  (the builder's own `queued` status uses the same key for the seconds since its build was
  requested); a call that needs the requirement graph waits up to 5 s, then takes the graph's
  usual not-ready answer. `ivy_status(mode="health")` reports `workspace_context`
  as `loading (<s.s> s so far)` during the load, besides `loaded`, `unavailable (<error>)` and
  `unavailable (not loaded)`, and never waits. `ivy_readback` (`record` and `report`) waits up
  to 5 s for the load, then answers INCOMPLETE `still_computing`, `The stored indexes are still
  loading; try again shortly.`, where it used to say to run `ivy_index` first while the index
  existed. A build without a protocol's stored index names its cause per protocol: `no stored
  index`, `stored index refused: <reason>` (the load now records why it refused an index: an
  unreadable or corrupt manifest, or another format version), `the stored-index load failed:
  <error>`, or `stored indexes not loaded` (a server that never loads). "Rebuilt in memory
  only, and again at every start until re-indexed" now lists only the protocols for which that
  is true (a refused index, or a loaded index that is stale or of another engine version); the
  others get "Rebuilt in memory only, because <cause>: <protocols>.", which predicts nothing.
  An `ivy_index` build that finishes during the load is read: the load runs again before it
  ends, so the newer index on disk wins, with `[MCP-INDEX] An index build finished during the
  stored-index load; loading the stored indexes again`; only the file-list caches are dropped
  then, never a model or graph build. The Language Server's own sidecar is unchanged: it loads
  its context synchronously and never had the race.
- Every `ivy_coverage` reply names how it read `relative_path`: `scope_reading`
  `{path, read_as, files}` in `matrix`, `stats` and `gaps`, where `read_as` is
  `test_scope` (a file the requirement graph holds a test scope for; `files` is that
  test scope's file count, as `ivy_analysis(mode="scope")` reports it), `directory`
  (the discovered `.ivy` files beneath it), `file` (1), or `whole_model` when no path
  is given. Counts and outcome are unchanged. `diff` reports `baseline_scope_reading`
  and `current_scope_reading` side by side and warns when they differ. A path placed
  and named as a test that holds no test scope is refused in every mode, ERROR
  `no_test_scope` (a new reason), naming the cause: no requirement graph, a graph that
  holds no test scopes at all, or a graph that does not hold this test. It used to be
  read silently as that one file, and against the MCP process's fallback graph, which
  holds no test scopes, it raised `AttributeError`. The context banner's Mirror part
  gives way to a Scope part read from `scope_reading`; `_context` no longer carries
  `mirror` or `closure_size`, and the empty-scope `stats` reply drops its `scope` key.
  The scope manager's placement read is a module function,
  `placed_as_test_in_workspace`, which the coverage tool calls too.
- Every MCP tool result shows a source line counted from 1, as an editor and `Read` count
  it, in its structured fields and its text alike: `ivy_coverage`'s matrix assertions and
  their Location column, its trivial-assertion witness (also inside the outcome's
  evidence) and the `gaps` lines; `ivy_visualize`'s actions, monitors, state variables,
  rows and nodes; `ivy_search`'s `line` and its `<file>:<line>` id; and the lines of
  `ivy_patterns` and `ivy_propagation`. A line of 0 means the item has no location (a
  pattern with no single line, a state variable with no symbol), as it already did for
  diagnostics. The two tools that take a line, `ivy_readback(mode="prepare")` and
  `ivy_quality(mode="suggestions")`, take it counted from 1 too, and `ivy_readback`
  refuses a line below 1. The Language Server's own requests (`ivy/actionRequirements`,
  `ivy/coverageGaps` and the other views an editor client reads) and the rows the engine
  stores keep counting from 0, and a requirement or invariant id, a graph key, keeps the
  0-based line it was built with. Lines from Ivy's own output (`ivy_verify`,
  `ivy_compile`, `ivy_model_info`) and from `ivy_diagnostics` already counted from 1 and
  are unchanged. A preserved coverage output written before this change holds 0-based
  lines.
- A stored index (`.ivy-index/`) holds the include graph as the server resolves it: each
  file's own `include` lines, resolved from the including file's folder, then the
  workspace's layers, then Ivy's standard library, into another protocol's files, which
  are read for their own includes in turn, up to a standard-library file. A path outside
  the protocol is stored relative to the protocol directory
  (`../quic/quic_utils/quic_time.ivy`) and normalized wherever it is joined, and two files
  with one basename resolve as the server resolves them. A start from stored indexes thus
  finds the same test entry points and scopes as a scan, also for a test whose exports sit
  in another protocol's files, and the scopes the MCP tools read from a stored index name
  those files. The manifest lists every such file under `foreign_files`, and a removed or
  changed one makes the protocol stale. A stored scope loads with canonical absolute
  paths, so a tool's `scope=` argument matches the files it filters. The stored-index
  format is 4: an index of format 3 is not loaded and must be rebuilt.
- The analysis pipeline reads the indexer's current requirement graph each time it
  enriches it with a compile's actions or filters a bulk pass by test scope, so after the
  editor's Re-index a compile's actions and a module a test started including reach the
  graph the re-index built. A Re-index stops the running bulk Tier 1/Tier 2 pass, waits
  for it to end and clears the record of analysed files, so the pass after it gives every
  covered file Tier 1 and every test-scope file Tier 2, a stored-index start included; a
  bulk pass asked for while another runs cancels it, so two never run at once. A test's
  compile-found actions belong to its latest successful compile: rewriting or removing
  the test's rows (the fast scan, the deep index, an open, a save, an includer pass, a
  re-index) keeps them, a newer compile replaces them, and Clear cache or the test
  leaving the workspace drops them. A parsed action of the same name wins, one that
  several tests' compiles find is filed under the first of them by path, and a stored
  graph never holds them. The coverage hints, a file's suggestions and an action list
  filtered by file leave them out, so no hint is put at line 0 of a compiled test. See
  `docs/adr/0006-a-compile-found-action-belongs-to-its-tests-latest-compile.md`.
- A test is identified by its placement and name, not by its own `export` lines. A file
  with `_test` in its name and a folder on its path, below its protocol directory, that
  ends in `_tests`, whose include graph reaches exports, is a test entry point and is
  compiled as a tester; a file with export lines of its own that is not placed and named
  as a test is a verification harness, which keeps its test scope and its on-save check
  but is never compiled as a tester. Tier 3, `ivy/compile`, the start-up bulk compile
  and "Recompile all" take test entry points only; the deep check, `ivy/verify`,
  `ivy/showModel` and `ivy_model_info` fall back to an enclosing harness. A test whose
  exports all come from what it includes, such as the QUIC stream tests, is now a test
  on a cold start too, and is compiled and checked on its save. `ivy/compile` says when no
  test entry point encloses a file, or when the index is still being built or is not
  available. Export rows hold only their own file's declarations, and
  `INDEX_FORMAT_VERSION` is 3: a stored index of another format is not loaded (a WARNING
  says to rebuild it) and reads `stale_major`, so a build of all protocols rebuilds it.
  See `docs/adr/0005-a-test-is-identified-by-placement-and-name.md`.
- A compile result is also stale when its own file on disk no longer holds the text it
  compiled, if the file held that text when the compile was submitted (a compile of
  unsaved text is never checked against the disk). A compile that delivers after its
  file on disk stopped holding the text it compiled (a newer save, say) gives no
  enrichment, and the bulk run counts it `stale`. Of two submissions of one file, the
  one asked for later wins: an older one that registers after a newer one is delivered
  `superseded` without compiling, and a file's Tier 3 row keeps the result of the
  submission asked for last, whatever the wall clock does. Every delivered result, a
  cache hit's included, carries `submission_order`.
- A compile result is stale when a file it read changed while it compiled (its
  include closure, walked when the compile is submitted and again before its result is
  delivered, differs between the two walks: `closure_changed` on the result and on
  `CompileResult`) or when the compile manager withdrew it. A compile whose closure
  made no digest when it was submitted is never stale for a closure change.
  Re-analysing a file, or holding unsaved text, no longer discards a compile's result:
  a Tier 1 run during a compile (a fresh start's re-analysis, a start from a stored
  model, a re-index during the first bulk run, an open, a change with no save, or the
  close of a document that held unsaved text) used to count the bulk compile's result
  `stale` and drop the on-save compile's result unrecorded, while an edit to an
  included module during a compile was never caught. A stale result still gives the
  requirement graph nothing; a stale bulk result that is a success or a compile error,
  and not a cache hit, still counts toward the next run's estimate. A cache hit, in
  the Language Server (a save's or the bulk run's) or the MCP process (a tool's), now
  supersedes a running or queued compile of the same file, and a bulk compile so
  withdrawn counts `stale`. When a second save withdraws the first save's compile
  before its result is in, that compile's `superseded` result is now recorded instead
  of dropped, unless a later submission's result is already recorded: a file's
  on-save record is never replaced by the result of an earlier submission. The
  pipeline's per-file generation counter is removed.
- `ivy/reindex` reads the workspace from disk again. A file added since the server
  started is found, staged in its layer folder and indexed, so a test that includes it
  resolves the include and compiles. A file removed leaves the file list, its layer
  folder, the indexes, the semantic model, the analysis pipeline's record of analysed
  files and the compile cache, and the editor is sent an empty diagnostics list for it.
  The staging folder keeps its path: each name is re-linked in place, a new link renamed
  over the old one, and names gone from disk are removed last, so a compile running
  meanwhile never finds a kept name missing. `ivy/clearCache` no longer deletes the
  staging folder, which left every include unresolved until the server restarted: it
  does what `ivy/reindex` does, then forgets every compile result the language server
  holds, so its next bulk compile compiles every test again. The MCP process's compile
  cache is not touched.
- Importing the engine no longer builds its configuration. A parser session reads the
  configured lock timeout (`IVY_LSP_LOCK_TIMEOUT`, or `lock_timeout` in `.ivy-lsp.yaml`)
  when it is built, not once when `ivy_lsp.core.parsing.parser_session` is imported, so a
  session built after the configuration is rebuilt waits the new value. The module
  constant `_DEFAULT_LOCK_TIMEOUT` is removed.
- The compile cache is keyed on a compile's include closure: the file's text and every
  file its includes reach, resolved as the compiler resolves them (the compile's
  directory, then Ivy's standard library for the file's `#lang` version), each by its
  real path and the hash of its bytes. An edit to any included file, made by any means,
  makes the next compile of the file run afresh. The key was the file's own text only,
  so an edit the Language Server never heard of (a shell, a git checkout, another
  session), or one made while a compile ran, was served the old compile for up to
  `compile_cache_ttl`. The closure is walked when a compile is submitted and again
  before its result is delivered: a result whose closure changed in between is
  delivered but not cached, and a closure file that cannot be read or lexed leaves the
  compile uncached. The MCP process's compile manager (`ivy_assumptions`) caches again,
  with `compile_cache_ttl`, which now only bounds an entry's age. The compiled-model
  command (`ivy/compiledModel`) and the bulk compile's start estimate count an entry
  only while its closure is unchanged, and the on-save compile enriches the
  requirement graph from the record it delivered (`CompileResult.ir`), never from a
  lookup by path. Each walk lexes every closure file with Ivy's lexer: about 0.45 to
  0.6 s on QUIC and apt tests (about 1 s per compile, two walks) and about 0.1 s on
  bgp and minip tests.

- A save's deep check runs through the server's Ivy runner, on the document or the
  test that includes it, and the document shows only the diagnostics whose file is its
  own (by basename) and those that name no file. It showed every diagnostic of the
  test's run on the document, at its own line number, whatever file Ivy named. A check
  that cannot run or times out leaves the document no deep diagnostics, as before.
  `run_deep_diagnostics` and `parse_ivy_check_output` are removed from
  `ivy_lsp.lsp.diagnostics.compute`; `diagnostics_from_run` converts a run's
  diagnostics.
- The editor's `ivy/verify`, `ivy/compile` and `ivy/showModel` start Ivy through one
  runner, `IvyRunner` in `ivy_lsp/core/ivy_run.py`, and the server's status reads its
  readiness. `ivy/verify` publishes only the diagnostics whose file is the document (by
  basename) and those that name no file; it published every diagnostic of a run on the
  document, at its own line number, whatever file Ivy named. Its `diagnosticCount`
  counts what is published. When Ivy cannot run, the three commands answer with one
  sentence naming every Ivy module the server's interpreter cannot import. The status's
  `toolAvailability` (`ivyCheck`, `ivyc`, `ivyShow`) says whether that interpreter can
  import each Ivy module, read at each request; it reported console scripts on `PATH`,
  read once per process. A compile's staged file that cannot be removed is logged at
  WARNING with its path.
- The engine runs on Python 3.11 and later only. `requires-python` is `>=3.11`,
  with one version classifier, a CI matrix of 3.11, and 3.11 for black, mypy and
  pyright. Every engine start checks the interpreter first
  (`ivy_lsp/python_floor.py`, imported before anything else by
  `ivy_lsp/__main__.py`) and, below 3.11, exits with one line:
  `ivy-lsp needs Python 3.11 or newer; this is Python <version> at <path>`.
  Importing the package alone does not check. The `dev` extra now declares
  `pytest-xdist` and `pytest-timeout`, which the suite command uses. See
  `docs/adr/0004-the-engines-floor-is-python-3-11.md`.
- `ivy_assumptions` compiles through the MCP server's own subprocess compiler,
  in the file's own layer directory. A test whose include shares a basename
  with another layer's now compiles against its own copy: minip's
  `ping_server_test.ivy`, which failed with `redefining byte` against apt's
  `byte_stream.ivy`, compiles. The tool always runs in the MCP server, never the
  Language Server's sidecar, and on the tool thread pool rather than the event
  loop. Every call compiles afresh, so an edit to an included file is seen at
  once, and two calls on one file take turns instead of cancelling each other.
  A failure that is not a compile error (a stalled queue, a crash, a timeout, a
  compile that never reported) now says what happened instead of asking for
  the file to compile.
- `ivy_assumptions`' default budget is `compile_timeout + 60` s (360 s at the
  default `compile_timeout`), scaled by `tool_timeout_scale`; a
  `tool_timeouts.ivy_assumptions` row or `IVY_LSP_TOOL_TIMEOUT_IVY_ASSUMPTIONS`
  still sets it. A call whose budget runs out while it waits for its turn on a
  file now leaves without compiling.
- Each axiom and conjecture a compile reports reads `[label] formula`, as Ivy
  prints it.
- The in-process compile path is gone (`CompilerSession`, and `CompilerAdapter`
  without a manager, which now raises `TypeError`), so no compile holds the
  parser lock. `CompilerManager.compile_sync` waits for its submission's result
  however long it is queued, the queue's stall clock bounding the wait, and
  reports "Compilation did not complete" only for a started compile with no
  result `compile_timeout + 10` s after its start. A compile whose waiter fails
  unexpectedly is delivered as `crashed` rather than never. When the Language
  Server cannot build its compiler manager, it runs with Tier 3 compilation off
  and says so, instead of compiling in its own process.
- A Language Server start compiles each active test once, in the bulk compile.
  The bulk compile starts when the deep index ends, beside the bulk analysis,
  and starts as well when the bulk analysis is disabled or a cached semantic
  model lets it skip; `IVY_LSP_BULK_COMPILE=0` still turns it off. The deep
  index no longer compiles the entry points it parses: until now it compiled
  each one inline, and the bulk compile then compiled it again, mostly from the
  compile cache. The bulk compile's finished line now counts the results the
  compile cache served, after the attempted count (`110 ok, 129 failed
  (compile_error 129) of 239 attempted (cache_hits 0) in 379.7 s`), a cached
  compile error included, and every `ivy/compilationProgress` notification
  carries the running count as `cacheHits`. `tier3Pending` in the pipeline
  state, and so the monitoring view's `tier3.pending`, counts the bulk
  compile's outstanding submissions. `AnalysisPipeline.run_tier3_background`
  no longer takes `track_state`. Five deep-index failures logged at DEBUG or
  INFO (a deep parse that raises, a Tier 1 run after a failed parse on either
  path, indexing a parallel worker's result, the progress callback) now log
  a WARNING with the file and the traceback.
- `gate_dispatched` takes an optional `preserved_output`: a verification or
  trace-analysis gate's dispatch row carries the judged run's preserved output, the
  pointer or the reason nothing was kept, which the plugin's gate tally writer cites
  in the gate's determination. Mirrors the plugin's registry.
- `pending_dispatch` and `workflow_resumed` are no longer registered journal event
  types. `ivy_workflow_state(action="append_journal")` refuses either as an unknown
  event type, as it refuses `context_switch`: after a SOUND plan gate the plugin's
  orchestrator now dispatches in the same turn, so nothing writes the pair. Archived
  rows of both stay readable through `get_journal`, and a `pending_dispatch` written
  under its old `reason` field reads back as written. Mirrors the plugin's registry.
- A call is delegated only to a Language Server holding the caller's workspace
  selection. A sidecar's `/health` body now states
  `"selection": {"group", "layers"}` (the layers empty for no workspace), once
  it has restored its session's selection. The delegator keeps it with the
  port at the polls it already makes and compares the layers in scope before
  each send; when they differ, or the host states none, the call runs in the
  delegator, the delegation record closes `not_sent` with the reason, and the
  route line names both selections. A session that switches its selection
  after its start therefore runs its delegable calls locally until it
  relaunches, since a running Language Server keeps the selection it started
  with. ADR 0001 has the addendum.

- A sidecar whose `/health` body carries no `budgets` object is now reported
  when a delegator adopts it, at WARNING, the way a budget mismatch is: its
  budgets cannot be compared with this process's. Until now the client logged
  only a DEBUG line for it. Every sidecar has sent `budgets`
  since the delegation transport landed, so only one still running from before
  then sends such a body, and the delegator still adopts it and waits its own
  deadline.

- A bare RFC tag on a requirement (`# [4]`, with no `rfc<N>:` prefix) now
  links COVERS edges only to its own protocol's manifest entries: those of the
  manifests inside the protocol directory that holds the requirement's file.
  Until now it expanded under every loaded manifest's prefix, so a server
  rooted above several protocols linked, for example, an apt or coap
  requirement to quic's and bgp's RFC entries, and `ivy_search` showed that
  text as the predicate's description. A requirement whose protocol has no
  manifest, or whose file lies in no protocol directory, links nothing through
  a bare tag. Inside its own prefix a bare tag still prefix-expands (`[4]`
  links every `rfc9000:4.*` entry); a qualified tag still matches every loaded
  entry; coverage numbers and annotation diagnostics are unchanged.
  `RequirementGraph.wire_coverage_edges` takes the protocol directory to
  manifest ids mapping that the new `load_manifests_by_protocol_dir` returns.
- Each session keeps its own workspace selection. `ivy_workspace(set)` and
  `clear` save it in `workspace.json` at the top level of the session's Session
  folder, and both servers restore their own session's file at a start, the MCP
  server before its pre-warm and the Language Server before its first pass. A
  session with no file has never chosen and starts from the starting workspace:
  `IVY_STARTING_WORKSPACE`, else the plugin option `starting_workspace`, read by
  `infra.config.starting_workspace()` (variable first; six ASCII whitespace
  characters stripped), resolved against the root's groups, else no workspace. A
  starting workspace naming no group selects nothing, with a warning. A cleared
  file is kept, so a resumed session stays cleared; an unreadable one counts as
  no file. With no session resolved, a choice is kept in memory only and the
  reply's `note` says so. `set_by` gains `starting_workspace`, and `get` then
  adds `source` and, when nothing is selected, `note`. Each server logs one
  `Workspace selection at start: …` line. `<root>/.ivy-workspace-state.json` is
  no longer read or written; `ActiveWorkspace.load` returns `None` for a missing
  or unreadable file, and `WorkspaceContext.load_active_workspace` takes the
  session id (its marker tie-break, which nothing wrote, is gone). ADR 0001
  gains a dated addendum.
- The editor's `ivy/verify`, `ivy/compile` and `ivy/showModel`, and the deep
  check every save runs, now run Ivy through `core/verification.py`'s runners,
  as the MCP tools do: under the server's own interpreter, from the file's own
  layer staging directory (the flat root only in an unlayered workspace). Until
  now they looked `ivy_check`, `ivyc` and `ivy_show` up on the search path and
  staged through the flat root, where one copy per basename across every layer
  could let a test include another layer's same-named file. The result keeps
  the shape the VS Code extension reads (`success`, `message`, `output`,
  `duration`); `message` is `OK` on success and the runner's error summary
  otherwise, and the work-done progress is kept. When `ivy.<module>` is not
  importable by the server's interpreter, each command answers with the MCP
  tools' sentence and the save publishes no deep diagnostics. The compile no
  longer adds Homebrew's include and library directories: `ivyc` names its z3,
  OpenSSL and `Z3DIR` directories itself. `run_ivy_check` gains `coi`, and
  `run_deep_diagnostics` takes `staging_dir` and `resolver` in place of
  `ivy_check_cmd` and `cwd`.
- A result the MCP server delegates to a Language Server now carries the calling
  session's `_context`, as a local run of the same call would, plus the route
  that ran it: `route` (`own` or `slot`, or `null` when not recorded) and
  `host_session_id`. A block the host sent is replaced, and the
  `delegation_end` row's `host_context` says whether there was one. The text is
  rendered again on the caller's side, so it opens with the context banner,
  whose new `Sidecar host` part names the route; with no active workspace the
  route is the whole block and the whole banner. An error result is stamped and
  keeps its error text; a result with no structured dict gets the route's banner
  line in front of its text; a reply lost in flight is stamped with the route of
  the host that went silent. Until now a delegated result carried no `_context`
  and its text no banner, while a local one carried both.

- The Ivy install check's canonical root is now the `ivy/` package directory
  itself. Inside a PANTHER checkout it is `<panther_ivy>/ivy`, so an Ivy
  installed anywhere else in the checkout, such as the copy in a submodule's own
  virtual environment, reads `match: false` and warns, or refuses where
  `ivy_install.refuse_on_mismatch` is on. Until now the root was the
  `panther_ivy` directory, which holds those environments, so such a copy read
  `match: true`. A configured `ivy_install.canonical_root`
  (`IVY_CANONICAL_ROOT`) names an `ivy/` directory, and outside PANTHER the
  root is the `ivy/` directory holding the imported module. Pinned by
  `tests/test_ivy_install_detection.py`.
- `ivy_compile`'s tool description names each diagnostic's `source`:
  `ivy_check` (Ivy's front-end check), `ivy_error` (an Ivy error traceback),
  `cpp_compiler` (the host's C++ build of the generated code) or
  `python_exception`. It also says that a result whose only error comes from
  `cpp_compiler` means the front-end check and C++ generation passed and the
  host's C++ build failed, so a compile on a host that lacks a header the
  generated code includes (`linux/if_packet.h` on macOS) reads apart from an
  error in the model. Its two older sentences stay. Pinned by
  `tests/test_compile_description.py`.
- Migrated five raw-dict emit sites in `ivy_lsp/mcp/tools/diagnostics_tool.py`
  (lexer error, orphaned RFC tag, missing assertion bracket tag, missing
  `_finalize`, exported action without monitor) to construct
  `IvyDiagnostic` and convert via `.to_mcp_dict()`. Source strings now
  match the registry descriptors (`"ivy-lsp"`, `"ivy-lsp-semantic"`,
  `"ivy-semantic"`); the coined `"ivy-pattern"` and `"ivy-lsp-lexer"`
  source values are gone, unifying the LSP and MCP wire contract.
- MCP `ivy_diagnostics` responses now include `code` and `explanation`
  fields on each diagnostic (additive — pre-existing fields `line`,
  `severity`, `message`, `source`, and the envelope-level `by_source`,
  `error_count`, `warning_count`, `hint_count`, `info_count`,
  `layer_errors`, `partial`, and scope metadata are unchanged).
- Tightened `RAW_DICT_PATTERN` in `tests/test_no_raw_dict_diagnostics.py`
  to require `severity|code|message` (dropped `file` from the alternation).
  The previous regex caught `(file, line)` location anchors as
  diagnostic-shaped, producing false positives for coverage and
  propagation analysis records that legitimately are not diagnostics.
- Cleared the audit-fence ALLOWLIST. The set is now empty; new
  transitional entries require an issue link before re-introduction.
- A session's delegated MCP tools follow its own Language Server. A
  Language Server whose parent is a confirmed Claude Code process writes a
  session slot, `ivy-sidecar-<workspace hash>-<Claude Code pid>.port`,
  beside the workspace slot, and names that process as `claude_code_pid`
  in `/health`. A session's MCP server holds its own Language Server's
  port first and the workspace slot's otherwise, is no longer re-pointed
  when a peer's Language Server starts, and drops a held port that stops
  answering. A server whose parent is not the Claude Code process keeps
  the workspace slot only. `start_mcp_http_thread` returns a fourth value,
  the session slot's path. See
  `docs/adr/0003-a-sessions-delegated-tools-follow-its-own-language-server.md`.
- A save of an `.ivy` file parses its text once, where it parsed it three
  times on the one parser lock. An open or a save whose own-file re-index
  landed hands that re-index's parse to Tier 2 when the buffer is the content
  the index read; any other buffer (one that differs from the disk, a CRLF
  buffer) is parsed as before. A save cancels the file's pending change job:
  one still waiting never parses, one already analysing never publishes, and
  each cancel is logged as a superseded event with step `change job`.
  `run_tier2` uses a parse it is handed even when that parse failed, with no
  second parse, and its `analysis_tier2` record says whether its parse was
  `handed` or its `own`. `AnalysisPipeline.analyze` takes a keyword
  `parse_result` and hands it to Tier 2.
- An open or a save of an `.ivy` file whose disk content is what the index
  last read from it starts no includer pass: the files that include it are
  not parsed again, and the open ones among them are published again from
  their cached parses. The skip is logged in the `includers` phase as
  `Includer pass skipped`. The fast index and every re-index record a hash
  of the content they read, apart from the hash of the content a parse was
  made from, which still alone lets an open publish without a parse. A file
  with no such record (one the fast index served from its cache, or one a
  stored index supplied) starts the pass as before. `ReindexPass` has a new
  field, `unchanged`.
- A document whose diagnostics were made while the Language Server was
  still setting up is published again, in full, when set-up ends. An open,
  change or save whose handler starts during set-up marks its document; one
  that starts after set-up, or a close, takes the mark away. When set-up
  ends with the analysis pipeline built, each marked document is re-indexed,
  analysed and published as an open is, its includer pass following the
  open's rule, and each replay is logged in the `setup_replay` phase as
  `Open published again after set-up`; with no pipeline nothing is replayed,
  and the skip is logged there. `publisher.register` returns the entry the
  server calls at the end of set-up.

### Added

- A requirement record keeps its manifest entry's `note` and `witness`. `RfcRequirement` gains both,
  read by `load_requirement_manifest` as the manifest writes them, `""` when an entry has none or
  writes the key with no value; an entry's `reason` is not read. No reply carries them yet. The
  stored index moves to format 18: an index stored at 17 holds requirement records with neither, so
  the engine refuses it until a build rebuilds it.
- A corpus test compiles one protocol scaffolded pattern by pattern on the TCP path.
  `tests/test_pattern_catalog_corpus.py` scaffolds the variants file, the symmetric entity,
  either serdes pair and the TCP shim through `ivy_patterns`, writes them beside two author files
  and a test entry, and runs Ivy's `ivy_to_cpp target=test build=false` on the entry. Two more
  tests read the corpus with Ivy's parser: the TCP shim's `net.recv_tcp` hands what arrives to the
  `behavior` of the symmetric entity's Ivy instance, which the entity declares beside the
  implementation's (a compile accepts a receive handler that calls nothing); and scaffold's
  `dependencies` for each shim name exactly the patterns whose files it includes.
- A corpus test compiles one protocol scaffolded pattern by pattern on the UDP path.
  `tests/test_pattern_catalog_corpus.py` scaffolds the variants file, the asymmetric entity,
  either serdes pair and the UDP shim through `ivy_patterns`, writes them beside three author
  files and a test entry, and runs Ivy's `ivy_to_cpp target=test build=false` on the entry: Ivy's
  parse, type check and C++ emission, with no C++ compiler (Ivy's `udp_impl` includes Linux
  headers). Three more tests read the corpus with Ivy's parser: each pattern template's new
  `# Author writes:` section lists every author file the template includes, and only names the
  template uses; the UDP shim's serdes reads the message the variants file declares, and the shim
  includes that file; the symmetric entity reads a serdes instance the TCP shim declares. The
  glossary gains **Author file**.
- The session's `events.jsonl` records where a request, a call, a phase and a process
  spend their time and memory. Every row carries its writer's `pid`. A Language Server
  request writes `request_start` at dispatch and `request_end` when its response is sent
  (ok, error or cancelled), with the time to the answer and its waits; the dispatch-time
  `request` row is gone, and the debug tracer's handler-end row is `request_trace`, with
  the request's call id. A notification names its document, and a push delivered to the
  client writes a `publish` row timed from that document's latest open, change or save.
  `call_start`/`call_end` and the delegation rows are written whatever `debug_log` says,
  each early exit (a refused `timeout`, the install gate, a queue timeout) writes both
  call rows, and `call_end` carries `queue_ms`, `executor_ms` and `parser_lock_ms`; a
  delegated call names its caller (`caller_call_id`, `caller_session`) through `_meta`.
  The tool executor, every event loop's default executor, pygls's pool and the bulk
  pass's pool run each job in its submitter's context, so a call id and its waits reach
  every thread. A timed phase restores the id it set and ends with its fields, peak
  memory and parser-lock wait, a cancelled one with status `cancelled`; the deep index
  (complete or interrupted, with files done and total, its log line agreeing), the bulk
  Tier 3 compile, the model and graph builds and each server's start-up workspace
  selection are phases, and a bulk pass's Tier 2 row carries its parse's `parse_ms` and
  `parse_lock_ms`. Each engine process writes a `footprint` row every 60 s and one at
  exit, before its children are killed: current and peak memory, CPU seconds and its
  living descendants. psutil joins the dependencies (`>=5.9.0,<6.0`); without it a
  footprint row says what it lacks.
- A profiled run's switch, `IVY_LSP_PROFILE`, read only from the environment: `yappi`
  (the wall clock), `yappi-cpu`, `memray` or `memray-native` starts that tool in the MCP
  process (`--mcp`) and the Language Server, every thread included, and in their spawn
  children (the index pools' workers and each compile worker). A profile is written beside
  its process's log and named after it (`<log stem>.yappi-wall.pstat`, `.yappi-cpu.pstat`
  or `.memray.bin`; a child adds `.child-<pid>`), just before the server's `os._exit` and
  at a normal end; a yappi-profiled child also saves every 30 s, through a temporary file,
  because the server kills its children at exit. A value the server does not know, or a
  tool it cannot import or start, stops the server at its start with one CRITICAL line; a
  child that cannot start the tool warns once and runs unprofiled. Under yappi, ply's two
  `NullLogger` classes answer only the names they lack: their `__getattribute__` answered
  `__class__` with the logger itself, which yappi took for a type, so every process that
  built the Ivy lexer under yappi died by SIGSEGV. Neither tool is installed: the new
  `profile` extra records their pins (`yappi==1.7.6`, `memray==1.20.0`) for a lab folder
  put on `PYTHONPATH`.
- A requirement manifest entry whose RFC sentence carries no BCP 14 keyword stores
  `level: NONE`, which the manifest validator accepts as a sixth level beside `MUST`,
  `MUST NOT`, `SHOULD`, `SHOULD NOT` and `MAY`: such an entry loads with no warning, and
  the invalid-level warning lists the six. Coverage's `by_level` (in `compute_coverage` and
  `ivy_coverage`) gets a `NONE` bucket, and the hover and code lens print the level as they
  print any other. A level outside the six still warns, and so does a YAML null level
  (`level:`, `~`, `null`), which is no level and never reads as `NONE`.
- `ivy_coverage` (every mode) and `ivy_index` (every path), run in a Language Server, name
  the files that server counts from text the disk does not hold, each kind with a warning:
  `unsaved_documents` (`[{path, version}]`, open documents whose text differs from disk,
  such as a file Claude Code's client opened with the text of an earlier edit because the
  server started during its edits) and `changed_on_disk` (`[{path}]`, files not open that
  another program changed after the server read them; the server watches no files). Each
  key appears only when it names a file. Nothing is removed from the counts, and the
  outcome is unchanged. The disk is read at call time and compared with the semantic
  model's record of the text each file's rows were made from; the record is never
  pickled, and the rows a stored index supplied are vouched for by its manifest's digest
  of each file. A document opened while set-up had no workspace context yet is noted as
  holding unsaved text when set-up ends, so a later close gives the semantic model the
  disk text back.
- `ivy_workflow_state(action="standing")` returns a home's Standing report, derived
  afresh on every call and never kept: what is still undecided (open question and
  research tickets, each open effort's fog), what is still to do (open work tickets),
  and who decided the rest (one line per current answer, with counts by decider and by
  Contribution, the latest gate determination per subject and gate with how many came
  before, and a prompt where two current answers share a subject). A ticket line shows
  its standing, frontier and deferred marks, its claim's age and each blocker's
  standing; a blocker in another home is read for its standing only. `effort_id`
  narrows to one effort, whose answers are reached only through its question tickets'
  closes; `limit` shortens each section and the report says how many lines it left out
  of which. A fixed footer names what the record cannot see and the home's store size.
  The result is the report's text plus `counts` and `left_out`.
- `ivy_workflow_state(action="dossier")` writes a home's Derivation dossier, rendered by
  code: each subject's current answer, then every determination on its chain oldest
  first, word for word in fenced blocks under a `Source:` caption, with what each one
  cites. Every pointer is resolved again; a write-time "unresolved" is kept apart from
  "unresolvable now", and a journal row's stored payload copy is flagged when the live
  row differs. Each block is compared byte-exact with its source and the result is
  written into the header, beside the generation time, the PANTHER and plugin commits
  with dirty marks, and the body's digest. A preserved output up to 64 KiB is inlined
  and a larger one carried beside the dossier. The b1–b5 cells read "no AI output
  cited", a stored check's result, or "not recorded: no check was written". Gaps are
  rendered and counted, never refused. `effort_id` or `subject_prefix` narrows the
  range. Each run is kept in the preserved-output store under the `dossier` sub-kind
  and exported, with every preserved output it references, into a dated directory under
  `.panther-ivy/dossiers/`; it returns the location, digest, size and counts. A run that
  names no home writes nothing.
- Both read a home through one reader of derived state (`record_reader.py`): ticket
  standing and the frontier, current answers and chains, Contribution derived by one
  table, the gate a gate determination settled (from its cited `gate_verdict` row), and
  whether a determination's file has changed since it settled (its bytes at the stamped
  commit against the file today). The pointer resolver (`pointer_resolver.py`) reads
  what a citation names: a journal row in its home's live journal or archive, a
  preserved output checked against its digest and size, a determination, a file at its
  commit and line range, or a question row in a session's Question record or a home's
  Question history.
- `ivy_workflow_state(action="record", act=...)` writes a home's tickets and efforts:
  one YAML file each under `.panther-ivy/tickets/` and `.panther-ivy/efforts/`, every
  write inside the home's record lock. A ticket is opened, claimed, released (with a
  note), closed (`done`, `out of scope` or `abandoned`), noted, amended or deferred; an
  effort is opened, closed, re-aimed or has its fog and notes amended. The engine refuses
  a second claim, a claim of a closed ticket or of one whose blocker is not closed (a
  blocker in another home is read, and one that cannot be read counts as open), a release
  with no note, a done close of a question or research ticket that cites nothing, an
  effort close while one of its tickets is open, and any act made for the user that does
  not cite the user's question record; deferring a work ticket and the effort's open,
  close and goal are the user's alone. A close's cites become citation objects (a
  determination id, or a findings path cited as a file), and its journal row keeps the
  strings. A ticket's open, claim, release and close each append their `ticket_*` row
  inside the record-lock hold and return its id in `journal_event_ids`; a row that fails
  to write is a warning and does not undo the act. Session fields are written null for
  the plugin's stamping hook. Refusing an act on a ticket another session holds is the
  plugin's caller check, not the engine's. The logic lives in
  `ivy_lsp/mcp/tools/record.py`; the journal envelope both writers build is now one
  helper in `workflow_state.py`.
- Two new positive assertions in
  `test_audit_fence_regex_catches_both_shapes` covering the false-positive
  shapes that motivated the regex tightening: `(file, line)` location
  anchors and propagation correlation records carrying nested
  `(file, line)` instances must not match.
- Five parametrized MCP wire-shape tests in
  `tests/test_diagnostic_schema_compliance.py` pinning the
  `IvyDiagnostic.to_mcp_dict()` contract for each migrated emit site:
  `code`, `message`, 1-based `line`, `severity` string, `source`, and
  `explanation` (registry-injected) must all be present.
- A codebase-wide source-consistency guard
  (`test_every_emit_site_source_matches_registry` in
  `tests/test_diagnostic_registry_completeness.py`) scans every
  `IvyDiagnostic(...)` constructor under `ivy_lsp/`, extracts the
  `(code, source)` pair via paren-balance walk + kwarg regex, and
  asserts `source == DIAGNOSTIC_REGISTRY[code].source`. Closes the
  recurring source-string-mismatch failure class for *every* emit
  site, not just MCP. A future edit drifting any source — e.g.
  reintroducing `"ivy-pattern"` or `"ivy-lsp-lexer"` — fails this
  fence loudly. Supersedes a transitional table-driven check that
  walked a hand-maintained signature table inside the schema-compliance
  test.
- A delegated tool call is recorded by the session that sent it. Before an
  MCP server sends a call to a sidecar host it writes a `delegation_start`
  row into its own session's event file, and a `delegation_end` row once the
  outcome is known, paired by `call_id` and written under the switch a local
  call's rows are written under. Both rows carry the host's `port`, the
  `route` rule that holds it (`own` or `slot`) and `host_session_id`. The end
  row's `status` says how the delegation ended, `returned`, `not_sent`,
  `lost` or `cancelled`, and a returned result's own `outcome` and `reason`
  ride beside it; a `not_sent` row always carries a `reason`. `/health` gains
  `session_id`, the session the host logs under, null when none resolved; the
  delegator keeps it with the port it holds. `validate_sidecar_workspace`
  now wraps `fetch_qualifying_health`, which returns the qualifying body.
  `call_start` and `call_end` still mean a tool ran in this process, and a
  host's own record of a call is unchanged. See the 2026-10-08 addendum to
  `docs/adr/0003-a-sessions-delegated-tools-follow-its-own-language-server.md`.
- A verify result that does not carry the checker's whole output names the
  file that does. When `ivy_verify` leaves `raw_output` out (`compact`, the
  default) or cuts it to `max_raw_output_length`, and the output is not
  empty, the whole output is written to `verify-output-<12 hex>.txt` at the
  top level of the session's Session folder, and the result's new
  `full_output` field is that file's absolute path, or a sentence starting
  `not kept:` saying why no file was kept (no session resolved; the write
  failed; the server that ran the check cut it; the check came from another
  server that did not ask for the whole output). With `compact` off, a cut
  `raw_output` ends with a note saying the same. The file holds a few header
  lines (model, isolate, action, seed) and then the output byte for byte, and
  is named by the first
  12 hex digits of its SHA-256, so the same result returned again names the
  file already there, which is left as it is. The files keep a bound of their
  own in each Session folder: `full_output_total_bytes`
  (`IVY_LSP_FULL_OUTPUT_TOTAL_BYTES`, 64 MiB), the oldest written removed
  first, and `full_output_max_file_bytes`
  (`IVY_LSP_FULL_OUTPUT_MAX_FILE_BYTES`, 4 MiB), beyond which a file keeps the
  output's head and tail and says so. The compact strip and the cut now run
  in the tool wrapper, after the run and after every cache hit alike, so a
  cache hit no longer returns the whole output. A delegated `ivy_verify` asks
  its host for the whole output in the request's `_meta`
  (`ivy-lsp/full-output`, with the delegator's largest-file limit); a host
  that honours it returns the output uncut and marked, and the delegator
  applies `compact` and the cut and keeps the file in its own Session folder,
  naming it in the `delegation_end` row. A host called over HTTP without that
  key cuts as before and keeps nothing. `call_sidecar_once` takes `meta`.

### Fixed

- `ivy_iut_test`'s replies reach a stdio caller again. Its `dict[str, Any]` return annotation
  gave it an output schema, so FastMCP checked each reply's `structuredContent` against it; a
  stdio reply carries none, so every reply became `validation error for DictModel`, raised after
  the tool had run (a test that reached Docker ran, and only its reply was lost). The tool
  registry now passes `structured_output=False` unless a handler sets it, so no tool declares an
  output schema and every reply passes through as written. A test asserts that no registered
  tool lists an `outputSchema` and that an `ivy_iut_test` refusal reaches a stdio caller.
- Hover, call hierarchy, definition and implementation answer from the file scope first: the
  files of every test scope that includes the cursor's file (`FileScope`). Hover showed a row
  outside it at about 5,500 of 53,000 written words of the stored indexes, another protocol's
  at about 2,100, unmarked (the QPACK encoder's parameter `prefix` showed bgp's `type prefix`;
  coap's `ip.endpoint` showed apt's `object endpoint` while the standard library declares it).
  Hover now answers with the word's row when any row of it lies in the file scope, else a
  semantic-model node in it, else a library declaration, else a row or node outside it in a
  related layer (the file's own, one it depends on, or one that depends on it), marked
  *Outside this file's scope*. A row outside the file scope in an unrelated layer never
  answers, a dotted word's shorter suffixes answer only with a row in the file scope, and a
  reserved word (`this`) takes no row but a declaration on the cursor's line. The lookup
  adds the rows of the name nested in the file scope's files, which a top-level namesake
  elsewhere hid. Call hierarchy walls the same rows, unmarked; definition and implementation
  list the first answering step's rows only (the library's declarations no longer follow the
  protocol's own), and implementation lists the monitors in the file scope, else those of
  related layers. Completion ranks as before.
- One rule picks the row a label shows in completion, hover and call hierarchy's prepare:
  a declaration row before any statement row (`import X`, `export X`, `implement X`,
  `before X`, `after X`, `around X`), then the nearest by scope, then the first by file
  path and line (`rank_label_rows`, beside `rank_by_scope`, whose own order is unchanged).
  Completion kept the first row its walk met, and the walk followed a set's per-process
  order, so a label's item changed between server starts (20,799 shown details of the
  stored indexes' file and label pairs between two hash seeds) and an `after X` row could
  hide X's declaration; the walk now reads the scope's files in sorted order. Hover and call
  hierarchy first take the declaration on the cursor's own line, read from the cursor's
  file, since the lookup returns only top-level rows when a top-level namesake exists:
  each `handle` in `bgp_error_code.ivy` showed the same one. Completion offers no
  synthetic row (`send[after12]`), and a list cut at `MAX_COMPLETIONS` is marked
  incomplete (`get_completions` returns a `CompletionList`), so the editor asks again as
  the user types.
- Hover reads no model node by the hovered word's bare name. Its *Params*, *Returns*, *Sort* and
  *References* lines came from the first model node carrying that name over the whole model, which
  was another declaration's for most stored rows (bgp's `handle` at `bgp_error_code.ivy:52` showed
  another `handle`'s parameters) and, on a live start, a tier-2 action node with Ivy's `fml:` names
  (`send` read `*Params:* (fml:src:cid, fml:dst:cid)`); *References* counted every edge of that
  node, structure included, not usages. Those four lines are removed. Hover's only line from the
  model is now the RFC requirement of an annotation on the cursor's line, and the model fallback
  keeps its signature without repeating the node's parameters and return under it.
  `_enrich_with_semantic_model` takes `(content, filepath, position, semantic_model)`, the
  fallback no longer takes `source_lines`, `_enrich_with_mirror_context` no longer takes the
  `symbol_name` it never read, and `node_filters.first_node_of_type`, left with no caller, is
  removed.
- A completion item's detail is its row's alone (`detail_with_keyword`). The completion handler
  passed the server's semantic model, and completion appended the `(params) -> return` of the first
  model node carrying the item's bare name to whatever the row's detail said: on a stored start that
  was often another declaration's signature (quic's `succ` on `forged_protected_quic_packet.idx`
  gained `forged_datagram.idx.t`'s sorts), on a live start tier 2's restatement with Ivy's `fml:`
  names (`send` read `action (src:cid, dst:cid) returns (ok:bool)  (fml:src:cid, fml:dst:cid) ->
  bool`), and a statement row such as `implement send` gained the named action's signature. The
  enrichment, `get_completions`'s `semantic_model` argument and the handler's read of the model are
  removed; hover is where the model's facts show.
- A requirements manifest's `level` is read as its canonical BCP 14 keyword. The loader stored a
  level as written, so `ivy_coverage`'s `by_level` counted `SHALL`, `must` and `MUST` in three
  buckets, and validate's warning that a synonym "will be normalized" was never true. The loader now
  stores the canonical upper-case level. A level written as a BCP 14 synonym (`SHALL`, `SHALL NOT`,
  `REQUIRED`, `RECOMMENDED`, `NOT RECOMMENDED`, `OPTIONAL`) is information, the line
  `"Level normalized: <id>: '<written>' reads as '<canonical>'"` first in validate's `info`, and no
  longer makes the manifest not valid; a level that differs only in case gets no line. A missing,
  empty or null `level` is a warning, `"<id>: missing or empty 'level' field"` (a null read
  "invalid level 'None'", the others nothing), and loads as `MUST`. `NOT RECOMMENDED` reads as
  SHOULD NOT: the RFC analyzer reported it as `RECOMMENDED`, so `ivy_rfc`'s normative statements
  named the opposite keyword and `ivy_extract_requirements` wrote SHOULD. It now ranks with the
  negatives, after `SHOULD NOT`, and one table of synonyms serves the loader, validate and the
  extractor.
- The structural lint no longer reports a `relation` or `function` defined by an `=` body as never
  initialized. Such a declaration computes its value from other names and is no state variable, yet
  `ivy.state.missingInit` reported it: `get_stream_kind` and `get_stream_role` in
  `quic/quic_stack/quic_stream.ivy` and its apt copy were said to "start with arbitrary values".
  The lint now reads the declaration's signature after its name, an optional parameter list then
  an optional `: sort` (`bv[8]`, `ip.addr`), and leaves the declaration out when `=` comes next, on
  the same line or a later one; an `=` that belongs to a following declaration does not count, so a
  bare `function f(X:t) : t` before `function g(X:t) : t = f(X)` is still reported. The
  duplicate-declaration check is unchanged; its comment now says that a repeat in a nested scope is
  left to Ivy's parser, which rejects it as "redefining". `CONTEXT.md` gains **State variable**
  under "Protocols and models". Over the 675 `.ivy` files of `protocol-testing/`,
  `ivy.state.missingInit` goes from 341 findings to 337, those four, and every other finding is
  unchanged.
- `ivy_compile` and `ivy_assumptions` read their own outcomes, where every failed compile read ERROR
  `internal_error` and every audit read PASS. A compile with an error diagnostic reads FAIL
  `diagnostic_error`, its evidence kind `diagnostics` counting the errors and naming their files,
  except when every error is the host's C++ build missing an included file, which reads ERROR
  `environment_missing` naming the header; a compile that hit its timeout reads INCOMPLETE `timeout`,
  and one that failed with no error diagnostic INCOMPLETE `aborted`. The compile's reply gains
  `exit_message` and, on a timeout, `timed_out`, and its description no longer promises an
  `executable_path`. `ivy_assumptions` reads PASS in list mode and on a trusted audit, and FAIL
  `diagnostic_error` when an axiom makes the generated tester unsolvable, its evidence kind `files`
  with the audited file and its detail naming each such axiom as the snapshot prints it; with no
  module snapshot it reads FAIL `diagnostic_error` on the compiler's errors and INCOMPLETE
  `queue_timeout`, `timeout`, `aborted` or `cancelled` when the compile did not finish, and its other
  refusals are unchanged. `compile_error` is no longer an outcome reason.
- A Language Server's requirement-graph readers no longer read the graph's tables while the deep
  index rewrites them. The coverage hints, completion, the code lens, the requirement diagnostics,
  `ivy_search`'s corpus, `ivy_coverage`'s extraction tiers and gaps, the property details and the
  `ivy/modelReady` counts read the tables with no lock while a re-index replaced a file's rows, so a
  reader could miss that file's rows or raise `RuntimeError: dictionary changed size during
  iteration`. Each now reads one copy of the graph per call and takes every table and edge from it;
  the copy hands out each node's edges as a list of its own. The monitor code lens's scoped counts
  read under the graph's lock. `ivy/verify` computes the document's diagnostics on a worker thread,
  as published diagnostics are, so their wait for a writer never holds the event loop. The graph's
  `outgoing` and `incoming` properties, which handed out its live adjacency maps, are gone.
- `ivy_quality`'s gate and `ivy_diagnostics` read FAIL when their check finds a failure, where all
  three read PASS. A gate with a check that did not pass reads FAIL `gate_failed`, its evidence kind
  `checks` counting the checks run, passed and failed and its detail naming the failed checks; an
  unknown `gate_level` is refused, where it ran the minimal checks. `ivy_diagnostics`' structural and
  full modes read FAIL `diagnostic_error` on an error-severity diagnostic, whatever else did not run;
  full mode counts one `checks` unit per layer run, names each layer that did not run under
  `evidence.unevaluated`, reads INCOMPLETE `still_computing` when only layers still building were
  asked and ERROR `internal_error` when none ran otherwise, and refuses a `layers` list naming anything
  but its five layers. Collisions mode reads FAIL `diagnostic_error` on a collision within one layer,
  counted by staged basename, INCOMPLETE `resolver_unavailable` with no include resolver (it read
  ERROR `internal_error`) and ERROR `no_files_matched` with nothing staged. Warnings, infos and hints
  stay findings on a PASS. `ivy_diagnostics`' description names each mode's reply keys.
- Two declarations of one name on one line each keep their own node in the semantic model built
  from a protocol's rows (a stored index's model, and the one the MCP server merges from them).
  Ivy's parser places a module instance's members on the instance's line, so an instance and the
  type its module declares as `this` (`idx` and `idx.idx`), or two members of one module instance
  (`net.open` and `net.impl.open`), shared one node id and one of the two rows lost its node. A
  node's id is now its row's file, line, qualified name and class (`symbol` or `type`). A node
  replaced under its id, by `add_node` or by a merge of stored models, no longer leaves a stale entry
  behind in `get_nodes_by_type`, nor, after a merge, under its old name. The model's hover shows an
  instance's own type after its signature; definition's model answer and the shadow-declaration
  warning list each place once. The stored index moves to format 16, so every stored index rebuilds.
- A walk of the include graph never meets a set a writer is changing. Adding an include edge and
  forgetting a file gone from disk changed a file's includes or includers in place while hover,
  completion, definition, diagnostics, the code lens, the includer pass and the scope recompute
  walked those sets with no lock, so a walk could raise `RuntimeError: Set changed size during
  iteration`. Every writer now puts a new set in place of the old one, so a walk meets the old set
  or the new one. The writers also hold a lock of their own, which no reader takes: a live
  re-index replacing a file's includes beside a scan adding edges could lose one of the scan's
  edges, and two writers adding to one file could lose each other's. A file whose includes or
  includers all go keeps no empty entry, as in a graph built fresh.
- A scope recompute leaves exactly the test scopes it produced. A Language Server kept every test
  scope it had ever registered, so a deleted test, a test entry point or verification harness whose
  exports were removed, and a file the test's includes no longer reach in the include graph kept
  their scope, and a file kept naming its old test, until a Re-index or a restart: the editor's
  active test, `ivy/listTests`, the deep index's file list and `ivy_analysis(mode="scope")` could
  name a deleted file. Each recompute now builds its scope table and file-to-tests map first and
  swaps both in one hold of the requirement graph's lock, clearing the cached answers of every scope
  that came, went or changed; recomputes run one at a time, so the last to swap is the last to have
  read the files. A live re-index now replaces a file's include edges with the ones its text names,
  so a removed `include` line no longer keeps its edge, and its place in the test's scope, until the
  included file is deleted. While its file has no test scope the active test reads none, and it is
  active again once the scope returns.
- `ivy_verify` reads an isolate Ivy finds nothing to prove in as such. Ivy can enter an isolate
  (it prints the isolate's `Isolate X:` header) and find no property, invariant or assertion in
  it, as in bgp's five `*_serdes.iso` isolates of native-code serializers. A run on one read
  VACUOUS `empty_scope`, "never evaluated", so bgp's collision test fanned out answered VACUOUS,
  `success` false, though 61 checks were discharged and none refuted. Now a run on such an
  isolate reads VACUOUS `no_obligations`, `isolate 'X' holds nothing to prove: Ivy checked it and
  found no property, invariant or assertion` (a per-action run: `action A of isolate I: Ivy found
  nothing to prove for this action`), with its name under `outcome.evidence.witness.no_obligations`,
  and journals a VACUOUS `no_obligations` row under it; `empty_scope` stays for a name Ivy never
  entered (an `extract`, a misspelt name). A whole-file run names its zero-check entries under the
  same key, never in `evidence.unevaluated`. Both fan-outs pass over such a unit: the fold is PASS
  over the units that discharged checks and VACUOUS `no_obligations` only when every unit is
  empty (a refutation, an error, a timeout and a skipped tail still outrank it), names the units in
  the witness and in one clause closing its detail, `N isolate(s) held nothing to prove: a, b`
  (`action(s)` in the per-action fold), leaves them out of `error_summary`, and journals no row
  for such a sub-run, whose warning names it. `ivy_lsp/mcp/outcome.py` gains
  `WITNESS_NO_OBLIGATIONS` and `nothing_to_prove_clause`; its hash and the plugin's vendored copy
  move with it. `CONTEXT.md` gains **Nothing to prove** under "Running Ivy".
- The structural lint reads a declaration's name written with dots whole. `relation a.r` was
  read as `a`, so it was reported `'a' is never initialized` even when `after init` assigned
  `a.r`, and `relation a.r` beside `relation a.s` (or beside `type a`) was reported as a
  duplicate declaration of `a`. Now `ivy.state.missingInit` names `a.r`, and an `after init`
  assignment counts for a declaration when the two names match by whole dot-separated
  segments, either way round: `o.r(X) := false` counts for a `relation r` declared inside
  `object o`, and a bare `r(X) := false` in `object a`'s `after init` counts for a top-level
  `relation a.r`. `ivy.naming.duplicateDecl` compares whole names, and its range covers the
  whole name. Every assignment in an `after init` body counts, so a one-line
  `after init { r(X) := false }` initialises `r`, and so does the second of two assignments on
  one line; a relation read inside an assignment's condition is not counted as assigned. The
  totality check (`ivy.axiom.totalityOverUninterpretedSort`) reads a relation's name and its
  axiom's applications whole, so `relation a.lt(X:t, Y:t)` with `axiom a.lt(X,Y) | a.lt(Y,X)`
  over an uninterpreted `t` is reported as the plain form is. Over the 675 `.ivy` files of
  `protocol-testing/` the three checks' findings are unchanged.
- A compiler manager's shutdown no longer reports the compiles it kills itself as failures. It
  marks every compile it holds, running or still queued, `cancelled` before any kill: a running
  compile is delivered `cancelled` (its record reads "Compilation cancelled", never a `crashed`
  "Compilation completed"), and a queued one never starts. A submission made after the shutdown
  is delivered `cancelled` once, on a thread of its own, and starts no compile process, so none
  compiles into the removed scratch directory any more (the `[Errno 2]` compile errors). A bulk
  run that the server's shutdown cuts short counts those results `stale`, as it counts any
  withdrawn result. A compile result already read from its process is still delivered as it
  came, and never cached. A second shutdown kills and removes nothing and writes no "Could not
  remove scratch dir" warning: it logs one INFO line naming its caller.
- The lexer scan nests a dotted `export` or `import` where Ivy's parser does. It nested `export a.b`
  only under a Module row found by the path `a` from the root, so `import lower.send` under
  `instance lower : m(…)` stayed whole at its own scope, as did an export under an isolate, one whose
  prefix the enclosing object declares, and one whose prefix a dotted `instance a.b` names; an
  export written inside an object whose prefix is declared nowhere stayed in that object, where
  Ivy's parser puts it at the root. The export's Event row is now placed by the dotted
  declarations' rule, once they are in place: its prefix is looked up from the export's own scope
  outward to the root against a same-file row of any kind (an object, module or isolate row winning
  at a path); found, the row nests there under its last part (`lower > send`); not found, it keeps
  its whole name at the root, or, inside a module body, in the innermost module's own body. An
  `instance` row keeps kind Variable. Over the 675 model files only the nine imports and exports of
  each `tls_test.ivy` move; no stored row changes, so the stored-index format stays. `CONTEXT.md`
  gains **Instance**.
- A Language Server that starts from the stored indexes now holds every protocol's requirement
  graph, or does not start from them. The start swapped in each protocol's stored graph in turn,
  so the server kept the last protocol's alone, and it was taken once one protocol had loaded,
  while the background load could still be reading the others. Now every protocol's stored graph
  is merged by the rule the stdio route already used, all protocols or none
  (`merge_stored_requirement_graphs`, shared by both routes): one protocol with no stored graph,
  or one whose graph is stale or was not built at Tier 1 in the current format, leaves the stored
  start unused, and the server scans the workspace with nothing stored filled in. The stored start
  is taken only once the load has returned (`WorkspaceContext.indexes_loaded`); a load that raised
  is never marked returned. A start that scans logs one line saying why: the stored indexes still
  loading, no stored index, or each refused protocol with its reason. `populate_from_offline_index`
  takes the merged graph as the required keyword `requirement_graph` and installs it once. The
  stdio route's skip line names a manifest refusal as "not a Tier 1 index of format N" instead of
  the protocol's staleness.
- The lexer scan gives a local variable no row, names an `invariant` or a `theorem` by its
  label, and gives an unlabelled `property`, `axiom`, `conjecture` or `invariant` no row. It gave
  every `var` a Variable row, so a `var` inside an action's (an `export action`'s included), a
  monitor's (`before`, `after`, `around`) or an `implement`'s body, which lives for one call and
  declares nothing, was listed in the outline, completed, and found by go-to-definition as if it
  were a state variable: 3,161 such rows over the 675 model files, where Ivy's parser gives a local
  variable none. The scan now tracks where such a body opens (at the `{` that ends the
  declaration's header, after its parameters, any `returns (…)` and an optional `=`; an action
  declared with no body opens none) and closes, and a `var` inside it gives no row; a `var` at
  declaration level (the root, an object's, an isolate's or a module's body) keeps its row.
  `invariant [inv1] …` and `theorem [th1] …` gave no row; they now give a Property row named by the
  label, as `property`, `axiom` and `conjecture` do and as Ivy's parser does. An unlabelled
  `property`, `axiom`, `conjecture` or `invariant` was named by its formula's first name (bgp's two
  invariants read `hold_time` and `is_errored`); it now gives no row, as that word declares
  nothing. A `theorem` written without a label is written with its name (`theorem t = …`), which
  still names its row, as Ivy's parser names it. Every other row of every model file is unchanged,
  its detail included. Three of the stored lexer-read rows were local variables, so the stored
  index moves to format 12 and every stored index is rebuilt once. `CONTEXT.md` gains **Local
  variable**.
- A reader of the requirement graph no longer meets it half rebuilt. Three steps cleared part of
  the graph and refilled it in separate holds of its lock, so a graph query or snapshot on
  another thread could land between the two: the deep index removed a test entry file's rows,
  then extracted and added the full-parse rows, and a reader in between found the file with no
  requirements; the re-wire cleared the READS, DEPENDS_ON and PROPAGATED_FROM edges, then rebuilt
  each kind in its own hold, and a reader in between found some or all of them missing; the scope
  recompute emptied the mirror registry, then registered each mirror again, and a reader in
  between found no mirror. Now the deep index replaces a file's rows in one `add_file_requirements`
  call, a failed extraction still leaving the file with none; `RequirementGraph.rewire` clears and
  rebuilds the three edge kinds in one hold, so a reader that takes the lock waits for it, at
  most as long as that rebuild takes (a whole re-wire took 1-295 ms on selected servers in the
  Performance lab logs, and about 2.1 s at a whole-workspace server's initialization and 0.26 s
  at its deep index's end); and the recompute builds the mirrors first and swaps them in
  with `MirrorRegistry.replace_all`. The coverage hints' unused-state-variable check read a state
  variable's incoming edges without the lock and, during a re-wire, could report a variable that
  is only read as unused; it now reads them through the new locked
  `RequirementGraph.get_incoming_edges`. Every caller of the re-wire and the recompute takes the
  change: initialisation, a stored-index load, the deep index's end, an open or save re-index, an
  includer pass and `forget_files`.
- A JSON serdes scaffold now fits a shim scaffold unchanged, and a corpus test pins the fit for
  both serdes pairs. The JSON pattern templates beside this checkout declared `{prot}_json_ser`
  and `{prot}_json_deser`, while scaffold writes either pair to `<p>_ser.ivy` and `<p>_deser.ivy`,
  both shims include `{prot}_ser` and `{prot}_deser`, and the UDP shim passes those names to
  `serdes`, so a protocol scaffolded with `wire_format="json"` named objects and C++ classes that
  nothing declared. The corpus now declares `{prot}_ser` and `{prot}_deser` in both pairs, as
  Ivy object and as class, and the JSON pair's error messages read `{PROT}_ser (JSON): …` and
  `{PROT}_deser (JSON): …`. The new test in `tests/test_pattern_catalog_corpus.py` scaffolds
  each serdes pair and both shims, reads them with Ivy's parser, and checks that each pair's
  objects and the class names its native code backquotes are the UDP shim's serdes arguments,
  and that both shims include them; Ivy accepts a backquoted class name no declaration backs,
  so the classes are read as well as the objects. The pair's constructor and destructor are
  plain C++, which only a compile of a scaffolded protocol reads.
- A file on an include cycle that leads back to itself is parsed once, as itself. Ivy skips an
  include only when its bare name is already in an `included` set on the parse stack, and the
  file being parsed is never there, so when one of its includes reached it again Ivy spliced a
  second copy of it into its own parse; the parse wrapper silenced the redefinitions that
  followed, and each of the file's own symbols and requirements was stored twice (bgp's
  `bgp_shims/bgp_shim.ivy` held 364 symbol rows and 40 requirements for 182 and 20). The
  wrapper's include handler now refuses an include whose real path is the file being parsed and
  answers it with an empty nested parse, as Ivy treats a module that a test includes, so each
  such file stores its own rows once; a same-named file elsewhere is still included. Read once,
  `quic_stack/quic_packet.ivy` no longer stores the rows of the standard library's
  `vector[tls.extension]` expansion, which the second copy had placed in the file and Ivy places
  in `collections.ivy`. `CONTEXT.md` gains **Include cycle**. The stored-index format moves to
  11, so a stored index built before reads `stale_major` and is rebuilt whole.
- A server's workspace files follow the disk. A `.ivy` file created after a server's start
  was no workspace file until a Re-index, an `ivy_index` build or a restart, so its coverage
  reading answered a vacuous `analysed 0 of 0`, its semantic layer passed silently, and an
  open of it could not resolve an include of another folder of its layer; a file removed was
  never dropped. Each walk of the workspace's files now records the folders it read and their
  modification times, and every MCP tool call the process runs itself, and in a Language
  Server every open, change and save before its analysis, first looks at those folders (a
  stat each) and reads the list again only when one moved (a folder changed while the walk
  ran counts as moved); `resolve()` never looks. In a Language Server a file found added is
  given the Live re-index an open gives it, without being opened: its own re-index, its
  analysis from its disk text, and an includer pass over the files that include it by name,
  publishing to open documents only; a file found gone is forgotten as a Re-index forgets
  it (model rows, compile result, compile-found actions, cached diagnostics, the analysis
  record, and now also the index's symbols, cache entry, requirement rows, export/import
  record and include edges), its diagnostics cleared in the editor and its includers
  re-indexed. The stdio MCP process lists the files only, dropping its cached walk and
  basename map but keeping its model and requirement graph, so a file added there is counted
  and taken as analysed while its tags are credited only once the model is rebuilt after an
  `ivy_index`. `ivy_index`'s refresh after a build is the same refresh from disk: staging is
  re-linked in place (its root is never removed), files are added and dropped, and a Language
  Server follows it up as a look. `ivy_coverage` credits RFC tags only from the workspace
  files a reading counts, so a tag in a standard-library file, under an excluded path or in
  an opened file outside every layer is never credited, and it refuses a `relative_path` that
  names no file (ERROR `file_not_found`, naming each place looked at) or a file that is no
  workspace file (ERROR `no_files_matched`, naming why: outside every layer's include paths,
  under an excluded path, or not an `.ivy` file); `ivy_diagnostics`' semantic layer answers a
  layer error naming the cause for an `.ivy` file that is no workspace file and has no rows.
  `ivy_analysis`' description no longer says that a file added since the server started
  resolves once `ivy_index` has run: the next call lists it. The server records its event loop
  at `initialize` for the follow-up's hand-off from the MCP sidecar's thread. CONTEXT.md gains
  **Workspace file**.
- A requirement-graph reader reads the graph build's status, as the semantic model's readers
  do. On the stdio MCP process a reader that found a graph build already running, or queued
  behind another build, waited up to 5 s for it; it now answers at once, and only the call that
  starts the build, or finds it queued behind the stored-index load, waits up to
  `STORED_INDEX_LOAD_WAIT_SECONDS`. The not-ready answers said ERROR `model_not_ready` whether
  the build was running, cooling down or had failed for good: `ivy_search` and
  `ivy_analysis(mode="scope")` now answer INCOMPLETE `still_computing` while the graph is not
  built, queued or building, and ERROR `model_not_ready` when its build failed, with the error
  and the retry seconds or that the failure is permanent, and neither advises `ivy_index` any
  more; `ivy_diagnostics`' coverage layer adds a `layer_errors` entry naming the graph's state
  instead of skipping the layer silently; `ivy_model_info`'s redirect note reads
  `pending (requirement graph still building)` or `failed (requirement graph build failed:
  <error>)`; and `ivy_coverage` answers a placed test with no graph from the graph's status
  instead of ERROR `no_test_scope`, whose cause "this process has no requirement graph" is
  gone. A Language Server's sidecar read the empty or partial graph while the server was
  initialising; its graph status now reads `building` then, so a reader answers
  `still_computing` at once, and `ready` once initialisation has ended, or a permanent failure
  when it ended with no workspace indexer. A transient build failure whose cooldown had passed
  was refused ("Retry in 0s") without the retry ever being requested; the next model or graph
  reader now requests it and waits up to the bound, and a failed status's `retry_in_seconds` is
  rounded up, so it reads 0 only once the cooldown has passed. The visualization proxy reads
  the graph by the same rule; its handlers' not-ready shapes are unchanged.
- The lexer scan reads a declaration that writes its own name with dots by the whole name. It
  took the one token after the keyword as the row's name, so `relation a.r(x:t)` gave a row `a`,
  `action o.c(x:t)` a Method row `o`, and `export action a.b(x:t)` a Method row `a`. After
  `relation`, `function`, `derived`, `definition`, `instance` and `schema`, where Ivy's parser
  accepts the form, the row now nests where Ivy's parser puts it: under the same-file row that
  holds the whole prefix, looked up from the declaring scope outward to the root (an object,
  module or isolate row winning over a `type` of one name), else by its whole name at the root;
  `relation a.r` inside `object o` reads `o > a > r` where `o` declares `a`, `a > r` where only
  the root does, else `a.r` at the root, and `definition a.d` reads `d` under `a`. Inside a
  module body, whose rows Ivy's parser does not give, a prefix the scan does not find keeps the
  row in the module's own body, also when it is declared in an object inside the module. After
  `action`, `type`, `object`, `module`, `isolate`, `individual`, `parameter`, `destructor`, `var`
  and `alias`, where Ivy's parser rejects the form, the row keeps its whole name at its own
  scope, as the regular-expression scan's row does, and a dotted object or module still opens its
  scope under its row. `instantiate`, which names the module it instantiates, `interpret`,
  `invariant`, `theorem`, `constructor` and the label keywords read as before. No model file
  writes such a declaration, so every model file's lexer-scan rows and the stored index are
  unchanged. `CONTEXT.md`'s **Qualified name** says how such a name is qualified.
- `ivy_verify(fan_out=True)` with no `isolate=` now runs the isolates Ivy itself would check, under
  the names Ivy gives them, instead of reading them from the semantic model's isolate rows. Every
  stored row is named `iso`, which Ivy rejects (`undefined isolate: iso`), so a fan-out over any
  entry point with an isolate row ran one `isolate=iso` run and answered INCOMPLETE `aborted`
  having checked nothing; the rows also carried doubled names Ivy rejects and missed isolates Ivy
  checks, and a Language Server's analysis writes no isolate row at all, so its fan-out ran the
  whole file. The list now comes from the public-action probe's load of the entry point (the
  probe the per-action fan-out already reads, cached by the closure's fingerprint, its time taken
  from `timeout`): every isolate it names but the top-level scope `this`, an `extract` and a
  `trusted` isolate, in its sorted order, on the stdio route and a Language Server's alike; an
  isolate Ivy could not create runs like any other, so Ivy's own run reports its error. On
  `bgp/bgp_tests/speaker_tests/bgp_speaker_test_collision.ivy` that is 16 isolates
  (`bgp_open_message_serdes.iso`, `bm.idx.iso`, ...). When the probe times out, cannot load the
  file, or prints no readable result, or uses the whole budget, no check runs and the reply says
  so, as the per-action fan-out's does (INCOMPLETE `timeout`, FAIL `diagnostic_error` with Ivy's
  error, ERROR `internal_error`), and nothing is cached or journalled. When it lists no isolate to
  fan out over, the whole file runs under what the probe left, with `fan_out_skipped_reason`
  "ivy_check would check no isolate of this file or its includes but the top-level scope", and
  that run is cached. The fan-out's reply gains `probe_seconds`. The four earlier skip reasons
  (the model not built, holding no isolate row, a closure not analysed, an unreadable analysis
  record) are gone with the row read, and so is `detect_isolates_for_file`.
- `ivy_patterns(mode="scaffold")` refusals name their cause, and `available` lists only the
  patterns scaffold can fill. "No templates found for pattern '<p>' with options" covered a
  pattern with no pattern template (`include_chain`), an option naming none (serdes with
  `wire_format` "xml", entity with `role_type` "foo") and a template the catalog names that is
  missing, unreadable or empty; "Unknown pattern"'s `available` listed `include_chain`, so passing
  one of `available` could be refused; a catalog that did not parse, or named no pattern, read
  "pattern_catalog.yaml not found"; and a catalog naming one missing serdes template answered
  success with the other file alone. Now an unknown pattern reads "Unknown pattern: <p>. Scaffold
  fills: <patterns>." and a pattern with no template "<p> has no pattern template: analyze and
  validate detect it, but scaffold has nothing to fill. Scaffold fills: <patterns>.", where
  `available`, `did_you_mean` and the list are the catalog's patterns that name a pattern
  template scaffold reads, in catalog order; a catalog pattern scaffold has no reading for is
  refused as such. An option naming no template names the values the catalog accepts
  ("wire_format 'xml' names no serdes pattern template: serdes takes wire_format 'binary' or
  'json'."). The corpus side names the path and what is wrong with it: the patterns folder (does
  not exist, is not a directory), the catalog (does not exist, is not a regular file, cannot be
  read as YAML with the parser's first line, names no pattern), a key the call reads that the
  catalog does not name, and each template the catalog names for the call that does not exist,
  is a directory, is not a regular file, is unreadable or is empty, one line each in catalog
  order. One such template refuses the whole call, with no `files`. A template is classified
  before it is opened, so a FIFO is never read. Every refusal stays ERROR `internal_error`; the
  singular/plural match ("serde" scaffolds serdes) and shim's reading of any `wire_format` but
  "tcp" as UDP are unchanged. PyYAML is imported at module load, as elsewhere in the engine.
- A requirement inside a `before`, `after`, `around` or `implement` block names the action it
  constrains by that action's declared, fully qualified name, as Ivy resolves it from the
  block's scope outward. Ivy's parser gives each such block a mixer action named after its
  target with every `.` turned into `_` (`path_attr_origin_handle[before145]`), and a
  declaration whose `mixee()` names the target; the requirement extractor read `mixer` and
  `mixee` as attributes, where Ivy has methods, so it never matched a mixer and every such
  requirement on a file the parser reads named its target by the mixer's own name:
  `path_attr_origin_handle` for `before path_attr.origin.handle`, `a.other_x` for
  `before other.x` written inside `object a` (an action nothing declares), and
  `vector[t].spec.set` for the vector library's monitor of `vector[t].set`. On bgp's
  `bgp_entities/ivy_bgp_speaker_behavior.ivy` that served a false `ivy.action.noMonitor` on
  each `before path_attr.….handle` block and a false `ivy.monitor.orphanedHook` on its first
  `require`, and the requirement graph gained action nodes named by those spellings. Each
  requirement now names the declared target (`path_attr.origin.handle`, `other.x`,
  `vector[t].set`), so the parser tier agrees with the lexer and regex tiers on a top-level
  dotted target; a target written inside an object is still named as written on those two
  tiers. The compile-info reply's `mixins` list carried the text of a bound method as each
  `mixee`; it carries the target's name. The stored-index format moves to 10, so a stored
  index built before reads `stale_major` and is rebuilt whole.
- `ivy_verify(fan_out=True)` on a Language Server no longer says that a file declares no isolate
  when the server's semantic model simply holds none. A Language Server's analysis writes action,
  type and RFC-tag rows but no isolate row, so on that route a file analysed through Tier 2 read as
  declaring nothing: `fan_out_skipped_reason` was "no isolate is declared by this file or its
  includes" for a file that declares one (`bgp_stack/bgp_header_message.ivy`'s `iso`, for
  example), and that whole-file run was cached and served again; a closure with a file not yet
  analysed answered the not-analysed reason, promising an analysis that would find nothing. Now,
  on a Language Server only, a semantic model that holds no isolate row of any file answers
  "the server's semantic model holds no isolate of any file, so this file's isolates could not be
  read", after the not-built check and before the analysis record is read, and its whole-file run
  is not cached. The stdio MCP process, whose model is built whole, never answers it. A model
  whose symbol rows cannot be read is logged and detection goes on as before. `CONTEXT.md` gains
  **Analysis tier**.
- Hover reads a declaration's statement once, whichever reading made its row. The lexer scan
  gives every row the source line its declaration starts on as its detail, and hover wrote a
  keyword and the row's name before that line, so the name came twice: `type c c = {red, blue}`,
  `object o o = {`, `instance i i : m`, `action o.c after o.c {`; Ivy's parser's monitor,
  `implement` and attribute rows read `action c after o.c` and `attribute n attribute n = v`. Now
  a row whose detail states its declaration (past `trusted`, `explicit`, `temporal` and
  `unprovable`, a keyword followed by the row's name, a dotted path ending in it, or its
  `[label]`) reads that statement: `type c = {red, blue}`, `object o`, `instance i : m`,
  `after o.c`, `implement o.c`, `attribute n = v`, `trusted isolate iso = this`. The statement
  ends before a `#` comment; an object's, module's, isolate's, action's, monitor's or
  `implement`'s statement ends before its body's `{` (`object quic_frame = { ...` reads
  `object quic_frame`, `object fildes = {}` reads `object fildes`), and any other kind drops only
  a trailing `{` or `= {`, so an enum keeps its braces and `type s = struct {` reads
  `type s = struct`; a declaration that continues on the next line reads its first line followed
  by ` …`, and a continued action reads from its name on (`action show(src:t, …`, never `export`
  or `import`). Ivy's parser reads an `around` as a `before` half and an `after` half, so its two
  rows read `before o.c` and `after o.c`. A one-line action, an export or import, every other row
  of Ivy's parser and every row of the regular-expression scan read as before. The lexer scan's
  details, the stored index and every other reader of a detail are unchanged. `CONTEXT.md` gains
  **Lexer scan**.
- The RFC parser reads a section heading only at column 0, makes an appendix a section, and ends a
  section at the back-matter heading after it. It matched each heading on the stripped line, so an
  indented numbered list item or a table-of-contents line became a section, and a filter that kept
  only rising section numbers then dropped every real heading numbered below a false one: RFC 6455
  lost 69 of its 88 numbered headings, RFC 7252 119 of 154, and RFCs 9000, 9001, 9002 and 7606
  their real section 1. An appendix heading or an unnumbered heading such as "Security
  Considerations" was never a boundary, so the last numbered section ran to the end of the RFC
  (`ivy_rfc` served RFC 4271's section 10 as 31,506 characters, not its 2,800), and a heading with
  one space after its number ("1. Purpose", as RFC 1350 writes it) was not read. Now a numbered
  heading is a column-0 line after a blank line, with one or more spaces after the number's dot
  and a title that is not too short and not a figure or table reference; "Appendix A.",
  "Appendix F.1." and "A.1." make the sections `A`, `F.1` and `A.1`; a column-0 line between
  blank lines that is no such heading, no page footer or header and no ASCII art ends the section
  before it and starts none, so back matter is in no section, as front matter is; and the filter is
  gone. `ivy_rfc`'s `get` and `section` modes, `get_section_text` and requirement extraction
  therefore read each RFC's real sections and its appendices. `ivy_rfc`'s `section` argument names
  an appendix id, the page footer and header patterns move from the analyzer to the parser, which
  both read them from, and `CONTEXT.md` gains **RFC section**.
- On a Language Server, the analysis-window advice of an `ivy_coverage` reply and the
  semantic-layer error of `ivy_diagnostics` say why no analysis pass will reach a file, and advise
  only what will work. They promised an analysis that never comes ("Retry once the analysis ends",
  "or at its next start") for a file no pass reaches: with the bulk pass turned off
  (`IVY_LSP_BULK_ANALYSIS=0`), a file outside the active workspace, a file whose Tier 1 failed. Now
  a turned-off pass replaces the advice whole ("This server's analysis pass is turned off
  (IVY_LSP_BULK_ANALYSIS=0): N of M files in this scope are analysed, and the counts read those
  only. The server analyses a file when it is opened."). Otherwise the advice opens with the phase
  text, unchanged, while some unanalysed file is one a pass still reaches, else with the count
  alone, then counts the files outside the active workspace ("K of them lie outside the active
  workspace '<group>', which no analysis pass covers: the server analyses such a file when it is
  opened, or at a start with a workspace that covers it."), once the deep index has finished,
  since the test scopes are not computed before; then the files whose Tier 1 the latest bulk pass
  failed ("F of them failed their analysis (unreadable: a.ivy, …): the next start fails the same
  way unless the file changes."), the first three named by root-relative path, grouped by cause,
  then "and N more". `ivy_diagnostics` gives the matching text for its one file. The analysis
  pipeline keeps the latest bulk pass's Tier 1 failures (`AnalysisPipeline.failed_files`) until an
  analysis gives the file Tier 1 or a re-index clears them, and a Language Server's analysis record
  names each cause. The outcome, the reply's fields and `analysed` are unchanged. `CONTEXT.md`
  gains **Active workspace**.
- `ivy_coverage` answers a protocol none of whose requirements manifests lists a requirement as
  having none to cover. On such a protocol (it resolves, its folder exists under
  `protocol-testing/`, and it has no manifest or its manifests list none), `stats` answered
  VACUOUS `no_evidence`, "no requirement has a non-trivial assertion", or INCOMPLETE
  `index_unknown`, though there was no requirement at all; it warned that coverage "cannot be
  computed", looked up a read-back index that could not help, and stored a zero baseline that
  `diff` never reads. `matrix` read the semantic model's requirement nodes, which in a model merged
  over several protocol folders are every protocol's, so the stdio process listed 175 rows (bgp's,
  quic's and minip's) whatever `protocol` named; and `gaps` fell back to the whole requirement
  graph, listing other protocols' requirements as the protocol's gaps. Now `stats`, for the whole
  model or a scope whose files carry RFC tags, answers VACUOUS `no_obligations` with the detail
  "<the folder's requirements-manifest reading>, so there is no requirement to cover: this is a
  fact about the protocol, not about coverage", ahead of the analysis window and the index's
  freshness, with no "cannot be computed" warning, no judged-coverage lookup (`judged` and
  `unjudged` 0) and no baseline; an analysed scope with no RFC tag is still VACUOUS `empty_scope`,
  and a scope in the window with no tag analysed yet still INCOMPLETE `still_computing`. `matrix`
  counts the resolved protocol's own manifests on every protocol and, on such a protocol, answers
  the outcome `stats` answers for the same call over an empty matrix. `gaps` never falls back to the
  requirement graph for a resolved protocol: on such a protocol it lists no RFC requirement,
  carries the detail as a warning and keeps its own outcome, INCOMPLETE `still_computing` in the
  window. `compute_coverage_outcome` gains the `no_obligations` branch, read from a
  `no_requirement_detail` its callers pass, and `outcome.py`'s self-hash moves with it. A
  `protocol` that names no folder is unchanged. `CONTEXT.md`'s **Coverage baseline** says such a
  run sets none.
- A tool call that needs the semantic model or the requirement graph waits at most 5 s for its
  build after the stored-index load, as it already did during the load, then answers not ready
  while the build runs on. After the load, the call that started a model or graph build waited
  for it to land or for the tool's timeout: on quic and apt, whose rebuild from source files
  takes ten minutes or more, `ivy_coverage`'s starter held one of the four tool slots for its
  whole 120 s budget and answered INCOMPLETE `timeout`, which does not say the build goes on.
  Now `ivy_coverage` (its model and its graph reads), `ivy_search`, `ivy_analysis`,
  `ivy_model_info`'s redirect, `ivy_diagnostics`' coverage layer and the visualization proxy
  behind `ivy_visualize`, `ivy_quality` and `ivy_coverage`'s gaps each request the build, wait at
  most `STORED_INDEX_LOAD_WAIT_SECONDS` for the build they start or find running, and answer
  through their existing not-ready reply, `ivy_coverage` with INCOMPLETE `still_computing`; a
  build that lands inside the bound is answered in the same call. `ivy_coverage` that finds a
  model build already running still answers at once; a graph reader that finds a graph build
  running now waits on it up to the bound, where it answered at once before, and the proxy's
  further 15 s wait is gone. The start-up pre-warm still waits for its builds. A Language Server's
  sidecar answers at once with the server's own model and graph, and its tool context now answers
  `get_model_or_none`, which it never wired. The tool context's unbounded `get_req_graph` is
  replaced by `get_req_graph_or_none`, and tools read the graph through
  `get_req_graph_within_build_wait`. The building note no longer says "2-4 minutes on first use":
  a protocol without a usable stored index is rebuilt from its source files, in seconds for a
  small protocol and in more than ten minutes for the largest.
- A live re-index of a file keeps the edges other files' rows start into the nodes it declares,
  and re-wires the file's own requirements' `COVERS` edges. `RequirementGraph.remove_file` kept
  an edge only when its source and its destination both survived, so an open, a save, the set-up
  replay or an includer pass of a file dropped every other file's `CONSTRAINS` edge into an
  action the file declares and every cross-file `WRITES` edge into its state variables, until
  that other file was re-indexed: a `noMonitor` hint then fired on an action another file's
  monitor constrains (bgp's `manual_stop` after a save of `bgp_fsm.ivy`), and the "written but
  never guarded" warning went silent. No re-add wired `COVERS` edges either, so the file's own
  requirements, and every test entry point the deep pass re-added, lost theirs, which
  `ivy_search`'s RFC descriptions read on the sidecar route. An edge now goes with its source:
  `remove_file` drops one only when its source is among the rows it removes, and the wiring
  places a removed node again under its id. `add_file_requirements` wires the file's own
  requirements' `COVERS` edges once manifests are loaded, and no other requirement's
  (`wire_coverage_edges` takes the requirements to wire, every requirement when none are given);
  during the scan no manifest is loaded yet, so it wires none there. No stored index changes: its
  graph is built from requirements and test scopes alone. Tests: graph cases for another file's
  `CONSTRAINS` and `WRITES` edges, a node two files declare, and the file's own `COVERS` edges and
  their scope; an indexer invariant that a live re-index of unchanged content, through the file's
  own pass and through the includer pass, on the lexer scan and after the deep pass, leaves the
  edge set as it was; the removal test that pinned the old rule rewritten to the new one
  (engine-landing 262).
- The `noMonitor` quick fix writes its `after` monitor where the action's declaration ends, and
  names the action as the declaration's own scope writes it. It inserted the monitor on the line
  after the hint, which for an action whose body opens on its declaration line is inside that
  body, and it wrote the name the hint carried, qualified or not, even inside the object that
  declares the action. The monitor now goes after the body's closing brace, or after the
  declaration's parameters and any `returns (...)` when it has no body, indented as the
  declaration is, and names the action relative to its enclosing `object`, `isolate`, `class`,
  `extract` or `module` bodies (`after handle {` inside `frame.ping`). A hint that sits on no
  declaration keeps the line after it, as does every hint when the Ivy lexer cannot be imported,
  which is logged once. The export reader's scope walk is a shared helper now, `token_scopes`,
  which gives each token its enclosing scopes.
- `ivy_readback`'s record and report, and the judged-coverage warning of
  `ivy_coverage(mode="stats")`, say why no read-back index was consulted where a server's tools
  hold no stored-index context, and advise no `ivy_index` there. Such a tool context is now refused
  before any protocol is resolved, whatever `protocol=` says, with a new ERROR `no_stored_index`
  whose message, which is also its outcome's detail, names the cause: on a Language Server's route,
  `This Language Server's tools do not read its stored indexes, so no read-back index can be
  consulted on this route.` (its sidecar's tool context is built before the server's own and is
  never rebound); in an MCP process whose stored-index load failed, that the load failed, with its
  error, and to restart the MCP server; in any other context holding none, that no stored-index
  load was started. Before, such a call answered `No protocol resolved` with no protocol named, or
  `No loaded index for protocol '<p>'; run ivy_index first.` with one, both typed ERROR
  `internal_error`, and `ivy_index` reloads nothing there. A loaded context with no stored index
  for the named protocol keeps its text, true there, now typed `no_stored_index`; `No protocol
  resolved` and the loading answer are unchanged. The judged warning keeps its prefix and carries
  the new texts, with `judged` 0 and `unjudged` the covered count beside it; the outcome is still
  computed from tag coverage. The reason joins the outcome contract's ERROR set, neither partial
  nor cacheable, with the next action `fix_environment` as for every ERROR, and the journal's
  outcome reasons. `CONTEXT.md` gains **Read-back** and **Judged coverage**.
- A test pins the corpus pattern catalog to the template files it names, and the texts around
  scaffold name the call that works. The catalog beside this checkout,
  `protocol-testing/patterns/pattern_catalog.yaml`, named each template `<name>_template.ivy`
  while the files are `<name>_template.ivy.template`, the suffix that lets the indexer skip
  them, so `ivy_patterns(mode="scaffold")` answered "No templates found for pattern '<kind>'
  with options" for every pattern; the corpus now names the real files. The new test checks that
  every path the catalog names is a file, and that one scaffold call per template-bearing
  pattern and option returns that many files, through a workspace whose patterns folder links
  to the corpus's (so no stored index is loaded); it skips where no corpus sits beside the
  checkout. The smart-suggestion hint for a `_frame` or `_message` file now names
  `ivy_patterns(mode="scaffold", protocol="<protocol>", pattern="monitors")` and
  `ivy_patterns(mode="scaffold", protocol="<protocol>", pattern="serdes")` where it named a
  plugin command that does not exist, and the glossary gains **Pattern template** and says
  that a directory holding no `.ivy` source is not a protocol.
- A Language Server's semantic diagnostics read the model's names under the model's lock, so
  an open file's diagnostics are no longer lost to a race with the deep index. The
  shadow-declaration check walked the model's name index while the deep index wrote rows on its
  own thread, and the walk could raise "dictionary changed size during iteration": the
  publish made when the server finished setting up then logged "Publishing … again after
  set-up failed", and the open file kept the structural diagnostics it was given before the
  index existed. The check now walks a copy of the name index that the new
  `SemanticModel.name_index()` takes under the lock. Which declarations it reports, and how,
  is unchanged.
- A file read below the parser tier gives an `export action` or `import action` the two rows
  the parser gives, and hover reads an export's row as its statement. The lexer scan took the
  keyword `action` for the name of such a statement's row, so `export action send(x:t)` gave
  one export row named `action` and the action no row of its own, and it named a dotted
  `export frame.ack.handle` by its first part; the regex tier gave no export or import row at
  all, nor an action row for either form. Over the stored indexes of 2026-10-25, 922 of the
  2,152 declared actions had no row at either lower tier, every one an `export action` or
  `import action`. Both tiers now give the action's own row and the export's or import's row,
  each named by the action, on the line of the name exported, so a two-line `export` /
  `action f` puts both on the action's line, as the parser does. The lexer scan nests a dotted
  export under the same-file object its path names, by its last component, whether the object
  is declared before the export or after it, and otherwise keeps the whole name; the regex tier
  keeps every row at the root, as it keeps every other. Hover wrote an export's keyword twice
  (`export send export send`, `export recv import recv`) and a lexer-scan action's name twice
  (`action f f(x:t) = {`); an export's row now reads as its statement (`export send`,
  `import recv`, `export frame.ack.handle`) and a lexer-scan action row as the parser's
  (`action f(x:t)`). The outline, go-to-definition, hover and the requirement graph's action
  nodes follow, for a file the parser cannot read (mid-edit, or through an include's syntax
  error, as coap's `coap_shim.ivy` in the stored indexes). The stored-index format moves to 9,
  so an index stored at 8 reads `stale_major` until a build rebuilds it.
- A Language Server's `ivy_coverage` counts only the files its semantic model has analysed, and says
  so while the model fills. Every reply, in every mode, carries `analysed: {files, of}`: of the
  scope's workspace files (`of`; standard-library files, which no pass analyses, are not counted),
  how many are analysed. While some are not, the reply is INCOMPLETE `still_computing`, keeps its
  counts as a reading of the analysed files, and carries one warning that says whether the server
  is still indexing, how far its background analysis has gone, or that a file is analysed when it
  is opened or at the next start; it never advises `ivy_index`, which reloads none of the server's
  model. A `stats` run then stores no coverage baseline and leaves the previous one in place, a
  `diff` compares nothing ("Coverage not compared: N of M files in this scope are analysed"), and
  `gaps` and `matrix` carry the same outcome. Before, an empty model read VACUOUS `no_evidence`
  with advice to run `ivy_index`, and a partly filled one read PASS on a low count. The background
  bulk pass now gives Tier 1 to every covered file and keeps its test-scope cut for Tier 2, so a
  whole-model reply completes once its Tier 1 phase ends; its summary counts Tier 2 against the
  files that get it, and a file that cannot be read or decoded no longer aborts the pass. A start
  from stored indexes marks every file its indexes' own manifests list, whether or not it holds a
  node. `ivy_diagnostics`' semantic layer reports a file not yet analysed as a layer error instead
  of checking its empty rows, and `ivy_verify(fan_out=True)` runs the whole file, with its own
  reason and without caching the result, when the file or its includes are not analysed yet,
  instead of reading them as declaring no isolate. The glossary gains **Analysed file**.
- `ivy_coverage(mode="diff")`'s two refusals that the caller can fix carry their own ERROR reasons,
  and each one's message, which is also its outcome's detail, names the cause. With no requirement
  loaded, the reply is ERROR `no_requirements` and names where it looked: for a protocol whose folder
  exists, `No requirements manifest under protocol-testing/<p>/`, or that no manifest there lists a
  requirement, with each manifest's path and why; with no protocol, or a protocol that names no
  folder (manifest discovery then searches every protocol's), `No requirements manifest in the
  workspace lists a requirement`. With no baseline, the reply is ERROR `no_coverage_baseline`; its
  message still begins `No coverage baseline cached`, names the scope as before, and says, before
  its advice to run `stats`, that a coverage baseline is held by the server process that answered
  the statistics run, so a `stats` that another server process answered is not seen here. Before,
  both were plain errors, typed ERROR `internal_error`, the server's own fault, and the baseline
  refusal's advice was false right after a `stats` that another session's Language Server had
  answered. Both reasons join the outcome contract's ERROR set, neither partial nor cacheable, with
  the next action `fix_environment` as for every ERROR, and the journal's outcome reasons.
  `CONTEXT.md`'s **Coverage baseline** says it is kept by the server process that answered the
  statistics run. The message `No requirements found` is gone.
- A declared action's symbol sits on its declaration line, the line of its own `action` or
  `method` keyword, on the parser tier as on the other two. Ivy's parser gives an action
  declaration its body's line whenever the body has one, and a body of one statement carries
  that statement's line, so the parser tier put such an action one to five lines below its
  keyword (755 of the 2,152 declared action rows in the stored indexes of 2026-10-25); an
  object or variant member carries no line, and the keyword scan then took the first
  same-named declaration in the file (163 rows; every QUIC frame variant's `handle` sat on
  `quic_frame.ivy`'s first `action handle`). The parser tier now reads the line from one lexer
  pass over the file: the nearest `action` or `method` keyword at or above the declaration's
  own line whose name ends in the action's last component. A mixer action keeps its
  `before`, `after` or `implement` line, an instance expansion (its location carries the
  parser's reference to the module body) keeps the line it had, and a declaration with no
  matching keyword keeps the keyword scan's line. An `export action` keeps its two rows, both
  now on the declaration line. Built from a copy of the corpus with this engine and without
  it, the stored rows are the same but for 356 declared actions' lines in bgp, minip and
  quic, and no declared action sits off its declaration line; the expansions of a same-file
  module's action still take the file's first declaration of that name (the 24
  `trans_params_ops` `set` rows on `quic_transport_parameters.ivy`'s first `action set`).
  The outline, go-to-definition, the requirement graph's action
  nodes and the hints drawn on them, and the semantic model's `call` references follow. The
  stored-index format moves to 8, so an index stored at 7 reads `stale_major` until a build
  rebuilds it.
- A stored requirement's text no longer carries the label Ivy's parser numbers an unlabelled
  `require`, `ensure`, `assume` or `assert` with inside an object, and a monitor of a target
  whose name holds brackets of its own is read with its target and kind. The parser labels such
  a statement `asrtN` from one process-wide counter and, inside an object, qualifies the label
  with the object's path (`[frame.asrt4618] false`, `[vector[tls.extension].spec.asrt12] …`);
  only the bare `[asrtN]` was stripped, so most stored texts kept a number that depended on how
  many formulas the process had parsed, a `require false` inside an object drew no dead-guard
  hint, and a label's object path could wire a READS edge to a name the predicate never reads.
  A label the user wrote (`require [my_check] …`, qualified the same way) stays. The parser
  names the action it makes of a monitor `<target>[afterN]` and the like, and a target such as
  `vector[tls.extension].spec.set` (the monitors of an instance of a parameterised module) was
  not recognised, so its requirements kept the numbered name as their monitored action, with
  kind `direct`. On a fresh extraction of the corpus no stored text keeps a counter label (bgp
  171, quic 1510, apt 2090, minip 145 and coap 109 before) and no monitored action a counter
  suffix (quic 20 and apt 20 before); 29 `ivy.require.deadGuard` hints appear (bgp 2, quic 1,
  apt 25, minip 1); the 40 vector requirements read `after` (16) or `before` (4) and stay
  guarantees; READS edges fall from 2156 to 2150 in quic and from 3039 to 3025 in apt, each lost
  edge wired from a label's path; requirement classes, trivial formulas, covered requirements
  and the `ivy.monitor.orphanedHook` and `ivy.action.noMonitor` counts are unchanged, the one
  orphaned hook on each vector line now naming `vector[tls.extension].spec.append`. A stored
  index keeps the old texts until its next rebuild; the index format is unchanged.
  `patterns.MIXER_NAME_RE` carries the target, the kind and the counter as groups and is now
  the extractor's pattern for the name, in place of its own `_MIXIN_NAME_RE`.
- The comprehensive quality gate's `manifest_exists` check passes when a requirements
  manifest of the protocol (a `*_requirements.yaml` anywhere under
  `protocol-testing/<protocol>/`) lists at least one requirement, read by the loader coverage
  credits requirements from. Before, it looked for the manifest among the protocol's `.ivy`
  files, so it never passed and no protocol's comprehensive gate could. Its detail names each
  manifest by its root-relative path and requirement count, such as `1 requirements manifest:
  protocol-testing/bgp/rfc4271_requirements.yaml (72 requirements)`, appends the count of
  validation warnings and the first one with its manifest's path when there are any (a
  warning does not fail the check), and on a failure says that no manifest is under the
  protocol's folder, or names each manifest found with why it lists no requirement. The
  check's name and keys are unchanged. `ivy_patterns(mode="check")` reads `has_manifest` the
  same way, where it looked only in the protocol's top folder, counted any
  `*_requirements.yaml` or `.yml` name and loaded none; when it is false, its `traceability`
  suggestion begins with the same reason. On the corpus, bgp's comprehensive gate passes, 8 of
  8, for the first time, quic and minip pass check 7, and `has_manifest` reads as before on
  all five protocols.
- The requirement graph's actions are declared actions and the targets of monitors and
  `implement` blocks, so `ivy.action.noMonitor` no longer fires on what is not an action. A
  relation, a function, a definition or a derived (each a `Function`-kind symbol) makes no
  action node, nor does a mixer action, the action Ivy's parser makes of each `before`,
  `after`, `around` or `implement` block and names `<target>[afterN]` and the like, which no
  requirement ever names. A monitor's or an `implement` block's own symbol places its target's
  node only when no declaration of the target is seen, so a declared action's node sits at its
  declaration rather than on a monitor in a file that sorts earlier. The regex parse tier now
  gives an action declaration the `Method` kind the parser and the lexer scan give it. Rebuilt
  from today's stored indexes, the coverage `noMonitor` hints fall from 230 to 45 in bgp (277
  action nodes to 92), from 1188 to 294 in quic, from 1585 to 381 in apt, from 41 to 19 in
  minip and from 82 to 56 in coap; the orphaned-hook warnings are unchanged. Every count read
  from the graph's actions falls with them. The `ivy.action.noMonitor` quick fix inserts the
  action the hint names in its `data` (`{"action": <name>}`): the graph's qualified name for a
  coverage hint, the declared or exported name for the others. Before, it read the name back
  from the message, so a dotted name such as `net.connected` got `after action_name {`, and
  the coverage hint's own suggested fix named only the last component.
- `ivy_coverage`'s `diff` reports a regression on a scope whose files lost their last RFC
  annotation. Every `stats` run now stores its scope's baseline, an empty scope's included, with
  the sets its reply shows (none covered, none uncovered, 0 %), so an empty `stats` replaces an
  older baseline of the scope instead of leaving it in place. `diff` compares an empty reading
  like any other: a requirement the baseline covered is a new gap, and one covered now is
  recovered. Each empty side adds one entry to `warnings` ("The baseline's scope held no RFC
  annotations: it counted no requirement." and "This run's scope holds no RFC annotations: every
  requirement the baseline covered is a new gap."). `"No requirements found"` now means only that
  no requirement manifest is loaded, and `diff` answers it before it looks for a baseline. Before,
  it also answered an empty current reading, so the regression was lost, and with no manifest
  and no `stats` it said to run a `stats` that could not help.
- The `ivy.action.noMonitor` hints say what each of their checks tests. The hints that ask the
  requirement graph read `Action '<a>' has no requirement in scope` (`in active test scope` under
  an active test) and `Action '<a>' has no requirement constraining it`: they fire when no
  `require`, `ensure`, `assume` or `assert` reaches the action, from any monitor or the action's
  own body. Before, they said the action had no before/after monitors, which was false for a
  monitor holding no requirement. The fallback hints that look for a monitor in the file, in the
  editor and in `ivy_diagnostics`, read `Exported action '<a>' has no before, after or around
  monitor in this file.` where they said `before/after`, although an `around` monitor already
  satisfied them. The code's explanation now covers both. No check changed.
- A section tag whose entries carry names draws the coarse-tag warning that names them: a
  qualified tag also expands to the manifest entries that continue it with `:` (a section's
  named entries, such as `rfc4271:8.2.2:active`), as well as those that continue it with `.`.
  `[rfc4271:8.2.2]`, whose section holds only named entries, is reported as `Coarse tag
  [rfc4271:8.2.2] … to 5 requirement(s), none credited as covered: […]` where it read
  `Unresolvable tag [rfc4271:8.2.2] does not match any requirement in the manifest, exactly or
  by prefix.` Coverage still credits only an exact tag. Orphan detection follows the same
  expansion, so such a tag no longer draws `ivy.rfc.orphanedTag`, and COVERS edges (with
  `ivy_search`'s `req_ids`) reach the named entries. A tag that is itself a manifest key, or
  that names no document, matches as before. The coarse-tag texts now state the present: the
  warning says `none credited as covered` where it said `previously all credited as covered`,
  the monitoring `summaryLine` reads `N requirement(s) reached only through coarse-tag prefix
  expansion are not counted as covered; coverage requires an exact tag per requirement.`, and
  `CoverageStats.previously_credited_via_prefix` is renamed `reached_only_via_prefix`.
- A view given a file and no test, as `ivy_visualize(mode="requirements", action_file=…)`
  without `relative_path` is, takes that file's own test scope when the file is a test entry
  point or a verification harness, and is otherwise unscoped: `scopeInfo` reads
  `{testFile: null, scoped: false}` and every action's `direction` is null. It used to take
  whichever test holding the file came first in the string hash, so a stack file's
  directions and `scopeInfo.testFile` changed from one process to the next (quic's
  `quic_stack/quic_frame.ivy`, held by 107 tests, took a different client test under each of
  three hash seeds), and a test base could take an includer's scope instead of its own. A
  file no test holds no longer takes the active test's scope: the active test scopes a view
  only when the request names neither a file nor a test.
- `ivy_patterns(mode="validate")`'s monitor check names every monitor kind it accepts: an
  exported action other than `_finalize` with no monitor is reported as `Exported action '<a>'
  has no before, after or around monitor`. Before, the warning read `has no before/after
  monitor`, although an `around` monitor already satisfied the check, so it left out one of the
  fixes that clear it. The check itself is unchanged.
- `ivy_coverage(mode="diff")` answers a refusal of the current coverage as itself, before it looks
  for a baseline: whenever the current computation refuses (`success: false`), `diff` returns that
  refusal unchanged as its whole reply. While the MCP process loads its stored indexes, or while the
  model build waits behind another build on the build lock, `diff` now answers INCOMPLETE
  `still_computing` with the words every other model reader gives (`Semantic model build is queued,
  waiting for the stored-index load`, or `… waiting for the <name> build`), and a `relative_path`
  that fails validation gets the same message `stats` gives for it. Before, only the `no_test_scope`
  refusal was returned ahead of the lookup, and any other refusal was answered ERROR `No coverage
  baseline cached … Run ivy_coverage(mode='stats') first.`: true, since no `stats` had run on a
  model, but it hid why and gave advice that could not help. A real coverage result never sets
  `success`, so one whose outcome is INCOMPLETE or VACUOUS still compares against its baseline.
- A bracket label is an RFC tag only when it names a document and a section: a lowercase
  document id then digits, `:`, and a section that starts with a digit (`rfc9000:4.1`,
  `rfc4271:4.2:hold_timer_calc`, `minip1:2.1`), each label of a bracket judged alone. Any other
  label, such as `[8]`, `[4.1]`, `[1c]` or `[B:2]`, is a local requirement label: `parse_rfc_tags`
  drops it, so neither the semantic model's RFC annotations nor the requirement graph's
  `bracket_tags` hold one, and it credits nothing. Before, the graph kept every word-shaped
  label and qualified a bare one with the one RFC prefix in scope, so quic's local labels `[6]` and `[8]`
  credited `rfc9000:6` and `rfc9000:8`, and `ivy_visualize(mode="summary")` read quic 2 of 111
  covered where `ivy_coverage` read 0; both now read 0. A bare or dotted number no longer
  expands to manifest ids (`normalize_tag_to_manifest_ids`) and is no longer qualified
  (`exact_manifest_id`); the ambiguity warning for a bare tag goes, with
  `normalize_tag_with_diagnostics` and `TagResolution`. COVERS edges come from RFC tags only, so
  `ivy_search` shows no RFC sentence for a require whose only label is local (quic's 487 such
  edges go); `wire_coverage_edges()` takes no argument, and `load_manifests_by_protocol_dir`
  goes with the per-protocol scope it served. A tag whose document id is not `rfc<N>`, such as
  `[minip1:2.1]`, is now read before prose as well as at the end of a line. The stored-index
  format is 7, so an index stored at 6, which can hold local labels, is rebuilt.
- A test scope's tester role is the tester's own part in the test, as the behavior files the
  test includes name it: a server test includes the client behavior, so its tester reads
  `client`. Before, the role was inverted from the behavior file, so every stored `client` or
  `server` value named the implementation's part (each server test read `server`), while the
  scope reply, the test list's `testerRole` and the mirrors all call it the tester's. A BGP
  speaker test reads the new value `peer` (a `speaker_behavior` or `peer_behavior` file) where it
  read `unknown`, and a test whose behavior file holds `clients_behavior` (quic's and apt's
  multi-client server tests) reads `client`. Mim keeps precedence, and two different parts, or
  none, read `unknown`. `MirrorRole` gains `PEER`. The stored-index format is 6, so an index
  stored at 5, which holds the old values, is rebuilt.
- An action or a state variable is named within its protocol: a requirement graph's node is
  identified by (protocol, qualified name), its id is `<protocol>/<qualified name>`
  (`node_id`), and two protocols that declare one qualified name hold two nodes. A node was
  keyed by its bare qualified name and the first writer kept it, so in a graph holding several
  protocols quic's names collapsed into the apt protocol's system model of quic (336 shared
  names), coap's (48) or bgp's (15), and which file a shared name showed followed the order
  the scan's threads finished in. A file's protocol is the directory directly under
  `protocol-testing/` that holds it, so apt's system models belong to apt; a file under no
  protocol directory takes the workspace root's own name (`protocol_of_file`, beside
  `path_below_protocol_root`, the two sharing `protocol_root`). A requirement's CONSTRAINS,
  READS and WRITES edges reach its own protocol's nodes, and its formula is matched against its
  own protocol's state variables only. Completion, code lenses and the requirement diagnostics
  look a name up in the open document's protocol, the orphan list of `ivy_coverage(mode="gaps")`
  and the orphaned-hook hint in the requirement's, compile-found actions in the compiled test's.
  A node that several files of one protocol declare shows the first declaration by real path,
  then the lowest line, whatever order the build adds symbols in, and replaces a node showing
  another declaration, so a re-index of the first declarer no longer moves the node to another
  file (`populate_actions_from_symbols`, `populate_state_vars`; the MCP process's live build
  takes requirements and write sites in the same order). Every reply entry for an action or a
  state variable carries `protocol`: `ivy_visualize`'s requirements view (its actions and their
  state variables), summary rows, and dependencies and state-machine nodes, `ivy_quality`'s
  suggestions, and `ivy_coverage(mode="gaps")`'s `unguardedStateVars`; `name`, `qualifiedName`
  and `label` stay bare. A test scope still names its actions bare, so a scoped view's
  `direction` is read from the qualified name. `RequirementGraph` and `ScopedRequirementModel`
  take the workspace root, and a replaced graph is given it (`set_workspace_root`); the root is
  never pickled, and no stored format changes, since no stored graph holds an action or a
  state-variable node. `get_all_state_var_names` is `state_var_names_by_protocol`, and
  `populate_state_vars` and `wire_state_var_edges` take each protocol's names. The glossary's
  **Protocol** and **System model** entries name the two terms.
- `ivy_patterns(mode="validate")` returns its issues in one order, whatever the process's
  string hash seed: by severity (`error`, `warning`, `info`, then any other, grouped by name),
  then by the check that raised the issue, in the order the checks run (serdes, monitors, shim,
  module), then by `related` (a null one last), then by message, then by file and then line (a
  null one last). Before, the monitor and module checks looped over sets, so the order changed
  from one process to the next (apt's 60 issues came in a different order under each of three
  seeds), and the markdown, which shows the first 50 issues, could show a different 50.
- `ivy_analysis(mode="scope")` gives a test's figures (`tester_role`, `include_closure`,
  `include_closure_size`, `exported_actions`, `imported_actions`) only for a file that has
  its own test scope, taken from that test scope, and names it in a new `test_scope` key:
  `{path, kind}`, `kind` being `entry_point` or `harness`, or `null` for any other file.
  Every figure used to come from the first test, by path, of those whose test scope holds
  the file: a test got its own figures only because a test base sorts before the tests that
  include it, and a stack file held by 107 tests answered with one client test's role and
  66 files while 54 of those tests are server testers. A file with no test scope of its own
  now gets no single test's figures, and `mirror_roles`, every holding test's role, is
  present whenever `endpoint_mirrors` is not empty (it was written only for two or more
  holders). With no requirement graph the mode is refused, ERROR `model_not_ready`; it
  answered an empty `endpoint_mirrors`, which reads as "no test scope holds the file". The
  markdown shows the test scope and each listed test's role.
- A client whose handshake declares pull diagnostics (`textDocument.diagnostic`), as
  vscode-ivy's does, is sent no `publishDiagnostics`: it was given every diagnostic twice,
  pushed and pulled, into two collections. A client that declares none, Claude Code among
  them, is pushed to as before, and is no longer sent `workspace/diagnostic/refresh`, which
  it rejected. A pull now reads what the document's open, change or save stored, and
  computes only when nothing is stored for the pulled text, from the index's parse when it
  holds one, else one parse, never running the analysis pipeline. A result id names the
  stored text and both diagnostic lists, so a pull is no longer answered Unchanged over
  diagnostics that changed for the same text. When a change, a save, an includer re-index,
  `ivy/verify` or a switch of the active test changes what a pull client would be given,
  the client is sent one refresh request, if its handshake says it takes them; `ivy/verify`
  and the switch now read the semantic model. `AnalysisPipeline.analyze` raises
  `ValueError` on a trigger it does not know, the shutdown summary drops
  `diagnostic_gap`, each pull logs at DEBUG how it was served, and one INFO record at start
  names the client's channel.
- `ivy_coverage(mode="gaps")` reads `relative_path` once, as `scope_reading` names it,
  and every list keeps the items whose own file was read: `unguardedStateVars` and
  `orphanRequirements` now follow a test's test scope, a directory, one file or the whole
  model, as `uncoveredRfcRequirements` already did. At a test scope a state variable counts
  as guarded, and as written, only by the requirements, properties and write sites inside
  the test scope; at any other reading the whole graph supplies that evidence. An orphan is
  still judged against every action in the graph. The summary's `totalActions`,
  `totalRequirements` and `totalStateVars` count the files read, and `unguardedCount` and
  `orphanReqCount` the lists before any cut. At a test the requirement graph holds, the
  reply used to be ERROR `internal_error`, from a `TypeError` in its pattern step, with
  both lists empty, and at any other path neither list narrowed. A graph that holds
  requirements but no state variable now says so in one warning, so an empty
  `unguardedStateVars` no longer reads as every variable guarded; the outcome is
  unchanged. The Language Server's own `ivy/coverageGaps` request keeps reading its
  `testFile`, else the active test, and its `scopeInfo` is now true at a known test.
  `apply_scope_filter`'s reading is `read_scope`, which returns a `ScopeRead` (the reply's
  `scope_reading` and the files it holds), and a WRITES edge's write-site file is read by
  `write_site_file`.
- `ivy_patterns`' description states the reply each mode builds. Each mode's line names its
  reply's top-level keys and row fields: validate's names `summary` (the detected patterns
  counted by kind), `issues` (`severity`, `pattern`, `message`, `file`, `line`, `related`) and
  `issue_count`, with no `valid`, and says that a completed validate run is PASS and its issues
  carry the findings, by severity. Before, every line named keys no reply carries (`valid`,
  `instances`, `files[]`, `shared[]`, `score`, `source`). The pattern markdown formatters render
  the reply's real keys, one formatter per mode: validate shows its issue count, the counts by
  severity and the issues as a table, where it showed the count alone; analyze shows the counts
  by kind and its rows (kind, name, file, line) as a table, where it showed every row as
  "0 instances"; compare shows each kind's count in the two protocols and their delta, where its
  formatter raised on every reply and the generic one rendered it; scaffold shows each generated
  file's target, template and content, where it showed none. The analyze and validate tables
  show their first 50 rows and say how many there are.
- A Language Server that ends cleanly, on an `exit` notification or when its stdin closes
  (how almost every client ends it), no longer spends minutes in the interpreter's teardown
  of its heap: on a QUIC or apt workspace that walk took 2–4 minutes, with the server's
  memory and a core held throughout. Once pygls returns, the server runs one cleanup (the
  registered subprocesses, the pool workers, the PID file, the sidecar's port file and
  session slot, then every flat staging directory), writes one last `[MIL:shutdown]` line
  naming how it ended, its exit code and the cleanup's time, flushes and closes every
  logging handler with at most 1 s for each handler's lock, and ends with `os._exit(0)`, as
  the signal path already did. Running work is not waited on. The staging directories are
  kept in one registry, `staging_dirs` in `ivy_lsp.core.staging.flat`, which this end
  drains and `atexit` drains for every process that still leaves through the interpreter.
  The stdio MCP process (`--mcp`) is unchanged.

- `ivy_visualize(mode="requirements", action_file=…)` and
  `ivy_quality(mode="suggestions", relative_path=…)` keep only the items whose own file is
  the file named, the two compared as real paths. Both fell back to any file of the same
  basename or path suffix, so in a graph holding quic and the apt protocol's system model
  of quic, a bare `quic_frame.ivy` answered with the system model's actions, status PASS;
  and the suggestions also kept any item named like one of the file's actions or state
  variables, items with no file among them. A suggestion with no file now belongs to no
  file. A path that names no file, nothing under the workspace root or its
  `protocol-testing/`, or a directory, is refused, ERROR `file_not_found`, naming each
  place tried; it used to come back as a PASS.
- `ivy_patterns` shows a `_finalize` row on the line where the file declares
  `export action _finalize`. The row came from a whole-file search for the name and
  carried no line, so every one showed 0, though a test declares `_finalize` on a real
  line; and the first mention is often a comment or a `call _finalize` above the
  declaration, so it is not the line either. A file that only calls `_finalize`, or names
  it only in a comment, still gets the row, with no line (0). No row is added or removed.
- A declaration's line is the line it is written on. The `.ivy`-source patterns opened
  with `^\s*` under `re.MULTILINE`, and `\s` also matches a newline, so the match for a
  declaration that follows blank lines started on the first of them, and every line taken
  from the match came out one to three lines early: the lines `ivy_patterns` and
  `ivy_propagation` show, the export line of an `ivy.action.noMonitor` diagnostic in
  `ivy_diagnostics`, Tier 3 symbol ranges, instance and monitor reference lines, and the
  monitor, state-variable and property code lenses (the property lens never found its
  property). The regex requirement extractor, the fallback when the lexer fails, put the
  first statement of every block on the line of its `{`, and its requirement lines and
  their `file:line` ids, its writes, and its export and import lines took the same drift.
  The 34 patterns spell their indentation `^[^\S\n]*`, as `ASSERTION_RE` already did, and
  `tests/test_ivy_regex_indentation.py` refuses a new multiline pattern that opens with
  `^\s*`. The stored-index format is 5: an index stored at 4 is not loaded, and a build
  rebuilds it.
- The pattern library sees a shim's network handlers. `detect_shims` looked for
  `implement X.recv` (and `.connected`, `.accept`) among the matches of
  `MONITOR_BLOCK_RE`, which matches `before`, `after` and `around` only, so it found none,
  and `ivy_patterns(mode="validate")` warned "Entity roles defined but no shim recv handler
  found" wherever an entity had role modules. It reads `IMPLEMENT_BLOCK_RE` now.
- A save whose on-save compile submission fails keeps its Tier 2 result. The submission (its
  order, the disk read, the include-closure walk, the cache lookup and a served cache hit's
  callback) runs on the save's own analysis thread, and an error raised there was re-raised
  into the save's analysis, which lost its Tier 2 parse: the publisher logged `Pipeline
  analysis failed for …` and the save's diagnostics parsed the file again. The error is now
  logged at WARNING (`Tier 3 submission failed for …`) with its traceback, the Tier 3 running
  flags are cleared as before, and the analysis returns its Tier 2 result. A callback that
  raises on the submission's waiter thread is still logged by the compiler manager. The
  pipeline's module docstring and `run_tier3_background`'s, and the compiler adapter
  protocol's `compile_background`, no longer say "background thread": the submission runs on
  the calling thread, and only the compile and its delivery run in the background.
- `ivy_coverage`'s `diff` counts from the coverage baseline the last `stats` run left, whole.
  The baseline was the `stats` reply itself, and that reply drops its internal ID lists by
  default, so a `diff` after a default `stats` reported every covered requirement as
  recovered and could never report a new gap. The baseline is now its own record of the
  run's covered and uncovered requirements, taken before the reply is cut. Only `stats`
  sets it: a `gaps` call or an earlier `diff` no longer moves it, so successive diffs count
  from the same `stats`. `unchanged_uncovered` counts the requirements uncovered on both
  sides, past the 50 a reply lists.
- A file's light export/import row (the cold start's fast pass, the unsaved overlay and a
  failed parse's fallback) names the action of `export action NAME(...)`, `import action
  NAME(...)` and `export action NAME = {` lines. Its lexer path read the keyword `action`
  as the name, once per such line, and kept only the last such line, so a cold start's
  scopes named `action` instead of the actions. The row now reads the file as the parser
  does: nothing inside a `module` body, which is a template expanded only at an
  `instance` line, and a name inside an `object`, `isolate`, `class` or `extract` body
  prefixed with the enclosing names when that body declares the action
  (`object o = { import action c(x:t) }` gives `o.c`). The regex fallback, used when the
  PLY lexer is missing or fails on the file, still reads every line flat.

- `ivy_quality(mode="suggestions")` prints each suggestion's text. The suggestions
  for a state variable, a missing guard, an uncovered action and an unguarded state
  carry their text as `reason`, which the formatter never read (it read `message`,
  `suggestion` and `text`), so each one printed as its priority alone: `- [high] `.

- `ivy_assumptions` compiles when it is called on a Language Server's MCP sidecar. A
  client that reaches the engine only through the sidecar (`python -m ivy_lsp
  --mcp-port <port>`) used to get `This server has no compiler manager`, because only
  the standalone MCP process built a compile manager. The sidecar now builds one of its
  own at its first such call once the server's indexer exists, with the MCP process's
  keys (`compile_timeout`, `compile_cache_ttl`, `compile_workers`,
  `compile_queue_timeout`), and the Language Server shuts it down beside its own. It
  never borrows the Language Server's manager, where a tool's compile and the server's
  on-save or bulk compile of one file would withdraw each other. A call made before the
  indexer exists answers `This server has no workspace index yet …` and builds nothing;
  a build that raises answers `This server could not build its compile manager …`, the
  Language Server's log says why, and the next call tries again. The standalone MCP
  process's error now says "compile manager". The tool stays `local_only`: the
  plugin's MCP process never delegates it.
- A Language Server whose workspace root reaches its sidecar spelled through a symlink
  (on macOS, any root under `/tmp`) or with a trailing slash now names its session slot
  and its workspace port file as its own session's ivy-tools server polls them. The
  sidecar hashed the root as it was given, while the ivy-tools server hashes the real
  path workspace detection returns, so the two named the slot differently: the ivy-tools
  server never found its own session's Language Server, and every delegable call ran
  locally, from the model it built at start-up, with nothing saying so. The sidecar now
  resolves its root as detection does, whether the indexer hands it over or it falls back
  to `IVY_WORKSPACE_ROOT`, and the fallback's start-up line names the spelling it
  resolved.
- An assertion followed by a blank or whitespace-only line no longer stops its file's
  diagnostics. `ASSERTION_RE` took the line breaks around an assertion into its match
  (under `MULTILINE`, `\s` matches a newline), so the missing-tag hint's range, which
  ended where the match ended, ran backwards on 57 of the 676 `.ivy` files under
  `protocol-testing/`: `IvyDiagnostic` refused it, and the open or save published
  nothing for the file. The pattern now matches whitespace other than a line break and
  ends right after the assertion's `;`, so every missing-tag hint spans its keyword
  through its `;` on one line. The same matches also put `ivy_diagnostics`' hint on the
  blank line above the keyword (165 assertions) and, on three assertions, led the
  "Append RFC bracket-tag template" fix to insert the template before the keyword,
  which commented the assertion out.
- A Language Server confirms its own Claude Code process again, whatever the user's
  locale. The engine compares Claude Code's record of a process's start, written
  month first (`Wed Oct 21 14:46:43 2026`), with `ps -o lstart=`, which ran in the
  inherited locale and under a day-first one such as `en_NZ.UTF-8` printed
  `Wed 21 Oct 14:46:43 2026`. So no process was confirmed: a Language Server wrote
  no MCP session slot, the MCP server never confirmed its owner, and the engine's
  session id fell past Claude Code's record to the shared hint. `ps` now runs with
  `LC_ALL=C` beside `TZ=UTC`, as the plugin's reader already does.
- A syntax error is published at its own line. Ivy's parser raises
  `ParseError(lineno, token, message)` with `.lineno` a plain int and the text in
  `.message`, which `_convert_error_to_diagnostic` read as neither form it knew, so
  the diagnostic sat at line 1 with `(169, ';', 'syntax error')` as its message. It
  now sits at line 169 with `syntax error (unexpected token ';')`. An error raised
  in an included file stays at line 1 and its message names that file;
  `unexpected end of input` sits at the document's last line. `compute_diagnostics`
  passes the document's path to tell the two apart, and `format_ivy_error` takes
  `with_location` and gives a lineless `ParseError`'s message instead of its args.
- The language server exits after `shutdown` and `exit` on Linux. Its two index
  pools, the deep indexer's (`ParallelDeepIndexer`) and the `ivy index` builder's,
  took the platform's start method, which on Linux is fork. A worker forked from
  the threaded server could inherit a held lock and hang, and the pool's `with`
  block then waited on it, so the server was killed after 60 s. Both pools now
  start workers by spawn, as macOS does by default and as the compiler worker
  already did.
- A plugin-topic source stamp and the dossier's `Plugin:` line name the plugin
  snapshot the server was started from. A session launched through the plugin's
  `ivy-claude` runs an export of one plugin commit under
  `<PANTHER root>/.plugin-snapshots/<sha>/`, which is no checkout, so `git` run on
  `CLAUDE_PLUGIN_ROOT` named the repository around it. The new
  `mcp/tools/plugin_snapshot.py` recognises a snapshot by its path and reads its
  commit from the export's `.session-snapshot.json` without `git`: the stamp is
  that commit at `plugins/panther-ivy-plugin`, clean, and the dossier line reads
  `<sha> (snapshot, clean)`; a snapshot whose commit cannot be read is stamped
  null with a warning, and the line says why. It is the engine's copy of the
  plugin's reader of the same name.
- A Language Server's MCP sidecar no longer writes a port slot for a port it
  does not serve. It chose its port with a probe that bound and closed it, and
  uvicorn bound it later, so a peer could take the port in between; uvicorn's
  failed bind then ended the sidecar thread, and the server still wrote the
  workspace slot and the session slot for that port and logged it as started.
  The port is now bound before the thread starts and handed to uvicorn
  (`_bind_available_port`, `serve(sockets=[sock])`), and the slots are written
  only once uvicorn serves. A sidecar that ends before serving (uvicorn
  missing, a crash, an exit), or does not serve within
  `start_mcp_http_thread(ready_timeout_s=10.0)`, writes no slot, and the start
  raises `SidecarNotServingError`; one that serves after the start gave up is
  told to exit. The server then logs one WARNING, "MCP sidecar not started
  (<reason>) — MCP tools will not be served via HTTP; no port slot written".
  `[MCP-HTTP-READY]` and the "MCP HTTP ready" milestone are logged once uvicorn
  serves, no longer before it binds.
- Index pool workers no longer outlive their server. A server stopped by a
  signal ends in `os._exit`, which skips the pool's own shutdown, and an idle
  spawn-mode worker then waited on its queue forever, re-parented to PID 1
  and holding its dead session's log open. Each worker now waits on its
  `multiprocessing` parent's sentinel and exits once the parent is gone,
  including a parent killed while the worker was still importing
  (`exit_when_parent_dies`, started by `worker_init`), and the server's exit
  path SIGKILLs its `multiprocessing` children by PID first
  (`kill_multiprocessing_children`).
- `ivy_verify`'s cut `raw_output` no longer ends with "full output in
  /tmp/ivy-lsp-latest.log": nothing wrote that file. The note now names the
  full output file, or says why none was kept.

- `ivy_lsp/core/structural_lint.py`: the `ivy.action.unguardedWrite`
  emit site used `source="ivy-lint"` while the registry and the
  matching emit sites in `ivy_lsp/core/coverage_hints.py` use
  `source="ivy-semantic"`. Drift surfaced by the codebase-wide
  source-consistency guard added in this phase. Aligned to the
  registry; existing tests pass without changes (none assert on
  `source == "ivy-lint"` for this code).
- A successful compile writes no row and no edge into the semantic model.
  Its rows described the whole compiled module under the compiled test's
  path, replaced that file's own rows, and left its RFC annotation rows
  where neither analysis tier could update them, so a tag changed or
  removed in a test file kept its old row until the server restarted. The
  compile's record stays in the compiler manager, and the requirement
  graph still receives the compiled actions. The relation flag of a
  compile record is now true for a symbol whose range is the boolean sort;
  it was false for every symbol. See
  `docs/adr/0002-a-compile-writes-no-row-into-the-semantic-model.md`.
- RFC offline mode (`IVY_LSP_RFC_OFFLINE`, the `rfc_offline` key) covers every
  RFC fetch. `ivy_extract_requirements`, `ivy_manifest(mode="refresh")` and
  `ivy_manifest(mode="staleness")` now reach an RFC through the RFC service;
  they fetched from the network whatever the flag said. With the mode on, a
  cached text or record is served whatever its age (it used to expire after
  `rfc_cache_ttl` although the text was on disk), a local file path is read
  from disk, and any other request is refused with the typed
  `ERROR environment_missing` and one sentence that names the mode. A search
  is refused the same way; it used to answer with no results. The staleness
  check skips a fetch it may not make and says so in its report, and never
  reports a match it did not verify. Online, extraction and the manifest
  refresh read the disk cache, and the staleness check still fetches anew.
  An `ivy_rfc(format="metadata")` result gains `record_fetched_at`, the time
  the RFC Editor record was fetched (ISO 8601, UTC), with the mode on or off.
- The `mcp` extra asks `mcp>=1.26.0,<2`. mcp 2 removed `mcp.server.fastmcp`,
  which the engine imports, and a fresh install took mcp 2.3.0, under which
  the MCP tools did not import. An installed mcp that lacks that module is now
  told apart from a missing one: a `--mcp` start prints `[MCP-FATAL] MCP mode
  cannot use the installed 'mcp' <version>: ivy-lsp needs mcp>=1.26.0,<2.
  Install with: pip install 'ivy-lsp[mcp]'` once, where it printed the
  missing-package text under "Missing dependency", with the install line
  twice. An import failure on a module outside mcp is reported as that
  module's own error, no longer as a missing mcp. A Language Server whose
  sidecar cannot start for that reason logs the same text in its
  `MCP sidecar not available (...)` line, with no "missing dependency", and
  still serves without the sidecar.
- `ivy_verify`'s cache no longer serves a run that timed out. It stored every
  result and served it to any later `use_cache=True` call with the same file,
  isolate, action and seed, whatever that call's `timeout`, so a timeout
  answered the very retry its outcome advised (`retry_with_budget`). The
  outcome contract gains `is_cacheable(outcome)`: True for PASS and for a
  reason that states a fact about the model's bytes, which the cache's
  freshness check guards (`check_failed`, `diagnostic_error`, `empty_scope`,
  `no_obligations`, `unknown_action`, `counterexample`,
  `trivial_obligations`, `compile_error`, `model_unavailable`); False for a
  fact about the machine, the moment, the budget or the server's state
  (`timeout`, `aborted` and every other reason). A result is stored only when
  its outcome is cacheable; each fan-out run is stored on its own outcome, and
  a fan-out's merged result only when every run is cacheable and none was
  skipped for lack of budget. The result fingerprint ledger still records
  every call, stored or not. The plugin's vendored copy of the contract
  follows.
- The pre-warm thread says which stage was not requested. With
  `IVY_LSP_PREWARM_MODEL=0` it logs `[INDEX-MODEL-SKIPPED]`, and with
  `IVY_LSP_PREWARM_GRAPH=0` it logs `[INDEX-GRAPH-SKIPPED]`: once, at the
  thread's start and before the workspace load, both stages off included.
  `[MCP-PREWARM-SKIPPED]` still follows as the run's one thread-level token.
  Until now a stage switched off logged nothing, so a reader of the model's
  tokens met only `[INDEX-PREWARM]` and read "building" for as long as the
  graph stage ran; the plugin now reads the model as "off" at once, and its
  startup wait no longer waits for a model nobody requested. A skipped stage
  token is never evidence that a model exists. The sidecar's
  `[MCP-PREWARM] Model pre-warm disabled by config` line is unchanged.

### Removed

- `IVY_MCP_PORT` and `--mcp-port` are gone, with the fixed 19847-19857 port range and the
  `port` parameter of `start_mcp_sidecar` and `start_mcp_http_thread`. A `--mcp-port` left
  on a command line is ignored, as any unknown flag is. A client finds the sidecar's port
  in the workspace slot (`ivy-mcp-<workspace hash>.port`) or in its session slot.
- The tool wrapper's model readiness check, `_check_model_readiness`, with the reply it built
  (`_model_not_ready_response`: "Model is still building (~30s remaining). Use
  ivy_diagnostics(mode='structural') for immediate results, or retry this tool in 30 seconds.",
  or "Model build is queued, waiting for …", with `retry_after_seconds: 30`), and the
  `needs_model` key of every `_TOOL_METADATA` entry, which only that check read. The check
  went on only for a context carrying a `semantic_model` attribute, and the context both
  servers build (`ToolContext`, in the MCP process and in a Language Server's sidecar) has
  none, so it never fired and no tool ever sent that reply. A tool that reads the model or the
  requirement graph answers from its own handler while either is not ready, as before:
  `ivy_coverage` with INCOMPLETE `still_computing` ("Semantic model is currently building", or
  "Semantic model build is queued, waiting for …"), `ivy_diagnostics`'s semantic layer with a
  `layer_errors` entry after a wait of up to 5 s, and the requirement-graph readers with their
  own not-ready shapes. The tests that drove the check through a hand-built context with that
  attribute go; a test drives a tool through `safe_tool` with a `ToolContext` while the model
  builds and reads its handler's own answer.
- From `ivy_coverage(mode="gaps")`: `patternCoverage` (its `serdesGaps`, `monitorGaps`
  and `shimGaps`, and the `max_items` cut of them), which no reading ever filled; those
  checks are `ivy_patterns(mode="validate")`'s. Its `scopeInfo`, since `scope_reading` is
  the reply's one statement of the reading. And the "No cross-reference edges found for
  this symbol." note, since the mode takes no symbol.
- A stored index's `scopes/` folder (`.ivy-index/scopes/_meta.json` and one
  `<test>.json` per test), with `ProtocolIndex.scopes`, which loaded it. It was a
  second copy of each test's scope that nothing read any more. A build no longer
  writes it, and a build that writes a protocol's index removes the one an earlier
  build left (`ivy_index(protocol="all")` skips a fresh index unless `force=True`,
  so that folder stays until the protocol is next built). A load no longer opens
  it. Each test keeps its scope in the stored requirement graph, where every reader
  already found it; to read a test's stored scope, call
  `ivy_analysis(mode="scope", relative_path=<test>)`. The stored-index format number
  is unchanged.
- `scope=` on `ivy_coverage`, `ivy_verify`, `ivy_compile`, `ivy_diagnostics` and
  `ivy_analysis` (its includes mode). It took a test's name and resolved it to the
  first loaded protocol's test of that name, so where two protocols hold one (apt
  mirrors quic's tests) a quic test's name reached apt's mirror, and an unknown
  name ran unscoped with a log line only. A test is named by its path in
  `relative_path`, which already scopes to its include closure. Gone with it:
  `WorkspaceContext.get_test_scope`, `resolve_scope`, `inject_scope_metadata` and
  the `scope`, `scope_role` and `include_closure_size` it added to a reply
  (`ivy_analysis(mode="scope")` keeps its own `include_closure_size`);
  `ivy_diagnostics`' skip of a file outside the named test's closure
  (`scope_filtered`); `ivy_analysis`' include-graph filter; and the `_context`
  block's `ivy_role` and `tests_role`. A call that still passes `scope` has the
  key dropped and runs unscoped, as with any undeclared key.
- The Python 3.10 support code: the three `sys.version_info` branches that chose
  between the builtin `BaseExceptionGroup` and the `exceptiongroup` backport
  (`__main__.py`, `mcp/startup.py`, `mcp/sidecar.py`), the backport dependency,
  and the tests' own version branches (`exceptiongroup`, and `tomli` for
  `tomllib`).
- The read alias that reported an old `session_end` journal row as `turn_end`.
  `ivy_workflow_state(action="get_journal")` returns every row exactly as
  written: a row written under the turn-end row's old name, before 2026-09-21,
  keeps that name, as a row of a retired type always has. `_alias_legacy_entry`
  is gone; the old name stays refused on write. Mirrors the plugin's read doors.
- `ivy_compile`'s Docker route. A standalone MCP server started with
  `IVY_DOCKER_IMAGE` and `IVY_BASE_PATH`, or with `--docker-image` and
  `--base-path`, built an executor from `panther_ivy.api` and compiled inside
  a container, falling back to the native compile with `fallback` and
  `fallback_reason` on the result. The route sent a host include path into
  the container, so it could not compile a test as written. `ivy_compile` now
  always compiles natively, in the server's own interpreter. The two settings,
  the two arguments, `start_mcp`'s `docker_image` and `base_path` parameters,
  the `executor` and `base_path` fields of the server state and of the tool
  context, and the two result fields are gone, with the formatter's Fallback
  line. A configuration file that still sets `docker_image` or `base_path`
  gets the unknown-key warning; the two variables and the two arguments are
  ignored; and the error for an `ivy.ivy_to_cpp` the server cannot import no
  longer mentions a Docker image.

- `PROBE_STATUSES`, the public-action probe's status set in
  `core/verification.py`. Only a test that compared it with a literal read
  it; the probe's docstring still lists the four statuses, and the probe's
  tests assert each one.

- The `extract` kind in the isolate selection that `ivy_verify` fans out
  over. No producer emits a symbol of kind `extract`, so only `isolate` is
  selected now. No production behaviour changes.

- `IvyDiagnostic`'s check that `severity` is not `None`. No producer passes
  `None`: each passes a `DiagnosticSeverity` member or the field's default.
  A caller that passes `None` now gets a diagnostic with no severity instead
  of a `ValueError`, and `to_mcp_dict()` reports it as `"hint"`.

- `IvyDiagnostic.from_dict()`, the helper that turned a legacy raw-dict
  diagnostic into the IR. Every producer builds `IvyDiagnostic` directly and
  `tests/test_no_raw_dict_diagnostics.py` forbids the raw-dict shape, so
  nothing called it. Its severity-string table and the module logger, which
  only it used, go with it.

- The MCP sidecar's fallback to the SSE transport. The sidecar serves
  streamable HTTP only, the one transport the engine's delegating client
  speaks, and every mcp release the engine accepts (`>=1.26.0,<2`) provides
  it. An installed mcp whose FastMCP has no `streamable_http_app()` now fails
  the sidecar's start, which logs the `AttributeError` as a sidecar crash;
  until now that sidecar served SSE, which no client reads.

- The `IVY_LSP_WORKSPACE` environment variable and the `workspace`
  configuration key it filled. The workspace root has one name,
  `IVY_WORKSPACE_ROOT`: workspace detection's explicit step, the debug
  tracer, the session logger's key and the search for `.ivy-lsp.yaml` all
  read it (the file is looked for there, else in the current directory).
  Until now detection and the configuration file preferred the old name
  while the session logger preferred the new one. A process started by
  hand with `IVY_LSP_WORKSPACE` alone no longer gets that root: detection
  falls back to its markers and heuristics, and the configuration file is
  read from the current directory. The plugin's launchers and the Serena
  fork's Ivy server pass `IVY_WORKSPACE_ROOT`.

- The custom LSP requests `ivy/capabilities` and `ivy/compileTest`. No client
  sent either: the editor gets the same tool checks from `ivy/serverStatus`
  and compiles through `ivy/compile`, and a model has `ivy_status` and
  `ivy_compile`. A client that sends either now gets the protocol's
  method-not-found reply.
- The engine no longer looks for the launcher's session heartbeat or
  deletes it at exit: the launcher writes it and keeps it after the process
  ends. The `sessions_dir` key and its variable `IVY_LSP_SESSIONS_DIR`,
  which served only that lookup, are gone. A config file that still sets
  `sessions_dir` gets the unknown-key warning, and the variable is not read.
- The custom LSP requests `ivy/compilationStatus` and `ivy/includeGraph`, with
  the include-graph handler. No client sent either: the editor gets the same
  compilation numbers nested in `ivy/analysisPipelineDetail` and
  `ivy/batchStatus`, and a model reads includes through
  `ivy_analysis(mode="includes")`. A client that sends either now gets the
  protocol's method-not-found reply.

## [Unreleased] — Phase 1 Diagnostic IR Migration

Phase 1 of the diagnostic redesign. Every diagnostic producer in ivy-lsp now
constructs `IvyDiagnostic` IR objects (with construction-time validation) and
converts to the LSP / MCP wire shape only at the boundary via `.to_lsp()` /
`.to_mcp_dict()`. This eliminates raw-dict emissions, unifies the source of
truth for diagnostic codes, and ensures every published `lsp.Diagnostic`
carries the full LSP 3.17 schema (range, code, codeDescription.href, source,
severity, related-information, tags).

### Added

- **`IvyDiagnostic.__post_init__` validation** rejects empty/whitespace-only
  messages, negative lines, `severity=None`, and codes not in
  `DIAGNOSTIC_REGISTRY`. All raise `ValueError`.
- **`IvyDiagnostic.from_dict()`** boundary helper for converting legacy raw-dict
  emissions to validated IR. Handles 1-based → 0-based line conversion,
  case-insensitive severity strings, `severity=None` degradation to Hint.
- **`DIAGNOSTIC_REGISTRY` namespaced backfill**: every emit-site `ivy.*` code
  has a registered descriptor with `source` matching the runtime wire value.
- **Migration tests per emit cluster** (`test_structural_lint_migration`,
  `test_compute_requirement_migration`, `test_compute_semantic_migration`,
  `test_compute_pattern_migration`, `test_compute_coverage_migration`,
  `test_parse_ivy_check_output_migration`).
- **`tests/test_no_raw_dict_diagnostics.py`** CI fence forbidding raw-dict
  diagnostic emissions in `ivy_lsp/core/`, `ivy_lsp/lsp/diagnostics/`, and
  `ivy_lsp/mcp/tools/`. The fence ships with three transitional ALLOWLIST
  entries deferred to Phase 1.5 (`mcp/tools/diagnostics_tool.py`,
  `propagation.py`, `traceability.py`); Phase 1.5 closed all three.
- **`tests/test_diagnostic_schema_compliance.py`** integration test asserting
  every published `lsp.Diagnostic` carries the LSP 3.17 schema fields.
- **`tests/test_diagnostic_boundary_methods.py`** round-trip tests for
  `IvyDiagnostic.to_lsp()` and `to_mcp_dict()`.
- **`DiagnosticTag.Unnecessary`** is propagated through the IR (`data["tags"]`)
  and serialized in `to_mcp_dict()` so MCP consumers can filter coverage hints.

### Changed

- `check_structural_issues` (renamed from `check_structural_issues_raw`),
  `compute_requirement_diagnostics`, `compute_semantic_diagnostics`,
  `compute_coverage_hints`, the inline pattern checks in
  `compute_full_diagnostics`, and `parse_ivy_check_output` all return
  `List[IvyDiagnostic]` (was `List[Dict]` or `List[lsp.Diagnostic]`).
- Internal callers convert via `.to_lsp()` / `.to_mcp_dict()` at the LSP and
  MCP boundaries.
- Diagnostic-code synonyms consolidated. Removed `ivy.action.unguardedAction`,
  `ivy.unguarded-write`, `ivy.no-monitor` in favour of canonical
  `ivy.action.unguardedWrite`, `ivy.invariant.unguardedWrite`,
  `ivy.action.noMonitor`. Source strings on emit sites now match the registry
  descriptor for every code (no coined alternatives).
- Hyphenated legacy codes (`missing-lang-header`, `param-name-style`,
  `unguarded-action`, `missing-init`, `empty-init`, `duplicate-decl`,
  `unresolved-include`) renamed to canonical namespaced forms during their
  emit-site migrations.

### Fixed

- `IvyDiagnostic.to_mcp_dict()` previously did not serialize `tags`; now does.
- Several emit sites in `structural_lint.py` (`check_lowercase_params`,
  `check_duplicate_tags`, `check_commented_out_requires`,
  `check_unresolved_includes_raw`) bypassed `IvyDiagnostic.to_lsp()` and lost
  `code_description.href` on the wire. All migrated to construct
  `IvyDiagnostic` and convert at the boundary.
- `publisher.py:_convert_error_to_diagnostic` and the lexer-error fallback in
  `compute.py` no longer build raw `lsp.Diagnostic` directly; both go through
  `IvyDiagnostic.to_lsp()`.

## [0.11.0] - 2026-03-03

This is a collapsed entry covering all changes from v0.7.1 through v0.11.0.

### Breaking

- **Verification return schema**: `run_ivy_compile()` and `run_ivy_show()` return dicts now use `"raw_output"` instead of `"output"`. New keys added: `"diagnostics"`, `"diagnostic_count"`, `"error_summary"`. The MCP server JSON responses changed accordingly.
- **Unified diagnostic schema**: All three verification functions (`run_ivy_check`, `run_ivy_compile`, `run_ivy_show`) now return diagnostics with a `"source"` field (`"ivy_check"`, `"ivy_error"`, or `"cpp_compiler"`).

### Added

- **Unified error parsing** (`ivy_output.py`): `parse_ivy_output()` handles three error formats — standard ivy_check (`file:line: severity: message`), IvyError tracebacks (`ivy.ivy_utils.IvyError: ...`), and C++ compiler errors (`file:line:col: severity: message`). Deduplicates across formats.
- **Error formatting** (`ivy_output.py`): `format_ivy_error()` and `format_ivy_errors()` for human-readable display of Ivy parser errors, including raw tuples with nested include-chain locations.
- **Error summary extraction** (`ivy_output.py`): `extract_error_summary()` produces one-liner summaries prioritizing errors > warnings > raw output fallback.
- **Environment-variable timeouts**: `IVY_LSP_VERIFY_TIMEOUT`, `IVY_LSP_TOOL_COMPILE_TIMEOUT`, `IVY_LSP_SHOW_MODEL_TIMEOUT` with safety floors.
- **Shared verification module** (`verification.py`): Unified `run_ivy_check`, `run_ivy_compile`, `run_ivy_show` used by both LSP and MCP code paths.
- **Semantic model and analysis pipeline**: `SemanticModel`, RFC annotations, bracket-tag parsing, 3-tier analysis pipeline (T1: RFC annotations, T2: requirement extraction, T3: background compilation).
- **Scoped requirement model**: `ScopedRequirementModel` with per-test scoped queries, test scope detection, export/import extraction, and NCT classification.
- **New LSP features**: `foldingRange`, `documentHighlight`, `selectionRange`, `rename`, `signatureHelp`, `codeAction`, `ivy/setActiveTest`, `ivy/listTests`, `ivy/compileTest`, `ivy/recompileAll`, `ivy/activeDocumentChanged`, `ivy/compiledModel`.
- **Scope-aware code lenses and diagnostics**: Code lenses and diagnostics respect the active test scope with NCT classification counts.
- **MCP server mode**: `--mcp` flag starts a Model Context Protocol server exposing Ivy verification, compilation, and semantic tools.
- **Parallel workspace indexer**: Thread-pool-based parallel parsing for faster workspace indexing.
- **`textDocument/didClose` handler**: Clears stale diagnostics and cancels pending debounce/deep tasks on file close.
- **Per-file generation counter**: Discards stale T3 compilation results when source files change during background compilation.
- **`IvyServerProtocol`**: Typed protocol replacing `server: Any` in feature handler signatures.

### Changed

- **CodeLens commands**: Registered via `server.feature()` instead of `server.command()` to avoid `vscode-languageclient v9+` duplicate command conflicts.
- **Raw parser tuple handling**: `_convert_error_to_diagnostic` now formats raw parser tuples using `format_ivy_error()` and extracts line numbers from nested location tuples.
- **Deep diagnostics task tracking**: Tasks tracked in a dict and cancelled on file close or new save.
- **Document version**: `PublishDiagnosticsParams` now includes document version at all publish sites.
- **`did_change` handler**: Converted to async for pygls 2.x consistency.
- **Coverage hint diagnostics**: Use `DiagnosticTag.Unnecessary` and actual line length instead of magic `character=999`.
- Replaced deprecated `asyncio.get_event_loop()` with `get_running_loop()`.
- Replaced anonymous proxy types with named dataclasses.
- Eagerly create progress tokens outside `state_lock` to prevent nested locking.

### Fixed

- **Pipe-break stability**: Clean shutdown with pipe-break callback, background thread safety nets, and silent write cascade handling to prevent crashes on client disconnect.
- **Duplicate CodeLens command registration**: Removed `server.command()` registrations that caused VS Code startup crashes.
- **Thread safety**: Per-loop semaphore factory, atomic `add_action_if_absent`, `last_notify_time` under `_state_lock`, nested locking elimination in `to_status_dict`.
- **Concurrency**: `submitted_count` tracking for accurate partial-cancellation detection in bulk T3 compilation.
- **`_build_model` caching**: ImportError is cached to prevent repeated import attempts; nonlocal write race fixed.
- **Import/include handling**: Fixed `NameError: importer not defined` crash, parser state isolation (12 globals saved/restored), symbols attributed to original source file.

## [0.7.1] - 2026-02-26

### Added

- **`ivy/activeDocumentChanged` handler**: Auto-detects active test context when the user switches documents, keeping scoped diagnostics and code lenses in sync.
- **NCT classification tags in code lenses**: Scoped lens labels now show NCT classification counts via `get_scoped_nct_counts()`.
- **Diagnostic refresh on `ivy/setActiveTest`**: Diagnostics are automatically refreshed when the active test changes.

### Changed

- Added debug logging to the diagnostic refresh error handler.
- Cleaned up `get_scoped_nct_counts` code per code review findings.

## [0.7.0] - 2026-02-26

### Added

- **ScopedRequirementModel**: Replaces the flat `RequirementGraph` with per-test scoped queries, enabling test-specific code lenses and diagnostics.
- **TestScope and role detection**: `TestScope` dataclass with automatic role inference from export/import info.
- **Export/Import extraction**: Full-mode AST walking and light-mode regex fallback for `ExportDecl`/`ImportDecl` extraction.
- **ExportImportInfo data structure**: Typed representation of export/import relationships.
- **NCT classification**: Enums and functions for Network-Centric Compositional Testing classification of requirements.
- **New LSP commands**: `ivy/setActiveTest`, `ivy/listTests`, `ivy/compileTest` for test-scoped workflows.
- **Scope-aware diagnostics**: Unmonitored action detection now respects active test scope.
- **Scope-aware code lenses**: Code lenses use scoped queries when an active test is set.
- **ExportDecl/ImportDecl symbols**: Extracted as `Event` symbols in the document symbol provider.
- **Scope recomputation on reindex**: Test scopes are invalidated and recomputed when files are re-indexed.

## [0.5.4] - 2026-02-25

### Fixed

- **Progress token**: Use `server.work_done_progress` instead of `server.progress` for pygls 2.0.1 compatibility. Progress reporting now works instead of silently degrading.
- **Include resolution for tools**: `ivy/verify`, `ivy/compile`, and `ivy/showModel` now resolve filepaths through the staging directory, enabling cross-directory include resolution for Ivy CLI tools.

### Added

- `IncludeResolver.get_staged_path()`: Public API for staging directory path lookup.

## [0.5.2] - 2026-02-25

### Added

- **MCP server mode**: `--mcp` flag starts a Model Context Protocol server exposing Ivy verify/compile/show tools. Optional `mcp` extra dependency.

### Changed

- Updated README with configuration section documenting `IVY_LSP_INCLUDE_PATHS` and `IVY_LSP_EXCLUDE_PATHS` environment variables.
- Updated internal README with IncludeResolver architecture, workspace filtering design, and four-step include resolution documentation.
- Updated CHANGELOG with retroactive v0.5.1 entry.

## [0.5.1] - 2026-02-25

### Added

- **Include/exclude path filtering**: `IVY_LSP_INCLUDE_PATHS` and `IVY_LSP_EXCLUDE_PATHS` environment variables control workspace indexing scope.
- **IncludeResolver**: New `indexer/include_resolver.py` with 4-step include resolution (local → staging → workspace → stdlib), two-layer directory filtering (hardcoded + user-configurable), and flat staging directory with deterministic collision handling.
- **Staging directory**: Flat symlink layout mirroring `ivyc`'s `include/1.7/` model. First sorted path wins on filename collisions.

## [0.5.0] - 2026-02-25

### Added

- **LSP custom requests**: `ivy/verify`, `ivy/compile`, `ivy/showModel`, `ivy/capabilities` for triggering Ivy tools from VSCode.
- **Smart isolate detection**: Automatically detects the isolate under cursor using document symbols for scoped verification.
- **Progress reporting**: `$/progress` tokens for long-running operations with cancellation support.
- **Diagnostic publishing**: `ivy/verify` parses `ivy_check` output and publishes results to the Problems panel.
- Extracted reusable `parse_ivy_check_output()` from `run_deep_diagnostics` for shared use.

## [0.4.0] - 2026-02-25

### Added

- **Requirements analysis engine**: New `analysis/` module with graph-based dependency tracking for `require`, `ensure`, `assume`, and `assert` statements across Ivy files.
- **RequirementGraph**: Typed graph with 4 node types (RequirementNode, StateVarNode, ActionNode, PropertyNode) and 5 edge types (READS, WRITES, CONSTRAINS, DEPENDS_ON, PROPAGATED_FROM).
- **Full-mode requirement extractor**: Walks Ivy AST action bodies to extract requirements from `before`/`after` monitors and direct action bodies.
- **Light-mode requirement extractor**: Regex-based fallback when Z3/full parser is unavailable.
- **Formula analyzer**: Extracts state variable references from formula AST nodes and text.
- **Code lenses**: Inline annotations above monitors ("N require | M ensure | reads K state vars"), state variables ("read by N requirements across M files"), properties/axioms ("shares state with N requirements"), and include directives ("brings N requirements into scope").
- **Requirement diagnostics**: Include chain propagation (Info), unmonitored actions (Hint), and high-impact state variables (Info) reported as LSP diagnostics.
- 198 new unit tests covering all analysis modules, code lenses, and requirement diagnostics.

## [0.3.3] - 2026-02-25

### Fixed

- Fixed `NameError: name 'importer' is not defined` crash when parsing `.ivy` files containing `include` or `using` directives. The parser wrapper now sets `ip.importer` before calling `ip.parse()`, matching upstream `ivy_compiler` behavior.
- `ParserSession` now saves/restores `ip.importer` (12 globals total) to prevent state leakage between files.
- `ast_to_symbols` now filters out declarations originating from included files, ensuring symbols are attributed to their original source file for correct go-to-definition and workspace symbol lookup.

## [0.3.2] - 2026-02-25

### Fixed

- Registered `initialized` handler with pygls `@self.feature(lsp.INITIALIZED)` decorator. Previously defined as a plain method that pygls never called, so workspace indexing never ran and all LSP features (go-to-definition, references, hover, completion) returned nothing.

## [0.3.1] - 2026-02-25

### Fixed

- Fixed pygls API calls: `publish_diagnostics(uri, diags)` → `text_document_publish_diagnostics(PublishDiagnosticsParams(...))` (4 call sites in diagnostics.py).
- Fixed `show_message_log(...)` → `window_log_message(LogMessageParams(...))` in server.py.

### Changed

- CI now installs z3 via `pip install -e ".[dev,full]"`.

## [0.3.0] - 2026-02-25

### Added

- Light mode: z3 made optional with `FallbackOnlyParser` when z3 is unavailable.
- Keyword completion falls back to a frozen list when `ivy.ivy_lexer` is not importable.

## [0.2.1] - 2026-02-25

### Added

- Initial release with full LSP features: document symbols, workspace symbols, go-to-definition, find references, hover, completion, and diagnostics.
- Workspace indexer with include resolution.
- Dual parser: full `IvyParserWrapper` (z3) and `FallbackScanner` (lexer-only error recovery).

[0.11.0]: https://github.com/ElNiak/ivy-lsp/releases/tag/v0.11.0
[0.7.1]: https://github.com/ElNiak/ivy-lsp/releases/tag/v0.7.1
[0.7.0]: https://github.com/ElNiak/ivy-lsp/releases/tag/v0.7.0
[0.5.4]: https://github.com/ElNiak/ivy-lsp/releases/tag/v0.5.4
[0.5.2]: https://github.com/ElNiak/ivy-lsp/releases/tag/v0.5.2
[0.5.1]: https://github.com/ElNiak/ivy-lsp/releases/tag/v0.5.1
[0.5.0]: https://github.com/ElNiak/ivy-lsp/releases/tag/v0.5.0
[0.4.0]: https://github.com/ElNiak/ivy-lsp/releases/tag/v0.4.0
[0.3.3]: https://github.com/ElNiak/ivy-lsp/releases/tag/v0.3.3
[0.3.2]: https://github.com/ElNiak/ivy-lsp/releases/tag/v0.3.2
[0.3.1]: https://github.com/ElNiak/ivy-lsp/releases/tag/v0.3.1
[0.3.0]: https://github.com/ElNiak/ivy-lsp/releases/tag/v0.3.0
[0.2.1]: https://github.com/ElNiak/ivy-lsp/releases/tag/v0.2.1
