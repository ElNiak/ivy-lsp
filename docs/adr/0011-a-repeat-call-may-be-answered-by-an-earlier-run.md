# ADR-0011 — A repeat call may be answered by an earlier run

**Status:** accepted 2026-11-09

**Context.** A tool call ran its body every time it was made, whatever caches the body itself
kept. A delegated call whose reply was lost in flight, because the delegation deadline ended
the wait or the reply was lost on the way while the engine lives, is answered INCOMPLETE
`still_computing` with the message that the call may still complete on the engine, and the
delegating process never runs it again itself, since the host may still be running it. Nothing
handed the caller that run's result: a retry ran the call's body again. Each process now keeps one
table of the calls and jobs it runs, a progress record per call keyed by the call's id, and keeps a
finished record for `progress_retention` seconds, 900 by default; a call's record has room for its
result.

**Terms.**

- *The same call*: two calls of one tool whose arguments, with the tool's own defaults filled in
  and `timeout` left out, are equal as JSON with sorted keys. `ivy_verify`'s calls are the same
  call when they have its result cache's key: the file, the isolate, the action, the seed and
  `fan_out`. A call made with positional arguments is never the same call as another.
- *Kept result*: a copy of a run's result, taken before the call's own shaping, held in the run's
  progress record with a stamp of what it is dated by, until the record is dropped.

**Decision.** A call of one of 14 read-only tools may be answered from an earlier or a concurrent
run of the same call, in the process that runs the work. The 14 are `ivy_analysis`,
`ivy_assumptions`, `ivy_coverage`, `ivy_diagnostics`, `ivy_extract_requirements`, `ivy_manifest`,
`ivy_model_info`, `ivy_patterns`, `ivy_propagation`, `ivy_quality`, `ivy_rfc`, `ivy_search`,
`ivy_visualize` and `ivy_verify`, each marked `recovers` in the tool metadata. The other seven are
never answered so: `ivy_compile`, `ivy_index`, `ivy_iut_test`, `ivy_readback`, `ivy_status`,
`ivy_workflow_state` and `ivy_workspace`. One mode of a covered tool is never answered so either,
`ivy_diagnostics(mode="dashboard")`: a check by `ivy_verify` changes its answer and no file, and
files are what date a kept result (added 2026-12-29).

A covered call that a process runs itself, rather than delegates, looks, after the install gate and
before it waits for a concurrency slot:

- for the newest finished run of the same call that kept its result and whose inputs are unchanged.
  The call is answered with a copy of that result, marked `recovered_from` (the run's call id) and
  `completed_at` (when the run finished, ISO 8601 in UTC), which the reply header shows as
  "Recovered from" and "Completed at". The copy is shaped for this call as a run's result would be:
  `ivy_verify`'s `compact` and caps, the context, the reply cut. No body runs, so no ledger row,
  journal row or cache entry is written; the run wrote them. Those journal rows are the run's
  caller's: a recovered `ivy_verify` answer keeps the run's `journal_event_ids` and
  `journal_protocol_dir`, and its `verify_result not journalled:` warnings, only when this call's
  session and `protocol` equal the run's, and drops them otherwise. The session is a host's
  record's `caller_session`, or the process's own for a call it was not sent; a session either
  side cannot name owns nothing. The call's `call_end` row and the `extra` of its record name the run
  in `recovered_from`, which the poll's table shows as `recovered from <call id>`.
- else, for an unfinished run of the same call. The call waits for that run without holding a
  concurrency slot, its record `queued` with the detail `waiting on <call id>`, and then looks again.
  A call whose deadline passes while it waits, or whose wait leaves it no time to run in, ends
  INCOMPLETE `timeout`, its record's detail `timeout while waiting on <call id>`, its message
  saying that it waited on that run of the same call and never ran.
- else, it claims the run of its call and runs, in what is left of its deadline. Of two identical
  calls that arrive together, one runs and the other waits on it.

A run keeps its result when it finishes `done` with a result whose outcome the verify cache would
store: PASS, or one of the reasons `counterexample`, `check_failed`, `diagnostic_error`,
`empty_scope`, `no_obligations`, `trivial_obligations`, `unknown_action` and `model_unavailable`.
A call keeps one result: a newer run of the same call that keeps its own drops the older one. A
kept result is read back for `progress_retention` seconds after the run finished and goes with its
record, which a retention under 5 s holds, unread, for the closed-stream filter's 5 s tail. The
store has no size cap; each result kept logs the store's total bytes at DEBUG. A retention of 0
turns recovery off: no call is claimed, joined, kept or answered from a run.

A kept result answers only while what it is dated by is unchanged. For every covered tool but
`ivy_verify` that is the workspace stamp: the workspace root; the active selection's layers; every
`.ivy` file of the workspace, those that the active selection leaves out included, and every
requirement manifest (`*_requirements.yaml`), each by its path, modification time, size and
permissions; every folder searched for a manifest, by its path and its permissions alone, so that a
file written there voids nothing and a folder closed or opened since does; the context's build
generations; and, on a Language Server's sidecar, its current deep-index run (its number, whether it
is open, how many files it has read, and how many files have been fully parsed, by the run or on
demand). Any change to any of them voids every kept result it dates; the check is coarse by choice.
The folders that the engine writes in, `.panther-ivy` and `.ivy-index` with those in them, date
nothing while they can be listed: a call that keeps its whole output, or the model build that it
starts, makes them.
The manifests are found with the
engine's own manifest walk (`find_manifests`), outside the folders the project excludes and those
that both `.ivy` walks skip by name, such as `build`, when the `.ivy` list or the excluded folders
differ from the ones they were last found for, or when a folder searched then has another
modification time, and checked by stat at every stamp. Over `protocol-testing`'s
675 `.ivy` files and 4 manifests, a stamp took a median of 3.15 ms in 30 runs,
and 31.1 ms in the one run that found the manifests again. Its 536 folders, dated since, add about
2 ms to each stamp. The build generations are, in the MCP
process, the semantic model's and the requirement graph's builders' generations and whether each
holds a value; on a sidecar, the mutation counters of the Language Server's own model and graph,
which move as it analyses an edit, saved or not.

The stamp is taken when a run starts and again when it finishes. A run during which the root, the
layers, a file or manifest, a build generation or the deep-index run moved keeps nothing: it may
have read what was replaced. Whether a builder holds a value is left out of that comparison, since a
cold run's own first build fills it. A context that cannot tell its build generations keeps nothing,
because no evidence is never evidence that nothing changed; a sidecar cannot tell them while the
Language Server's model or graph is not held yet, or keeps no mutation counter.

Three tools are dated by more, or by something else:

- `ivy_coverage` is dated by the workspace stamp and by the number of coverage baselines stored so
  far in the process, which its body notes: a `stats` run after it stores its baseline, the `diff`,
  `matrix` and `gaps` modes as they read. A kept coverage answer stands only while that number is
  unchanged, so a `stats` run that replaces a baseline voids an earlier `diff`, and a coverage run
  keeps nothing when another `stats` run stored a baseline between its note and its finish. A
  coverage run that notes no number keeps nothing. It is dated by the version of each loaded index's
  stored read-backs too, so a read-back or an answer stored since voids it.
- `ivy_rfc` is dated by the workspace stamp and by the version of the stored read-backs that a section
  reply reads, taken before they are read.
- `ivy_verify` is dated by its own cache's closure check instead of the workspace stamp, on the
  closure the verify cache recorded: the checked file by the SHA-256 of its bytes (by its
  modification time when either side has no hash), each file it includes by its modification time,
  and never when the closure walk could not name every file. The closure must still hold when the
  run finishes, and when a repeat looks.

A reply lost in flight carries `recoverable`, true for a covered call while `progress_retention` is
above 0, and shown as "Recoverable" in the reply header. When it is true, the message's final
period gives way to the clause " — retrying the same call within 900 s returns its result if it
does, while the engine keeps running and no Ivy file changes.", where 900 is the configured
`progress_retention`; when it is false, as at a retention of 0, no clause is added.
A lost reply of `ivy_iut_test`, whose flag is always false, also names where its experiment writes,
whether or not the host has ended.

A call whose host is known to have ended is the exception. It is answered INCOMPLETE `aborted` and
carries no `recoverable`, with the message "The Ivy engine ended 11 s into ivy_verify, so this call has
no result; the same call again runs it from the start.", because an Ivy run ends with its server:
nothing is still computing, and no run is left to come back to. The host is known to have ended when
the connection ended before the reply and nothing serves its port any more. The port is not asked when
the delegation deadline ended the wait, and one that does not refuse, another program's included, reads
as a living host: both lost replies stay INCOMPLETE `still_computing` with `recoverable`. `ivy_iut_test`
keeps the answer of a lost reply even then, `still_computing` with `recoverable` false: the experiment
it started may go on without the server, to clean up after an orderly end or by itself after a crash,
and `aborted` says of this tool that the run did not test the
implementation, which nobody knows yet. Its message says to look for the experiment before making the
same call again.

A recovered answer names the run it came from and when that run finished. It never says that the
caller's reply was lost: the run it came from may have been another caller's.

**Alternatives not taken.**

- *Every tool.* A compile, an index build, an implementation test or a write would be answered
  without doing what it was called to do.
- *No freshness check,* answering any repeat inside the window. An answer would outlive the edit
  that made it wrong.
- *`ivy_status` among the covered tools.* A poll would read the table as an earlier poll found it,
  when what it is for is the table now.
- *A `recovered: true` flag.* `ivy_coverage(mode="diff")` already returns its own `recovered`, the
  list of requirements that became covered; a flag of that name would collide with it, and taking
  `ivy_coverage` out of the covered set to avoid the clash would leave out a slow tool.
  `recovered_from` and `completed_at` also say which run answered and how old its answer is.
- *Never keeping a call that read the network.* `ivy_manifest` in `staleness` mode with the RFC
  service online, or in `refresh` mode, and `ivy_rfc` read RFC text from the network or its cache.
  They follow the rule every covered tool follows.

**Consequences.** A repeat of a covered call with its inputs unchanged costs a lookup and a copy
for 900 s after the run, and a retry after a lost reply is answered by the host's run once it
finishes, when that run keeps its result. When a delegating process's own deadline for a call it
sent passes, the host's run is not cancelled: it runs on and, when it keeps its result, a retry
inside the window is answered from it, while the host's own reply fails on the closed stream
(observed with an in-process host, not run on a Language Server). That is why the lost-in-flight
clause holds as written. A cancel by the call's own caller is different: it is forwarded to the
host, which cancels the call.

The clause's "while the engine keeps running and no Ivy file changes" leaves out three cases on a
Language Server's sidecar. Recovery is off there, in practice, for the whole of an open deep-index
run: the run's counts of files read and attempted move as it reads, so a run during it keeps nothing
and a result kept before it no longer matches. It is off too while the bulk analysis that follows
the deep index runs, since that pass writes the Language Server's model file by file. And a run
during which an editor action moved the model or the graph keeps nothing, an unsaved edit included;
a hover, go-to-definition or outline that fully parses a file the deep index had not voids every
kept result too.

A kept `ivy_rfc` section answer is dated by the MCP process's stamp and by the version of the stored
read-backs it read, so the model half its run read on the Language Server is not voided by an unsaved
edit there; a saved one voids it, and so does a read-back stored since.

A repeat of `ivy_manifest` in `staleness` mode with the RFC service online, or in `refresh` mode,
or of `ivy_rfc`, inside the window is answered from the earlier fetch, so an RFC changed upstream
in between is not seen until the window passes or something the answer is dated by changes. A
repeat `ivy_verify` with `use_cache=False` is answered from the earlier check: `use_cache`,
`compact`, `timeout`, `protocol` and the output caps are not part of its key; one that names another
`protocol`, or comes from another session, carries none of the earlier run's journal rows or their
warnings, and writes none of its own. Any `stats` run that
stores a baseline voids every kept coverage answer, of every scope. A requirement manifest added,
with or without an `.ivy` file, is seen at the next call, because its folder's modification time moved.
On a file system that keeps folder times in whole seconds, one that comes after a search and in the
same second as the folder's last change before it is not seen until the folder changes again. A file
a run reads through an include that the stamp's list does not hold dates nothing, so an edit to it
voids no kept answer: Ivy's standard library, which the resolver reaches outside the workspace root.
Each process keeps its kept results in memory, up to one per call; a delegated call is answered from
the host's table, and a call not sent from the delegating process's own.
