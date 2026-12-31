# Changelog

All notable changes to ivy-lsp will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.13.0] - 2026-12-29 — Phase 1.5 MCP Diagnostic IR Migration

Closes the three-entry ALLOWLIST that Phase 1 deferred. The MCP-side
`ivy_diagnostics` tool now constructs `IvyDiagnostic` IR for every
diagnostic emission and converts at the boundary via `.to_mcp_dict()`,
matching the LSP path. The audit fence in
`tests/test_no_raw_dict_diagnostics.py` is now unconditional: no producer
module under `ivy_lsp/core/`, `ivy_lsp/lsp/diagnostics/`, or
`ivy_lsp/mcp/tools/` may emit diagnostic-shaped raw dicts.

### Changed
- The descriptions of `ivy_status`, `ivy_analysis`, `ivy_index`,
  `ivy_diagnostics`, `ivy_quality`, `ivy_compile`, `ivy_visualize` and
  `ivy_workspace` have one layout: what the tool does, its use cases, when to
  choose each mode or action, how to read the reply, and the tool for a
  neighbouring question. Every option has its values, default and mode in its
  own text. Wrong or incomplete statements are corrected, among them:
  `ivy_status` reports no uptime or memory; the scope of `ivy_workspace` does
  not narrow what the session's own server reads; `protocol` narrows only the
  uncovered actions in `ivy_quality`'s suggestions; `included_by` in
  `ivy_analysis` holds direct includers alone; any `ivy_index` stop can end
  another session's build in a shared Language Server, and a full build of
  hundreds of files can take over 10 minutes.
- Internal: every module takes its logger from `get_logger`, but for the entry
  point, the configuration and the logging package itself. The package and
  its tests pass flake8, and flake8 is a step of the commit check. No test
  file puts the repository's root on `sys.path` before its imports.
- A read-back counts only while its assertion stands. `ivy_readback(mode="report")`, `ivy_coverage(mode="stats")` and
  `ivy_rfc(mode="section")` hold each stored read-back against the sources by keyword, predicate, the event it watches
  (such as `before send`) and the if/else/while tests around it, token by token. One that no tagged assertion has any
  more is listed under `stale` and counts nowhere. A read-back made for a predicate that was edited since counted as
  before. One that an earlier engine stored is stale: have it made again.
- The input that `ivy_readback(mode="prepare")` gives for the auditor opens with the event that the predicate watches.
  A longer handler's first line lies outside the excerpt, so the auditor could not tell which event it was.
- The MCP server always answers `ivy_readback` itself, so a read-back can be recorded, answered and reported in a
  session with a running Language Server, which refused all three. `ivy_coverage(mode="stats")` finds the stored
  read-backs by the workspace's layout on a server that holds no loaded copy of the stored indexes. The refusal `No
  stored-index load was started ...` names the restart that helps.
- `ivy_readback(mode="prepare")` refuses a predicate that does not stand on the line given, that has no RFC tag, or
  that stands there twice at different events or under different tests. `mode="record"` takes the `witness_hash` that
  `prepare` gave, in place of `relative_path`, `line`, `formula_text` and `kind`, and refuses one that no tagged
  assertion has now. The `kind` `invariant` is taken too. The reason `no_req_ids` of an unpaired read-back is gone: a
  read-back is paired by the tags of its assertion.
- `ivy_coverage(mode="stats")` and `ivy_readback(mode="report")` divide the covered requirements into `confirmed`,
  `disputed` and `unconfirmed`, by what the user said of their read-backs. The three replace `judged` and `unjudged`,
  which counted renderings that nobody had compared. The text of `stats` states them.
- `ivy_visualize(mode="layers")` and the editor's layered overview (`ivy/layeredOverview`) list only the state
  variables of the protocol or the test asked for, or of the active test. They listed those of the whole workspace
  beside that scope's actions. The summary without a protocol, and the editor's table (`ivy/modelSummaryTable`),
  count the requirements of the lists on disk, read at each call, as they do for one protocol and as `ivy_coverage`
  counts them.
- One mistake in the root's `.ivyworkspace` no longer stops a server. The folder stays the workspace root, without
  that file's layers, groups and include paths, and one warning names the file and the mistake. The MCP server ended
  with exit code 1, and the Language Server had no symbols. A file that is no JSON object, and a
  `workspace_root_offset` that leads to no folder, count as mistakes too. A server takes its layers and groups from
  the file when it starts, so restart it after a repair; an index build reads the file anew.
- An index build of a protocol that can lose layers through a faulty or skipped `.ivyworkspace` writes nothing and
  names the file and the reason. The protocol is `failed` and keeps its stored index. Without those layers its files
  would have lacked what they include. This holds for the root's file and for the protocol's own, also of version 1 or
  2. For a protocol without a sound file of its own it also holds for another `.ivyworkspace` of the workspace that is
  faulty, is of version 1 or 2, gives another root, or gives a layer id that an earlier protocol's file gives to
  another layer. The protocol is built all the same when the layers in use find everything that the skipped file
  names, or when that file names no layer. A folder that it names and that is not there does not count. A file whose
  layers cannot be read always counts; in a workspace without a file in or above its root that is each such file up to
  six levels below it. The text then says that the layers may be read from it.
- A `version` of `true` in an `.ivyworkspace` is a mistake; it was read as version 1.
- An `.ivyworkspace` that is a link to nothing, or a folder, counts as a faulty file. It was passed over without a
  word.
- A server that starts in a protocol's folder whose own `.ivyworkspace` is faulty takes the folder that holds
  `protocol-testing/` as its workspace, by that folder's own file or by its other protocols.
- A call that names a parameter its tool does not have is refused, on every tool: ERROR `invalid_argument`, and
  nothing runs. The answer names the parameter, the declared one nearest to it, if any is near, and all declared ones.
  Such a parameter was dropped without a word, so a call of `ivy_index` with a mistyped parameter built an index.
- A call that one of our servers passes on to another with a different engine still runs without the parameters that
  the other engine lacks. The reply warns of them, and the log of the server that ran the call names them. A call of
  `ivy_index` is refused then too, because without such a parameter it could start a build that nobody asked for.
- `ivy_index` takes `action`: `"build"` (the default), `"status"` or `"stop"`. `action="status"` replaces
  `status=true`, which is refused with a message that names the new spelling. `fast` and `force` belong to a build and
  are refused with another action.
- An index build that outlives its call goes on, as the job `index:<protocol>` or `index:all`. The call answers
  INCOMPLETE `still_computing` shortly before its time is up, and `ivy_status(mode="progress")` shows how far the job
  is. A second call for a protocol that is being built joins that build, and a cancel of the call that started the
  build ends it. A call for all protocols joins a running build of all, unless a protocol of that build was stopped:
  it then starts a new one. A build ends with its server. An MCP process whose client leaves first finishes the
  index that it is writing. A Language Server ends at once, and so does an MCP process that ends by a
  signal or by the loss of its parent.
- An MCP process that builds all protocols loads each new index as soon as it is written. It did so after the last
  protocol only. The tools of a Language Server read no stored index, so its build loads none.
- A closed terminal (SIGHUP) ends the engine in order, with exit code 129: it removes its PID and port files and asks
  a running experiment to stop. It ended the engine at once before. A server started under `nohup` still ignores the
  signal.
- An answer of `ivy_coverage` that finds no requirement names each excluded folder that may hold a requirements
  manifest: an excluded protocol folder always, and any other when it holds a manifest or cannot be read. The answer
  is then not called a fact about the protocol or the workspace. The quality gate and `ivy_patterns` name such folders
  too.
- An empty requirements manifest, or one whose `requirements` field is no mapping, counts as not read. `ivy_coverage`,
  `ivy_readback(mode="report")`, `ivy_visualize(mode="summary")` and `ivy_rfc(mode="section")` name it, and
  `ivy_coverage` stores no baseline from the smaller total. `ivy_manifest(mode="staleness")` reads it as `unreadable`,
  and `refresh` leaves it out. A manifest without a `requirements` field lists none, as before.
- An entry of a requirements manifest that is no mapping is left out and named in a warning, the first five by their
  id. The other entries of the manifest count. An id that spans lines is written on one line there.
- A protocol folder with two names in the workspace, its own and a link, has one stored index: under its own name or,
  when only links lead to it, under the first link's in the order of names. The status of the second name says which
  protocol counts, a build of the second name is refused, and one warning in the log names it. Builds of all protocols
  no longer rebuild such a folder each time.
- A file counts for one protocol, whichever name it was found by. A link into a folder inside another protocol stays a
  protocol of its own, but its files count for the protocol whose folder holds them. With a link `p` to
  `apt/protocols/p`, the quality gate, `ivy_patterns` and `ivy_propagation` find no file for `p` and must be asked for
  `apt`; `ivy_coverage` still reads the folder of `p`.
- The log gives the reason when a stored index is out of date, with the calls that build it again.
- `ivy_iut_test`: when the engine ends in order (the end of a Language Server's input, the client's `shutdown` or
  `exit`, SIGTERM, SIGINT, SIGHUP (the terminal was closed), the loss of its parent), it asks `panther run` to stop
  and no longer kills it, so PANTHER removes its containers and its network by itself (not on Windows, where such a
  request ends it at once). After a `kill -9`, or another end that leaves the engine no time to act, nothing asks the
  experiment to stop and it goes on by itself, as before.
- The message about a lost reply of `ivy_iut_test` names the folder the experiment writes to: `outputs/ivy-iut-<id>`
  below the PANTHER root or, with `config_path`, a new folder below that configuration's `paths.output_dir`.
- The excluded folders of a stored index are compared by what they cover. A folder below another excluded one can come
  or go without making the index `stale_major`, and `reason` names only a folder that the other list does not cover. A
  protocol whose folder is a link goes by its place in `protocol-testing/`, not by where the link leads; the files of
  other protocols that it includes go by both.
- A folder that the root's `.ivyworkspace` or any protocol's excludes is left out by every reader and by every
  protocol's index build. A marker above the root that gives it by `workspace_root_offset` is the root's as well. A
  list handed to the detection replaces the markers' for the live readers; an index build goes by the markers alone.
  One warning names a marker that gave the workspace from any other place, as no index build reads what it excludes.
- A faulty `.ivyworkspace`, or one that may not be opened, excludes nothing, is named in one warning, and leaves the
  other markers' exclusions standing. A faulty exclude list fails no build any more. In a detection that starts at the
  root of a `panther_ivy` checkout without a marker of its own, a protocol whose marker cannot be merged is skipped
  with a warning, also when no other protocol has a marker. When all of them are refused, or `protocol-testing/`
  cannot be listed, and no other marker is found below, that checkout stays the workspace: a git worktree is not
  answered with its main working tree, wherever in it the start folder is, also without a `panther_ivy.py`.
- A stored index is `stale_major` when a folder that can hold a file or a requirement list of it is excluded since its
  build, or no longer is: one in or above the protocol's folder, or the folder of a file that it includes.
  `ivy_index(action="status")` then gives `reason` and `rebuild_with`. The reason names a faulty marker when a folder
  is no longer excluded.
- `ivy_patterns` (analyze, validate, compare) and `ivy_propagation` read only the files that the other tools count.
  They also read folders that the project excludes and those that every search skips, such as `build`. A protocol with
  no such file is refused with `no_files_matched` and the reason; an empty protocol folder gave a success with no
  pattern. Files outside the workspace's layers are no longer read. In a Language Server the folders that the include
  resolver skips (`test`, `include`, `doc`, `examples`, `notebooks`, `patches`) are left out as well. The
  standalone server does not find a protocol whose folder is a link and that no layer names when the link leads out
  of the workspace or out of the include paths.
- In a Language Server with an active workspace, analyze, validate and `ivy_propagation` read that workspace's files
  only. `ivy_propagation` opens with a warning that counts the files of the asked scope it left unread.
  `ivy_patterns(mode="compare")` reads both its protocols whole.
- `ivy_index` refuses to build one protocol whose folder the project excludes or every search skips, and names the
  rule. It built an index for `protocol-testing/build`, and for an excluded protocol that has its own `.ivyworkspace`;
  a build of all protocols reads `empty` for a protocol that a marker excludes whole. The status of such a folder
  opens with a warning and no longer gives `rebuild_with`.
- `ivy_coverage(mode="gaps")` and the editor's `ivy/coverageGaps` list the model's own unguarded state variables first
  and the instance expansions after them (`expansion`), counted in `summary.unguardedExpansionCount`. The rendered
  table marks each expansion and gives its full name. A list that is cut loses the expansions first. The counts of
  `gaps` stay whole when the size limit cuts the list.
- `ivy_coverage` without a protocol counts what the manifests list at the call, not what the model held when it was
  built. It takes its requirements from the manifests alone. When they list none it answers VACUOUS `no_obligations`,
  or ERROR `environment_missing` when a folder could not be searched or a manifest could not be read, and stores no
  baseline. The semantic model and the requirement graph stood in before, with requirements of manifests that are
  gone. The warning "RFC annotations found but no requirement manifests loaded" is gone.
- `ivy_coverage(protocol=...)` on a protocol whose folder leads out of the workspace is refused with
  `invalid_argument`; the message names the folder and where it leads. It ended in `internal_error`.
  `ivy_rfc(mode="section")` says the same in its warning.
- A delegated call whose engine is known to have ended reads INCOMPLETE `aborted` and carries no `recoverable`, since
  no run is left to come back to; it read `still_computing` with `recoverable`. `ivy_iut_test` keeps its answer,
  because its experiment may go on.
- A protocol that has sources and no stored index the engine can load is no longer missing from the requirement graph
  without a word. The server reads the sources itself, as it does for an index that is out of date.
  `skipped_protocols` and the log name the protocol, and the log names the calls that build its index. The first
  `.ivy` file of a new protocol therefore turns off the stored start of the whole workspace until that protocol is
  indexed once. A second name (a link) of an indexed protocol's folder does not. A protocol whose `.ivyworkspace` is
  faulty is named in the same way, with a warning that says which marker to check.
- The status of a stored index that the engine refuses for its format or for the protocol it was built for says why
  (`refusal`) and names the calls that build it again (`rebuild_with`), in `ivy_index(action="status")` and in
  `ivy_lsp index --status`. It said `stale_major` with every file changed, and no reason. `rebuild_with` is left out
  when a build finds no file to index, for example because the project excludes the protocol.
- The folder that a session's files fall back to in the runtime directory is named `ivy-observability-<user id>`. The
  directory can be shared, and one user could not write in the folder that another had made there.
- A stored index names its files from the protocol's folder, not by the full path of the checkout that built it. A
  checkout that is moved or copied with its indexes now reads its own files; it read the paths of the old place. The
  Language Server and the MCP server put the current place back when they load an index. A protocol folder that is
  copied or renamed with its index must be indexed again: its index is refused, for its ids hold the old name. The
  manifest records the excluded folders that the build was given.
- In a stored index every symbol and type of a file carries the label `tier2`, so the first quick analysis of a file
  no longer removes them.
- A requirement is a statement as written. A module's is read once, in the module's file, on its own line and with the
  target `mm.go`, whether or not an `instance` uses the module. It was one row per `instance`, on that line. An
  instance's action (`bar.go`) no longer lists them; they are on `mm.go`. A loop's invariant no longer counts. The id
  is `file:line:n`, so two on one line are both kept. In the BGP model 326 rows under 235 ids become 229 rows.
- The hint that says how many requirements an `include` brings counts a module's own once, at the include of the
  module's file.
- A monitor on a module's own parameter (`before act` in `module m(act)`) is listed under `m.act`, for no declaration
  has that name.
- A file that Ivy's parser refuses gives its requirements the parser's ids and kinds, and its targets too, unless
  another file or an `instance` inside an object or a module declares them. An `around` is split at `...`, an action
  without a body claims no later block, and a statement without a `;` ends where its block closes.
- A stored requirement holds the `if`, `else` and `while` tests around it, and what they demand of `_generating`. No
  reader shows them yet.
- A file that Ivy's lexer refuses has rows for its `var` and `parameter` declarations.
- The id of an RFC tag row ends in `:tags`. It ended in `:0`, which a requirement on the same line now has.
- A quote character in native code no longer hides the rest of the file from the reader that uses patterns.
- A stored requirement says whether its statement asserts nothing (`trivial`: a `require`, `ensure` or `assert` whose
  stored text is `true`) and has a place for its predicate's normal form (`assertion_expr`), which no code fills yet.
  A stored RFC tag row has the same place, and `verdict` says that its own flag was read from the line's text. No
  answer changes.
- A stored requirement names its column `start_col`, as the graph's other nodes do. It was `col`, and a row that still
  says `col` is refused.
- A state variable is a name declared by `relation`, `function`, `individual`, `var` or `parameter` without a
  definition, and an action one declared by `action`, `import action` or `export action`, at any depth and by its
  whole dotted name, in every build of the requirement graph.
- An assignment is an edge from the action whose body, or whose monitor's body, holds it to the state variable it
  writes. The graph keeps the places and counts the assignments to anything else. The unguarded-write hint, the
  coverage gaps and an action's written variables read it. A stored index holds each file's assignments and the whole
  requirement graph; it held the requirements alone.
- The hints about unguarded writes and unused state variables know every state variable, whatever keyword declares it
  and at any depth, and no longer take an `alias` or an `instance` for one.
- The dependency graph and the state machine show what actions write; between two actions of a real model there was no
  edge.
- What an `instance` or `instantiate` statement copies from a module draws none of three hints: no requirement
  constrains the action, a write is unguarded, a state variable is unused. The action `init`, which a copied
  `after init` names, can still draw the first one there. A stored row, and an action or a state variable of the
  stored graph, says whether it is such a copy.
- With the changes to the requirement graph in this release, `noMonitor` goes from 44, 84 and 65 hints in minip, coap
  and bgp to 44, 81 and 62, `unguardedWrite` from 7, 18 and 19 to 8, 25 and 25, and `unusedStateVar` from 8, 20 and 8
  to 9, 19 and 8. These are counts for files that Ivy's parser has read. In a file that only its lexer or the pattern
  scan has read, an assignment to a state variable of an enclosing object counts too, so such files draw more
  `unguardedWrite` and fewer `unusedStateVar` hints than before. A state variable of an object or a module can still
  draw `unusedStateVar` there although its own body reads it.
- The stored index moves from format 30 to format 37, its requirement graph from format 2 to 8 and its semantic model
  from format 1 to 4. An older index is refused, so every index must be built again.
- A client of the Language Server's MCP port sees the workspace groups and the workspace that the Language Server
  holds: `ivy_workspace` answers `list` and `get` there, where it said that the workspace has no groups. `set` and
  `clear` are refused on that port with ERROR `invalid_argument`, because one client's choice would narrow the server
  for its editor and for every other client. A session chooses its workspace with `ivy_workspace` of its own MCP
  server.
- Where detection reads a protocol's own `.ivyworkspace` and that file declares no `workspace_groups`, the protocol is
  a workspace group: its folder's name, with that file's layers. The names of its subfolders stood for the layers
  before, so choosing the group put no file in scope. A root's `.ivyworkspace` with layers and no `workspace_groups`
  offers each protocol's folder in the same way, as the group of the layers that lie in it. Both servers can start in
  such a group. A protocol without layers is no group.
- The includes check of `ivy_quality(mode="gate")` takes the library modules from the include resolver. In a workspace
  whose `.ivyworkspace` sets `standard_library`, a module of that folder is no longer reported as unresolved, and a
  module that only the installed Ivy has now is.
- The health check that finds the Language Server reads no proxy variable. With a proxy set and no exemption for this
  machine it found no server, and every call ran in the session's own server.
- A cancel no longer overtakes the call that it cancels. The Language Server drops a cancel that it reads first, and
  the run went on to its end. The cancel is now sent once the server has begun its reply to the call, or once the call
  has failed. The caller waits no longer than before. When a server stands still for longer than
  `sidecar_handshake_timeout` (8 s) before it begins the reply, the cancel is not sent and the run goes on to its end.
- The unused code that kept one connection to the Language Server open is removed. Each call opens and closes its own,
  as before. No behaviour changes.
- A call handed to the Language Server opens its connection faster. Its HTTP client no longer loads the web's
  certificates, which a local address does not need: a short call took about 65 ms and takes about 40 ms on a busy
  machine. The client reads no proxy variable, follows no redirect and refuses an https address.
- The MCP tools read the resolver's excluded folders and name collisions through its public properties. Two names
  leave the list of private names that the tests may reach. No behaviour changes.
- A record file that may not be read is told with its remedy in the standing report and the dossier, as a closed
  record folder already was.
- A Python traceback in Ivy's output is read by its frames. A line printed between two frames, such as `OK` or
  `warning: ...`, no longer passes for its end when the end follows, and a traceback behind an indentation or another
  prefix is read too. An exception's line with an empty message gives no diagnostic. The summary of an error that
  names no file is its message alone; it started with `:0: `.
- A host that sends an RFC fetch on to a malformed address, to one with no host, or to a port that is no number from 1
  to 65535 reads ERROR `invalid_argument`. It could read `environment_missing`. The message names the refused address
  and says what is wrong with it.
- A null field in a result of the IETF Datatracker reads as an absent one. A null abstract, for example, ended the
  whole `ivy_rfc(mode="search")` with an error.
- The public-action probe keeps an error of Ivy's own on the isolate that raised it, whatever class it has, and also
  when an error of Python's came out of it. An `ivy.logic.SortError` in one isolate ended the probe, so a fan-out lost
  the list of every isolate. With `isolate=` or `action=`, the error of the asked-for isolate reads FAIL
  `diagnostic_error`, and an error of another isolate no longer matters.
- A pull of the workspace gives the errors that open documents report in a closed file, also in a file that no test
  includes. Only a client that takes pushed diagnostics was shown them. A list given at the real address of a file
  goes once the file is opened at a link's address.
- The reports of unsaved documents give the right version and path in a folder with `#` or `%` in its name. They named
  such a document as changed on disk.
- A pull of a closed file that is gone or not UTF-8 gives an empty list. A pull of the workspace gives only what open
  documents report in it. Both failed, and the workspace pull lost its whole answer.
- An open that finds nothing changed pushes what Ivy said of the text too, as a pull gives it.
- A new file that is not UTF-8 is shown at once to the documents that include it. When such a file replaces one the
  server has read, the reports of changed files name it. A document opened over it is recorded as unsaved, and the
  file's old requirement rows go when that document is closed.
- An open document with unsaved text gets its error list again when the index reads a changed file that it includes,
  or finds one gone. The list kept errors that were mended and lacked new ones until the document's next edit or save.
  The document is parsed once more for it, on a worker thread.
- The engine knows each file by its real path. In a workspace opened through a link, the documents that include a
  saved file were not published again. The editor still gets the addresses it uses for its diagnostics.
- A `.ivy` file that is itself a link, in a workspace without layers, is listed once, as the file it leads to; a
  workspace with layers did so already. A link and its file, both in the workspace, were two files of one name.
- Only its owner can open a Session folder (mode 0700), and the engine creates its files in it with mode 0600: events,
  the debug trace, the server log, full outputs and the stored selection. A log without a session, in `/tmp` or at the
  path you name, gets 0600 too, after a rotation as well. A folder or file that others could read is closed when the
  engine next opens it; a rotated copy from before keeps its mode. The folders above a Session folder keep theirs. If
  the file system refuses the mode, the write still happens and stderr says so once.
- The tests of `ivy_iut_test` run the tool with a stand-in for `panther`, and those of the judged requirements ask
  `ivy_coverage`. Twelve private names of the tools leave the list of names that the tests may reach. A `panther` on
  PATH is hidden from these tests, so none can start it. No behaviour changes.
- The tests of the session files and of the start-up sentinels ask through public functions. Four names leave the list
  of private names the tests may reach, and `ivy_lsp.infra.observability` no longer exports the private
  `_read_session_file`. No behaviour changes.
- The coverage outcome no longer handles the index freshness `absent`, which nothing ever returned. The formatters
  package no longer exports the private `_format_generic`. No behaviour changes.
- A record folder that cannot be listed is told with its remedy in the standing report, the dossier and
  `close_effort`, as in the other record acts. It was told in the system's own words.
- The line that ends a Python traceback is read whatever its class is named, such as `KeyboardInterrupt: ...`. Only
  names ending in Error, Exception, Warning or Exit were read. A summary with no diagnostic names the last exception.
  A run that ends on such an exception of Ivy's own package, such as `IvyUndefined: ...`, reads FAIL
  `diagnostic_error`; it read INCOMPLETE `aborted`.
- `ivy_propagation` in variants and impact mode says that an enum, an alias or a plain type is declared but has
  neither form that it reads. It said "not found". Serdes mode takes an isolate or a class that declares `type this`,
  and takes a dotted name by its last part as well as whole; it no longer takes an object for a type that an isolate
  inside it declares.
- `ivy_diagnostics` with no include resolver and no error lists the layers that did not run, in the outcome's detail
  and under `evidence.unevaluated`. Its evidence counts the layers that ran; it was empty. With no include resolver,
  the evidence never counts the structural layer as discharged; on an error of another layer it did.
- `ivy_rfc(mode="search")` that gets no usable answer from the IETF Datatracker reads ERROR `environment_missing`. It
  read ok with no result, as if no RFC matched. An answer that holds no list of objects is a failed search too.
- An RFC address whose port is no number from 1 to 65535 is refused as `invalid_argument`, before any fetch. A port
  out of range read `environment_missing`.
- A host can no longer redirect an RFC fetch or a search to an ftp address. A source that redirects to an address that
  is neither http nor https reads ERROR `invalid_argument`.
- The deep index uses the result of a file that takes longer than 60 seconds. It dropped the result, though it waited
  for that worker anyway, and the file kept the rows of the first scan. One WARNING still names the file.
- A process pool that breaks loses no file. The deep index of a Language Server and `ivy_index` read the files without
  a result one by one, and the log has a WARNING with their number. The deep index counted them as read, or ended
  early, and `ivy_index` left them out as errors or failed. When the system refuses a later worker, `ivy_index` reads
  every file itself and reports `sequential_fallback`, where the build failed. The refused pool drops its waiting
  files.
- A git worktree with no protocol of its own, whose main tree is a panther_ivy checkout with no root `.ivyworkspace`,
  now takes the merged layers of all its protocols. It took those of one.
- Where two protocols declare a layer in the same words, workspace detection merges it once. It skipped the later
  protocol, so a panther_ivy checkout with no root `.ivyworkspace` lost `quic_tests`: `apt` declares the layer `quic`
  too. A layer name that stands for other content still skips the later protocol, with a warning.
- An include that nothing answers is one error in the editor, `Unresolved include: nope`. The parser's own
  `module nope.ivy not found` stood on the same line beside it.
- `ivy/reindex` and `ivy/clearCache` publish the open documents again. An error that the files on disk had no more
  stayed until the next event of each document.
- After a new active test the pushed list keeps what Ivy said of the open text, as a pull does. The server pushed its
  own list only.
- In a folder with a space, `#` or `%` in its name, the diagnostics that the server sends by itself carry the address
  the editor has: after the save of an included file, after a new active test, and in a pull of the workspace.
- For a misspelt include the editor offers "Replace with 'order'" before the quick fix that removes the include.
- The editor and `ivy_diagnostics` take suggestions from one place, the include resolver: the active workspace's
  files, and the library folder that includes are read from. The editor named files of other workspaces, and the tool
  named modules of the installed Ivy. When the workspace sets its own library folder and that folder lacks a module,
  the tool can now suggest its neighbour, as the editor did: `include tcp_impl` reads "Did you mean 'udp_impl'?".
- "Did you mean" follows one rule for the workspace's files and Ivy's library. The same words in another order come
  first. Else it is the closest name, at most two edits away and fewer than half as many as the name has letters. The
  first file within two edits was named before, so `include bgp` beside `bx.ivy` read "Did you mean 'bx'?". It now
  reads `Unresolved include: bgp`. The name of a workspace file that the include cannot reach gets no library module
  as its suggestion.
- `ivy/verify` neither stores nor shows Ivy's errors when the document was saved with another text during the run,
  even if the edit was undone since: Ivy may have read that text. The reply still tells what Ivy found.
- After a save, and after an edit undone while Ivy runs, the pushed list keeps what Ivy said of the same text, as a
  pull does. The server pushed its own list only, so an editor that takes pushes lost Ivy's errors.
- A file that is not UTF-8 is named: an include that reaches it says so, with the line of the first bad byte. The
  error stood on the first line, without a name. Such a file no longer ends the index of the whole workspace: it is
  left out, with a WARNING, and it is left out of a re-index too. One that turns so after the scan is not parsed on
  demand, nor by a worker of the deep index.
- A fault in an included file is one error on its include line: `The included file low.ivy has an error on line 3.`
  Its related information points at each fault there and holds Ivy's words. The fault itself is pushed on the included
  file, at the one address the editor has for it. It goes when no open document reports it any more. A file open in
  the editor keeps its own list. The line held Ivy's words before, once for each fault, and the file showed nothing.
- `ivy_verify`, `ivy_compile`, `ivy_model_info` and `ivy_assumptions` refuse a file that is no `.ivy` file: ERROR
  `invalid_argument`, "notes.md is not an .ivy file". They ran Ivy on it.
- A fan-out whose public-action probe was ended by an error of Ivy's own reads FAIL `diagnostic_error` with that
  error, as a plain check does for an error of the load; it read ERROR `internal_error`. The warning says whether the
  probe could not load the file or stopped on an error. With `isolate=`, an error that ended the probe counts only
  when it came during the load: a later one may be another isolate's, and still reads `internal_error`.
- A delegated call notices that its Language Server's process has ended, and answers at once. It waited out the whole
  delegation deadline before, 930 s for `ivy_verify`. A Language Server that is slow, or stands still, is waited for
  as before. The new `ivy_lsp/mcp/reply_connection.py` makes the HTTP client that reports the lost reply, and the
  `mcp` extra now names `httpx`, which that module imports.
- With mcp 1.27 or later, a call whose reply did not come before the deadline is no longer cancelled on the Language
  Server; a repeat of the call finds its result. The session of such a call stays open there: until the server ends
  with mcp 1.26, for 30 idle minutes with mcp 1.30.
- The slots for Ivy's command-line runs (`max_concurrent_tools`) now follow a changed limit in every event loop.
  Before, a loop could keep its old number once another loop had asked, and a new loop could get the slots of a dead
  one. A loop's slots now go with the loop. As before, runs that hold or wait for a slot at the change finish under
  the old limit, so for that time more runs than the new limit can go on at once.
- One test, `tests/test_silent_handlers.py`, reads every Python file of `ivy_lsp/` and `scripts/` and lists by name
  each broad `except` that neither warns nor raises: two are exempt, fifteen await a repair. A new one fails, and so
  does an entry that is no longer true. In fourteen files a handler that only logs at DEBUG must be listed too. The 50
  copies of this check, in 47 test files, are gone. No behaviour changes.
- Started at the root of a panther_ivy checkout with no root `.ivyworkspace`, a server now takes the merged layers of
  its protocols, as it does from `docs/` below. It took one protocol only, and the order of the folders on the disk
  chose which. The search down for a marker now reads the folders by name, so two machines answer the same. A root
  file still comes first.
- A Language Server that may start no process pool, as in a sandbox, now reads the files of its deep index one by one.
  Before, with more than three test entry points, the run ended at once with none read: replies carried `**Deep index
  ended early**`, and the bulk compile and analysis did not start. The log has one WARNING with the reason. While the
  slower run lasts, a search and a reading of a test scope answer that they are still computing.
- The deep index's entry for a caller that runs it itself is gone; nothing called it. No behaviour changes.
- The search for requirement lists (`*_requirements.yaml`) leaves out the folders in `exclude_paths`, for every
  reader: models, graphs, stored indexes, coverage, the quality gate, patterns, `ivy_manifest`, `ivy_rfc`, read-backs
  and the summary. A stored index is out of date, and is not used until it is built again, when a folder that
  can hold its lists is excluded since its build, or no longer is.
- An include with a small typo is an error that names the close name, for a file of the project and for a module of
  Ivy's library: `include ordr` reads "Did you mean 'order'?", in the editor and in `ivy_diagnostics`. A library
  module had no suggestion. A project file was a warning, so `ivy_diagnostics` on a file with only that fault read
  PASS; it now reads FAIL `diagnostic_error`, because Ivy refuses the file. The editor shows the error once, in every
  mode, and offers the quick fix that removes the include for both.
- The tests of ten modules of `ivy_lsp/mcp/tools/` ask through the registered tools and the public formatting
  functions, with two new helpers, `tests/helpers/rfc_tool.py` and `tests/helpers/fresh_index.py`. Eighteen private
  names leave the list the tests may reach. Those of `iut_testing.py` and one of `traceability.py` stay listed. No
  behaviour changes.
- `ivy_lsp/core/environment.py` has a public `reset_ivy_install_record()`, for tests: it forgets the Ivy installation
  this process recorded. The tests use it, with `tests/helpers/ivy_install.py`, and none reaches the private variable
  any more. The server never calls it, and no behaviour changes.
- `ivy_diagnostics(mode="structural")` leaves out findings below `min_severity`, as full mode does; it kept them all.
  A `layers` list without `structural` is refused there as `invalid_argument`. Other layers that the list names are
  listed under the outcome's `evidence.unevaluated`.
- `ivy_workspace(action="set", group=...)` in a workspace that has no groups reads ERROR `environment_missing` and
  says where groups come from. It read `invalid_argument` with an empty list, though no other name would have helped.
- An RFC fetch that fails for a lack outside the server (no network, a server's error, a local file that may not be
  read) reads ERROR `environment_missing` in `ivy_rfc`, `ivy_extract_requirements` and `ivy_manifest(mode="refresh")`.
  It read `internal_error`. A source that the caller must replace reads ERROR `invalid_argument`: a malformed address,
  a folder, a file that is no text, or a document over the size limit.
- `ivy_workflow_state` records name a closed or broken folder and its remedy, where they gave a path below it: any act
  that reads a ticket, an effort or a determination, and `withdraw` over a tickets folder that cannot be listed.
- The warning about a citation that cannot be read names the closed folder or file and its remedy.
- `ivy_manifest` names the folder that may not be entered, or the manifest that may not be read, and its remedy, in
  the validate, staleness and refresh modes.
- The tests of the RFC search and of the deep index go through `DataTrackerClient.search` and `index_workspace()`.
  `tests/helpers/deep_index.py` indexes a workspace and waits until its deep index has ended. The two tests that
  compare the serial and the parallel deep index now check that a process pool was used. No behaviour changes.
- Twelve private helpers of `ivy_lsp/lsp/` are no longer reached by any test. The tests ask through the requests and
  functions a client uses: document symbols, completion, signature help, go-to-definition, hover, `ivy.showRfcDetails`
  and a server start on a stored index. No behaviour changes, and no product name became public.
- The two tests on lock order, of the file cache and of the server status, show the behaviour with a second thread. No
  test reaches a private `_lock` any more, and eleven entries leave the list of private names the tests may reach.
- The tests of the model builder's degradation records read the records that `build_semantic_model` returns, no longer
  a private function of `core/semantic/model_builder.py`. One test that said where a private pattern stands is gone.
- The tests of `ivy_lsp/infra/` read public results: the loaded configuration, the written file's mode, the session
  id, the slots of the tool semaphore, and a lazy build's status. Two private names, reached in files of other work,
  are left, and two more stay listed because another class uses the same attribute name. A new test refuses words
  close to a true or false spelling, such as `y` and `enable`. Another shows that a build without a queue takes its
  generation at its start.
- The tests of `ivy_lsp/__main__.py` run the real entry point in a child process, or end it through `end_cleanly`.
  None reaches a private name any more. Messages without `params` are now sent to a real server. The tests that called
  the signal handler and the cleanup in the test process are gone; the child and clean-end tests cover what they
  checked.
- The tests of the sidecar client answer `/health` at the standard library's opener, through
  `tests/helpers/sidecar_health.py`, and set the runtime folder by its setting. No test replaces a private name of the
  client any more.
- The tests of workspace detection call only `detect_ivy_workspace`. Their start folder has nine folders of its own
  above it, so a marker around the temporary folder is never read and three skips are gone. One test for each of the
  three upward walks pins that bound. Ten tests are gone: another test covers nine, and the public function cannot
  reach the tenth.
- `ivy_rfc` refuses a `number` that names no document: it is no RFC number, no draft's name, and no text of that name
  is in the local RFC folder or the cache. A name with capitals is found there on every system. A `number` never reads
  a file in the server's own folder; it could. An RFC address that names no host is refused too; it read ERROR
  `internal_error`.
- `ivy_diagnostics` refuses an unknown `min_severity`, and a `layers` list that is empty or names no such layer, in
  every mode. `min_severity` was never checked, and `layers` only in full mode.
- `ivy_propagation` in serdes mode refuses a `type_name` that has no serializer and is the name of no type. It
  read PASS with no correlation. A struct or variant type with no serializer still does.
- The heading of an `ivy_compile` reply is the outcome's status, such as `## Compilation: PASS`. It read SUCCESS or
  FAIL, so an ERROR and an INCOMPLETE run were headed FAIL.
- The outcome contract gains the ERROR reasons `invalid_argument` and `ivy_crashed`; neither is cached. The plugin's
  copy must be updated with it. `tests/test_bad_arguments_are_refused.py` calls every tool with a bad value of each
  argument, and fails when a new argument is in neither of its two tables.
- A bad value is refused before anything runs. New refusals: a `timeout` that is 0 or less or not a number, an empty
  `relative_path` where a file is needed, a blank `query` or `section`, an unknown `detail` or `change_type`, a
  negative `limit` or `offset`, a role or variant name that is no Ivy name, and `sections` that the document does not
  hold.
- An Ivy process that dies on a Python exception, with no word on the model, is ERROR `ivy_crashed` in `ivy_verify`,
  `ivy_compile`, `ivy_model_info` and a fan-out's probe. It read FAIL `diagnostic_error`, or ERROR `internal_error`.
  The detail is the last exception's line. An error that Ivy reports about the model stays FAIL `diagnostic_error`.
- `ivy_model_info` gives its own outcomes: a time limit is INCOMPLETE `timeout`, a model that Ivy rejects is FAIL
  `diagnostic_error` naming the file, and any other failed run is INCOMPLETE `aborted`. An isolate that Ivy does not
  find is ERROR `invalid_argument`, in `ivy_verify` and `ivy_compile` too, as is an unknown `target`.
- A refused argument is ERROR `invalid_argument`, and a path that does not exist is ERROR `file_not_found`; the detail
  names the argument or the path. Both were ERROR `internal_error`, which now stays for the server's own faults. A
  record act, a build state, an RFC fetch and an `ivy_iut_test` configuration tell the two apart by what went wrong.
- A `protocol` that names no folder under `protocol-testing/` is refused by every tool that reads its folder. Coverage
  read the whole model for it, `ivy_verify` ran and did not journal, and `ivy_workflow_state`'s reads reported nothing
  active. `ivy_manifest` keeps its answer: VACUOUS `empty_scope`, or an empty list in `mode="info"`.
- No file under `tests/` imports a test file any more. The helpers that test files shared are in modules of
  `tests/helpers/`, and `tests/test_shared_helper_discipline.py` refuses any import of a test file. The list of the
  ones that were left, `tests/_test_file_import_allowlist.py`, is gone. No test was removed but the list's own.
  The private copies in test files that were found equal to a shared helper are gone too.
- `tests/conftest.py` loads the shared fixtures from twelve modules of `tests/helpers/`, each under a name that no
  test file defines. No test file imports a fixture, and flake8 reports no F811 in `tests/`.
- The suite's fourteen known red tests are repaired. The correctness tests run after a test that used `asyncio.run`,
  and seven of them read a copy of the QUIC model: the structural ones ask for no error, no longer for no diagnostic,
  and every include of `quic_frame.ivy` must resolve. The version tests of the compile cache make their own standard
  library. The test of a real HTTP server runs without `SSLKEYLOGFILE`.
- `ivy_workflow_state(action="append_journal")` accepts `INCONCLUSIVE` as the verdict of an `iut_result` row: the run
  did not test the implementation. Before, the row was written with a warning.
- `ivy_diagnostics` takes the mode names of its unknown-mode refusal, and of the check before it, from the parameter's
  type. The text and the tool's schema stay the same.
- The text with which nine tools refuse an unknown mode or action takes its names from the parameter's type, and so
  does the check before it in the tools that have one. A mode added to the type reaches both. `ivy_manifest` now names
  its modes there. No other text and no tool schema changes. Two tests compare the refusals and the checks with the
  tools' input schemas, those of `ivy_diagnostics` too.
- A plugin folder that holds only a `.DS_Store` counts as absent in the tests, so `IVY_PLUGIN_ABSENT=1` skips there.
- The engine's test files, classes and functions are named after what they test: 24 files that carried a plan task or
  question number have new names, and so do sixteen test functions and classes. No test was removed.
  `tests/test_test_name_discipline.py` refuses a test name that carries a ticket, task, plan, phase or question
  number. `scripts/bump_version.py` and CI name the new files.
- Tests that need Ivy or Z3 fail when it is missing; they skipped before. A test that needs the protocol corpus or the
  panther-ivy-plugin checkout fails when it is missing, unless `IVY_CORPUS_ABSENT=1` or `IVY_PLUGIN_ABSENT=1` states
  that it is absent on purpose; the test then skips. A `protocol-testing/` folder with no `.ivy` file, such as the
  one the published `panther_ms_ivy` package installs, is no corpus. CI sets both variables, and a clone of this
  repository alone must too. `tests/test_skip_discipline.py` names every skip that is left and the fact it rests on,
  and expected failures are strict (`xfail_strict = true`).
- Tests that skipped when a compile timed out, a result was empty or Ivy's parser accepted bad input now fail.
- The payload list of a `gate_verdict` row also names `tally`, `disagreements`, `answer`, `answers`,
  `dispatch_event_id`, `supersedes`, `workflow` and `phase`, which its writers already write. No warning changes.
- No module under `ivy_lsp/mcp/` uses a private attribute of the language server any more, and the test that
  guards `ivy_lsp/lsp/` now covers it. `IvyServerProtocol` gains `incremental_stats` and
  `sidecar_compiler_manager`. Behaviour is unchanged.
- `ivy_visualize(mode="summary")` ends each action's row with its file and line. The file is relative to the
  workspace root, in the raw JSON too; one outside the root keeps its full path. The editor still gets full paths.
- A stop during the count of the already compiled test files ends the count at the next file. The run then writes no
  start line and sends no estimate; its closing line records it as cancelled.
- When the client sends `exit` without `shutdown`, or closes stdin, while `ivy/recompileAll` compiles, the compile
  ends after the step in hand. It could run to its end first. A recompile that fails is logged as "Recompilation
  failed"; one that cannot start because the server is ending is logged as a warning, and its reply still says success.
- `--allow-tier-downgrade` also permits a build under `force_tier` 2 or 3 to replace a fully parsed index.
- Under `force_tier` 2 or 3 a build reads every file again, even where the stored rows were made under the same
  setting. A build of all protocols still skips an index whose files are unchanged.
- A server that has the parser no longer reuses the stored requirement graph of an index built under `force_tier` 2
  or 3, now labelled `lexer` or `regex`; each of its processes builds its own.
- `IvyServerProtocol` gains `workspace_root`, the indexer's root, and the model summary reads its root from it alone.
  In the language server the root is the same as before.
- The log line that reports the `verify_result` events appended to a journal also names the verified file.
- Tests that need a package out of the module table use one helper, which puts the table back.
- The parser-session tests read the locks through their public holder functions and ParserSession.
- The include callback and the standard-library resolver are tested by parsing a file that includes a module.
- Two tests of a stored attribute are replaced by tests of what the include callback does.
- The build-lock tests ask the lock itself whether it is free, so a leak that names no holder fails and does not hang.
- Two deep-index tests skip, naming the refusal, where no process pool can start.
- The tests of the requirement and light-mode extractors call only their public functions.
- The regex fallback is tested on a source Ivy's lexer refuses, and where Ivy cannot be imported.
- Two tests of line lists the extractor never builds are gone.
- Two index test files no longer switch to the regex tier when Ivy's lexer is missing: that tier needs Ivy too.
- `get_logger` only returns the logger; it no longer reads the setting, and its `subsystem` argument is gone.
- An open or save that re-indexes a file drops the compile results of the file and of its direct includers only.
  An indirect includer keeps its record, which is served only while its include closure is unchanged.
- Unless the file is read unchanged, its direct includers leave the file cache until they are indexed again.
  Until then another file's event does not republish their open documents, and the isolate list passes them by.
- An includer pass that was overtaken or failed stays owed: the next open or save that re-indexes the file runs it,
  even when the file is unchanged. Before, an unchanged file only had its open includers published again.
- `ivy_verify`, `ivy_compile`, `ivy_model_info` and the public-action probe run through `IvyRunner`, as the editor's
  commands do. Their command lines and their replies to a run are unchanged.
- When Ivy does not import, at the call or when its own run starts, the three tools answer ERROR `environment_missing`
  with "Ivy cannot run here: ...". At the call it names every missing module; a refused run names only its own.
- A fan-out answers as the whole-file check does when Ivy is found missing before the probe, or by every part it
  started, and no result is cached or journalled. When some parts ran, their results stay, the outcome is INCOMPLETE
  unless a part read FAIL or ERROR, and the detail names the missing module. Not covered: Ivy going missing as the
  probe starts, which reads ERROR `internal_error`.
- `ivy_status` reads the same readiness; its keys and values are unchanged.
- The runs log as `ivy_lsp.core.ivy_run`. `core/verification.py` keeps only the staging policy.
- The start-up compile, the bulk analysis and the Tier 1 sweep run on the event loop's default executor, the threads
  the requests share. They ran on daemon threads. An error a job does not catch is logged with the job's name.
- When the client sends `exit` or closes stdin while such a job runs, the server no longer ends at once: it tells the
  job to stop and waits for the step in hand, such as one file's analysis or the compile's look at its cache for one
  file. A stop by signal is still immediate. A job started as the server ends may be dropped.
- `diagnostic_mode` (`IVY_LSP_DIAGNOSTIC_MODE`) now filters, by severity, what the language server pushes and what it
  answers to a pull. It was read by nothing. The default moves from `standard` to `strict`, which hides nothing;
  `standard` hides hints, and `basic` shows errors only. A diagnostic with no severity is kept.
  `ivy_diagnostics` is not filtered, so it can list a problem the editor does not show. Another name acts as `strict`,
  and the configuration's loader logs a warning naming it.
- No module under `ivy_lsp/lsp/` reads a private name of the server it is given as text, `getattr(server, "_x")`.
  `IvyServerProtocol` gains `workspace_context`, `parser_ready_event`, `code_lens_enabled`, `rfc_coverage_enabled`
  and `shutdown_event`. A test fails on such a name, on one the call does not write out and on one the server lacks.
  Not covered: the server's own classes, which read private names of their own as text.
  Behaviour is unchanged.
- Tool metadata marks `ivy_assumptions`, `ivy_manifest` and `ivy_iut_test` as `rendering: hook`.
- The error-envelope docstring and two test samples name "File not found", an error the engine still returns.
- No module under `ivy_lsp/lsp/` uses a private attribute as `server._x` any more, and a test fails if one does.
  `IvyServerProtocol` gains `client_supports_work_done_progress`, `make_progress_callback` and `last_active_uri`, and
  declares no private name. The MCP sidecar's context reads the server's public `indexer`, `semantic_model`,
  `initializing` and `analysis_pipeline`. Behaviour is unchanged.
- `ivy_iut_test` takes its verdict from PANTHER's grade, and a pass also needs the tester's `test_completed` line.
  A run that did not test the implementation reads `incomplete` (INCOMPLETE `aborted`) with PANTHER's cause. With no
  grade, a printed `assertion_failed(` is `fail`, other output is `incomplete`, and no output is `error`, naming the
  folder and the exit code. The experiment summary's status no longer decides anything.
  A run that never started is always `error`; one stopped at its time limit is `timeout` unless a grade or a printed
  violation decides.
- Requirement extraction (`ivy_extract_requirements`, `ivy_manifest(mode="refresh")`) reaches the RFC parsers through
  `RfcService`, no longer by calling the parser module itself. The service gains two static methods for a text the
  caller already holds, `parse_text` and `section_text`, which need no service instance. What the tools return, and
  what RFC offline mode refuses, is unchanged.
- The list of private engine names that tests still reach (`tests/_private_name_reach_allowlist.py`) says which of
  them are kept. Eleven of its subjects were redesigns that are not planned, while the file called every subject open
  work. Each now reads `kept: … is not planned`. The guard's message for an unheld reach follows. No entry is added or
  removed.
- The stored semantic model carries a format stamp of its own, `SEMANTIC_MODEL_FORMAT` (1), checked when it is
  unpickled, as the requirement graph's is. A model pickle whose stamp is missing or another number is renamed
  `<name>.corrupt-<timestamp>`, named `stale` in the loader's WARNING and read as no model, so it is rebuilt and never
  upgraded in place, and the rest of its protocol's index is kept. An index of another format is refused whole before
  either pickle is read, so the stamp meets only a model pickle that sits beside a manifest of this engine's format
  without having been written at it. Both guards raise one exception, `StalePickleFormat` (a `ValueError`), and the
  loader names a failure `stale` by that type, no longer by the graph's message: a plain `ValueError` with that
  message now reads `unloadable`. A model stored at 29 carries no stamp, so the stored index moves to format 30 and an
  index stored at 29 is rebuilt.
- Hover and go-to-definition at a method call (`idx := idx.next`, `call h.q.poke(y)`) read the files that declare
  the sort the call's walk has reached when no row holds the next name. A lexer scan gives an instance its own row
  and none of its module's members, and a struct's fields no row, so on a server that started from a scan the walk
  knew the sort and both requests answered by the bare word, often a namesake of another sort, with nothing to say
  so. Where the walk knows the sort and no member row holds the next name, a field of the chain or the call's
  member, a file that declares the sort is parsed on demand, the request waiting for it, and the walk is taken
  again. A sort several files of the file scope declare (an object one file declares and others continue, an
  instance two files make) has them asked for in the order their rows rank, each once in a request, until a member
  row holds the name. A sort with no row of its own (`tdata.t`) is read through the nearest enclosing name that has
  one. When no row of any kind in the file scope holds the name even then (a file that does not parse, a module its
  file reaches only through an includer, a member that does not exist, a member only a variant declares), the
  sort's own row answers, and hover adds `*Member `m` of this sort: no declaration of it was found*`. That parse is
  for the walk alone (`parse_for_navigation`): its rows are kept apart from the index, which goes on holding the
  file's rows as it had them, so the requirement graph, the coverage hints, the workspace search and a lookup by a
  word read what they read before, and Ivy's label counter is put back, so the index's own later parses number
  their monitors as they would have. The rows give way when the index itself parses the file (opened, saved, the
  workspace indexed again). The walk reads each row's own name whole, as the stored build does: Ivy's parser gives
  a file that continues another file's object (`object packet = { ... object quic_packet = {…} }`) a top-level row
  named `packet.quic_packet`, which the indexer's lookup of a qualified name does not reach, and the walk reads a
  member under such a row as a row of its qualified name. So these requests answer that member alone where they
  listed every row of the bare word, on a server that has parsed every file too. A row that holds the name while
  declaring no member, a step that is declared and is no field, a member of a sort Ivy instantiates from the
  library and a receiver of unknown sort answer as before. Two requests for one file at once give one parse (a lock
  per file); each parse for the walk is logged with its duration
  (`On-demand deep parse: byte_stream.ivy (0.39 s, rows kept for navigation)`) and a failed one too
  (`On-demand deep parse failed: … (… s, for navigation)`); a parse the parser's lock refused leaves the file to
  the next request. `method_call_at` is removed from `reference_extraction`: navigation reads
  `method_call_written_at`, which gives the same reference with the text its name is written as. In the corpus
  (14,470 method-call sites in 645 files), on a server that started from a scan with the cursor's file parsed, the
  two requests change at 4,637 sites: 4,076 reach the declaration a fully parsed server gives, 479 list the member
  in the best-ranked file that declares the sort where a fully parsed server lists every declaring file's, 18 name
  the sort's member where a fully parsed server finds a row of the call's exact name and answers by the word, 64
  are the sort's own row, marked. With every file parsed they change at 1,103 sites: 1,037 answer the member alone,
  66 are marked. Nothing stored changes: on six protocols no stored row, `CALLS` edge or file differs, so the
  format stays 29.
- Two bracketed forms in an action's body are read as Ivy's parser reads them, on the stored build and in
  navigation. A `var` local whose initialiser is wrapped whole in brackets, in any number of pairs (`var q := (p);`,
  `var d := ((sr.g));`), is typed as the initialiser without them types it, so a method call through it
  (`call q.poke`) reaches its sort's member. A name whose first part stands in brackets of its own is one name with
  the name after its dot: `(s).next(c)` is the call `s.next(c)` wherever it is written inline (a right side, a
  call's argument, a condition, an initialiser), so the stored build has its edge, a local initialised by it is
  typed, and hover and go-to-definition answer at each of its parts as they do in the name written without
  brackets, also when the brackets close on the next line; a name so joined is joined again when it stands in
  brackets of its own (`((p).q).next(c)`). Brackets right after a symbol, its subscripts with it, are its argument
  list and are never joined (`other(s).next(c)`, which Ivy compiles on the function's result), nor is a bracket
  holding an application (`(other(s)).next(c)`). The live build reads the names of a chained call's line through
  the same reader and takes as the chain's first call only a name an argument list follows, which corrects
  `(p.q).next(c)`: it was read as the field `p.q` alone, with no edge. A bracketed name reads as the same name
  without brackets, with that name's limits: `(s.m).n(c)`, `m` an action taking only its receiver, gave an edge to
  `m` and gives none now, as `s.m.n(c)` gives none, a middle part of a dotted name being walked as a field. Still
  differing between the builds: a name with a blank beside one of its dots is read on the live build only
  (`s .next(c)`, `(s) .next(c)`; after `s. next(c)` the stored build reads `next` as a name of its own), and a
  chain after a bracket closed on the next line is read on the stored build only. On a file Ivy does not parse,
  which both builds read at the lexer tier, a bracketed name is read wherever it is written, also in two forms Ivy
  itself refuses: `call (s).m`, and a member after a named binder's argument list (`($f X. e)(s).m`). Neither the
  corpus nor Ivy's library writes either bracketed form, so no stored index changes and the format stays 29.
- A `while some` binder is bound in the loop's body on the stored build and in navigation, as Ivy's parser binds it
  and as the live build already read it. In `while some x:S. c(x) { … }` the name `x` is the binder from the loop's
  `{` to its `}`, whatever outer formal or local shares the name, so a method call through it (`call x.poke`), or
  through a local copied from it (`var q := x; call q.poke`), no longer takes the outer name's receiver: the stored
  build gave a call to the outer sort's member there, which Ivy never compiles. Every `some` form is read
  (`some x:S.`, `some (x:S, y:T)`, several binders, `minimizing`, `maximizing`), with or without `invariant` and
  `decreases` clauses before the `{`, and past the loop's close the name is the outer one again. The binder's own
  sort is still not read, so such a call has no edge on either build, where Ivy calls that sort's member. A binder
  written with no `some` (`if x:S := e`, `while x:S := e`) is hidden on the live build only. No corpus file holds a
  `while some` loop, so no stored index changes and the format stays 29.
- A local initialised by a formal or a local copied whole, `var q := p;`, takes its source's sort, as Ivy types it,
  so a method call through it (`call q.poke`) reaches that sort's member on the stored build, on the live build and
  in navigation. The copy carries its source's receiver unchanged, in both extractors: a written sort (a formal's,
  a `var p : S` local's) or the one the source's own initialiser gives (a call's return sort, a field's or a state
  variable's sort), and a copy of a copy carries it too, so no further lookup is made. A local hides a formal of its
  name, `var p := p` copies the formal, and `var q := p()` (applied to nothing) is the copy itself. A `some` binder's
  copy, a copy of a source whose sort is not a dotted name (`vector[t]`), a formal applied to an argument
  (`var q := p(x)`), and a member read through an inferred copy (`var b := a; var c := b.g`) leave the local
  untyped. A copy of a `local` block's name is typed on the live build only. The corpus gains seven calls this way
  (apt 2, quic 5: a
  packet's payload copied before padding, `new_pyld.append`, and a formal copied in the man-in-the-middle's
  `modify_packet`, `tppkt.set`), so the stored index moves to format 29 and an index stored at 28 is rebuilt.
- A local initialised by a read of a state variable, `var q := sv;`, takes the variable's sort, as Ivy types it,
  so a method call through it (`call q.poke`) reaches that sort's member on the stored build, on the live build and
  in navigation: the typing is in the helper `receiver_sort` ends in, the one walk all three read. The read may be
  the name itself (written `individual`, `var` or `parameter`, inside an object, applied to its argument as
  `tbl(i)`, or held by a module's copy), the name found through a value (`var w := p.sv`, a member of the value's
  sort or of that sort's parent), or a state variable's own member (`var w := st.own`). A declared return sort and
  a field's sort still come first; a variable of a bracketed sort (`vector[t]`) and a read through another
  inferred local leave the local untyped. No protocol model in the corpus calls through such a local, so no stored
  model changes and the stored index stays at format 28.
- A local initialised by a bare field read, `var idx := f.offset;` or the field applied as a function,
  `var w := S.f(p)`, takes the sort the field steps to, as Ivy types it, so a method call through it
  (`idx := idx.next`) reaches that sort's member on the stored build, on the live build and in navigation: the
  typing is in `receiver_sort`, the one walk all three read. A declared return sort still comes first; a field of a
  bracketed sort (`vector[t]`), a destructor of two arguments and a read through another inferred local leave the
  local untyped. In the corpus the stored model gains three `CALLS` edges, `frame.crypto.handle ->
  stream_pos.next` (one in quic, two in apt), and no other stored file changes. The stored index moves to format 28: a model stored at 27
  lacks those calls, so the engine refuses it until a build rebuilds it.
- The calls and jobs a process runs are one table, read with **`ivy_status(mode="progress")`**: each record's phase
  (`queued`, `staging`, `running`, `reporting`, `done`, `failed` or `cancelled`), arguments, detail, elapsed time,
  budget left and notes (the run a call was recovered from, the call a host's record runs for, a call not sent, a
  compile cache hit, a superseded or late build, a job's wait in its queue), in flight or finished within
  `progress_retention` (900 s by default). The jobs are the MCP process's `semantic_model` and `requirement_graph`
  builds and the Language Server's own `compile:<file>` compiles. A delegator merges its host's table, the host's
  record of a call it sent taking its own record's place, paired by the call id the `ivy-lsp/caller` `_meta`
  already carries; `call_id=` returns the record of that id, or the host's record of the call it names. `ivy_status`
  takes no concurrency slot, and the progress heartbeat is rendered from the call's record. A repeat call of a
  read-only tool (every tool but `ivy_compile`, `ivy_index`, `ivy_iut_test`, `ivy_readback`, `ivy_status`,
  `ivy_workflow_state` and `ivy_workspace`) inside that window is answered from the earlier run when that run kept
  its result and nothing it is dated by has changed (files, manifests, builds; for `ivy_verify`, its checked
  closure): `recovered_from` names the run and `completed_at` its finish, in the reply header too. A recovered
  `ivy_verify` answer keeps the earlier run's journal ids, journal home and not-journalled warnings only for a call
  of that run's own session and `protocol`. A repeat of a call still running waits for it, holding no slot; a repeat
  of `ivy_manifest` or `ivy_rfc` does not fetch the RFC again. A reply lost in flight carries `recoverable`, and
  when it is true its message ends "— retrying the same call within 900 s returns its result if it does, while the
  engine keeps running and no Ivy file changes." A `progress_retention` of 0 turns recovery off, and `recoverable`
  then reads false. `CompilerManager.submissions()` is gone. ADR 0011 records the decision, ADR 0003 has an
  addendum, and `CONTEXT.md` defines Progress record, Recovered result and Lost in flight.
- An MCP process loads its stored indexes, model and graph at the first call that needs them, and imports Ivy's parser
  only when a probe's answer is read. A start reads every protocol's manifest
  (`read_stored_manifests`, `stored_index_faults`); when each stored index can vouch and both pre-warm options are off,
  now their default in `infra/config.py`, it loads nothing more: the load record reads `deferred`,
  `[MCP-PREWARM-SKIPPED]` says the indexes load at the first call that needs them, and a model or graph build,
  `get_model`/`get_req_graph` or `wait_for_stored_index_load` starts the load
  (`McpServerState.start_load_if_deferred`, the first-use load). A protocol with sources and no stored index, an
  unreadable manifest, another format or `builder_version`, or a staleness outside `fresh`/`stale_minor` pre-warms both
  stages whatever the options say; either option on loads at start and builds its stage.
  `merge_stored_requirement_graphs` and `_offline_graph_is_acceptable` take the Tier 1 probe as a callable and call it
  only for a graph not built at Tier 1; the light build probes before it parses. `ivy_status` says a deferred load is
  `not loaded yet: loads at the first call that needs it` (health) and gives each protocol's staleness from its
  manifest (capabilities' `stored_indexes`), loading nothing. `ivy_rfc`'s read-back marks find the index directory
  from the layout (`stored_index_dir`), so a delegated answer keeps them without a load. A tool outside the
  first-use list never loads; `resolve_effective_protocol` falls back without the copy. Tests:
  `tests/test_mcp_first_use_load.py`, each a real `ivy_lsp --mcp` child (`tests/helpers/mcp_child.py`).
- A quantified, bound or `isa` formula's **formula text** is Ivy's text of the formula, the same on every build.
  A requirement whose formula is quantified (`require exists I. …`, `forall X. …`), applies a named binder
  (`($f X:t. …)(x)`) or tests a variant (`x isa t`), or holds such a formula (`~exists I. …`, `(exists I. …) & q`),
  stored Ivy's object repr as its `formula_text` (`<ivy.ivy_ast.Exists object at 0x…>`), an address that changed on
  every build, so two builds of one corpus stored different `requirements.json` files and requirement graphs, and
  every reader of the text read an address, not a formula. Ivy's own AST (panther_ivy's `ivy/ivy_ast.py`) prints
  `Forall`, `Exists`, `NamedBinder` and `Isa` in its repr style, each in its own parentheses:
  `(exists I:t. …)`, `(forall X:t,Y:t. …)`, `($f X:t. …)`, `(x isa t)`. The `panther_ms_ivy` 1.10.1 on PyPI does not
  print them, nor a field read or a `this`. Where the installed Ivy lacks one of these texts, the engine adds it to
  Ivy's classes in its own process, so each of these kinds has the same text with either Ivy; the log names what was
  added.
  A field read on a quantifier's bound variable (`forall X:s. p(X.f)`) is an Ivy `MethodCall`, which prints
  its receiver and field in the same repr style, joined by a dot (its printer is in the same file):
  `(forall X:s. 'p'(X:S.'f'))`; the corpus holds no such read. A `this` that Ivy does not replace by an object's
  name prints as the name `this` prints. Ivy leaves it in place when it is written outside any object or module,
  when it is handed to a module as its argument at the top level (`instance foo : md(this)`), and as an attribute's
  value, inside an object too (`attribute foo = this`). It reads bare where Ivy prints with `str()`: in a variable's
  sort (`forall (X:this) …` stores `X:this`), an `isa` type (`x isa this`) and an attribute row's detail
  (`attribute foo = this`). It reads quoted where Ivy prints with `repr()`: in a term's sort annotation
  (`st:this = st` stores `=('st':'this', 'st')`) and as an application's symbol. A formula reads as it does inside
  an object, where Ivy puts the object's name in the same places (`X:o`, `'o.c':'o'`). A write to such a `this` is
  named `this` in the requirement graph, and an Ivy error that names one reads `this` (`this is not an action`).
  The corpus holds no such `this`. In the corpus, apt's 18
  quantified requirements (17 in `minip_attacker_server_test_flood.ivy`, 1 in `minip_attacker_server_test_bo.ivy`)
  change their `formula_text` and nothing else; no other protocol stored one. The stored index moves to format 27:
  an index stored at 26 can hold those addresses, so the engine refuses it until a build rebuilds it.
- A **struct field** now has a row of its own, and a **method call through a field chain** a `CALLS` edge. Each field
  of a struct sort that Ivy's parser reads (`type this = struct {…}`, a `variant`'s struct, a module copy's on its
  `instance` line) gives a row of keyword `field`, named as Ivy names the field (`o.f` for a field of `type this` in
  `object o`; `f`, beside `r`, for a top-level `type r = struct {f : t}`), with its sort as detail (`: t`); a
  `destructor` row's detail is now its sort (`(X:s) : t`); and a variant's type row has keyword `variant` and detail
  `of <base>`, the lexer scan's too, which now gives `variant this of B` a row. Both builds read each sort's variants
  from those rows, a module copy's included, so the variant tables gain the copies' variants (quic 13, bgp 3,
  minip 2) and coap's lexer-scanned `coap_message_method.ivy` gains two type nodes. A call whose receiver is written
  through fields (`p.payload.append(c)`, `a.b.c.m(…)`, and `call f.handle(…)` after
  `var f := pkt.payload.value(idx)`), which gave no edge, now reaches the member of its last field's sort on both
  builds, one field per step as Ivy's compiler reads it (a struct field, or a destructor of one argument, is a step);
  a chain ending on a sort a library module instantiates (`vector[transport_parameter]`) gives no edge, its member
  being a library declaration, an application inside the receiver (`x.value(i).set`) is not followed, a local set
  from a bare field read (`var w := p.payload`) stays untyped, and a function of one argument is no step. A field or
  destructor named as the sort's member (`S.m`) is now found first, before the `m` beside `S`, as Ivy finds it, and a
  call with no receiver starts its chain at the longest declared prefix of its name. Hover and go-to-definition
  follow the chain: at a field they answer that field's row; at a member of a library-instantiated sort (`append` in
  `tp.transport_parameters.append`) the protocol's own row where the file scope holds one, else the library's
  declaration (`vector[transport_parameter].append`). For a state variable written with its object path in a call
  with no receiver, the last written part (`p` in `call st.p.poke(y)`) now answers the variable and a part in between
  (`b` of `a.b.p.m`) answers as the word does, where 412's navigation answered the call's member on every part; the
  first written part (`st`) still answers the member, and so does `p` written unqualified (`call p.poke(y)` inside
  `object st`). In the corpus the stored rows gain 618 field rows, and the stored `CALLS` gain 61 edges through field
  chains (quic 60, apt 1), none through a module copy's variants, and lose none; 58 of the 61 are in quic's
  `tls_stack/quic_infer.ivy` (`infer_tls_events`, `infer_tls_events_0rtt`): 56 are the frame dispatch
  `call f.handle(…)`, to `frame.handle` and each of its 27 variants' `handle`, and 2 are `idx.next` on a local set
  from `pkt.payload.begin`. The stored and the live build give the same set on every protocol. The stored index
  moves to format 26: an index stored at 25 lacks those rows and calls, so the engine refuses it until a build
  rebuilds it.
- A **method call** written through a value, `v.m(…)` (`salt.append(0xc3)`), now gives a `CALLS` edge to the
  action `m` of `v`'s sort, found as Ivy's compiler finds it: `S.m`, else the `m` beside `S` (`parent(S).m`), and on
  a sort with variants also each variant's own `m`. The receiver `v` may be a formal, a `var v : S` local, a state
  variable, or a local typed one step from its initialiser's call (`var w := s.next`); a local typed through another
  inferred local, a field chain (`p.payload.append`) and a call to a function give no edge. Both extractors read it:
  the regex path for the stored build and the parser path for the live build give the same edges. Hover and
  go-to-definition at `v.m` outside a module's body now answer the member of `v`'s sort (`S.m` alone at a sort with variants) instead of
  ranking every `m` by name, with the same resolver; go-to-implementation is unchanged. The six stored models go
  from 3,837 to 4,233 distinct `CALLS` edges (396 added, none dropped), and the stored and the live
  build give the same set on every protocol. The stored index moves to format 24: a model
  stored at 23 lacks those calls, so the engine refuses it until a build rebuilds it.
- The stored semantic model's `CALLS` edges now hold the calls written inside a **library** module's body
  (`ivy/include/1.7`). A protocol file's copy of one, such as `instance net : udp_impl(...)`, now calls what the
  library module's body calls, as a copy of a protocol module has since format 22: `net.impl.handle_recv` calls
  `net.recv` and `net.open` calls `net.impl.open`. The stored build hands the module-copy step the library files it
  stores declarations from, read for their `module` declarations only: copies are still read from the protocol's
  files, and no library row becomes a node. A module name a protocol file declares is always read from the
  protocol, never from a library file of the same name. The six stored models go from 3,741 to 3,837 distinct `CALLS`
  edges (96 added, none dropped), all from the network shims `udp_impl` and `network_implementation`. The stored
  index moves to format 23: a model stored at 22 lacks those calls, so the engine refuses it until a build rebuilds
  it.
- The semantic model's `CALLS` edges now hold the calls written inside a `module`'s body. Ivy compiles a
  **Module member** only as each instance's copy, expanded where the instance is written, so each copy
  (`client.behavior` for `instance client : ping_endpoint.client_ep(...)`) now calls what its module's body calls:
  a member through the copy's own member, a module parameter through the instance's argument, and any other name as
  the prefix rule reads it from the `instance` line; a monitor or an `implement` in the body is a call by the copy's
  mixee, and `after init` gives none. The stored model's regex path reads each module body once per copy
  (`instance` and `instantiate`, nested copies too) in a cross-file step after its per-file pass, and no longer
  reads a module body as a file's own text; a module name declared in two files is the one the instance's file
  scope holds. Copies of library modules are left out. In minip, `recv_pong` gains `client.behavior` as a caller
  and `ping_packet_event` both `client.behavior` and `server.behavior`; the six stored models go from 2,575 to 3,741
  distinct `CALLS` edges. The stored index moves to format 22: a model stored at 21 lacks those calls, so the engine refuses
  it until a build rebuilds it.
- The record action stores a subject's file and a cited path from the Workspace root, and stamps a corrected subject
  again (wiring-gaps 129). A new `ivy_lsp/mcp/tools/workspace_file.py` (mirrored by the plugin's
  `lib/workflow_state/workspace_file.py`) stores a file relative to the Workspace root when it resolves under it and
  absolute when it lies outside, and places a file given in another form: as given, from its last `protocol-testing/`
  segment, then under `protocol-testing/`; one no candidate names is written as given. `determine`, `open_ticket`,
  `correct` and the question a `withdraw` opens place the subject, and every `file` citation (a determination's, a
  ticket's sources, a close's `cites`) is placed through the pointer resolver, as given first; the `ticket_closed`
  row's `cites` carry the placed path. The reply's `warnings` say `subject file placed from '<given>' as '<stored>'`,
  or `subject file not placed: …`. `correct` computes the source stamp again from the new subject and keeps the
  displaced one as the `correction` entry's `displaced_source_stamp`, a new optional `history_entry` field in
  `record_schema.py`. The cases are `tests/fixtures/workspace_file_cases.json`, which the plugin keeps a copy of.
- A Language Server's Tier 2 action nodes hold the converter's text (engine-landing 411). The Tier 2 extractor
  (`AstEnrichmentAdapter._extract_action_decl`) writes each formal parameter as `name:sort` without the `fml:` prefix
  Ivy's parser gives a formal's name, as the row reader does, and `return_sort` holds every formal return so, joined
  by `", "` (`ok:bool`, `a:t, b:u`), where it kept only the first return's bare sort; `run_tier2` writes an action
  node's `sort_name` as None, as the converter does. Hover's model fallback, the nodes' one reader, now prints a Tier 2
  action as declared (`action send(src:cid, dst:cid) returns (ok:bool)`, not `(fml:src:cid, …) returns (bool)`). No
  stored index holds a Tier 2 node, so `INDEX_FORMAT_VERSION` stays 21.
- A scoped coverage matrix returns its scope's rows and lists the rest by id (engine-landing 156). Over any reading
  but the whole model (a test scope, a directory, a file, or a protocol's folder read with no path), `ivy_coverage`'s
  `matrix` keeps one row per requirement with an assertion site in the scope, exact or coarse, and names every other
  requirement under `unasserted_ids`, in manifest order, counted by `unasserted_total`; the text lists them under
  `### No assertion in this scope (N)` after the table. `max_items` cuts the list as it cuts every list
  (`unasserted_ids_truncated`; `unasserted_total` stays the whole count), and the reply's whole result keeps every
  row, so a scoped reply that left a row out ends with the closing line naming it. The counts and the outcome still
  count every requirement, and a whole-model matrix is unchanged. On the bgp file `bgp_notification_message.ivy` the
  reply holds 26 rows and 47 ids where it held 50 of 73 rows (4,716 → 5,579 bytes; uncut, 6,670 → 5,949).
- Every requirement-graph reader outside the graph is tested to read only its one copy (engine-landing 409).
  `tests/test_graph_readers_read_only_their_copy.py` hands each function that takes `snapshot()` a stand-in for the
  live graph: it answers `snapshot()`, `node_id_for`, `protocol_of` and the scope methods, records any other read and
  lets it through, and the case fails naming every recorded read; each case also checks its reader's answer. A census
  of `ivy_lsp/` in the same file fails when a function outside the graph's own modules takes a copy and has no case
  there, or when a mapped one no longer takes one. The code lens's monitor lenses (their unscoped path) and its
  state-variable lenses now read the call's copy instead of the live graph's locked queries, so one lens pass sees one
  moment of the graph; `GraphSnapshot` gains `get_requirement_counts_for_action`.
- `ivy_compile` honours `compile_timeout` (engine-landing 407). The compile it runs is cut at `compile_timeout`
  (`IVY_LSP_COMPILE_TIMEOUT` or the workspace's `.ivy-lsp.yaml`; 300 s by default, and 0 cuts every compile at
  once), where it was cut at `run_ivy_compile`'s fixed 300 s whatever the key said; and the tool's budget derives as
  `compile_timeout + 60` when no `tool_timeouts:` row sets it, as `ivy_assumptions`' already did
  (`ivy_lsp/infra/config.py`), so raising the key raises both. At the default the row still reads 360 s. A key set
  in the file reaches a server at its next start: `/mcp` for a compile the MCP process runs, a fresh session for one
  the session's Language Server runs. The tool description's "IMPORTANT: compilation takes 1-6 minutes." gives way to
  "A run is cut at compile_timeout, 300 s by default."
- An orphan requirement is judged against the workspace's action declarations, on every route (engine-landing 405).
  `ivy_coverage(mode="gaps")`'s `orphanRequirements`, its `summary.totalActions` and the Language Server's
  `ivy.monitor.orphanedHook` hint all read the semantic model's action nodes, by qualified name, in any protocol
  (`ivy_lsp/core/analysis/orphan_basis.py`); the requirement graph's action nodes, which it makes for a target no row
  declares, never decide it, and the action Ivy makes of a monitor's body is no declaration. An orphan's reason reads
  "No declaration of action 'X' in the workspace's parsed source"; the hint reads "Monitor targets action 'X', which
  no declaration in the workspace's parsed source names." Orphans are not judged when the model holds no action
  declaration, or on a Language Server while a file its analysis passes reach is not analysed through Tier 2 (a file
  outside the passes, or one whose Tier 1 failed, does not count): `orphanRequirements`, `orphan_requirements_total`
  and `summary.orphanReqCount` are left out, one `warnings` entry says why, and the hint is silent. An action declared
  inside a `...` continuation object keeps every enclosing object's name in its symbol row, in Tier 2's node and in
  its requirements' targets (`frame.ack.handle`, which Ivy's parser names `ack.handle` when the file never defines
  `frame.ack` plainly; `ivy_lsp/core/parsing/object_scopes.py`, which `token_scopes` moved to). The lexer tier names a
  `direct` requirement's action by its objects, and a monitor's target by the innermost object whose action of that
  name the file declares, else as written. When Tier 2's parse fails, a Language Server's model keeps the file's
  lexer-tier rows, as a stored index does. The stored index moves to format 21: an index stored at 20 is refused and
  rebuilt.
- An ivy-tools reply states each fact once and renders its rows as tables (engine-landing 402). One shaping step,
  `ivy_lsp/mcp/tools/facts_once.py`, runs after a result's outcome is derived and before it is rendered, kept or
  handed over the delegated hop, so the kept whole result and the delegated dict state each fact once too:
  `ivy_verify`'s and `ivy_compile`'s `error_summary` leaves the result when the outcome's detail contains it, a
  diagnostic states it, or a fan-out's `runs` table does, and a summary nothing else states still prints as
  `### Error Summary`; identical diagnostics collapse into one entry with `count` and `seen_in` (the runs or layers
  that reported it), the outcome's evidence still counting occurrences; a top-level `error` and a `warnings` entry
  equal to the outcome's detail leave; `ivy_assumptions`' `errors` leaves (each axiom carries its severity). A fan-out
  `ivy_verify` keeps `runs`, one row per isolate or action with its own outcome and detail. `ivy_iut_test`'s `error`,
  and so the reply header's Detail, is the stderr's last non-empty line; the stderr is stated once, as
  `test_stderr`'s tail. Coverage's coarse and unresolvable tag warnings leave `warnings` for `tag_warnings`, one entry
  per tag (`tag`, `kind`, `count`, `sites`, `text`), and `compute_coverage` still words each as one sentence;
  `stats` carries one `uncovered_ids` (`_uncovered_ids_full` is gone; `compact=False` keeps `_covered_ids` and the
  whole list); matrix and gaps name files under the workspace root, as `ivy_search` does. The 2 MB size backstop is one
  function, `ivy_lsp/infra/utils/response_cap.py::cap_response`, used by the Language Server's views and the pattern
  analysis: a list it cuts is remembered uncut for the whole result and its length named under the key the list's
  other cut uses (`totalCount` and `truncated` are gone; the patterns formatter reads `patterns_total`). The body
  states no reply header value again (Duration, Target, Isolate, File; the generic formatter skips every value the
  header states whole), and no `**Analysed files**` row: the filling window's advice states the count. Row-shaped
  lists are tables (diagnostics, failed checks, a fan-out's runs, tag warnings, gaps' three lists with RFC and Section
  columns, the dependency, state-machine, layer and requirement views, extracted requirements, manifest validation
  and staleness), each cell escaped and a capped table's left-out rows counted under it; single-field lists (ids,
  distinct prose warnings) stay bullets. A collapsed row names its first three sites, then `+N more`; a cell text cut
  ends with `…`; both cuts name the whole result in the closing line. `ivy_analysis(mode="includes",
  detail="summary")` renders its entry points and most-included modules.
- A reply that leaves part of its result out now ends with one closing line naming its **Whole result**, in place of
  the old "*Truncated at 8000 chars. Use more specific parameters to narrow results.*": `Cut at N of M characters.`
  when the **Body cut** fired, then the whole result's file (a `<tool>-result-<12 hex>.json` in the session's Session
  folder, which the result's new `whole_result` field also names), or the preserved output the reply header names,
  or why none was kept. Every tool whose reply is cut keeps its whole: a list its handler cuts to `max_items` or
  `limit` is remembered uncut, a formatter's capped rows are noted, and a delegated call's host hands the uncut lists
  back to the delegator, which keeps them (the call's `_meta` asks with `ivy-lsp/whole-result`); `ivy_visualize`'s
  graph handlers return them when asked with `keepWhole`. The Session-folder kind keeps `ivy_verify`'s full-output
  bounds. A kept whole, and coverage's and `ivy_rfc`'s preserved copies, are sorted-key JSON indented one level per
  depth, so a client can page through them. The preserved pointer carries its file's `path`. `max_items=0` also lifts
  every formatter's row cap. `ivy_coverage(mode="stats", compact=False)` lists every uncovered id under
  `### Uncovered (all N)`; under `compact`, `uncovered_ids` is the full list cut at `max_items` (it was always cut at
  50) with `uncovered_ids_total`; gaps renders `orphanRequirements` with its total, and each cut list's heading counts
  the whole list. New counts: `ivy_iut_test`'s `test_stdout_total`, `test_stderr_total` and `iut_logs_total` (a tail
  is titled `last N of M characters`), the quality gate's `unresolved_total` and the patterns check's `files_total`.
- The semantic model's `CALLS` edges now hold every call Ivy compiles inside an action's, a monitor's or an
  `implement`'s body, not only a `call` statement. An action named inside an expression, an **Inline call** (an
  assignment's right side, a `var` initialiser, an `if` condition, a `require`, a call's argument, or a
  zero-argument action named without parentheses), gives the same `CALLS` edge, and the stored model's regex path
  now reads the bare `f(y);`, `(a, b) := f(x)` and `call x := f(y)` statements that Ivy's parser already made
  calls, so both extractors give the same edges. Each extractor names every candidate and the wiring keeps only
  action holders; a name Ivy reads as a parameter, a return or a local, a requirement's label, a string, native code
  and a `while` condition give none. In quic, `stream_id_allowed` gains its three `require` callers and `update_rtt`
  its call of `abs`; the six stored models go from 1,092 to 2,656 `CALLS` edges. The stored index moves to format
  20: a model stored at 19 lacks those calls, so the engine refuses it until a build rebuilds it.
- `ivy_rfc`'s section reply reads its **Model information**'s model half on the server a delegated
  `ivy_coverage` call reaches. The RFC half is still answered in the MCP process; the model half (the
  section's requirements as coverage rows with their lines' facts and test entry points, the unlisted
  lines and the analysed state) is asked of this session's Language Server or the workspace slot's host
  by one `ivy_rfc` sub-call whose `_meta` key `ivy-lsp/model-half` carries the session's whole
  selection and the seconds the host has. The host reads it for that selection, every list whole, and
  answers late past that deadline; the sub-call is recorded as a delegation. The MCP process joins each
  statement's `links` and each requirement's `link_state` (against the manifests' full texts) and
  `readback` (from its own stored indexes), cuts at `max_items` and keeps the whole result, the same
  join on either route. A delegated block reads `route` `own` or `slot`, `reason` empty, `graph`
  `language_server`. A call not sent reads the block in the MCP process, `route` `local`, with the
  reason in the delegation record's words (no Language Server on this session's route, a host stating
  no or another workspace selection, a sidecar not reached), as does a host whose engine predates the
  model half or that answers an error. A model half not back in time, or lost, withholds the block:
  INCOMPLETE `still_computing`, partial, never read again in the MCP process. The reading line above
  the table ends with where the block was read. `LostInFlight` gains `timed_out`, and
  `ActiveWorkspace` gains `state()` and `from_state()`, the form its selection file holds. ADR 0010
  records the split.
- `ivy_rfc`'s section reply, with `analyze` and an active workspace, carries the section's **Model
  information**, read in the MCP process as one `ivy_coverage` call reads it: `model_information`
  lists the requirements its protocol's manifests list for the section, each as coverage's matrix row
  plus its manifest entry's `layer`, `testable`, `note` and `witness`, the test entry points whose
  scope holds its lines (`tests`, null on the **Light build**), its read-back and its `link_state`,
  each tagged line adding its trivial flag, kind, declaration and code; and, as `unlisted`, the lines
  whose RFC tag names the section and no listed requirement. The block names where it was read
  (`route` local, `reason`, `graph` `stored_indexes` or `light_build`, `skipped_protocols`), its
  `scope_reading` and `selection`, and coverage's `analysed`, `index_freshness` and `model_state`;
  each normative statement's `links` names the requirements it links to. A new `max_items` (default
  4, 0 reads all) cuts each requirement's `assertions` and `tests` and the block's `unlisted`, sorted
  first, with `assertions_total`, `tests_total` and `unlisted_total` always present. The reply is
  INCOMPLETE `still_computing` while the reading's files are not all analysed, and PASS otherwise:
  with the requirements as evidence when one is covered, with an RFC reply's own evidence when none
  is. A block withheld (a test workspace on the light build, a group over several protocol folders,
  several tests, a refused test reading) or left out (the semantic model or the requirement graph
  not ready) leaves one warning and the RFC half answering PASS; with no workspace the reply is
  unchanged. A client reads the block first, inside the **Body cut**: a reading line, one table row
  per requirement (id, level, layer, covered, link, assertions, tests, read-back), the unlisted count
  and a line naming what only the whole result holds; the RFC half follows. A section reply whose text
  leaves part of its result out (the block lists a requirement or an unlisted line, or the body cut
  cuts it) keeps the whole result, before `max_items`, as a preserved output in the home of the
  protocol a new optional `protocol` argument names; the reply header's Preserved line names it, or
  says why none was kept. `ivy_rfc` describes each argument in its own field. A requirement graph
  says what built it (`built_from`, `skipped_protocols`), neither stored in an index.
- Call hierarchy reads the semantic model's `CALLS` edges, and they are now the stored model's only
  edges. A call is wired from the declaration whose body holds it, found by the body's `{ … }`
  extent, so a call in a `before`, `after`, `around` or `implement` block of an action is that
  action's own and no monitor is an incoming caller. It goes to every holder of the name Ivy
  resolves from where the call is written, in the caller's file and then its **File scope**, so a
  same-named `handle` in another object is no longer a caller; an action that calls itself is its own
  caller. A `call` inside a `#` comment or native code (`<<< … >>>`) is not a call, and an assignment
  call (`x := f(y)`) is not an edge. A build with no test scopes (an MCP rebuild from source) wires
  each file's calls within its own include lines, followed transitively, and a model it persists to
  `.ivy-index/` keeps that narrower set until the next index build. Call hierarchy finds an item's
  node by its file and line, where it took the first same-named action in the file, and places each
  item on its declaration's line, where it was one line low; when the model gives no edge the regex
  scanner still answers, and it still lists `before`/`after` blocks. Every other edge type is gone,
  as nothing read it: `CONTAINS`, `USES`, `HAS_PARAM`, `RETURNS_TYPE`, `INCLUDES`, `COVERS`,
  `MONITORS`, `HAS_TYPE`, `EXPORTS`, `IMPORTS`, and the requirement graph's `READS`, `WRITES`,
  `CONSTRAINS`, `DEPENDS_ON` and `PROPAGATED_FROM`, which the MCP server no longer copies into the
  semantic model. The stored index moves to format 19: a model stored at 18 holds those edges and
  `CALLS` resolved by leaf name, so the engine refuses it until a build rebuilds it.
- One walk credits a reading's RFC tags for `ivy_coverage`'s matrix and stats (`credit_tags` in
  `ivy_lsp/core/semantic/rfc_annotations.py`), and one function builds a matrix row (`matrix_row`
  in `ivy_lsp/mcp/tools/traceability.py`); the line of the code a tag attaches to is found once
  (`annotated_code_index`) and read from disk by `annotation_code`. A new module,
  `ivy_lsp/mcp/tools/model_information.py`, computes the parts of `ivy_rfc`'s model information,
  which a later change assembles: a section's requirements, by their `section` field exactly; each
  one's coverage row with its manifest entry's `layer`, `testable`, `note` and `witness`, the test
  entry points whose scope holds its lines, its read-back and its link state; each tagged line's
  trivial flag, assertion kind, declaration and code; the lines whose tag names the section and no
  requirement the manifests list; and the requirements each normative statement links to, by
  containment. No tool's reply changes.
- A Language Server never starts a full (generation-2) garbage collection. The first act of
  `_main_impl`'s Language Server branch, `stop_full_collections`, keeps the two younger collection
  thresholds and sets the third to 2,147,483,647, the largest `gc.set_threshold` accepts on CPython
  3.11, so the count that starts a full collection is never reached for the process's life; it logs
  one INFO line, `[GC] Automatic full collections off for this Language Server: thresholds (700, 10,
  2147483647)`. A full collection walks the whole heap with the GIL held: on a QUIC Language Server
  each one stopped every thread for 16–42 s, 6–7 times in each includer pass and about 40 times at
  start-up, while no request was read and the sidecar answered nothing. Nothing calls
  `gc.collect()`; the `--mcp` server, the `index` and `detect` subcommands and the deep index's
  spawned workers keep CPython's defaults.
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
  end, an exception, or a stop). While it runs, `ivy_search`,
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
- No tool description makes `ivy_index` a prerequisite of another tool any more. `ivy_coverage`,
  `ivy_visualize`, `ivy_diagnostics` and `ivy_analysis` answer without it: a Language Server's model
  follows the sources, and an MCP process that has no stored index it can use reads the sources
  itself. So "Run ivy_index first" leaves `ivy_visualize`'s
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
  `unavailable (not loaded)`, and never waits. `ivy_readback` (all but `prepare`) waits up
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
  counts what Ivy reported on the document, shown or not. When Ivy cannot run, the three commands answer with one
  sentence naming every Ivy module the server's interpreter cannot import, or only the
  run's own when Ivy goes missing after they asked. The status's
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
- `ivy_analysis(mode="includes")`, `ivy_search`, `ivy_coverage` and `ivy_manifest` name a file of a protocol whose
  folder is a link by its place in the workspace, `protocol-testing/<p>/...`. `ivy_analysis(mode="scope")`,
  `ivy_visualize` and `ivy_quality(mode="suggestions")` do so too: they name every file from the workspace root, and
  one outside the workspace by its full path, unless a protocol's link leads to it. They named files by full paths
  before, and a linked protocol's by the folder the link leads to. The summary of `ivy_visualize` names its files as
  the other views do, wherever the link leads.
- An excluded folder is left out alike by the include resolver, the MCP server's own search for `.ivy` files, the
  search for requirement manifests and the file counts. The MCP server's own search leaves out an excluded `vendor` at
  its own place only, and not `x/vendor`. Without a Language Server the quality gate and the patterns check no longer
  count an excluded folder's files. An exclude that names the workspace itself or a folder above it is ignored, with
  one warning.
- A folder of `protocol-testing/` whose name every search skips, such as `build`, is no protocol: a build of every
  protocol stores no index for it, and no group or list names it.
- A CPU or memory profile can be read by its owner alone, as a log can.
- Deep tracing no longer wraps the modules that write the log and read the settings. It skipped them by names that no
  longer exist.
- The commit guard ends in one sentence when a test report is no XML or the system refuses a file. A refusal says when
  the install command it shows reads another `pyproject.toml` than the tested one. The settings can name, under
  `needs`, what the tests take from the machine, and `group` says before the run what is not there.
- The README says how to finish a refused `git rebase --apply` and which git versions report an alias of the branch.

### Added
- `ivy_readback(mode="answer", witness_hash=..., req_ids=[...], answer=...)` keeps what the user said when a
  read-back was put beside its requirement: `matches`, `does_not_match` or `unsure`, with the time, for each
  requirement given. A new rendering has no answer yet, and an answer is refused when another rendering was recorded
  while it was checked. The pairs of `mode="report"` carry `answer` and
  `answered_at`. Each pair also names its `event`, such as `before send` (null for an assertion that watches none),
  and its `conditions`, the list of the if/else/while tests around the assertion, so that two read-backs of the same
  words can be told apart. The report's text shows both beside the rendering.
- The gate of `ivy_quality` warns with the number of the protocol's files that the active workspace keeps out, in the
  words of `ivy_patterns` and `ivy_propagation`.
- `ivy_manifest(mode="refresh")` names the entries that it left out because they are no mapping.
- `ivy_index(action="stop")` ends a running index build, in this server and in the Language Server that it passes
  calls on to. It waits for no free slot. A protocol that is finished keeps its new index, and a stopped one the index
  it had; when the protocol named is finished and others are still built, the message says that nothing was stopped and
  that the build goes on. A Language Server can be shared, so a stop without a protocol can end a build that another
  session started there. A warning says when a build there could not be read or ended, or when the call had no time
  left to ask. The second name of a protocol's folder is refused, as for a build.
- `ivy_patterns` (analyze, validate, check) warns with the number of the protocol's files that the active workspace
  keeps out.
- The replies of `ivy_visualize`, `ivy_quality` and `ivy_patterns` show their warnings under the heading, where a reply
  that is cut at its end still has them.
- A commit guard for maintainers, off by default. Once it is on, a branch moves only to content that has passed the
  full tests, and each new commit must have passed its own checks. Any other commit or fast-forward is refused at
  once, with the one command that tests it. `.githooks/commit_guard.py group` tests a commit, some named files or what
  is staged, in throwaway clones in a temporary folder of its own. The README says how to build its environments and
  how to switch it on and off.
- The glossary gains **Commit guard** and **Receipt**.
- A cancelled `ivy_verify` that named its `protocol` writes one `verify_result` row to the active workflow's journal:
  INCOMPLETE `cancelled`, under the requested isolate or `*`. A cancelled fan-out over one isolate's actions writes
  none, and so does a call cancelled before its run began.
- A test calls every tool the server lists and holds that the reply opens with its outcome. The few answers that
  carry none are written down in the tests.
- In each of three test files a test holds that the build-lock fixture runs for the file's tests and asks, before
  and after each one, whether the lock is free.
- `persistent_cache` (off) and `cache_dir` (`~/.cache/ivy-lsp` when unset) keep a Language Server's file cache on disk
  between two starts. Only what the workspace scan reads is stored. A parsed file's rows also hold what its included
  files declare, so a parse removes the file's stored row, and the next start scans that file again.
- A stored file is used again only while its content, the engine's commit and the content of the installed Ivy's lexer
  match; its modification time decides nothing. Without a commit that names the running engine code, or when the
  lexer's files cannot be read, the cache stays in memory and no folder is made.
- A cache folder that cannot be used costs one warning, and the file cache then stays in memory. A file whose path is
  not valid UTF-8 is not stored.
- A test check refuses a module taken out of sys.modules by hand outside the shared test helper.
- A test fails when a declaration of the lowest supported Python disagrees with the start-up check's floor, is not
  written as a plain version, or appears or disappears without its count in the test changing.
- A test fails when `version_info` is read anywhere but in that check.
- A test fails when a name the engine retired is back in its code or string values. Comments and docstrings may
  still name it.
- `force_tier` (`IVY_LSP_FORCE_TIER`), read by nothing before, sets the tier at which a full index build, and a model
  build with an include resolver, start on the files they read themselves. A number outside 0 to 3 warns and counts as
  0, automatic; 0 changes nothing.
  Readings built without the parser (fast builds, the unsaved overlay, include lists) ignore it, as does code that
  calls the parser itself (the MCP requirement graph, workspace indexers, document symbols, diagnostics). A file the
  parser refuses or times out on under 1 goes to the scanner. Under 0 or 1 a full build reads again only the files
  that changed and those stored below the parser's tier, unless it is forced; under 2 or 3 it reads every one.

- An engine process's `footprint` row also records its physical footprint on macOS, read from
  libproc's `proc_pid_rusage`: resident memory plus the pages the memory compressor holds, which
  `rss_bytes` leaves out. `phys_footprint_bytes` is the process's own, `peak_phys_footprint_bytes`
  the kernel's lifetime peak of it, and `children_phys_footprint_bytes` the summed footprint of its
  living descendants. Where libproc cannot be loaded or cannot read the process (on Linux, for
  one), the three fields are `None` and `phys_footprint_unavailable` says why. The resident fields
  are unchanged.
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
  living descendants. psutil joins the dependencies (`>=5.9.0,<8`); without it a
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
- Every server logs one `[ENGINE]` start-up line naming the engine code it runs: the
  commit and the mode the plugin's launcher handed it (`pinned`, `live-optin` or
  `live-fallback`) with the count of uncommitted engine files, or that it was not told
  (started without the launcher's engine variables). After a failed snapshot export the
  line is logged at WARNING level. The sidecar's `/health` body carries the same report
  as `engine`, its last key. `ivy_status` carries `engine` in both modes: this server's
  `told`, `mode`, `commit`, `uncommitted` and `snapshot_error` when one was handed;
  `language_server`, `null` or the `route` (`own` or `slot`), `port`, `reported` and
  `engine` of the Language Server this session's delegated calls go to; `comparison`,
  `same commit`, `different commits` or `cannot compare: <why>`; and `note` when a
  compared side runs live with an uncommitted engine file count other than 0 (more
  than 0, `unknown` or not reported), files the commit comparison does not cover. A
  match is never reported when either side is unknown, not told or not reported.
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
- An installation without the extra `[mcp]` reads its stored index again. The first index of a workspace was built,
  and after that `index --status`, `index --all`, `index --fast` and the editor stopped at the import of a package
  that only the extra installs: no index was loaded or renewed, and the editor showed neither its diagnostics nor the
  model's summary. The helpers that both parts use stand in `ivy_lsp/infra/utils/` now, and a test runs the commands
  and a server with the packages of the extra blocked.
- A protocol whose stored index cannot be loaded, merged or built stops no other one. `index --all` builds the rest
  and reports the failed one, `index --status --all` states the rest and exits with 1, and the server loads the rest
  and gives the reason for the one that it left out.
- `ivy_readback(mode="record")` and `mode="answer"` never write over a `readbacks.json` that they cannot read whole. A
  file that was cut off, could not be opened, or was written by a newer version was read as empty or without the
  entries in question, and the next write lost every earlier rendering and answer in them. Now nothing is written, and
  the message names the file, what is wrong, and what to do. A key that stands twice in the file, as after a merge of
  two branches, counts as such a fault. A report and a coverage figure say what they left out, once for each kind of
  fault.
- `ivy_iut_test` grades every replay of a test with `iterations: N`. PANTHER runs such a test N times, each time in a
  folder of its own, and the tool read one of them, so it could answer `pass` although another replay found a
  violation. Now a violation in one replay is a `fail`, and a pass needs a pass of each. A run that the tool stopped is
  a `timeout`, one of which no replay left anything is an `error`, and any other mix is `incomplete`. `replays` holds a
  line for each. The number comes from the configuration, so a replay that left no folder is no pass. An older PANTHER
  does not know `iterations` for this and runs the test once: a violation is still a `fail`, a run that the tool stopped
  is a `timeout`, one that left nothing is an `error`, and any other end is `incomplete` and names the reason.
- A record whose `id` is missing, or is not the one in its file's name, is named as unreadable, and so is one whose
  question, answer or rationale is no text. It ended the whole standing report or dossier.
- `ivy_workspace(action="set", relative_path=…)` finds a test named from the
  workspace root wherever the server runs. The name was read from the server's
  working directory; elsewhere than at the root the call cleared the scope and
  still answered success.
- `ivy_diagnostics(mode="dashboard")` no longer counts a file that
  `ivy_verify` has checked as `pending`. The MCP server compared paths from
  the root with absolute ones, so the count never fell. A dashboard is also
  read anew by each call: for 15 minutes a second one repeated the first,
  whatever had been checked since.
- `ivy_rfc`, `ivy_coverage` and the record that `ivy_verify` keeps of the
  files it checked find the protocol of a file or folder named from `protocol-testing/`, in any protocol folder
  and through a link. They knew six names (`bgp`, `quic`, `tls`, `http`,
  `dns`, `tcp`), so a test of `mqtt` or `coap` named that way was read
  without its protocol's requirements.
- The first `ivy_coverage` answer of an MCP server is given back to a repeated call. The call was computed again.
- A server answers other calls while `ivy_readback`, `ivy_coverage(mode="stats")` or a section of `ivy_rfc` reads the
  sources. It answered nothing for that time.
- Every view of `ivy_visualize` names a folder in its scope that cannot be searched, as `mode="summary"` did.
- The MCP server follows the stored indexes on disk. Before each tool call that it answers itself, but for
  `ivy_status(mode="progress")` and `ivy_index(action="stop")`, it looks at each protocol's manifest, and when a
  Language Server, a shell or another session has built an index it loads the stored indexes again and drops the model
  and the graph made from the old ones. An index that cannot be loaded again just then leaves the one in use, and the
  next call looks again. That copy is compared with its sources: when a tenth or more of the files it was built from,
  the included ones of other protocols and of the library among them, changed or are gone, it reads `stale_major`, and
  the model is made from the sources; with fewer it reads `stale_minor` and gives the model without those changes. A
  new `.ivy` file is no change of them, so the model lacks it until the next build. While none of the protocol's files
  in the index can be looked at, and a closed folder is why for at least one, the index in use goes on answering, also
  when it reads `stale_major`; it is compared once the folder can be entered. Until then it keeps the status it had,
  but reads `stale_major` when the excluded folders changed, and is graded with the hidden files counted as gone when
  another file is known to be gone. While the protocol's own folder is closed neither counts, and while any protocol's
  is, no change of the excluded folders does. A newer index that is loaded meanwhile gives the model and reads
  `stale_major` until the folder opens. A protocol that had no index in use gives no model from one loaded while the
  folder is closed, until the folder opens or this process builds an index. A file that was missing at the last load
  and is there again brings a load too, except for an index whose files a closed folder hides; an edited source alone
  brings none. An index that the engine refuses, such as one of another format, takes the one in use away. A server
  whose first load of the stored indexes failed loads none until it is started again.
- A build names a folder that it could not read. The protocol is `failed`, its stored index stays as it was, and
  `ivy_index` answers ERROR `internal_error` with the folder and the remedy; `ivy_lsp index` ends with exit code 1,
  also in an installation without the `mcp` extra. A build of all protocols left such a protocol out and answered
  PASS, and one closed folder beside readable files gave an index without its files that read `fresh`. When another
  protocol of the build is refused, the detail names both.
- When a protocol has no stored index and a closed folder keeps its files from being found, or its own folder is
  closed and hides the index too, `ivy_index(action="status")` and the look at the stored indexes at a start name that
  folder, with its remedy. They said only that there was no stored index.
- The first build after a protocol's folder became a link reads `fresh`. It read `stale_major` until the second
  build.
- Every mode of `ivy_visualize` says that the requirement graph is not ready: `success: false`, with INCOMPLETE
  `still_computing` or ERROR `model_not_ready`. It answered PASS over an empty view. A view that names a test or a
  file is answered `still_computing` too while a Language Server's deep index runs, which builds the test scopes.
- The gate of `ivy_quality` finds an include where the server's include resolver finds it: in the includer's folder,
  its layer, the layers that one is built on, and the library. An include of a protocol that the layers are built on,
  as apt's of quic, no longer fails the gate. In a workspace with layers, a file that the protocol lost is reported
  although an unrelated protocol holds one of that name, and a file outside every layer reaches only its own folder
  and the library, so a new protocol needs its layer in `.ivyworkspace`. In a workspace without layers, the file of
  any protocol resolves an include of its name.
- A requirement manifest that was just written voids the kept answer of a repeated call at once. A new one was not
  seen until an `.ivy` file or an excluded folder changed. The folders that the engine itself makes in a protocol,
  `.panther-ivy` and `.ivy-index`, void none. The staleness check reads each manifest once.
- A kept answer is dated by every `.ivy` file of the workspace, also by those that the active workspace leaves out.
- A repeated call of `ivy_coverage` or `ivy_rfc` no longer returns the reply that was kept before a read-back or an
  answer was stored.
- Two sessions that store read-backs at the same time no longer lose each other's records.
- The warnings of a reply stand above its long lists, so a reply cut at 8,000 characters still shows them, except in
  `ivy_status(mode="progress")`, which states them last. That is new for `ivy_verify`, `ivy_coverage`,
  `ivy_manifest(mode="refresh")`, `ivy_rfc`, `ivy_index`, `ivy_search`, `ivy_propagation`, `ivy_readback`,
  `ivy_assumptions`, `ivy_workspace` and `ivy_workflow_state`. In a coverage reply
  the table of tag warnings stays last, and one line at the top gives their number.
- An open document shows its errors again when its file went and came back, as at a change of branch and back. It
  showed none until its next edit, save or open.
- After a build by `ivy_index`, the MCP process makes its semantic model and requirement graph from the new index, so
  `ivy_visualize`, `ivy_coverage`, `ivy_search` and the other readers of the two answer from it. They gave the old
  index's answer until the next start.
- An index whose write is cut, as by the end of a Language Server, or fails, as on a full disk, no longer reads
  `fresh` beside old models. A build writes every file beside the index first and puts them in place when all are
  whole, so the index from before stays when that is not reached. A build that is cut while it puts them in place leaves
  an index that reads `stale_major`: no server loads it, and the next build makes it again.
- A protocol whose index could not be written has the status `failed`, and its `errors` begin with the file and the
  system's reason. `ivy_index` then answers ERROR `internal_error`, the job's record in `ivy_status(mode="progress")`
  is `failed`, and `ivy_lsp index` ends with exit code 1. A build of all protocols goes on with the others. Such a build
  answered `ok`.
- A build that cannot make its semantic model or its requirement graph removes the stored one from before. It stayed
  beside the new files, and the index read `fresh`.
- An index build does not wait for `.ivy-index/.build.lock`. When another process held it for 30 s, the new index kept
  the old models.
- The replies of `ivy_analysis`, `ivy_compile`, `ivy_model_info`, `ivy_diagnostics`, `ivy_iut_test`,
  `ivy_extract_requirements`, `ivy_patterns` (compare, scaffold), `ivy_quality` (gate) and `ivy_status` (capabilities,
  health) state their warnings, below the heading. Their texts left them out: a file whose includes are not listed read
  only "No includes.", and a compile on another Ivy install than the server's said nothing of it.
- A damaged stored index no longer stops the load, the status and the build of every protocol. A `manifest.json` that
  cannot be read is named in the status, a file entry whose recorded time is no number counts as changed, and a file
  whose stored tier is no text is read again. A build renews the index.
- A protocol without a stored index whose build would find no source reads `empty`. It read `stale_major` for ever.
- A protocol whose folder cannot be read is named, with the change of permissions that opens it or the system's error,
  also when the stored requirement graph of the other protocols is in use. `skipped_protocols` holds its name. The
  folder named is the one to open, also when that is a folder above the one that could not be listed.
- A faulty `.ivyworkspace` of one protocol no longer stops the detection of the workspace.
- `ivy_lsp index` refuses, with exit code 1, a folder that no search reads, a path that is no folder and the second
  name of a protocol's folder, as `ivy_index` does; `--status` still answers and warns. For a folder in
  `protocol-testing/` it takes the folder above as the workspace, so the command and the tool build the same index.
- `ivy_analysis(mode="includes")` finds a file by each of its names: its place in the workspace, the place a link
  leads to, a link to the file itself and, on a disk that ignores letter case, another letter case of any of them.
  When no search lists the file, a warning says so and why. It gave empty lists without a word.
- `ivy_readback`, `ivy_visualize(mode="summary")` and `ivy_rfc(mode="section")` name a requirements manifest that
  could not be read. Their counts were smaller without a word. A summary without a protocol names every such manifest.
- A closed requirements manifest is said to be one that cannot be read or entered, with what to change.
- On a disk that ignores letter case, `ivy_coverage`, `ivy_visualize`, `ivy_quality`, `ivy_patterns` (except
  `scaffold`), `ivy_readback`, `ivy_manifest` and `ivy_propagation` take a protocol by its name as the disk lists it,
  so `QUIC` is `quic`. `ivy_coverage` does so for a folder given as `relative_path` too. They found no file or no
  requirement.
- In the whole result of a reply over 2 MB, the lines of the actions that the reply left out count from 1.
- `ivy_rfc(mode="section")`: when the Language Server ended before it gave the model information, the warning says so,
  and that the same call again reads it in the MCP process.
- A SIGTERM, SIGINT or SIGHUP that arrives just as an experiment starts reaches it too. The end of the engine waits
  for such a start, at most a quarter of a second each time it looks, which is twice when the client shuts a Language
  Server down. A start that takes longer is still missed, and that experiment goes on by itself, as after a crash.
- An open document no longer keeps the report of a missing include that is there, nor lacks the report of one that is
  missing, when the include went and returned, or came and went, while its error list was made. The next look at the
  folders corrects the list, also the look after an index build. When an include of an included file came and went,
  its error stays missing until the document's next event.
- The Ivy check after a save, and a verify on a server that could make no staging folder, no longer show "module not
  found" for an include that went and returned while Ivy ran.
- `ivy/showModel` and `ivy/recompileAll` look at the workspace's folders first. They take no test that is gone, and
  Ivy finds a file that has arrived.
- When two verifies of one file overlap, what Ivy said is kept if the file is opened meanwhile, and the list of the
  earlier one is not shown over that of the later one.
- An answer follows the workspace's links once and not once per file: `ivy_analysis(mode="includes")`, `ivy_coverage`,
  `ivy_search` and the answers of the Language Server.
- Each name of a declaration list (`individual a, b : t`) has its own row, sort and arguments in every build of the
  requirement graph and the model. Only the first name had one.
- Where Ivy's parser does not read a file, `instantiate a.i : m` is read as an instance with its whole name, and
  `instantiate m(t), n(t)` as a list of modules.
- A module inside an object of a `...` object keeps the outer object's name, and so do the targets of its
  requirements.
- Where Ivy's parser does not read a file, the target of an assignment is named as the parser names it: a local as
  `loc:x`, a parameter or a returned value as `fml:x`, and a variable of an enclosing object by its whole name. A
  local or a parameter with the name of a state variable no longer counts as a write of it. A name that only an
  included file declares stays as it is written.
- Every target that takes a value of a call (`call x := f`, `(x, y) := f`) counts as assigned, and an assignment to an
  element of a map writes the map. The name that `while x : t := e` declares is no assignment.
- An include into a protocol whose folder is a link that leads out of the workspace is stored, by the link's path
  (`../q/x.ivy`). The build left it out with a warning, so test scopes and staleness missed those files.
- The ids of actions and state variables name a linked protocol by its link (`q/q_send`) and not by the folder it
  leads to, in a stored graph and in a live one.
- In a checkout whose path holds a colon, the stored ids of requirements, the edges and the places of writes no longer
  keep a piece of that path.
- A folder that is excluded by its place below a protocol's link is left out by an MCP server without include paths,
  and by a Language Server's tools before the server has its include resolver. Their walk met the files where the link
  leads and read them. Each file is now named by its place in the workspace, so `ivy_patterns` finds the files of such
  a protocol, and a file met both ways is listed once. An include no longer resolves to a file of such a folder
  either.
- `ivy_readback` no longer says "run ivy_index first" for a protocol that `ivy_index` builds no index of. It says why
  instead: the folder is not searched, or a build finds no `.ivy` file in it. The outcome stays ERROR
  `no_stored_index`.
- In a Language Server a type has its line: hover said `file:0` for it when no row of the index answered, and go to
  definition skipped it. The action Ivy makes from a `before`, `after`, `around` or `implement` body has its line in
  the model too, and the model keeps a node for each. What a module copy declares stands on its `instance` line.
- Two copies of a module below one `instance` line both keep their declarations in a Language Server's model. The id
  of a declaration read by the parser holds its qualified name, as it does in a stored index; only the last copy
  stayed before.
- `ivy/verify` and the refresh of the open documents look at the workspace's folders before they begin. Ivy finds a
  file added since the last look, and a file that came and went leaves no list that found it.
- `ivy/compile` no longer hides added or removed files from the server: what its look at the folders finds is indexed
  or forgotten, as at a document event. It also picks no test file that is gone.
- An include that went and returned while `ivy/verify` ran, or that Ivy missed before the index was built, no longer
  stays shown as missing in an open document.
- When several files go at once and the first is back early, the files that include the others are read again too.
- The error of an included file is shown again when the file went and returned.
- The Ivy check after a save no longer leaves "module not found" for an include that the server finds, when the index
  was built, or a folder was seen to change, while that check ran.
- A file that went and came back between two looks at the folders is no longer dropped from the index.
- The commit guard's refusal shows a command that installs the pins of the content under test when the main checkout
  has other ones. It never names a package that was installed from a folder. A fault that the environment's Python
  writes beside its answer is shown as it is.
- A test run whose JUnit report cannot be read, or holds no test, no longer passes the commit guard. This holds for
  the run that each commit gets as well as for the full tests, and the run's output is kept. A report in an unknown
  encoding is named as the cause, not the guard's settings.
- A `stale_major` index of a protocol in which a build finds no file any more is not loaded and no longer keeps the
  other protocols' stored indexes from being served. When a folder of the protocol cannot be opened, the index is
  loaded as before.
- A sidecar whose server has no resolver yet searches with the folders that the server's own detection excludes, also
  from a PANTHER checkout.
- One warning when an excluded folder exists only in another letter case.
- `ivy_coverage` (stats, matrix, gaps) names in a warning a requirements manifest that cannot be read. `stats` stores
  no baseline from the smaller total, and `diff` answers ERROR `environment_missing` and says that an earlier baseline
  stays. When no manifest can be read in a call without a protocol, `stats` and `matrix` answer ERROR
  `environment_missing` and name each file.
- `ivy_coverage` on a protocol none of whose manifests can be read names each of them also when a folder could not be
  searched, on a scope with no RFC tag, and while such a scope is not yet analysed.
- `ivy_coverage(mode="stats")` on a scope with no RFC tag names a folder that could not be searched for manifests, and
  an unread manifest. Its baseline is stored as before. `diff` on such a scope compares also while a folder or a
  manifest cannot be read, and carries the same warning; for a closed folder it was refused before.
- `ivy_propagation` without a protocol is refused with `no_files_matched` when no file is searched; it said that the
  type was not found. A wrong or missing `change_type` is refused before any file is read, and before a wrong
  `protocol` is named.
- `ivy_search`, every mode of `ivy_visualize` and `ivy_quality(mode="suggestions")` warn when the protocol's folder is
  not searched.
- `ivy_patterns(mode="check")` also names a manifest that could not be read beside one that was.
- When `protocol-testing/` itself is a link, the counts, the gate, `ivy_search` and the symbol search of the Language
  Server know its files by their place in the workspace. The summary finds a protocol's actions there, and names their
  files so too.
- Without a usable stored index, `ivy_visualize(protocol=...)` shows a protocol whose folder is a link. The MCP
  process answered with empty lists.
- A requirements manifest is listed once when one protocol's link leads into the folder of another; it belongs to the
  inner link's protocol.
- `ivy.navigateToInclude` answers with the address the editor has for the file.
- The symbol search no longer shows the symbols of a protocol whose name starts with the active one's (`quic2` for
  `quic`).
- Listing many files of a workspace that holds a link reads the links once (675 files: 119 ms to 5.5 ms).
- The hint on a shadowed declaration names and marks the line of the declaration's keyword. It named a line one too
  high and, for a declaration read from a stored index, stood one line too low. Where hover, go to definition and the
  call hierarchy answer from the semantic model, they now give that line for the actions and modules of a file that a
  Language Server has analysed.
- When a look at the folders has found a file and the file is gone again a moment later, an open file that includes it
  no longer keeps a wrong error list.
- `ivy/verify` answers and shows what Ivy said also when the parse for the server's own list loses the parser lock. An
  open file's list follows by itself.
- `ivy/verify` no longer shows "module ... not found" for an included file that the server's own checks or its last
  list said was missing when Ivy began, and that it finds when the verify ends.
- When the parser lock is busy as a file is removed, the files that include it are read again in the background. They
  kept the removed file's errors until their next event.
- Closing a file ends the background retry of its error list.
- Of two lists of one file that lose the parser lock, the newest change is still shown.
- An MCP app that nothing serves and that is collected no longer holds up the thread that collects it until its
  compiles have ended. Its compiler manager shuts down on a thread of its own, which the exit of the process waits
  for. An app still alive at the exit now has its compiles ended with all they started, also when the process made its
  first finalizer before it imported `multiprocessing`.
- On a disk that ignores letter case, a build asked for `BGP` records the protocol as its folder is named, `bgp`. The
  folder refused that index before.
- `skipped_protocols` gives the whole name of a folder that holds a `(`.
- A parse that was running when a Re-index began no longer writes what it read into the new index. A file that changed
  meanwhile could keep the names and requirement rows of its old text, and its errors could be shown at their old
  lines.
- The search for requirement lists skips, at every depth, the folder names that both walks for `.ivy` files skip:
  `build`, `dist`, `node_modules`, `submodules`, `venv`, `.venv`, `.git`, `.hg`, `.svn`, `__pycache__`, `.tox`,
  `.mypy_cache` and `.pytest_cache`. A copy of a list in such a folder was counted too. A list kept there on purpose
  is no longer read, except by an index build of a protocol whose own folder has such a name. An index stored earlier
  keeps what it holds until it is built again.
- `ivy_manifest` names a folder that it could not search, in every mode: a warning says which folder is closed and
  what to change. `validate` and `staleness` list the folder as not evaluated, and report ERROR `environment_missing`
  instead of VACUOUS when nothing else could be checked. `info` no longer lists its protocol as one without manifests.
  A repeat call after the folder is opened searches again.
- `ivy_manifest(mode="validate")` heads a reply that holds no result with "Nothing checked". It said "All valid".
- The MCP server starts when a protocol folder may not be read.
- The stored index leaves out the requirement lists of an excluded folder also when the protocol's folder is a
  symbolic link that leads outside the workspace. A folder reached through a link is excluded by the link's place in
  the workspace. Naming the place it leads to no longer keeps its lists out of the stored index; it never kept them
  out of the live readers. An index stored earlier keeps what it holds until it is built again.
- An excluded folder may be written in other forms: `./foo`, `foo/`, an absolute path inside the workspace and a path
  that leaves the workspace and comes back now name the same folder as `foo`, for `.ivy` files and for requirement
  lists alike.
- An asyncio task that is lost while the session's event logger is built is logged too. A server that gets a signal
  while it saves its profile (`IVY_LSP_PROFILE`) at its end now ends; its profile can be missing or cut short. In both
  cases the thread waited for itself for ever.
- The engine starts when its log file or its debug trace cannot be opened, as when another user owns
  `/tmp/ivy-lsp.log`. It logs to stderr alone, or runs without the trace, and says so in one warning. Before, it ended
  with `PermissionError`.
- The deep index and the index build read every file themselves when the system refuses a process pool one of its two
  threads ("can't start new thread"). Without the thread that manages the pool, the deep index ended early and the
  index build failed. Without the thread that feeds the pool's queue, both waited for ever on Python 3.11. Either way
  a worker process was left.
- An asyncio task that is lost while the server shows a log line in the editor is logged too. The thread waited for
  itself for ever.
- A finalizer or a lost asyncio task that runs while the configuration is loaded can ask for the configuration. The
  thread waited for itself for ever.
- Two tests no longer fail now and then: one read a queue a step too early, the other asked Python only once to
  collect a returned server. New tests hold the last-resort log paths, the matrix's trivial requirements, a second
  record of the Ivy install, a broken journal's reason and an error three includes away. No behaviour changes.
- The slots for tool calls (`max_concurrent_tools`) now follow a changed limit, and each event loop has its own.
  Before, they were made once per process: a changed limit never reached them, and once a call had waited for a slot
  in one loop, a call that had to wait in another loop failed. Calls that hold or wait for a slot at a change finish
  under the old limit.
- An `ivy_verify` call that is cancelled a second time while its run is being stopped now writes its one
  `verify_result` row (INCOMPLETE `cancelled`), where a call cancelled once writes it. Before, it wrote none.
- A compile inside the server (`ivy_assumptions`, on save, bulk) that times out, is replaced by a newer one or is
  stopped at shutdown is now ended with every process it started: SIGTERM, then SIGKILL after `cancel_grace` (5 s). A
  cancelled `ivy_assumptions` call, or one past its tool budget, now ends its compile too. Before, that compile ran
  on, up to its own limit. A compile also ends when its server is killed. The results and messages of a timeout, a
  newer compile and a shutdown are unchanged.
- A command that is cancelled while it is still starting is now reached by a shutdown of the server.
- A fan-out of `ivy_verify` no longer reports that Ivy crashed when Ivy had rejected the model and a second exception
  followed. This happened when Ivy's error named no file and line. The kept output of the public-action probe now
  opens at the first traceback of the chain, not at the last.
- A client's cancel of a call that the MCP server passed on to the Language Server is passed on too, and a
  verification, compilation or implementation test stops there. A Language Server that answers nothing may still run
  the call: the cancelled call then ends after at most `sidecar_handshake_timeout` (8 s), and one WARNING says so. A
  delegation deadline still leaves the run going, so that a repeat of the call can be answered from it.
- A cancelled call no longer ends the MCP session. The server answered a call that the MCP library had already
  answered.
- A cancelled `ivy_verify`, `ivy_compile` or `ivy_iut_test` is really stopped. The command and the processes it
  started get SIGTERM, a grace (`cancel_grace`, 5 s; `iut_cancel_grace`, 30 s for `panther run`), then SIGKILL.
  Before, they ran on, and a repeat of a cancelled verify could wait 60 s for it. A run past its time limit is ended
  the same way. PANTHER removes the containers of `panther run` within the grace; they run on when it is killed
  before it is done.
- The shutdown sweep no longer waits for itself when its signal arrives while a process is being registered. It also
  kills what is left of a run that is still being stopped when the run's first process has already ended.
- An error in an included file names that file and stands on the document's `include` line that reaches it, directly
  or through other files. This now holds for a missing include, an unclosed block, a syntax error and an unterminated
  back-quote. When the index does not know which include reaches the file, the error stands on the first line.
- After a save, a pull no longer answers with an Ivy error of the older file. `ivy/verify` reads the disk, so beside
  an unsaved fix it reports the old text's error. The store now records whether the file held the document's text: a
  save drops the list when it did not, and a pull still answers with it when it did. When the file did not hold the
  document's text as a verify started and does as it ends, because a save landed, the verify shows none of what its
  run found on the document; its reply still counts them.
- A Python exception whose class is defined inside a function (`f.<locals>.BadError`) is read as an error diagnostic,
  and the detail of an `ivy_crashed` outcome names such a class. One of Ivy's own package reads as Ivy's word on the
  model, no longer as a crash. The outcome contract changed: the plugin's copy must be updated with it.
- `ivy_propagation(mode="serdes")` answers with empty `correlations` for an enum, an alias, a plain type or an
  instance. It refused them as "not found". A name that is no type is still refused, and so is the word `this`.
- A journal rotation that wrote its archive and could not write the journal no longer archives the same rows again on
  a later UTC day. An earlier archive is read only when the age of the journal's rows shows that this can have
  happened; one that cannot be read is passed over with a warning. A rotation with no row left to archive writes no
  archive.
- `bandit -ll -i` reports nothing in the engine. Seven lines carry a comment that skips one named check and gives the
  reason: the default runtime folder and two fallback log files in `/tmp`, and three calls that open an http or https
  address. A new test shows that the RFC fetcher refuses a source with another scheme. No behaviour changes.
- A stored index can no longer make the engine call any function that the file names. Its two pickles may name only
  the 13 classes of the engine that an index can store, the members of the enums among them, and `dict`, `list`,
  `set`, `frozenset`, `OrderedDict` and `defaultdict`. A file that names anything else is treated as an unreadable
  one: it is renamed to `.corrupt-<stamp>`, and a warning says what it asked for. The stored format is unchanged, and
  an index that the engine built still loads, also one written by an early release of Python 3.11.
- Ivy's diagnostics no longer stay on a document that was edited while Ivy ran, on a save or on `ivy/verify`. A
  missing include that a new file mends takes Ivy's error with it, though the document's text did not change.
- After a save or `ivy/verify`, a mistake that the language server and Ivy both report is shown once, by the server's
  own diagnostic. That is a syntax error, a repeated declaration or a missing include on the same line and with the
  same token or name, or an unclosed block. Every other Ivy error stays. The pull answers follow this rule too.
- A journal rotation tried again onto the same day's archive no longer archives a row twice. When the archive was
  written and the journal was not, the next rotation adds only the rows the archive lacks. A row is known by its
  `event_id`, or compared whole when it has none or an empty one.
- An Ivy error printed with no line (`eof.ivy: error: unexpected end of input`, a macro declared twice) now gives a
  diagnostic, with line 0, and the run reads FAIL `diagnostic_error` instead of INCOMPLETE `aborted`. The line must
  start with the name of a `.ivy` file, so a linker error is not read as a fault of the model.
- An Ivy error that names two files, or one file twice (`a.ivy: a.ivy: line 3: error: ...`), gives a diagnostic on the
  last one named. The `file` held both names, so the editor did not show an error of the checked document.
- `error_summary` reads `file: message` for an error that has a file and no line.
- `ivy_workflow_state` names a `.panther-ivy` folder that it may not write in, with the remedy, before anything is
  written. `set`, `append_journal`, `set_build`, `clear` over a flag, and `record` when it had to make a file ended in
  an internal error; `dossier` could answer success with a location that did not exist. Calls that worked there, such
  as a note on a ticket or an export into a `dossiers` folder that may be written in, are now refused too. `dossier`
  also refuses a `dossiers` folder that is broken or closed.
- `get`, `get_build`, `get_journal` and `standing` refuse a home or a `.panther-ivy` that may not be entered, and a
  `.panther-ivy` that is a file or a link to nothing, and name that folder with the remedy. `get` and `get_build`
  answered "no workflow" and "no build". A home without the folder reads as before.
- A record act checks its folder, and each record file it writes again, before its first write: a broken or closed
  folder and a file with an immutable flag are named with the remedy. An act that writes a record again in such a
  folder no longer calls that record unreadable. `withdraw` no longer leaves a ticket closed on a withdrawn
  determination because the ticket's file is locked.
- A null `claim` and a null `closed_at` count as absent. A `claim` that is no mapping, and an empty or false
  `closed_at`, are refused by the act and never replaced; before, `claim` and `release` ended in an internal error.
- The standing report and the dossier say that the store was not counted, and name the folder to open, when
  `preserved` or a folder in it is closed. They ended in an internal error, or counted 0 bytes for a folder that may
  be listed and not entered.
- `ivy_manifest` reports a manifest whose root is no mapping, an empty file included, as `unreadable` in staleness,
  and refresh names it. It read `no_metadata`. When no manifest could be measured, the outcome is then ERROR
  `environment_missing` with the cause, no longer VACUOUS `no_obligations`.
- `ivy_verify`, `ivy_compile`, `ivy_model_info` and the editor read an error Ivy prints with its line in brackets,
  `file.ivy(4): error: ...`, as it does for most syntax errors and most repeated declarations. `ivy_verify` and
  `ivy_compile` now give a diagnostic at its file and line and answer FAIL `diagnostic_error`, as for an error in the
  other form. Before, they gave no diagnostic and answered INCOMPLETE `aborted`, which asks for a retry. A repeat
  `ivy_verify` of the unchanged file is answered from the stored result.
- A home whose `.panther-ivy` is a file, a link to a file or a link that leads nowhere is named in a refusal by every
  write, the Standing report and the dossier of `ivy_workflow_state`. Before, some ended in an uncaught error, and the
  dossier named a folder that did not exist. Over a file or a dangling link a Standing report was a success with three
  warnings, and over a link to itself an error; it is now a refusal. A stored-output folder (`preserved`) that links
  to itself no longer ends a Standing report in an error.
- `open_ticket`, `withdraw` and a `determine` with gaps check that the tickets folder can take a ticket before they
  write anything. Before, `open_ticket` and such a `determine` ended in an internal error over a folder that was
  broken or could not be written to, and `withdraw` over a read-only one. `determine` and `withdraw` had by then
  written the determination.
- Only a `close` that is a mapping closes a ticket, for every act of `record` as for the reports. `claim`, `release`,
  `close_effort` and the check of a ticket's blockers took a null or a text `close` for one. The `close` act closes a
  ticket whose `close` is null, and refuses one that holds a text or any other value, which it keeps; both ended in an
  internal error.
- `ivy_manifest(mode="staleness")` gives a manifest it cannot read the status `unreadable`, not `no_metadata`, and
  counts it as not measured: with no manifest measured the outcome is ERROR `environment_missing`, where it was
  VACUOUS `no_obligations`. `mode="refresh"` names such a manifest in a new `warnings` list, in the text reply too.
- `ivy_search`, `ivy_analysis(mode="scope")`, `ivy_model_info` and the coverage hints of `ivy_diagnostics` say that a
  deep index ended early when a Re-index starts while they read the graph. They looked only after the graph.
- `close_effort` refuses, naming what it could not read, when the tickets folder or a ticket of the home cannot be
  read; it closed the effort before. An effort of a home with no tickets folder still closes. `withdraw` refuses when
  the tickets folder cannot be listed, and writes nothing; it warns with the names of the ticket files it cannot use.
  An act on a record behind a link that leads nowhere says it is unreadable, not that the home has no such record.
- A standing report or a dossier asked for an effort that cannot be read says so, not "no effort". Both now tell a
  record folder that could not be listed from one unreadable record: the standing report's `counts.unreadable` counts
  record files only and the new `counts.unreadable_folders` counts folders; the dossier names each such folder.
- A journal nested too deep for YAML to write back is moved aside at the next write, with a warning, and the new row
  starts a fresh journal; every append to it failed before. A read still shows it until then. A new row that is too
  deep itself still fails, and the journal stays. A rotation that meets a row or a day's archive nested that deep is
  skipped with a warning and changes neither file.
- A `.panther-ivy` link that leads nowhere gives `set`, `clear`, `set_build`, `append_journal` and `record` a refusal
  that names the link, in place of an uncaught error. `set_build` refuses in the same way over a `build-state.yaml`
  link that leads nowhere; before, it replaced the link, and with it the only way to the hand-kept blocks.
- `ivy_coverage` and `ivy_rfc(mode="section")` still give the `deep_index_ended_early` note when a Re-index starts
  after they have read the graph. `ivy_manifest(mode="staleness")` gives the load error of a manifest it could not
  read, where it said "No metadata section; cannot check staleness."
- The readers of the workflow files, the records, the requirement manifests, the pattern catalog and `.ivy-lsp.yaml`
  treat a value YAML cannot build (`!!bool x`, an empty `!!int`) and very deep nesting as broken YAML. Before, most
  calls failed with an internal error, an active-workflow file with such a value could be neither replaced nor
  cleared, and the server did not start with such a `.ivy-lsp.yaml`. A record or a manifest that is not UTF-8 or holds
  an impossible date is now also left out as unreadable.
- One requirement manifest that is not UTF-8, is nested too deeply or holds a value YAML cannot build, such as an
  impossible date, no longer costs the requirement graph the entries of the readable ones. A graph built from the
  sources was lost; a stored one had no RFC entry.
- When one of these readers says why it cannot read such a file, or one that is not UTF-8, the reason starts with the
  kind of the error (`KeyError: 'perhaps'`). The reasons for broken YAML and for a file that cannot be opened keep
  their text.
- `ivy_workflow_state` says that it cannot read a journal behind a link that leads nowhere, on the file or its folder,
  or one it cannot reach; both read as an empty journal. An append moves a link on the journal itself aside, as it
  moves a journal with broken YAML. Such a link in place of the day's archive stops rotation with a warning.
- The standing report and the dossier warn when a record folder is a file, a link that leads nowhere, or cannot be
  listed. The first two read as no records.
- `ivy_rfc` says under a section's model information that the deep index ended early, in the line `ivy_model_info`
  prints, when the section lists a requirement or a test is read.
- `ivy_coverage`, `ivy_diagnostics` and `ivy_analysis` in scope mode say in their text when the deep index they read
  ended early, in the line `ivy_model_info` prints. They only had it in the raw JSON.
- `ivy_search` prints that line first. It printed the raw field after the results, where a long reply was cut.
- `ivy_workflow_state` treats a journal that is not UTF-8, or that holds a date or number that cannot be built, as it
  treats one with broken YAML: a write moves it aside and starts a fresh one, `get_journal` names the error, and an
  archive is left as it is. Before, the call failed with an internal error.
- A build state or an active-workflow file with such a fault is also treated as one with broken YAML. `get_build`
  shows no build and `set_build` refuses to write over it. The workflow file reads as no active workflow: `set` writes
  over it, `clear` removes it, and every other action leaves it as it is.
- The journal, the build state and the active-workflow file are read as UTF-8 whatever the locale.
- A log call whose arguments do not fit its text no longer raises into the code that logged when the editor's log
  handler is installed. The handler reports it on stderr as Python's own handlers do.
- When the editor cannot be sent a log message, one line on stderr names the error and the message. Later messages are
  still sent, except after a failed write, which means that the client is gone. Before, any error ended them all and
  the line did not name it.
- `ivy_model_info` names the file it ran on and the file asked for when it was sent to an enclosing test entry
  point or verification harness, also when the run failed. A call that was not redirected names no other file.
- `ivy_model_info` says when the deep index in which its redirect was looked up ended early, and how many files that
  index re-read, whether or not the call was redirected.
- The editor's log shows a message once in a period and hides its repeats. The filter meant to do so saw almost none.
  The period is shared by all messages and ends at the first one shown a minute or more after it began. That one
  ends with a note such as `[hidden: "parser busy" repeated 4 times]`. The log file keeps every record.
- With tracing on, a tool call no longer fails because the text of its result, input or error cannot be made.
- `extract_requirements_light` and `extract_exports_imports_light` use the regular expressions where Ivy cannot
  be imported, instead of raising ImportError.
- When the size limit cut the rows of `ivy_visualize(mode="summary")`, the rows it kept showed a line one too high.
- pygls 3 is not installed: the two repairs of pygls exist for 2.x only.
- Two repairs of pygls apply to every 2.x version; they were off on any version but 2.0. A late response to a
  cancelled request is ignored: it no longer logs a traceback or shows "Error in server". A write the client can no
  longer read stops the background work and logs one INFO line that names the error, where it could log almost 200
  tracebacks. When only the server's output is lost, the server now runs until its input closes or its parent
  process ends.
- Each repair first checks the pygls methods it relies on. When one looks different, the repair is not applied and a
  warning names the difference.
- A full build under `force_tier` 2 or 3 records the tier it used, `lexer` or `regex`, in the manifest and in the
  summary, not `ast`.
- Such a build no longer replaces a fully parsed index without a word: it is refused, and the message names the
  setting. `ivy_index` then adds no shell command. The label and the rows a build reads come from one reading of the
  setting, taken in the process that builds: a later edit of `.ivy-lsp.yaml` changes neither; the process reads the
  file again at a restart or for a new session.
- Under `force_tier` 2 or 3 the model build records files as `not_attempted`, with the setting, not as parse errors.
- The includers of a file that has just appeared are found by name until such a pass has completed: after one that
  was overtaken or failed, the file's next save searches by name again, and so does its next open, even with the file
  unchanged. While such a pass runs or waits for a retry, or another open or save of the file is under way, an open
  publishes at once and leaves it alone, provided the index already holds the file's text and its analysis. Before, a
  save ran the ordinary pass, which reads the include graph and could miss them all.
- The pass by name of a file that has just appeared is retried in the background when it loses the parser lock, with
  the delays and the limit of the ordinary pass. It also runs when a retry of the new file's own re-index lands. A
  waiting retry starts no pass once the file is deleted or a newer event re-indexes it. Before, both waited for the
  file's next open or save.
- The brace matcher and the comment filter behind requirement and call extraction step over an Ivy quoted symbol: a
  brace, `#` or `<<<` inside quotes no longer ends a body or hides the code after it.
- The structural lint no longer reports an empty `after init` block written in a comment, native code or quotes, and a
  quoted "after init" no longer hides a missing initialisation. A block that holds only a comment is still not empty.
  An empty block is now reported below a commented-out header, or with a comment or native code before its `{`.
- A run refused because Ivy was missing no longer has an empty message when Ivy is back a moment later.
- The test that a requirement's tier does not depend on the number of test files now runs the deep index.
- `subsystem_levels` (`IVY_LSP_SUBSYSTEM_LEVELS`) sets the log level of a subsystem's loggers when a server starts.
  It reached none before. It wins over the `ivy_lsp` level; `tools` now names `ivy_lsp.mcp.tools`.
- A handler keeps its own level: a DEBUG subsystem's lines reach the log file, not stderr. Worker processes and the
  `index` and `detect` commands do not apply the setting. An unknown subsystem or level is skipped with a WARNING.
- The health workspace-context tests pass after the session-observability tests on the same worker.
  That file switched the debug tracer on and never off; its fixture now calls the new `reset_tracer`.
- The structural lint counts no brace inside an Ivy quoted symbol (`"}"`), and a `#` or `<<<` inside quotes no longer
  hides the code after it from the lint, the duplicate-include check, RFC annotations and the code shown for them,
  or the read-back input.
  Only the brace counts and the searches for an `after init` header leave quoted text out: every other scan reads it,
  so words after such a mark inside the quotes now count as text. As in Ivy's lexer, a quoted symbol ends on its line
  and a backslash escapes nothing.
- The four end-to-end propagation tests run. Their fixture looked for the MiniP corpus inside a git worktree of this
  repository, which never holds it, so they skipped every time. It now copies the real corpus to a temporary folder.
- A server that starts from the stored indexes gives `ivy_search` its RFC descriptions, and `ivy_coverage` the RFC
  requirements no assertion covers. The requirement graph merged from those indexes now loads the RFC manifests and
  gets its `COVERS` edges, as a graph built from the sources does; it held no RFC entry before. Both routes run one
  step, which logs how many RFC requirements it loaded. An error while the manifests are read costs the stored
  graph only its RFC entries, with a warning.
- `ivy_iut_test` refuses an empty `test_name` when `config_path` names your own configuration, as it already did
  without one: "test_name is required", before anything starts. The empty name was written over the test named in that
  file, so PANTHER would have been asked to compile `.ivy`.

- A **plain object's body in a module's body** (`module arr(dom,rng) = { object y = { action push ... } }`, or
  `isolate y = {`) is read, in each copy, by the names its own body declares, so the stored build gives the same
  `CALLS` edges as the live build. Ivy's parser hands a plain body the dictionary of those names alone, a name
  declared further down in it included; a `...` continuation of the object adds its names only afterwards, wherever
  it is written, so a call in the plain body to a name only a continuation declares reaches that name's declaration
  in a scope around the object (with none, Ivy rejects the file). The stored build's copy step read every child of
  the copy's `y` row as `y`'s member, and Tier 1 files a continuation's names under that row: it gave such a call an
  edge to the continuation's member, and credited a monitor (`before later`) and typed a local the same wrong way.
  A plain body whose own-level names the text decides is read by those names at every level, the object continued at
  its level (after it or before it, in a `specification` section or around one), in the continuation of an object
  around it, in the module that copies its module, by a copied module, after another body on one line, or outside
  the module. A `...` continuation written in a plain body, of an object that body does not declare, keeps Ivy's
  names for its members. Where the text does not decide the body's own names (a declaration the copy step does not
  name, a one-line body, an `instantiate` of a module whose names are undecided, among others) and a continuation of
  the object is declared at the body's level, the body gives no edge rather than a guessed one, nor does anything
  written in it. An undecided body with no continuation of its object declared at its level is read from its row's
  children: where its object is continued elsewhere, a call in it to a name only that continuation declares gets the
  continuation's member on the stored build alone. A plain object at a file's top level, outside any module, is not
  read this way. In the corpus the stored model is unchanged, so the format stays 29.
- A requirement in an **instance, object or isolate with parameters** (`instance foo(X:s) : m(X)`, `object ob(x:s)`)
  stores the same **formula text** on every build. Ivy's parser numbers an unlabelled `require`, `ensure`, `assume`,
  `assert` or loop invariant from one process-wide counter, and under such a name prints the label with the parameters
  (`[foo.asrt2(X:s)] …`). The extractor reads the label's name from the parsed formula and leaves a counter label out
  whether or not a parameter list follows it. A text pattern that expected `]` right after the digits kept such a
  label, so one file parsed three times in one process stored `asrt2`, `asrt4` and `asrt6`. The same reading leaves out
  a counter label under a quoted object name (`object "q r"`), which the pattern kept, and stores whole a label the
  user writes with a bracket subscript, or under a path that holds a dotted one (`require [x[a.asrt3]] …`,
  `[av[o.asrt3].my_check] …`), which the pattern cut part-way (`] p('1')`). A label the user wrote stays, with its
  parameter list (`[foo.my_check(X:s)] …`); one spelled like the counter's (`[asrt7]`) reads as the counter's, with or
  without a parameter list. With the label gone such a requirement reads like any other: a `require false` draws the
  dead-guard hint, a `require true` reads as trivial, its class and its READS edges follow no name of the label's
  path, and its read-back witness hash is one value. A field read on the parameter is stored as Ivy's text
  (`p(X:s.'f')`). No stored text of the six protocols changes (none of their 7,526 holds a label) and the index format
  is unchanged. A stored index of another workspace takes the new text at its next build.
- A **dotted copy written in a module's body** (`module arr(dom,rng) = { instance w.d : inner(rng) }`, with `object
  w` declared elsewhere, copied by `instantiate arr(pos,byte)` or `instance tdata : arr(pos,byte)`, at the file's top
  level, inside an object or inside a continuation) gives the stored build the live build's `CALLS` edges. Ivy places
  such a copy under the object its dotted name resolves to from where the `instance` line is written (`w.d`;
  `tdata.w.d` when the module declares its own `w`; the argument when the first part is a module parameter), not
  under the copy's name. Where the copy's own rows hold no row of that name, the stored build's copy step reads the
  copy by the names its module declares, at every level of the copy: those names are its members, and its rows are
  the children of that object, on the copy's line, that carry them. A member that another declaration of the same
  object holds is never the copy's. A level whose names the copy step cannot read whole (a `type`, `individual`,
  `variant`, bodiless-action or dotted declaration among them), and an action whose formals differ from a same-named
  action that another declaration of the object holds, give no edge rather than a guessed one. In the corpus the
  stored model is unchanged, so the format stays 28.
- A **`...` continuation object written in a module's body** (`module arr(dom,rng) = { object y = { ... action
  push ... } }`, copied by `instance a : arr(pos,byte)` or `instantiate arr(pos,byte)`, at the file's top level or
  inside an object or another continuation) now gives the stored build the same `CALLS` edges as the live build.
  Ivy's parser declares no object for such a continuation: its body's names are `y.<name>`, under the copy's name
  only when the module's level declares `y` plainly, and a name written in it is `y`'s member only when its own body,
  or a plain declaration of `y` read before it at that level (an `object y = {` body, or a copy of a module declaring
  `y` plainly), declares it, with the continuations of `y` between them. The stored build's copy step reads the copy
  line's rows and the module's text that way, instead of reading the continuation as its level's plain object, which
  resolved a call to a member that only a later continuation, a later plain `y` or a later `instantiate` declares, or
  across a `specification`, `implementation` or `private` section block (a dictionary of its own). Where the text does
  not decide the members (an `include` in the module's body, another header naming `y`, a declaration the copy step
  does not name, sections inside sections, a continuation nested in one that takes a plain declaration's names, or a
  `global { ... }` block at the level while the engine's lexer reserves `global`), the continuation gives no edge
  rather than a guessed one. The module's file is lexed once, shared with the copies' own reading of it, and a file
  whose code holds no `...` is never lexed. In the corpus the stored model is unchanged, so the format stays 27.
- A **module copy written inside a `...` continuation object** (`object frame = { ...` holding `instance tdata :
  arr(pos,byte)` or `instantiate arr(pos,byte)`) now gives the stored build the same `CALLS` edges as the live build.
  Ivy declares no object for a continuation, so the copy's rows carry the object's name at the file's top level; the
  stored build's copy step now finds them, reads the continuation body as a scope of the copy, and takes the members
  of the continued object's plain declaration from the copy file's include closure, as Ivy merges it. Where that
  membership cannot be decided (bodies of the object in more than one file of the closure, an `include` after the
  continuation, a header of the object no body accounts for, or an unread closure file holding one), the copy gives
  no edges rather than a guessed one. `build_semantic_model` now collects every file's include lines and builds each
  file's include closure on first use. In the corpus, six such copies (in quic's, apt's and coap's
  `tls_protocol.ivy`) are now read and add no edge: the stored model is unchanged, so the format stays 27.
- A **module copy's action rows** in a protocol file (`instance tdata : arr(pos,byte)`, `instantiate m(this)`,
  or a copy of a module from an included file) now sit on the copy's instantiating statement's line, where Ivy
  places every declaration of the copy, instead of on the module's own member line or on an earlier action of the
  same name anywhere in the file, which captured them. The rule is the one the library path already used
  (`_place_at_instantiation`); a call made in a copy's body names the copy's line as its caller's line, so `CALLS`
  edges still leave the copy's own node; a nested copy sits on the outermost `instance` line. A copy's
  declarations that Ivy locates at that line keep Ivy's names (the enclosing objects around the line do not
  requalify them); the action Ivy makes of a copy's monitor body has no location of its own and is read as any
  monitor body is. The regex path gives a row on a line that opens with an `instance` or `instantiate`
  statement no body, so a moved row never claims a following brace no row owns. The outline, hover, definition
  and call hierarchy now list each copy at its own line. In the corpus: 56 rows move (quic 32, apt 24): in four
  quic shims, `prot.bytes_to_cid` and `prot.cid_to_tls_id` from the file's own same-named actions onto
  `instance prot`'s line, and each `instantiate trans_params_ops` copy's `set`, in quic's and apt's
  `quic_transport_parameters.ivy`, from `object transport_parameter`'s own `action set` onto its `instantiate`
  line; no row is added or dropped, the stored `CALLS` are unchanged, and the stored and the live build give
  the same set on every protocol. The stored index moves to format 25: an index stored at 24 holds the old
  lines, so the engine refuses it until a build rebuilds it.
- Hover, call hierarchy, definition and implementation answer at a `set` again. A reserved word is
  now one Ivy's lexer reserves at the language version the engine reads every file at (1.7, 102
  words), read once from Ivy inside `LexerVersion`. It was Ivy's default table `all_reserved` (120
  words), which no parse of a `#lang ivy1.2`-or-later file uses, so a `….set(…)` call on an array
  answered nothing at 64 hover and 63 definition sites of the stored indexes. Completion's keyword
  items read the same table, so the 18 words 1.7 frees (`set`, `field`, `for`, `state`, `null`,
  `match` and twelve more) are no longer offered as keywords, and its 110-word fallback list for an
  engine without Ivy is gone. One constant, `ENGINE_LANGUAGE_VERSION`, names the version the parser
  session pins and the tokenizer lexes at. A read that finds Ivy's default table, which another
  thread's `LexerVersion` exit restores, is taken again, three times at most.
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
  the graph by the same rule.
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
  freshness, with no "cannot be computed" warning, no lookup of read-backs and no baseline; an
  analysed scope with no RFC tag is still VACUOUS `empty_scope`, and a scope in the window with
  no tag analysed yet still INCOMPLETE `still_computing`. `matrix`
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
- `ivy_readback`'s record and report, and the warning on read-backs of
  `ivy_coverage(mode="stats")`, say why no read-back index was consulted where a server's tools
  hold no stored-index context, and advise no `ivy_index` there. Such a tool context is now refused
  before any protocol is resolved, whatever `protocol=` says, with a new ERROR `no_stored_index`
  whose message, which is also its outcome's detail, names the cause: in an MCP process whose stored-index load failed, that the load failed, with its
  error, and to restart the MCP server; in any other context holding none, that no stored-index
  load was started. Before, such a call answered `No protocol resolved` with no protocol named, or
  `No loaded index for protocol '<p>'; run ivy_index first.` with one, both typed ERROR
  `internal_error`, and `ivy_index` reloads nothing there. A loaded context with no stored index
  for the named protocol keeps its text, true there, now typed `no_stored_index`; `No protocol
  resolved` and the loading answer are unchanged. The warning of `stats` carries the new texts; the
  outcome is still computed from tag coverage. The reason joins the outcome contract's ERROR set,
  neither partial nor cacheable, with the next action `fix_environment` as for every ERROR, and the journal's
  outcome reasons. `CONTEXT.md` gains **Read-back**.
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
  in an included file names that file;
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
- A linked `.ivy` file or protocol folder is one file after a start from the stored index too. A save gave it a second
  place, so a removed symbol stayed and a kept one was listed twice. No index needs a rebuild.
- `ivy_quality`, `ivy_workspace`, `ivy_status`, `ivy_analysis`, `ivy_search`, `ivy_manifest` and `ivy_coverage` find
  the files and requirement manifests of a protocol whose folder is a link. They counted none, or found no file. When
  the link leads out of the workspace, a call that names such a file is still refused, and so is
  `ivy_coverage(protocol=...)`. An excluded folder is recognised below a link by its place in the workspace.
- With the group of such a protocol active, `ivy_rfc(mode="section")` adds the model information; it was withheld, and
  still is when the link leads out of the workspace. The hint on a shadowed declaration no longer takes two protocols
  whose folders are links for one.
- An include by the name of a link to a `.ivy` file is found from any folder of its layer and of the layers that
  depend on it; without layers, from any folder.
- Go to definition and implementation, references, rename, the call hierarchy and the symbol search answer with the
  address the editor uses when the workspace or a protocol's folder is a link, so no file opens twice. The errors of a
  removed file are cleared at that address too.
- `ivy_coverage`, `ivy_readback`, `ivy_rfc`, `ivy_quality`, `ivy_patterns(mode="check")` and the summary of
  `ivy_visualize` name a folder that could not be searched for requirement manifests. When no requirement was read,
  the matrix and the statistics of coverage answer ERROR `environment_missing`. With such a folder `diff` compares
  nothing and `stats` stores no baseline, except on a scope without RFC tags. A manifest that cannot be read is no
  longer called a fact about the protocol.
- A protocol whose folder is excluded or skipped by its name is said to be so; it read as one without a manifest.
  `ivy_manifest(mode="info")` no longer lists a protocol that has a manifest under `protocols_without_manifests`.
- A repeat call sees a change of permissions. A manifest that was closed and then opened kept its old answer of no
  requirement, for up to 15 minutes.
- An error list of an open document no longer stays in the place of a newer one. An open, a save, an edit, a verify, a
  refresh and the pass over a saved file's includers now follow one order when files change meanwhile. What Ivy said
  of a text does not show on another text of a document that was closed and opened again.
- An error list whose parse lost the parser lock is made later in the background, in at most three tries, but not the
  list of a verify. It was missing until the next event.
- A document closed or edited while the server looks at the folders for its open or save gets no list of the old text.
- Many files that come or go at once cost each open document with unsaved text one parse, not one parse per file.
- `ivy/setActiveTest` with an empty `testFile` says that it is empty. It named the server's current folder as an
  unknown test.
- The server no longer hangs when a lost asyncio task is logged while the configuration is loaded or the session
  logger is built, and another thread logs at that moment. Neither is built with a lock held now.
- An abandoned tool call or verify can be collected on any thread, and so can the app that owns the compiler manager
  on a thread that is inside the manager. Their end asked for a lock that the thread already held.
- A check, a compile, a show or a probe that the engine runs now ends when its server dies, `kill -9` included (not on
  Windows), and what it started ends with it. It ran on before, because only the server kept its time limit. The runs
  of a fan-out are covered; the experiment that `ivy_iut_test` starts is not. An Ivy run, and the experiment of
  `ivy_iut_test`, no longer read the server's own standard input.
- When the engine itself ends during a delegated call, the message says so: the call has no result, and the same call
  again runs it from the start. It offered the result of a run that was gone. For `ivy_iut_test` it says that the
  experiment may still run and to look for it first; its status and `recoverable` are unchanged.
- An `ivy_verify` or `ivy_compile` run that ended before any of its output arrived says so in `preserved_output`. It
  said nothing, blamed an older server or named an empty file. A call of `ivy_verify`, `ivy_compile`, `ivy_coverage`
  or `ivy_iut_test` that ran out of time, was cancelled or failed says that it ended before it had a whole output;
  when only its reply failed, it names what the run kept.
- A tool that fails with Python's `RuntimeError`, or with a `RecursionError`, now answers with an outcome, ERROR
  `internal_error`, as after any other exception. The MCP library worded that reply before, and it opened with no
  outcome. The failure is also counted in the server's error count and logged.
- A run whose traceback holds an error of Ivy's behind an indentation, a prefix or the margin of an exception group
  reads FAIL, as the same traceback without them does. It read ERROR `ivy_crashed`. A word such as `OK` between two
  frames is no longer named as the exception, and the kept output of a run keeps the indentation of its first line.
- One isolate no longer ends the public-action probe of a fan-out. When Ivy dies or exits as the probe builds an
  isolate, or leaves a line unfinished there, the other isolates are still checked. `ivy_verify(fan_out=True,
  isolate=...)` of an isolate that Ivy died on, or exited on with no error printed, reads ERROR `ivy_crashed`; of one
  for which Ivy printed an error and exited, FAIL `diagnostic_error`.

### Removed
- Eleven function parameters whose value nothing used, with the arguments passed for them.
  `extract_requirements_light` and `extract_requirements_lexer` no longer take `known_state_vars`, and
  `compute_rename` and `compute_signature_help` no longer take `filepath`. No result changes.
- The test scope's compile-result store, which nothing had written since `ivy/compileTest` went. The graph's format
  number is unchanged: a graph stored before still loads and answers the same.
- `GraphSnapshot.get_coverage_stats` and four requirement-graph queries no product code called, with their cache:
  `get_properties_depending_on_axiom`, `get_active_requirements_for_file`, `get_impact_of_state_var_change` and
  `get_all_requirements_in_file`.
- The outcome contract's `next_action` table and function, which nothing read; each status and reason stands alone.
- `default_outcome` no longer reads a `cancelled` flag, and `compute_coverage_outcome` no longer reads a
  `model_not_ready` flag or `success: false`: no caller passed them. The reason `model_not_ready` stays, read
  from the model's state. No tool's reply changes.
- `ivy_verify`'s formatter no longer derives a status from `success` when a result has no outcome.
- The journal's `verify_result` statuses no longer include `NOT_RUN`; such a row is warned about and written.
- `get_active_pids` is gone from `ivy_lsp/infra/utils/async_subprocess.py`: nothing called it. The exit path's
  `kill_all_registered` reads the registry of running subprocesses itself and is unchanged. The function's entry in
  the dead-code whitelist goes with it.
- `DiagnosticCache.all_uris` is gone. Nothing in the engine called it; only tests did. The test of concurrent
  updates now reads every stored document back and checks that it holds its own diagnostics, not only how many
  documents are stored. No behaviour changes.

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

### Security
- What a record says is never an option of git. A determination, a ticket or an effort can hold a commit and a path
  that someone else wrote, and both reached git's command line: a commit such as `--output=<file>` made git write that
  file as soon as the record was read. Now a commit is 4 to 64 hexadecimal digits, so the name of a branch or a tag is
  not taken, and git gets it behind the end of its options. Git also does not use a bare repository embedded in the
  workspace, whose settings could name a program, and starts no file-system monitor. The workspace's own `.git` folder
  is trusted as git trusts it: `git clone` brings no settings along, but a workspace that you receive together with
  its `.git` folder, as in an archive, can name a filter there that git runs. A `GIT_DIR` in the environment, as git
  sets it for a hook, no longer has git answer for another repository. Reading a file at a commit needs git 2.24 or
  later.
- A record reads no private file outside the workspace. An absolute path, a path with `..` and a symbolic link that
  leads out are refused with the reason, so a dossier can no longer copy such a file. The engine still reads Ivy's
  standard library, a folder that the environment variable `IVY_LSP_INCLUDE_PATHS` names, and a file beside the
  workspace that the repository around it tracks. A link in place of a protocol's folder, or of `protocol-testing/`,
  is followed when the user made it; one that the workspace's repository holds is not, whatever form its name is
  written in. A worktree and a submodule are read as before. No file below a `.git` folder is read, as its settings
  can hold an access token.
- No process of the engine runs code that lies in the workspace. Ivy, the deep compile and the workers of an index were
  started with the folder of the model, or the one that the server was started in, first among the places for Python's
  modules. A repository with a file such as `signal.py` or `yaml.py` there had it run when a model was opened, checked
  or shown. Z3 looked for its library in that folder too, so a file with the library's name ran as well. Now every such
  process gets `PYTHONSAFEPATH`, Z3 is told where its own library is, and the server drops the start folder from its
  path. What Python loads before the engine's first line is beyond it: start it with the installed command `ivy_lsp`, or
  with `python -P -m ivy_lsp`, which the README and the tools now name.
- A dossier holds the text of every file its records name, and that can be any other file in the workspace, such as
  `.env`. Read a dossier before you share it.
- Below `.ivy-index` and `.panther-ivy` the engine writes, removes and reads nothing through a link that leads out of
  that folder. A repository could hold such a link in place of one of the two, or of a file or folder in it, and a
  build or a record then changed the folder behind it. Now the step is refused, and the text names the link. If you
  linked one of these two folders to another place yourself, replace the link by the folder.
- The workspace's repository can also hold a link in place of a protocol's folder, or of `protocol-testing/`, that
  leads out of the workspace. The engine stores nothing behind such a link, and takes no record from there. Models,
  requirement manifests and the protocol's `.ivyworkspace` marker behind it are still read, as is a model file that is
  itself a link. A link that you made yourself is followed as before, wherever it ends.
- A link that the repository holds in place of `.observability`, or of its folder `sessions`, is not followed out of the
  workspace: the session's records go to the runtime folder, and a line on standard error says so. Nor is a question of
  another session read through a link that the repository holds in place of that session's folder or of its questions
  file, when the link leads out of the workspace.
- A record with a YAML alias is refused: a few hundred bytes of them could fill the memory when the record is printed.
- The workspace's `.ivy-lsp.yaml` names no place that the engine writes to or takes its own files from. `cache_dir`,
  `runtime_dir`, `debug_log_path`, `observability_dir`, `rfc_cache_dir` and `rfc_local_dir` are read from the
  environment alone, and in the file they are refused with a warning. With `debug_log` and `debug_log_path` the file
  could have the engine append to any file of the user.
- The `workspace_root_offset` of a marker may not lead out of the marker's repository. A submodule may name a folder
  of the repository that holds it; a worktree and a clone with a separate git folder may not. A marker in no
  repository is not limited. A repository that is cloned under the name `protocol-testing` does not make the folder
  around it the root.
- A file whose name has a character other than letters, digits and `_ - . , + @ %` is not compiled, and the reply says
  to rename it: Ivy starts the C++ compiler through a shell. The name of the file that a link leads to counts too.
- A stored index can no longer change a class of the server. A file that sets an attribute of a class it names, or of
  an enum's member, is refused and set aside as `.corrupt-<time>`, and the class is put back; the change lasted until
  the server stopped. A file that holds another object than its name says is refused in the same way.
- Another user of the machine can no longer steer a server through a shared runtime or temporary folder, `/tmp` by
  default. There the engine used files with names that anyone can foresee: a planted port file sent a session's calls
  to that user's server, and a planted link made the engine write over the file it led to, or add its log to it. The
  session id file and the port files are read only when they are the user's own and no link, and a session id is a plain
  name. A file with a second name is not read, since another user could bring back an old one so. A port file is
  written as a new file that takes the name's place. The logs that the engine itself names in such a
  folder are opened only when they are the user's own; with a planted one, the server logs to standard error alone and
  the debug trace stays off. Where another user holds the folder `ivy-observability-<user id>`, or a link stands in its
  place, the session's records go to `panther-ivy-plugin/observability/` in Claude Code's own folder, the same folder
  that the plugin uses when it meets a planted name; `IVY_OBSERVABILITY_DIR` names another one. On a computer that you
  share with other users, set `IVY_LSP_RUNTIME_DIR` to a folder that only you can open.
- A folder that every user may write to, such as `/tmp`, is no workspace root and no PANTHER root when the engine finds
  it by itself or is led to it by `IVY_LSP_WORKSPACE_HINT`, and a marker, a plugin or a program `.venv/bin/panther` that
  another user put there is not used. That holds for all that lies below another user's folder in such a folder, also
  when that folder itself is closed. No marker of another user there excludes a folder. A warning names a workspace that
  is passed over.
  - A real folder that root owns counts like your own, since no other user can normally make one: your checkout in
    a project's folder that root made on an open disk is used. A link or a file of root's in an open folder does not count. An
    administrator's checkout in folders that only the administrator may write to is used as before.
  - The folder that you start the engine in can still be the root although it is open to all. If you do not name it, the
    models there are read, but the marker in that folder itself is not used, not even your own, so nothing that it
    excludes is left out.
  - The models in a workspace that you start in or name are still read, with the layers of each protocol's own marker,
    also when another user made them.
  - Some disks show every folder as open to all, such as Windows disks under WSL: name the root in `IVY_WORKSPACE_ROOT`
    or `--workspace` there. It is then used, and so are PANTHER's folder above it and a folder below it. The marker of
    the root and the program are used as long as they and the folders on the way to them are your own, or real folders
    of root's.
  - A link of another user on a path that you name, or that you start in, is followed, and only the place that it leads
    to is asked. So find out who owns such a path before you use it.

## [0.13.0] - 2026-12-29 — Phase 1 Diagnostic IR Migration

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
