# ivy-lsp

The Ivy language server and MCP engine. This file is the canonical glossary of the engine's domain:
when a term here conflicts with wording in a docstring, a comment, the README or the docs, this file
wins and the other should be corrected. The plugin that drives the engine keeps its own glossary,
and a term defined there keeps its meaning there.

It currently covers what a protocol and a system model are, and how a declaration inside a body is
named, under "Protocols and models"; how the
engine runs Ivy, under "Running Ivy"; what it counts as a test, under "Tests"; what a commit
must pass, under "Before a branch moves"; what it answers about a
document the client has not saved, under "Unsaved documents"; how it delivers a document's
diagnostics, under "Delivering diagnostics"; how it refreshes the workspace, under "Refreshing the
workspace"; where it serves its MCP tools, under "Serving the tools"; how it tells a coverage change,
under "Measuring coverage"; and how a line names the requirement it checks, under "Tagging
requirements". Add other areas here as they are settled, never in a docstring.

## Language

### Protocols and models

**Protocol**:
A directory directly under `protocol-testing/` that holds `.ivy` source, the unit a stored index
covers; an action or a state variable is named within its protocol. apt is a protocol, and its system
models belong to it. A directory holding no `.ivy` source, such as `patterns/`, is not a protocol: the
server leaves it out of its stored indexes.
_Avoid_: workspace group (a selection of layers a session works in), layer (a set of include folders
in the workspace marker).

**Qualified name**:
The name of a declaration written inside `object`, `isolate`, `class`, `extract` or `module`
bodies: the enclosing names, outermost first, then its own, joined by dots (`frame.ping.handle`;
`counter.bump` for a module's own action). Its last part is its leaf name.
A declaration may write its own name with dots (`relation a.r`), which Ivy accepts only after
`relation`, `function`, `derived`, `definition`, `instance` and `schema`; its qualified name is
then the prefix resolved as a reference, then its own (`o.a.r` where the enclosing `o` declares
`a`, else `a.r`).
_Avoid_: full name; dotted name (a name written with dots).

**Instance**:
An `instance x : m(…)` declaration: an object `x` holding a copy of module `m`'s members. Ivy
expands it only where it can read `m` through the file's includes; a reading that cannot gives `x`
alone, with none of `m`'s members.
_Avoid_: instantiation (`instantiate m` places `m`'s members in the enclosing scope and declares no
object).

**Field**:
A named part of a struct sort, written `name : sort` inside a `type` or `variant` declaration's `struct {…}`, or
declared by `destructor` (or, from Ivy 1.8, `field`). Ivy reads `p.f` as the field `f` of `p`'s sort, a value of the
field's sort; a chain `a.b.c` reads one field per step.
_Avoid_: destructor (Ivy's compiled name for a field); member (any declaration an object holds).

**Autoinstance**:
An instance Ivy creates when a sort written with brackets (`vector[transport_parameter]`) matches a library's
`autoinstance` line (`autoinstance vector[range] : vector(range)`). It is named as written, and its members are the
module's (`vector[transport_parameter].append`), library declarations placed at the module's lines.
_Avoid_: template instance, bracket template (`template` is Ivy's other word for `module`).

**Module member**:
A declaration written in a `module`'s body. Ivy compiles it only as each instance's copy
(`client.behavior` for `instance client : ping_endpoint.client_ep`), never on its own, so a call
written in it belongs to each copy.
_Avoid_: template member.

**Model node**:
What the semantic model holds for one declaration row of a file. Two rows never share one: its id
is the row's file, line, qualified name and class (`symbol` or `type`), so an instance and the type
its module declares as `this`, both on the instance's line, keep a node each. Its line counts from
1, and 0 means that its line is not known.
_Avoid_: model row.

**Local variable**:
A `var` declared inside an action's, a monitor's or an `implement`'s body; it lives for one call and
declares nothing in the model, so no reading gives it a row.
_Avoid_: var row, local (alone). A `var` at declaration level is a state variable.

**State variable**:
A name declared by `relation`, `function`, `individual`, `parameter`, or a `var` at declaration level;
it holds part of the model's state from one action to the next. A declaration defined by an `=` body,
`definition` or `derived` computes its value from others and is not one.
_Avoid_: mutable state (for a model's name; it also names the server's own state), state relation.

**Action**:
A name declared by `action`, `import action` or `export action`, or the target a monitor names (`init`
in `after init`). A `before`, `after`, `around` or `implement` block belongs to its target's action and is
not an action of its own.
_Avoid_: method, function (for an action), monitor action.

**System model**:
A model kept under `apt/apt_protocols/<name>/` for the APT tests, most often repeating another
protocol's files under the same names (quic's, minip's); it belongs to the apt protocol.
_Avoid_: mirror (the endpoint view built from a scope), copy (a staged copy is the staging folder's),
apt's copy.

**Pattern template**:
A file under `protocol-testing/patterns/` that `ivy_patterns(mode="scaffold", pattern=<kind>)` fills
in for a protocol: Ivy source with placeholders such as `{prot}`, named `<name>_template.ivy.template`
so that the indexer skips it. `pattern_catalog.yaml` in that folder names each pattern's templates.
_Avoid_: template (it also names panther_ivy's Jinja command templates under `templates/<protocol>/`).

**Template placeholder**:
A `{name}` that a pattern template declares in its header, such as `{id_type}`; scaffold fills it from its call or
leaves it in place and names it in its reply.
_Avoid_: bare "placeholder" (it also names a non-numeric variant tag and panther_ivy's `@{service_name:ip:decimal}`
network placeholders), "variable", "parameter" (scaffold's parameters fill placeholders; they are not placeholders).

**Author file**:
A file of a scaffolded protocol that no pattern template writes: its types, application and packet
layers, its utilities, and its test entry. Each pattern template's `# Author writes:` section names the
author files it includes and the names it uses from them.
_Avoid_: stub, user file, hand-written layer.

### Running Ivy

**Ivy run**:
One run of one Ivy tool — the checker, the compiler or the model display — or of the public-action
probe, on one file. The file is opened through its staged copy (a compile, through a compile folder
mirroring it), and Ivy starts under the server's own interpreter. The output is parsed once, and each
diagnostic keeps the file Ivy named for it. A run ends by itself, with what it started, once its server
has died.
_Avoid_: launch (a start of Claude Code, in the plugin's glossary), tool call (one MCP call may make
several runs), verification (only the checker verifies).

**Readiness**:
Whether the server's own interpreter can import the Ivy module a run would start. The editor, the
save-time check, the MCP tools and the server's status all read this one answer. A checker, compiler
or model-display run that is not ready starts nothing and says why; the probe does not read it.
_Avoid_: availability on PATH (a console script never runs), install mismatch (a separate gate on
the tools: the Ivy a process imports differs from the canonical one).

**Include closure**:
The files one compile reads: the file and every file its includes reach, resolved as the compiler
resolves them, in the compile's directory and then Ivy's standard library for the file's language
version. A compile's cache key covers the text it was given, the real path and bytes of every
other file in its closure, the include names that resolved nowhere, and the compile's directory.
_Avoid_: include graph (which file each `include` names, resolved as the server resolves it, which
looks in the including file's own folder first and can name a different file), dependencies (a
layer's dependency layers, or a package's), imports (an Ivy `import` declares an action and reads no
file).

**Include cycle**:
A chain of includes that leads from a file back to itself. A file on an include cycle is still read
once, as itself; its includes never bring in a second copy of it.
_Avoid_: self-cyclic file (the term names the chain, which a file is on).

**Include graph**:
The engine's record of which file each `include` names, resolved as the server resolves an include:
the including file's own folder, then the workspace's layers, then Ivy's standard library. So an edge
can reach another protocol's file. A start from a stored index and a scan hold the same graph.
_Avoid_: include closure (what one compile reads, resolved as the compiler resolves), dependencies (a
layer's dependency layers, or a package's).

**Stale compile result**:
A compile result from which no enrichment is taken: its include closure changed while it compiled,
or its own file on disk no longer holds the text it compiled, when it held it at submission, or
the compile manager withdrew it (superseded by a submission of the same file asked for later, or
cancelled by the manager's shutdown or by its own caller). Re-analysing a file, or holding unsaved
text, never makes a compile result stale.
_Avoid_: generation (the re-index's event counter), outdated.

**Compile-found action**:
An action that only a compile of a test finds, never a parse of a file. It belongs to the test's latest successful
compile result: re-indexing the test keeps it, a newer compile of the test replaces the test's set, and it goes
when the compile results are forgotten (Clear cache) or the test leaves the workspace. Where a parse finds an action
of the same name, the parse's wins.
_Avoid_: enrichment (the act of adding them to the requirement graph), compiled action.

**Monitor**:
A `before`, `after` or `around` block that runs with an action, its target; a requirement in it constrains the
target, and a monitor declares no action of its own.
_Avoid_: mixin, mixer.

**Requirement**:
A `require`, `ensure`, `assume` or `assert` statement as written in a model file, counted once where it is written:
a module's belong to the module's file, whether or not anything instantiates the module, and never to the line of an
instance. Its target is the action whose body holds it or its monitor's or implement's target, by the declared name; an
action a module declares, or that its parameter names, is named by the module (`mm.go`). It is not an RFC manifest
entry, which "Tagging requirements" calls a requirement too.
_Avoid_: assertion (one kind of it), invariant (a declaration, or a loop's, and no statement).

**Condition**:
An `if`, `else` or `while` test that encloses a requirement statement, as written. It is tested when its block is
entered. An `else`'s condition is its `if`'s test, marked as the `else`'s; an `else if` puts two conditions around what
it holds. It is not a guard: a guard is a requirement's text as the state-machine view lists it for an action.
_Avoid_: enclosing guard, path condition (the tests joined into one formula, which nothing stores).

**Generating sense**:
What a requirement demands of the `_generating` flag before it checks anything: that the tester is generating the
action, that it is not, either, or both at once, so that the requirement is never checked. Its conditions demand it, and
so does the left side of its own implication (`_generating & p -> q`).
_Avoid_: tester-only (what a reader makes of the sense).

**Implement**:
An `implement` block names an action, its target, and gives it its body; like a monitor, it declares no action of
its own. (`implement type t with u` is a separate statement, about a type.)
_Avoid_: implementation (the whole action).

**Inline call**:
An action named inside an expression in an action's, a monitor's or an `implement`'s body (an assignment's right
side, a condition, a call's argument, a requirement), which Ivy runs as a call before the statement that uses its
result.

**Method call**:
A call written through a value, `v.m(…)` (`salt.append(0xc3)`). Ivy reads it as the action or function `m` of `v`'s
sort (`S.m`, else the `m` beside `S`), with `v` as its key argument, and on a sort with variants also as each
variant's own `m`. `v` is the call's receiver.
_Avoid_: dotted call (a name written with dots is a method call only when its first part is a value).

**Generated name**:
A name Ivy's parser makes up for a declaration its source leaves unnamed: a monitor's or `implement`'s body
(`send[after12]`) and an unlabelled formula, definition, interpretation or native block (`prop27`, `def12`). Its
number comes from a counter over the whole parse, so one declaration is numbered differently in each parse. A name
written in the source is never one, even with brackets (`vector[t].get`).
_Avoid_: synthetic name, mixer name.

**Export**:
An `export` makes an action one the environment calls; an `import` makes one the model calls in its environment.
`export action f` and `import action f` declare the action and export or import it in one statement; a bare
`export f` exports an action declared elsewhere.
_Avoid_: event (the editor's kind for an export's row).

**Nothing to prove**:
What a check finds in an isolate, or for an action, whose part of the model asks for no proof: no property,
invariant or assertion, as in an isolate holding only native-code actions. Ivy reports it OK; a verification reads
it as no verdict on that isolate, never as its pass and never as an isolate the run did not reach.
_Avoid_: empty scope, never evaluated (a requested isolate the run never entered).

### Tests

**Test entry point**:
A file placed and named as a test (a folder on its path ends in `_tests`, its name contains `_test`)
such that a file its includes reach in the include graph has exports. The engine compiles it as a
tester.
_Avoid_: test file (`list_test_files` lists every test scope, harnesses included), file with exports (a
harness has them; a stream test has none of its own), entry file.

**Test scope**:
The files a test entry point's or a verification harness's includes reach in the include graph, and
their exports.
_Avoid_: include closure (what one compile reads, resolved as the compiler resolves; a scope is built
from the include graph), mirror (the endpoint view built from a scope).

**Test base**:
A file with its own export lines that tests include, such as `quic_server_test.ivy`; it is itself a
test entry point.
_Avoid_: shared test, test helper (a test base is itself a test entry point).

**Verification harness**:
A file with its own export lines outside the test placement; it is verified, never compiled as a
tester.
_Avoid_: verification test, test (it is never compiled as a tester).

**Active test**:
The test entry point or verification harness the editor chose; its test scope filters diagnostics and
code lenses. While its file has no test scope, nothing is active; the choice stays, and is active again
when the scope returns.
_Avoid_: active scope (the scope, not the choice), current test.

**Tester role**:
The part a test entry point's tester plays against the implementation under test: client, server,
man-in-the-middle, or peer, the one part both sides of a symmetric protocol such as BGP play. In a
client-server protocol it is the opposite of the implementation's part: a test of a server has a client
tester. A verification harness, and a test whose behavior files name no part, read unknown.
_Avoid_: role (alone), the implementation's role (the part the tester plays against).

**Scope reading**:
Which of five things a coverage call read: a test's test scope, a directory, or one file, as its
`relative_path` names; a protocol's folder when the call has a protocol, named or inferred, and no
path; or the whole model when it has neither. An active workspace stands for one of them: a group for
its layers' protocol folder, a one-test workspace for its test's reading.
_Avoid_: scope (alone), mirror (the endpoint view built from a scope).

### Before a branch moves

**Commit guard**:
The two git hooks and the command under `.githooks/` that let one branch move only to content that has
passed the full tests. The command (`group`) tests content beforehand and writes a **receipt** for it; the
git hooks only look the receipt up. It is off until a repository's git configuration names the branch. Say
"git hook" for these, never "hook" alone, which means a Claude Code hook in the plugin.
_Avoid_: pre-commit (the tool the CI's configuration file is for), commit check, gate.

**Receipt**:
The file that says that one content passed the full tests, with the numbers of tests run and skipped. It is
named by the content's git tree, not by the commit, so a new message or a second commit of the same content
needs no second run; the plugin's also names the engine's tree. The receipt of one commit's own checks is a
different file: it never stands in for this one, and this one stands in for it.
_Avoid_: stamp (what a determination or an index carries), pass.

### Unsaved documents

**Unsaved text**:
The text of an open document that differs from what the index last read from the file on disk. It exists
from the client's change, or from an open whose text is not the file's, until the document is saved or
closed. An editor can hold it for long. Claude Code's client saves each edit at once, so its documents
normally hold none between edits; but when the server starts during several edits, the client can open a
document with the text of an earlier edit and never send the later ones, and that document then holds
unsaved text nobody typed until the server restarts.
_Avoid_: dirty (it once meant "touched this session"), in-flight edit, buffer (the client's copy, saved or
not).

**Unsaved overlay**:
The engine's record of the documents that hold unsaved text. What the engine answers about such a
document (its symbols, its includes, its requirements, the references and edits in it) comes from that
text, not from the file on disk, and an MCP result that used any names those documents.
_Avoid_: session overlay (a session is a Claude Code session in the plugin's glossary), overlay alone
(the plugin's workflow overlay), dirty layer, view.

**Changed on disk**:
Said of a file not open in the client whose text on disk is no longer the text the server last read from
it: another program wrote it, and nothing told the server, which watches no files. The server goes on
counting the text it read until the file is opened or the server restarts, and the coverage and index
results it serves name the file.
_Avoid_: stale file (a stale compile result is another thing), out of date, modified.

### Delivering diagnostics

**Pull client**:
A client whose handshake says it asks for diagnostics. The server sends it no diagnostics unasked. When a document
event or a command changes what the client would be given, the server asks it to ask again, if its handshake says it
takes that request. Any other client, Claude Code among them, is sent each document's diagnostics as they change.
_Avoid_: pull mode (no mode changes: each client gets one channel), vscode-ivy (one pull client; whether a client
pulls is read from its handshake).

**Document event**:
An open, a change or a save of a document: what analyses the document and stores its diagnostics. A request for a
document's diagnostics only reads what was stored, and computes them once when nothing is stored for that text.
_Avoid_: trigger (the analysis pipeline's argument naming which tiers run; an open passes `change`), refresh (the
server's request that a pull client ask again; also an _Avoid_ under Re-index).

### Refreshing the workspace

**Re-index**:
The editor's request to rebuild the server's view of the workspace from disk, as a fresh start would, without
restarting it: which files exist, their staged copies, the requirement graph, and the record of which files have
been analysed. A compile result stays while its include closure is unchanged.
_Avoid_: live re-index (a Live re-index is the pass over one file and its includers after an open or a save), refresh.

**Live re-index**:
The pass over one file after its open, its save, the set-up replay or its arrival as a workspace file, then over
the files that include it, which leaves the server's view of those files as a fresh start would.
_Avoid_: one-file re-index, re-index (the editor's whole-workspace request).

**Workspace file**:
An `.ivy` file under one of the workspace's layers, outside every excluded path, that the server counts as the
workspace's. It is found at a start or a Re-index, and between them when a look at the layers' folders, at a
tool call, a verify, a compile, a model display, a recompile of all tests, a refresh of the open documents or a
document event, finds a folder changed; it stops being one once it is gone from disk. A look that finds a folder
changed also corrects an open document's list that names an include as missing that is there, or leaves out a
missing one of the document's own text. A coverage reply counts and credits workspace files only.
_Avoid_: discovered file, listed file, indexed file (an open indexes a file that is not one).

**Clear cache**:
A Re-index that also forgets every compile result the language server holds, so its next bulk compile compiles
every test again. The staging folder is rebuilt, never left empty.
_Avoid_: clearing the staging folder (it is rebuilt in place, never removed).

**Staging folder**:
The server's folder of links, one set per layer, through which an Ivy file's includes resolve the way the Ivy
compiler finds them; a check or a model display opens a file through its staged copy there, and a compile
through a compile folder mirroring it. It lives as long as the server and is rebuilt in place, never moved.
_Avoid_: cache, staging cache.

**Compile folder**:
A fresh folder of links made for one compile, mirroring the folder the compile opens its file through (its layer's
staging folder, the flat root, or the file's own folder); the compiler runs and writes its output there, and the
folder is removed when the compile ends. Nothing a compile writes reaches Ivy's include folder or the model tree.
_Avoid_: run folder (`ivy_iut_test`'s), staging folder (the server's long-lived folder of links, above).

**Stored index**:
A protocol's saved record of its files' symbols, includes, requirements, semantic model and graph, which a
server takes instead of reading the protocol's sources once that record vouches for the files it names. It
names a file from the protocol's directory; the server that takes it places the file where the protocol lies.
_Avoid_: offline index (the code's name for it), cache (a compile result is cached; a stored index is a
record of the sources).

**Index build job**:
A build of one protocol's **Stored index**, or of every protocol's, in the process that runs it; it has a
**Progress record** and goes on when the call that started it has answered. A second call for a protocol it is
building joins it. `ivy_index(action="stop")`, a cancel of the call that started it or the end of its server ends it.
_Avoid_: background build, deep index (the Language Server's reading of the files at its start).

**Light build**:
The MCP process's own reading of every protocol's sources, made when any protocol's stored index cannot be
taken; it holds no test scopes.
_Avoid_: fallback graph.

**Library declaration**:
A declaration written in a standard-library file, or placed there when a protocol's type instantiates a library
module; kept apart from the protocol's own declarations and never counted. Not a requirement.
_Avoid_: library row.

**Lexer scan**:
The reading of a file Ivy's parser cannot read, from its tokens alone; each row it gives carries the source line
its declaration starts on, except an `include` row (detail `include`) and a `variant` row, which carries its base
(`of B`) as Ivy's parser's row does.
_Avoid_: fallback scanner, Tier 2 (an Analysis tier's Tier 2 parses the file).

**Deep index**:
The server's reading, in the background after its start or a Re-index, of every test entry point and verification
harness in the active workspace with Ivy's parser: each file's rows replace the ones the start gave it, and the
test scopes are built again once all are read. Until it ends, however it ends, a search and a reading of the test
scopes answer that they are still computing, and coverage hints name the files it has not read yet.
_Avoid_: deep indexing (alone), full index, background index, Tier 2 (an analysis tier).

### Serving the tools

**Active workspace**:
The part of the workspace a server or a session works in: a named group of layers (a protocol, or one
role of it), or the layers of one test. A Language Server takes it at its start and keeps it; its analysis
passes cover the active workspace's files and the files its tests include, and it analyses any other file
only when that file is opened. With none set, every file is in it.
_Avoid_: workspace (every file the server lists, whatever is active), group (the name an active workspace
may carry), scope (a test's or a reading's).

**Sidecar**:
The MCP server a Language Server runs inside its own process, so an editor and an agent share one
index.
_Avoid_: MCP process (the standalone server the plugin launches).

**Busy host**:
A sidecar host whose health check gets no answer in time: its port is there, and the loop that would answer
is running a call. A session keeps holding it, for at most the longest runner deadline plus the delegation
margin, and does not adopt one it does not already hold.
_Avoid_: down (it named a busy host and a gone host alike).

**Gone host**:
A sidecar host whose port refuses the connection, or that gives no readable answer to its health check; a
session holding it drops it at that check.
_Avoid_: down.

**Tool line**:
A line of an `.ivy` file as an MCP tool's result shows it, or as a tool takes it as input: counted
from 1, as an editor and `Read` count it, in the text and the structured fields alike; 0 means the
item has no location. The Language Server's own requests and the rows the engine stores count from
0, and a requirement or invariant id, a graph key, keeps the 0-based line it was built with.
_Avoid_: line number (say which count), offset.

**Declaration line**:
The line on which the keyword declaring a symbol stands (`action`, `method`, `type`, `object`, …): the line its
outline row, its go-to-definition target and its stored row name. A declaration that Ivy copies from a module (an
**Instance expansion**, or a member of `vector[t]`) has none, and those name the line Ivy gives the copy.
_Avoid_: body line, first line.

**Instance expansion**:
A declaration that an `instance` or `instantiate` statement copies from a module into a scope, named by that scope
(`v1.set`). It is not a declaration of its own: the module body's statement is, and the expansion has no declaration
line. Its row stands on the line of the statement that makes it; a copied `attribute` keeps the module's line.
_Avoid_: instance copy, expanded action.

**Declaration keyword**:
The keyword a declaration is written with (`relation`, `var`, `parameter`, `instance`, …), which every reading
records on the row it makes; a struct's field, written with none, records `field`.
_Avoid_: kind (the editor's symbol kind, which several keywords share).

**Statement row**:
A row that names a declaration made elsewhere, its declaration keyword being `import`, `export`, `implement`,
`before`, `after` or `around` (`after send`, `export f`). When a label has rows of both kinds, completion, hover and
call hierarchy show a declaration row: the declaration row before any statement row, then the nearest by scope, then
the first by file and line.
_Avoid_: use row, reference row.

**Declaration row**:
A row that declares its own name, `export action` and `import action` included: every row that is not a statement
row.
_Avoid_: definition row.

**File scope**:
The files a file's names are read from: the files of every test scope that includes the file, or, for a file no test
includes, the file and the files its includes reach. A shared module's file scope is its includers' test scopes, so it
can cross layers. Hover, call hierarchy, definition and implementation answer from it first; a row outside it answers
only when its layer is related to the file's (the file's own, one it depends on, or one that depends on it,
transitively both ways), and hover then marks it *Outside this file's scope*.
_Avoid_: include closure, the cursor's scope.

**Reserved word**:
A word that Ivy's lexer reserves at the language version the engine reads a file at (1.7). Navigation takes no row
for it, except a declaration on the cursor's own line; completion offers it only as a keyword.

**Reply header**:
The fixed block every ivy-tools reply opens with; it states the outcome, the context, where the whole result is
kept, and the values hooks read. Its lines are column-0 `**Label**: value` lines and the context banner's `> `
line, and the first blank line ends it; the result dict travels only on the delegated hop.
_Avoid_: header (alone), structured content (the dict a delegating server reads, never a reader on stdio).

**Body cut**:
The engine's cut of a reply's body at `max_result_chars` characters (8,000 by default), made after the body is
rendered; the reply header is never cut, and the reply's closing line names the **Whole result**.
_Avoid_: truncation, reply cut (the header survives it).

**Whole result**:
The result of a reply that leaves part of it out, before any cut by the **Body cut**, by a formatter's capped rows,
or by a list its handler cut, each fact stated once as the reply states it: the preserved output the reply header
names, or a `<tool>-result-<12 hex>.json` file in the session's Session folder, as sorted-key JSON indented one level
per depth. The reply's closing line names it, or says why none was kept.
_Avoid_: full output (`ivy_verify`'s checker output, kept apart), truncated result.

**Progress record**:
One work item of the engine in a process's one table of what it runs: a tool call, by its call id, or a job by a
stable id (`semantic_model`, `requirement_graph`, `index:<protocol>` or `index:all` for an **Index build job**,
or a Language Server's own `compile:<file>`). It is in one of
the phases `queued`, `staging`, `running`, `reporting`, `done`, `failed` and `cancelled`, its free text in its
detail, and it is listed `progress_retention` seconds (900 by default) after it finishes;
`ivy_status(mode="progress")` lists it (the poll itself and every finished `ivy_status` call aside), with where it
runs and, in its notes, the facts its `extra` keeps. It is not the workflow journal's `progress` row, the event
type the model and the hooks append to the journal.
_Avoid_: in-flight entry, task, progress row (the journal's).

**Recovered result**:
An answer of one of the 14 tools the tool metadata marks `recovers`, taken from an earlier or concurrent run of
the same call, in the process that runs the work, because that run kept its result and nothing the result is
dated by has changed since. It carries `recovered_from`, the run's call id, and `completed_at`, when that run
finished. It names that run, and never says that an earlier reply was lost. A recovered `ivy_verify` answer keeps
the run's journal ids and not-journalled warnings only for a call of the run's own session and `protocol`.
_Avoid_: cached result (the verify cache's), retried result, `recovered` (`ivy_coverage`'s list of requirements a
diff found newly covered).

**Lost in flight**:
A delegated call whose reply did not reach the delegating process after the call was sent, because the
delegation deadline ended the wait or the reply was lost on the way. It is answered INCOMPLETE `still_computing`
and never run again in the delegating process, since the host may still be running it; its `recoverable` says
whether the call's tool is one whose retry within `progress_retention` may be answered from the host's run, when
that run keeps its result (never at a retention of 0, which turns recovery off). When the connection ended and
nothing serves the host's port any more, the engine has ended and left no run to come back to: the answer is
INCOMPLETE `aborted` without `recoverable`, and its message says that a retry runs from the start. An experiment
(`ivy_iut_test`) keeps `still_computing`, its `recoverable` false, and its message says that it may still run or be
stopping. Every lost reply of that tool names the folder the experiment writes to.
_Avoid_: timed out (a call's own deadline on the server that runs it), not sent (a call that runs locally instead).

### Measuring coverage

**Coverage baseline**:
The covered and uncovered requirements that the last coverage statistics run to store them left for
one scope (a protocol and a path), every one of them, whatever its reply listed. A coverage diff
counts from it: a requirement covered then and not now is a new gap, one covered now and not then is
recovered. Only a statistics run sets it; a gaps run or a diff leaves it in place, so successive
diffs count from the same run. It is kept by the server process that answered the statistics run, so
a diff answered by another server process does not find it. A statistics run whose scope holds a
file not yet analysed (the standard library's aside) sets none and leaves the previous one in place,
and so does a statistics run on a protocol none of whose requirements manifests lists a requirement,
or one for which a folder could not be searched for manifests (a path without RFC tags aside).
_Avoid_: snapshot, last result (the statistics reply is cut; the baseline is not), previous run (any
coverage run, whatever its mode).

**Empty scope**:
A scope reading whose files carry no RFC annotation and are analysed (the standard library's aside),
however many files it reads, on which a statistics run counts no requirement.
_Avoid_: empty directory, no files.

**Analysed file**:
A file whose rows the server's semantic model holds for the text it last read: from an analysis (an
open, a change, a save, a start's or a Re-index's Tier 1 pass over its covered files, the bulk pass,
the deep index on a test entry point) or from a stored index that vouches for it. A coverage reply counts only analysed files and says when its scope holds others.
_Avoid_: ready, loaded, filled.

**Analysis tier**:
One of an analysis's two steps on a file: Tier 1 reads the file's RFC tags from its comments, Tier 2 parses
the file. A file is analysed through a tier once that step has run on the text the server last read.
_Avoid_: tier as an index build counts it (parser 1, lexer 2, regular expressions 3, the order in which it
reads a file's symbols).

**Read-back**:
An auditor's rendering, in prose, of what one tagged predicate literally asserts, made from the
predicate with its comments masked and the event it watches, without seeing the requirement its tag
names, for a human to compare with that requirement. A read-back is a rendering, never a verdict. The
user's answer to the comparison with one requirement, *matches*, *does not match* or *unsure*, is kept
with it for that requirement alone, and goes when a new rendering replaces the one it was given on.
_Avoid_: verdict, review (the human's comparison is the judgement, not the read-back).

**Witness**:
What a read-back is kept for: a predicate as written, its keyword, the event it watches and the `if`, `else`
and `while` tests around it. The event is the handler the predicate stands in: `before`, `after`, `around` or
`implement`, or an action's own body, and the action by the name its file declares it by (`before
frame.ack.handle`), or, when the file does not declare it, by the name written there and the bodies around
(`before replay in packet.p`); a declared invariant watches none. The same words at another event, or under other
tests, are another witness; two handlers of one event with the same words and tests are one. The file and the
line are no part of it.
_Avoid_: predicate (a witness holds the event and the tests too), assertion site (one place in a source; a
witness can stand at several).

**Stale read-back**:
A read-back whose witness no tagged predicate of the protocol's sources has any more, as when the predicate
moved to another event. It is listed and counts for nothing; a **current** one pairs with every requirement
its predicate is tagged with.
_Avoid_: unpaired (its predicate stands, and a tag of it names no requirement).

**Confirmed**, **disputed** and **unconfirmed** requirements:
The covered requirements, by what the user said of their current read-backs. Confirmed: each of them matches.
Disputed: one of them does not. Unconfirmed: the rest, with no current read-back, no answer yet or an *unsure*.
Reported beside tag coverage and never instead of it: a disputed requirement is still covered.
_Avoid_: judged, verified, faithful coverage.

**Model information**:
What an active workspace's model holds about one RFC section's requirements, read as one coverage call
reads. It covers the requirements its protocol's manifests list for the section, untagged or tagged; their
RFC-tagged lines and test entry points; and the lines whose RFC tag names the section but no requirement
its protocol's manifests list.
_Avoid_: coverage (a count), model (the server's whole semantic model).

### Tagging requirements

**RFC section**:
A part of an RFC that a heading opens and the next heading closes, named by its number: a numbered section such
as 4.1, or an appendix such as A or A.1. Front matter, and back matter under an unnumbered heading, are in no
section.
_Avoid_: section number (the id that names a section, not the section), heading (the line that opens a section).

**Page furniture**:
The footer ending "[Page N]", the form feed and the running header at each page break of a paginated RFC; in no
section's text.

**Line-end split**:
A word the RFC's plain text breaks across two lines at a hyphen; a section's text rejoins it, keeping the hyphen
unless the RFC writes the word closed and never hyphenated; a dash or a figure's rule line at a line's end is not
one.

**Normative statement**:
A sentence of an RFC section that holds a BCP 14 keyword (MUST, SHOULD, MAY and their negations), as the
section analysis extracts it, with the strongest keyword it holds. It is the RFC's own text: a requirement is a
manifest's entry. A statement links to a requirement listed in its section when either's text contains the
other's once whitespace is collapsed.
_Avoid_: requirement (a manifest's entry), rule, MUST sentence.

**RFC tag**:
A bracket label on a line of an `.ivy` file that names one requirement by its document id and section, such as
`[rfc9000:4.1]`, `[rfc4271:4.2:hold_timer_calc]`, `[minip1:2.1]` or `[rfc9002:A.1]`: the document id is
lowercase letters then digits, and the section is an RFC section's number, a numbered section such as 4.1 or
an appendix such as A or A.1, which named parts may follow. Each label of a bracket is read alone, from its
text, never from a manifest. A coverage count credits a requirement only through an RFC tag that names it
exactly; one that names no requirement of a requirements manifest of its protocol is still an RFC tag, and
coverage warns about it. On an assertion, an RFC tag claims that the assertion checks that requirement; an
assertion that only relates to a requirement carries none.
_Avoid_: bracket tag (any bracket label, local ones included), annotation (a line carrying RFC tags), bare
tag (a bare number is never an RFC tag).

**Coarse tag**:
An RFC tag that names no requirement exactly but reaches one or more by its id's prefix: a section whose
requirements continue it with `.` or `:`, such as `[rfc4271:6.8]` reaching `rfc4271:6.8.1` to `rfc4271:6.8.5`. It
credits none of them.
_Avoid_: section tag, prefix tag.

**Unresolvable tag**:
An RFC tag that reaches no requirement of its protocol's requirements manifests, exactly or by its prefix, such as
`[rfc4271:1.1]` on bgp. It credits nothing.
_Avoid_: orphan tag ("orphan" already names an **Orphan requirement**).

**Orphan requirement**:
A requirement whose target (its monitor's or implement's target, or the action whose body holds it) no declaration
row in the workspace names by its qualified name. A target that a module's body declares, or that its parameter names,
is named by the module and is no orphan where the module has a row.
_Avoid_: missing action (the action may exist where the parse did not read it).

**Requirements manifest**:
A file of a protocol that lists one document's requirements, each by its id, section, text and level; a
protocol has none, one or several, and coverage credits a requirement only if one of them lists it.
A requirement's text is a copy of one passage of its RFC section, found in that section's text once
whitespace is collapsed; the author's own words go in its note. A manifest records the document text its
requirements copy, by its source and content hash. A requirement belongs to the section its entry names,
which can differ from the section its id names.
_Avoid_: requirements file, spec.

**Local requirement label**:
A bracket label that cites an item of a requirement list written in a comment of the model, such as `[8]`,
`[1c]` or `[B:2]`; a require copied from another file keeps its original's label. It is not an RFC tag: it
names no requirement of any manifest and credits nothing.
_Avoid_: field marker, phantom tag, section number.
