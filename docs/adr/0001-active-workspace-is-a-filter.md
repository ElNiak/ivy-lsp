# ADR-0001 — The active workspace is a filter, and the semantic model is stored per protocol

**Status:** accepted 2026-09-21 (ticket 15)

**Context.** ivy-lsp exposes `ivy_workspace(set)` to scope a session to one protocol
group, and its docstrings and the plugin's `/set-workspace` command promise narrowing.
In practice the setting was metadata: discovery stayed unfiltered in the mode the plugin
runs, tools inferred protocols from arguments or the index catalogue, and the one scope
check had no caller. The whole-workspace pre-warm therefore rebuilt every protocol on
every start (645 files, 17–48 minutes under load), and `model_builder.py:357-360`
defended that with a rule — "all protocols or none … a silent partial is worse than the
slower rebuild" — because a partial model could not be told from a complete one.
Meanwhile every protocol's index directory received a copy of the same merged model.

**Decision.** The active workspace is a real filter applied in one place and honoured
everywhere: discovery, pre-warm, index build, include resolution and compile staging see
only the active layers, in both server modes and in worker processes. An explicit
`protocol=` outside the workspace is an override answered from that protocol's own
persisted index and flagged as outside the workspace; without such an index it is
refused with that status. The semantic model is stored per protocol and merged at load,
so a scoped build writes only its own protocol and an override reads only its own. A
source-less directory has status `empty` and is excluded.

**Consequences.** The model is partial by design whenever a workspace is set — the thing
the old rule forbade — and that is acceptable because every answer now says which scope
it came from: in-scope, an override, or refused. Cold start with no workspace still builds
everything, once, and persists it per protocol. The "all protocols or none" comment is
retired; its concern (a partial that looks complete) is met by the status, not by
rebuilding. Index shapes change once (`INDEX_FORMAT_VERSION`), together with the format
guard and edge changes decided on tickets 03 and 28. The plugin's prose (`apt_quic`, the
675-file count, the `/set-workspace` narrowing) is corrected on the plugin's side once
the engine lands.

## Addendum, 2026-10-06 — the Language Server's start-up passes

**Context.** The decision above was first applied in the MCP server. A Language Server
restored the selection into its workspace context and never gave it to its include
resolver, so its own start-up passes (the lexer scan, the deep index, the bulk analysis
and the bulk compile) still covered the whole workspace. With one 51-file protocol
selected, a start analysed all 646 files, held the parser lock for over an hour, and a
save waited behind it.

**Decision.** At set-up, before any pass starts, the Language Server gives its resolver
the selection it restored, wherever that selection is kept. The passes then cover the
active entry points and what they include:

- An entry point is a file with exports whose own layer is active. A file that is only
  included is never an entry point, even when it has exports.
- An entry point's include closure is covered whichever layer its files live in. A group
  whose layers depend on a layer outside it therefore gets the files it includes from
  that layer, and nothing else of it.
- The first scan discovers that same set: the active layers' files, then the workspace
  files the active entry points include. The standard library is not part of it.
- With no workspace set, every pass covers every file, as before.
- A selection that matches no file is honoured: the passes cover nothing and the server
  logs a warning. It is not treated as "no workspace".

**Consequences.** `WorkspaceIndexer.active_entry_points()` and `covered_files()` are the
one place the passes take their lists from: the deep index, the bulk analysis, the bulk
compile and the "Indexed N of M files" milestone all read them. Tools delegated to a
Language Server see its filtered discovery from the start. This addendum does not cover
what a running server does when the selection changes, the editor's navigation lists
(references, rename, completion, call hierarchy), a flag on an opened file outside the
workspace, or which stored indexes are loaded; those still behave as before.

## Addendum, 2026-10-09 — each session keeps its own selection

**Context.** The selection was one file per workspace root,
`<root>/.ivy-workspace-state.json`, with no session in it. Each server read it once at
its start, so whichever session had written last decided what every later server
started with, whatever that session had chosen for itself.

**Decision.** Each session keeps its own selection, and a start reads it:

- The selection is kept in `workspace.json` at the top level of the session's Session
  folder (`IVY_OBSERVABILITY_DIR/sessions/<id>/`, else
  `<root>/.observability/sessions/<id>/`). The session's own MCP server writes it, at a
  `set` and at a `clear`; no other process does.
- At a start, both servers read the file of the session they belong to: the MCP server
  before its pre-warm, the Language Server before its first pass.
- A session with no file has never chosen. It takes the **starting workspace**:
  `IVY_STARTING_WORKSPACE` for one launch, else the plugin option `starting_workspace`,
  resolved against the workspace root's own groups. With neither set, it starts with no
  workspace. Taking it writes nothing, so a session that never chose takes the starting
  workspace of each later start.
- A starting workspace that names no group of the root selects nothing, and the server
  logs a warning that names the value.
- A `clear` is the session's choice of no workspace and is kept as such, so a resumed
  session stays cleared. A file that cannot be read counts as no file, with a warning,
  and the session's next choice replaces it.
- A server whose session did not resolve takes the starting workspace and keeps a later
  choice in memory only.
- The root file has no reader and no writer.

**Consequences.** `ivy_workspace(get)` and every result's `_context` say where a selection
came from: `set_by` is `starting_workspace` for one the session did not choose, and `get`
then names its `source` and, when it selects nothing, why. A `/clear` begins a new
session, so it starts from the starting workspace; nothing is handed over. A user who
sets no starting workspace has every new session start with no workspace, which costs a
whole-workspace start each time. This addendum does not cover what a running server does
when its session switches, nor whether a call may be handed to a server holding another
selection; both still behave as before.

## Addendum, 2026-10-10 — a call goes only to a server holding the caller's selection

**Context.** Once each session keeps its own selection, a Language Server a call is
delegated to can hold another selection than the session that asks: a workspace slot's
host belongs to another session, and a session's own Language Server keeps the selection
it started with while the session's MCP server switches. A host analyses for its own
selection only, so its answer to such a call is scoped wrong and reads like a right one.

**Decision.** A call is delegated only to a server holding the caller's selection:

- A Language Server's `/health` answer states its selection as
  `"selection": {"group": <name or null>, "layers": [<sorted layer ids>]}`, the layers
  empty when it holds no workspace. It states it only once it has restored its session's
  selection; before that the key is absent.
- The delegator keeps that answer with the port, read at the polls it already makes, and
  compares before each send. Equal means the same layers in scope; the group's name, a
  test a selection is scoped to, and where the selection came from are not compared,
  because none of them changes what a server analyses.
- Equal: the call is sent. Different, or a host that states no selection: the call is
  not sent and runs in the delegator, its delegation record closes `not_sent` with the
  reason, and the route line names both selections.
- One rule for the session's own Language Server and for the workspace slot's host.

Refused: delegating anyway and flagging the scope on the result, because a flag does not
make the host's analysis the caller's; sending the caller's selection with the call,
because the host holds analysis for its own selection only, and nothing about the caller
is sent to a host.

**Consequences.** Until a running server follows its session's switch, a session that
switches after its start runs every delegable call in its MCP server until it relaunches,
since its own Language Server keeps the selection it started with. A host on an older
engine states no selection, so nothing is delegated to it.
