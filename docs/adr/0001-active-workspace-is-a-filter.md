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
