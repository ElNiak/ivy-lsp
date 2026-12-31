# ADR-0010 — A section reply's model half is read on the server coverage reaches

**Status:** accepted 2026-11-03

**Context.** `ivy_rfc`'s section reply carries the section's model information when a workspace is
active: its requirements as the workspace's model holds them, read as one `ivy_coverage` call
reads. `ivy_rfc` is `local_only`: the MCP process answers it, with its own RFC
service, and never sends it to a sidecar. Coverage is delegated, to the session's own Language
Server or else the workspace slot's host, and only to a host whose `/health` states the session's
layers. So a block read in the MCP process was not coverage's reading: the MCP process holds the
stored indexes' merge, or a light build with no test scopes. Two more facts shaped the route. A
read-back record lives in a protocol's stored index, of which a Language Server's tool context holds
no loaded copy. And a host running a CPU-bound tool answers nothing until that tool ends, so a whole-call
delegation would make the RFC text wait on a busy server, and a reply lost in flight would carry no
RFC text at all.

**Decision.** The reply is split:

- The RFC half (the section's text, its normative statements, its cross-references) is always read in
  the MCP process.
- The model half is read on the server a delegated `ivy_coverage` call would reach, asked by one
  `ivy_rfc` sub-call whose `_meta` carries `ivy-lsp/model-half`: the session's whole selection
  (`ActiveWorkspace.state()`) and the seconds the host has to answer. No new tool or mode is visible
  to a client. The host reads the half for the selection it was sent, not its own, and returns every
  list whole; it never joins, cuts or keeps.
- The MCP process joins what reads its own stores or the full manifest texts: each statement's links
  and each requirement's link state, from the manifests read at call time (never the row's 120
  characters), and the read-back, per requirement, from its stored indexes. Then it cuts every list
  at `max_items` and keeps the whole result. Both routes run the same join.
- The sub-call ends inside `ivy_rfc`'s 30 s. Its wait leaves room for the handshake and the join, and
  the host's deadline ends a margin earlier, carried in `_meta` and enforced by the host, so a slow
  host answers late before the MCP process stops waiting. A late or lost
  model half withholds the block, INCOMPLETE `still_computing`, and is never read again in the MCP
  process, since the host may still be reading it. When the host has ended, the block is withheld all
  the same, and the warning says that the same call again reads it in the MCP process. That holds
  unless another Language Server serves the workspace by then, which is asked instead.
- A call that is not sent (no Language Server on the route, a host stating no selection or another
  one, a host not reached) reads the block in the MCP process, which names the reason in the
  delegation record's own words. So does a host that answers with no model half (an engine older
  than this decision) or with an error: it has finished, so nothing runs twice.

The block's `route` is `own`, `slot` or `local`; its `reason` is empty when a host read it; its
`graph` is `language_server` then. The reading line above the table says where it was read.

**Alternatives not taken.**

- Delegate the whole call and merge the read-back afterwards. The section text would wait on a busy
  host, and a reply lost in flight would carry no RFC text.
- Delegate the whole call without the read-back. The block would lose one of its four groups of facts.
- Read the block in the MCP process only. No test entry points on a light build, and not coverage's
  reading.
- Let the host build the whole block. It would link statements against its rows' cut texts and could
  not read the read-back.
- A new `ivy_coverage` mode for the model half. A tool shape the client sees, for an internal hop.
- A caller `timeout` on the sub-call for the host's deadline. `ivy_rfc` takes none, and a caller
  `timeout` only ever extends a runner's deadline.

**Consequences.** A section call in a workspace session makes one sub-call to the session's Language
Server and waits for it within the call's budget; the delegation record and the `[TOOL-ROUTE]` lines
name it like any delegated call. A Language Server whose engine predates this decision answers no
model half, so its sessions read the block in the MCP process and say so. The read-back still comes from the MCP
process's stored indexes, whichever route read the model.
