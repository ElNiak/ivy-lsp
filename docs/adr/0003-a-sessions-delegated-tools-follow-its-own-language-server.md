# ADR-0003 — A session's delegated tools follow its own Language Server

**Status:** accepted 2026-10-07

**Context.** A Claude Code session runs two engine processes: an MCP server, and a Language
Server that Claude Code starts at the first `.ivy` edit or language request. The Language
Server holds the live index, so it also serves the MCP tools on a local port, and the MCP
server hands most tool calls to it. A Language Server announced that port in one file per
workspace, and every one that started overwrote it. So each session's tools went to
whichever Language Server had started last, a peer's as readily as its own, and each new one
re-pointed every session of the workspace. In a four-day sample of one machine's logs, 43
of 106 MCP servers were re-pointed at least once, 104 times in all, and 88 calls were not
sent and ran locally instead; 70 of the 78 that got no handshake in time fell within an hour
of a re-point, when the adopted server was still loading. A Language Server's index is
refreshed only by its own client's open and save notifications (read in the code, not run),
so a session's saves reach its own server's index and no other's.

**Terms.**

- *Delegator*: a session's MCP server, which hands a tool call on.
- *Sidecar host*: a Language Server process that serves the MCP tools on a local port.
- *Workspace slot*: the one file per workspace, `ivy-mcp-<workspace hash>.port`. Every
  sidecar host of the workspace writes it, and the last to start holds it.
- *Session slot*: a file per Claude Code process and workspace,
  `ivy-sidecar-<workspace hash>-<Claude Code pid>.port`. A sidecar host whose parent is a
  confirmed Claude Code process writes it, and only the delegator with the same parent
  reads it.

**Decision.** Own first, the workspace slot as the fallback. At every poll a delegator
holds its own host, when its parent is a confirmed Claude Code process, the session slot of
that process names a port, and that port's `/health` answers with the delegator's workspace
root and names that process as the one it serves. Else it holds the workspace slot's port,
when its `/health` answers with the workspace root. Else it holds none, and its calls run
locally. A held port that stops qualifying is dropped at that poll.

What joins a delegator to its host is the Claude Code process both are children of. Each
takes its parent's pid and trusts it only when Claude Code's own record of that pid matches
the live process's start time. A host checks at its start, and once more when `ps` gave no
answer. A delegator asks at each poll until the answer is yes, because it can start before
the record is written.

`/health` names the Claude Code process the host serves, or null. Ports are handed out
lowest-free, so the session slot a killed host left behind can name a port a peer's host has
since taken, and the workspace root alone would accept that peer as the session's own.

A starting host removes the session slots of its own workspace whose owner is definitely
not a live Claude Code process. A slot whose owner `ps` could not judge stays. The pass runs
beside the server's start, never before it, and starts no check after 10 s. A check that
needs `ps` took a median of 10 ms and at most 22 ms in 30 runs under a load average of 12,
and a check for a pid with no record took under 1 ms.

Every host still writes the workspace slot, unchanged. A host removes each file it wrote
only while the file still names its port.

**Alternatives not taken.**

- *The newest host wins,* as before. It is what re-pointed 43 of 106 delegators.
- *The incumbent keeps the workspace slot.* A session would still follow a peer's server,
  only an older one, and that server's lifetime.
- *The session id as the key.* A session's two servers pin their ids separately, and a
  `/clear` gives the session a new id inside the same Claude Code process.
- *Adopting an own server only once its model is ready.* A cold server already answers an
  index-backed tool with "still computing"; waiting would keep the session on a peer's
  server through the whole of its own server's start.
- *A second hop per call,* trying the own host and then the slot's for each call. A call
  that was sent is never run again, and a call that was not sent already runs locally; a
  route changes at the monitor's poll.
- *Adoption only,* never dropping a held port. A delegator would keep a dead port and send
  each call into a refused connection.
- *Removing every session slot no live record confirms.* A `ps` that passed its guard would
  delete a live session's slot, and a host writes its slot once.

**Consequences.** A session with a Language Server of its own is no longer re-pointed when a
peer's starts, and it meets a loading server once, at its own server's start. An own server
is adopted at the delegator's next poll, which is up to 30 s after it appears while a
workspace-slot port is held and 2 s to 10 s otherwise; the cadence is unchanged. A session
with no Language Server of its own gains nothing: it follows the workspace slot, with its
re-pointing.

A server whose parent is not the Claude Code process keeps the old behaviour, because no
session slot is written or read for it. That covers a Language Server started by another
program, a hand run, and a server started through a wrapper that stays alive as its parent,
which `uvx` does. A host that could not confirm its parent at its start writes no session
slot for as long as it lives, and says so in its log. When a second host of the same Claude
Code process and workspace starts, it takes the session slot; when it exits, the first
host's slot is not restored.

A server started from code older than this decision reports no owner and writes no session
slot, so a delegator can hold it only through the workspace slot, and an older delegator
reads the workspace slot only. The route line of a delegated call says `own` or `slot`.
Unchanged: a rebuild of the offline index that runs on a Language Server does not reach the
MCP server's own model and graph builders, which serve a call that runs locally, until the
MCP server restarts.

## Addendum, 2026-10-08 — who records a delegated call

**Context.** A delegated call's start and end rows were written by the host that ran it, so
they landed in the host's Session folder. The session that sent the call kept one route line
in its MCP server's log. With own-first delegation the host is often the session's own
Language Server, but it is a peer's whenever the session has none, and nothing about the
caller crosses the wire.

**Decision.** Each server writes only into its own session's folder.

- The delegator records the call it sends, in its own event file: a `delegation_start` row
  before the send and a `delegation_end` row once the outcome is known, paired by one
  `call_id`. `call_start` and `call_end` keep one meaning, a tool ran in this process, so a
  call sent to the session's own Language Server, whose rows share that event file, is not
  counted twice.
- Both rows name the host's `port`, the `route` rule that holds it (`own` or `slot`) and
  `host_session_id`, the session the host logs under. The start row also carries the
  argument summaries a local `call_start` carries.
- The end row's `status` says how the delegation ended: `returned`, `not_sent` (the call
  then runs locally and writes its own `call_start` and `call_end`), `lost` or
  `cancelled`. It never carries a verdict: a returned result's own outcome is in the row's
  `outcome` and `reason`. A `not_sent` row always carries a `reason`.
- The host's `/health` answer gains `session_id`, null when the host resolved none. The
  delegator reads it at the polls it already makes and keeps it with the port it holds. It
  is a pointer to a folder and never chooses a route.
- The rows are written under the switch a local call's rows are written under. The host's
  own log and rows for a call it runs are unchanged and name no caller.

**Refused.**

- *Sending the caller's session id with the call, for the host to file the rows in the
  caller's folder.* A process would write into a folder it does not own, and a host is not
  a sure witness even of its own session: a Language Server is handed no session variable.
- *Rows in the host's folder that name the caller.* The host would need the caller's id on
  the wire for no reader of its own, and a host's folder can be removed while the caller's
  stays, taking the caller's only record of its calls with it.
- *No record at the delegator.* The asking session's folder would hold a route line and no
  record of the call it made, and its calls would be found only in peers' folders.

**Consequences.** With the switch on, a session's event file holds every call it sent,
wherever it ran; the
host's lines for one are found in the folder `host_session_id` names. The id is the one the
delegator held at the send, read from the host up to one poll earlier. A delegator talking
to a host started from code older than this addendum names its session as null. A file a
delegated call produces is not covered here.

## Addendum, 2026-10-27 — a busy host is not a gone one

**Context.** A sidecar host serves `/health` on the event loop that runs its tool calls, and a
tool's work runs on that loop, so while a host runs a long call its `/health` does not answer the
delegator's 3 s check. The decision above dropped a held port at the first check it failed: a
session whose own Language Server spent 12 s on one coverage reading lost it to another session's
server until the next check, 30 s later, and its next call was answered there, from another
server's model. Over 1,050 session folders, delegators switched away from their own host 27 times,
in four sessions, and one call was answered elsewhere.

**Decision.** A delegator tells a busy host from a gone one.

- A host whose `/health` gets no answer in time, whether the read or the connect times out, is
  busy. A held busy host, own or workspace slot's, is kept until it has been busy for longer than
  the longest runner deadline plus the delegation margin, read from the configuration so that it
  follows `tool_timeout_scale` (930 s with the defaults); then it is dropped. A host is never
  dropped while one of its calls can still be running. A busy host that is not held is not
  adopted.
- A host whose port refuses the connection, or that gives no readable answer, is gone; one that
  answers for another workspace root or Claude Code process does not qualify. Either is dropped
  at that poll, as before. The decision's "that port's `/health` answers" reads "answers, or is
  busy within the bound".
- While its parent is a confirmed Claude Code process and it does not hold its own host, the
  delegator polls every 2 s: it reads its session slot each time and checks the port the slot
  names, so a host whose slot is written while a workspace-slot host is held is taken within one
  poll of its qualifying. It reads a held workspace-slot host again only every 30 s.
- A call that another session's server answers, in a session whose session slot names a port,
  carries one warning, `slot_host_answered: …`, naming that server's session and port, this
  session's own port, and why its own server did not answer: it is not adopted yet, or it failed
  its last check (gone, busy past the bound, or it answered for another workspace or process).
  The text shows the warning once. The outcome is unchanged and no call is refused. A session
  with no session slot port uses the workspace slot's host with no warning.
- Unchanged: the 3 s health timeout; the 8 s handshake; the host side.

**Refused.**

- *Answering `/health` off the host's tool loop.* It changes the host, so a host started from
  older code would still be dropped; the delegator's rule covers every host.
- *Keeping the fallback and adding only the warning and the faster check.* The calls a session
  makes during its own server's long call would still be answered by another server.
- *A longer health timeout for one's own host than for a workspace-slot host.* A long enough call
  still outlasts it.
- *Dropping a busy host after a few polls, or never.* The first drops a host whose call can still
  be running; the second keeps a hung host for good.
- *Keeping only a busy own host.* One rule for any held port.
- *The banner alone, an outcome qualifier, or refusing an answer from elsewhere.* The banner
  already named the route and was not what readers caught it by; an answer from another session's
  server is still an answer.
- *Checking the own host every 5 s, or every 30 s as before.*

**Consequences.** A session whose own Language Server is running a long call keeps its calls
there; a call sent while that host stays busy past the 8 s handshake still runs in the MCP
process, never on a peer's server. A session away from its own host takes it within about 2 s of
its qualifying, where the decision's consequences say up to 30 s. A hung host is held for up to
the bound, about 15 minutes with the default deadlines, and each call sent to it in that time runs
here after its handshake.

## Addendum, 2026-11-09 — a host names the call it runs for

**Context.** The addendum of 2026-10-08 says that nothing about the caller crosses the wire, and
that the host's own log and rows for a call it runs name no caller. The first no longer holds, and
the second now holds for the host's log alone. A delegator already sends its call id and its
session id in the request's `_meta`, under the key `ivy-lsp/caller`, and the host already writes
them as `caller_call_id` and `caller_session` on its `call_start` and `call_end` rows, so the two
records of one delegated call join by id even when the reply is lost in flight. Each process also
keeps a table of the calls and jobs it runs, and a session's poll of it,
`ivy_status(mode="progress")`, has to show a delegated call once, where it runs.

**Decision.** The poll reads the ids that already cross; no `_meta` key is added.

- The host keeps `caller_call_id` and `caller_session` in the `extra` of its record of the call, as
  its rows carry them.
- A delegator's poll asks its host for the host's table and merges the two by the call id. A host
  record whose `extra.caller_call_id` is the id of one of the delegator's records takes that
  record's place, tagged `where: "host <port>"`; the delegator's other records are tagged
  `where: "this server"`, and the host's other records, calls other sessions sent it included, are
  listed too.
- `ivy_status(mode="progress", call_id=…)` finds a record by its own id or by the `caller_call_id`
  its `extra` names.
- Unchanged: each server writes only into its own session's folder. The host's rows name the caller
  and stay in the host's folder.

**Refused.**

- *A new `_meta` key for the poll.* The key a delegator already sends names the call it is for.

**Consequences.** Where the addendum of 2026-10-08 says "nothing about the caller crosses the wire"
and that the host's log and rows "name no caller", read: the caller's call id and session id cross
in `_meta`, and the host's rows and its record of the call name them; its log lines still name none.
Its refused option of rows in the host's folder that name the caller is what the host now writes.
The first reason given there no longer holds, since the ids on the wire have three readers: the
join of a lost reply's two records, the poll's merge, and a recovered `ivy_verify` answer, which
keeps a run's journal rows only for its own caller's session (ADR 0011). The second is met another
way: the caller's own record of a call stays in its own folder, so removing the host's folder takes
none of the caller's records with it. A host that answers no progress table, as an engine older
than the poll does, leaves the poll with the delegator's own records and a warning that names the
host's port and why.
