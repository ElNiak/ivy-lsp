# ADR-0009 — An ivy-tools reply is markdown that opens with its reply header

**Status:** accepted 2026-10-29

**Context.** Every success reply carried the tool's markdown as its text and the result dict as
`structuredContent`. Claude Code delivers `structuredContent` and drops the text when both are
present: the model and every PostToolUse hook received the compact JSON dict, and none of the
engine's markdown formatters reached a reader. A run with `structuredContent` absent showed the
other half: the text blocks are delivered, to the model and to the hooks alike. Because the
dict was the only view, a reply was as long as its whole result: a passing compile repeated its
warnings three times, and a coverage matrix went past the reply limit and was saved to a file.
Every nested reply had to be re-rendered by the model before it could be shown.

**Decision.** The engine shapes every ivy-tools reply, after the outcome is derived from the full
result, and the reader on stdio gets markdown alone: no `structuredContent`. The dict is kept on
the delegated HTTP hop only, where the delegating server reads it to re-render. Every reply opens
with the **reply header**, the fixed block that states the outcome, the context, where the whole
result is kept, and the values hooks read. Its grammar lives in `ivy_lsp/mcp/outcome.py`, byte-vendored
into the plugin, so the writer and the reader cannot drift:

- line 1 is `**Outcome**: <STATUS>`; then `**Reason**`, `**Detail**` (one line, `\` and newline
  escaped), `**Evidence**` (kind and the four counts), `**Subjects**`, `**Unevaluated**`, the
  witness lists a hook reads (`**No obligations**`, `**Stale**`), `**Mode**`, `**Subject**`,
  `**Partial**` and `**Contract**`;
- the context banner's `> ` line;
- `**Preserved**`: the preserved output's pointer and the path of its file, or why nothing was kept;
- the values hooks read, each under a fixed label (`REPLY_HEADER_VALUES`); a list is written as
  backticked items; an IUT run's nested summary is named by its file, never written out.

The header is the reply's leading block, ended by the first blank line, and a reader reads that
block alone, so a body line can never stand in for a header line. The `max_result_chars` cut applies
to the body only. A tool with no formatter of its own renders a generic markdown body; `ivy_iut_test`
and `ivy_workflow_state` have their own. A hook that finds no header reads the reply as `UNKNOWN`.

**Alternatives not taken.**

- A slim JSON reply. It would keep a JSON parser in every hook and the model re-rendering every
  reply before showing it.
- A fenced JSON block for the hooks inside the markdown. A second encoding of the same facts, which
  the model would read twice.
- Rewriting the reply in a PostToolUse hook. The shape of a replaced MCP result is undocumented, and
  the engine is the one place that knows the full result.
- Keeping the plugin's JSON parse path as a fallback. Two readers of one reply drift apart, and an
  old server is not a supported peer.

**Consequences.** The model reads the engine's formatters, and hooks parse the header's lines. A
witness's other detail, and an outcome's `freshness`, `cost` and `confidence`, are not in the header:
the preserved copy holds the whole output where one is kept. The delegated hop still carries the
dict. A value a hook needs from a reply is added to the header's label table, in the vendored
module, so both repos move together.
