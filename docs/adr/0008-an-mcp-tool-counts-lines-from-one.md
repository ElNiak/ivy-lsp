# ADR-0008 — An MCP tool counts lines from 1; the Language Server counts from 0

**Status:** accepted 2026-10-23

**Context.** The engine stores every line counted from 0, the Language Server Protocol's own count:
RFC annotations, requirement-graph nodes, symbols and pattern instances. Several MCP tools passed
those lines straight into their results (`ivy_coverage`'s matrix and gaps, `ivy_visualize`,
`ivy_search`, `ivy_patterns`, `ivy_propagation`), while others already counted from 1: Ivy's own
output, which `ivy_verify`, `ivy_compile` and `ivy_model_info` relay, and `ivy_diagnostics`, which
converts at its boundary. One tool surface thus mixed two counts with nothing in a result saying
which. A reader who opened a coverage row's `file:line` with `Read`, which counts from 1, landed on
the line before the annotation, and a line copied from one tool into another (a search hit into
`ivy_readback(mode="prepare")`) picked the wrong site. Several of the views `ivy_visualize`,
`ivy_coverage` and `ivy_quality` return are built by the same handlers that answer the Language
Server's own `ivy/*` requests, which an editor client reads as editor positions, counted from 0.

**Decision.** An MCP tool's result shows every line of an `.ivy` file counted from 1, in its
structured fields and its text alike, and a tool that takes a line takes it counted from 1. The
conversion happens at the MCP boundary only: the MCP layer builds its own rows with the converted
line, and rewrites the fresh result a shared handler returns before the reply leaves it. The
Language Server's requests and the rows the engine stores keep counting from 0, and so does an
RFC annotation in the semantic model; the model's node of a declaration counts from 1, whether it is
made from a row or from Ivy's reading. A line of 0 in an
MCP result means the item has no location, the meaning it already had for diagnostics: a producer
with no line for an item marks it as such (a pattern with no single line carries `None`; a state
variable with no symbol carries no file), and the boundary shows it as 0, never as line 1. An id
that is a graph key keeps the 0-based line it was built with, because edges and lookups join on
it; an id the MCP layer builds for its own records and searches (`ivy_search`'s `<file>:<line>`)
carries the converted line.

**Alternatives not taken.**

- Keeping the stored count and documenting it per tool. One surface would still mix two counts, and
  every reader would need to know which tool counts which way.
- Converting in the shared handlers. The Language Server's requests would shift with them, and an
  editor client would place every marker one line low.
- Storing lines counted from 1. Every Language Server position the engine builds would need the
  inverse conversion, and the stored indexes would change format.
- Rewriting graph-key ids at the boundary. Every edge and lookup that joins on them would have to
  be rewritten consistently, by text, with nothing to check that one was missed.
- Leaving the inputs counted from 0 while the results count from 1. A line copied from a result
  into an input would pick the line before.

**Consequences.** A line any MCP tool reports opens at the right place with `Read`, and can be
passed to another tool as it is. A result's 0 is never a location. A requirement or invariant id in
`ivy_visualize` or `ivy_coverage`'s gaps still embeds a 0-based line; the row's `line` field is its
location. A preserved coverage output written before this change holds 0-based lines.
