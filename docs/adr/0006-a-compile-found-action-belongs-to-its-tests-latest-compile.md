# ADR-0006 — A compile-found action belongs to its test's latest compile

**Status:** accepted 2026-10-23

**Context.** A compile of a test entry point names actions that no parse of any file finds: on minip
the two tests' compiles add 53 such actions to the 42 the parses find, on bgp 125 to 182. The
requirement graph received each one filed under the compiled test at line 0, as an ordinary action.
Every per-file rewrite of the test's rows removed them: the fast scan, the deep index, a re-index of
the test on its first open or its save, and the includer pass after a module's save. So the first
open of each test after a full index lost them, and a re-index lost every one: on the natural path
only the re-index's own bulk compile put them back, and nothing did when that compile was off, was
skipped because the first one still ran, or failed. Each was also filed under whichever test's
compile delivered first, which varies by run, and it carried a hint at line 0 of that test that
named a library action the test cannot monitor there. A parse that found an action of the same name
after a compile left the compile's line-0 node in place.

**Decision.** The requirement graph keeps each test's compile-found actions in a set of its own,
apart from the parsed actions, and its action list is the union of both. A test's set belongs to its
latest successful compile: no rewrite or removal of the test's rows touches it; a newer compile of
the test, by the compile manager's order of submission, replaces it, and a result without an order
compares with nothing, so it replaces too; an older result, a failed compile or a stale one changes
nothing. Clear cache forgets every set, and a test gone from disk takes its own. When the graph is
rebuilt, the graph that replaces it takes every set, and a set recorded on the old graph after that
reaches the new one. A parsed action of the same name wins, whichever lands first. An action several
tests' compiles find is one node, filed under the first of those tests by path, and it stays while
any of their sets holds it. The sets are never stored with the graph, so its stored format is
unchanged.

Readers that list or count the graph's actions, the whole action list, its totals, completion and
the views, include compile-found actions. Readers that answer for one file never attribute one to a
line: the coverage hints, the suggestions for a file and an action list filtered by file leave them
out.

**Alternatives not taken.**

- Re-applying the compile results the manager holds after each rebuild. A test's first open and a
  module's save invalidate those results, so nothing is held to re-apply.
- Holding compile results that arrive while a re-index runs, and applying them when it ends. It
  leaves the first open and the includer pass losing them.
- Accepting the loss because the re-index's own bulk compile restores them. Nothing restores them
  when that compile is off, skipped or failing, or after an open or a save.
- An origin mark on each action node. An action two tests' compiles find would follow whichever test
  filed it.
- Keeping the line-0 hints. Every publish of a compiled test would carry one per compile-found action
  (up to 111 on one bgp test), each naming a library action at a line that does not declare it.
- Filing a shared action under the test whose compile delivered first. It varies by run.

**Consequences.** The live graph holds a test's compile-found actions from its first compile until a
newer one, across opens, saves, includer passes and re-indexes. A scoped view of a test shows the
compile-found actions filed under that test, so a test that shares most of them with a test earlier
by path shows few. A stored index never holds them; a server that starts from one gains them from
its bulk compile.
