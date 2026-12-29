# ADR-0012 — A requirement is a statement as written

**Status:** accepted 2026-12-26

**Context.** The engine read a requirement wherever Ivy's parser put one. Ivy expands a module at
each `instance` line, so a module's statement was a requirement of every file that instantiates the
module, on the `instance` line, once per instance; a module that nothing instantiates had none. The
statements an expansion puts on one line shared one id, `file:line`, and the graph kept the last of
them. The lexer and the regular expression, which read a file the parser refuses, read the module's
own text instead, so one file had other requirements, ids and targets by which of the three read it.
A loop's invariant, which Ivy turns into an assertion, was counted as an `assert`.

**Terms.** A *requirement* is a `require`, `ensure`, `assume` or `assert` statement as written in a
model file. An *extraction tier* is one of the three readers: Ivy's parser, its lexer, and a regular
expression for a file the lexer refuses.

**Decision.**

- A requirement is counted once, in the file and on the line that hold it. The parser's tier reads a
  module's body as the module declares it and skips each statement an `instance` line expanded. A
  module that nothing instantiates has its requirements too.
- Its id is `file:line:n`: `n` counts, from 0, the requirement statements that start on the line, in
  source order.
- Its target is the action it constrains, by its declared name. Inside a module the module's name
  stands where an instance's would: `mm.go`, and `mm.inner.deep` for an object in the module.
- The three tiers give one file the same ids, targets and kinds. Both light tiers use one reader; the
  regular expression only makes its tokens.
- An id that a graph already holds is a producer's fault. The graph keeps the first row and logs a
  warning that names the id. It neither replaces the row in silence nor stops the build.

**Not covered.**

- The parser's tier still reads a file's assignments where Ivy's parser puts them: a module's on the
  `instance` line, and none in the module's own body. The light tiers read them in the module's body.
- A monitor on a module's parameter (`before act` or `before act.go` in `module m(act)`) is named by the
  module and the parameter: `m.act`, `m.act.go`. Which action it is differs from one `instance` to the
  next, and no reader looks it up: the row is never reported as an orphan, and an action that only such a
  monitor constrains is reported as having no requirement.
- A monitor on an action that another file declares, or that an `instance` inside an object or a
  module makes, is named by its written name on the light tiers (`bar.go` for `o.bar.go`).

**Consequences.**

- A list of the requirements on an instance's action (`bar.go`) shows none of its module's: they are
  on `mm.go`. No reader shows them on the instance's action.
- A count of requirements no longer grows with the number of instances.
- A stored index and a stored requirement graph of an older format are refused and built again.
