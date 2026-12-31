# ADR-0013 — A requirement row holds the tests around its statement

**Status:** accepted 2026-12-26

**Context.** A requirement under `if _generating { … }` is checked only on actions the tester
generates, and one in its `else` only on actions of the implementation under test. A stored row held
the formula and nothing about the blocks around it, so a reader could tell the two apart only by
looking for `_generating` in the formula's text, which most such requirements do not name. The MCP
server answers from the stored index, and the source may have changed since it was built, so the
blocks cannot be read again when a question comes.

**Terms.** The glossary defines *requirement*, *condition* and *generating sense*
([CONTEXT.md](../../CONTEXT.md)). An *extraction tier* is one of the three readers of ADR-0012.

**Decision.**

- A row has two more fields. `conditions` lists the tests around the statement, outermost first, each
  with its kind (`if`, `else` or `while`) and its text. An `else` has its `if`'s test unchanged, never
  a negation the engine made, and an `else if` is two entries. An empty list means that no test
  encloses the statement.
- `generating_sense` is `generating`, `not_generating`, `either`, or `neither` when the tests demand
  both, so that the statement is never checked. The tier that reads the statement works it out from
  the structure. A test demands a sense when the flag, or its negation, is the whole test or one of
  its top-level conjuncts. An `else` demands the opposite only when the flag, or its negation, is the
  whole of the `if`'s test. The antecedent of the requirement's own implication counts as a test
  around it would.
- None in either field means that the tier did not record it. The regular expression's rows have no
  conditions, and a sense only where the formula's own antecedent demands one. A stored row that lacks
  a field is refused.
- Each tier writes a test's text as it writes a formula's: Ivy's printer on the parser's tier, and the
  source's own text on the light tiers. The tiers agree on the kinds and the sense, not on the text.
- A light tier's text ends at the statement's own `;`, else where its block closes. It leaves out
  comments and a proof, and has one space for each run of white space.

**Not covered.** No reader uses the two fields yet: the classifier still looks for the flag in the
formula's text, and no view shows a condition. A variable that only a condition reads has no edge in
the requirement graph.
