# ADR-0002 — A compile writes no row into the semantic model

**Status:** accepted

**Context.** The semantic model holds, for each file, the rows the analysis tiers derive
from it. Tier 1 reads a file's comments and writes its annotation rows. Tier 2 reads its
parse and writes its symbol and type rows. A third pass compiles the enclosing test. After
a successful compile the engine also wrote rows made from the compile record: one per sort,
symbol and action of the whole compiled module, filed under the compiled test's path at
line 0, at the top rank. An update of the model removes every row of a file at or below the
update's rank. So the test file's own symbol and type rows went, and its annotation rows
came back relabelled at the top rank, where neither analysis tier can remove or replace
them. A requirement tag removed from a test file's source, or changed on its line, kept its
old row until the server restarted, and the coverage tool reads those rows. The rows the
compile wrote answered no reader's question about the test file: they describe the whole
compiled module, at no line.

**Decision.** A successful compile writes no row and no edge into the semantic model, on
the single-compile path and on the bulk path. Its record stays in the compiler manager,
where the `ivy/compiledModel` command reads it. The requirement graph still receives the
actions only a compile finds. A file's rows are written, replaced and removed by the two
analysis tiers alone, so they depend on the file's content and on nothing else.

**Alternatives not taken.**

- *Rows under a key of their own.* The model indexes every row by name whatever it is filed
  under, so the compile's rows would leave the by-file readers and stay visible to every
  by-name reader.
- *Rows under the test's path, with the update limited to the compile's own earlier rows.*
  The rows would still describe the whole compiled module, at line 0.
- *Measuring first which names only a compile supplies.* That count is not known.

**Consequences.** Hover's signature block, completion's detail string and call hierarchy's
incoming calls lose what only a compile row carried, and call hierarchy falls back to its
text scan more often. A reader that wants a compile fact asks the compiler manager. The hint
that pairs same-named symbol rows across files no longer pairs compile rows, because none
exist. A running server keeps the rows it has already written until it restarts.
