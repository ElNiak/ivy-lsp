# ADR-0007 — A stored index holds the include graph as the server resolves it

**Status:** accepted 2026-10-23

**Context.** The offline index builder resolved each include by basename among the protocol's own
files, the first in its manifest's order, and dropped every other include. A stored index therefore
recorded no edge into another protocol's file and none into Ivy's standard library: apt's tests
include `quic_utils/quic_time.ivy` and `quic_utils/random_value.ivy`, and every protocol includes the
standard library. A start from stored indexes and a scan held different include graphs. Since an
export row holds only its own file's declarations, a placed test whose exports sit only in another
protocol's files had a scope on a scan and none on a stored start, and the scopes the MCP tools read
from a stored index were closures over the protocol's own files. Two files with one basename resolved
to whichever the manifest listed first, where the server resolves from the including file's own
folder. The builder's include names also came from the parse, which lists every module the parser
pulled in, not the `include` lines a server's scan reads.

**Decision.** The builder resolves each file's own `include` lines as the server does: the including
file's own folder, then the workspace's layers, then Ivy's standard library. It reads another
protocol's files it reaches for their own includes in turn, and stops at a standard-library file, as a
scan does. A path outside the protocol is stored relative to the protocol's own directory
(`../quic/quic_utils/quic_time.ivy`), and every reader normalizes it where it joins it. The stored
edges, the stored scopes and the scopes in the stored requirement graph hold the files a scan's hold.
Another protocol's export lines count towards a stored scope's kind and its actions; their row is not
stored. The manifest lists every file outside the protocol that the stored graph names, with its
modification time and digest, beside the protocol's own files, and both staleness checks count a
removed or changed one, in their total as in their changes. A file outside the workspace root and
outside every protocol is left out and logged; one of a protocol whose folder is a link is stored by
the link's path (`../quic/...`), wherever the link leads. A file of a standard library inside the
workspace root keeps its real place there, also where a protocol's link leads to it. A stored scope
loads with canonical absolute paths. (Since 2026-10-24 a stored index holds its test scopes only in
its requirement graph, whose readers canonicalize their paths, and no `scopes/` folder is written or
read; that change kept the format number.) The stored-index format number is raised.

**Alternatives not taken.**

- Completing the graph when the Language Server loads a stored index. It costs about two seconds per
  start, and the MCP tools' stored scopes stay closures over the protocol's own files.
- Accepting the difference and writing it down. A stored start keeps disagreeing with a scan.
- Storing every path relative to the workspace root, or naming the other protocol. Own paths would
  change form, and a qualified name needs a joining rule of its own.
- Vouching only for the files a stored edge names directly, or for none. A changed file two includes
  away would go unnoticed.
- Storing only the edges from the protocol's own files. A start would take the second hop from the
  other protocol's index, and lose it whenever that index is not loaded.
- Building the edges from the parse's include names. A stored closure would gain standard-library
  files that only other standard-library files include, which no scan reaches.
- Leaving the standard library out of the stored graph. A stored closure would differ from a scan's.
- Fixing basename resolution separately. Two files with one basename would keep resolving in the
  manifest's order until then.

**Consequences.** A start from stored indexes and a scan hold the same include graph and find the
same test entry points, also for a test whose exports sit in another protocol's files, provided that
protocol's index is loaded too: its export rows come from its own index. A change to another
protocol's file, or to a standard-library file, that a stored graph names makes the including
protocol's index stale. A new file that would win a resolution elsewhere is not noticed until a
rebuild, as inside one protocol. With the standard library installed outside the workspace root, a
stored graph holds none of its files, unless a protocol's link leads to them, while a scan's does. A
tool's `scope=` argument reads a stored scope by the same absolute paths it compares files with.
(Since 2026-10-24 no MCP tool takes `scope=`: a test is named by its path, and its closure is read
from the requirement graph.) Stored indexes of the previous format are not loaded and must be rebuilt.
