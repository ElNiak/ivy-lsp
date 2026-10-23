# ADR-0005 — A test is identified by its placement and name

**Status:** accepted 2026-10-23

**Context.** The engine treated a file as a test when its own text had an `export` line, and it
decided this in several places, among them the live scope build, the offline index builder's copy
of it, the start-up passes' entry points and the save path, which tested the saved text with a
regular expression. A test whose exports all come from the file it includes, such as
`quic/quic_tests/server_tests/quic_server_test_stream.ivy` (`include quic_server_test` and two
`attribute` lines), was therefore a test on a start from a stored index, whose export rows carried
the included file's exports, and on no cold start; it was never compiled or deep-checked on its own
save. A file with export lines of its own that is not placed and named as a test was compiled as a
tester: `quic/tls_stack/tls_test.ivy`, under no tests folder, and
`bgp/bgp_tests/verification/bgp_verify_error_queue.ivy`, a verify-only file whose name lacks
`_test`. Export rows also carried every included file's exports with that file's line numbers,
because the parser inlines what a file includes. PANTHER finds a test by its place under a
protocol's tests folders.

**Decision.** A test entry point is a file placed and named as a test, a folder on its path below
its protocol directory ending in `_tests` and its name containing `_test`, whose include graph
reaches exports. A file with export lines of its own outside that placement is a verification
harness. Both have a test scope, so scoping, mirrors and the on-save deep check work for both; only
a test entry point is compiled as a tester, on save, from the editor, in the start-up bulk compile
and in "Recompile all". One constant and one function decide it for the live indexer, the offline
index builder, the start-up passes, the save path, the editor's commands and `ivy_model_info`;
only a save pipeline built without a resolver still reads a file's own `export` lines.

An export row holds only the declarations located in its own file; an `instance` line's expansion
is located at that line and stays. The stored index's format number is raised, and a stored index
of another format is not loaded.

**Alternatives not taken.**

- Any export in the include closure, the old warm start's behaviour. It keeps verification
  harnesses compiled as testers, and it depends on how the rows were built.
- A file whose include graph reaches exports and that no other file includes. A test base that
  other tests include would stop being a test.
- The two folder levels PANTHER's compile commands use, `<x>_tests/<y>_tests/<name>`, or a
  `*_test_*` name. Each misses tests that are placed one level deep or named otherwise.
- Fixing identity alone and leaving the export rows as the parser builds them. A stored row would
  still name an included file's declarations at that file's line numbers.
- A field in `.ivyworkspace` for the pattern. That file declares layers only.

**Consequences.** A test whose exports come from what it includes is a test on every start path, and
is compiled and deep-checked on its save. A verification harness keeps its scope and its on-save
check and is never compiled as a tester; the editor's compile answers that no test entry point
encloses it. A file under no protocol directory is placed by its path below the workspace root.
Stored indexes of the previous format must be rebuilt; a build of all protocols does so, because
the status check reads another format as stale. An older engine loads an index of the new format
without checking it, so a shared index is rebuilt once the servers that read it run this engine.
Identity read from a stored index can still differ
from a cold start for a test whose exports sit only in another protocol's files, because a stored
include graph holds no edge across protocols; that is a later change.
