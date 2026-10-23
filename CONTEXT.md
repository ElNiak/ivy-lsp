# ivy-lsp

The Ivy language server and MCP engine. This file is the canonical glossary of the engine's domain:
when a term here conflicts with wording in a docstring, a comment, the README or the docs, this file
wins and the other should be corrected. The plugin that drives the engine keeps its own glossary,
and a term defined there keeps its meaning there.

It currently covers how the engine runs Ivy, under "Running Ivy"; what it counts as a test, under
"Tests"; what it answers about a document the client has not saved, under "Unsaved documents"; how it
refreshes the workspace, under "Refreshing the workspace"; and where it serves its MCP tools, under
"Serving the tools". Add other areas here as they are settled, never in a docstring.

## Language

### Running Ivy

**Ivy run**:
One run of one Ivy tool — the checker, the compiler or the model display — or of the public-action
probe, on one file. The file is opened through its staged copy, and Ivy starts under the server's
own interpreter. The output is parsed once, and each diagnostic keeps the file Ivy named for it.
_Avoid_: launch (a start of Claude Code, in the plugin's glossary), tool call (one MCP call may make
several runs), verification (only the checker verifies).

**Readiness**:
Whether the server's own interpreter can import the Ivy module a run would start. The editor, the
save-time check, the MCP tools and the server's status all read this one answer. A run that is not
ready starts nothing and says why.
_Avoid_: availability on PATH (a console script never runs), install mismatch (a separate gate on
the tools: the Ivy a process imports differs from the canonical one).

**Include closure**:
The files one compile reads: the file and every file its includes reach, resolved as the compiler
resolves them, in the compile's directory and then Ivy's standard library for the file's language
version. A compile's cache key covers the text it was given, the real path and bytes of every
other file in its closure, the include names that resolved nowhere, and the compile's directory.
_Avoid_: include graph (the indexer's stored graph, resolved by the parser's rule, which looks in
the including file's own directory first and can name a different file), dependencies (a layer's
dependency layers, or a package's), imports (an Ivy `import` declares an action and reads no file).

**Stale compile result**:
A compile result from which no enrichment is taken: its include closure changed while it compiled,
or its own file on disk no longer holds the text it compiled, when it held it at submission, or
the compile manager withdrew it (superseded by a submission of the same file asked for later, or
cancelled). Re-analysing a file, or holding unsaved text, never makes a compile result stale.
_Avoid_: generation (the re-index's event counter), outdated.

### Tests

**Test entry point**:
A file placed and named as a test (a folder on its path ends in `_tests`, its name contains `_test`)
such that a file its includes reach in the include graph has exports. The engine compiles it as a
tester.
_Avoid_: test file (`list_test_files` lists every test scope, harnesses included), file with exports (a
harness has them; a stream test has none of its own), entry file.

**Test scope**:
The files a test entry point's or a verification harness's includes reach in the include graph, and
their exports.
_Avoid_: include closure (what one compile reads, resolved as the compiler resolves; a scope is built
from the include graph), mirror (the endpoint view built from a scope).

**Test base**:
A file with its own export lines that tests include, such as `quic_server_test.ivy`; it is itself a
test entry point.
_Avoid_: shared test, test helper (a test base is itself a test entry point).

**Verification harness**:
A file with its own export lines outside the test placement; it is verified, never compiled as a
tester.
_Avoid_: verification test, test (it is never compiled as a tester).

### Unsaved documents

**Unsaved text**:
The text of an open document that differs from what the index last read from the file on disk. It exists
from the client's change until the document is saved or closed. An editor can hold it for long; Claude
Code's client saves each edit at once, so its documents hold none between edits.
_Avoid_: dirty (it once meant "touched this session"), in-flight edit, buffer (the client's copy, saved or
not).

**Unsaved overlay**:
The engine's record of the documents that hold unsaved text. What the engine answers about such a
document (its symbols, its includes, its requirements, the references and edits in it) comes from that
text, not from the file on disk, and an MCP result that used any names those documents.
_Avoid_: session overlay (a session is a Claude Code session in the plugin's glossary), overlay alone
(the plugin's workflow overlay), dirty layer, view.

### Refreshing the workspace

**Staging folder**:
The server's folder of links, one set per layer, through which an Ivy file's includes resolve the way the Ivy
compiler finds them; an Ivy run opens a file through its staged copy there. It lives as long as the server and is
rebuilt in place, never moved.
_Avoid_: cache, staging cache.

### Serving the tools

**Sidecar**:
The MCP server a Language Server runs inside its own process, so an editor and an agent share one
index.
_Avoid_: MCP process (the standalone server the plugin launches).
