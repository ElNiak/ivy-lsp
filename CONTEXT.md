# ivy-lsp

The Ivy language server and MCP engine. This file is the canonical glossary of the engine's domain:
when a term here conflicts with wording in a docstring, a comment, the README or the docs, this file
wins and the other should be corrected. The plugin that drives the engine keeps its own glossary,
and a term defined there keeps its meaning there.

It currently covers how the engine runs Ivy, under "Running Ivy". Add other areas here as they are
settled, never in a docstring.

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
