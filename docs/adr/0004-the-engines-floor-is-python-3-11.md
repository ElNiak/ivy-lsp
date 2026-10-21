# ADR-0004 — The engine's floor is Python 3.11

**Status:** accepted 2026-10-06

**Context.** The engine declared Python 3.10 and later, and kept three branches that chose
between the builtin `BaseExceptionGroup` and the `exceptiongroup` backport by interpreter
version, with the backport as a dependency on 3.10 alone. One of its consumers does not run
on 3.10: the Serena fork requires 3.11 or later. Python 3.10 reached end of life on 2026-10-01.
The servers, though, ran from an environment built on 3.10, so moving the floor first meant
moving the environments.

**Decision.** The engine supports Python 3.11 and later, and names and tests 3.11 only:
`requires-python = ">=3.11"` with no ceiling, one version classifier, a CI matrix of 3.11,
and 3.11 for black, mypy and pyright. A newer interpreter is neither refused nor claimed. The
version branches, the backport and the test branches go.

The engine refuses to start below the floor. `ivy_lsp/__main__.py` imports
`ivy_lsp/python_floor.py` before anything else, and that module exits with one line that names
the floor and the interpreter it found. Every engine start passes there: the console entry,
`python -m ivy_lsp`, the MCP server, and the Language Server with its sidecar. The compile and
index-pool children are spawned on their server's interpreter, which has passed the check.
Without it, an environment built before the floor moved would keep starting the engine, and
the first exception to reach a handler that names the builtin would raise a `NameError` in
place of the real error.

The check sits at the start and not in the package, so code that only imports the engine's
modules is not refused. The plugin's test suite reads the engine that way, from an environment
that is still on 3.10; a check in the package stopped 79 of those tests.

**Alternatives not taken.**

- Keep 3.10 and collapse the three branches onto the backport, made an unconditional
  dependency. It keeps a dependency the supported interpreters do not need, and Serena still
  cannot run on 3.10.
- Keep 3.10 and keep the branches, as support for a runtime the engine still serves. Every
  branch stays a second path that the suite, run on one interpreter, does not cover.
- Refuse only by the declaration, or log the interpreter at start without refusing. Neither
  stops an existing 3.10 environment from starting the engine.

**Consequences.** The servers' environments moved to Python 3.11 before the floor did; the
cost accepted is that move. Starting the engine under 3.10 now stops with the line above.
Importing its modules under 3.10 still works for as long as they use nothing newer than 3.10;
that is no longer promised. The check is the one place in `ivy_lsp/` that reads
`sys.version_info`, and its module keeps to Python 3.6 syntax so that an older interpreter
reaches it.
