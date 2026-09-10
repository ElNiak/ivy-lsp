r"""Canonical compiled regexes for Ivy **source declarations**.

Every regex in this package that matches a declaration in `.ivy` source belongs
here, and consumers import rather than re-compile. `tests/test_ivy_pattern_canonicalisation.py`
guards against re-duplication.

Charter -- what belongs here and what does not
----------------------------------------------

**In scope: Ivy source declarations.** `object`, `module`, `isolate`, `action`,
`export`, `import`, `before`/`after`/`around`, `implement`, `include`,
`relation`, `function`, `type`, `individual`, `instance`, `variant`.

**Out of scope: tool output.** Regexes that parse `ivy_check` stdout, a
`PASS`/`FAIL` result line, or a parser error string stay with their consumer.
The two families are structurally incompatible, not merely differently scoped:
a counterexample line scraped from stdout carries no trailing semicolon, while
`ASSERTION_RE` below *requires* one. Merging them would break both.

**Grandfathered.** `ASSERTION_RE`, `BRACKET_TAG_RE` and `BRACKET_BLOCK_RE` match
statements and annotations rather than declarations. They predate this charter
and keep their importers; the charter governs what is *added*, and is not an
eviction order.

Anchors
-------

Declaration patterns anchor with `^\s*` (start of line, any indentation).
Two deliberate exceptions carry `TOPLEVEL` in their name and anchor at column
zero, because for those consumers the column *is* the test -- allowing leading
whitespace changes what the check means, not merely how many hits it returns.

Shape families
--------------

Several keywords need more than one shape, so the name says which:

* bare (`MONITOR_RE`, `ACTION_RE`) -- "a declaration of this kind exists here",
  capturing the name.
* `_SIG_` (`ACTION_SIG_RE`) -- also captures the parameter and return lists.
* `_BLOCK_` (`MONITOR_BLOCK_RE`, `IMPLEMENT_BLOCK_RE`, `ACTION_BLOCK_RE`) --
  captures keyword *and* name and requires the opening `{`, for callers that
  then walk brace depth to find the body. A bare pattern is **not** a drop-in
  for these: it neither captures the keyword nor locates the brace.

`monitor` means the specification hooks `before` / `after` / `around`.
`implement` supplies an implementation body and is a different thing, so it has
its own constants. Callers that must scan *both* -- requirement text does live
inside `implement` blocks -- compose the two rather than widening `MONITOR_RE`.
"""

from __future__ import annotations

import re

# Keyword alternations. The composed constants below build from these so a
# keyword list lives in exactly one place.
_CONTAINER_KW = "object|module|isolate"
_MONITOR_KW = "before|after|around"
_STATE_KW = "relation|function|individual|var"

# The keywords that introduce a *named, navigable* declaration, published as a
# fragment rather than a compiled pattern because its one consumer
# (`lsp/navigation/definition.py`) needs its own anchoring and a `\w+` capture:
# it compares the captured name against `word.split(".")[-1]`, so the usual
# `[\w.]+` would capture `foo` out of `object foo.bar` and never match. D9's
# "consumers compose unions" is exactly this case -- the keyword set is shared,
# the capture shape is not. `var` is deliberately absent: it is a local binding
# inside an action body, not a navigable declaration.
NAVIGABLE_DECL_KW = "action|relation|function|individual|type|module|object|isolate"


# ---------------------------------------------------------------------------
# Grandfathered: statements and annotations, not declarations (see charter)
# ---------------------------------------------------------------------------

ASSERTION_RE = re.compile(r"^\s*(require|ensure|assume|assert)\s+.+;\s*$", re.MULTILINE)

BRACKET_TAG_RE = re.compile(r"#\s*\[")

# Captures the bracket-block contents (group 1) of a tag annotation, e.g.
# matches `# [rfc9000:4.1, rfc9000:8.1]` and group 1 is `rfc9000:4.1, rfc9000:8.1`.
BRACKET_BLOCK_RE = re.compile(r"#\s*\[([^\]]+)\]")


# ---------------------------------------------------------------------------
# Includes
# ---------------------------------------------------------------------------

INCLUDE_RE = re.compile(r"^\s*include\s+(\w+)", re.MULTILINE)


# ---------------------------------------------------------------------------
# Containers
# ---------------------------------------------------------------------------

OBJECT_RE = re.compile(r"^\s*object\s+([\w.]+)", re.MULTILINE)

MODULE_DECL_RE = re.compile(r"^\s*module\s+([\w.]+)\s*(?:\(([^)]*)\))?", re.MULTILINE)

ISOLATE_RE = re.compile(r"^\s*isolate\s+([\w.]+)", re.MULTILINE)

# Union variant: group 1 is the keyword, group 2 the name. For consumers that
# treat the three container kinds as one family in a single pass.
CONTAINER_DECL_RE = re.compile(
    rf"^\s*({_CONTAINER_KW})\s+([\w.]+)\s*(?:=\s*\{{)?", re.MULTILINE
)


# ---------------------------------------------------------------------------
# Actions, exports and imports
# ---------------------------------------------------------------------------

# The optional `export` prefix matters: `export action foo` is a single
# declaration, and a pattern without the prefix silently misses it.
ACTION_RE = re.compile(r"^\s*(?:export\s+)?action\s+([\w.]+)", re.MULTILINE)

ACTION_SIG_RE = re.compile(
    r"^\s*action\s+([\w.]+)\s*(?:\(([^)]*)\))?(?:\s*returns\s*\(([^)]*)\))?",
    re.MULTILINE,
)

ACTION_BLOCK_RE = re.compile(
    r"^\s*(?:export\s+)?action\s+([\w.]+)\s*(?:\([^)]*\))?"
    r"\s*(?:returns\s*\([^)]*\))?\s*=\s*\{",
    re.MULTILINE,
)

# Permissive: matches both `export foo` and `export action foo`. The bare form
# is overwhelmingly the common one in real models, so a pattern requiring the
# literal `action` keyword misses most of the corpus -- which is precisely how
# the LSP and MCP sides of the no-monitor check came to disagree by an order of
# magnitude. Prefer this over EXPORT_ACTION_RE unless you specifically mean the
# `export action` spelling.
EXPORT_RE = re.compile(r"^\s*export\s+(?:action\s+)?([\w.]+)", re.MULTILINE)

IMPORT_RE = re.compile(r"^\s*import\s+(?:action\s+)?([\w.]+)", re.MULTILINE)

# Strict: `export action foo` only. Kept for callers that genuinely mean that
# spelling; see EXPORT_RE above before reaching for it.
EXPORT_ACTION_RE = re.compile(r"^\s*export\s+action\s+([\w.]+)", re.MULTILINE)


# ---------------------------------------------------------------------------
# Monitors and implementations
# ---------------------------------------------------------------------------

MONITOR_RE = re.compile(rf"^\s*(?:{_MONITOR_KW})\s+([\w.]+)", re.MULTILINE)

IMPLEMENT_RE = re.compile(r"^\s*implement\s+([\w.]+)", re.MULTILINE)

MONITOR_BLOCK_RE = re.compile(
    rf"^\s*({_MONITOR_KW})\s+([\w.]+)\s*(?:\([^)]*\))?\s*\{{", re.MULTILINE
)

IMPLEMENT_BLOCK_RE = re.compile(
    r"^\s*(implement)\s+([\w.]+)\s*(?:\([^)]*\))?\s*\{", re.MULTILINE
)


# ---------------------------------------------------------------------------
# State declarations
# ---------------------------------------------------------------------------

RELATION_RE = re.compile(r"^\s*relation\s+([\w.]+)\s*(?:\(([^)]*)\))?", re.MULTILINE)

# Column-zero anchored on purpose: for the structural scope check the column IS
# the test. Allowing indentation there took one check from 4 findings to 111
# across 25 files, because it stopped distinguishing a top-level declaration
# from a nested one.
RELATION_TOPLEVEL_RE = re.compile(r"^relation\s+([\w.]+)", re.MULTILINE)

FUNCTION_RE = re.compile(
    r"^\s*function\s+([\w.]+)\s*(?:\(([^)]*)\))?(?:\s*:\s*(\w+))?",
    re.MULTILINE,
)

TYPE_RE = re.compile(r"^\s*type\s+([\w.]+)(?:\s*=\s*\{([^}]+)\})?", re.MULTILINE)

# Same declaration shape as FUNCTION_RE, and for the same reason: `individual`
# takes an optional parameter list and an optional sort, so groups are
# (name, params, sort). Requiring the `: sort` suffix -- as this did until
# 2026-09-10 -- silently missed the parameterised spelling
# `individual foo(X:t) : bool`; measured at 3 of the corpus's 174 individual
# declarations. Both consumers already guarded on a falsy sort, so they were
# written for this shape before the pattern produced it.
INDIVIDUAL_RE = re.compile(
    r"^\s*individual\s+([\w.]+)\s*(?:\(([^)]*)\))?(?:\s*:\s*(\w+))?",
    re.MULTILINE,
)

# Union variant over the state-carrying declarations.
STATE_VAR_RE = re.compile(rf"^\s*(?:{_STATE_KW})\s+([\w.]+)", re.MULTILINE)


# ---------------------------------------------------------------------------
# Instances and variants
# ---------------------------------------------------------------------------

INSTANCE_RE = re.compile(
    r"^\s*instance\s+([\w.]+)\s*:\s*([\w.]+)\s*(?:\(([^)]*)\))?", re.MULTILINE
)

# General declaration form. The `variant this of X = struct {...}` spelling is a
# design idiom rather than a declaration shape, and stays with the idiom
# detector that cares about the struct body.
VARIANT_RE = re.compile(r"^\s*variant\s+([\w.]+)\s+of\s+([\w.]+)", re.MULTILINE)
