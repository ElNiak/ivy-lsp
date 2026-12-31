r"""Canonical compiled regexes for Ivy **source declarations**.

Every regex in this package that matches a declaration in `.ivy` source belongs
here, and consumers import rather than re-compile.
`tests/test_ivy_pattern_canonicalisation.py` guards against re-duplication.

Charter -- what belongs here and what does not
----------------------------------------------

**In scope: Ivy source declarations.** `object`, `module`, `isolate`, `action`,
`export`, `import`, `before`/`after`/`around`, `implement`, `include`,
`relation`, `function`, `type`, `individual`, `instance`, `instantiate`,
`variant`.

**Out of scope: tool output.** Regexes that parse `ivy_check` stdout, a
`PASS`/`FAIL` result line, or a parser error string stay with their consumer.
The two families are structurally incompatible, not merely differently scoped:
a counterexample line scraped from stdout carries no trailing semicolon, while
a statement in source ends with one. Merging them would break both.

**Grandfathered.** `BRACKET_BLOCK_RE` matches an annotation rather than a
declaration. It predates this charter and keeps its importers; the charter
governs what is *added*, and is not an eviction order.

Anchors
-------

Declaration patterns anchor with `^[^\S\n]*`: the start of a line, then any
indentation that stays on that line. Not `^\s*`: under `re.MULTILINE`, `\s` also
matches a newline, so the match for a declaration that follows a blank line
would start on the blank line, and every line or position taken from
`m.start()` would name the blank line instead of the declaration. A scan of a
block body has the same shape, since `^` also matches where the body starts,
right after `{`. `tests/test_ivy_regex_indentation.py` refuses a multiline
pattern that opens with `^\s*` anywhere in the package.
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
_DEFINABLE_KW = "relation|function"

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
# Grandfathered: an annotation, not a declaration (see charter)
# ---------------------------------------------------------------------------

# Captures the bracket-block contents (group 1) of a tag annotation, e.g.
# matches `# [rfc9000:4.1, rfc9000:8.1]` and group 1 is `rfc9000:4.1, rfc9000:8.1`.
BRACKET_BLOCK_RE = re.compile(r"#\s*\[([^\]]+)\]")


# ---------------------------------------------------------------------------
# Includes
# ---------------------------------------------------------------------------

INCLUDE_RE = re.compile(r"^[^\S\n]*include\s+(\w+)", re.MULTILINE)


# ---------------------------------------------------------------------------
# Containers
# ---------------------------------------------------------------------------

OBJECT_RE = re.compile(r"^[^\S\n]*object\s+([\w.]+)", re.MULTILINE)

MODULE_DECL_RE = re.compile(
    r"^[^\S\n]*module\s+([\w.]+)\s*(?:\(([^)]*)\))?", re.MULTILINE
)

# Union variant: group 1 is the keyword, group 2 the name. For consumers that
# treat the three container kinds as one family in a single pass.
CONTAINER_DECL_RE = re.compile(
    rf"^[^\S\n]*({_CONTAINER_KW})\s+([\w.]+)\s*(?:=\s*\{{)?", re.MULTILINE
)


# ---------------------------------------------------------------------------
# Actions, exports and imports
# ---------------------------------------------------------------------------

# The optional `export` prefix matters: `export action foo` is a single
# declaration, and a pattern without the prefix silently misses it.
ACTION_RE = re.compile(r"^[^\S\n]*(?:export\s+)?action\s+([\w.]+)", re.MULTILINE)

# The `export` or `import` prefix matters as ACTION_RE's does: `import action
# foo(x:t)` declares `foo`. The prefix stays on the action's own line
# (`[^\S\n]+`), so an `export` alone on the line above leaves the match on the
# `action` line, where Ivy's parser places the declaration. Non-capturing, so the
# name, parameters and returns stay groups 1 to 3.
ACTION_SIG_RE = re.compile(
    r"^[^\S\n]*(?:(?:export|import)[^\S\n]+)?action\s+([\w.]+)"
    r"\s*(?:\(([^)]*)\))?(?:\s*returns\s*\(([^)]*)\))?",
    re.MULTILINE,
)

ACTION_BLOCK_RE = re.compile(
    r"^[^\S\n]*(?:export\s+)?action\s+([\w.]+)\s*(?:\([^)]*\))?"
    r"\s*(?:returns\s*\([^)]*\))?\s*=\s*\{",
    re.MULTILINE,
)

# Permissive: matches both `export foo` and `export action foo`. The bare form
# is overwhelmingly the common one in real models, so a pattern requiring the
# literal `action` keyword misses most of the corpus -- which is precisely how
# the LSP and MCP sides of the no-monitor check came to disagree by an order of
# magnitude.
EXPORT_RE = re.compile(r"^[^\S\n]*export\s+(?:action\s+)?([\w.]+)", re.MULTILINE)

IMPORT_RE = re.compile(r"^[^\S\n]*import\s+(?:action\s+)?([\w.]+)", re.MULTILINE)

# ---------------------------------------------------------------------------
# Monitors and implementations
# ---------------------------------------------------------------------------

MONITOR_RE = re.compile(rf"^[^\S\n]*(?:{_MONITOR_KW})\s+([\w.]+)", re.MULTILINE)

MONITOR_BLOCK_RE = re.compile(
    rf"^[^\S\n]*({_MONITOR_KW})\s+([\w.]+)\s*(?:\([^)]*\))?\s*\{{", re.MULTILINE
)

IMPLEMENT_BLOCK_RE = re.compile(
    r"^[^\S\n]*(implement)\s+([\w.]+)\s*(?:\([^)]*\))?\s*\{", re.MULTILINE
)

# A mixer action's name, not source text. Ivy's parser makes an ActionDecl of
# every monitor and ``implement`` block, named by ``make_mixin_name``: the
# target's name plus ``[beforeN]``, ``[afterN]``, ``[aroundN]`` or
# ``[implementN]``, where N is the parser's process-global label counter.
# Groups: the target, the kind, N. The target is everything before the last
# suffix, so a target with brackets of its own keeps them: a monitor of an
# instance of a parameterised module is named like
# ``vector[tls.extension].spec.set[after4554]``.
#
# Keep ``implement`` among the kinds: full-mode extraction reads requirements
# out of ``implement`` blocks, and 12 requirement lines live in 5 of them, so
# narrowing the pattern would delete the AST path's own extraction.
MIXER_NAME_RE = re.compile(r"^(.+)\[(before|after|around|implement)(\d+)\]$")

# The labels in a declaration's name that Ivy numbers from the same counter: a
# mixer's suffix (and an assertion's ``asrt``), and the generated name of a
# definition, an interpretation, a native block, a property, an axiom, a
# conjecture, an invariant, a schema and a theorem (``append[after133]``,
# ``def107``): Ivy's whole prefix list. Groups: the bracketed kind, else the
# name's kind. One declaration parsed twice in a process carries two numbers.
IVY_NUMBERED_LABEL_RE = re.compile(
    r"\[(before|after|around|implement|asrt)\d+\]"
    r"|\b(axiom|conj|def|interp|invar|native|prop|sch|thm)\d+\b"
)


# ---------------------------------------------------------------------------
# State declarations
# ---------------------------------------------------------------------------

RELATION_RE = re.compile(
    r"^[^\S\n]*relation\s+([\w.]+)\s*(?:\(([^)]*)\))?", re.MULTILINE
)

# Groups: the name, the parameter list, the sort, read whole when dotted
# (`ip.addr`).
FUNCTION_RE = re.compile(
    r"^[^\S\n]*function\s+([\w.]+)\s*(?:\(([^)]*)\))?(?:\s*:\s*([\w.]+))?",
    re.MULTILINE,
)

TYPE_RE = re.compile(r"^[^\S\n]*type\s+([\w.]+)(?:\s*=\s*\{([^}]+)\})?", re.MULTILINE)

# Same declaration shape as FUNCTION_RE, and for the same reason: `individual`
# takes an optional parameter list and an optional sort, so groups are
# (name, params, sort). Requiring the `: sort` suffix -- as this did until
# 2026-09-10 -- silently missed the parameterised spelling
# `individual foo(X:t) : bool`; measured at 3 of the corpus's 174 individual
# declarations. Both consumers already guarded on a falsy sort, so they were
# written for this shape before the pattern produced it. A dotted sort is read
# whole (`ip.addr`).
INDIVIDUAL_RE = re.compile(
    r"^[^\S\n]*individual\s+([\w.]+)\s*(?:\(([^)]*)\))?(?:\s*:\s*([\w.]+))?",
    re.MULTILINE,
)

# Union variant over the state-carrying declarations.
STATE_VAR_RE = re.compile(rf"^[^\S\n]*(?:{_STATE_KW})\s+([\w.]+)", re.MULTILINE)

# A sort as written after `:`: a dotted name, each part optionally subscripted.
_SORT = r"\w+(?:\[[^\]]*\])?(?:\.\w+(?:\[[^\]]*\])?)*"

# A `relation` or `function` whose signature is directly followed by `=`: the
# `=` opens the body that defines its value, so the declaration is derived and
# no state variable. Group 1 is the name and starts where RELATION_RE's and
# FUNCTION_RE's group 1 starts for the same declaration. An `=` further on
# belongs to whatever is declared next.
DEFINABLE_BODY_RE = re.compile(
    rf"^[^\S\n]*(?:{_DEFINABLE_KW})\s+([\w.]+)\s*(?:\([^)]*\))?"
    rf"(?:\s*:\s*{_SORT})?\s*=",
    re.MULTILINE,
)

# A `parameter` or `var` declaration. Groups: the name, the sort by `_SORT`, so a
# dotted or bracketed sort reads whole: `parameter p : t` and `var v : t` give
# `t`, `parameter flag : bool = true` gives `bool`. The sort is optional, as
# INDIVIDUAL_RE's is: a declaration with none still matches, its sort None.
PARAMETER_VAR_RE = re.compile(
    rf"^[^\S\n]*(?:parameter|var)\s+([\w.]+)(?:\s*:\s*({_SORT}))?", re.MULTILINE
)

# An `alias` declaration. Groups: the name, the aliased sort by `_SORT`:
# `alias a = t` gives `t`, `alias b = ip.addr` gives `ip.addr`.
ALIAS_RE = re.compile(rf"^[^\S\n]*alias\s+([\w.]+)\s*=\s*({_SORT})", re.MULTILINE)

# A `definition` declaration. Groups: the name, the parameter list or None:
# `definition g(X:t) = X` gives `X:t`, `definition zero = zero` gives None.
DEFINITION_RE = re.compile(
    r"^[^\S\n]*definition\s+([\w.]+)\s*(?:\(([^)]*)\))?", re.MULTILINE
)


# ---------------------------------------------------------------------------
# Instances and variants
# ---------------------------------------------------------------------------

INSTANCE_RE = re.compile(
    r"^[^\S\n]*instance\s+([\w.]+)\s*:\s*([\w.]+)\s*(?:\(([^)]*)\))?", re.MULTILINE
)

# A module's body copied into the declaring scope itself, with no name of its own:
# `instantiate plain`, `instantiate ep(true)`. Groups: the module, its arguments.
INSTANTIATE_RE = re.compile(
    r"^[^\S\n]*instantiate\s+([\w.]+)\s*(?:\(([^)]*)\))?", re.MULTILINE
)

# General declaration form. The `variant this of X = struct {...}` spelling is a
# design idiom rather than a declaration shape, and stays with the idiom
# detector that cares about the struct body.
VARIANT_RE = re.compile(r"^[^\S\n]*variant\s+([\w.]+)\s+of\s+([\w.]+)", re.MULTILINE)
