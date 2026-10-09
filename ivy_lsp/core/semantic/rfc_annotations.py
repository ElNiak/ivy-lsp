"""RFC annotation parsing and requirement manifest loading.

Parses bracket-tag comments from Ivy source files and loads YAML
requirement manifests to enable RFC traceability and coverage analysis.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, cast

from ivy_lsp.core.semantic.nodes import ManifestMetadata, RfcAnnotation, RfcRequirement
from ivy_lsp.infra.utils.source_masking import mask_non_code

logger = logging.getLogger(__name__)

_TAG_RE = re.compile(r"^\w+(?:[.:]\w+)*$")  # e.g. "rfc9000", "rfc9000:4.1", "4.1", "4"
_BRACKET_RE = re.compile(
    r"#\s*\[([\w:.,\s]+)\]\s*$"
)  # e.g. "# [rfc9000:4.1, rfc9000:8.1]"
# Matches [tags] at end of line without requiring '#' prefix.
# Used for comment lines where the tag follows description text,
# e.g. "# Description text [rfc4271:8]".
_COMMENT_TAG_RE = re.compile(r"\[([\w:.,\s]+)\]\s*$")
_BARE_NUMERIC_RE = re.compile(r"^\d+$")  # e.g. "4", "12" — no dots, no prefix

# A comment whose body opens with a bracket tag: "# [rfc4271:6.8.1] close-one:
# speakers MUST ...". This is the annotation-above-the-code shape, and it is
# what separates an annotation from a citation: a tag reached part-way through
# a sentence ("# connections\" [rfc4271:6.8.3] is exercisable ...") is prose
# about a requirement, not a claim to implement it. See
# parse_file_rfc_annotations().
_TAG_LEADS_COMMENT_RE = re.compile(r"^\s*#+\s*\[")

# Matches a genuinely RFC-shaped tag group ANYWHERE on the line — not
# anchored to end-of-line like _BRACKET_RE/_COMMENT_TAG_RE — plus any
# further comma-separated rfc-shaped tags within the same bracket.
# Requiring the "rfc\d+:" prefix on every element is what makes an
# unanchored, multi-match search safe to apply unconditionally: a bare
# word or number ("[chris]", "[8]") never matches, so this can never
# turn a stray bracketed note into a phantom annotation. See
# _rfc_shaped_tags() for why this exists and how it is applied.
_RFC_SHAPED_BRACKET_RE = re.compile(
    r"\[((?:rfc\d+:[\w.:]+)(?:\s*,\s*rfc\d+:[\w.:]+)*)\]"
)


# ---------------------------------------------------------------------------
# Tag parsing
# ---------------------------------------------------------------------------


def normalize_tag_to_manifest_ids(
    tag: str,
    manifest_keys: set[str],
) -> set[str]:
    """Expand a bracket tag to matching manifest IDs.

    Supports:
    - Exact: 'rfc9000:4.1' -> {'rfc9000:4.1'}
    - Qualified prefix: 'rfc9000:4' -> {'rfc9000:4.1', 'rfc9000:4.6'}
    - Bare numeric: '4' -> {'rfc9000:4.1', 'rfc9000:4.6'} (all rfc:4.*)
    - Bare section: '4.1' -> {'rfc9000:4.1'}
    """
    if tag in manifest_keys:
        return {tag}

    matches: set[str] = set()

    # Extract RFC prefixes from manifest keys
    rfc_prefixes: set[str] = set()
    for key in manifest_keys:
        if ":" in key:
            rfc_prefixes.add(key.split(":")[0])

    # Qualified with prefix: "rfc9000:4" -> match "rfc9000:4.*"
    if ":" in tag:
        for key in manifest_keys:
            if key == tag or key.startswith(tag + "."):
                matches.add(key)
        return matches

    # Bare numeric/section: "4" or "4.1" -> try all RFC prefixes
    for prefix in rfc_prefixes:
        exact = f"{prefix}:{tag}"
        if exact in manifest_keys:
            matches.add(exact)
        for key in manifest_keys:
            if key.startswith(f"{prefix}:{tag}."):
                matches.add(key)

    return matches


def is_tag_covered(tag: str, manifest_keys: set[str]) -> bool:
    """Check whether a bracket tag resolves to at least one manifest requirement.

    Wraps ``normalize_tag_to_manifest_ids`` for use in orphan-detection code
    paths, ensuring consistency between coverage computation and orphan
    diagnostics.
    """
    return bool(normalize_tag_to_manifest_ids(tag, manifest_keys))


def _is_rfc_annotation(line_text: str, tags: List[str]) -> bool:
    """Determine whether a bracket-tag comment is a genuine RFC annotation.

    Rejects bare numeric tags (e.g. ``# [1]``, ``# [42]``) when they appear
    on lines that contain code before the bracket comment.  Such tags are
    typically array indices or struct field markers, not RFC section
    references.

    Returns ``True`` if the tags should be treated as RFC annotations.
    """
    if not tags:
        return False
    # If any tag is *not* a bare numeric, keep the annotation
    if not all(_BARE_NUMERIC_RE.match(t) for t in tags):
        return True
    # All tags are bare numerics — check if there is code before the bracket.
    # Use _COMMENT_TAG_RE for comment lines (matches [tag] without # prefix),
    # _BRACKET_RE for code lines (matches # [tag]).
    stripped_line = line_text.strip()
    if stripped_line.startswith("#"):
        m = _COMMENT_TAG_RE.search(line_text)
    else:
        m = _BRACKET_RE.search(line_text)
    if m is None:
        return False  # defensive: shouldn't happen since tags were parsed
    before_bracket = line_text[: m.start()].rstrip()
    # Pure comment lines like "# [8]" have only whitespace/# before bracket
    stripped = before_bracket.lstrip()
    if stripped == "" or stripped == "#":
        # Standalone comment with all bare integers (no dots/colons)
        # → reject as field marker, not RFC annotation
        return False
    # For descriptive comments like "# Description [8]", the text before
    # the bracket is a description, not code — still reject bare numerics
    # since they're ambiguous in comment context.
    # For code lines, reject bare numerics as phantom tags.
    return False


def _split_tag_group(raw: str) -> List[str]:
    """Split a bracket's raw comma-separated content into trimmed tags."""
    return [t.strip() for t in raw.split(",") if t.strip()]


def _rfc_shaped_tags(text: str, guard_marker: Optional[str]) -> List[str]:
    """Collect every genuinely RFC-shaped tag group found anywhere in ``text``.

    Unlike ``_BRACKET_RE``/``_COMMENT_TAG_RE``, matches are not anchored
    to the end of the line and are not limited to the first bracket
    group: this recovers tags followed by prose (e.g.
    ``[rfc4271:1.1] "A given BGP speaker..."``) and multiple separate
    bracket groups on one line (e.g.
    ``[rfc4271:5:transitive] [rfc4271:5:partial]``, where a single
    ``.search()`` would silently drop the first).

    When ``guard_marker`` is given (comment lines only: ``"#"`` or
    ``"//"``), a match is dropped if that same marker recurs between the
    line's own leading marker and the match — the same commented-out-code
    rule ``_COMMENT_TAG_RE`` callers apply, generalized to a search that
    can find more than one match per line, so illustrative commented-out
    code (e.g. ``#   - require foo   # [rfc4271:5.1.2] ...``) stays
    excluded regardless of which pass finds its bracket.
    """
    tags: List[str] = []
    for m in _RFC_SHAPED_BRACKET_RE.finditer(text):
        if guard_marker is not None:
            before = text[len(guard_marker) : m.start()]
            if guard_marker in before:
                continue
        for t in _split_tag_group(m.group(1)):
            if _TAG_RE.match(t) and t not in tags:
                tags.append(t)
    return tags


def _merge_tags(
    line_text: str, rfc_tags: List[str], legacy_tags: List[str]
) -> List[str]:
    """Merge RFC-shaped and legacy tag lists, RFC-shaped first, deduped.

    ``rfc_tags`` already contains every RFC-shaped tag in natural
    left-to-right document order (including any the legacy pass also
    found, since the legacy pass never looks past the last bracket).
    Legacy-only tags — non-RFC-shaped tags like bare numerics or
    ``frame:ack.sent`` — are appended after, preserving their relative
    order, so a line with no RFC-shaped tags reproduces the legacy
    result exactly.

    When ``rfc_tags`` is non-empty, a legacy-only bare-numeric tag must
    still pass ``_is_rfc_annotation`` on its own before being admitted.
    Without this, two independent, unrelated bracket groups on one line
    — a real RFC tag from the new pass, and an ambiguous bare number
    (an array index, a struct field marker) the legacy pass separately
    found at end-of-line — would merge into a single annotation and let
    the bare number ride in on the real tag's credibility. It would then
    reach ``normalize_tag_to_manifest_ids`` and prefix-expand to every
    ``rfcNNNN:<N>.*`` requirement in the manifest downstream: a
    coverage-inflation path in the very tool whose *deflation* this
    module was fixed for. The bare numeral must earn inclusion the same
    way it would if it were the line's only tag; a single bracket's own
    comma-separated mixed list (e.g. ``[8, rfc9000:4.1]``) is unaffected
    since that never populates ``rfc_tags`` in the first place — the
    unanchored regex requires every comma-separated element to itself be
    RFC-shaped.
    """
    if not rfc_tags:
        return legacy_tags
    if legacy_tags and all(_BARE_NUMERIC_RE.match(t) for t in legacy_tags):
        if not _is_rfc_annotation(line_text, legacy_tags):
            legacy_tags = []
    combined = list(rfc_tags)
    combined.extend(t for t in legacy_tags if t not in combined)
    return combined


def parse_rfc_tags(line_text: str) -> List[str]:
    r"""Parse RFC bracket tags from a single line of source.

    Supports:
    - Inline code annotations: ``require x; # [rfc9000:4.1]``
    - Pure tag comments: ``# [rfc9000:4.1, rfc9000:8.1]``
    - Descriptive comment annotations: ``# Description text [rfc4271:8]``
    - RFC-shaped tags anywhere on the line: ``# [rfc4271:1.1] "quoted RFC
      text..."``, multiple bracket groups, and ``//`` comments inside
      embedded C++ blocks (e.g. ``// note. [rfc4271:4.3]``).

    Returns list of validated tag strings, in left-to-right document
    order.

    Lines that are commented-out code (e.g. ``#require foo # [8]``) are
    skipped to avoid false-positive tag matches.  Pure tag-only comments
    like ``# [8]`` are still parsed.

    ``//`` comment lines only ever contribute RFC-shaped tags, never the
    permissive ``[\w:.,\s]+`` class ``_COMMENT_TAG_RE`` accepts for
    ``#`` lines: embedded C++ comments routinely end in an unrelated
    bracketed remark (an array index, a TODO note), so admitting the
    permissive class there would manufacture new phantom annotations
    with no corresponding benefit — every real ``//``-tagged line in the
    corpus is already RFC-shaped.
    """
    stripped = line_text.strip()

    if stripped.startswith("#"):
        # Comment lines: use _COMMENT_TAG_RE which matches [tag] at end
        # of line without requiring '#' before it.  This allows descriptive
        # annotations like "# Description text [rfc4271:8]".
        legacy_tags: List[str] = []
        m = _COMMENT_TAG_RE.search(stripped)
        if m is not None:
            # Reject commented-out code: if there is a second '#' between
            # the leading '#' and the bracket, the tag is on an inline
            # comment of commented-out code (e.g. "#require foo # [8]").
            # Trade-off: "## Section [tag]" markdown headings are also
            # rejected. Ivy files don't use markdown headings, so this
            # is acceptable.
            before_bracket = stripped[1 : m.start()]
            if "#" not in before_bracket:
                legacy_tags = [
                    t for t in _split_tag_group(m.group(1)) if _TAG_RE.match(t)
                ]
        rfc_tags = _rfc_shaped_tags(stripped, guard_marker="#")
        return _merge_tags(line_text, rfc_tags, legacy_tags)

    if stripped.startswith("//"):
        # Embedded-C++ comment lines: RFC-shaped tags only (see docstring).
        return _rfc_shaped_tags(stripped, guard_marker="//")

    # Code line with a possible inline "# [...]" comment.
    legacy_tags = []
    m = _BRACKET_RE.search(line_text)
    if m is not None:
        legacy_tags = [t for t in _split_tag_group(m.group(1)) if _TAG_RE.match(t)]

    # Recover RFC-shaped tags anywhere in the inline comment — including
    # a tag not immediately after '#' (e.g. "# optional attribute [tag]",
    # which _BRACKET_RE can't match even though the tag itself is at EOL)
    # and a tag followed by trailing prose. Scoped to text at-or-after the
    # first '#' character, so a bracket in code before any '#' is never
    # considered. This is a plain character search, not a lexer: a '#'
    # occurring inside a string literal before the real comment (e.g.
    # `x := "# [rfc4271:5]";`) is indistinguishable from a genuine
    # comment marker here and WILL be scanned -- see
    # TestHashScopeIsNotALexer in test_rfc_annotations.py. No known
    # corpus instance of this shape exists; a real fix needs genuine
    # tokenization and is deliberately deferred rather than bolted on
    # here.
    hash_idx = line_text.find("#")
    rfc_tags = (
        _rfc_shaped_tags(line_text[hash_idx:], guard_marker=None)
        if hash_idx != -1
        else []
    )
    return _merge_tags(line_text, rfc_tags, legacy_tags)


#: Anchored after ``true`` so the pattern matches whole statements only. The
#: optional trailing semicolon is load-bearing: real sites are written
#: ``require true; # [rfc4271:X]``, and the tag lives in the masked-out comment.
#:
#: Deliberately duplicated in ``ivy_lsp/mcp/outcome.py``. Do not collapse the
#: two: that module is byte-vendored into panther-ivy-plugin, whose hooks run
#: where ivy_lsp is not importable, so it must stay stdlib-only and its bytes
#: are pinned by OUTCOME_CONTRACT_SHA256. Change both together.
_TRIVIAL_ASSERTION_RE = re.compile(r"^\s*(require|assert|ensure)\s+true\s*;?\s*$")

#: ``assume`` is deliberately absent: it constrains generation rather than
#: claiming a check, so a trivial one is not a false coverage credit.
_ASSERTING_KINDS = frozenset({"require", "assert", "ensure"})


def is_trivial_assertion(line: str) -> bool:
    """Whether a tagged source line asserts nothing.

    Args:
        line: The annotated line with comments already masked out. Callers
            holding raw source must blank the comment first, since the tag
            that selected the line lives in that comment.

    Returns:
        True for ``require true``, ``assert true``, ``ensure true``, with or
        without a terminating semicolon. The test is lexical, so a
        semantically vacuous predicate such as ``require x = x`` is not
        caught.
    """
    return bool(_TRIVIAL_ASSERTION_RE.match(line))


def is_trivial_formula(kind: str, formula_text: str) -> bool:
    """Whether an extracted requirement node asserts nothing.

    The graph pipeline carries ``kind`` and the predicate separately, so this
    decides structurally rather than re-matching a source line.

    Args:
        kind: The statement keyword, e.g. ``"require"``.
        formula_text: The predicate alone, without the keyword.

    Returns:
        True when an asserting statement's predicate is the literal ``true``.
    """
    if kind not in _ASSERTING_KINDS:
        return False
    return formula_text.strip().rstrip(";").strip() == "true"


def _annotated_code(raw: List[str], masked: List[str], i: int) -> str:
    """The code an annotation on line *i* attaches to, comments masked out.

    A tag either sits on the code line or opens a comment on the line above
    the code it describes; in the second shape the tagged line holds no code,
    so this looks ahead to the first line that does. A blank line ends that
    search -- past it the comment is a section header, not an annotation.
    """
    if i < 0 or i >= len(masked):
        return ""
    if masked[i].strip():
        return masked[i]
    j = i + 1
    while j < len(masked) and not masked[j].strip():
        if not raw[j].strip():
            return ""
        j += 1
    return masked[j] if j < len(masked) else ""


def parse_file_rfc_annotations(source: str, filepath: str) -> List[RfcAnnotation]:
    """Scan all lines for bracket tags and return RfcAnnotation nodes.

    An annotation has to annotate something. Two shapes qualify::

        require header_length > 0; # [rfc4271:4.1:length]   -- tag on a code line
        # [rfc4271:6.8.1] close-one: speakers MUST close ... -- tag leads its comment

    The leading-tag shape qualifies only when code follows the comment before a
    blank line. A tag-leading comment closed by a blank line (or the end of the
    file) is a section header and credits nothing (ticket 24).

    A tag cited part-way through prose does not::

        # connections" [rfc4271:6.8.3] is exercisable non-trivially with N=2

    Crediting that third shape meant *documenting* a requirement counted as
    *covering* it. On quic the two requirements reported covered were precisely
    the two a comment recorded as untestable, and a comment-only commit moved
    coverage from 0/111 to 2/111. Under this rule quic and apt credit no
    requirement, which matches the hand audit: their only annotations are two
    legacy code-line tags, ``[B:2]`` and ``[1c]``, that resolve to no manifest id.

    The leading-tag shape is kept deliberately: requiring the tag to sit on the
    code line drops 13 bgp requirements whose annotation is written on the line
    above the check it describes, which understates real coverage.

    Bare numeric tags (array indices like ``payload : frame.arr # [8]``) are
    filtered separately by ``_is_rfc_annotation()``.
    """
    annotations: List[RfcAnnotation] = []
    lines = source.split("\n")
    # Comments and native blocks blanked, offsets preserved, so a line carries
    # code exactly when something survives the mask on it.
    masked_lines = mask_non_code(source).split("\n")
    for i, line in enumerate(lines):
        tags = parse_rfc_tags(line)
        if not tags or not _is_rfc_annotation(line, tags):
            continue
        on_code_line = i < len(masked_lines) and bool(masked_lines[i].strip())
        code = _annotated_code(lines, masked_lines, i)
        if not on_code_line and (
            not _TAG_LEADS_COMMENT_RE.match(line) or not code.strip()
        ):
            continue
        annotations.append(
            RfcAnnotation(
                id=f"{filepath}:{i}:0",
                file=filepath,
                line=i,
                tags=tags,
                trivial=is_trivial_assertion(code),
            )
        )
    return annotations


# ---------------------------------------------------------------------------
# Manifest loading
# ---------------------------------------------------------------------------


def load_requirement_manifest(path: str) -> Dict[str, RfcRequirement]:
    """Parse a YAML requirement manifest file.

    Expected structure::

        rfc: "RFC9000"
        requirements:
          rfc9000:4.1:
            text: "senders MUST NOT send data..."
            section: "4.1"
            level: MUST
            layer: frame
            testable: true
    """
    try:
        import yaml
    except ImportError:
        logger.warning("PyYAML not installed; cannot load manifest %s", path)
        return {}

    try:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except (yaml.YAMLError, OSError):
        logger.warning("Failed to load manifest %s", path, exc_info=True)
        return {}

    if not isinstance(data, dict):
        return {}

    # Validate manifest and log warnings
    manifest_warnings = validate_manifest(data)
    for warning in manifest_warnings:
        logger.warning("Manifest %s: %s", path, warning)

    rfc_name = data.get("rfc", "")
    reqs_data = data.get("requirements", {})
    if not isinstance(reqs_data, dict):
        return {}

    result: Dict[str, RfcRequirement] = {}
    for tag_id, req_data in reqs_data.items():
        if not isinstance(req_data, dict):
            continue
        result[str(tag_id)] = RfcRequirement(
            id=str(tag_id),
            rfc=str(rfc_name),
            section=str(req_data.get("section", "")),
            text=str(req_data.get("text", "")),
            level=cast(Any, str(req_data.get("level", "MUST"))),
            layer=str(req_data.get("layer", "")),
            testable=bool(req_data.get("testable", True)),
        )

    return result


# ---------------------------------------------------------------------------
# Manifest with metadata
# ---------------------------------------------------------------------------


@dataclass
class ManifestLoadResult:
    """Result of loading a manifest with metadata."""

    requirements: Dict[str, RfcRequirement] = field(default_factory=dict)
    metadata: Optional[ManifestMetadata] = None
    warnings: List[str] = field(default_factory=list)
    path: str = ""


def load_manifest_with_metadata(path: str) -> ManifestLoadResult:
    """Load a manifest with optional metadata section.

    Parses the ``metadata:`` key from the YAML if present. Runs
    ``validate_manifest()`` and collects warnings. The signature of
    ``load_requirement_manifest()`` is unchanged (9 call sites depend
    on it returning ``Dict[str, RfcRequirement]``).
    """
    try:
        import yaml
    except ImportError:
        return ManifestLoadResult(path=path, warnings=["PyYAML not installed"])

    try:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except (yaml.YAMLError, OSError) as exc:
        return ManifestLoadResult(path=path, warnings=[f"Failed to load: {exc}"])

    if not isinstance(data, dict):
        return ManifestLoadResult(
            path=path, warnings=["Manifest root is not a mapping"]
        )

    warnings = validate_manifest(data)
    requirements = load_requirement_manifest(path)

    # Parse metadata if present
    metadata = None
    meta_data = data.get("metadata")
    if isinstance(meta_data, dict):
        metadata = ManifestMetadata(
            generated_at=str(meta_data.get("generated_at", "")),
            generator_version=str(meta_data.get("generator_version", "")),
            source=str(meta_data.get("source", "")),
            content_hash=str(meta_data.get("content_hash", "")),
            last_checked=str(meta_data.get("last_checked", "")),
            obsoleted_by=str(meta_data.get("obsoleted_by", "")),
            updated_by=str(meta_data.get("updated_by", "")),
            errata_ids=str(meta_data.get("errata_ids", "")),
            is_draft=bool(meta_data.get("is_draft", False)),
            draft_name=str(meta_data.get("draft_name", "")),
            draft_version=str(meta_data.get("draft_version", "")),
        )

    return ManifestLoadResult(
        requirements=requirements,
        metadata=metadata,
        warnings=warnings,
        path=path,
    )


# ---------------------------------------------------------------------------
# Manifest validation
# ---------------------------------------------------------------------------

_VALID_LEVELS = {"MUST", "MUST NOT", "SHOULD", "SHOULD NOT", "MAY"}
_LEVEL_SYNONYMS: Dict[str, str] = {
    "SHALL": "MUST",
    "SHALL NOT": "MUST NOT",
    "REQUIRED": "MUST",
    "RECOMMENDED": "SHOULD",
    "OPTIONAL": "MAY",
}


def validate_manifest(data: dict) -> List[str]:
    """Validate a parsed YAML manifest and return a list of warning messages.

    Checks:
    - ``rfc`` key is present and non-empty
    - ``requirements`` key is present and is a dict
    - Each requirement has ``text``, ``section``, ``level``
    - Levels are valid (or synonyms that will be normalized)
    - No duplicate requirement IDs (YAML allows overwrite)
    """
    warnings: List[str] = []

    if not isinstance(data, dict):
        warnings.append("Manifest root is not a mapping")
        return warnings

    if not data.get("rfc"):
        warnings.append("Missing or empty 'rfc' field")

    reqs = data.get("requirements")
    if reqs is None:
        warnings.append("Missing 'requirements' field")
        return warnings
    if not isinstance(reqs, dict):
        warnings.append("'requirements' field is not a mapping")
        return warnings

    seen_ids: set[str] = set()
    for req_id, req_data in reqs.items():
        str_id = str(req_id)
        if str_id in seen_ids:
            warnings.append(f"Duplicate requirement ID: {str_id}")
        seen_ids.add(str_id)

        if not isinstance(req_data, dict):
            warnings.append(f"{str_id}: requirement entry is not a mapping")
            continue

        if not req_data.get("text"):
            warnings.append(f"{str_id}: missing or empty 'text' field")
        if not req_data.get("section"):
            warnings.append(f"{str_id}: missing or empty 'section' field")

        level = str(req_data.get("level", "")).upper()
        if level in _LEVEL_SYNONYMS:
            warnings.append(
                f"{str_id}: level '{req_data.get('level')}' will be "
                f"normalized to '{_LEVEL_SYNONYMS[level]}'"
            )
        elif level and level not in _VALID_LEVELS:
            warnings.append(
                f"{str_id}: invalid level '{req_data.get('level')}'. "
                f"Valid levels: {sorted(_VALID_LEVELS)}"
            )

    return warnings


# ---------------------------------------------------------------------------
# Tag resolution diagnostics
# ---------------------------------------------------------------------------


@dataclass
class TagResolution:
    """Result of resolving a bracket tag against manifest keys, with warnings."""

    matched_ids: set[str] = field(default_factory=set)
    warnings: List[str] = field(default_factory=list)


def normalize_tag_with_diagnostics(tag: str, manifest_keys: set[str]) -> TagResolution:
    """Resolve a tag to manifest IDs and collect ambiguity warnings.

    Like ``normalize_tag_to_manifest_ids`` but additionally warns when a
    bare numeric tag (e.g. ``4``) matches multiple RFC prefixes, which
    indicates potential ambiguity.
    """
    matched = normalize_tag_to_manifest_ids(tag, manifest_keys)
    warnings: List[str] = []

    if _BARE_NUMERIC_RE.match(tag) and matched:
        # Check if the tag matches keys under multiple RFC prefixes
        prefixes = {k.split(":")[0] for k in matched if ":" in k}
        if len(prefixes) > 1:
            warnings.append(
                f"Bare tag [{tag}] is ambiguous: matches requirements "
                f"under {sorted(prefixes)}"
            )

    return TagResolution(matched_ids=matched, warnings=warnings)


def find_manifests(workspace_root: str, protocol: str | None = None) -> List[str]:
    """Glob for ``*_requirements.yaml`` under ``protocol-testing/`` or the root itself.

    Args:
        workspace_root: Workspace root or a protocol directory inside
            ``protocol-testing/`` (e.g. from IndexBuilder per-protocol builds).
        protocol: When set, restrict search to ``protocol-testing/{protocol}/``
            so manifests from other protocols are excluded.
    """
    results: List[str] = []
    pt_dir = os.path.join(workspace_root, "protocol-testing")
    if os.path.isdir(pt_dir):
        if protocol:
            proto_dir = os.path.join(pt_dir, protocol)
            search_root = proto_dir if os.path.isdir(proto_dir) else pt_dir
        else:
            search_root = pt_dir
    else:
        # Fallback: root is already inside protocol-testing/ (IndexBuilder)
        search_root = workspace_root
    for dirpath, _dirnames, filenames in os.walk(search_root):
        for fname in filenames:
            if fname.endswith("_requirements.yaml"):
                results.append(os.path.join(dirpath, fname))
    # os.walk() does not guarantee traversal order, so sort for a
    # deterministic result -- manifest order drives first-seen prefix
    # matching downstream.
    return sorted(results)


def owning_protocol_dir(path: str, protocol_dirs: Iterable[str]) -> Optional[str]:
    """Return the protocol directory that contains *path*, or None.

    Args:
        path: A file path; a relative one is contained by no directory.
        protocol_dirs: Real (symlink-resolved) absolute protocol directories.

    Returns:
        The member of *protocol_dirs* that *path*'s real path lies under.
    """
    if not os.path.isabs(path):
        return None
    real = os.path.realpath(path)
    for proto_dir in protocol_dirs:
        if real.startswith(proto_dir + os.sep):
            return proto_dir
    return None


def load_manifests_by_protocol_dir(
    workspace_root: str,
) -> tuple[List[RfcRequirement], Dict[str, set[str]]]:
    """Load every manifest ``find_manifests`` finds, with each protocol's ids.

    A bare RFC tag links only to its own protocol's manifest ids, so the
    loaders hand the requirement graph's linker this grouping alongside the
    requirements themselves.

    Args:
        workspace_root: Workspace root, or a protocol directory with no
            ``protocol-testing/`` of its own (``find_manifests``' fallback).

    Returns:
        ``(requirements, keys_by_protocol_dir)``: every requirement of every
        manifest, in manifest order; and, keyed by the real path of each
        protocol directory (each directory directly under
        ``protocol-testing/``, or *workspace_root* itself when it has none),
        the ids of the manifests inside it. A manifest in no protocol
        directory adds requirements but joins no protocol's ids.
    """
    # Lazy: core.workspace.context imports the indexer's analysis modules.
    from ivy_lsp.core.workspace.context import protocol_directories

    if os.path.isdir(os.path.join(workspace_root, "protocol-testing")):
        proto_dirs = protocol_directories(workspace_root)
    else:
        proto_dirs = [workspace_root]
    real_dirs = [os.path.realpath(d) for d in proto_dirs]

    requirements: List[RfcRequirement] = []
    keys_by_protocol_dir: Dict[str, set[str]] = {}
    for manifest_path in find_manifests(workspace_root):
        reqs = load_requirement_manifest(manifest_path)
        requirements.extend(reqs.values())
        owner = owning_protocol_dir(manifest_path, real_dirs)
        if owner is not None:
            keys_by_protocol_dir.setdefault(owner, set()).update(reqs)
    return requirements, keys_by_protocol_dir


# ---------------------------------------------------------------------------
# Coverage computation
# ---------------------------------------------------------------------------


@dataclass
class CoverageStats:
    """Summary of RFC requirement coverage."""

    total: int = 0
    covered: int = 0
    by_level: Dict[str, Dict[str, int]] = field(default_factory=dict)
    by_layer: Dict[str, Dict[str, int]] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    previously_credited_via_prefix: int = 0

    @property
    def uncovered(self) -> int:
        """Return count of requirements not yet covered."""
        return self.total - self.covered

    @property
    def summary_line(self) -> str:
        """One-line explanation of the coverage drop from exact-match-only counting.

        Empty when no requirement lost prefix-expansion credit, so the
        field is safe to render unconditionally at any call site.
        """
        if not self.previously_credited_via_prefix:
            return ""
        return (
            f"{self.previously_credited_via_prefix} requirement(s) previously "
            "credited via coarse-tag prefix expansion are no longer counted "
            "as covered; coverage now requires an exact tag per requirement."
        )


def exact_manifest_id(tag: str, manifest_keys: set[str]) -> Optional[str]:
    """Return the single manifest ID that ``tag`` exactly identifies, or ``None``.

    A tag exactly identifies a requirement when it IS a manifest key, or --
    for a bare (unqualified) tag such as ``"4.1"`` -- when qualifying it
    with the single RFC prefix in scope reconstructs a manifest key. This
    is distinct from prefix/section *expansion*, where a tag matches
    several deeper keys (e.g. ``"rfc4271:6"`` matching ``"rfc4271:6.1"``,
    ``"rfc4271:6.2"``, ...): that is a coarse match, not an exact one, and
    must not be counted as coverage.
    """
    if tag in manifest_keys:
        return tag
    if ":" not in tag:
        rfc_prefixes = {key.split(":", 1)[0] for key in manifest_keys if ":" in key}
        candidates = {f"{prefix}:{tag}" for prefix in rfc_prefixes} & manifest_keys
        if len(candidates) == 1:
            return next(iter(candidates))
    return None


def credit_exact_ids(
    witnesses: Iterable[tuple[Iterable[str], bool]],
    manifest_keys: set[str],
    *,
    surface: str = "coverage",
) -> tuple[set[str], set[str]]:
    """The coverage crediting rule, single-sourced. Returns ``(covered, vacuous)``.

    Two steps, and both matter:

    1. **Exact resolution.** A tag credits a requirement only when it exactly
       identifies one (:func:`exact_manifest_id`). A coarse tag that reaches
       several requirements by prefix expansion credits none of them.
    2. **Vacuous demotion.** An id whose witnesses are *all* trivial loses its
       credit. One real check plus one ``require true`` stays covered -- the
       real check discharges the requirement and the trivial one is noise --
       so this is a property of the id, never of an individual witness. That
       is why the two sets are accumulated separately and differenced at the
       end rather than decided per witness.

    The parameter type is the **common denominator of three pipelines**, not
    any one pipeline's object. The requirement graph holds ``RequirementNode``s
    with a parsed ``kind``/``formula_text``; ``compute_coverage`` holds
    ``RfcAnnotation``s carrying a precomputed ``trivial`` flag; ``ivy_coverage``
    holds annotations plus masked source it must re-read to decide triviality.
    Each decides "is this witness trivial" its own way -- structurally or
    lexically, and in ``ivy_coverage``'s case through the SHA-pinned vendored
    copy in ``mcp/outcome.py`` -- then hands the answer here as a bool. The
    kernel deliberately does not know which predicate produced it.

    What a caller keeps for itself is its own *extras*, which is why all three
    call sites stay: ``compute_coverage`` adds ``by_level``/``by_layer`` and the
    coarse-tag warnings, ``ivy_coverage`` adds ``trivial_sites`` with line
    numbers, and the graph's adapter serves a pipeline with no source line at
    all. This single-sources the *rule*; it cannot guard the three adapters --
    ``tests/test_trivial_assertion_coverage.py`` does that.

    Args:
        witnesses: ``(tags, is_trivial)`` pairs, one per witness. ``tags`` is
            that witness's raw bracket tags, unresolved.
        manifest_keys: Manifest requirement ids, for exact tag resolution.
        surface: Name used in the demotion log line, so a demotion can be
            traced back to the pipeline that reported it.

    Returns:
        ``(covered_ids, vacuous_ids)``, both subsets of *manifest_keys*.
        ``covered_ids`` holds ids with at least one real exact witness;
        ``vacuous_ids`` holds ids whose every exact witness asserts nothing.
        The two are disjoint, and an id absent from both was never tagged.

        **``covered_ids`` is already demoted** -- it is built from the real set,
        so it never needed the vacuous set subtracted from it. ``vacuous_ids``
        exists for the two callers that need the *explanation* rather than the
        count: ``ivy_coverage`` reports demoted ids in its witness report and
        subtracts them from a raw set it accumulated itself for that report.
        A caller that only wants the number should ignore the second value; a
        caller that subtracts it from ``covered_ids`` is doing nothing.
    """
    real_ids: set[str] = set()
    trivial_ids: set[str] = set()

    for tags, is_trivial in witnesses:
        bucket = trivial_ids if is_trivial else real_ids
        for tag in tags:
            exact_id = exact_manifest_id(tag, manifest_keys)
            if exact_id is not None:
                bucket.add(exact_id)

    covered_ids = real_ids & manifest_keys
    vacuous_ids = (trivial_ids - real_ids) & manifest_keys
    if vacuous_ids:
        logger.info(
            "%s: %d requirement(s) demoted -- every exact witness asserts "
            "nothing: %s",
            surface,
            len(vacuous_ids),
            sorted(vacuous_ids),
        )
    return covered_ids, vacuous_ids


def coarse_or_unresolvable_warning(tag: str, expanded: set[str]) -> str:
    """Build the coarse-tag / unresolvable-tag warning for a non-exact ``tag``.

    Two distinct, deliberately differently-worded messages -- callers
    already know ``tag`` is not an exact match (see ``exact_manifest_id``);
    ``expanded`` is the full prefix/section-expansion result from
    ``normalize_tag_to_manifest_ids`` for the same tag:

    - ``expanded`` non-empty: a "coarse tag" warning naming every entry it
      resolves to (what it would have been credited with under the old,
      inflated prefix-expansion counting).
    - ``expanded`` empty: a distinctly-worded "unresolvable tag" warning --
      this tag matches nothing at all, exact or by prefix, which is a
      different defect than being merely imprecise.

    Shared by ``compute_coverage()`` here and by the exact-match counting
    in ``mcp/tools/traceability.py`` (stats and matrix modes) so the
    wording -- and the matching logic behind it -- is defined once.
    """
    if expanded:
        return (
            f"Coarse tag [{tag}] is not an exact requirement ID; it only "
            f"resolves via prefix expansion to {len(expanded)} "
            "requirement(s), previously all credited as covered: "
            f"{sorted(expanded)}. Use an exact tag per requirement."
        )
    return (
        f"Unresolvable tag [{tag}] does not match any "
        "requirement in the manifest, exactly or by prefix."
    )


def compute_coverage(
    annotations: List[RfcAnnotation],
    requirements: Dict[str, RfcRequirement],
) -> CoverageStats:
    """Compute exact-match coverage of requirements by source annotations.

    Only tags that exactly identify a manifest requirement ID count toward
    coverage (see ``exact_manifest_id``). A tag that resolves to one or
    more requirements only via prefix/section expansion -- e.g. a bracket
    tag ``[rfc4271:6]`` matching every ``rfc4271:6.*`` entry -- no longer
    counts as covering any of them; it produces a "coarse tag" warning
    naming the entries it used to (incorrectly) claim instead. A tag that
    resolves to nothing at all, exact or prefix, produces a distinctly
    worded "unresolvable tag" warning. This mirrors -- but is deliberately
    stricter than -- ``normalize_tag_to_manifest_ids``, which orphan
    detection (``is_tag_covered``) still uses unchanged to ask "does this
    tag resolve to anything at all".
    """
    manifest_keys = set(requirements.keys())

    # Crediting is the shared kernel's; this pipeline's only contribution to it
    # is `ann.trivial`, the lexical verdict `parse_file_rfc_annotations` already
    # computed from masked source.
    covered_ids, _vacuous_ids = credit_exact_ids(
        ((ann.tags, ann.trivial) for ann in annotations),
        manifest_keys,
        surface="compute_coverage",
    )

    # The extras this surface layers on top, and the reason it is a superset
    # rather than a duplicate: a second pass over the tags the kernel did *not*
    # credit, to say why. A tag reaching several requirements by prefix
    # expansion is a distinct defect from one matching nothing at all, and both
    # are worth telling the author about even though neither earns coverage.
    warnings: List[str] = []
    prefix_only_ids: set[str] = set()
    for ann in annotations:
        for tag in ann.tags:
            if exact_manifest_id(tag, manifest_keys) is not None:
                continue
            expanded = normalize_tag_to_manifest_ids(tag, manifest_keys)
            prefix_only_ids.update(expanded)
            warnings.append(coarse_or_unresolvable_warning(tag, expanded))

    prefix_only_ids -= covered_ids
    total = len(requirements)
    covered = len(covered_ids)

    by_level: Dict[str, Dict[str, int]] = {}
    by_layer: Dict[str, Dict[str, int]] = {}

    for req_id, req in requirements.items():
        is_covered = req_id in covered_ids

        if req.level not in by_level:
            by_level[req.level] = {"total": 0, "covered": 0}
        by_level[req.level]["total"] += 1
        if is_covered:
            by_level[req.level]["covered"] += 1

        if req.layer:
            if req.layer not in by_layer:
                by_layer[req.layer] = {"total": 0, "covered": 0}
            by_layer[req.layer]["total"] += 1
            if is_covered:
                by_layer[req.layer]["covered"] += 1

    if prefix_only_ids:
        logger.info(
            "compute_coverage: %d requirement(s) previously credited only "
            "via prefix expansion are no longer counted as covered: %s",
            len(prefix_only_ids),
            sorted(prefix_only_ids),
        )

    return CoverageStats(
        total=total,
        covered=covered,
        by_level=by_level,
        by_layer=by_layer,
        warnings=warnings,
        previously_credited_via_prefix=len(prefix_only_ids),
    )
