"""RFC annotation parsing and requirement manifest loading.

Parses the RFC tags in Ivy source comments and loads YAML
requirement manifests to enable RFC traceability and coverage analysis.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import chain
from typing import Any, Dict, List, Optional, cast

import yaml

from ivy_lsp.core.semantic.nodes import ManifestMetadata, RfcAnnotation, RfcRequirement
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.utils.folder_exclusion import (
    DEFAULT_EXCLUDE_DIRS,
    is_excluded_path,
    searched_folders,
)
from ivy_lsp.infra.utils.linked_folders import linked_protocol_folders
from ivy_lsp.infra.utils.serialization import (
    UNREADABLE_YAML_ERRORS,
    unreadable_yaml_reason,
)
from ivy_lsp.infra.utils.source_masking import mask_non_code

logger = get_logger(__name__)

# An RFC tag: a document id (lowercase letters then digits), ':', and a section
# that is an RFC section's number. That is either a numbered section, a digit
# first ("rfc9000:4.1", "rfc4271:4.2:hold_timer_calc", "minip1:2.1"), or an
# appendix id exactly as the RFC parser makes one, one capital letter then
# ".number" groups ("rfc9002:A", "rfc9002:A.1.1"); named parts may follow
# either ("rfc4271:E:tcp_md5"). Any other label is not an RFC tag: a local
# requirement label such as "8", "1c" or "B:2", or any other shape ("4.1",
# "frame:ack.sent", "RFC9000:4.1", "rfc9002:A1", "rfc9000:TODO"). ASCII only:
# a non-ASCII digit or letter never makes an RFC tag.
_RFC_TAG_RE = re.compile(
    r"^[a-z]+\d+:(?:\d\w*(?:[.:]\w+)*|[A-Z](?:\.\d+)*(?::\w+)*)$", re.ASCII
)
# A bracket and its comma-separated labels, anywhere in the scanned text,
# e.g. "[rfc9000:4.1, rfc9000:8.1]".
_LABEL_GROUP_RE = re.compile(r"\[([\w:.,\s]+)\]")

# A comment whose body opens with an RFC tag: "# [rfc4271:6.8.1] close-one:
# speakers MUST ...". This is the annotation-above-the-code shape, and it is
# what separates an annotation from a citation: a tag reached part-way through
# a sentence ("# connections\" [rfc4271:6.8.3] is exercisable ...") is prose
# about a requirement, not a claim to implement it. See
# parse_file_rfc_annotations().
_TAG_LEADS_COMMENT_RE = re.compile(r"^\s*#+\s*\[")


# ---------------------------------------------------------------------------
# Tag parsing
# ---------------------------------------------------------------------------


def normalize_tag_to_manifest_ids(
    tag: str,
    manifest_keys: set[str],
) -> set[str]:
    """Expand an RFC tag to the manifest IDs it names.

    Supports:
    - Exact: 'rfc9000:4.1' -> {'rfc9000:4.1'}
    - Qualified prefix: 'rfc9000:4' -> {'rfc9000:4.1', 'rfc9000:4.6'}
    - A section's named entries: 'rfc9000:4.6' ->
      {'rfc9000:4.6:stream_limit', 'rfc9000:4.6:oversized_max_streams_error'}

    An unqualified tag matches only when it is itself a manifest key.

    Args:
        tag: A tag as stored, matched as written.
        manifest_keys: Manifest requirement ids.

    Returns:
        *tag* itself when it is a manifest key; otherwise, for a qualified
        tag, every key that continues it with ``.`` (a deeper section) or
        ``:`` (a named entry); empty when it names none.
    """
    if tag in manifest_keys:
        return {tag}

    matches: set[str] = set()

    # Qualified with prefix: "rfc9000:4.6" -> match "rfc9000:4.6.*" and
    # "rfc9000:4.6:*"; never "rfc9000:4.60..."
    if ":" in tag:
        for key in manifest_keys:
            if key.startswith((tag + ".", tag + ":")):
                matches.add(key)

    return matches


def is_tag_covered(tag: str, manifest_keys: set[str]) -> bool:
    """Check whether an RFC tag resolves to at least one manifest requirement.

    Wraps ``normalize_tag_to_manifest_ids`` for use in orphan-detection code
    paths, ensuring consistency between coverage computation and orphan
    diagnostics.
    """
    return bool(normalize_tag_to_manifest_ids(tag, manifest_keys))


def _split_tag_group(raw: str) -> List[str]:
    """Split a bracket's raw comma-separated content into trimmed tags."""
    return [t.strip() for t in raw.split(",") if t.strip()]


def parse_rfc_tags(line_text: str) -> List[str]:
    """Parse the RFC tags of a single line of source.

    Every bracket in the scanned part of the line is read, wherever it sits,
    and each comma-separated label in it is judged alone: it is kept when it
    is an RFC tag (``_RFC_TAG_RE``), and a local requirement label such as
    ``[8]``, ``[1c]`` or ``[B:2]`` is dropped. So all of these keep their tag:

    - Inline code annotations: ``require x; # [rfc9000:4.1]``
    - Pure tag comments: ``# [rfc9000:4.1, rfc9000:8.1]``
    - Descriptive comment annotations: ``# Description text [rfc4271:8]``
    - A tag followed by prose (``# [rfc4271:1.1] "quoted RFC text..."``),
      several brackets on one line, and ``//`` comments inside embedded C++
      blocks (``// note. [rfc4271:4.3]``).

    Which part of the line is scanned depends on the line's shape, never on
    the label:

    - A ``#`` comment line is scanned after its leading ``#``. A bracket is
      dropped when another ``#`` occurs between the two: it is on an inline
      comment of commented-out code (``#require foo # [rfc9000:8]``).
      Trade-off: ``## Section [tag]`` markdown headings are dropped too; Ivy
      files don't use markdown headings, so this is acceptable.
    - A ``//`` comment line follows the same rule with ``//`` as the marker.
    - A code line is scanned from its first ``#``, so a bracket in code
      before any ``#`` is never read.

    Args:
        line_text: One line of an ``.ivy`` file.

    Returns:
        The line's RFC tags, in left-to-right document order, each once.
    """
    stripped = line_text.strip()
    marker: Optional[str]
    if stripped.startswith("#"):
        text, marker = stripped, "#"
    elif stripped.startswith("//"):
        text, marker = stripped, "//"
    else:
        # This is a plain character search, not a lexer: a '#' occurring
        # inside a string literal before the real comment (e.g.
        # `x := "# [rfc4271:5]";`) is indistinguishable from a genuine
        # comment marker here and WILL be scanned -- see
        # TestHashScopeIsNotALexer in test_rfc_annotations.py. No known
        # corpus instance of this shape exists; a real fix needs genuine
        # tokenization and is deliberately deferred rather than bolted on
        # here.
        hash_idx = line_text.find("#")
        if hash_idx == -1:
            return []
        text, marker = line_text[hash_idx:], None

    tags: List[str] = []
    for m in _LABEL_GROUP_RE.finditer(text):
        if marker is not None and marker in text[len(marker) : m.start()]:
            continue
        for label in _split_tag_group(m.group(1)):
            if _RFC_TAG_RE.match(label) and label not in tags:
                tags.append(label)
    return tags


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


def annotated_code_index(raw: List[str], masked: List[str], i: int) -> Optional[int]:
    """The 0-based line of the code an annotation on line *i* attaches to.

    A tag either sits on the code line or opens a comment on the line above
    the code it describes; in the second shape the tagged line holds no code,
    so this looks ahead to the first line that does. A blank line ends that
    search -- past it the comment is a section header, not an annotation.

    Args:
        raw: The file's lines as written.
        masked: The same lines with comments and native blocks blanked.
        i: The tag's 0-based line.

    Returns:
        The code's line, or ``None`` when nothing can be attributed.
    """
    if i < 0 or i >= len(masked):
        return None
    if masked[i].strip():
        return i
    j = i + 1
    while j < len(masked) and not masked[j].strip():
        if not raw[j].strip():
            return None
        j += 1
    return j if j < len(masked) else None


def _annotated_code(raw: List[str], masked: List[str], i: int) -> str:
    """The code an annotation on line *i* attaches to, comments masked; "" if none."""
    j = annotated_code_index(raw, masked, i)
    return "" if j is None else masked[j]


def parse_file_rfc_annotations(source: str, filepath: str) -> List[RfcAnnotation]:
    """Scan all lines for RFC tags and return RfcAnnotation nodes.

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
    requirement, which matches the hand audit. Neither model holds an
    annotation at all: their only code-line labels of this kind, ``[B:2]`` and
    ``[1c]``, are local requirement labels, not RFC tags.

    The leading-tag shape is kept deliberately: requiring the tag to sit on the
    code line drops 13 bgp requirements whose annotation is written on the line
    above the check it describes, which understates real coverage.

    A line is an annotation only when it carries an RFC tag
    (``parse_rfc_tags``); a local requirement label, such as the ``[8]``
    in ``payload : frame.arr # [8]``, makes none.

    Args:
        source: The text of one ``.ivy`` file.
        filepath: The path the annotations name as their file.

    Returns:
        One ``RfcAnnotation`` per qualifying line, in line order, each holding
        that line's RFC tags.
    """
    annotations: List[RfcAnnotation] = []
    lines = source.split("\n")
    # Comments and native blocks blanked, offsets preserved, so a line carries
    # code exactly when something survives the mask on it.
    masked_lines = mask_non_code(source).split("\n")
    for i, line in enumerate(lines):
        tags = parse_rfc_tags(line)
        if not tags:
            continue
        on_code_line = i < len(masked_lines) and bool(masked_lines[i].strip())
        code = _annotated_code(lines, masked_lines, i)
        if not on_code_line and (
            not _TAG_LEADS_COMMENT_RE.match(line) or not code.strip()
        ):
            continue
        annotations.append(
            RfcAnnotation(
                id=f"{filepath}:{i}:tags",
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


#: The one warning of a manifest that can be read and holds no mapping.
ROOT_IS_NO_MAPPING = "Manifest root is not a mapping"
_REQUIREMENTS_IS_NO_MAPPING = "'requirements' field is not a mapping"


class ManifestShapeError(yaml.YAMLError):
    """A manifest that is YAML and does not hold what a manifest holds.

    Its text says the whole fault, as that of a YAML error does.
    """


@dataclass
class ManifestLoadResult:
    """What one read of a manifest gave.

    Attributes:
        requirements: The requirements the manifest lists, by their ids.
        metadata: Its ``metadata`` section, or None when it has none.
        warnings: What the load has to say of the manifest: why it could not be
            read, else what ``validate_manifest`` names.
        path: The manifest's path.
        cause: What kept the manifest from being read: the error of the read or of
            the parse, or a :class:`ManifestShapeError`. None when it was read.
        left_out: The id of each entry of ``requirements`` that is no mapping, so
            that it is in none of the requirements; written on one line.
        rfc: Its ``rfc`` field, "" when it has none.
    """

    requirements: Dict[str, RfcRequirement] = field(default_factory=dict)
    metadata: Optional[ManifestMetadata] = None
    warnings: List[str] = field(default_factory=list)
    path: str = ""
    cause: Optional[Exception] = None
    left_out: List[str] = field(default_factory=list)
    rfc: str = ""

    @property
    def unread(self) -> bool:
        """Whether what the manifest lists is not known."""
        return self.cause is not None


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
            note: "..."
            witness: runtime

    ``note`` and ``witness`` are read as written, ``""`` when an entry has none
    or writes the key with no value.

    Args:
        path: The manifest's path.

    Returns:
        The requirements by their ids; none when the manifest cannot be read, which
        the log says.
    """
    return load_manifest_with_metadata(path).requirements


def load_manifest_with_metadata(path: str) -> ManifestLoadResult:
    """Load a manifest, its optional ``metadata`` section included.

    The file is read once, so that the requirements, the warnings and the cause of
    a failure speak of the same text. The log names each of them.

    Args:
        path: The manifest's path.

    Returns:
        What the read gave. An empty file, a root that is no mapping, and
        ``requirements`` that are no mapping count as not read; a manifest without
        requirements, or whose ``requirements`` is null or empty, lists none.
    """
    try:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except UNREADABLE_YAML_ERRORS as exc:
        logger.warning("Failed to load manifest %s", path, exc_info=True)
        reason = unreadable_yaml_reason(exc)
        return ManifestLoadResult(
            path=path, warnings=[f"Failed to load: {reason}"], cause=exc
        )

    warnings = validate_manifest(data)
    for warning in warnings:
        logger.warning("Manifest %s: %s", path, warning)
    if not isinstance(data, dict):
        return ManifestLoadResult(
            path=path, warnings=warnings, cause=ManifestShapeError(ROOT_IS_NO_MAPPING)
        )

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

    entries = data.get("requirements")
    if entries is None:
        entries = {}
    if not isinstance(entries, dict):
        return ManifestLoadResult(
            metadata=metadata,
            warnings=warnings,
            path=path,
            cause=ManifestShapeError(_REQUIREMENTS_IS_NO_MAPPING),
        )

    rfc_name = data.get("rfc", "")
    requirements: Dict[str, RfcRequirement] = {}
    left_out: List[str] = []
    for tag_id, req_data in entries.items():
        if not isinstance(req_data, dict):
            left_out.append(_on_one_line(tag_id))
            continue
        requirements[str(tag_id)] = RfcRequirement(
            id=str(tag_id),
            rfc=str(rfc_name),
            section=str(req_data.get("section", "")),
            text=str(req_data.get("text", "")),
            level=cast(Any, canonical_level(req_data.get("level"))),
            layer=str(req_data.get("layer", "")),
            testable=bool(req_data.get("testable", True)),
            note=str(req_data.get("note") or ""),
            witness=str(req_data.get("witness") or ""),
        )

    return ManifestLoadResult(
        requirements=requirements,
        metadata=metadata,
        warnings=warnings,
        path=path,
        left_out=left_out,
        rfc=str(data.get("rfc") or ""),
    )


# ---------------------------------------------------------------------------
# Manifest validation
# ---------------------------------------------------------------------------

# NONE: the requirement's RFC sentence carries no BCP 14 keyword.
_VALID_LEVELS = {"MUST", "MUST NOT", "SHOULD", "SHOULD NOT", "MAY", "NONE"}
# BCP 14's equivalent keywords (RFC 2119, sections 1-5), each with the keyword it
# reads as. The loader, validate and the requirement extractor all read this table.
_LEVEL_SYNONYMS: Dict[str, str] = {
    "SHALL": "MUST",
    "SHALL NOT": "MUST NOT",
    "REQUIRED": "MUST",
    "RECOMMENDED": "SHOULD",
    "NOT RECOMMENDED": "SHOULD NOT",
    "OPTIONAL": "MAY",
}
# What a requirement with no level loads as; validate_manifest warns about it.
_DEFAULT_LEVEL = "MUST"


def _on_one_line(req_id: object) -> str:
    """Write an entry's id for a warning: a quoted key may span lines, that may not."""
    return " ".join(str(req_id).split())


def _written_level(written: object) -> str:
    """Return a level as written, upper-cased, or "" when there is none.

    A YAML null (``level:``, ``~``) is no level, never ``NONE``.
    """
    if written is None:
        return ""
    return str(written).upper()


def canonical_level(written: object) -> str:
    """Read a requirement's level as its canonical BCP 14 keyword.

    Case is ignored, and a BCP 14 synonym reads as the keyword it stands for
    (``SHALL`` as ``MUST``, ``NOT RECOMMENDED`` as ``SHOULD NOT``). A missing,
    empty or null level reads as ``MUST``, which ``validate_manifest`` warns
    about. Any other value is returned upper-cased, as written.

    Args:
        written: The requirement's ``level`` as the YAML loaded it, or ``None``
            when it has none; also an RFC keyword the analyzer found.

    Returns:
        The canonical level, upper-case.
    """
    level = _written_level(written)
    if not level:
        return _DEFAULT_LEVEL
    return _LEVEL_SYNONYMS.get(level, level)


def level_notes(data: object) -> List[str]:
    """Name each requirement whose level is written as a BCP 14 synonym.

    Each line reads ``Level normalized: <id>: '<written>' reads as
    '<canonical>'``. They are information, never warnings: the manifest stays
    valid. A level that differs from its canonical keyword only in case gets no
    line.

    Args:
        data: The parsed YAML manifest.

    Returns:
        The lines in the manifest's order; empty when ``requirements`` is
        missing or not a mapping.
    """
    if not isinstance(data, dict):
        return []
    reqs = data.get("requirements")
    if not isinstance(reqs, dict):
        return []
    notes: List[str] = []
    for req_id, req_data in reqs.items():
        if not isinstance(req_data, dict):
            continue
        written = req_data.get("level")
        if _written_level(written) in _LEVEL_SYNONYMS:
            notes.append(
                f"Level normalized: {req_id}: '{written}' reads as "
                f"'{canonical_level(written)}'"
            )
    return notes


def validate_manifest(data: dict) -> List[str]:
    """Validate a parsed YAML manifest and return a list of warning messages.

    Checks:
    - ``rfc`` key is present and non-empty
    - ``requirements`` key is present and is a dict
    - Each requirement has ``text``, ``section``, ``level``: a missing, empty
      or null level is a warning (the loader reads it as ``MUST``)
    - Levels are valid: a canonical BCP 14 keyword or one of its synonyms, case
      ignored. A synonym is no warning; ``level_notes`` names it as information
    - No duplicate requirement IDs (YAML allows overwrite)
    """
    warnings: List[str] = []

    if not isinstance(data, dict):
        warnings.append(ROOT_IS_NO_MAPPING)
        return warnings

    if not data.get("rfc"):
        warnings.append("Missing or empty 'rfc' field")

    reqs = data.get("requirements")
    if reqs is None:
        warnings.append("Missing 'requirements' field")
        return warnings
    if not isinstance(reqs, dict):
        warnings.append(_REQUIREMENTS_IS_NO_MAPPING)
        return warnings

    seen_ids: set[str] = set()
    for req_id, req_data in reqs.items():
        named = _on_one_line(req_id)
        if str(req_id) in seen_ids:
            warnings.append(f"Duplicate requirement ID: {named}")
        seen_ids.add(str(req_id))

        if not isinstance(req_data, dict):
            warnings.append(f"{named}: requirement entry is not a mapping")
            continue

        if not req_data.get("text"):
            warnings.append(f"{named}: missing or empty 'text' field")
        if not req_data.get("section"):
            warnings.append(f"{named}: missing or empty 'section' field")

        level = _written_level(req_data.get("level"))
        if not level:
            warnings.append(f"{named}: missing or empty 'level' field")
        elif level not in _VALID_LEVELS and level not in _LEVEL_SYNONYMS:
            warnings.append(
                f"{named}: invalid level '{req_data.get('level')}'. "
                f"Valid levels: {sorted(_VALID_LEVELS)}"
            )

    return warnings


# ---------------------------------------------------------------------------
# Manifest discovery
# ---------------------------------------------------------------------------


#: How the file name of a requirement manifest ends.
MANIFEST_NAME_END = "_requirements.yaml"


def find_manifests(
    workspace_root: str,
    protocol: str | None = None,
    *,
    exclude_paths: Iterable[str],
    unread: Optional[List[OSError]] = None,
    searched: Optional[List[str]] = None,
) -> List[str]:
    """Glob for ``*_requirements.yaml`` under ``protocol-testing/`` or the root itself.

    A folder the project excludes is not searched, nor anything beneath it. Nor is
    one named in
    :data:`~ivy_lsp.infra.utils.folder_exclusion.DEFAULT_EXCLUDE_DIRS`, at any
    depth, as both walks for ``.ivy`` files skip it. Such a name does not count for
    *workspace_root* itself, where the search starts. A protocol's folder that is a
    link is searched, and named by the link; another link to a folder is not followed.
    A folder that such a link leads to is not searched below another protocol's: its
    manifests are found once, under the link's name.

    Args:
        workspace_root: Workspace root or a protocol directory inside
            ``protocol-testing/`` (e.g. from IndexBuilder per-protocol builds).
        protocol: When set, restrict search to ``protocol-testing/{protocol}/``
            so manifests from other protocols are excluded. A protocol whose
            folder has a skipped name has none.
        exclude_paths: The project's excluded folders, relative to
            *workspace_root* or absolute. A caller that searches a protocol
            directory names them from that directory, or in full. Empty when
            nothing is excluded.
        unread: When given, gains the error of each folder that could not be
            listed, in the order of their paths, so that a caller can say what
            was not searched; without it, one WARNING names each. A folder that
            is left out gives none.
        searched: When given, gains the path of each folder that was listed.

    Returns:
        The manifests' paths, sorted.
    """
    excluded = [os.path.join(workspace_root, p) for p in exclude_paths if p]
    results: List[str] = []
    pt_dir = os.path.join(workspace_root, "protocol-testing")
    starts: List[str] = []
    if os.path.isdir(pt_dir):
        links = linked_protocol_folders(workspace_root)
        if protocol:
            proto_dir = os.path.join(pt_dir, protocol)
            if protocol in DEFAULT_EXCLUDE_DIRS and os.path.isdir(proto_dir):
                # A walk from the workspace root does not reach it.
                return []
            if os.path.isdir(proto_dir):
                starts = [proto_dir]
        if not starts:
            # protocol-testing/ is listed too when it is itself a link.
            linked = [os.path.join(workspace_root, place) for _folder, place in links]
            starts = list(dict.fromkeys([pt_dir, *linked]))
        for start in starts:
            real = os.path.realpath(start)
            excluded += [
                os.path.join(start, os.path.relpath(folder, real))
                for folder, _place in links
                if folder != real and is_excluded_path(folder, [real])
            ]
    else:
        # Fallback: root is already inside protocol-testing/ (IndexBuilder)
        starts = [workspace_root]

    def _note_unread(exc: OSError) -> None:
        # One gone since the walk began holds nothing.
        if isinstance(exc, FileNotFoundError):
            return
        if unread is not None:
            unread.append(exc)
        else:
            logger.warning(
                "%s was not searched for requirement manifests (%s); any "
                "requirement listed there is missing",
                exc.filename,
                exc.strerror,
            )

    walks = (searched_folders(start, excluded, _note_unread) for start in starts)
    for dirpath, filenames in chain.from_iterable(walks):
        if searched is not None:
            searched.append(dirpath)
        for fname in filenames:
            if fname.endswith(MANIFEST_NAME_END):
                results.append(os.path.join(dirpath, fname))
    if unread is not None:
        unread.sort(key=lambda exc: exc.filename)
    # os.walk() does not guarantee traversal order, so sort for a
    # deterministic result -- manifest order drives first-seen prefix
    # matching downstream.
    return sorted(results)


def load_manifests(
    workspace_root: str,
    protocol: str | None = None,
    *,
    exclude_paths: Iterable[str],
    unread: Optional[List[OSError]] = None,
) -> List[ManifestLoadResult]:
    """Find the requirement manifests and load each once.

    Args:
        workspace_root: As :func:`find_manifests` takes it.
        protocol: As :func:`find_manifests` takes it.
        exclude_paths: As :func:`find_manifests` takes them.
        unread: As :func:`find_manifests` takes it: the folders that could not be
            listed. A manifest that could not be read is in the answer.

    Returns:
        What the read of each manifest gave, in the order of their paths.
    """
    return [
        load_manifest_with_metadata(path)
        for path in find_manifests(
            workspace_root, protocol, exclude_paths=exclude_paths, unread=unread
        )
    ]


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
    reached_only_via_prefix: int = 0

    @property
    def uncovered(self) -> int:
        """Return count of requirements not yet covered."""
        return self.total - self.covered

    @property
    def summary_line(self) -> str:
        """One-line count of the requirements only a coarse tag reaches.

        Empty when no requirement is reached only by prefix expansion, so
        the field is safe to render unconditionally at any call site.
        """
        if not self.reached_only_via_prefix:
            return ""
        return (
            f"{self.reached_only_via_prefix} requirement(s) reached only "
            "through coarse-tag prefix expansion are not counted as covered; "
            "coverage requires an exact tag per requirement."
        )


def exact_manifest_id(tag: str, manifest_keys: set[str]) -> Optional[str]:
    """Return the manifest ID that ``tag`` exactly identifies, or ``None``.

    A tag exactly identifies a requirement when it IS a manifest key, matched
    as written. This is distinct from prefix/section *expansion*, where a tag
    matches several deeper keys (e.g. ``"rfc4271:6"`` matching
    ``"rfc4271:6.1"``, ``"rfc4271:6.2"``, ...): that is a coarse match, not an
    exact one, and must not be counted as coverage.

    Args:
        tag: A tag as stored.
        manifest_keys: Manifest requirement ids.

    Returns:
        *tag* when it is one of *manifest_keys*, else ``None``.
    """
    return tag if tag in manifest_keys else None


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
            that witness's raw RFC tags, unresolved.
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


@dataclass(frozen=True)
class TagSite:
    """One RFC tag at one tagged line.

    Attributes:
        tag: The tag as written, without its brackets.
        file: The tagged line's file, as the annotation names it.
        line: The tagged line, as the annotation numbers it.
    """

    tag: str
    file: str
    line: int


@dataclass(frozen=True)
class TagCredit:
    """What one walk over a reading's RFC tags credits, before any demotion.

    Attributes:
        sites: Per requirement id, each annotation whose tag reaches it, with
            whether that tag names the id exactly, in the walk's order.
        exact_ids: Every id some tag names exactly.
        non_exact_tags: One entry per tag site that names no id exactly, on a
            protocol whose manifests list requirements.
        unlisted_tags: The same entries on a protocol whose manifests list none.
    """

    sites: Dict[str, List[tuple[RfcAnnotation, bool]]]
    exact_ids: set[str]
    non_exact_tags: List[TagSite]
    unlisted_tags: List[TagSite]


def credit_tags(
    annotations: Iterable[RfcAnnotation],
    manifest_keys: set[str],
    *,
    protocol_lists_none: bool,
) -> TagCredit:
    """Walk every tag of every annotation once, as coverage credits them.

    A tag that names a manifest id exactly credits it (:func:`exact_manifest_id`);
    any other tag reaches each id its prefix expands to
    (:func:`normalize_tag_to_manifest_ids`) as a coarse site, and is kept for
    the coarse-tag warnings -- or, on a protocol whose manifests list no
    requirement, for the one warning that names them all.

    Args:
        annotations: The reading's RFC tagged lines.
        manifest_keys: The reading's protocol's manifest requirement ids.
        protocol_lists_none: Whether that protocol's manifests list none.

    Returns:
        The walk's sites, exact ids and non-exact tag entries.
    """
    sites: Dict[str, List[tuple[RfcAnnotation, bool]]] = {}
    exact_ids: set[str] = set()
    non_exact_tags: List[TagSite] = []
    unlisted_tags: List[TagSite] = []
    for ann in annotations:
        for tag in ann.tags:
            exact_id = exact_manifest_id(tag, manifest_keys)
            if exact_id is not None:
                exact_ids.add(exact_id)
                sites.setdefault(exact_id, []).append((ann, True))
                continue
            site = TagSite(tag, ann.file, ann.line)
            if protocol_lists_none:
                unlisted_tags.append(site)
            else:
                non_exact_tags.append(site)
            for rfc_id in normalize_tag_to_manifest_ids(tag, manifest_keys):
                sites.setdefault(rfc_id, []).append((ann, False))
    return TagCredit(sites, exact_ids, non_exact_tags, unlisted_tags)


def no_requirement_tags_warning(tags: Iterable[TagSite], protocol: str) -> str:
    """Build the one warning for the RFC tags read on a protocol with no requirement.

    It stands in for the tags' :func:`tag_warnings`: none of the protocol's
    requirements manifests lists a requirement, so every tag names none. Every
    tag site is counted, and each tag's document -- the part before its first
    ``:``, which ``_RFC_TAG_RE`` guarantees -- is named once, sorted, so the text
    does not depend on the order a model returns its tags in.

    Args:
        tags: The tags read, one entry per tag site.
        protocol: The protocol none of whose manifests lists a requirement, or
            ``"the workspace"`` when none of any protocol does.

    Returns:
        ``"<N> RFC tag sites (<documents>) name no requirement of <protocol>: no
        requirements manifest of <protocol> lists one."``, in the singular for
        one site.
    """
    tags = list(tags)
    documents = ", ".join(sorted({site.tag.partition(":")[0] for site in tags}))
    one = len(tags) == 1
    sites = f"{len(tags)} RFC tag {'site' if one else 'sites'}"
    return (
        f"{sites} ({documents}) {'names' if one else 'name'} no requirement of "
        f"{protocol}: no requirements manifest of {protocol} lists one."
    )


#: A tag warning's ``kind``, and the word that opens its sentence.
_TAG_KIND_WORDS = {"coarse": "Coarse", "unresolvable": "Unresolvable"}


def tag_warnings(
    tags: Iterable[TagSite], manifest_keys: set[str], credited: set[str]
) -> List[Dict[str, Any]]:
    """Build one warning per distinct coarse or unresolvable tag of a reading.

    Callers already know no tag in *tags* is an exact match (see
    ``exact_manifest_id``). Two distinct kinds follow from
    ``normalize_tag_to_manifest_ids``:

    - a tag that reaches requirements by prefix expansion is ``coarse``, and its
      text names every entry it resolves to, none of which it credits;
    - a tag that reaches none is ``unresolvable`` -- it matches nothing at all,
      exact or by prefix, which is a different defect than being merely imprecise.

    Each distinct tag gets one entry carrying how many sites hold it and each
    site, and the entries are sorted by tag, so the same files give the same
    warnings whatever order the model returns their tags in. A coarse tag's text
    tells the entries no tag in the reading credits from those an exact tag
    elsewhere in the reading credits, and when it reaches only credited entries
    it says the tag adds no coverage. The tag and its count are fields, so the
    text states neither; :func:`tag_warning_sentence` says the whole warning.

    Shared by ``compute_coverage()`` here and by the exact-match counting in
    ``mcp/tools/traceability.py`` (stats and matrix modes), so the wording -- and
    the matching logic behind it -- is defined once.

    Args:
        tags: The reading's tag sites that credit nothing.
        manifest_keys: Manifest requirement ids, for prefix expansion.
        credited: The ids the same reading credits as covered, after the
            trivial-witness demotion, so a warning never calls credited an
            id the reading counts as uncovered.

    Returns:
        One ``{tag, kind, count, sites: [{file, line}], text}`` per distinct tag,
        sorted by tag, its sites in the reading's order.
    """
    by_tag: Dict[str, List[TagSite]] = {}
    for site in tags:
        by_tag.setdefault(site.tag, []).append(site)
    entries: List[Dict[str, Any]] = []
    for tag, group in sorted(by_tag.items()):
        kind, text = _tag_warning(
            normalize_tag_to_manifest_ids(tag, manifest_keys), credited
        )
        entries.append(
            {
                "tag": tag,
                "kind": kind,
                "count": len(group),
                "sites": [{"file": site.file, "line": site.line} for site in group],
                "text": text,
            }
        )
    return entries


def tag_warning_sentence(entry: Dict[str, Any]) -> str:
    """One :func:`tag_warnings` entry as a whole sentence, for a reader with no table.

    Args:
        entry: A :func:`tag_warnings` entry.

    Returns:
        ``"<Kind> tag [<tag>] (<n> site(s)) <text>"``.
    """
    count = entry["count"]
    head = f"[{entry['tag']}] ({count} {'site' if count == 1 else 'sites'})"
    return f"{_TAG_KIND_WORDS[entry['kind']]} tag {head} {entry['text']}"


def _tag_warning(expanded: set[str], credited: set[str]) -> tuple[str, str]:
    """Word one tag's warning for :func:`tag_warnings`: its kind and its text."""
    if not expanded:
        return (
            "unresolvable",
            "does not match any requirement in the manifest, exactly or by prefix.",
        )
    lead = (
        "is not an exact requirement ID; it only resolves via prefix expansion "
        f"to {len(expanded)} requirement(s), "
    )
    elsewhere = sorted(expanded & credited)
    nowhere = sorted(expanded - credited)
    if not elsewhere:
        return (
            "coarse",
            f"{lead}none credited as covered: {nowhere}. Use an exact tag per "
            "requirement.",
        )
    if not nowhere:
        return (
            "coarse",
            f"{lead}each already credited by an exact tag elsewhere in this "
            f"reading: {elsewhere}. This tag adds no coverage.",
        )
    return (
        "coarse",
        f"{lead}none credited by this tag. Credited by no tag in this reading: "
        f"{nowhere}; credited by an exact tag elsewhere in this reading: "
        f"{elsewhere}. Use an exact tag per requirement.",
    )


def compute_coverage(
    annotations: List[RfcAnnotation],
    requirements: Dict[str, RfcRequirement],
) -> CoverageStats:
    """Compute exact-match coverage of requirements by source annotations.

    Only tags that exactly identify a manifest requirement ID count toward
    coverage (see ``exact_manifest_id``). A tag that resolves to one or
    more requirements only via prefix/section expansion -- e.g. a bracket
    tag ``[rfc4271:6]`` matching every ``rfc4271:6.*`` entry, or
    ``[rfc4271:8.2.2]`` matching its section's named ``rfc4271:8.2.2:*``
    entries -- counts as covering none of them; it produces a "coarse tag"
    warning naming those entries instead. A tag that resolves to nothing at
    all, exact or prefix, produces a distinctly worded "unresolvable tag"
    warning. Each distinct such tag gets one warning sentence, naming how many
    sites carry it (:func:`tag_warnings`, :func:`tag_warning_sentence`). This
    mirrors -- but is deliberately stricter than --
    ``normalize_tag_to_manifest_ids``, which
    orphan detection (``is_tag_covered``) uses to ask "does this tag resolve
    to anything at all".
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
    prefix_only_ids: set[str] = set()
    non_exact_tags: List[TagSite] = []
    for ann in annotations:
        for tag in ann.tags:
            if exact_manifest_id(tag, manifest_keys) is not None:
                continue
            prefix_only_ids.update(normalize_tag_to_manifest_ids(tag, manifest_keys))
            non_exact_tags.append(TagSite(tag, ann.file, ann.line))
    # The monitoring panel reads sentences: it has no table to put the tag,
    # the count and the sites in.
    warnings = [
        tag_warning_sentence(entry)
        for entry in tag_warnings(non_exact_tags, manifest_keys, covered_ids)
    ]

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
            "compute_coverage: %d requirement(s) reached only through prefix "
            "expansion are not counted as covered: %s",
            len(prefix_only_ids),
            sorted(prefix_only_ids),
        )

    return CoverageStats(
        total=total,
        covered=covered,
        by_level=by_level,
        by_layer=by_layer,
        warnings=warnings,
        reached_only_via_prefix=len(prefix_only_ids),
    )
