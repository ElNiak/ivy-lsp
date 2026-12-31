"""Traceability tools: ivy_coverage (unified coverage dispatcher).

Coverage sub-functions:
- _ivy_traceability_matrix  -- requirement-to-annotation mapping
- _ivy_requirement_coverage -- stats by level/layer
- _ivy_coverage_gaps        -- unguarded state vars, uncovered requirements
- _ivy_coverage_diff        -- regression diff against cached baseline

Extraction and manifest tools live in ``traceability_extraction.py``.
"""

from __future__ import annotations

import asyncio
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, get_args

from pydantic import Field

from ivy_lsp.core.semantic.readback import ReadbackReading, readbacks_version
from ivy_lsp.core.semantic.summaries import DEGRADATION_CAUSES
from ivy_lsp.core.workspace.context import protocol_directories, stored_index_dir
from ivy_lsp.infra.observability import ToolTraceContext, get_logger
from ivy_lsp.infra.utils.linked_folders import linked_protocol_folders
from ivy_lsp.infra.utils.source_masking import mask_non_code
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.tools import (
    error_response,
    facts_once,
    inject_counted_text,
    invalid_argument,
    preserved,
    recovery,
    safe_tool,
    whole_result,
)
from ivy_lsp.mcp.tools._helpers import (
    FoundManifests,
    ManifestsRead,
    ScopeRead,
    build_viz_params,
    deep_index_ended_early,
    excluded_folders,
    existing_protocol_dir_or_error,
    get_model_or_error,
    get_req_graph_within_build_wait,
    listed_folder,
    no_requirement_reading,
    one_based_line,
    orphan_basis_for,
    placed_scope_or_error,
    protocol_folder,
    read_manifests,
    read_scope,
    resolve_effective_protocol,
    root_relative,
    show_entry_line_one_based,
)

logger = get_logger(__name__)


def _tag_warning_entries(
    tags: list, req_ids: set[str], credited: set[str], root: str
) -> list[dict[str, Any]]:
    """A reading's tag warnings as a reply carries them.

    Each site is named relative to *root*, with a one-based line.

    Args:
        tags: The reading's ``TagSite`` entries that credit nothing.
        req_ids: The manifest requirement ids, for prefix expansion.
        credited: The ids the reading credits as covered, after the demotion.
        root: The workspace root the sites' paths are named under.

    Returns:
        :func:`~ivy_lsp.core.semantic.rfc_annotations.tag_warnings`' entries,
        each site's file relative to *root* and its line counted from 1.
    """
    from ivy_lsp.core.semantic.rfc_annotations import tag_warnings

    entries = tag_warnings(tags, req_ids, credited)
    links = linked_protocol_folders(root)
    for entry in entries:
        entry["sites"] = [
            {
                "file": root_relative(root, site["file"], links),
                "line": one_based_line(site["line"]),
            }
            for site in entry["sites"]
        ]
    return entries


# The number of assertion sites a coverage matrix row lists once ``max_items``
# cuts (any value above 0, whatever it is); ``assertions_total`` keeps the count.
_SITES_PER_MATRIX_ROW = 4


@dataclass(frozen=True)
class _CoverageBaseline:
    """What a coverage ``diff`` compares against: one ``stats`` run's sets, uncut.

    Only ``stats`` writes one, and only once every file of its scope is
    analysed: such a run, an empty scope's included, replaces its scope's
    baseline, and a run taken before then writes none and leaves the previous
    one. A run on a protocol, or a workspace, none of whose requirements manifests
    lists a requirement writes none either, nor does one that could not read every
    manifest, unless its scope is empty. It is copied from the run's result
    before the reply's cuts, so the ``compact`` strip and the ``max_items`` cap
    never reach it, and a ``gaps`` or ``diff`` call never moves it.
    ``empty_scope`` marks a run whose scope held no RFC annotations; its two
    sets are empty.
    """

    covered_ids: frozenset[str]
    uncovered_ids: frozenset[str]
    coverage_percent: float
    extraction_tiers: tuple[str, ...] | None
    scope_reading: dict[str, Any]
    empty_scope: bool


def _baseline_key(effective_protocol: str | None, relative_path: str | None) -> str:
    """The coverage baseline's key: one scope is one protocol and one path.

    It must include the protocol, else diffing one protocol's coverage against
    a stale baseline from a different protocol silently succeeds.
    """
    return f"{effective_protocol or '__any__'}::{relative_path or '__global__'}"


def _reading_words(reading: dict[str, Any]) -> str:
    """A scope reading in words: what it was read as, and over how many files."""
    files = reading["files"]
    return f"{reading['read_as']} with {files} {'file' if files == 1 else 'files'}"


def _diff_refused(reason: str, detail: str) -> dict:
    """Refuse a coverage diff for a cause the caller can fix, under its own reason.

    Args:
        reason: The ERROR reason naming the cause.
        detail: The refusal's text, which is both its message and its detail.

    Returns:
        An ``error_response`` carrying an explicit ERROR outcome, so the reply
        is not typed ``internal_error``, the server's own fault.
    """
    response = error_response(detail)
    response["outcome"] = _outcome.make(
        "ivy_coverage", _outcome.ERROR, reason=reason, detail=detail
    )
    _outcome.validate(response["outcome"])
    return response


def _no_requirement_detail(listed: _RequirementsRead) -> str:
    """Say why there is no requirement to cover, as far as the manifests tell.

    Args:
        listed: What the call read, with a :attr:`_RequirementsRead.no_requirement`.

    Returns:
        The coverage outcome's detail. Only a protocol, or a workspace, searched
        whole, whose every manifest could be read, is said to list none.
    """
    reading = listed.no_requirement
    assert reading is not None
    text = f"{reading.detail}, so there is no requirement to cover"
    if reading.whole:
        about = "the workspace" if listed.protocol is None else "the protocol"
        text += f": this is a fact about {about}, not about coverage"
    return text


@dataclass(frozen=True)
class _RequirementsRead:
    """The requirements a coverage call counts, and the manifests it looked for.

    Attributes:
        protocol: The protocol whose manifests were read, or None for every
            protocol's: no protocol resolved, or one with no folder.
        requirements: The requirements, manifest by manifest.
        found: The manifests found, each read once at the call.
        no_requirement: What the manifests say when none lists a requirement, else
            None.
    """

    protocol: str | None
    requirements: list
    found: FoundManifests
    no_requirement: ManifestsRead | None

    @property
    def missed(self) -> list[str]:
        """The warnings of every place where requirements may be listed unread."""
        return [*self.found.not_searched, *self.found.not_read]

    @property
    def untold(self) -> list[str]:
        """What is missed, unless the no-requirement detail names it.

        Nothing when manifests of a protocol alone were unread, since that detail
        names each. Beside a folder that could not be searched, and for the whole
        workspace, it is all of it: no detail is given then.
        """
        told = (
            self.no_requirement is not None
            and self.protocol is not None
            and not self.found.not_searched
        )
        return [] if told else self.missed

    def warnings(self, no_obligations: bool) -> list[str]:
        """Return what a reply warns of.

        Args:
            no_obligations: Whether the reply's outcome is the no-obligations one,
                which names itself what :attr:`untold` leaves out.

        Returns:
            The warnings, those of entries left out of a manifest last.
        """
        missed = self.untold if no_obligations else self.missed
        return [*missed, *self.found.entries_not_read]


def _read_requirements(ctx: Any, protocol: str | None) -> _RequirementsRead:
    """Read the requirements a coverage call counts.

    They are what the manifests list at the call, not what the model held when it was
    built: so the total and the warnings speak of the same files, and a protocol
    counts its own manifests alone, where a model merged over several protocol
    folders holds every protocol's. With no protocol an id that two manifests list
    counts once, and a workspace with no manifest has no requirement, whatever the
    model still holds of one that was deleted since.

    Args:
        ctx: The tool context.
        protocol: The resolved protocol, or None for every protocol's.

    Returns:
        The requirements, the manifests found, and why there is no requirement when
        none was read.
    """
    own = protocol if protocol_folder(ctx.root, protocol) is not None else None
    found = read_manifests(ctx.root, own, exclude_paths=excluded_folders(ctx))
    listed = found.requirements
    if own is None:
        listed = list({req.id: req for req in listed}.values())
    return _RequirementsRead(
        own,
        listed,
        found,
        None if listed else no_requirement_reading(ctx, own, found),
    )


def _sentences(*notes: str) -> str:
    """Join notes into one text, each ended by one full stop."""
    return " ".join(f"{note.rstrip('.')}." for note in notes)


def _coverage_outcome(figures: dict[str, Any], missed: list[str]) -> dict:
    """Derive the outcome, which claims no zero that an unread list may explain.

    Args:
        figures: What ``compute_coverage_outcome`` takes.
        missed: :attr:`_RequirementsRead.untold`.

    Returns:
        ERROR ``environment_missing`` when no requirement was read and a folder of
        manifests, or a manifest, could not be; else ``compute_coverage_outcome``'s
        answer, as it is for a model that is not ready and an empty scope.
    """
    outcome = _outcome.compute_coverage_outcome(figures)
    if (
        figures["total"]
        or not missed
        or outcome["reason"] in ("model_not_ready", "empty_scope")
    ):
        return outcome
    unread = _outcome.make(
        "ivy_coverage",
        _outcome.ERROR,
        reason="environment_missing",
        detail=_sentences("No requirement to cover was read", *missed),
        evidence_=_outcome.evidence("requirements"),
        freshness=outcome["freshness"],
    )
    _outcome.validate(unread)
    return unread


def _extraction_tiers(graph: Any) -> list[str] | None:
    """Sorted, deduplicated extraction tiers behind *graph*'s requirement nodes.

    Lets a response carry which tier(s) -- "ast" | "lexer" | "regex" --
    produced its requirement count, so a caller comparing two coverage
    numbers can tell whether the model changed or only the extractor did.

    Returns ``None`` when *graph* itself is unavailable (mid-build, on
    cooldown, or permanently failed) -- distinct from ``[]``, which means
    the graph exists but genuinely holds no requirements. Collapsing both
    into ``[]`` would make "no requirements" and "couldn't check" look
    identical to a caller. The tiers are read from one copy of *graph*
    (``snapshot()``).
    """
    if graph is None:
        return None
    return sorted({r.extraction_tier for r in graph.snapshot().requirements.values()})


def _read_current_readbacks(
    ctx: Any, protocol: str | None
) -> tuple[ReadbackReading, list[str]]:
    """A protocol's read-backs held against its sources, and what was not consulted.

    ``ivy_readback``'s own module resolves the directory, so both tools read the
    same file, also on a server that holds no loaded copy of the stored indexes.

    An unresolvable protocol degrades to an empty reading instead of
    propagating the resolver's ``error_response``. What the user said of
    the read-backs is additive: returning that error would replace a caller's
    tag-coverage numbers with a failure.

    But an empty reading alone would be a lie by omission, because it is
    byte-identical to "nobody compared any covered requirement". The
    two cases it hides are real: an unscoped call with several protocols
    indexed pairs the *widest* ``covered_ids`` -- the handler loads every
    protocol's manifests -- with the emptiest possible lookup; and a protocol
    that has no index still has real coverage, because
    coverage comes from manifests on disk rather than from the index. So the
    reason travels back with the reading, for the caller to surface. This is the
    same distinction `_extraction_tiers` above draws by returning ``None``
    rather than ``[]``.

    Args:
        ctx: MCP ToolContext carrying the loaded workspace context.
        protocol: Protocol whose index stores the read-backs. Pass the
            already-resolved protocol: the resolver infers with no
            path to go on, so handing it the raw argument could send it to a
            different protocol than the coverage numbers were computed for.

    Returns:
        ``(reading, warnings)``. *warnings* says why no read-back index
        was consulted, or names each source that could not be read; it is empty
        when the lookup ran whole, also when it found nothing.
    """
    from ivy_lsp.mcp.tools.readback import read_readbacks, resolve_index_dir_anywhere

    resolved = resolve_index_dir_anywhere(ctx, protocol)
    if isinstance(resolved, dict):
        return ReadbackReading({}, {}), [
            "Read-backs were not consulted: "
            f"{resolved.get('message', 'no read-back index resolved')} "
            "Tag coverage is unaffected; every covered requirement reads as "
            "unconfirmed for this reason alone."
        ]
    index_dir, held = resolved
    return read_readbacks(index_dir, ctx.root, held, excluded_folders(ctx))


#: path -> (mtime, raw lines, comment-masked lines). One read per annotated
#: file per edit, which is what keeps the witness affordable on a workspace
#: whose annotations span a few hundred sources.
_ANNOTATION_LINE_CACHE: dict[str, tuple[float, list[str], list[str]]] = {}


def _annotation_lines(path: str) -> tuple[list[str], list[str]]:
    """Raw and comment-masked lines of *path*, cached on mtime."""
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return [], []
    hit = _ANNOTATION_LINE_CACHE.get(path)
    if hit is not None and hit[0] == mtime:
        return hit[1], hit[2]
    try:
        source = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return [], []
    raw = source.split("\n")
    masked = mask_non_code(source).split("\n")
    _ANNOTATION_LINE_CACHE[path] = (mtime, raw, masked)
    return raw, masked


def annotation_code(ann: Any) -> tuple[int | None, str]:
    """The code an annotation attaches to, read from its file on disk now.

    Two annotation shapes are legal (see ``parse_file_rfc_annotations``): the
    tag sits on the code line, or the tag opens a comment on the line above
    the code it describes. ``annotated_code_index`` finds the code's line in
    either shape.

    Args:
        ann: An ``RfcAnnotation``. Its ``line`` is 0-based.

    Returns:
        The code's 0-based line and its masked text, or ``(None, "")`` when
        nothing can be attributed.
    """
    from ivy_lsp.core.semantic.rfc_annotations import annotated_code_index

    raw, masked = _annotation_lines(ann.file)
    j = annotated_code_index(raw, masked, ann.line)
    return (None, "") if j is None else (j, masked[j])


def _trivial_assertion_witness(
    annotations: list, req_ids: set[str], *, surface: str = "ivy_coverage"
) -> tuple[list[dict], list[str]]:
    """Requirement ids whose only exact assertions assert nothing.

    A requirement carrying one real check and one ``require true`` stays
    covered: the real check discharges it and the trivial one is noise. Only
    a requirement with no non-trivial exact assertion anywhere is demoted.

    Args:
        annotations: The RfcAnnotation nodes in scope.
        req_ids: Manifest requirement ids, for exact tag resolution.
        surface: The tool the demotion log line names.

    Returns:
        ``(trivial_sites, vacuous_ids)``. Site ``line`` numbers are 1-based,
        as an MCP result shows them, matching the sibling ``assertions``
        records in the same payload.
    """
    from ivy_lsp.core.semantic.rfc_annotations import (
        credit_exact_ids,
        exact_manifest_id,
    )

    # This surface decides triviality lexically, through the byte-vendored copy
    # in `mcp/outcome.py` -- pinned by OUTCOME_CONTRACT_SHA256 and never edited.
    # Reading it here and handing the kernel a bool is exactly what keeps the
    # pinned bytes out of the refactor.
    scanned = [
        (ann, code, _outcome.is_trivial_assertion(code))
        for ann, (_line, code) in ((ann, annotation_code(ann)) for ann in annotations)
    ]

    _covered, vacuous_ids = credit_exact_ids(
        ((ann.tags, trivial) for ann, _code, trivial in scanned),
        req_ids,
        surface=surface,
    )

    # This surface's extra: the witness report. A site is worth showing only
    # when it is trivial *and* actually credits something -- a trivial line
    # whose tags resolve to nothing is an unresolvable-tag problem, not a
    # vacuous-assertion one, and conflating them sends the reader to the wrong
    # fix. Only trivial annotations need resolving, so the rest are skipped.
    trivial_sites: list[dict] = []
    for ann, code, trivial in scanned:
        if not trivial:
            continue
        if any(exact_manifest_id(tag, req_ids) is not None for tag in ann.tags):
            trivial_sites.append(
                {
                    "file": ann.file,
                    "line": one_based_line(ann.line),
                    "tags": list(ann.tags),
                    "text": code.strip(),
                }
            )
    return trivial_sites, sorted(vacuous_ids)


def matrix_row(req: Any, sites: list[dict], covered: bool) -> dict:
    """One requirement's coverage matrix row, its sites sorted, uncut.

    Exact sites come first, then by file and line, in every reply: a cut reply
    keeps the exact ones, and an uncut one lists the same order.

    Args:
        req: An ``RfcRequirement``.
        sites: Its assertion sites, each ``{file, line, exact}`` plus any keys a
            caller adds, in any order.
        covered: Whether coverage counts it covered.

    Returns:
        The row, with ``assertions_total`` the number of *sites*.
    """
    ordered = sorted(
        sites, key=lambda site: (not site["exact"], site["file"], site["line"])
    )
    return {
        "id": req.id,
        "rfc": req.rfc,
        "section": req.section,
        "level": req.level,
        "text": req.text[:120],
        "covered": covered,
        "assertions": ordered,
        "assertions_total": len(ordered),
    }


def _split_rows_by_scope(result: dict) -> None:
    """Leave a scoped matrix the rows whose requirement has a site in its scope.

    Over any reading but the whole model, a row stays when its requirement has
    an assertion site in the scope, exact or coarse, and every other
    requirement is named in ``unasserted_ids``, in manifest order, counted by
    ``unasserted_total``. The full matrix is
    remembered uncut first, so the reply's whole result keeps every row and its
    closing line names that whole. The counts and the outcome were taken over
    every row and stay as they are. A result with no reading, an error, is left
    alone.

    Args:
        result: A matrix result, changed in place.
    """
    reading = result.get("scope_reading")
    matrix = result.get("matrix")
    if not isinstance(reading, dict) or not isinstance(matrix, list):
        return
    if reading.get("read_as") == "whole_model":
        return
    unasserted = [row["id"] for row in matrix if not row["assertions"]]
    if unasserted:
        whole_result.remember_uncut(result, "matrix", matrix)
        result["matrix"] = [row for row in matrix if row["assertions"]]
    result["unasserted_ids"] = unasserted
    result["unasserted_total"] = len(unasserted)


def _index_freshness(ctx: Any, protocol: str | None) -> str:
    """*protocol*'s index staleness, read from the on-disk manifest at call time.

    Reads through ``IndexBuilder.check_status`` -- the way ``protocols_summary``
    does -- rather than from the ``WorkspaceContext`` the server loaded at start,
    so a source edited since then reads stale and ``ivy_coverage``'s
    ``index_stale`` fires honestly.

    Args:
        ctx: A tool context with ``root``.
        protocol: The protocol name, or None.

    Returns:
        ``fresh``, ``stale_minor``, ``stale_major`` or ``empty``; ``"unknown"``
        for no protocol, no directory, or a read that failed (a WARNING names
        the cause). A missing manifest is ``stale_major`` when there is something
        to index, and that is ``check_status``'s call.
    """
    if not protocol:
        return "unknown"
    try:
        protocol_dir = os.path.join(ctx.root, "protocol-testing", protocol)
        if not os.path.isdir(protocol_dir):
            return "unknown"
        from ivy_lsp.lsp.index_builder import IndexBuilder

        return IndexBuilder(ctx.root, None).check_status(protocol_dir)["status"]
    except Exception:
        logger.warning(
            "index freshness failed for protocol %s", protocol, exc_info=True
        )
        return "unknown"


def _model_state(ctx: Any) -> str | None:
    """The builder state behind the model just handed out, or ``None``.

    Read it immediately after ``get_model_or_error`` succeeds, never at
    result-assembly time: a concurrent ``invalidate_caches()`` between the two
    would report a state that does not describe the model the numbers were
    counted from, and the envelope would turn a good measurement into a
    spurious ERROR.

    Args:
        ctx: Workspace context exposing ``get_model_status()``.

    Returns:
        The state string, or ``None`` when the context cannot report one --
        absence asserts nothing, and the envelope treats it that way.
    """
    getter = getattr(ctx, "get_model_status", None)
    if getter is None:
        return None
    try:
        return getter().get("state")
    except Exception as exc:  # pragma: no cover - never break coverage on a status read
        logger.warning("[ivy_coverage] model status could not be read: %s", exc)
        return None


def _outside_clause(count: int, group: str | None) -> str:
    """The window's clause for *count* files no analysis pass covers."""
    where = f"the active workspace '{group}'" if group else "the active workspace"
    return (
        f"{count} of them lie outside {where}, which no analysis pass covers: the "
        "server analyses such a file when it is opened, or at a start with a "
        "workspace that covers it."
    )


def _failed_clause(failed: dict[str, str], root: str) -> str:
    """The window's clause for the files whose Tier 1 the latest pass failed.

    It names the first three by root-relative path, grouped by cause in the
    causes' own order, and counts the rest.
    """
    named = sorted(
        (os.path.relpath(path, root) if root else path, cause)
        for path, cause in failed.items()
    )
    first = named[:3]
    groups = [
        f"{cause}: " + ", ".join(path for path, of_cause in first if of_cause == cause)
        for cause in DEGRADATION_CAUSES
        if any(of_cause == cause for _, of_cause in first)
    ]
    names = "; ".join(groups)
    if len(named) > 3:
        names += f" and {len(named) - 3} more"
    return (
        f"{len(named)} of them failed their analysis ({names}): the next start "
        "fails the same way unless the file changes."
    )


def _analysed_reading(ctx: Any, read: ScopeRead) -> tuple[dict[str, int], str | None]:
    """How many of a reading's workspace files the semantic model has analysed.

    A Language Server's model fills one analysed file at a time, so until Tier 1
    has run on every workspace file the reading holds, its counts read the
    analysed files only. Such a reply is in the window: it says so in one
    warning, and the outcome reads ``analysed`` to answer INCOMPLETE.

    The warning says what will analyse the missing files. A bulk pass turned
    off replaces it whole. Otherwise it opens with what the server is doing,
    while some file is one a pass still reaches, else with the count alone;
    then a clause for the files outside the active workspace, which no pass
    covers, and one for the files whose Tier 1 the latest pass failed, which
    the next start fails the same way.

    Args:
        ctx: A tool context with ``read_analysis_record``.
        read: The scope reading the reply answers for.

    Returns:
        ``(analysed, advice)``. *analysed* is ``{"files", "of"}``: how many of
        the reading's workspace files are analysed, and how many it holds.
        *advice* is the warning a reply in the window carries, or None when
        every file is analysed.
    """
    record = ctx.read_analysis_record(read.workspace_files, 1)
    of = int(record["of"])
    analysed = {"files": of - len(record["unanalysed"]), "of": of}
    done = analysed["files"]
    if done >= of:
        return analysed, None
    if record.get("pass_off"):
        return analysed, (
            "This server's analysis pass is turned off (IVY_LSP_BULK_ANALYSIS=0): "
            f"{done} of {of} files in this scope are analysed, and the counts read "
            "those only. The server analyses a file when it is opened."
        )
    outside = record.get("outside", [])
    failed = record.get("failed", {})
    clauses = []
    if outside:
        clauses.append(_outside_clause(len(outside), record.get("workspace")))
    if failed:
        clauses.append(_failed_clause(failed, ctx.root))
    if of - done == len(outside) + len(failed):
        lead = (
            f"{of - done} of {of} files in this scope are not analysed, and the "
            "counts read the analysed files only."
        )
        return analysed, " ".join([lead, *clauses])
    return analysed, " ".join([_phase_advice(record, done, of), *clauses])


def _phase_advice(record: dict, done: int, of: int) -> str:
    """The window's advice by what the server is doing, for files a pass reaches."""
    phase = record["phase"]
    if phase == "indexing":
        advice = (
            "This server is still indexing the workspace, and its analysis "
            f"pass follows: {done} of {of} files in this scope are analysed, "
            "and the counts read those only. Retry once the analysis ends."
        )
    elif phase == "analysing":
        bulk_pass = record["bulk_pass"]
        advice = (
            "This server is still analysing its files "
            f"({bulk_pass['completed']} of {bulk_pass['total']} done): {done} of "
            f"{of} files in this scope are analysed, and the counts read those "
            "only. Retry once the analysis ends."
        )
    else:
        advice = (
            f"{of - done} of {of} files in this scope are not analysed, and the "
            "counts read the analysed files only. The server analyses a file "
            "when it is opened, or at its next start."
        )
    return advice


_CoverageMode = Literal["matrix", "stats", "gaps", "diff"]


def register_traceability_tools(mcp: Any, ctx: Any) -> None:
    """Register traceability-related MCP tools."""
    # Coverage baselines: the last stats run's sets per scope, keyed by
    # _baseline_key; a run over some of the scope's files only stores none.
    _coverage_baselines: dict[str, _CoverageBaseline] = {}
    # How many baselines have been stored, under any key: a kept coverage
    # answer is dated by it, since a diff reads the baseline and no file or
    # build dates it. One store-wide count: a call's key needs its resolved
    # protocol, which its arguments alone do not give.
    _baselines_stored = [0]
    _baselines_lock = threading.Lock()

    def _baseline_count() -> int:
        """Return how many baselines have been stored so far."""
        with _baselines_lock:
            return _baselines_stored[0]

    def _readback_versions() -> dict[str, Any]:
        """The version of each protocol's stored read-backs, None for one with none.

        A protocol without a stored index is left out. They are found by the
        workspace's layout, so that the stamp of the call which loads the stored
        indexes is the same before and after. A loaded copy says itself where its
        read-backs lie, which can be below another folder than this root.
        """
        dirs = {
            protocol: stored_index_dir(ctx.root, protocol)
            for protocol in map(os.path.basename, protocol_directories(ctx.root))
        }
        loaded = getattr(
            getattr(ctx, "workspace_context", None), "protocol_indexes", {}
        )
        dirs |= {
            protocol: index.index_dir
            for protocol, index in loaded.items()
            if index is not None
        }
        return {
            protocol: readbacks_version(index_dir)
            for protocol, index_dir in dirs.items()
            if index_dir is not None
        }

    def _note_answer(read_with: dict[str, Any] | None = None) -> None:
        """Date the reply, once its body has run.

        Args:
            read_with: The versions from just before the body looked for the
                read-backs. What is stored after that voids the reply, a first
                index too: the reply can say that there is none. The model is
                built by then, which itself can give a protocol its first index.
                None for a reply that looked for no read-back.
        """
        versions = _readback_versions() if read_with is None else read_with
        recovery.note_stamp((_baseline_count(), versions))

    def _store_baseline(
        effective_protocol: str | None,
        relative_path: str | None,
        result: dict[str, Any],
        *,
        empty_scope: bool,
    ) -> None:
        """Keep a stats result's sets as its scope's coverage baseline.

        Copied from the uncut result: the reply's compact strip and max_items
        cap come later and work on the reply alone.
        """
        tiers = result["extraction_tiers"]
        _coverage_baselines[_baseline_key(effective_protocol, relative_path)] = (
            _CoverageBaseline(
                covered_ids=frozenset(result["_covered_ids"]),
                uncovered_ids=frozenset(result["uncovered_ids"]),
                coverage_percent=result["coverage_percent"],
                extraction_tiers=None if tiers is None else tuple(tiers),
                scope_reading=dict(result["scope_reading"]),
                empty_scope=empty_scope,
            )
        )
        with _baselines_lock:
            _baselines_stored[0] += 1

    # ------------------------------------------------------------------
    # Private helpers (former standalone tool bodies)
    # ------------------------------------------------------------------

    async def _ivy_traceability_matrix(
        relative_path: str | None = None,
        protocol: str | None = None,
    ) -> dict:
        """RFC requirement-to-annotation traceability matrix."""
        model, err = await get_model_or_error(ctx, "ivy_coverage")
        if err:
            return err
        model_state = _model_state(ctx)

        extraction_tiers = _extraction_tiers(await get_req_graph_within_build_wait(ctx))

        from ivy_lsp.core.semantic.nodes import RfcAnnotation
        from ivy_lsp.core.semantic.rfc_annotations import (
            credit_tags,
            no_requirement_tags_warning,
        )

        effective_protocol = resolve_effective_protocol(ctx, protocol, relative_path)

        listed = _read_requirements(ctx, effective_protocol)
        requirements = listed.requirements
        no_requirement = listed.no_requirement

        read = await read_scope(
            relative_path, ctx=ctx, tool="ivy_coverage", protocol=effective_protocol
        )
        if isinstance(read, dict):
            return read  # error_response, or the no_test_scope refusal
        scope_reading = read.reading
        # The record before the annotations: Tier 1 adds a file's tags to the
        # model before it records the file, so a file the record names analysed
        # already has its tags in a snapshot taken after. The other order could
        # call a reading complete that misses the last file's tags.
        analysed, analysis_advice = _analysed_reading(ctx, read)
        annotations = read.keep(model.get_nodes_by_type(RfcAnnotation))

        # When none of the manifests lists a requirement, matrix
        # answers what stats answers for the same call: no obligations for the
        # whole model, the protocol's folder or a tagged scope, an empty scope
        # for an analysed path scope with no RFC tag, and the filling window's
        # answer otherwise.
        no_obligations = no_requirement is not None and (
            read.is_whole_model or read.is_protocol or bool(annotations)
        )

        req_ids = {r.id for r in requirements}
        # One walk credits the tags, as stats and the model information walk
        # them. A site's "exact" flag distinguishes a precise tag match from a
        # coarse/prefix match: coarse matches are kept VISIBLE here (as a
        # flagged weak link) rather than dropped, so a reader can still see the
        # annotation work exists even though it doesn't count toward "covered"
        # below -- vanishing them entirely would hide real (if imprecise)
        # annotation effort from the matrix. On a protocol with no requirement
        # every tag names none: one warning counts them all, in place of a
        # warning each.
        credit = credit_tags(
            annotations, req_ids, protocol_lists_none=no_requirement is not None
        )
        exact_covered_ids = set(credit.exact_ids)
        warnings = listed.warnings(no_obligations)
        # Every tag site that credits nothing, one entry each, as stats keeps
        # them: coarse_matches counts them, and their warnings wait for the
        # credit to be settled.
        non_exact_tags = credit.non_exact_tags
        unlisted_tags = credit.unlisted_tags

        # A requirement whose only exact assertions are trivial is not
        # covered. The assertion records stay visible, like coarse matches:
        # the annotation work exists, it just does not discharge anything.
        trivial_sites, vacuous_ids = _trivial_assertion_witness(annotations, req_ids)
        covered_raw = len(exact_covered_ids)
        exact_covered_ids -= set(vacuous_ids)
        # After the demotion, so a warning never calls credited a requirement
        # this reply counts as uncovered.
        tag_entries = _tag_warning_entries(
            non_exact_tags, req_ids, exact_covered_ids, ctx.root
        )
        if unlisted_tags and no_requirement is not None and no_requirement.whole:
            warnings.append(
                no_requirement_tags_warning(
                    unlisted_tags, listed.protocol or "the workspace"
                )
            )

        # Requirements loaded and no RFC tag read: say what was read, with no
        # advice. The scope may hold no RFC tag, or the model may still be filling.
        if requirements and not annotations:
            warnings.append(
                "The semantic model holds no RFC tag for this scope, so no "
                "requirement is credited."
            )

        # Any reply in the window carries its advice, a no-obligations one too:
        # its zero stands, and the advice says which files are not yet read.
        if analysis_advice is not None:
            warnings.append(analysis_advice)

        links = linked_protocol_folders(ctx.root)
        matrix = [
            matrix_row(
                req,
                [
                    {
                        "file": root_relative(ctx.root, ann.file, links),
                        "line": one_based_line(ann.line),
                        "exact": exact,
                    }
                    for ann, exact in credit.sites.get(req.id, [])
                ],
                req.id in exact_covered_ids,
            )
            for req in requirements
        ]

        result: dict[str, Any] = {
            "total_requirements": len(requirements),
            "covered": sum(1 for m in matrix if m["covered"]),
            "covered_raw": covered_raw,
            "uncovered": sum(1 for m in matrix if not m["covered"]),
            "matrix": matrix,
            "scope_reading": scope_reading,
            "analysed": analysed,
            "extraction_tiers": extraction_tiers,
            "trivial_assertions": trivial_sites,
            "vacuous_requirements": vacuous_ids,
            "index_freshness": _index_freshness(ctx, effective_protocol),
            "model_state": model_state,
            "coarse_matches": len(non_exact_tags) + len(unlisted_tags),
        }
        if tag_entries:
            result["tag_warnings"] = tag_entries
        if warnings:
            result["warnings"] = warnings
        outcome_input = {**result, "total": len(requirements)}
        if no_obligations:
            outcome_input["no_requirement_detail"] = _no_requirement_detail(listed)
        elif no_requirement is not None and analysis_advice is None:
            outcome_input["empty_scope"] = True
        result["outcome"] = _coverage_outcome(outcome_input, listed.untold)
        return result

    async def _ivy_requirement_coverage(
        relative_path: str | None = None,
        protocol: str | None = None,
        *,
        store_baseline: bool = False,
        read: ScopeRead | None = None,
    ) -> tuple[dict, str | None, _RequirementsRead | None]:
        """RFC requirement coverage statistics by level and layer.

        Args:
            relative_path: Optional scope (directory, test entry point or file).
            protocol: Protocol whose manifests to count against; inferred from
                ``relative_path`` when omitted. With no ``relative_path``, its
                folder is the scope read.
            store_baseline: Keep this result's sets as the scope's coverage
                baseline, an empty scope's result included, unless some of
                the scope's files are not analysed yet, or a manifest or a
                folder of manifests could not be read for a scope that is not
                empty: such a reading never replaces the scope's baseline. Only
                the ``stats`` mode passes it, so ``gaps`` and ``diff`` compute
                coverage without moving the baseline.
            read: ``relative_path`` as the caller already read it, so the
                annotations kept and the ``scope_reading`` named are that
                reading's, and the path is not read again. Only the ``gaps``
                mode passes it, to count over the files its lists keep.

        Returns:
            ``(result, advice, listed)``: the coverage result, an empty-scope
            result, or an error response; the warning the result carries when
            some of the scope's files are not analysed yet (see
            :func:`_analysed_reading`), else None; and the requirements it
            read, None beside an error response. ``gaps`` and ``diff`` carry
            the warning alone, and say themselves what could not be read.
        """
        model, err = await get_model_or_error(ctx, "ivy_coverage")
        if err:
            return err, None, None
        model_state = _model_state(ctx)

        extraction_tiers = _extraction_tiers(await get_req_graph_within_build_wait(ctx))

        from ivy_lsp.core.semantic.nodes import RfcAnnotation
        from ivy_lsp.core.semantic.rfc_annotations import (
            credit_tags,
            no_requirement_tags_warning,
        )

        effective_protocol = resolve_effective_protocol(ctx, protocol, relative_path)

        listed = _read_requirements(ctx, effective_protocol)
        requirements = listed.requirements
        # A protocol, or a workspace, none of whose manifests lists a requirement
        # has none to cover: the zero is read from the manifests at the call, so no
        # file still to analyse and no stale index can add one.
        no_requirement = listed.no_requirement

        if read is None:
            read_or_error = await read_scope(
                relative_path,
                ctx=ctx,
                tool="ivy_coverage",
                protocol=effective_protocol,
            )
            if isinstance(read_or_error, dict):
                # An error_response, or the no_test_scope refusal: either way it
                # comes before the empty-scope branch, so a placed test with no
                # test scope is never reported as a vacuous one-file scope.
                return read_or_error, None, None
            read = read_or_error
        scope_reading = read.reading
        # The record before the annotations, as in the matrix mode: Tier 1 adds
        # a file's tags to the model before it records the file, so the other
        # order could call a reading complete that misses the last file's tags.
        analysed, analysis_advice = _analysed_reading(ctx, read)
        annotations = read.keep(model.get_nodes_by_type(RfcAnnotation))

        # No obligations is the reading of the whole model, of a protocol's
        # folder, or of a scope whose files carry RFC tags. It comes ahead of
        # the empty scope, so a protocol with no requirement answers it whatever
        # its folder holds; a path scope with no tag among its analysed files
        # may yet be empty, so it keeps the empty scope or the window's answer.
        no_obligations = no_requirement is not None and (
            read.is_whole_model or read.is_protocol or bool(annotations)
        )

        # FX2 fix: when a scope -- a path, or a protocol's folder -- yields no
        # annotations, return zero coverage instead of counting global
        # requirements. A scope whose files are not all analysed is not known
        # to be empty: its counts are read over the analysed files below.
        if (
            not read.is_whole_model
            and not annotations
            and analysis_advice is None
            and not no_obligations
        ):
            empty: dict[str, Any] = {
                "total": 0,
                "covered": 0,
                "uncovered": 0,
                "coverage_percent": 0,
                "by_level": {},
                "by_layer": {},
                "uncovered_ids": [],
                "_covered_ids": [],
                # An empty scope credits nothing, so there is nothing to
                # confirm. The keys still ship: a caller must not have to tell
                # "no renderings" from "this result omits the figure".
                **ReadbackReading({}, {}).counts(set()),
                "counting_method": "manifest_annotations",
                "scope_reading": scope_reading,
                "analysed": analysed,
                "extraction_tiers": extraction_tiers,
                "empty_scope": True,
                "index_freshness": _index_freshness(ctx, effective_protocol),
                "model_state": model_state,
            }
            # The zero stands whatever a manifest lists, so it is a baseline.
            if not_read := listed.warnings(no_obligations):
                empty["warnings"] = not_read
            empty["outcome"] = _outcome.compute_coverage_outcome(empty)
            if store_baseline:
                # The last stats run is this one, so it replaces any older
                # baseline of the scope, with the sets its reply shows.
                _store_baseline(
                    effective_protocol, relative_path, empty, empty_scope=True
                )
            return empty, None, listed

        req_ids = {r.id for r in requirements}
        coverage_warnings = listed.warnings(no_obligations)
        # The matrix's walk, shared: resolution is `exact_manifest_id`, the
        # same function `credit_exact_ids` calls, and demotion arrives below
        # as the kernel's `vacuous_ids`. Every tag site that credits nothing is
        # one entry: coarse_matches counts them, and their warnings wait for
        # the credit to be settled. On a protocol with no requirement every tag
        # names none: one warning counts them all, in place of a warning each.
        credit = credit_tags(
            annotations, req_ids, protocol_lists_none=no_requirement is not None
        )
        covered_tags = set(credit.exact_ids)
        non_exact_tags = credit.non_exact_tags
        unlisted_tags = credit.unlisted_tags
        coarse_matches = len(non_exact_tags) + len(unlisted_tags)

        # A requirement whose only exact assertions are trivial is not
        # covered. Demote before by_level/by_layer so every derived number
        # in this result -- and the gaps and diff modes that read them --
        # agrees with the headline count, and before the tag warnings, so a
        # warning never calls credited a requirement this result counts as
        # uncovered.
        trivial_sites, vacuous_ids = _trivial_assertion_witness(annotations, req_ids)
        covered_raw = len(covered_tags)
        covered_tags -= set(vacuous_ids)
        tag_entries = _tag_warning_entries(
            non_exact_tags, req_ids, covered_tags, ctx.root
        )
        if unlisted_tags and no_requirement is not None and no_requirement.whole:
            coverage_warnings.append(
                no_requirement_tags_warning(
                    unlisted_tags, listed.protocol or "the workspace"
                )
            )

        # Requirements loaded and no RFC tag read: say what was read, with no
        # advice. The scope may hold no RFC tag, or the model may still be filling.
        if requirements and not annotations:
            coverage_warnings.append(
                "The semantic model holds no RFC tag for this scope, so no "
                "requirement is credited."
            )

        by_level: dict[str, dict] = {}
        by_layer: dict[str, dict] = {}
        for req in requirements:
            level = req.level or "UNKNOWN"
            layer = getattr(req, "layer", None) or "unspecified"

            if level not in by_level:
                by_level[level] = {"total": 0, "covered": 0}
            by_level[level]["total"] += 1
            if req.id in covered_tags:
                by_level[level]["covered"] += 1

            if layer not in by_layer:
                by_layer[layer] = {"total": 0, "covered": 0}
            by_layer[layer]["total"] += 1
            if req.id in covered_tags:
                by_layer[layer]["covered"] += 1

        total = len(requirements)
        covered = sum(1 for r in requirements if r.id in covered_tags)

        # P1: Include top uncovered requirement IDs for AI consumption
        uncovered_ids = [r.id for r in requirements if r.id not in covered_tags]

        # P2: Add coverage_percent and uncovered count per by_level/by_layer
        for group in (by_level, by_layer):
            for entry in group.values():
                entry["uncovered"] = entry["total"] - entry["covered"]
                entry["coverage_percent"] = (
                    round(100 * entry["covered"] / entry["total"], 1)
                    if entry["total"]
                    else 0
                )

        covered_ids = sorted(r.id for r in requirements if r.id in covered_tags)

        # What the user said of the read-backs sits beside the tag figures and
        # never replaces them: `covered` and `coverage_percent` above stay
        # exactly as the tag rules computed them, also for a disputed
        # requirement. With no requirement to
        # cover nothing is credited, so nothing can be confirmed and no read-back
        # index is looked up, as for an empty scope.
        readbacks = ReadbackReading({}, {})
        read_with = None
        if no_requirement is None:
            read_with = await asyncio.to_thread(_readback_versions)
            readbacks, not_consulted = await asyncio.to_thread(
                _read_current_readbacks, ctx, effective_protocol
            )
            coverage_warnings += not_consulted
        # As in the matrix mode: a no-obligations reply in the window carries
        # the advice too.
        if analysis_advice is not None:
            coverage_warnings.append(analysis_advice)

        result: dict[str, Any] = {
            "total": total,
            "covered": covered,
            "uncovered": total - covered,
            "coverage_percent": round(100 * covered / total, 1) if total else 0,
            "by_level": by_level,
            "by_layer": by_layer,
            # Every uncovered id, once: the compact reply cuts it at max_items
            # and names its total; compact=False shows it whole.
            "uncovered_ids": uncovered_ids,
            "_covered_ids": covered_ids,
            "_read_with": read_with,
            **readbacks.counts(set(covered_ids)),
            "counting_method": "manifest_annotations",
            "scope_reading": scope_reading,
            "analysed": analysed,
            "extraction_tiers": extraction_tiers,
            "covered_raw": covered_raw,
            "trivial_assertions": trivial_sites,
            "vacuous_requirements": vacuous_ids,
            "index_freshness": _index_freshness(ctx, effective_protocol),
            "model_state": model_state,
            "coarse_matches": coarse_matches,
        }
        if tag_entries:
            result["tag_warnings"] = tag_entries
        if coverage_warnings:
            result["warnings"] = coverage_warnings
        result["outcome"] = _coverage_outcome(
            (
                {
                    **result,
                    "no_requirement_detail": _no_requirement_detail(listed),
                }
                if no_obligations
                else result
            ),
            listed.untold,
        )
        if listed.found.loaded:
            result["manifests"] = [name for name, _ in listed.found.loaded]

        # A reading over only some of the scope's files, or of its manifests, is
        # never a baseline: the scope's last complete reading stays the one a
        # diff compares with.
        # Nor is a zero that no manifest gave a requirement for: diff refuses it
        # before any lookup, and a zero baseline would call every requirement a
        # manifest later brings recovered.
        if (
            store_baseline
            and analysis_advice is None
            and no_requirement is None
            and not listed.missed
        ):
            _store_baseline(
                effective_protocol, relative_path, result, empty_scope=False
            )

        return result, analysis_advice, listed

    async def _ivy_coverage_gaps(
        relative_path: str | None = None,
        protocol: str | None = None,
    ) -> dict:
        """Identify coverage gaps: unguarded state vars, uncovered RFC requirements.

        ``relative_path`` is read once, as ``scope_reading`` names it -- a
        test's test scope, the files beneath a directory, one file, the
        protocol's folder when no path is given, or the whole model -- and
        ``unguardedStateVars`` and ``orphanRequirements`` keep the items whose
        own file was read.

        At a test scope, a state variable is guarded and written only by the
        requirements, properties and write sites inside it; at any other
        reading, the whole graph supplies that evidence. The model's own
        variables come before the instance expansions (``expansion`` marks
        them), so a cut at ``max_items`` loses the expansions first.

        ``uncoveredRfcRequirements``, whose entries carry no file, is
        recomputed the way ``stats`` computes it, from the same reading, so the
        two modes agree.

        The pattern checks (serdes, monitor and shim coverage) are
        ``ivy_patterns(mode="validate")``'s, not this mode's.

        Before the scope parameters were merged this argument was named
        ``test_file`` and ``relative_path`` was accepted by the tool and then
        dropped on the floor for this mode alone.

        Args:
            relative_path: The scope, relative to the workspace root, or None
                for the protocol's folder or the whole model.
            protocol: Protocol whose manifests to count against; inferred from
                ``relative_path`` when omitted.

        Returns:
            The gap lists, their summary, ``scope_reading`` and ``analysed``,
            or an error response: no model to read, a path that fails
            validation, or the ``no_test_scope`` refusal. While some of the
            scope's files are not analysed, the reply also carries ``stats``'
            outcome and its warning.
        """
        model, err = await get_model_or_error(ctx, "ivy_coverage")
        if err:
            return err
        from ivy_lsp.lsp.viz_coverage import handle_coverage_gaps

        effective_protocol = resolve_effective_protocol(ctx, protocol, relative_path)

        # The one read every list below keeps to. A refusal -- a path that
        # fails validation, or a placed test with no test scope -- is this
        # mode's reply whole, never a dict to read empty keys off.
        read = await read_scope(
            relative_path, ctx=ctx, tool="ivy_coverage", protocol=effective_protocol
        )
        if isinstance(read, dict):
            return read

        # The RFC uncovered requirements below come from the same logic as
        # _ivy_requirement_coverage() so stats and gaps agree.
        stats, analysis_advice, listed = await _ivy_requirement_coverage(
            relative_path=relative_path, protocol=effective_protocol, read=read
        )
        if listed is None:
            return stats

        params, err = build_viz_params(
            ctx, protocol=effective_protocol, tool="ivy_coverage"
        )
        if err:
            return err
        server_proxy = await ctx.make_viz_server_proxy()
        result = handle_coverage_gaps(
            server_proxy, params, read=read, basis=orphan_basis_for(ctx, model)
        )
        # The handler also answers the Language Server's own 0-based request.
        for key in ("unguardedStateVars", "orphanRequirements"):
            for entry in result.get(key, []):
                show_entry_line_one_based(entry)
        result["extraction_tiers"] = _extraction_tiers(
            await get_req_graph_within_build_wait(ctx)
        )
        result["scope_reading"] = stats["scope_reading"]

        try:
            uncovered_ids = set(stats.get("uncovered_ids", []))
            # The requirements stats counted.
            req_map: dict[str, Any] = {r.id: r for r in listed.requirements}

            result["uncoveredRfcRequirements"] = [
                {
                    "id": rid,
                    "rfc": getattr(req_map.get(rid), "rfc", ""),
                    "section": getattr(req_map.get(rid), "section", ""),
                    "level": getattr(req_map.get(rid), "level", ""),
                    "text": getattr(req_map.get(rid), "text", ""),
                }
                for rid in sorted(uncovered_ids)
                if rid in req_map
            ]
            # M9 fix: align summary counts with stats overlay. An empty scope
            # counts no requirement, while the manifests may list some.
            stats_total = stats.get("total", 0)
            result["summary"]["totalRfcReqs"] = stats_total or len(req_map)
            result["summary"]["uncoveredRfcCount"] = len(
                result.get("uncoveredRfcRequirements", [])
            )
        except KeyError:
            pass  # Fall back to visualization handler result

        result["counting_method"] = "requirement_graph_with_stats_overlay"

        # When none of the manifests lists a requirement, the empty RFC lists say
        # why. The other lists are real readings, so the outcome
        # stays this mode's own.
        if listed.untold:
            result.setdefault("warnings", []).extend(listed.untold)
        elif listed.no_requirement is not None:
            result.setdefault("warnings", []).append(_no_requirement_detail(listed))
        if listed.found.entries_not_read:
            result.setdefault("warnings", []).extend(listed.found.entries_not_read)

        # While some of the scope's files are not analysed, the lists read the
        # analysed ones only: the reply says so and answers the filling window's
        # outcome, so no default PASS is stamped on it. It is computed from
        # stats' counts rather than copied, since stats' own outcome may say
        # there is no requirement to cover, which reads none of the lists'.
        result["analysed"] = stats["analysed"]
        if analysis_advice is not None:
            result.setdefault("warnings", []).append(analysis_advice)
            result["outcome"] = _outcome.compute_coverage_outcome(stats)

        # After the handler's protocol filter, which reads the protocol in each path:
        # the reply names files as ivy_search does, under the workspace root.
        links = linked_protocol_folders(ctx.root)
        for key in ("unguardedStateVars", "orphanRequirements"):
            for entry in result.get(key, []):
                if entry.get("file"):
                    entry["file"] = root_relative(ctx.root, entry["file"], links)

        return result

    async def _ivy_coverage_diff(
        relative_path: str | None = None,
        protocol: str | None = None,
    ) -> dict:
        """Compare current coverage against the baseline the last ``stats`` left.

        The path must be resolved to a protocol exactly as ``stats`` resolves
        it, because ``stats`` wrote the baseline under ``_baseline_key`` of that
        protocol. Inferring on one side only would send this lookup to a key
        nothing ever stored, and the tool would report "no baseline cached" for
        a baseline sitting one key away.

        A current reading taken while some of the scope's files are not
        analysed is not compared: the reply carries the current figures, no
        new gap and no recovery, and the current reading's outcome.
        """
        effective_protocol = resolve_effective_protocol(ctx, protocol, relative_path)

        # Computed, not stored: only stats sets the baseline, so successive
        # diffs all compare against the last stats. Pass the same protocol
        # through so "current" is computed under the same effective_protocol
        # used to look up the baseline below.
        current, analysis_advice, listed = await _ivy_requirement_coverage(
            relative_path, protocol=protocol
        )

        # A refusal -- no model yet, a path that fails validation, or a placed
        # test with no test scope -- is this mode's reply whole, ahead of the
        # baseline lookup: there is no current coverage to compare, and "no
        # baseline cached" would hide why.
        if listed is None:
            return current

        # Nor is a current reading compared when a manifest, or a folder of
        # manifests, could not be read: each requirement listed there would read
        # as a new gap. An empty scope counts no requirement whatever is listed, and
        # stats stores its zero, so it is compared.
        if listed.untold and not current.get("empty_scope"):
            said = ["Coverage not compared", *listed.untold]
            if listed.found.not_read:
                said.append(
                    "A stats run of this scope stores no baseline while a "
                    "manifest is not read, so an earlier one stays as it is"
                )
            return _diff_refused("environment_missing", _sentences(*said))

        # No requirement loaded comes ahead of the baseline lookup too: "run
        # stats first" would send the caller to a stats that cannot help. An
        # empty scope is not that case; it is compared like any other reading.
        if not current.get("total") and not current.get("empty_scope"):
            assert listed.no_requirement is not None
            return _diff_refused("no_requirements", listed.no_requirement.detail)

        # A current reading over some of the scope's files only is not
        # compared, ahead of the baseline lookup too: every requirement the
        # unanalysed files credit would read as a new gap.
        if analysis_advice is not None:
            analysed = current["analysed"]
            return {
                "current_coverage_percent": current["coverage_percent"],
                "current_scope_reading": current["scope_reading"],
                "current_extraction_tiers": current["extraction_tiers"],
                "new_gaps": [],
                "recovered": [],
                "analysed": analysed,
                "summary": f"Coverage not compared: {analysed['files']} of "
                f"{analysed['of']} files in this scope are analysed",
                "warnings": [analysis_advice],
                "outcome": current["outcome"],
            }

        # The baseline this diff reads dates a kept answer: a stats run
        # that replaces it before this call finishes, or after, voids it.
        _note_answer()
        baseline = _coverage_baselines.get(
            _baseline_key(effective_protocol, relative_path)
        )
        if baseline is None:
            # Baselines live in the process that ran stats, so "run stats first"
            # is false advice after a stats another server process answered.
            return _diff_refused(
                "no_coverage_baseline",
                "No coverage baseline cached"
                + (f" for scope '{relative_path}'" if relative_path else "")
                + ". A coverage baseline is held by the server process that "
                "answered the statistics run, so a stats run that another server "
                "process answered (another session's Language Server, or one "
                "since restarted) is not seen here. "
                "Run ivy_coverage(mode='stats') first.",
            )

        current_covered = set(current["_covered_ids"])
        current_uncovered = set(current["uncovered_ids"])

        new_gaps = sorted(baseline.covered_ids - current_covered)
        recovered = sorted(current_covered - baseline.covered_ids)
        unchanged_covered = len(baseline.covered_ids & current_covered)
        unchanged_uncovered = len(baseline.uncovered_ids & current_uncovered)

        baseline_pct = baseline.coverage_percent
        current_pct = current["coverage_percent"]
        # Two empty readings both count an int 0; the summary prints every
        # delta with one decimal.
        delta = round(float(current_pct - baseline_pct), 1)

        if delta > 0:
            direction = "improved"
        elif delta < 0:
            direction = "regressed"
        else:
            direction = "unchanged"

        parts = []
        if recovered:
            parts.append(f"{len(recovered)} recovered")
        if new_gaps:
            parts.append(f"{len(new_gaps)} new gaps")
        if not parts:
            parts.append("no changes")
        summary = f"Coverage {direction} by {abs(delta)}% ({', '.join(parts)})"

        # Each side's scope reading under its own key, as the tiers below; a
        # baseline read another way (a harness whose test scope the graph has
        # since dropped) compares two different sets of files.
        baseline_reading = baseline.scope_reading
        current_reading = current["scope_reading"]
        warnings = listed.warnings(no_obligations=False)
        if baseline_reading != current_reading:
            warnings.append(
                f"The baseline's scope reading ({_reading_words(baseline_reading)}) "
                f"differs from this run's ({_reading_words(current_reading)}): the "
                "delta compares two different sets of files."
            )
        # An empty side counts no requirement, covered or uncovered, so its
        # scope reading's file count alone does not show it: each says so.
        if baseline.empty_scope:
            warnings.append(
                "The baseline's scope held no RFC annotations: it counted no "
                "requirement."
            )
        if current.get("empty_scope"):
            warnings.append(
                "This run's scope holds no RFC annotations: every requirement the "
                "baseline covered is a new gap."
            )

        diff: dict[str, Any] = {
            "baseline_coverage_percent": baseline_pct,
            "current_coverage_percent": current_pct,
            "delta_percent": delta,
            "delta_direction": direction,
            "new_gaps": new_gaps,
            "recovered": recovered,
            "unchanged_covered": unchanged_covered,
            "unchanged_uncovered": unchanged_uncovered,
            "summary": summary,
            # Two baselines are compared here -- report each side's tier(s)
            # under its own key rather than inventing a single merged value
            # that would hide a tier change on only one side.
            "baseline_extraction_tiers": (
                None
                if baseline.extraction_tiers is None
                else list(baseline.extraction_tiers)
            ),
            "current_extraction_tiers": current["extraction_tiers"],
            "baseline_scope_reading": dict(baseline_reading),
            "current_scope_reading": current_reading,
            "analysed": current["analysed"],
        }
        if warnings:
            diff["warnings"] = warnings
        return diff

    # ------------------------------------------------------------------
    # Public MCP tools
    # ------------------------------------------------------------------

    @mcp.tool()
    @safe_tool(ctx=ctx)
    async def ivy_coverage(
        mode: Annotated[
            _CoverageMode,
            Field(
                description="Which analysis to run; the description lists the "
                "four modes. A matrix over any reading but whole_model has a row "
                "per requirement with an assertion in scope and names the rest "
                "in unasserted_ids, counted by unasserted_total."
            ),
        ] = "stats",
        relative_path: Annotated[
            str | None,
            Field(
                description="Optional scope for the analysis, read one of "
                "three ways: a directory covers the files beneath it; a file "
                "the requirement graph holds a test scope for (a test entry "
                "point or a verification harness) covers its test scope, "
                "NCT-aligned; any other file covers itself. A path placed and "
                "named as a test that holds no test scope is refused (ERROR "
                "no_test_scope). A path that names no file is refused (ERROR "
                "file_not_found), and a file that is no workspace file (ERROR "
                "no_files_matched). Every reply names its reading in "
                "scope_reading. Used by every mode."
            ),
        ] = None,
        protocol: Annotated[
            str | None,
            Field(
                description="Protocol whose requirement manifests matrix, "
                "gaps, stats and diff count against; with no relative_path "
                "only its folder's tags are read (scope_reading "
                '"protocol"). "diff" must match the protocol passed to the '
                '"stats" call that set the baseline it compares against. '
                "Inferred from relative_path when omitted, but a protocol "
                "inferred from relative_path names no preserved_output home."
            ),
        ] = None,
        compact: Annotated[
            bool,
            Field(
                description="When True (default), strip the internal field "
                "_covered_ids from stats results; when False, stats lists "
                "every uncovered id under Uncovered (all N)."
            ),
        ] = True,
        max_items: Annotated[
            int,
            Field(
                description="Maximum number of list items to return (default "
                "50); 0 disables every cut. matrix: cuts the matrix rows and "
                "unasserted_ids (unasserted_total gives its full count), and "
                "each row's assertions to 4, exact first, then by file and line "
                "(assertions_total gives the full count). gaps: cuts "
                "uncoveredRfcRequirements, unguardedStateVars and "
                "orphanRequirements. diff: cuts new_gaps and recovered. stats: "
                "cuts uncovered_ids only when compact is True (uncovered_ids_total "
                "gives the full count)."
            ),
        ] = 50,
    ) -> dict:
        """Analyzes RFC requirement coverage across Ivy protocol models.

        Modes:
        - matrix: requirement-to-annotation traceability map -> {total_requirements, \
covered, uncovered, matrix, scope_reading, analysed}
        - stats: coverage by priority (MUST/SHOULD/MAY) and layer -> {total, covered, \
uncovered, coverage_percent, by_level, by_layer, uncovered_ids, scope_reading, analysed}
        - gaps: unguarded state vars, uncovered requirements, orphan annotations -> \
{unguardedStateVars, uncoveredRfcRequirements, orphanRequirements, scope_reading, \
analysed}
        - diff: delta against last stats baseline -> {delta_percent, delta_direction, \
new_gaps, recovered, baseline_scope_reading, current_scope_reading, analysed}

        analysed.files < analysed.of (a Language Server still analysing) answers \
INCOMPLETE still_computing over the analysed files only. ivy_index rewrites a \
protocol's stored index; it never reloads a Language Server's model. Requirements come \
from the protocol directory's saved manifests (ivy_manifest mode=info).

        IMPORTANT: point relative_path at a test entry point for NCT-aligned results \
-- a test is read as its test scope, the scope the methodology is defined over. A \
placed test with no test scope is refused, ERROR no_test_scope. scope_reading {path, \
read_as, files} names the reading: read_as test_scope, directory, file, protocol (no \
path, a protocol's folder), or whole_model (neither); diff warns when its two readings \
differ.

        Every result also carries preserved_output: the uncut result, before max_items \
and compact, kept never rotated in the named protocol's preserved-output store \
({digest, size, sub_kind, protocol}), or why none was kept.

        In a Language Server, a result also names the files that server counts from \
text the disk does not hold -- unsaved_documents [{path, version}] and changed_on_disk \
[{path}], each with a warning -- with counts and outcome unchanged.
        """
        logger.debug(
            "[ivy_coverage] workspace=%s, args=%r",
            ctx.root,
            {
                "mode": mode,
                "relative_path": relative_path,
                "protocol": protocol,
            },
        )
        _tc = ToolTraceContext(
            "ivy_coverage",
            {
                "mode": mode,
                "relative_path": relative_path,
                "protocol": protocol,
            },
        )
        if mode not in get_args(_CoverageMode):
            return _tc.finish(
                invalid_argument(
                    "ivy_coverage",
                    f"Unknown mode '{mode}'. "
                    f"Valid modes: {sorted(get_args(_CoverageMode))}",
                )
            )
        # An explicit protocol is joined and walked by find_manifests in every
        # mode, and one with no folder would have it search every protocol's.
        refusal: dict | None = None
        if protocol:
            folder, refusal = existing_protocol_dir_or_error(
                ctx.root, protocol, "ivy_coverage"
            )
            if folder is not None:
                protocol = os.path.basename(folder)
        if refusal is None and relative_path:
            path, refusal = placed_scope_or_error(ctx, relative_path, "ivy_coverage")
            if path is not None and os.path.isdir(path):
                listed = listed_folder(ctx.root, path)
                if listed != path:
                    relative_path = os.path.relpath(listed, os.path.realpath(ctx.root))
        if refusal is not None:
            return _tc.finish(refusal)

        # Read on both sides of the graph: a Re-index that starts after it opens
        # a window of its own, and a run still going before it may end early after.
        # A Re-index that starts and reads every file in between leaves the note
        # standing though it is out of date: a note too many is the safer error.
        ended_before = deep_index_ended_early(ctx)

        def _note_deep_index_ended_early(result_dict: Any) -> None:
            """Mark a reply that read a test scope if the latest deep index ended early.

            The test scopes are built again once the deep index has read every
            test entry point and harness; a run that ended first left them as
            the files it did read made them.
            """
            if not isinstance(result_dict, dict):
                return
            reading = result_dict.get("scope_reading") or result_dict.get(
                "current_scope_reading"
            )
            if not isinstance(reading, dict) or reading.get("read_as") != "test_scope":
                return
            ended_early = ended_before or deep_index_ended_early(ctx)
            if ended_early is not None:
                result_dict["deep_index_ended_early"] = ended_early

        def _preserve_uncut(result_dict: Any) -> None:
            """Preserve a mode's result before its cuts, as indented sorted-key JSON.

            Only the protocol the call named gives a home, never one inferred
            from ``relative_path``. Sorted keys make equal results equal bytes
            (:func:`whole_result.document`). With no home, each cut list is
            remembered uncut instead, and the reply's whole result goes to the
            Session folder.
            """
            if isinstance(result_dict, dict):
                # Shaped first, so the kept whole states each fact once as the
                # reply does; a list the size backstop cut is put
                # back from its remembered copy.
                facts_once.shape("ivy_coverage", result_dict)
                content = whole_result.document(whole_result.whole_of(result_dict))
                preserved.keep_tool_output(result_dict, ctx, protocol, content)

        def _cut(result_dict: dict, key: str, total_key: str, trunc_key: str) -> None:
            """Cut *key*'s list to ``max_items``; name its total, remember it uncut."""
            items = result_dict.get(key, [])
            if max_items > 0 and len(items) > max_items:
                whole_result.remember_uncut(result_dict, key, items)
                result_dict[key] = items[:max_items]
                result_dict[trunc_key] = True
                # A list the size backstop already cut has its whole length
                # under this key; the length here is the cut one's.
                result_dict.setdefault(total_key, len(items))

        if mode == "matrix":
            result_dict = await _ivy_traceability_matrix(relative_path, protocol)
            # Dated by the baseline count too, as every coverage answer is:
            # the registration below judges the whole tool so.
            _note_answer()
            inject_counted_text(result_dict, ctx.counted_text_report())
            _note_deep_index_ended_early(result_dict)
            _preserve_uncut(result_dict)
            # After the keep, which holds the matrix as computed; the split
            # remembers every row too, for a whole kept in the Session folder.
            _split_rows_by_scope(result_dict)
            if max_items > 0:
                matrix = result_dict.get("matrix", [])
                _cut(result_dict, "matrix", "matrix_total", "matrix_truncated")
                # unasserted_total, always present, is the one count.
                _cut(
                    result_dict,
                    "unasserted_ids",
                    "unasserted_total",
                    "unasserted_ids_truncated",
                )
                # Each row keeps its first sites; a new row dict, so the
                # remembered matrix keeps every site.
                shown = [
                    {**row, "assertions": row["assertions"][:_SITES_PER_MATRIX_ROW]}
                    for row in result_dict.get("matrix", [])
                ]
                if any(
                    len(row["assertions"]) > _SITES_PER_MATRIX_ROW for row in matrix
                ):
                    whole_result.remember_uncut(result_dict, "matrix", matrix)
                result_dict["matrix"] = shown
            return _tc.finish(result_dict)
        elif mode == "gaps":
            result_dict = await _ivy_coverage_gaps(relative_path, protocol)
            _note_answer()
            inject_counted_text(result_dict, ctx.counted_text_report())
            _note_deep_index_ended_early(result_dict)
            _preserve_uncut(result_dict)
            for key, trunc_key, total_key in (
                (
                    "uncoveredRfcRequirements",
                    "uncovered_requirements_truncated",
                    "uncovered_requirements_total",
                ),
                (
                    "unguardedStateVars",
                    "unguarded_vars_truncated",
                    "unguarded_vars_total",
                ),
                (
                    "orphanRequirements",
                    "orphan_requirements_truncated",
                    "orphan_requirements_total",
                ),
            ):
                _cut(result_dict, key, total_key, trunc_key)
            return _tc.finish(result_dict)
        elif mode == "diff":
            result_dict = await _ivy_coverage_diff(relative_path, protocol)
            inject_counted_text(result_dict, ctx.counted_text_report())
            _note_deep_index_ended_early(result_dict)
            _preserve_uncut(result_dict)
            for key in ("new_gaps", "recovered"):
                _cut(result_dict, key, f"{key}_total", f"{key}_truncated")
            return _tc.finish(result_dict)
        else:  # default: stats
            result_dict, _advice, _listed = await _ivy_requirement_coverage(
                relative_path, protocol=protocol, store_baseline=True
            )
            # After its own store: a stats run moves the count itself, and
            # noted after, it still keeps; one that ran beside it voids it.
            _note_answer(result_dict.pop("_read_with", None))
            inject_counted_text(result_dict, ctx.counted_text_report())
            _note_deep_index_ended_early(result_dict)
            _preserve_uncut(result_dict)
            if compact:
                # max_items=0 shows every uncovered id, and any other cut names
                # its total; compact=False shows the list whole.
                result_dict.pop("_covered_ids", None)
                _cut(
                    result_dict,
                    "uncovered_ids",
                    "uncovered_ids_total",
                    "uncovered_ids_truncated",
                )
            return _tc.finish(result_dict)

    # A kept coverage answer is dated by the workspace, as every covered
    # tool's is, and by what its body noted: a diff answered against a baseline a
    # later stats replaced is never handed back, nor are figures read before a
    # read-back or an answer to one was stored.
    recovery.register(
        getattr(ivy_coverage, "__wrapped__", ivy_coverage),
        is_fresh=lambda noted: noted == (_baseline_count(), _readback_versions()),
        workspace=True,
    )

    # ------------------------------------------------------------------
    # Delegate extraction / manifest tools to traceability_extraction.py
    # ------------------------------------------------------------------
    from ivy_lsp.mcp.tools.traceability_extraction import register_extraction_tools

    register_extraction_tools(mcp, ctx)
