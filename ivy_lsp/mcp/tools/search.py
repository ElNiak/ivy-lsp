"""ivy_search: lexical search over the model corpus.

Deliberately lexical. The system this imitates matches a case-insensitive
substring against the title, the name and the natural-language description;
no embedding or vector retrieval appears anywhere in its design. The field
comes first; ranking is a later refinement, and its own authors list scaling
search over a growing corpus as an open problem.

Two honesty notes about that provenance, so nobody downstream overstates it:

* No ablation in the source work isolates the description field from the rest
  of the system. It shows that reuse is *achievable* with a mandatory
  description, not that the description is provably the load-bearing
  component. A search tool built on that evidence is a reasonable bet, not a
  demonstrated mechanism.
* Ivy has no library in which reuse dominates cost the way it does in the
  source domain. This is therefore *within-corpus* search -- finding what a
  workspace already models -- and not library retrieval. Nothing here helps a
  caller import someone else's predicate, because there is nowhere to import
  one from.

The description is the RFC sentence a predicate's bracket tag points at,
reached through the ``COVERS`` edges ``RequirementGraph.wire_coverage_edges``
already builds. Those edges deliberately use prefix/section-expansion
semantics: a bare ``[4]`` browses toward every ``rfc9000:4.*`` entry. That is
a navigational hint, never a coverage claim -- ``ivy_coverage`` computes
crediting independently and by exact match, and a ``req_ids`` list in a search
result must never be read as coverage.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List

from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.tools import error_response, safe_tool
from ivy_lsp.mcp.tools._helpers import _typed, infer_protocol_from_path

logger = logging.getLogger(__name__)

_FIELDS = ("description", "formula_text", "id")


def lexical_search(records: List[Dict[str, Any]], q: str) -> List[Dict[str, Any]]:
    """Records whose searchable fields contain *q*, case-insensitively.

    The match is a plain substring test. There is no tokenisation, stemming,
    edit-distance fallback or relevance ordering: a near-miss is a miss, and
    results come back in corpus order rather than ranked. Anything cleverer
    would be a different tool with a different evidence base behind it.

    A query that is only punctuation is honoured literally rather than
    rejected -- ``>=`` is a legitimate thing to look for in a corpus of
    predicates. Such a query will usually match most of the corpus, which is
    the caller's signal to narrow it, not an error. A query longer than every
    field simply matches nothing; it is never truncated to force a hit.

    Args:
        records: Requirement-node dicts, as built by :func:`build_corpus`.
        q: Query string. Blank returns nothing.

    Returns:
        Matching records in input order.
    """
    needle = q.strip().lower()
    if not needle:
        return []
    return [
        rec
        for rec in records
        if any(needle in str(rec.get(f, "")).lower() for f in _FIELDS)
    ]


def build_corpus(graph: Any, root: str) -> List[Dict[str, Any]]:
    """One searchable record per requirement construct in *graph*.

    Reads the requirement graph the workspace already holds rather than
    loading a second corpus: it carries the predicates (``requirements``), the
    RFC requirement texts (``rfc_requirements``) and the tag-resolved
    ``COVERS`` edges between them, so no tag normalisation is repeated here
    and nothing can drift from what the rest of the tools see.

    Record ``id`` is workspace-relative on purpose. ``id`` is one of the
    searched fields, so an absolute path would let the workspace root itself
    match -- every record in the corpus answering a query for a directory
    name, or for the user's own name.

    Args:
        graph: A built ``RequirementGraph``. Callers must handle ``None``
            themselves; an unavailable graph is not an empty corpus.
        root: Workspace root, used to relativise file paths.

    Returns:
        A list of dicts carrying ``id``, ``kind``, ``formula_text``,
        ``description``, ``req_ids``, ``file``, ``line`` and ``protocol``.
        ``description`` is empty for a predicate carrying no RFC tag; such a
        record stays in the corpus and remains findable by its formula.
    """
    from ivy_lsp.core.analysis.requirement_graph import EdgeType

    records: List[Dict[str, Any]] = []
    for node in graph.requirements.values():
        req_ids = [
            target
            for edge_type, target in graph.get_outgoing_edges(node.id)
            if edge_type is EdgeType.COVERS
        ]
        descriptions = [
            graph.rfc_requirements[r].text
            for r in req_ids
            if r in graph.rfc_requirements
        ]
        try:
            rel = os.path.relpath(node.file, root)
        except ValueError:
            # Different drives on Windows; the absolute path is the only
            # honest answer, and a wrong-looking id beats a fabricated one.
            rel = node.file
        records.append(
            {
                "id": f"{rel}:{node.line}",
                "kind": node.kind,
                "formula_text": node.formula_text,
                "description": " ".join(sorted(descriptions)),
                "req_ids": sorted(req_ids),
                "file": rel,
                "line": node.line,
                # The RELATIVE path: infer_protocol_from_path's fallback tests
                # parts[0] against the known protocol names, and parts[0] of an
                # absolute path is always "" -- so passing node.file would
                # silently support only the protocol-testing/<p>/ layout.
                "protocol": infer_protocol_from_path(rel) or "",
            }
        )
    return records


def register_search_tools(mcp: Any, ctx: Any) -> None:
    """Register the ivy_search MCP tool."""

    @mcp.tool()
    @safe_tool(ctx=ctx)
    async def ivy_search(q: str = "", protocol: str | None = None, limit: int = 25):
        """Find modelled predicates by substring, over RFC text and formulas.

        Searches THIS workspace's Ivy model corpus: every require/ensure/
        assume/assert the requirement graph holds, matched against the RFC
        sentence it is tagged with, its formula, and its file:line id.

        This is a case-insensitive SUBSTRING match, in corpus order. It does
        not rank, stem, tokenise or correct spelling -- "holdtimer" will not
        find "hold timer". Search for a phrase that would literally appear.

        Not to be confused with ivy_rfc(mode="search"), which searches
        published RFC documents on the IETF Datatracker. This one never
        leaves the workspace.

        req_ids come from navigational COVERS edges, which expand coarse tags
        by prefix. They locate related RFC entries; they are NOT a coverage
        claim. Use ivy_coverage for crediting.

        Returns {query, protocol, corpus_size, described_records,
        total_matches, count, truncated, results: [{id, kind, formula_text,
        description, req_ids, file, line, protocol}]}.

        Read count against BOTH counters before concluding anything from a
        zero. corpus_size 0 means the scope matched no predicates. Otherwise
        described_records 0 means nothing in scope carries an RFC description,
        so the description half of the search matched empty strings and a miss
        on RFC wording proves nothing. Only when both counters are non-zero is
        zero hits a real miss.

        A "note" is present whenever either counter is 0, and it distinguishes
        an untagged scope from a workspace whose manifests never loaded. Do
        NOT read described_records 0 as a broken server on its own -- the note
        says which of the two it is.

        Args:
            q: Substring to look for, matched against each record's RFC
                description, formula text and file:line id. Required; a
                blank query is refused rather than answered with zero hits,
                because it searched nothing. It defaults to "" only so that
                omitting it hits that explicit guard rather than a raw
                schema-validation error.
            protocol: Restrict the corpus to one protocol, e.g. "bgp".
                Matched case-insensitively. Omit to search every protocol
                the graph covers.
            limit: Maximum records to return, default 25. Must be at least 1.
                When more matched, "truncated" is true and "total_matches"
                gives the full count.
        """
        if not q.strip():
            return error_response(
                "ivy_search requires a non-blank q. A blank query searched "
                "nothing, and reporting zero results would imply it did."
            )
        if limit < 1:
            return error_response(
                f"limit must be at least 1 (got {limit}); a non-positive "
                "limit returns nothing while the corpus is perfectly readable."
            )

        graph = await ctx.get_req_graph()
        if graph is None:
            # Not an empty corpus. The graph is missing while it builds, while
            # a failed build is on cooldown, or when it failed permanently --
            # and "found nothing" would be indistinguishable from "could not
            # look", the distinction _extraction_tiers returns None to keep.
            #
            # Typed here rather than left to the floor, which stamps an
            # unstamped falsy payload ERROR/internal_error -- a crash-shaped
            # reason for a graph that is merely unbuilt. model_not_ready is the
            # reason the contract defines for this state. The status stays
            # ERROR: None collapses building, cooldown and permanent failure,
            # so INCOMPLETE/still_computing would promise that waiting helps,
            # which is false for a permanent failure. Separating those three
            # needs a graph-status accessor on ToolContext; LazyAsyncBuilder
            # already exposes get_status(), so only the wiring is missing.
            return _typed(
                error_response(
                    "The model corpus could not be read: the requirement graph "
                    "is unavailable (still building, on retry cooldown, or "
                    "failed). No search was performed -- this is not an empty "
                    "result. Retry shortly, or run ivy_index if the workspace "
                    "is unindexed."
                ),
                "ivy_search",
                _outcome.ERROR,
                "model_not_ready",
            )

        records = build_corpus(graph, ctx.root)
        if protocol:
            wanted = protocol.casefold()
            records = [rec for rec in records if rec["protocol"].casefold() == wanted]

        # Manifest loading is a separate best-effort step from graph building
        # (model_builder.py:561-575 wires COVERS only `if
        # graph.rfc_requirements`), so a fully populated corpus can carry no
        # descriptions at all. That state is byte-identical to a genuine miss
        # unless it is counted: every record still matches on formula and id,
        # so nothing else in this payload moves. Same axis as corpus_size and
        # truncated -- a zero the caller cannot interpret is a zero that lies.
        described = sum(1 for rec in records if rec["description"])
        matches = lexical_search(records, q)
        result: dict[str, Any] = {
            "query": q,
            "protocol": protocol,
            "corpus_size": len(records),
            "described_records": described,
            "total_matches": len(matches),
            "count": len(matches[:limit]),
            "truncated": len(matches) > limit,
            "results": matches[:limit],
        }
        if records and not described:
            # described == 0 is a proxy for two different states, and only one
            # of them is a broken workspace. Naming the wrong one is not a
            # cosmetic slip: this plugin's triage routes "no RFC annotations"
            # to a wedged-server restart, so attributing a merely untagged
            # scope to a manifest failure sends a user to restart healthy
            # infrastructure. graph.rfc_requirements is the same attribute
            # that identifies the state, and it is already in scope.
            blind = (
                f"None of the {len(records)} records in this scope carries an "
                "RFC description, so the description half of the search "
                "matched against empty strings. A miss on RFC wording proves "
                "nothing here -- only a miss on formula text or file id does. "
            )
            if not graph.rfc_requirements:
                logger.warning(
                    "[ivy_search] %d records and no RFC requirements loaded at "
                    "all; manifests appear not to have loaded",
                    len(records),
                )
                result["note"] = blind + (
                    "The workspace has no RFC requirements loaded at all: the "
                    "manifests appear not to have loaded (they are wired "
                    "separately from the requirement graph)."
                )
            else:
                logger.warning(
                    "[ivy_search] %d records with no RFC description, but %d "
                    "requirements are loaded; this scope is simply untagged",
                    len(records),
                    len(graph.rfc_requirements),
                )
                result["note"] = blind + (
                    f"Manifests did load ({len(graph.rfc_requirements)} RFC "
                    "requirements are known), so this is not a broken "
                    "workspace -- nothing in this scope carries an RFC tag yet."
                )
        if not records:
            scope = f"protocol '{protocol}'" if protocol else "this workspace"
            logger.warning(
                "[ivy_search] Empty corpus for %s; nothing was searched", scope
            )
            result["note"] = (
                f"The corpus for {scope} is empty, so nothing was searched. "
                "Zero results here means the scope matched no requirement "
                "constructs, not that the query missed."
            )
        return result
