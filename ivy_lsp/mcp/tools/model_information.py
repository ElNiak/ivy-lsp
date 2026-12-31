"""The model information's parts: what a workspace's model holds about one RFC section.

``ivy_rfc``'s section analysis reads them for the active workspace, from the
inputs one ``ivy_coverage`` call reads: the reading's annotations, its
protocol's requirements as the manifests list them at call time, and the
requirement graph. Each part is computed here and assembled there.

The model half reads the model, on whichever server holds it:

- :func:`section_requirements` -- the requirements whose ``section`` field is
  the section, exactly.
- :func:`requirement_records` -- each one's coverage matrix row, with its
  manifest entry's facts and the test entry points holding its lines; each
  tagged line with its trivial flag, assertion kind, declaration and code.
- :func:`unlisted_lines` -- lines whose tag names the section but no requirement
  the manifests list.

The MCP process joins what reads its own stores and the manifests' full texts,
then cuts:

- :func:`statement_links` and :func:`link_states` -- which requirements each
  normative statement links to, by containment of the manifest's full text,
  and each requirement's state.
- :func:`join_records` -- each record with its read-back and link state.
- :func:`cut_records` and :func:`cut_items` -- each list cut at ``max_items``.

Every list is sorted whole; a cut keeps its first items, and every total counts
the uncut list.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Optional

from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
from ivy_lsp.core.rfc.analyzer import _KEYWORD_RE
from ivy_lsp.core.rfc.manifest_texts import _collapsed
from ivy_lsp.core.semantic.rfc_annotations import (
    credit_tags,
    normalize_tag_to_manifest_ids,
)
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.tools._helpers import one_based_line
from ivy_lsp.mcp.tools.traceability import (
    _trivial_assertion_witness,
    annotation_code,
    matrix_row,
)

# A declaration's keyword is the monitor's kind as Ivy writes it, except that an
# action's own body (the graph's "direct") reads "action".
_DECLARATION_KEYWORD = {"direct": "action"}


def _rfc_key(name: str) -> str:
    """An RFC's name as one key, so "RFC9000", "rfc9000" and "9000" read alike."""
    key = re.sub(r"[^0-9a-z]", "", name.lower())
    return key[3:] if key.startswith("rfc") else key


def _tag_section(tag: str) -> tuple[str, str]:
    """The RFC and section a tag names: its text before its first and second ``:``."""
    rfc, _, rest = tag.partition(":")
    return _rfc_key(rfc), rest.partition(":")[0]


def cut_items(items: list, max_items: int) -> list:
    """The first *max_items* of *items*; all of them when *max_items* is 0 or less."""
    return items[:max_items] if max_items > 0 else items


def _nodes_by_line(graph: Any) -> dict[tuple[str, int], list]:
    """The graph's requirement nodes keyed by file and 0-based line, from one copy."""
    by_line: dict[tuple[str, int], list] = {}
    if graph is None:
        return by_line
    for node in graph.snapshot().requirements.values():
        by_line.setdefault((node.file, node.line), []).append(node)
    return by_line


def _line_facts(ann: Any, nodes_at: Mapping[tuple[str, int], list]) -> dict:
    """A tagged line's trivial flag, assertion kind, declaration and code.

    The kind and the declaration come from the requirement node at the line of
    the code the tag attaches to; each is null when no node is there, or when
    the nodes there disagree on it.
    """
    index, code = annotation_code(ann)
    nodes = nodes_at.get((ann.file, index), []) if index is not None else []
    kinds = {node.kind for node in nodes}
    declarations = {
        (
            _DECLARATION_KEYWORD.get(node.mixin_kind, node.mixin_kind),
            node.monitor_action,
        )
        for node in nodes
    }
    declaration = None
    if len(declarations) == 1:
        keyword, name = next(iter(declarations))
        declaration = {"keyword": keyword, "name": name}
    return {
        "trivial": _outcome.is_trivial_assertion(code),
        "kind": next(iter(kinds)) if len(kinds) == 1 else None,
        "declaration": declaration,
        "code": code,
    }


def _tests_holding(files: Iterable[str], graph: Any) -> Optional[list[str]]:
    """The test entry points whose test scope holds any of *files*, by path.

    Returns:
        The paths, sorted; ``None`` when the graph holds no test scope.
    """
    if not isinstance(graph, ScopedRequirementModel) or not graph.list_test_files():
        return None
    held: set[str] = set()
    for path in files:
        held.update(
            test
            for test in graph.get_tests_for_file(path)
            if graph.is_test_entry_point(test)
        )
    return sorted(held)


def section_requirements(requirements: Iterable[Any], rfc: str, section: str) -> list:
    """The requirements of *rfc* whose ``section`` field is *section*, exactly.

    A subsection's requirements are not the section's, and neither is a
    requirement whose id names the section while its field names another.

    Args:
        requirements: ``RfcRequirement`` objects, in manifest order.
        rfc: The RFC, spelled any way ("RFC4271", "rfc4271" or "4271").
        section: The section's number as the RFC writes it.

    Returns:
        The matching requirements, in the order given.
    """
    key = _rfc_key(rfc)
    return [r for r in requirements if r.section == section and _rfc_key(r.rfc) == key]


def requirement_records(
    requirements: Sequence[Any],
    rfc: str,
    section: str,
    annotations: Iterable[Any],
    graph: Any,
) -> list[dict]:
    """Each requirement of the section: its coverage row and the model's facts.

    A record is coverage's matrix row (:func:`matrix_row`), credited by the walk
    coverage takes over the same annotations and requirements, with ``covered``
    after its vacuous demotion. It adds the manifest entry's ``layer``,
    ``testable``, ``note`` and ``witness`` from the requirement as read for this
    call and the test entry points holding its lines. Each site adds its line's
    facts. Every list is whole; the read-back and the link state are joined, and
    the lists cut, in the MCP process (:func:`join_records`, :func:`cut_records`).

    Args:
        requirements: Every requirement the reading's protocol's manifests list.
        rfc: The section's RFC, spelled any way.
        section: The section's number.
        annotations: The reading's RFC tagged lines.
        graph: The requirement graph, or ``None`` when the reading has none.

    Returns:
        One record per requirement of the section, in manifest order.
    """
    annotations = list(annotations)
    req_ids = {r.id for r in requirements}
    credit = credit_tags(annotations, req_ids, protocol_lists_none=not requirements)
    _trivial_sites, vacuous_ids = _trivial_assertion_witness(
        annotations, req_ids, surface="ivy_rfc"
    )
    covered_ids = credit.exact_ids - set(vacuous_ids)
    nodes_at = _nodes_by_line(graph)
    records = []
    for req in section_requirements(requirements, rfc, section):
        hits = credit.sites.get(req.id, [])
        sites = [
            {
                "file": ann.file,
                "line": one_based_line(ann.line),
                "exact": exact,
                **_line_facts(ann, nodes_at),
            }
            for ann, exact in hits
        ]
        record = matrix_row(req, sites, req.id in covered_ids)
        tests = _tests_holding({ann.file for ann, _exact in hits}, graph)
        record.update(
            {
                "layer": req.layer,
                "testable": req.testable,
                "note": req.note,
                "witness": req.witness,
                "tests": tests,
                "tests_total": None if tests is None else len(tests),
            }
        )
        records.append(record)
    return records


def join_records(
    records: Iterable[dict],
    *,
    read_back: Optional[set[str]],
    link_states: Mapping[str, str],
) -> list[dict]:
    """Each record with its read-back and its link state, joined in the MCP process.

    Args:
        records: :func:`requirement_records`' records, from whichever server
            read the model half.
        read_back: The requirement ids some current read-back names, or ``None``
            when no stored index answers.
        link_states: Each listed requirement's link state (:func:`link_states`),
            from the manifests' full texts.

    Returns:
        New records, each ending ``readback`` and ``link_state``.
    """
    return [
        {
            **record,
            "readback": None if read_back is None else record["id"] in read_back,
            "link_state": link_states.get(record["id"]),
        }
        for record in records
    ]


def cut_records(records: Iterable[dict], max_items: int) -> list[dict]:
    """Each record with its assertions and tests cut at *max_items*, totals kept.

    Args:
        records: Whole records.
        max_items: The most assertions and tests a record lists; 0 or less
            lists all.

    Returns:
        New records; ``assertions_total`` and ``tests_total`` are unchanged.
    """
    return [
        {
            **record,
            "assertions": cut_items(record["assertions"], max_items),
            "tests": (
                None
                if record["tests"] is None
                else cut_items(record["tests"], max_items)
            ),
        }
        for record in records
    ]


def unlisted_lines(
    requirements: Sequence[Any],
    rfc: str,
    section: str,
    annotations: Iterable[Any],
    graph: Any,
) -> list[dict]:
    """The lines whose RFC tag names the section and no requirement the manifests list.

    A tag names the section when its RFC and its section (the text before its
    second ``:``) are the call's, exactly; a subsection's tag shows in that
    subsection's call only.

    Args:
        requirements: Every requirement the reading's protocol's manifests list.
        rfc: The section's RFC, spelled any way.
        section: The section's number.
        annotations: The reading's RFC tagged lines.
        graph: The requirement graph, or ``None`` when the reading has none.

    Returns:
        Every such line, sorted by file and line, each with the tags on it that
        name the section; :func:`cut_items` cuts the list.
    """
    req_ids = {r.id for r in requirements}
    named = (_rfc_key(rfc), section)
    nodes_at = _nodes_by_line(graph)
    lines = []
    for ann in annotations:
        tags = [tag for tag in ann.tags if _tag_section(tag) == named]
        if not any(not normalize_tag_to_manifest_ids(tag, req_ids) for tag in tags):
            continue
        lines.append(
            {
                "file": ann.file,
                "line": one_based_line(ann.line),
                "tags": tags,
                **_line_facts(ann, nodes_at),
            }
        )
    lines.sort(key=lambda line: (line["file"], line["line"]))
    return lines


def statement_links(
    statements: Sequence[str], listed: Sequence[Any]
) -> list[list[str]]:
    """The ids each normative statement links to, of the requirements the call lists.

    A statement links to a requirement when either's text contains the other's
    once each run of whitespace is one space; case is kept, and the
    requirement's full text is read.

    Args:
        statements: The section's normative statements' texts, in order.
        listed: The requirements this call lists, in record order.

    Returns:
        One list of ids per statement, in record order; ``[]`` when it links none.
    """
    texts = [(req.id, _collapsed(req.text)) for req in listed]
    links = []
    for statement in statements:
        said = _collapsed(statement)
        links.append(
            [
                rid
                for rid, text in texts
                if said and text and (said in text or text in said)
            ]
        )
    return links


def link_states(
    listed: Sequence[Any], links: Sequence[Sequence[str]]
) -> dict[str, str]:
    """Each listed requirement's link state: ``linked``, ``no_keyword`` or ``no_match``.

    A requirement no statement links reads ``no_keyword`` when its text holds no
    BCP 14 keyword, and ``no_match`` when it holds one; a section with no
    statement links none.

    Args:
        listed: The requirements this call lists.
        links: :func:`statement_links`' answer for the section's statements.

    Returns:
        The state per requirement id.
    """
    linked = {rid for ids in links for rid in ids}
    return {
        req.id: (
            "linked"
            if req.id in linked
            else "no_match" if _KEYWORD_RE.search(req.text) else "no_keyword"
        )
        for req in listed
    }
