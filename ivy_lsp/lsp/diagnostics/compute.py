"""Diagnostic computation functions extracted from diagnostics.py.

This module contains the pure compute functions for generating LSP
diagnostics from Ivy source files.  The cache layer, registration
handlers, and push/pull plumbing remain in ``diagnostics.py``.
"""

from __future__ import annotations

import functools
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from lsprotocol import types as lsp

from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
from ivy_lsp.core.diagnostics.rich_diagnostic import IvyDiagnostic, RelatedLocation
from ivy_lsp.core.patterns import ACTION_RE as _ACTION_RE
from ivy_lsp.core.patterns import BRACKET_BLOCK_RE as _BRACKET_BLOCK_RE
from ivy_lsp.core.patterns import EXPORT_RE
from ivy_lsp.core.patterns import INCLUDE_RE as _INCLUDE_RE
from ivy_lsp.core.patterns import MONITOR_RE
from ivy_lsp.core.patterns import STATE_VAR_RE as _STATE_VAR_RE
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.utils.linked_folders import linked_folder_of
from ivy_lsp.infra.utils.position_utils import offset_to_position

logger = get_logger(__name__)

# Declaration patterns come from `core/patterns.py` (imported above). They used
# to be compiled here, which is how this module and the MCP diagnostics tool came
# to disagree about what counts as an export: this side was permissive, that side
# required the literal `action` keyword.


def _find_tag_span_in_line(
    line_text: str,
    tag: str,
) -> Optional[Tuple[int, int]]:
    """Locate ``[<tag>]`` within a line's bracket-annotation block.

    Searches for the bracket block (``# [...]``) on ``line_text``, then
    finds the literal ``tag`` text inside, requiring it to be bounded by
    bracket edges, commas, or whitespace (so a tag like ``4`` does not
    match a substring of ``rfc9000:4.1``). Returns ``(start_col, end_col)``
    or ``None`` if no matching bracket-bounded tag is present.
    """
    bracket_match = _BRACKET_BLOCK_RE.search(line_text)
    if not bracket_match:
        return None
    bracket_inner = bracket_match.group(1)
    bracket_inner_start = bracket_match.start(1)
    cursor = 0
    while True:
        tag_idx = bracket_inner.find(tag, cursor)
        if tag_idx < 0:
            return None
        before_ok = tag_idx == 0 or bracket_inner[tag_idx - 1] in " ,"
        after_idx = tag_idx + len(tag)
        after_ok = after_idx == len(bracket_inner) or bracket_inner[after_idx] in " ,"
        if before_ok and after_ok:
            return (bracket_inner_start + tag_idx, bracket_inner_start + after_idx)
        cursor = tag_idx + 1


_IVY_CHECK_CODE_MAP: Dict[Tuple[str, str], str] = {
    ("cpp_compiler", "error"): "ivy.verify.compileError",
    ("cpp_compiler", "warning"): "ivy.verify.checkWarning",
}


def check_structural_issues(
    source: str,
    filepath: str,
    indexer: Any = None,
) -> List[lsp.Diagnostic]:
    """Check for structural problems without full parsing."""
    from ivy_lsp.core.structural_lint import (
        check_commented_out_requires,
        check_duplicate_includes,
        check_duplicate_tags,
        check_lowercase_params,
    )
    from ivy_lsp.core.structural_lint import (
        check_structural_issues as _core_check_structural_issues,
    )
    from ivy_lsp.core.structural_lint import (
        check_totality_over_uninterpreted_sort,
        check_unresolved_includes_raw,
    )

    # Core structural checks return IvyDiagnostic; convert to LSP at this boundary.
    core_diags = _core_check_structural_issues(source, filepath)
    # Graph-based coverage hints supersede the generic structural-lint
    # unguardedWrite emission; suppress here so coverage_hints can take over.
    if indexer is not None and getattr(indexer, "requirement_graph", None) is not None:
        core_diags = [d for d in core_diags if d.code != "ivy.action.unguardedWrite"]
    diags: List[lsp.Diagnostic] = [d.to_lsp() for d in core_diags]

    # Include resolution: every include is answered by IncludeResolver.resolve,
    # which already routes through the layer partitions. With no indexer there
    # is no resolver, and the include check is skipped rather than guessed.
    resolve_cb = None
    if indexer:
        resolve_cb = indexer.resolver.resolve

    # Helpers return IvyDiagnostic; convert to LSP at this boundary.
    helper_diags: list[IvyDiagnostic] = []
    if resolve_cb is not None:
        # The names of the active workspace's files and of Ivy's library, so an
        # include that fails to resolve can be reported as a near miss ("did
        # you mean ...") rather than a bare failure. They are only asked for
        # when an include already failed.
        helper_diags.extend(
            check_unresolved_includes_raw(
                source,
                filepath,
                resolve_callback=resolve_cb,
                workspace_modules=indexer.resolver.workspace_modules,
                library_modules=indexer.resolver.stdlib_modules,
            )
        )
    helper_diags.extend(check_duplicate_includes(source, filepath))
    helper_diags.extend(check_duplicate_tags(source, filepath))
    helper_diags.extend(check_commented_out_requires(source, filepath))
    helper_diags.extend(check_lowercase_params(source, filepath))
    helper_diags.extend(check_totality_over_uninterpreted_sort(source, filepath))

    diags.extend(d.to_lsp() for d in helper_diags)
    return diags


def compute_requirement_diagnostics(
    source: str,
    filepath: str,
    indexer: Any = None,
) -> List[IvyDiagnostic]:
    """Compute requirement-analysis diagnostics for a source file.

    Emits diagnostics for:
    1. Include chain propagation (Info)
    2. Unmonitored actions (Hint)
    3. High-impact state variables (Info)

    The requirement graph's tables and edges are read from one copy of it
    (``snapshot()``); its test scopes, which the copy does not hold, from the
    graph.
    """
    if indexer is None:
        return []

    graph = getattr(indexer, "requirement_graph", None)
    include_graph = getattr(indexer, "include_graph", None)
    if graph is None:
        return []
    snap = graph.snapshot()

    diags: List[IvyDiagnostic] = []
    abs_path = os.path.abspath(filepath)

    active_scope = None
    if isinstance(graph, ScopedRequirementModel):
        active_scope = graph.get_active_scope()

    # 1. Include chain propagation (per-include deduplicated counts)
    if include_graph:
        resolver = getattr(indexer, "resolver", None)
        seen_files: set = set()

        for match in _INCLUDE_RE.finditer(source):
            inc_name = match.group(1)
            inc_start = offset_to_position(match.start(1), source)
            inc_end = offset_to_position(match.end(1), source)

            # Resolve include to file path
            resolved_path = None
            if resolver is not None:
                resolved_path = resolver.resolve(inc_name, abs_path)
            if resolved_path is None:
                continue

            # Transitive closure (resolved file + its includes)
            transitive_files = include_graph.get_transitive_includes(resolved_path) | {
                resolved_path
            }

            # Deduplicate: only count files not yet claimed
            new_files = transitive_files - seen_files
            seen_files |= new_files

            # Count requirements in newly-introduced files
            inherited_reqs = [
                r for r in snap.requirements.values() if r.file in new_files
            ]
            if active_scope is not None:
                scope_files = active_scope.include_closure
                inherited_reqs = [r for r in inherited_reqs if r.file in scope_files]

            if not inherited_reqs:
                continue

            related = [
                RelatedLocation(
                    file=req.file,
                    line=req.line,
                    message=f"{req.kind}: {req.formula_text[:60]}",
                )
                for req in inherited_reqs
            ]

            # Span the include name token (group 1 of INCLUDE_RE).
            diags.append(
                IvyDiagnostic(
                    code="ivy.module.inheritedRequirements",
                    message=(
                        f"Brings {len(inherited_reqs)} requirements into scope "
                        f"from {inc_name} (and transitive includes)"
                    ),
                    line=inc_start.line,
                    character=inc_start.character,
                    end_line=inc_start.line,
                    end_character=inc_end.character,
                    severity=lsp.DiagnosticSeverity.Information,
                    source="ivy-semantic",
                    related=related[:10],
                )
            )

    # 2. Actions no requirement constrains (Hint). Each hint's data names the
    # action for the quick fix: the name this file declares, which for an
    # action declared inside an object is its leaf name.
    for match in _ACTION_RE.finditer(source):
        action_name = match.group(1)
        # Span the action name token (group 1 of _ACTION_RE).
        name_start = offset_to_position(match.start(1), source)
        name_end = offset_to_position(match.end(1), source)

        if active_scope is not None:
            if not active_scope.is_action_exported(action_name):
                continue
            scoped_counts = graph.get_scoped_counts(active_scope.test_file, action_name)
            if not scoped_counts:
                diags.append(
                    IvyDiagnostic(
                        code="ivy.action.noMonitor",
                        message=(
                            f"Action '{action_name}' has no requirement "
                            "in active test scope"
                        ),
                        line=name_start.line,
                        character=name_start.character,
                        end_line=name_start.line,
                        end_character=name_end.character,
                        severity=lsp.DiagnosticSeverity.Hint,
                        source="ivy-semantic",
                        data={"action": action_name},
                    )
                )
        else:
            # The open document's protocol's action
            reqs = snap.get_requirements_for_action(
                graph.node_id_for(abs_path, action_name)
            )
            if not reqs:
                diags.append(
                    IvyDiagnostic(
                        code="ivy.action.noMonitor",
                        message=f"Action '{action_name}' has no requirement in scope",
                        line=name_start.line,
                        character=name_start.character,
                        end_line=name_start.line,
                        end_character=name_end.character,
                        severity=lsp.DiagnosticSeverity.Hint,
                        source="ivy-semantic",
                        data={"action": action_name},
                    )
                )

    # 3. High-impact state variables (Info, threshold: 5+ readers)
    impact_threshold = 5
    for match in _STATE_VAR_RE.finditer(source):
        var_name = match.group(1)

        readers = snap.get_requirements_sharing_state_var(
            graph.node_id_for(abs_path, var_name)
        )
        if active_scope is not None:
            scope_files = active_scope.include_closure
            readers = [r for r in readers if r.file in scope_files]
        if len(readers) >= impact_threshold:
            files = {r.file for r in readers}
            # Span the state-var name token (group 1 of _STATE_VAR_RE).
            name_start = offset_to_position(match.start(1), source)
            name_end = offset_to_position(match.end(1), source)
            diags.append(
                IvyDiagnostic(
                    code="ivy.invariant.highImpactVar",
                    message=(
                        f"High-impact state variable '{var_name}': read by "
                        f"{len(readers)} requirements across {len(files)} files"
                    ),
                    line=name_start.line,
                    character=name_start.character,
                    end_line=name_start.line,
                    end_character=name_end.character,
                    severity=lsp.DiagnosticSeverity.Information,
                    source="ivy-semantic",
                )
            )

    return diags


def _protocol_from_path(filepath: str, workspace_root: str) -> str | None:
    """Extract protocol name from a file's real path.

    Delegates to ``infer_protocol_from_path`` in ``_helpers.py``. A file whose
    protocol folder is a link is asked for by the link's place in the workspace.

    A system model, under ``protocol-testing/apt/apt_protocols/<name>/``,
    gives ``"apt"``: it belongs to the apt protocol (the glossary's
    **Protocol** and **System model**).
    """
    from ivy_lsp.mcp.tools._helpers import infer_protocol_from_path

    linked = linked_folder_of(filepath, workspace_root)
    return infer_protocol_from_path(filepath if linked is None else linked[1])


def compute_semantic_diagnostics(
    model: Any,
    filepath: str,
    source: str,
    workspace_root: str = "",
) -> List[IvyDiagnostic]:
    """Compute diagnostics from the SemanticModel.

    Categories:
    - Orphaned RFC tags (Warning): RFC tags not matching any manifest
    - Shadowed declarations (Hint): a name that another file of the protocol declares

    Args:
        model: The semantic model; None gives no diagnostics.
        filepath: The file's real path.
        source: The file's text.
        workspace_root: The workspace root, which tells the protocol of a file whose
            protocol folder is a link; "" when it is not known.

    Returns:
        The diagnostics.
    """
    if model is None:
        return []

    from ivy_lsp.core.semantic.nodes import RfcAnnotation, RfcRequirement
    from ivy_lsp.core.semantic.rfc_annotations import is_tag_covered

    diags: List[IvyDiagnostic] = []
    abs_path = os.path.abspath(filepath)
    lines = source.split("\n")

    # Collect RFC requirements and annotations from the model
    rfc_reqs = model.get_nodes_by_type(RfcRequirement)
    annotations = [
        n for n in model.get_nodes_by_type(RfcAnnotation) if n.file == abs_path
    ]

    if rfc_reqs:
        req_ids = {r.id for r in rfc_reqs}

        # Orphaned RFC tags: RFC tags that don't match any manifest requirement
        for ann in annotations:
            for tag in ann.tags:
                if not is_tag_covered(tag, req_ids):
                    line = ann.line
                    line_text = lines[line] if line < len(lines) else ""
                    span = _find_tag_span_in_line(line_text, tag)
                    if span is not None:
                        char_start, char_end = span
                    else:
                        # Fallback to full-line span when the tag cannot be
                        # located inside a bracket block (e.g. annotation
                        # synthesized from a non-source-derived path).
                        char_start, char_end = 0, len(line_text)
                    diags.append(
                        IvyDiagnostic(
                            code="ivy.rfc.orphanedTag",
                            message=(
                                f"Orphaned RFC tag: [{tag}] does not match "
                                "any loaded requirement manifest"
                            ),
                            line=line,
                            character=char_start,
                            end_line=line,
                            end_character=char_end,
                            severity=lsp.DiagnosticSeverity.Warning,
                            source="ivy-lsp-semantic",
                        )
                    )

    # D8: Shadow declaration detection. Each local symbol node warns once, against
    # the first same-kind declaration of its name in another file of its protocol,
    # and an identical warning (same line, same message) is emitted once.
    from ivy_lsp.core.semantic.nodes import SymbolNode

    # Two local nodes of one name and kind on one line (two members of one
    # module instance) would draw the identical warning: the second draws none.
    emitted_shadows: Set[Tuple[int, str]] = set()
    # Asked once per file: the model holds many symbols of each.
    protocol_of = functools.cache(
        lambda path: _protocol_from_path(path, workspace_root)
    )
    for name, nodes in model.name_index().items():
        sym_nodes = [n for n in nodes if isinstance(n, SymbolNode)]
        local_nodes = [n for n in sym_nodes if n.file == abs_path]
        local_proto = protocol_of(abs_path)
        other_nodes = [
            n
            for n in sym_nodes
            if n.file != abs_path and protocol_of(n.file) == local_proto
        ]
        if local_nodes and other_nodes:
            for local in local_nodes:
                for other in other_nodes:
                    if local.kind == other.kind:
                        # A node's line is 1-based (0: unknown), a position's 0-based.
                        local_line = max(local.line - 1, 0)
                        line_len = (
                            len(lines[local_line]) if local_line < len(lines) else 0
                        )
                        other_basename = other.file.rsplit("/", 1)[-1]
                        other_place = f" (line {other.line})" if other.line else ""
                        message = (
                            f"'{name}' shadows a declaration in"
                            f" '{other_basename}'{other_place}."
                        )
                        if (local_line, message) in emitted_shadows:
                            break
                        emitted_shadows.add((local_line, message))
                        diags.append(
                            IvyDiagnostic(
                                code="ivy.include.shadowDeclaration",
                                message=message,
                                line=local_line,
                                end_line=local_line,
                                end_character=line_len,
                                severity=lsp.DiagnosticSeverity.Hint,
                                source="ivy-lsp-semantic",
                                related=[
                                    RelatedLocation(
                                        file=other.file,
                                        line=max(other.line - 1, 0),
                                        message=f"original declaration of '{name}'",
                                    )
                                ],
                            )
                        )
                        break  # one shadow warning per local symbol

    return diags


def compute_diagnostics(
    parser: Any,
    source: str,
    filepath: str,
    indexer: Any = None,
    semantic_model: Any = None,
    parse_result: Any = None,
) -> List[lsp.Diagnostic]:
    """Compute all diagnostics for a source file.

    If *parse_result* is provided (e.g. from a preceding pipeline.analyze()
    call), it is reused instead of invoking the parser again, avoiding
    redundant lock acquisition on ``_ivy_state_lock``.

    *filepath* is the client's path of the document. The index is asked under the
    file's real path, and an included file is shown under the client's.
    """
    from ivy_lsp.lsp.diagnostics.publisher import convert_errors

    written, filepath = filepath, os.path.realpath(filepath)

    diags = check_structural_issues(source, filepath, indexer)

    if parser is None and parse_result is None:
        return diags

    result = (
        parse_result
        if parse_result is not None
        else (parser.parse(source, filepath) if parser is not None else None)
    )
    if result is None:
        return diags
    if not result.success:
        parsed = convert_errors(result.errors, source, written, indexer)
        # The structural check's error for an include names it, and may suggest a
        # name. The parser's error for the same include is left out.
        includes = ("ivy.include.nearMiss", "ivy.module.unresolvedInclude")
        missing = [d for d in diags if d.code in includes]
        diags.extend(without_repeats(missing, parsed))

        # Surface fallback scanner lexer errors as diagnostics.
        # Skip if the parse result already carries lexer diagnostics
        # (avoids redundant re-scan of the same source).
        if not getattr(result, "lexer_errors", None):
            from ivy_lsp.core.parsing.fallback_scanner import fallback_scan

            _symbols, error_info = fallback_scan(source, filepath)
            if error_info is not None:
                err_line = max(0, error_info.get("line", 1) - 1)
                err_msg = error_info.get("message", "Lexer error")
                diags.append(
                    IvyDiagnostic(
                        code="ivy.syntax.lexerError",
                        message=f"Lexer error: {err_msg}",
                        line=err_line,
                        severity=lsp.DiagnosticSeverity.Error,
                        source="ivy-lsp",
                    ).to_lsp()
                )

    # Requirement analysis diagnostics
    req_diags = compute_requirement_diagnostics(source, filepath, indexer)

    # Semantic model diagnostics
    sem_diags = compute_semantic_diagnostics(
        semantic_model, filepath, source, getattr(indexer, "workspace_root", "")
    )

    # Coverage hint diagnostics (C1)
    coverage_hints: list[IvyDiagnostic] = []
    if indexer is not None:
        graph = getattr(indexer, "requirement_graph", None)
        if graph is not None:
            from ivy_lsp.core.analysis.orphan_basis import orphan_basis_of
            from ivy_lsp.core.coverage_hints import compute_coverage_hints

            coverage_hints = list(
                compute_coverage_hints(
                    graph, filepath, basis=orphan_basis_of(semantic_model, indexer)
                )
            )

    # noMonitor has two producers that ask the requirement graph the same
    # question: this one locates actions by regex, compute_coverage_hints reads
    # them off the graph. Where both fire, the graph one wins -- it carries the
    # token-precise spans Phase 5.2b added -- which is the rule already applied
    # to ivy.action.unguardedWrite in check_structural_issues.
    #
    # Deduplicated per action rather than suppressed by code, because
    # compute_coverage_hints only sees actions the graph actually holds: with a
    # graph present but not yet populated, a blanket suppression drops the
    # finding entirely instead of deferring it.
    _hinted_no_monitor_lines = {
        h.line for h in coverage_hints if h.code == "ivy.action.noMonitor"
    }
    if _hinted_no_monitor_lines:
        req_diags = [
            d
            for d in req_diags
            if not (
                d.code == "ivy.action.noMonitor" and d.line in _hinted_no_monitor_lines
            )
        ]

    diags.extend(d.to_lsp() for d in req_diags)
    diags.extend(d.to_lsp() for d in sem_diags)

    # Phase 5.2b populates start_col/end_col on graph nodes and _node_span
    # surfaces them as character/end_character on the IvyDiagnostic. to_lsp()
    # then produces a token-precise LSP Range; passing it through unmodified
    # keeps the editor squiggle aligned with the IR. (Earlier code expanded the
    # range to the full line; that override masked Phase 5.2b's column data and
    # contradicted the plan's "token-only squiggles" outcome.)
    diags.extend(hint.to_lsp() for hint in coverage_hints)

    # --- Pattern diagnostics (cheap regex checks) ---
    try:
        basename = os.path.basename(filepath)

        # Check for missing _finalize in test files
        if "test" in basename.lower() and "_finalize" not in source:
            # Look for export declarations. Canonical, not the strict
            # `export action` literal this replaced: a test file whose exports
            # are all spelled `export foo` -- the commoner form by an order of
            # magnitude -- was exempt from this warning entirely.
            has_export = bool(EXPORT_RE.search(source))
            if has_export:
                # Line-only by design: this is a file-level diagnostic
                # flagging the *absence* of an _finalize action; there is
                # no source token to span. The squiggle anchors at line 0
                # and falls through to _DEFAULT_END_COLUMN at to_lsp().
                diags.append(
                    IvyDiagnostic(
                        code="ivy.action.missingFinalize",
                        message=(
                            "Test file has exports but no _finalize action. Consider "
                            "adding 'export action _finalize' for "
                            "end-of-test assertions."
                        ),
                        line=0,
                        severity=lsp.DiagnosticSeverity.Warning,
                        source="ivy-semantic",
                    ).to_lsp()
                )

        # Check for exported actions without monitors.
        #
        # These enumerate declarations, so they use the canonical grammar. The
        # literals they replaced required `export action` -- the strict spelling
        # that ticket 02 F1 measured as blind to 1,865 of the corpus's 2,084
        # exports (89.5%), because `export X` is by far the commoner form. This
        # is the same defect W2 fixed on the MCP side in `diagnostics_tool.py`;
        # it survived here because it is a third implementation of the noMonitor
        # check, in a block the ticket's site list never charted.
        #
        # It does NOT follow that this check reports more findings than before.
        # Measured 2026-09-10 over all 675 corpus files, counting emitted
        # diagnostics rather than the size of the export set: **zero, before and
        # after**. The grammar fix is real and puts this surface in parity with
        # the MCP tool; the finding count it unblocks on this corpus is nil.
        # Measure diagnostics, not the set -- measuring the set is what made a
        # half-migration look complete.
        #
        # THAT ZERO IS CORRECT, NOT A DEFECT. Read the next paragraph before
        # concluding this check is dead and "fixing" it; two passes reached that
        # wrong conclusion, the second after writing it into a ticket.
        #
        # `ivy.action.noMonitor` has FOUR producers, layered on purpose:
        #   1. `compute_requirement_diagnostics` above -- graph-driven and
        #      test-scope aware, the real implementation;
        #   2. `core/coverage_hints.py` -- graph actions whose `.file` is this
        #      file;
        #   3. this block -- the coarse regex FALLBACK, for when no graph is
        #      loaded (note the section header: "cheap regex checks");
        #   4. `mcp/tools/diagnostics_tool.py` -- the MCP mirror of (3).
        # `compute_diagnostics` dedupes (1) against (2) **per action rather than
        # by code**, precisely so a fallback still fires when a graph is present
        # but unpopulated. Silence here while a graph is loaded is the design
        # working, not a missed finding.
        # The *match* is kept, not just the captured name. Re-searching for the
        # name afterwards with a second, stricter literal is exactly how every
        # `export foo` hint came to be anchored at line 0: the name entered the
        # set through the permissive pattern and then failed the strict anchor
        # search, falling through to the `line=0` branch that used to sit here.
        # One pass, one source of truth for both the name and its span.
        export_matches: dict[str, re.Match[str]] = {}
        for m in EXPORT_RE.finditer(source):
            export_matches.setdefault(m.group(1), m)
        monitored = set(MONITOR_RE.findall(source))
        # Canonical ACTION_RE carries the optional `export ` prefix, so this
        # also sees `export action foo = {`, which declares and exports on one
        # line. The literal it replaced required a *separate* `action foo`
        # line, so that single-line spelling was silently exempt from the
        # monitor check altogether -- no diagnostic at all, rather than a
        # mis-anchored one (ticket 02 F2).
        # These three patterns read names as written, so an action declared
        # inside an object is its leaf name here, while a top-level export or
        # monitor names it dotted; the two never meet. That is harmless: over
        # the five protocols this block fires no hint (measured again
        # 2026-10-25), none on a nested declaration, and the quick fix places
        # and spells its monitor from the declaration it finds, not from the
        # form of this name.
        defined = set(_ACTION_RE.findall(source))

        for exp_action, match in export_matches.items():
            if exp_action in monitored or exp_action == "_finalize":
                continue
            # Only warn if this file also defines the action.
            #
            # KEPT DELIBERATELY, ruled 2026-09-10. It is not an ad-hoc filter:
            # it MIRRORS the file scoping of the other three producers listed
            # above -- `compute_requirement_diagnostics` iterates declarations
            # in *this* source, and `coverage_hints` skips any graph action
            # whose `.file` is not this file. The whole family means "an action
            # you declared here has no monitor here", and this guard is how
            # that reading is expressed in the fallback.
            #
            # Within that scope the check is CORRECTLY quiet on the corpus:
            # only 2 of 2,089 exports are declared in the file that exports
            # them, and both are monitored. There is no missed finding.
            #
            # The 1,543 exports it drops are RE-EXPORTS of actions declared in
            # an included file -- out of scope for all four producers by
            # design, not by oversight. Whether the family should cover them is
            # a real question, decided as "no, keep same-file scope" on
            # 2026-09-10; extending it would emit 1,543 Hints across 229 files
            # and would have to change all four producers together, or the
            # LSP/MCP divergence ticket 02's F1 closed re-opens.
            #
            # An earlier version of this comment said the guard's "stated
            # rationale is inverted by measurement", citing that 324 of the 326
            # monitored exports name an action declared elsewhere. That figure
            # is right and the inference was wrong: it shows the export set is
            # dominated by re-exports, which the family excludes on purpose.
            # `tests/test_compute_pattern_migration.py` pins the scope.
            if exp_action not in defined:
                continue
            # Span the action name (group 1) precisely rather than the full
            # export line.
            name_start = offset_to_position(match.start(1), source)
            name_end = offset_to_position(match.end(1), source)
            diags.append(
                IvyDiagnostic(
                    code="ivy.action.noMonitor",
                    message=(
                        f"Exported action '{exp_action}' has no before, after or "
                        "around monitor in this file."
                    ),
                    line=name_start.line,
                    character=name_start.character,
                    end_line=name_start.line,
                    end_character=name_end.character,
                    severity=lsp.DiagnosticSeverity.Hint,
                    source="ivy-semantic",
                    # The exported name, for the quick fix.
                    data={"action": exp_action},
                ).to_lsp()
            )
    except ValueError:
        raise
    except (re.error, AttributeError, TypeError) as exc:
        # Narrow handler covers the regex / None-match / type-coercion
        # failure modes the pattern checks above could realistically hit.
        # Promoted from logger.debug to logger.warning so MCP consumers
        # see "pattern check crashed" at the default log level instead
        # of having to opt into debug. Unknown exception classes
        # propagate so they aren't masked by a too-broad handler.
        logger.warning("pattern check failed: %s", exc, exc_info=True)

    return diags


def diagnostics_from_run(entries: List[Dict[str, Any]]) -> List[IvyDiagnostic]:
    """Convert an Ivy run's diagnostics into IvyDiagnostic IR.

    Each entry's ``source`` selects its code:
    - ``cpp_compiler`` source -> ``ivy.verify.compileError``
    - error severity         -> ``ivy.verify.checkError``
    - warning severity       -> ``ivy.verify.checkWarning``

    Args:
        entries: Diagnostics as an Ivy run returns them (``file``, ``line``,
            ``severity``, ``message``, ``source``).

    Returns:
        One IvyDiagnostic per entry, spanning its whole line. Callers at LSP
        boundaries must call ``.to_lsp()`` on each result.
    """
    diags: List[IvyDiagnostic] = []
    for entry in entries:
        lineno = max(0, entry["line"] - 1)
        severity_str = entry["severity"]
        source_str = entry.get("source", "ivy_check")
        severity = (
            lsp.DiagnosticSeverity.Error
            if severity_str == "error"
            else lsp.DiagnosticSeverity.Warning
        )
        code = _IVY_CHECK_CODE_MAP.get(
            (source_str, severity_str),
            (
                "ivy.verify.checkError"
                if severity_str == "error"
                else "ivy.verify.checkWarning"
            ),
        )
        # Line-only by design: ivy_check stderr/stdout reports
        # "file:line: message" with no column information, so
        # character=0/end_character=0 is the most truthful range we can
        # construct. The next-line end (end_line=lineno+1) lets editors
        # render a wedge across the affected line without falsely
        # claiming column precision the compiler does not provide.
        diags.append(
            IvyDiagnostic(
                code=code,
                message=entry["message"],
                line=lineno,
                end_line=lineno + 1,
                character=0,
                end_character=0,
                severity=severity,
                source="ivy_check",
            )
        )
    return diags


# What Ivy prints for a syntax error, a repeated declaration and a missing include.
_IVY_SYNTAX_ERROR = re.compile(r"token '(.*)': syntax error")
_IVY_REPEAT = re.compile(r"redefining (\S+)(?: \(from .*\))?")
# ivy-pattern-exempt: this reads an error message that Ivy prints, not Ivy source.
_IVY_MISSING_INCLUDE = re.compile(
    r"module (?:.*/)?([^/]+)\.ivy not found"
    # The server's own parse says no more than that.
    r"(?: in current directory or module path)?"
)
# What both say of an unclosed block. Ivy gives it no line, the server the last one.
_END_OF_INPUT = "unexpected end of input"


def _in_the_parsers_words(message: str) -> str:
    """Return Ivy's *message* as the server words the same error of its own parse."""
    if match := _IVY_SYNTAX_ERROR.fullmatch(message):
        return f"syntax error (unexpected token '{match[1]}')"
    if match := _IVY_MISSING_INCLUDE.fullmatch(message):
        return f"module {match[1]}.ivy not found"
    return message


def _same_mistake(own: lsp.Diagnostic, ivys: lsp.Diagnostic) -> bool:
    """Return whether the server's own diagnostic reports the mistake Ivy's does.

    The code of the server's own says its kind. The line and the token or name
    must agree too, but for an unclosed block, which Ivy reports with no line.
    The server words an included file's error with that file's name, so it equals
    none of the document's.
    """
    parsed = own.code == "ivy.syntax.unexpectedToken"
    if parsed and own.message == ivys.message == _END_OF_INPUT:
        return True
    if own.range.start.line != ivys.range.start.line:
        return False
    if parsed:
        return own.message == _in_the_parsers_words(ivys.message)
    if own.code == "ivy.naming.duplicateDecl":
        match = _IVY_REPEAT.fullmatch(ivys.message)
        return match is not None and own.message.startswith(
            f"Duplicate declaration of '{match[1]}' ("
        )
    match = _IVY_MISSING_INCLUDE.fullmatch(ivys.message)
    if match is None:
        return False
    if own.code == "ivy.module.unresolvedInclude":
        return own.message == f"Unresolved include: {match[1]}"
    return own.code == "ivy.include.nearMiss" and own.message.startswith(
        f"Cannot resolve include '{match[1]}'."
    )


def _reported(own: List[lsp.Diagnostic], ivys: lsp.Diagnostic) -> bool:
    """Return whether one of the server's *own* reports the mistake Ivy's does."""
    return any(_same_mistake(diagnostic, ivys) for diagnostic in own)


def without_repeats(
    own: List[lsp.Diagnostic], ivys: List[lsp.Diagnostic]
) -> List[lsp.Diagnostic]:
    """Return Ivy's diagnostics but those that repeat one of the server's own.

    A document that shows both lists shows one mistake once, by the server's own
    diagnostic. The two are the same mistake when both report the same syntax
    error, repeated declaration or missing include on the same line, or both
    report an unclosed block. In doubt Ivy's stays.

    Args:
        own: The server's own diagnostics for the document's text.
        ivys: The diagnostics an Ivy run gave the document, or the server's own
            parse of it.

    Returns:
        A new list, in the order of *ivys*.
    """
    return [d for d in ivys if not _reported(own, d)]


def _reported_missing(own: List[lsp.Diagnostic], ivys: lsp.Diagnostic) -> bool:
    """Return whether the server's *own* say that the include of Ivy's is missing."""
    return _IVY_MISSING_INCLUDE.fullmatch(ivys.message) is not None and _reported(
        own, ivys
    )


def without_found_includes(
    before: List[lsp.Diagnostic],
    now: List[lsp.Diagnostic],
    ivys: List[lsp.Diagnostic],
) -> List[lsp.Diagnostic]:
    """Return Ivy's diagnostics but the missing includes that are missing no more.

    A new file mends a missing include and leaves the document's text as it was.
    The include is found when the server reported it missing and does so no more,
    not even with a ``Did you mean ...``.

    Args:
        before: The server's own diagnostics for the document's text.
        now: Its own diagnostics for the same text, made later.
        ivys: The diagnostics an Ivy run gave the document.

    Returns:
        A new list, in the order of *ivys*.
    """
    return [
        d for d in ivys if not _reported_missing(before, d) or _reported_missing(now, d)
    ]
