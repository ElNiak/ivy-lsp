"""What an orphan requirement is judged against: the workspace's action declarations.

An orphan requirement is one whose target (its monitor's or implement's target,
or the action whose body holds it) no declaration row in the workspace names by
its qualified name. The rows are the semantic model's action nodes, read from
every protocol's parsed source the model holds; the action Ivy's parser makes of
a monitor's body (``a[before3]``) declares nothing. The requirement graph's action
nodes never decide it: the graph makes a node for a target no row declares, so
that its ``CONSTRAINS`` edge has an end.

Two targets are named otherwise than the rows. One in a module's body is named by
the module (``mm.go``), which the producer does only for an action the body
declares or for one a parameter of the module names (``mm.act``), while a parsed
module has a row and its body's declarations have none: such a target is no orphan.
One read by pattern is named by the objects around it, while the rows read by pattern
are not: it is looked for by its last name too, and its module by the module's own.

Orphans are not judged when there is nothing to judge against: a model with no
action declaration, or a Language Server's model while some file its analysis
passes reach is not analysed yet (a target may be declared in one of them). A
file outside the passes, or one whose Tier 1 the latest pass failed, is never
analysed, so it does not hold the judgement back.
"""

from __future__ import annotations

import threading
import weakref
from dataclasses import dataclass
from typing import Any, FrozenSet, Iterable, List, Optional, Tuple

from ivy_lsp.core.patterns import MIXER_NAME_RE
from ivy_lsp.infra.utils.name_utils import get_last_component

#: The reason an orphan requirement's entry gives.
ORPHAN_REASON = "No declaration of action '{target}' in the workspace's parsed source"

#: The message of the ``ivy.monitor.orphanedHook`` hint.
ORPHANED_HOOK_MESSAGE = (
    "Monitor targets action '{target}', which no declaration in the workspace's "
    "parsed source names."
)

#: The warning a gaps reply carries when no requirement graph is ready.
NO_GRAPH = (
    "Orphan requirements were not judged: no requirement graph is ready, so no "
    "requirement was read."
)

#: The warning a reply carries when the model holds no action declaration.
NO_DECLARATION = (
    "Orphan requirements were not judged: the semantic model holds no action "
    "declaration to judge a monitor's target against."
)


def window_warning(pending: int) -> str:
    """The warning a reply carries while *pending* files are still to be analysed."""
    files = "file" if pending == 1 else "files"
    verb = "is" if pending == 1 else "are"
    return (
        f"Orphan requirements were not judged: {pending} workspace {files} the "
        f"analysis passes reach {verb} not analysed yet, and a target may be "
        "declared in one of them."
    )


@dataclass(frozen=True)
class OrphanBasis:
    """The declarations an orphan is judged against, or why none is judged.

    Attributes:
        declared: The qualified names of the declared actions.
        not_judged: Why orphans are not judged, or None when they are.
        actions: The model's action declarations, judged or not: what
            ``summary.totalActions`` counts.
        modules: The qualified names of the declared modules.
    """

    declared: FrozenSet[str] = frozenset()
    not_judged: Optional[str] = None
    actions: Tuple[Any, ...] = ()
    modules: FrozenSet[str] = frozenset()

    @property
    def judged(self) -> bool:
        """Whether orphans are judged against :attr:`declared`."""
        return self.not_judged is None

    def is_orphan(self, requirement: Any) -> bool:
        """Whether no declaration names a requirement's target.

        Args:
            requirement: The ``RequirementNode``.

        Returns:
            True for an orphan; never True when orphans are not judged.
        """
        target = requirement.monitor_action
        if not self.judged or not target or target in self.declared:
            return False
        parts = target.split(".")
        if requirement.extraction_tier == "regex":
            if get_last_component(target) in self.declared:
                return False
            if not self.modules.isdisjoint(parts[:-1]):
                return False
        return not any(
            ".".join(parts[:n]) in self.modules for n in range(1, len(parts))
        )


_CACHE: (
    "weakref.WeakKeyDictionary[Any, Tuple[int, Tuple[Tuple[Any, ...], FrozenSet[str]]]]"
) = weakref.WeakKeyDictionary()
_CACHE_LOCK = threading.Lock()
_PENDING: "weakref.WeakKeyDictionary[Any, Tuple[Tuple[Any, int], int]]" = (
    weakref.WeakKeyDictionary()
)


def _declarations(model: Any) -> Tuple[Tuple[Any, ...], FrozenSet[str]]:
    # The model's action declarations, the actions made of monitors' bodies left out,
    # and its modules' names. Read once per model version: the Language Server's
    # diagnostics ask for every file they publish.
    if model is None:
        return (), frozenset()
    from ivy_lsp.core.semantic.nodes import SymbolNode

    version = model.version
    try:
        with _CACHE_LOCK:
            cached = _CACHE.get(model)
    except TypeError:
        cached = None
    if cached is not None and cached[0] == version:
        return cached[1]
    rows = model.get_nodes_by_type(SymbolNode)
    read = (
        tuple(
            node
            for node in rows
            if node.kind == "action" and not MIXER_NAME_RE.match(node.qualified_name)
        ),
        frozenset(node.qualified_name for node in rows if node.kind == "module"),
    )
    try:
        with _CACHE_LOCK:
            _CACHE[model] = (version, read)
    except TypeError:
        pass
    return read


def orphan_basis(model: Any, pending: int = 0) -> OrphanBasis:
    """The basis to judge orphans against in *model*.

    Args:
        model: The semantic model, or None.
        pending: How many files the analysis passes reach are not analysed yet.

    Returns:
        The declared names, or why orphans are not judged.
    """
    actions, modules = _declarations(model)
    if pending > 0:
        return OrphanBasis(not_judged=window_warning(pending), actions=actions)
    declared = frozenset(node.qualified_name for node in actions)
    if not declared:
        return OrphanBasis(not_judged=NO_DECLARATION)
    return OrphanBasis(declared=declared, actions=actions, modules=modules)


def pending_on(pipeline: Any, covered: Iterable[str]) -> int:
    """How many *covered* files a Language Server's passes have still to analyse.

    A file counts until Tier 2, which reads its declarations, has run on it; a
    file whose Tier 1 the latest pass failed does not count.

    Args:
        pipeline: The server's analysis pipeline, or None for a model built
            whole.
        covered: The files the start-up passes cover.

    The count is kept per pipeline while Tier 2's file count and the number of
    covered files stay the same: the diagnostics of every published file ask,
    and reading the record compares each path by its real path (about 150 ms
    over the 738 files of this workspace).

    Returns:
        The count; 0 with no pipeline.
    """
    if pipeline is None:
        return 0
    state = pipeline.get_pipeline_state()
    if state.get("bulkAnalysisRunning"):
        return max(
            1,
            int(state.get("bulkAnalysisTotal", 0))
            - int(state.get("bulkAnalysisCompleted", 0)),
        )
    covered = list(covered)
    key = (state.get("tier2FileCount"), len(covered))
    try:
        with _CACHE_LOCK:
            cached = _PENDING.get(pipeline)
    except TypeError:
        cached = None
    if cached is not None and cached[0] == key:
        return cached[1]
    unanalysed = pipeline.unanalysed_files(covered, 2)
    pending = (
        len(unanalysed) - len(pipeline.failed_files(unanalysed)) if unanalysed else 0
    )
    try:
        with _CACHE_LOCK:
            _PENDING[pipeline] = (key, pending)
    except TypeError:
        pass
    return pending


def orphan_basis_of(model: Any, indexer: Any) -> OrphanBasis:
    """The basis on a Language Server: its model, judged once its passes are done.

    Args:
        model: The server's semantic model, or None.
        indexer: Its workspace indexer (``analysis_pipeline``,
            ``covered_files``), or None for a model built whole.

    Returns:
        The basis.
    """
    pipeline = getattr(indexer, "analysis_pipeline", None)
    covered: List[str] = indexer.covered_files() if pipeline is not None else []
    return orphan_basis(model, pending_on(pipeline, covered))


def pending_in_record(record: dict) -> int:
    """How many files an analysis record names that a pass will still analyse.

    Args:
        record: A ``read_analysis_record`` answer over the workspace's files.

    Returns:
        The unanalysed files less those outside the passes and those whose Tier 1
        failed; every unanalysed file when the bulk pass is turned off.
    """
    unanalysed = list(record.get("unanalysed", []))
    if record.get("pass_off"):
        return len(unanalysed)
    never = set(record.get("outside", [])) | set(record.get("failed", {}))
    return sum(1 for path in unanalysed if path not in never)
