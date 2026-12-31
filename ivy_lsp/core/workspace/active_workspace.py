"""Active workspace state tracking for the Ivy LSP server.

Tracks which protocol workspace (group of layers) is currently "active"
for the session. Replies name that group, include-name collisions are ranked by
it, and it chooses the model ``ivy_rfc`` shows. Calls go to a Language Server,
which reads its scope alone, only while it started with the same one.

Typical usage::

    from ivy_lsp.core.workspace.active_workspace import ActiveWorkspace

    # Set the active workspace from a test file
    ws = ActiveWorkspace.from_test_file(
        test_file="/path/to/quic_tests/test_client.ivy",
        file_to_layer=resolver.file_to_layer,
        workspace_groups=ws_config.workspace_groups,
        workspace_layers=ws_config.workspace_layers,
    )

    # Check whether a file is in scope
    allowed, reason = ws.is_file_allowed(filepath, resolver.file_to_layer)

    # Keep it as this session's own choice, and restore it at a later start
    ws.save(str(selection_file_path(session_id, workspace_root)))
    ws_restored = restore_session_selection(workspace_root, groups, session_id)

Each session keeps its own selection, in :data:`SELECTION_FILE_NAME` at the top
level of its Session folder. A session with no such file has never chosen, and
starts from the starting workspace (:func:`ivy_lsp.infra.config.starting_workspace`)
resolved against the workspace root's groups; with none set, from no workspace.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from ivy_lsp.infra.config import starting_workspace
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.observability.session import resolve_session_log_dir
from ivy_lsp.infra.utils.serialization import write_atomic

logger = get_logger(__name__)

# State file format version — bump when the schema changes in a breaking way.
_STATE_VERSION = 1

#: A session's selection file, at the top level of its Session folder.
SELECTION_FILE_NAME = "workspace.json"

#: The ``set_by`` of a selection taken from the starting workspace: the session
#: has chosen none of its own, and nothing is written for it.
STARTING_WORKSPACE = "starting_workspace"

# Sentinel substring that identifies Ivy stdlib files (always allowed).
_STDLIB_SENTINEL = "ivy/include"


@dataclass
class ActiveWorkspace:
    """State snapshot of the currently active protocol workspace.

    Attributes:
        active_group: Name of the active workspace group (e.g. ``"quic"``).
            ``None`` when no group was found (single-layer fallback or cleared).
        active_layers: Set of layer IDs that are in scope (e.g.
            ``{"quic", "quic_tests"}``).
        active_tests: List of specific test file paths to restrict to.
            Empty means *all tests in the active layers* are in scope.
        granularity: Coarseness of the active scope.
            One of ``"protocol"``, ``"role_pair"``, ``"test"``, or ``"none"``.
        set_by: How the workspace was activated. ``"explicit"`` (a group),
            ``"auto"`` (a test file's scope) and ``"cleared"`` are the
            session's own choice; ``"starting_workspace"`` means it has chosen
            none and took the starting workspace.
        source: For a ``"starting_workspace"`` selection, the name that
            supplied it (``IVY_STARTING_WORKSPACE`` or ``the plugin option
            starting_workspace``), empty when none is set. Never saved.
        note: For a ``"starting_workspace"`` selection that selects nothing,
            why. Never saved.
    """

    active_group: Optional[str]
    active_layers: Set[str]
    active_tests: List[str]
    granularity: str  # "protocol" | "role_pair" | "test" | "none"
    set_by: str  # "explicit" | "auto" | "cleared" | "starting_workspace"
    source: str = ""
    note: str = ""

    # ------------------------------------------------------------------
    # Factory class methods
    # ------------------------------------------------------------------

    @classmethod
    def cleared(cls) -> ActiveWorkspace:
        """Return a no-restriction state (workspace cleared / not set).

        When the workspace is cleared every file passes ``is_file_allowed``.
        """
        return cls(
            active_group=None,
            active_layers=set(),
            active_tests=[],
            granularity="none",
            set_by="cleared",
        )

    @classmethod
    def load(cls, state_file_path: str) -> Optional[ActiveWorkspace]:
        """Load a session's selection from its file.

        A missing file means the session never chose. A file that cannot be
        read (not JSON, not an object, a field of the wrong type) counts the
        same, with a warning naming it; the session's next ``set`` or
        ``clear`` overwrites it. A cleared file loads as :meth:`cleared`: the
        session chose no workspace.

        Args:
            state_file_path: Path to the session's selection file.

        Returns:
            The saved selection, or ``None`` when there is none to restore.
        """
        if not os.path.isfile(state_file_path):
            logger.debug("No workspace selection file at %s", state_file_path)
            return None

        try:
            with open(state_file_path, encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError(f"a JSON {type(data).__name__}, not an object")
            return cls.from_state(data)
        except Exception as exc:
            logger.warning(
                "Workspace selection file %s cannot be read (%s); this session "
                "starts as one that has not chosen, and its next choice "
                "replaces the file",
                state_file_path,
                exc,
            )
            return None

    @classmethod
    def from_state(cls, data: Mapping[str, Any]) -> ActiveWorkspace:
        """Build a selection from its :meth:`state`, as a file or a ``_meta`` holds it.

        Args:
            data: The selection's fields; a missing one reads as a cleared
                selection's.

        Returns:
            The selection.

        Raises:
            TypeError: When a field cannot be read as its type.
        """
        layers = data.get("active_layers", [])
        tests = data.get("active_tests", [])
        if isinstance(layers, str) or isinstance(tests, str):
            raise TypeError("active_layers and active_tests are lists, not strings")
        return cls(
            active_group=data.get("active_group"),
            active_layers=set(layers),
            active_tests=list(tests),
            granularity=data.get("granularity", "none"),
            set_by=data.get("set_by", "cleared"),
        )

    def state(self) -> dict[str, Any]:
        """The selection's fields as :meth:`from_state` reads them back.

        Returns:
            ``active_group``, ``active_layers`` (sorted), ``active_tests``,
            ``granularity`` and ``set_by``.
        """
        return {
            "active_group": self.active_group,
            "active_layers": sorted(self.active_layers),
            "active_tests": list(self.active_tests),
            "granularity": self.granularity,
            "set_by": self.set_by,
        }

    @classmethod
    def from_starting_workspace(
        cls,
        workspace_groups: Mapping[str, List[str]],
        environ: Optional[Mapping[str, str]] = None,
    ) -> ActiveWorkspace:
        """The selection of a session that has chosen none: the starting workspace.

        The value is resolved against the workspace root's own groups. One
        that names no group selects nothing, and a warning names it.

        Args:
            workspace_groups: The workspace root's groups, name to layer ids.
            environ: The environment to read; the process environment if
                omitted.

        Returns:
            A ``"starting_workspace"`` selection carrying its ``source``, and a
            ``note`` when it selects nothing.
        """
        value, source = starting_workspace(environ)
        if not value:
            return cls(
                active_group=None,
                active_layers=set(),
                active_tests=[],
                granularity="none",
                set_by=STARTING_WORKSPACE,
                note=(
                    "No starting workspace is set, so no workspace is selected: "
                    "the plugin option starting_workspace names one for every "
                    "session, IVY_STARTING_WORKSPACE for one launch."
                ),
            )
        if value not in workspace_groups:
            logger.warning(
                "The starting workspace '%s' (from %s) names no group of this "
                "workspace root; starting with no workspace. Groups: %s",
                value,
                source,
                ", ".join(sorted(workspace_groups)) or "(none)",
            )
            return cls(
                active_group=None,
                active_layers=set(),
                active_tests=[],
                granularity="none",
                set_by=STARTING_WORKSPACE,
                source=source,
                note=(
                    f"The starting workspace '{value}' names no group of this "
                    "workspace root, so no workspace is selected."
                ),
            )
        return cls(
            active_group=value,
            active_layers=set(workspace_groups[value]),
            active_tests=[],
            granularity="protocol",
            set_by=STARTING_WORKSPACE,
            source=source,
        )

    @classmethod
    def from_test_file(
        cls,
        test_file: str,
        file_to_layer: Dict[str, str],
        workspace_groups: Dict[str, List[str]],
        workspace_layers: Optional[list] = None,
    ) -> ActiveWorkspace:
        """Derive an :class:`ActiveWorkspace` from a specific test file path.

        Resolution order:

        1. Look up *test_file* in *file_to_layer* to find its layer.
        2. Search *workspace_groups* for a group that contains that layer.
        3. If found: activate all layers in that group.
        4. If NOT found: activate just that layer plus its ``depends_on``
           chain (resolved recursively from *workspace_layers* if provided).
        5. If the test file is not in any layer at all: return :meth:`cleared`
           with a warning.

        Args:
            test_file: Absolute path to the Ivy test file.
            file_to_layer: Mapping of absolute file path → layer ID.
            workspace_groups: Mapping of group name → list of layer IDs.
            workspace_layers: Optional list of
                :class:`~ivy_lsp.core.workspace.detection.WorkspaceLayer` objects
                used to resolve ``depends_on`` chains during fallback.

        Returns:
            An :class:`ActiveWorkspace` scoped to the relevant group or layer.
        """
        # Step 1: find which layer this file belongs to
        layer_id = file_to_layer.get(test_file) or file_to_layer.get(
            os.path.realpath(test_file)
        )
        if layer_id is None:
            logger.warning(
                "Test file %s is not tracked in any workspace layer; "
                "returning cleared workspace.",
                test_file,
            )
            return cls.cleared()

        # Step 2: find a workspace group that contains this layer
        matching_group: Optional[str] = None
        for group_name, group_layers in workspace_groups.items():
            if layer_id in group_layers:
                matching_group = group_name
                break

        if matching_group is not None:
            # Step 3: activate the entire group
            group_layers_set = set(workspace_groups[matching_group])
            return cls(
                active_group=matching_group,
                active_layers=group_layers_set,
                active_tests=[test_file],
                granularity="test",
                set_by="auto",
            )

        # Step 4: fallback — activate just this layer + depends_on chain
        logger.warning(
            "Layer '%s' (from test file %s) is not part of any workspace group. "
            "Falling back to single-layer workspace with dependency chain.",
            layer_id,
            test_file,
        )
        fallback_layers = _resolve_layer_with_deps(layer_id, workspace_layers)
        return cls(
            active_group=None,
            active_layers=fallback_layers,
            active_tests=[test_file],
            granularity="test",
            set_by="auto",
        )

    # ------------------------------------------------------------------
    # Query methods
    # ------------------------------------------------------------------

    def is_set(self) -> bool:
        """Return ``True`` when there is an active workspace restriction.

        A workspace is *set* when both conditions hold:

        - ``granularity`` is not ``"none"``
        - ``active_layers`` is non-empty
        """
        return self.granularity != "none" and len(self.active_layers) > 0

    def is_file_allowed(
        self,
        filepath: str,
        file_to_layer: Dict[str, str],
        scope_views: Optional[object] = None,  # reserved, unused currently
    ) -> Tuple[bool, str]:
        """Decide whether *filepath* is in scope for the active workspace.

        Decision table:

        +-------------------------------+----------+------------------------+
        | Condition                     | Result   | Reason                 |
        +===============================+==========+========================+
        | Workspace not set (cleared)   | True     | ``""``                 |
        +-------------------------------+----------+------------------------+
        | Path contains ``ivy/include`` | True     | ``"stdlib"``           |
        +-------------------------------+----------+------------------------+
        | File's layer ∈ active_layers  | True     | ``"in layer <layer>"`` |
        +-------------------------------+----------+------------------------+
        | File's layer ∉ active_layers  | False    | descriptive message    |
        +-------------------------------+----------+------------------------+
        | File not in file_to_layer     | True     | ``"unlayered"``        |
        +-------------------------------+----------+------------------------+

        Args:
            filepath: Absolute path to the file being checked.
            file_to_layer: Mapping of absolute file path → layer ID (from
                the include resolver).
            scope_views: Reserved for future scope view integration (unused).

        Returns:
            A ``(allowed, reason)`` tuple where *reason* is a human-readable
            string explaining the decision.
        """
        # Not set: everything is allowed
        if not self.is_set():
            return (True, "")

        # Stdlib files (ivy/include) are always allowed regardless of scope
        if _STDLIB_SENTINEL in filepath:
            return (True, "stdlib")

        # Look up file's layer
        layer = file_to_layer.get(filepath) or file_to_layer.get(
            os.path.realpath(filepath)
        )

        if layer is None:
            # File not tracked in any layer — fail-open for unknown files
            return (True, "unlayered")

        if layer in self.active_layers:
            return (True, f"in layer {layer}")

        # Layer is known but not in active workspace
        return (
            False,
            f"layer '{layer}' is not in active workspace '{self.active_group}' "
            f"(active layers: {sorted(self.active_layers)})",
        )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, state_file_path: str) -> None:
        """Write the current workspace state to a JSON file.

        The state file can be loaded back with :meth:`load`.

        Args:
            state_file_path: Destination path for the state JSON file.

        Raises:
            OSError: If the file cannot be written.
        """
        data = {
            "version": _STATE_VERSION,
            **self.state(),
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        }
        write_atomic(state_file_path, json.dumps(data, indent=2))

        logger.debug("Workspace state saved to %s", state_file_path)


@dataclass(frozen=True)
class ScopeProjection:
    """Frozen query-time filter for workspace layer visibility.

    Unlike :class:`ActiveWorkspace` (which manages mutable session state),
    ``ScopeProjection`` is a lightweight, immutable snapshot used by query
    paths to filter results based on which layers are currently active.

    Attributes:
        active_layers: The set of layer IDs considered "in scope".
            An empty frozenset means *no restriction* (everything visible).
        file_to_layer: Mapping of file path to its owning layer ID.
    """

    active_layers: frozenset
    file_to_layer: dict

    def is_visible(self, filepath: str) -> bool:
        """Return ``True`` if *filepath* should be included in query results.

        Decision rules:

        * If ``active_layers`` is empty, every file is visible (no restriction).
        * If *filepath* is not present in ``file_to_layer``, it is visible
          (unknown files are included by default).
        * Otherwise, the file is visible only when its layer is in
          ``active_layers``.
        """
        if not self.active_layers:
            return True  # no restriction
        layer = self.file_to_layer.get(filepath)
        if layer is None:
            return True  # unknown files are visible by default
        return layer in self.active_layers


# ---------------------------------------------------------------------------
# A session's own selection
# ---------------------------------------------------------------------------


def selection_file_path(session_id: str, workspace_root: str) -> Path:
    """Where a session's selection file is: the top level of its Session folder.

    Args:
        session_id: The session the selection belongs to.
        workspace_root: The workspace root the server runs under.

    Returns:
        ``<Session folder>/workspace.json``, the folder found as every other
        per-session file's is (``IVY_OBSERVABILITY_DIR``, else the root's
        ``.observability``).
    """
    folder = resolve_session_log_dir(session_id, workspace_root=workspace_root)
    return folder / SELECTION_FILE_NAME


def restore_session_selection(
    workspace_root: str,
    workspace_groups: Mapping[str, List[str]],
    session_id: Optional[str],
    environ: Optional[Mapping[str, str]] = None,
) -> ActiveWorkspace:
    """The selection a server starts with: its session's, else the starting workspace.

    The session's own file is read when there is one, a cleared one
    included. A session with no file has never chosen and takes the
    starting workspace. With no session resolved there is no file to read,
    so the starting workspace is taken too; a choice made later is then
    kept in memory only.

    Args:
        workspace_root: The workspace root the server runs under.
        workspace_groups: The root's groups, name to layer ids.
        session_id: The session this process serves, or ``None``.
        environ: The environment the starting workspace is read from; the
            process environment if omitted.

    Returns:
        The selection to apply.
    """
    if session_id:
        saved = ActiveWorkspace.load(
            str(selection_file_path(session_id, workspace_root))
        )
        if saved is not None:
            return saved
    return ActiveWorkspace.from_starting_workspace(workspace_groups, environ)


def selection_at_start(ws: ActiveWorkspace, session_id: Optional[str]) -> str:
    """The line a server logs for the selection it took at its start.

    Worded apart from the launchers' ``Starting workspace: …`` line, which
    says what a launch was handed; this says what the server took, and why.

    Args:
        ws: The selection :func:`restore_session_selection` returned.
        session_id: The session this process serves, or ``None``.

    Returns:
        One line of prose.
    """
    if ws.is_set():
        what = ws.active_group or ", ".join(sorted(ws.active_layers))
    else:
        what = "none"
    if ws.set_by != STARTING_WORKSPACE:
        line = f"Workspace selection at start: {what}, this session's own choice"
    elif ws.is_set():
        line = (
            f"Workspace selection at start: {what}, the starting workspace from "
            f"{ws.source}; this session has chosen none"
        )
    else:
        line = f"Workspace selection at start: none. {ws.note}"
    if not session_id:
        line += " No session resolved, so a choice made now is kept in memory only."
    return line


def selection_summary(ws: Optional[ActiveWorkspace]) -> Dict[str, Any]:
    """What a selection holds in scope, as a host states it and a caller compares it.

    The layers in scope are the selection's layers when it is set, else none:
    a server holding no workspace analyses every file. The group's name is
    stated beside them; tests, granularity and ``set_by`` change no scope and
    are left out.

    Args:
        ws: The selection, or ``None`` for no workspace.

    Returns:
        ``{"group": <name or None>, "layers": [<sorted layer ids>]}``; empty
        layers mean no workspace.
    """
    if ws is None or not ws.is_set():
        return {"group": None, "layers": []}
    return {"group": ws.active_group, "layers": sorted(ws.active_layers)}


def describe_selection(summary: Mapping[str, Any]) -> str:
    """A stated selection in words: its group, else its layers, else ``none``.

    Args:
        summary: A :func:`selection_summary` value.

    Returns:
        One short phrase for a log line.
    """
    layers = summary.get("layers") or []
    if not layers:
        return "none"
    group = summary.get("group")
    return str(group) if group else ", ".join(str(layer) for layer in layers)


# ---------------------------------------------------------------------------
# Module-private helpers
# ---------------------------------------------------------------------------


def _resolve_layer_with_deps(
    layer_id: str,
    workspace_layers: Optional[list],
) -> Set[str]:
    """Collect *layer_id* and all of its transitive ``depends_on`` layers.

    Performs a BFS/iterative resolution over the ``depends_on`` field of each
    :class:`~ivy_lsp.core.workspace.detection.WorkspaceLayer`.

    Args:
        layer_id: The seed layer to start from.
        workspace_layers: List of WorkspaceLayer objects (may be ``None``).

    Returns:
        A set of layer IDs including *layer_id* and all its dependencies.
    """
    result: Set[str] = {layer_id}

    if not workspace_layers:
        return result

    # Build a quick lookup map
    layer_map: Dict[str, list] = {
        getattr(layer, "id", ""): getattr(layer, "depends_on", [])
        for layer in workspace_layers
    }

    # BFS over depends_on
    queue = list(layer_map.get(layer_id, []))
    visited: Set[str] = {layer_id}

    while queue:
        dep = queue.pop(0)
        if dep in visited:
            continue
        visited.add(dep)
        result.add(dep)
        queue.extend(layer_map.get(dep, []))

    return result
