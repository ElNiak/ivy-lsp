"""A protocol's state folder: its active workflow and its workflow journal."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import yaml


def journal_state_dir(tmp_path: Path, protocol: str = "bgp") -> str:
    """Make the ``.panther-ivy`` folder of *protocol*.

    Args:
        tmp_path: The workspace root.
        protocol: The protocol's folder name.

    Returns:
        The folder's path.
    """
    state = tmp_path / "protocol-testing" / protocol / ".panther-ivy"
    state.mkdir(parents=True)
    return str(state)


@dataclass
class JournalContext:
    """The part of a ToolContext that the verify journal reads.

    The one for ``ivy_workflow_state`` is ``MockToolContext`` in
    ``tests/helpers/workflow_state_tool.py``.

    Attributes:
        root: The workspace root.
        active_workspace: The active workspace; None when none is set.
        include_resolver: The include resolver, a mock.
    """

    root: str
    active_workspace: Any = None
    include_resolver: Any = field(default_factory=MagicMock)


def activate_workflow(
    state_path: str, workflow: str = "refine", phase: str = "verify"
) -> None:
    """Mark *workflow* as the active one, in *phase*.

    Args:
        state_path: The protocol's state folder.
        workflow: The workflow's name.
        phase: Its phase.
    """
    with open(os.path.join(state_path, "active-workflow"), "w") as f:
        yaml.safe_dump({"workflow": workflow, "phase": phase}, f)


def journal_entries(state_path: str) -> list[dict]:
    """Read the workflow journal.

    Args:
        state_path: The protocol's state folder.

    Returns:
        The journal's rows; empty when there is no journal.
    """
    path = os.path.join(state_path, "workflow-journal.yaml")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return yaml.safe_load(f) or []
