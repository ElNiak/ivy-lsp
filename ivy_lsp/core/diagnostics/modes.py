"""Diagnostic severity modes for Ivy LSP.

The ``diagnostic_mode`` setting names which diagnostics the Language Server shows
its client, by severity:
- **basic**: errors only
- **standard**: errors, warnings and information, no hint
- **strict** (default): everything

The server filters what it pushes and what it answers a pull with. The mode
touches neither what it computes and stores nor what ``ivy_diagnostics`` answers,
so that tool can list a problem the editor does not show.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Set

from lsprotocol import types as lsp

from ivy_lsp.infra.config import get_config


@dataclass(frozen=True)
class DiagnosticMode:
    """A named severity filter for diagnostics."""

    name: str
    description: str
    included_severities: Set[lsp.DiagnosticSeverity]

    def accepts(self, severity: lsp.DiagnosticSeverity) -> bool:
        """Return True if this mode includes the given severity."""
        return severity in self.included_severities

    def shown(self, diagnostics: Iterable[lsp.Diagnostic]) -> List[lsp.Diagnostic]:
        """Return the diagnostics this mode shows, in the order given.

        One that names no severity is kept: a client may read it as an error.

        Args:
            diagnostics: The diagnostics to choose from; left as they are.

        Returns:
            A new list of those the mode shows.
        """
        return [
            diagnostic
            for diagnostic in diagnostics
            if diagnostic.severity is None or self.accepts(diagnostic.severity)
        ]


BASIC_MODE = DiagnosticMode(
    name="basic",
    description="Errors only",
    included_severities={lsp.DiagnosticSeverity.Error},
)

STANDARD_MODE = DiagnosticMode(
    name="standard",
    description="Errors, warnings, and information",
    included_severities={
        lsp.DiagnosticSeverity.Error,
        lsp.DiagnosticSeverity.Warning,
        lsp.DiagnosticSeverity.Information,
    },
)

STRICT_MODE = DiagnosticMode(
    name="strict",
    description="All diagnostics including hints",
    included_severities={
        lsp.DiagnosticSeverity.Error,
        lsp.DiagnosticSeverity.Warning,
        lsp.DiagnosticSeverity.Information,
        lsp.DiagnosticSeverity.Hint,
    },
)

MODES: Dict[str, DiagnosticMode] = {
    "basic": BASIC_MODE,
    "standard": STANDARD_MODE,
    "strict": STRICT_MODE,
}


def get_active_mode() -> DiagnosticMode:
    """Return the active diagnostic mode from the configured ``diagnostic_mode``.

    The configuration's loader reads a name of no mode as ``strict`` and warns
    then, so nothing is logged here, however often a list is filtered.

    Returns:
        The mode of that name, whatever its case.

    Raises:
        KeyError: The configuration was built without its loader and names no
            mode.
    """
    return MODES[get_config().diagnostic_mode.lower()]
