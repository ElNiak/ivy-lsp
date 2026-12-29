"""The engine code this server runs, as the plugin's launcher handed it.

The launcher starts every Ivy server from an engine snapshot (an export of the
engine checkout's commit), or from the live engine tree by choice or after a
failed export, and hands it four environment variables:

* ``IVY_ENGINE_MODE``: ``pinned``, ``live-optin`` or ``live-fallback``;
* ``IVY_ENGINE_COMMIT``: the full commit id, unset in a live mode when git did
  not answer or the folder is not the top of its own work tree;
* ``IVY_ENGINE_UNCOMMITTED``: the line count of uncommitted engine files (in
  ``pinned`` the files not running, in a live mode the files running), or
  ``unknown``;
* ``IVY_ENGINE_SNAPSHOT_ERROR``: why the export failed, in ``live-fallback``.

A server started any other way (by hand, a published release) is handed none
of them and says it was not told. It reports only what it was handed and runs
no git for it, so it never states a commit it neither received nor read.
"""

from __future__ import annotations

import functools
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ivy_lsp.mcp.client import HostEngine

#: The token the start-up line carries; the plugin finds the line by it.
ENGINE_TOKEN = "[ENGINE]"

#: The engine snapshot: an export of the engine checkout's commit.
PINNED = "pinned"
#: The live engine tree, by choice.
LIVE_OPTIN = "live-optin"
#: The live engine tree, after a failed snapshot export.
LIVE_FALLBACK = "live-fallback"

#: The modes the launcher hands.
ENGINE_MODES = (PINNED, LIVE_OPTIN, LIVE_FALLBACK)

_MODE_ENV = "IVY_ENGINE_MODE"
_COMMIT_ENV = "IVY_ENGINE_COMMIT"
_UNCOMMITTED_ENV = "IVY_ENGINE_UNCOMMITTED"
_SNAPSHOT_ERROR_ENV = "IVY_ENGINE_SNAPSHOT_ERROR"

_LIVE_MODES = tuple(mode for mode in ENGINE_MODES if mode != PINNED)
_DIGITS = re.compile(r"[0-9]+")


def _uncommitted(value: str | None) -> int | str | None:
    """An uncommitted count as handed: all digits an int, else the text, or None."""
    if value is None:
        return None
    if _DIGITS.fullmatch(value):
        return int(value)
    return value


@dataclass(frozen=True)
class EngineCode:
    """The engine code a server was told it runs.

    Attributes:
        told: Whether the launcher handed an engine mode.
        mode: The mode as handed; ``None`` when not told.
        commit: The full commit id; ``None`` when not handed or not told.
        uncommitted: The uncommitted engine files' line count, ``"unknown"``,
            any other text as handed, or ``None`` when not handed or not told.
        snapshot_error: Why the snapshot export failed; ``None`` when not
            handed or not told.
    """

    told: bool
    mode: str | None
    commit: str | None
    uncommitted: int | str | None
    snapshot_error: str | None

    @classmethod
    def from_environ(cls, environ: Mapping[str, str] | None = None) -> EngineCode:
        """Read the engine variables the launcher handed.

        Each value is stripped, and one that is then empty is unset. Without a
        mode the server was not told, and every other variable is ignored.

        Args:
            environ: The environment to read; the process environment if omitted.

        Returns:
            The engine code as handed.
        """
        source = os.environ if environ is None else environ

        def _value(name: str) -> str | None:
            value = source.get(name, "").strip()
            return value or None

        mode = _value(_MODE_ENV)
        if mode is None:
            return cls(False, None, None, None, None)
        return cls(
            True,
            mode,
            _value(_COMMIT_ENV),
            _uncommitted(_value(_UNCOMMITTED_ENV)),
            _value(_SNAPSHOT_ERROR_ENV),
        )

    def as_dict(self) -> dict[str, Any]:
        """The report a reader parses: the start-up line's data and ``/health``.

        Returns:
            ``{"told": False}`` when not told; else ``told``, ``mode``,
            ``commit`` and ``uncommitted``, then ``snapshot_error`` when one
            was handed.
        """
        if not self.told:
            return {"told": False}
        report: dict[str, Any] = {
            "told": True,
            "mode": self.mode,
            "commit": self.commit,
            "uncommitted": self.uncommitted,
        }
        if self.snapshot_error is not None:
            report["snapshot_error"] = self.snapshot_error
        return report

    def startup_message(self) -> str:
        """The one start-up line that says which engine code this server runs.

        Returns:
            The line, starting with :data:`ENGINE_TOKEN`.
        """
        if not self.told:
            return (
                f"{ENGINE_TOKEN} This server was not told which engine code it "
                "runs: it started without the launcher's engine variables (by "
                "hand, or a published release)"
            )
        commit = self.commit if self.commit is not None else "an unknown commit"
        count = "not reported" if self.uncommitted is None else str(self.uncommitted)
        if self.mode == PINNED:
            return (
                f"{ENGINE_TOKEN} This server runs engine commit {commit} (pinned: "
                f"the engine snapshot); uncommitted engine files not running: "
                f"{count}"
            )
        if self.mode == LIVE_OPTIN:
            return (
                f"{ENGINE_TOKEN} This server runs the live engine tree by choice "
                f"(IVY_ENGINE_LIVE) at {commit}; uncommitted engine files "
                f"running: {count}"
            )
        if self.mode == LIVE_FALLBACK:
            error = (
                self.snapshot_error
                if self.snapshot_error is not None
                else "reason not reported"
            )
            return (
                f"{ENGINE_TOKEN} This server runs the live engine tree after a "
                f"failed snapshot export ({error}) at {commit}; uncommitted "
                f"engine files running: {count}"
            )
        return (
            f"{ENGINE_TOKEN} This server was told an unrecognised engine mode "
            f"'{self.mode}' at {commit}; uncommitted engine files: {count}"
        )


@functools.lru_cache(maxsize=1)
def running_engine() -> EngineCode:
    """This process's engine code, read once from its environment and kept.

    Returns:
        The engine code the launcher handed this process.
    """
    return EngineCode.from_environ()


def _runs_uncommitted_live(mode: Any, uncommitted: Any) -> bool:
    """Whether a side runs live with uncommitted engine files, or may.

    Only a reported count of 0 rules them out: a count that is ``unknown``,
    not reported, or not a whole number may hide running files.
    """
    if mode not in _LIVE_MODES:
        return False
    reported_zero = (
        isinstance(uncommitted, int)
        and not isinstance(uncommitted, bool)
        and uncommitted == 0
    )
    return not reported_zero


def _comparison(
    own: EngineCode,
    route: tuple[int, str] | None,
    host: HostEngine | None,
) -> str:
    """Whether this server and the Language Server run the same engine commit."""
    if route is None:
        return "cannot compare: no Language Server holds this session's route"
    if host is None or not host.reported:
        return (
            "cannot compare: the Language Server's /health does not report its engine"
        )
    if host.engine is None:
        return "cannot compare: the Language Server's engine report cannot be read"
    if not own.told:
        return "cannot compare: this server was not told its engine"
    if not host.engine.get("told"):
        return "cannot compare: the Language Server was not told its engine"
    if own.commit is None:
        return "cannot compare: this server's commit is unknown"
    host_commit = host.engine.get("commit")
    if not isinstance(host_commit, str):
        return "cannot compare: the Language Server's commit is unknown"
    return "same commit" if own.commit == host_commit else "different commits"


def ivy_status_engine(
    own: EngineCode,
    route: tuple[int, str] | None,
    host: HostEngine | None,
) -> dict:
    """The ``engine`` section of ``ivy_status``.

    It states this answering server's engine code, the Language Server's that
    holds this session's route, and whether the two run the same commit. Same
    is never stated when either side is unknown, not told or not reported.

    Args:
        own: This answering server's engine code.
        route: The held sidecar route, ``(port, rule)``; ``None`` when none is
            held.
        host: What the held route's host reported in its ``/health``; ``None``
            when there is no record of it.

    Returns:
        ``own.as_dict()``'s keys, then ``language_server`` (``None`` with no
        route, else ``{"route", "port", "reported", "engine"}``),
        ``comparison``, and ``note`` when a compared side runs live with
        uncommitted engine files the commit comparison does not cover, or
        may: any count but a reported 0.
    """
    section: dict[str, Any] = own.as_dict()
    section["language_server"] = (
        None
        if route is None
        else {
            "route": route[1],
            "port": route[0],
            "reported": host is not None and host.reported,
            # A copy: the caller may change the section, never the host record.
            "engine": (
                dict(host.engine)
                if host is not None and host.engine is not None
                else None
            ),
        }
    )
    comparison = _comparison(own, route, host)
    section["comparison"] = comparison
    if comparison in ("same commit", "different commits") and host is not None:
        host_engine = host.engine or {}
        own_live = _runs_uncommitted_live(own.mode, own.uncommitted)
        host_live = _runs_uncommitted_live(
            host_engine.get("mode"), host_engine.get("uncommitted")
        )
        if own_live or host_live:
            who = (
                "both"
                if own_live and host_live
                else "this server" if own_live else "the Language Server"
            )
            section["note"] = (
                "the commit comparison does not cover uncommitted engine files "
                f"running live on {who}"
            )
    return section
