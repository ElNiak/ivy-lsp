"""Environment detection utilities for native Ivy compilation."""

from __future__ import annotations

import dataclasses
import functools
import importlib.util
import os
import subprocess
import sys
from dataclasses import dataclass
from typing import Optional

from ivy_lsp.infra.config import get_config
from ivy_lsp.infra.observability import get_logger

logger = get_logger(__name__)


@functools.lru_cache(maxsize=1)
def detect_z3_dir() -> Optional[str]:
    """Detect the Z3 installation directory for native compilation.

    Checks in order:
    1. Z3DIR environment variable
    2. Homebrew prefix on macOS (brew --prefix z3)
    3. /usr/local/include/z3++.h
    4. /usr/include/z3++.h

    Returns:
        Path to the Z3 installation root, or None if not found.
    """
    z3dir = os.environ.get("Z3DIR")
    if z3dir and os.path.isdir(z3dir):
        return z3dir

    if sys.platform == "darwin":
        try:
            result = subprocess.run(
                ["brew", "--prefix", "z3"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0:
                brew_path = result.stdout.strip()
                if brew_path and os.path.isdir(brew_path):
                    return brew_path
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

    for prefix in ("/usr/local", "/usr"):
        if os.path.isfile(os.path.join(prefix, "include", "z3++.h")):
            return prefix

    return None


def ivy_stdlib_dir() -> Optional[str]:
    """Return Ivy's own answer for its standard library include directory.

    Returns:
        Absolute path to the stdlib include directory, or None (with a WARNING
        naming the exception) when Ivy cannot say.
    """
    # Ask Ivy, rather than deriving the path from `ivy.__file__`: under an
    # editable install `ivy` resolves as a PEP 420 namespace package whose
    # `__file__` is None and whose `__path__` holds only generated parser
    # tables, so deriving the path yields TypeError and finds no stdlib.
    # Not cached, and reached on every stdlib miss in production: the
    # resolvers `lsp/index_builder.py` builds (`_create_protocol_resolver`)
    # pass no `ivy_include_path`, so each include that misses the same
    # directory, the layers, the flat staging tree and the workspace root lands
    # here, as does any resolver whose workspace marker declares no
    # `standard_library`. Each
    # miss costs one lookup (Ivy lists its include directory and picks the
    # one for its current language version), and nothing is logged while Ivy
    # can answer.
    try:
        import ivy.ivy_utils as iu

        return iu.get_std_include_dir()
    except Exception as exc:
        logger.warning(
            "Ivy could not report its standard library directory: %s: %s",
            type(exc).__name__,
            exc,
        )
        return None


# ---------------------------------------------------------------------------
# Which Ivy this process imported (Engine Landing 19)
# ---------------------------------------------------------------------------


def ivy_entry_origin(module: str) -> str | None:
    """Return the file an Ivy entry module ``ivy.<module>`` would load from.

    Located with :func:`importlib.util.find_spec`, which imports the ``ivy``
    package but not ``ivy.<module>`` itself: importing ``ivy.ivy_check``
    registers Ivy's parameters, so the entry module is found, never run.
    ``ivy.__spec__.origin`` and ``ivy.__file__`` cannot stand in for this:
    both are None when ``ivy`` is a PEP 420 namespace package, as it is in
    production.

    Args:
        module: The entry module's name inside the ``ivy`` package, e.g.
            ``"ivy_check"``.

    Returns:
        The module's origin path, or None when ``ivy`` is not importable
        (``ModuleNotFoundError``) or has no such module. A missing module
        other than ``ivy`` or ``ivy.<module>`` (a dependency ``ivy`` imports)
        also yields None, with a WARNING naming it.

    Raises:
        Exception: Any other error importing the ``ivy`` package (a broken
            ``ivy/__init__.py``) propagates to the caller.
    """
    try:
        spec = importlib.util.find_spec(f"ivy.{module}")
    except ModuleNotFoundError as exc:
        if exc.name in ("ivy", f"ivy.{module}"):
            logger.debug("ivy.%s is not importable: %s", module, exc)
        else:
            # Ivy is there, but a module its package imports is not: a broken
            # dependency, not an absent Ivy.
            logger.warning(
                "ivy.%s is not importable: the ivy package needs the missing "
                "module %s (%s)",
                module,
                exc.name,
                exc,
            )
        return None
    if spec is None:
        return None
    return spec.origin


def ivy_entry_importable(module: str) -> bool:
    """Return whether ``ivy.<module>`` is importable by this interpreter.

    The Ivy runners launch ``sys.executable -c "from ivy.<module> import ..."``,
    so this, not a console script on PATH, decides whether a tool can run.
    Never raises.

    Args:
        module: The entry module's name inside the ``ivy`` package, e.g.
            ``"ivy_check"``.

    Returns:
        True when :func:`ivy_entry_origin` finds the module. Any error it
        raises (a broken ``ivy`` package) reads as False, with a WARNING naming
        the module and the error.
    """
    try:
        return ivy_entry_origin(module) is not None
    except Exception as exc:
        logger.warning(
            "Could not tell whether ivy.%s is importable: %s: %s",
            module,
            type(exc).__name__,
            exc,
        )
        return False


@dataclass(frozen=True)
class IvyInstall:
    """Which Ivy one process imported, and whether it is the canonical copy.

    Attributes:
        origin: Where ``ivy.ivy_check`` loads from (:func:`ivy_entry_origin`).
        stdlib: Ivy's standard library directory (:func:`ivy_stdlib_dir`).
        canonical_root: The ``ivy/`` package directory the imported Ivy must
            lie under (:func:`canonical_ivy_root`, or the root a parent handed
            down).
        match: True when *origin* lies under *canonical_root*, both resolved
            through symlinks; False when it does not; None when either is
            unknown.
        process: The recording process: ``"mcp"``, ``"lsp"``,
            ``"index_worker"`` or ``"compile_worker"``.
    """

    origin: str | None
    stdlib: str | None
    canonical_root: str | None
    match: bool | None
    process: str

    def as_dict(self) -> dict:
        """Return the five fields as a JSON-safe dict.

        Returns:
            ``origin``, ``stdlib``, ``canonical_root``, ``match`` and
            ``process``, each a string, a bool or None.
        """
        return dataclasses.asdict(self)

    def mismatch_message(self) -> str:
        """Return a one-line description of the mismatch this record shows.

        Meaningful when :attr:`match` is False.

        Returns:
            One line naming the process, the origin and the canonical root.
        """
        return (
            f"Ivy install mismatch in the {self.process} process: ivy.ivy_check "
            f"loads from {self.origin}, which is not under the canonical root "
            f"{self.canonical_root}"
        )


def canonical_ivy_root(workspace_root: str | None, origin: str | None) -> str | None:
    """Return the ``ivy/`` package directory the imported Ivy must lie under.

    The first that applies: the configured ``ivy_install.canonical_root``
    (``IVY_CANONICAL_ROOT``), which names an ``ivy/`` package directory, made
    absolute; the ``ivy/`` directory of the workspace's panther_ivy directory
    when the workspace is a PANTHER checkout
    (:func:`~ivy_lsp.core.workspace.detection.panther_ivy_dir`: *workspace_root*
    itself, or its ``panther/plugins/services/testers/panther_ivy``), so a copy
    of Ivy installed anywhere else in the checkout, such as a submodule's own
    virtual environment, does not match; otherwise the ``ivy/`` package
    directory holding *origin*, so outside PANTHER the check holds by
    construction.

    Args:
        workspace_root: The process's workspace root, or None.
        origin: Where ``ivy.ivy_check`` loads from, or None.

    Returns:
        The canonical root, or None when none of the three applies.
    """
    # Imported here: the workspace package imports the include resolver,
    # which imports this module.
    from ivy_lsp.core.workspace.detection import panther_ivy_dir

    configured = get_config().ivy_install.canonical_root
    if configured:
        # Absolute, so the workers that inherit it never resolve it against
        # their own working directory.
        return os.path.abspath(os.path.expanduser(configured))
    panther_ivy = panther_ivy_dir(workspace_root) if workspace_root else None
    if panther_ivy is not None:
        return os.path.join(panther_ivy, "ivy")
    if origin:
        return os.path.dirname(origin)
    return None


def _origin_under_root(origin: str | None, root: str | None) -> bool | None:
    """Tri-state: is *origin* under *root*, both resolved through symlinks."""
    if origin is None or root is None:
        return None
    real_root = os.path.realpath(root)
    return os.path.commonpath([os.path.realpath(origin), real_root]) == real_root


def detect_ivy_install(
    process: str,
    workspace_root: str | None = None,
    canonical_root: str | None = None,
) -> IvyInstall:
    """Detect which Ivy this process imported and compare it with the canonical root.

    Logs a WARNING naming both paths when the origin is not under the root.
    Never raises: a detection failure is logged at WARNING with its context and
    yields a record whose undetermined fields are None and whose ``match`` is
    None.

    Args:
        process: The recording process (see :attr:`IvyInstall.process`).
        workspace_root: The process's workspace root, used only to compute the
            canonical root when *canonical_root* is not given.
        canonical_root: The canonical root, used as-is when given (the workers
            receive their parent's); otherwise :func:`canonical_ivy_root`.

    Returns:
        The detected :class:`IvyInstall`.
    """
    origin: str | None = None
    stdlib: str | None = None
    root = canonical_root
    try:
        origin = ivy_entry_origin("ivy_check")
        stdlib = ivy_stdlib_dir()
        if root is None:
            root = canonical_ivy_root(workspace_root, origin)
        match = _origin_under_root(origin, root)
    except Exception as exc:
        logger.warning(
            "Ivy install detection failed in the %s process (workspace_root=%s, "
            "origin=%s, canonical_root=%s): %s: %s",
            process,
            workspace_root,
            origin,
            root,
            type(exc).__name__,
            exc,
        )
        return IvyInstall(
            origin=origin,
            stdlib=stdlib,
            canonical_root=root,
            match=None,
            process=process,
        )
    install = IvyInstall(
        origin=origin,
        stdlib=stdlib,
        canonical_root=root,
        match=match,
        process=process,
    )
    if match is False:
        logger.warning("%s", install.mismatch_message())
    return install


# This process's record: the last one record_ivy_install made, or None.
_recorded_install: IvyInstall | None = None


def record_ivy_install(
    process: str,
    workspace_root: str | None = None,
    canonical_root: str | None = None,
) -> IvyInstall:
    """Detect this process's Ivy install and store it as the process's record.

    Never raises (see :func:`detect_ivy_install`).

    Args:
        process: The recording process (see :attr:`IvyInstall.process`).
        workspace_root: The process's workspace root, or None.
        canonical_root: The canonical root to use as-is, or None to compute it.

    Returns:
        The stored :class:`IvyInstall`.
    """
    global _recorded_install
    install = detect_ivy_install(
        process, workspace_root=workspace_root, canonical_root=canonical_root
    )
    _recorded_install = install
    logger.info("Ivy install recorded: %s", install.as_dict())
    return install


def recorded_ivy_install() -> IvyInstall | None:
    """Return this process's Ivy install record.

    Returns:
        The record :func:`record_ivy_install` stored, or None when this
        process has not recorded one.
    """
    return _recorded_install


def reset_ivy_install_record() -> None:
    """Forget this process's Ivy install record (for tests).

    Until :func:`record_ivy_install` stores another one,
    :func:`recorded_ivy_install` answers None.
    """
    global _recorded_install
    _recorded_install = None


def canonical_root_for_workers(workspace_root: str | None = None) -> str | None:
    """Return the canonical root a parent hands to the workers it spawns.

    Never raises: a failure to compute it is logged at WARNING and yields None,
    which leaves each worker to compute its own.

    Args:
        workspace_root: The spawning component's own workspace root, used only
            when this process has no record.

    Returns:
        The recorded canonical root when this process has a record; otherwise
        the one :func:`canonical_ivy_root` computes for *workspace_root*.
    """
    recorded = _recorded_install
    if recorded is not None:
        return recorded.canonical_root
    try:
        return canonical_ivy_root(workspace_root, ivy_entry_origin("ivy_check"))
    except Exception as exc:
        logger.warning(
            "Could not compute the canonical Ivy root to hand to workers "
            "(workspace_root=%s): %s: %s",
            workspace_root,
            type(exc).__name__,
            exc,
        )
        return None
