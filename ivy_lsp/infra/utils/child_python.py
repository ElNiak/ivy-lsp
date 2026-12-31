"""What the engine's own Python processes take their code from.

The engine starts Python in the folder of a model, or in the folder that the server
was started in, and either can lie in a workspace that someone else wrote. Python looks
for a module in the current folder first when it is started with ``-c`` or ``-m``, and
Z3's package looks there first for its library. So a file ``signal.py`` or
``libz3.so`` in such a folder would run. Here is what keeps it out:

- Every process that the engine starts gets ``PYTHONSAFEPATH`` in its environment,
  which Python knows since 3.11, and no empty entry in ``PYTHONPATH``, which stands
  for the current folder. The Python processes that a child starts inherit both.
- Z3 is told where its library is.
- The server itself drops the folder that it was started in from ``sys.path``, which
  its worker processes take over.

What is imported before :func:`leave_the_start_folder` runs is beyond the engine: only
the command that starts the server decides on it (``ivy_lsp``, or ``python -P -m
ivy_lsp``).
"""

from __future__ import annotations

import builtins
import importlib.util
import os
import sys
from typing import Mapping

_SAFE_PATH = "PYTHONSAFEPATH"
_PYTHONPATH = "PYTHONPATH"


def child_environment(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return the environment in which a child imports nothing from its folder.

    Args:
        env: The environment meant for the child; None for this process's own.

    Returns:
        A copy with ``PYTHONSAFEPATH`` set. A relative entry of ``PYTHONPATH`` is
        written from this process's folder, where the user meant it. An empty one is
        dropped, and so is a relative one when that folder is gone.
    """
    child = dict(os.environ if env is None else env)
    child[_SAFE_PATH] = "1"
    if _PYTHONPATH in child:
        entries = child[_PYTHONPATH].split(os.pathsep)
        child[_PYTHONPATH] = os.pathsep.join(filter(None, map(_written_out, entries)))
    return child


def _written_out(entry: str) -> str:
    """Write an entry of a path from the current folder; "" when it names nothing."""
    try:
        return entry and os.path.abspath(entry)
    except OSError:
        return ""  # The current folder is gone.


def before_workers_start() -> None:
    """Set for this process what :func:`child_environment` sets for a child.

    To be called before a ``multiprocessing`` child or a pool of them is made: such a
    child takes over this process's environment and cannot be given another.
    """
    os.environ.update(child_environment())


def leave_the_start_folder() -> None:
    """Take no more modules from the folder that this server was started in.

    ``python -m ivy_lsp`` puts that folder first in ``sys.path``, and the server's
    later imports and its workers would look there. It stays when the engine itself
    was loaded from it, as in a checkout of the engine.
    """
    before_workers_start()
    _drop_the_start_folder()
    # Looked for along ``sys.path``, so only now.
    use_the_library_of_z3s_package()


def _drop_the_start_folder() -> None:
    if sys.flags.safe_path or not sys.path:
        return
    try:
        start = os.path.realpath(os.getcwd())
    except OSError:
        return  # The folder is gone, and nothing can be imported from it.
    package = os.path.dirname(os.path.realpath(__file__))
    engine = os.path.normpath(os.path.join(package, *[os.pardir] * 3))
    if os.path.realpath(sys.path[0]) == start != engine:
        del sys.path[0]


def use_the_library_of_z3s_package() -> None:
    """Have Z3's package load its own library, not one of the current folder."""
    folders = _folders_of_z3s_library()
    if folders and not hasattr(builtins, "Z3_LIB_DIRS"):
        builtins.Z3_LIB_DIRS = folders  # type: ignore[attr-defined]


def with_the_library_of_z3s_package(program: str) -> str:
    """Put :func:`use_the_library_of_z3s_package` in front of a child's program.

    Args:
        program: The program, as ``python -c`` takes it.

    Returns:
        The program to start instead. It imports nothing of the engine, so that a
        child needs no more than before.
    """
    folders = _folders_of_z3s_library()
    if not folders:
        return program
    return f"import builtins; builtins.Z3_LIB_DIRS = {folders!r}; {program}"


def _folders_of_z3s_library() -> list[str]:
    """Where Z3 looks for its library by itself, without the current folder."""
    # Ivy takes bindings of its own, where a build put them, before the package z3.
    for package, below in (("ivy", "z3"), ("z3", "")):
        try:
            spec = importlib.util.find_spec(package)
        except (ImportError, ValueError):
            continue
        for place in (spec and spec.submodule_search_locations) or ():
            own = os.path.abspath(os.path.join(place, below))
            if os.path.isfile(os.path.join(own, "z3core.py")):
                return [own, os.path.join(own, "lib"), os.path.join(sys.prefix, "lib")]
    return []
