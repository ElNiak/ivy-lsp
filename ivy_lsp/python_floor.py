"""The engine's Python floor, checked when the engine starts.

``ivy_lsp/__main__.py`` imports this module before anything else, so every engine
start checks its interpreter first: the console entry, ``python -m ivy_lsp``, the
MCP server, and the Language Server with its sidecar. The compile and index-pool
children are spawned on their server's interpreter, which has passed the check.
Importing the package alone does not check, so code that only reads the engine's
modules is not refused. Until the check has run, this file uses nothing newer than
Python 3.6, so an older interpreter reaches it and is told why it cannot start.
"""

import sys

PYTHON_FLOOR = (3, 11)


def require_python_floor(
    version_info: "tuple[int, ...] | None" = None,
    executable: "str | None" = None,
) -> None:
    """Exit with one line when the interpreter is older than the engine's floor.

    Args:
        version_info: The interpreter's version as numbers; ``sys.version_info``'s
            first three by default.
        executable: The interpreter's path; ``sys.executable`` by default.

    Raises:
        SystemExit: Below the floor, carrying the line that names the floor and
            the interpreter found.
    """
    if version_info is None:
        version_info = tuple(sys.version_info[:3])
    if tuple(version_info[:2]) >= PYTHON_FLOOR:
        return
    if executable is None:
        executable = sys.executable
    sys.exit(
        "ivy-lsp needs Python {} or newer; this is Python {} at {}".format(
            ".".join(str(part) for part in PYTHON_FLOOR),
            ".".join(str(part) for part in version_info[:3]),
            executable,
        )
    )


require_python_floor()
