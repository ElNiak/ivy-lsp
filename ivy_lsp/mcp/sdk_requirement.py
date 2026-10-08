"""The mcp SDK release the engine can use, and the check that says why one cannot serve.

mcp 2 removed ``mcp.server.fastmcp``, the module the engine imports its server class from.
An installed mcp that lacks that module is a different failure from no mcp at all, and the
error's ``name`` tells them apart: ``mcp`` when the package is absent, a name under ``mcp.``
when the installed release lacks its own module.

This module imports only the standard library, so the handlers that name its error can
import it before anything that needs the SDK.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

#: The engine's requirement on mcp, as the ``mcp`` extra in ``pyproject.toml`` declares it.
MCP_REQUIREMENT = "mcp>=1.26.0,<2"


class UnusableMcpError(ImportError):
    """The installed mcp lacks the module the engine imports."""

    def __init__(self, installed_version: str) -> None:
        """Name the installed version and the requirement in the message.

        Args:
            installed_version: The version mcp's package record names.
        """
        super().__init__(
            f"MCP mode cannot use the installed 'mcp' {installed_version}: "
            f"ivy-lsp needs {MCP_REQUIREMENT}. "
            "Install with: pip install 'ivy-lsp[mcp]'"
        )
        self.installed_version = installed_version


def _installed_mcp_version() -> str | None:
    """Return the version mcp's package record names, or None when there is no record."""
    try:
        return version("mcp")
    except PackageNotFoundError:
        return None


def require_mcp_sdk() -> None:
    """Import the SDK module the engine needs, or say why the installed mcp cannot serve.

    Raises:
        UnusableMcpError: mcp is installed, its package record names a version, and the
            release lacks its own module.
        ImportError: Any other failure, exactly as the import raised it: mcp absent, a
            module outside mcp missing, or an mcp with no package record.
    """
    try:
        import mcp.server.fastmcp  # type: ignore[import-not-found]  # noqa: F401
    except ImportError as exc:
        installed = (
            _installed_mcp_version() if (exc.name or "").startswith("mcp.") else None
        )
        if installed is None:
            raise
        raise UnusableMcpError(installed) from exc
