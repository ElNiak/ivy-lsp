"""The ``mcp`` extra admits no release that lacks the module the engine imports.

mcp 2 removed ``mcp.server.fastmcp``, which the engine imports its server class from, so
a resolve of the extra must stay on the 1.x line.
"""

import tomllib
from pathlib import Path

from packaging.requirements import Requirement

from ivy_lsp.mcp.sdk_requirement import MCP_REQUIREMENT

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


def mcp_extra() -> list[Requirement]:
    """Return the requirements of the engine's ``mcp`` extra, parsed."""
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    return [Requirement(line) for line in project["optional-dependencies"]["mcp"]]


def mcp_requirement() -> Requirement:
    """Return the one ``mcp`` requirement of the engine's ``mcp`` extra.

    Returns:
        The parsed requirement.
    """
    extra = mcp_extra()
    found = [requirement for requirement in extra if requirement.name == "mcp"]
    assert len(found) == 1, extra
    return found[0]


def test_the_mcp_extra_admits_no_mcp_2_release():
    specifier = mcp_requirement().specifier
    for version in ("2.0.0", "2.3.0"):
        assert not specifier.contains(version), version


def test_the_mcp_extra_still_admits_the_1x_releases_the_engine_runs_on():
    specifier = mcp_requirement().specifier
    for version in ("1.26.0", "1.30.0"):
        assert specifier.contains(version), version


def test_the_unusable_mcp_message_names_the_range_the_extra_declares():
    assert Requirement(MCP_REQUIREMENT) == mcp_requirement()


def test_the_mcp_extra_names_the_http_client_the_engine_imports():
    """``mcp`` brings httpx too, but the engine's own import is declared as its own."""
    assert "httpx" in {requirement.name for requirement in mcp_extra()}
