"""The engine's ``mcp`` extra admits no release that lacks the module the engine imports.

mcp 2 removed ``mcp.server.fastmcp``, which the engine imports its server class from, so a
resolve of the extra must stay on the 1.x line.
"""

import sys
from pathlib import Path

from packaging.requirements import Requirement

from ivy_lsp.mcp.sdk_requirement import MCP_REQUIREMENT

if sys.version_info >= (3, 11):
    import tomllib
else:  # Python 3.10
    import tomli as tomllib

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


def mcp_requirement() -> Requirement:
    """Return the one ``mcp`` requirement of the engine's ``mcp`` extra.

    Returns:
        The parsed requirement.
    """
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    extra = project["optional-dependencies"]["mcp"]
    found = [Requirement(line) for line in extra if Requirement(line).name == "mcp"]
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
