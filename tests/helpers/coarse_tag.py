"""A workspace whose Ivy source cites one section without its subsection.

``tests/conftest.py`` names this module in ``pytest_plugins``, so every test file sees
its fixture, ``coarse_tag_workspace``.
"""

from __future__ import annotations

import pytest


@pytest.fixture
def coarse_tag_workspace(tmp_path):
    """Workspace with one coarse tag and one exact tag.

    Manifest holds two sub-requirements under a common "6" prefix
    (rfc9000:6.1, rfc9000:6.2) plus one unrelated exact requirement
    (rfc9000:8.1). The .ivy source tags the first pair with the coarse,
    unqualified-section tag [rfc9000:6] and the second with the exact tag
    [rfc9000:8.1].
    """
    manifest = tmp_path / "test_requirements.yaml"
    manifest.write_text(
        "rfc: RFC9000\n"
        "requirements:\n"
        "  rfc9000:6.1:\n"
        "    text: Sender MUST do part one of six.\n"
        "    section: '6.1'\n"
        "    level: MUST\n"
        "    layer: transport\n"
        "    testable: true\n"
        "  rfc9000:6.2:\n"
        "    text: Sender MUST do part two of six.\n"
        "    section: '6.2'\n"
        "    level: MUST\n"
        "    layer: transport\n"
        "    testable: true\n"
        "  rfc9000:8.1:\n"
        "    text: Receiver SHOULD validate address.\n"
        "    section: '8.1'\n"
        "    level: SHOULD\n"
        "    layer: transport\n"
        "    testable: true\n"
    )
    types_file = tmp_path / "types.ivy"
    types_file.write_text("#lang ivy1.7\n\ntype cid\n")
    monitor_file = tmp_path / "monitor.ivy"
    monitor_file.write_text(
        "#lang ivy1.7\n"
        "\n"
        "include types\n"
        "\n"
        "action send(src:cid, dst:cid)\n"
        "\n"
        "before send {\n"
        "    require src ~= dst; # [rfc9000:6]\n"
        "    require src ~= dst; # [rfc9000:8.1]\n"
        "}\n"
        "\n"
        "after send {\n"
        "    ensure true;\n"
        "}\n"
    )
    return tmp_path
