"""A bgp tree whose RFC 4271 section 6.3 has requirements and tagged lines.

The section's text, its requirements' ids and the lines tagged with them are
constants here. ``tests/conftest.py`` loads this file for its fixture,
``bgp_section_tree``.
"""

from __future__ import annotations

import json

import pytest

RFC = "rfc4271"
BGP = "protocol-testing/bgp"
UPDATE = f"{BGP}/bgp_stack/bgp_update.ivy"
CHECK = f"{BGP}/bgp_stack/bgp_check.ivy"
TESTS = [f"{BGP}/bgp_tests/bgp_test_{i}.ivy" for i in range(10)]
UNSCOPED_TEST = f"{BGP}/bgp_tests/bgp_test_unscoped.ivy"
HARNESS = f"{BGP}/bgp_tests/bgp_harness.ivy"
QUIC_FILE = "protocol-testing/quic/quic_stack/quic_frame.ivy"

RFC_TEXT = """\
Network Working Group                                         Y. Rekhter
Request for Comments: 4271


         A Border Gateway Protocol 4 (BGP-4)

6.  BGP Error Handling

   This section describes actions to be taken when errors are detected.

6.3.  UPDATE Message Error Handling

   All errors detected while processing the UPDATE message MUST be
   indicated by sending the NOTIFICATION message with the Error Code
   UPDATE Message Error.  If the Withdrawn Routes Length or Total
   Attribute Length is too large, then the Error Subcode MUST be set to
   Malformed Attribute List.  An implementation SHOULD log the error
   for later inspection.

6.4.  NOTIFICATION Message Error Handling

   A peer MUST NOT send a NOTIFICATION in reply to a NOTIFICATION.
"""
# The three statements the analyzer serves for 6.3, in order.
NOTIFY_TEXT = (
    "All errors detected while processing the UPDATE message MUST be indicated by "
    "sending the NOTIFICATION message with the Error Code UPDATE Message Error."
)
SUBCODE_TEXT = "the Error Subcode MUST be set to Malformed Attribute List"

NOTIFY = f"{RFC}:6.3:notify"
SUBCODE = f"{RFC}:6.3:subcode"
SILENT = f"{RFC}:6.3:silent"
OPTIONAL = f"{RFC}:6.3:optional"
RULES = [f"{RFC}:6.3:rule{n}" for n in range(10)]

# Tag lines (0-based) of each file: three notify sites, then one more line.
#   update  7 8 9 notify   10 subcode   11 12 13 unlisted (gone0 gone1 gone2)
#   check   7 8 9 notify   10 trivial   11 12 13 unlisted (gone3 gone4 gone5)
UPDATE_TAGS = ["notify"] * 3 + ["subcode"] + ["gone0", "gone1", "gone2"]
CHECK_TAGS = ["notify"] * 3 + ["subcode"] + ["gone3", "gone4", "gone5"]


def tagged_source(tags: list[str], *, trivial_at: int | None = None) -> str:
    """Return an Ivy file with one tagged ``require`` per tag, from line 7 on.

    Args:
        tags: Each line's tag, the part after ``rfc4271:6.3:``.
        trivial_at: The index of the tag whose line requires ``true``.

    Returns:
        The file's text.
    """
    lines = [
        "#lang ivy1.7",
        "",
        "type msg",
        "",
        "action recv(m:msg, n:msg)",
        "",
        "before recv {",
    ]
    for i, tag in enumerate(tags):
        check = "true" if i == trivial_at else "m ~= n"
        lines.append(f"    require {check}; # [{RFC}:6.3:{tag}]")
    lines.append("}")
    return "\n".join(lines) + "\n"


def section_manifest() -> str:
    """Return the manifest of section 6.3's 14 requirements and one of 6.4."""
    entries = [
        (
            NOTIFY,
            "6.3",
            NOTIFY_TEXT,
            "note: Checked on receipt.\n    witness: runtime\n",
        ),
        (SUBCODE, "6.3", SUBCODE_TEXT, ""),
        (SILENT, "6.3", "A speaker MUST discard the route silently.", ""),
        (OPTIONAL, "6.3", "The attribute is optional.", ""),
        *(
            (rid, "6.3", f"Rule {n} MUST hold for the UPDATE.", "")
            for n, rid in enumerate(RULES)
        ),
        (f"{RFC}:6.4:reply", "6.4", "A peer MUST NOT reply to a NOTIFICATION.", ""),
    ]
    text = f"rfc: {RFC.upper()}\nrequirements:\n"
    for rid, section, body, extra in entries:
        text += (
            f"  {rid}:\n"
            f'    text: "{body}"\n'
            f"    section: '{section}'\n"
            "    level: MUST\n"
            "    layer: message\n"
            "    testable: true\n"
        )
        if extra:
            text += f"    {extra}"
    return text


@pytest.fixture
def bgp_section_tree(tmp_path, monkeypatch):
    """A bgp tree with a 14-requirement section 6.3, two tagged files and ten tests.

    The marker declares the groups ``bgp`` (one layer) and ``both`` (bgp and quic,
    two protocol folders).

    Args:
        tmp_path: The test's ``tmp_path``.
        monkeypatch: The test's ``monkeypatch``.

    Returns:
        The tree's root.
    """
    for name in ("IVY_WORKSPACE_ROOT", "IVY_STARTING_WORKSPACE"):
        monkeypatch.delenv(name, raising=False)
    base = tmp_path.resolve()
    marker = {
        "version": 3,
        "workspace_groups": {"bgp": ["bgp"], "both": ["bgp", "quic"]},
        "workspace_layers": [
            {"id": "bgp", "include_paths": [BGP]},
            {"id": "quic", "include_paths": ["protocol-testing/quic"]},
        ],
    }
    (base / ".ivyworkspace").write_text(json.dumps(marker))
    for rel in (UPDATE, TESTS[0], QUIC_FILE):
        (base / rel).parent.mkdir(parents=True, exist_ok=True)
    (base / BGP / "rfc4271_requirements.yaml").write_text(section_manifest())
    (base / UPDATE).write_text(tagged_source(UPDATE_TAGS))
    (base / CHECK).write_text(tagged_source(CHECK_TAGS, trivial_at=3))
    for rel in (*TESTS, UNSCOPED_TEST, HARNESS):
        (base / rel).write_text("#lang ivy1.7\n\ninclude bgp_update\n\nexport recv\n")
    (base / QUIC_FILE).write_text("#lang ivy1.7\n\ntype cid\n")
    return base
