"""Requirements of RFC 4271, and two Ivy files whose lines are tagged with them.

``session_workspace`` writes the files and builds the requirement graph by hand: each
tagged line's node, a test entry point that includes both files, and a harness that
includes the first.
"""

from __future__ import annotations

from pathlib import Path

from ivy_lsp.core.analysis.requirement_graph import RequirementNode
from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel, TestScope
from ivy_lsp.core.semantic.nodes import RfcRequirement
from ivy_lsp.core.semantic.rfc_annotations import parse_file_rfc_annotations

RFC = "rfc4271"

# Tag lines (0-based) and the code each attaches to:
#   7  require s ~= t;  [6.1:open]          exact
#   8  require s ~= t;  [6.1]               coarse: 6.1:open and 6.1:close
#   9  require true;    [6.2]               exact, trivial
#  10  # [6.1:close] comment above line 11  exact, joined at its code line 11
#  13  relation seen    [8.1]               a declaration: no requirement node
SESSION = (
    "#lang ivy1.7\n"
    "\n"
    "type sid\n"
    "\n"
    "action open(s:sid, t:sid)\n"
    "\n"
    "before open {\n"
    f"    require s ~= t; # [{RFC}:6.1:open]\n"
    f"    require s ~= t; # [{RFC}:6.1]\n"
    f"    require true; # [{RFC}:6.2]\n"
    f"    # [{RFC}:6.1:close] the session closes on error\n"
    "    require s ~= t;\n"
    "}\n"
    f"relation seen(S:sid) # [{RFC}:8.1]\n"
)
# Tag lines (0-based):
#   1  in close's own body              [6.1:close]            node kind "direct"
#   3  two nodes disagree on this line  [6.1:open]
#   4  names section 6.1, no listed id  [6.1:retired]          unlisted in 6.1
#   5  a subsection's unlisted tag      [6.1.2:gone]           unlisted in 6.1.2 only
#   6  another RFC's tag                [rfc9000:6.1:open]     unlisted nowhere here
FRAME = (
    "action close(s:sid) = {\n"
    f"    require s ~= s; # [{RFC}:6.1:close]\n"
    "}\n"
    f"    require s ~= s; # [{RFC}:6.1:open]\n"
    f"    require s ~= s; # [{RFC}:6.1:retired]\n"
    f"    require s ~= s; # [{RFC}:6.1.2:gone]\n"
    "    require s ~= s; # [rfc9000:6.1:open]\n"
)

OPEN_TEXT = (
    "A BGP speaker MUST open the session before it sends any UPDATE message, and it "
    "MUST keep it open while routes are exchanged with the peer."
)
assert len(OPEN_TEXT) > 120


def session_requirement(rid, section, text, **kw):
    """Return a MUST requirement of RFC 4271.

    Args:
        rid: Its id.
        section: Its section.
        text: Its text.
        **kw: More fields of the ``RfcRequirement``.

    Returns:
        The ``RfcRequirement``.
    """
    return RfcRequirement(
        id=rid, rfc="RFC4271", section=section, text=text, level="MUST", **kw
    )


REQUIREMENTS = [
    session_requirement(
        f"{RFC}:6.1:open", "6.1", OPEN_TEXT, layer="session", note="opens first"
    ),
    session_requirement(
        f"{RFC}:6.1:close",
        "6.1",
        "A speaker MUST close the session on error.",
        layer="session",
        testable=False,
        witness="runtime",
    ),
    session_requirement(f"{RFC}:6.2", "6.2", "A receiver SHOULD validate the length."),
    session_requirement(f"{RFC}:8.1", "8.1", "The address is checked."),
    session_requirement(
        f"{RFC}:6.1.1", "6.1.1", "A subsection MUST NOT be listed in 6.1."
    ),
    session_requirement(
        f"{RFC}:9.1", "9.1", "No line of the model is tagged for this one."
    ),
]


def _node(path, line, mixin="before", action="open", kind="require"):
    return RequirementNode(
        id=f"{path}:{line}",
        kind=kind,
        formula_text="s ~= t",
        line=line,
        start_col=4,
        file=str(path),
        monitor_action=action,
        mixin_kind=mixin,
    )


def session_workspace(root: Path):
    """Write the two files, and build a graph with their nodes and two scopes.

    Args:
        root: The folder the files are written in.

    Returns:
        ``(first file, second file, test entry point, annotations, graph)``.
    """
    session, frame = root / "a_session.ivy", root / "b_frame.ivy"
    test, harness = root / "t_server_test.ivy", root / "h_harness.ivy"
    session.write_text(SESSION)
    frame.write_text(FRAME)
    annotations = parse_file_rfc_annotations(SESSION, str(session))
    annotations += parse_file_rfc_annotations(FRAME, str(frame))
    graph = ScopedRequirementModel()
    for line in (7, 8, 9, 11):
        graph.add_requirement(_node(session, line))
    graph.add_requirement(_node(frame, 1, mixin="direct", action="close"))
    graph.add_requirement(_node(frame, 3, kind="require"))
    graph.add_requirement(
        RequirementNode(
            id=f"{frame}:3:b",
            kind="assert",
            formula_text="s ~= s",
            line=3,
            start_col=4,
            file=str(frame),
            monitor_action="open",
            mixin_kind="before",
        )
    )
    for path, kind, closure in (
        (test, "entry_point", [session, frame]),
        (harness, "harness", [session]),
    ):
        graph.register_test_scope(
            TestScope(
                test_file=str(path),
                include_closure=frozenset(str(p) for p in [path, *closure]),
                exported_actions=frozenset({"open"}),
                imported_actions=frozenset(),
                tester_role="client",
                kind=kind,
            )
        )
    return session, frame, test, annotations, graph
