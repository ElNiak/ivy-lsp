"""ivy_readback prepares blind input, records renderings, and reports pairs."""

import errno
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from ivy_lsp.core.semantic.readback import read_stored_readbacks, witness_hash
from ivy_lsp.core.workspace.context import WorkspaceContext
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import create_mcp_app
from ivy_lsp.mcp.tools.formatters import format_tool_body
from ivy_lsp.mcp.tools.readback import (
    answer_readback,
    prepare_readback,
    record_readback,
    register_readback_tools,
    report_readbacks,
)
from tests.helpers.mcp_helpers import extract_text, get_mcp_app
from tests.helpers.two_protocols import write_ivy_files

SOURCE = """#lang ivy1.7
action open_msg(h: hold_time) = {
    # [rfc4271:4.2.2] Hold Time MUST be zero or at least three seconds
    require h = 0 | h >= 3;
}
"""

MANIFEST = """rfc: RFC4271
requirements:
  rfc4271:4.2.2:
    text: "Hold Time MUST be zero or at least three seconds."
    section: "4.2.2"
    level: MUST
  rfc4271:4.3:
    text: "An UPDATE message MUST carry a well-formed path attribute."
    section: "4.3"
    level: MUST
"""


def _protocol(root, source=SOURCE, name="bgp"):
    """Write a protocol's requirements and one source; return its index directory."""
    folder = root / "protocol-testing" / name
    folder.mkdir(parents=True)
    (folder / f"{name}_requirements.yaml").write_text(MANIFEST)
    (folder / f"{name}.ivy").write_text(source)
    return str(folder / ".ivy-index")


#: The witness of ``SOURCE``'s one statement.
KEY = witness_hash("h = 0 | h >= 3", "require", event="action open_msg")

#: A prepare call that names it, for a tool whose root holds ``bgp.ivy``.
_PREPARE = {
    "mode": "prepare",
    "relative_path": "bgp.ivy",
    "line": 4,
    "formula_text": "h = 0 | h >= 3",
}


def _answers(report):
    """How many covered requirements a reply gives as each of the three."""
    return report["confirmed"], report["disputed"], report["unconfirmed"]


_RENDERING = "Asserts h is zero or at least three."


def _record(index_dir, key, req_ids=None):
    return record_readback(
        index_dir,
        witness_hash=key,
        rendering=_RENDERING,
        model="claude-opus-5",
        req_ids=req_ids,
    )


@pytest.mark.mcp
def test_prepare_returns_blind_input_without_the_tag(tmp_path):
    path = tmp_path / "bgp.ivy"
    path.write_text(SOURCE)
    out = prepare_readback(
        str(path), line=3, formula_text="h = 0 | h >= 3", kind="require"
    )
    assert "rfc4271" not in out["blind_input"]
    # An empty blind_input would satisfy the assertion above vacuously, so the
    # test that certifies this feature's one invariant could not fail on the
    # empty path. Pin that the predicate actually survived the masking.
    assert "h = 0 | h >= 3" in out["blind_input"]
    assert "Hold Time MUST" not in out["blind_input"]
    assert out["witness_hash"] == KEY


@pytest.mark.mcp
def test_record_persists_the_rendering(tmp_path):
    record_readback(
        str(tmp_path),
        witness_hash=KEY,
        rendering="Asserts h is zero or at least three.",
        model="claude-opus-5",
        req_ids=["rfc4271:4.2.2"],
    )
    stored = read_stored_readbacks(str(tmp_path))[0]
    assert stored[KEY].rendering.startswith("Asserts h is zero")
    assert stored[KEY].req_ids == ["rfc4271:4.2.2"]


@pytest.mark.mcp
def test_report_pairs_each_rendering_with_its_requirement_text(tmp_path):
    """The comparison surface: RFC sentence beside the auditor's rendering."""
    index_dir = _protocol(tmp_path)
    key = KEY
    _record(index_dir, key, ["rfc4271:4.2.2"])

    out = report_readbacks(index_dir, str(tmp_path), "bgp", ())

    assert _answers(out) == (0, 0, 1)
    assert out["pairs"] == [
        {
            "req_id": "rfc4271:4.2.2",
            "rfc_text": "Hold Time MUST be zero or at least three seconds.",
            "rendering": "Asserts h is zero or at least three.",
            "event": "action open_msg",
            "conditions": [],
            "model": "claude-opus-5",
            "witness_hash": key,
            "answer": None,
            "answered_at": None,
        }
    ]
    assert (out["stale"], out["unpaired"]) == ([], [])


@pytest.mark.mcp
@pytest.mark.parametrize(
    "edited",
    [
        SOURCE.replace("h >= 3", "h > 3"),
        SOURCE.replace("require", "assume"),
        SOURCE.replace("require h = 0 | h >= 3;", "if g { require h = 0 | h >= 3; }"),
        SOURCE.replace("action open_msg", "action update_msg"),
        SOURCE.replace("# [rfc4271:4.2.2]", "#"),
    ],
    ids=["its words", "its keyword", "its conditions", "its event", "its tag"],
)
def test_a_readback_whose_assertion_changed_is_stale_and_counts_for_nothing(
    tmp_path, edited
):
    index_dir = _protocol(tmp_path)
    _record(index_dir, KEY, ["rfc4271:4.2.2"])
    (tmp_path / "protocol-testing" / "bgp" / "bgp.ivy").write_text(edited)

    out = report_readbacks(index_dir, str(tmp_path), "bgp", ())

    assert out["stale"] == [{"witness_hash": KEY, "req_ids": ["rfc4271:4.2.2"]}]
    assert (out["pairs"], out["unpaired"]) == ([], [])
    assert out["confirmed"] == 0


#: The same words in the handlers of two events, one more event declared.
HANDLERS = """#lang ivy1.7
action sent(h:t)
action acked(h:t)
action lost(h:t)
before sent {
    require h = 0; # [rfc4271:4.2.2]
}
before acked {
    require h = 0; # [rfc4271:4.3]
}
"""


@pytest.mark.mcp
@pytest.mark.parametrize(
    "edited, still_current",
    [
        ("before lost {", False),
        ("after sent {", False),
        ("implement sent {", False),
        ("before acked {", False),
        ("before  sent(h:t)  # each time\n{", True),
        ("before sent { }\nbefore sent {", True),
    ],
    ids=["other action", "after", "implement", "merged", "spacing", "same event"],
)
def test_a_readback_stands_while_its_assertion_watches_its_event(
    tmp_path, edited, still_current
):
    index_dir = _protocol(tmp_path, HANDLERS)
    path = tmp_path / "protocol-testing" / "bgp" / "bgp.ivy"
    key = prepare_readback(str(path), 5, "h = 0", "require")["witness_hash"]
    _record(index_dir, key)
    before = report_readbacks(index_dir, str(tmp_path), "bgp", ())
    path.write_text(HANDLERS.replace("before sent {", edited))

    after = report_readbacks(index_dir, str(tmp_path), "bgp", ())

    # The words of the other handler are another assertion, without a read-back.
    assert [pair["req_id"] for pair in before["pairs"]] == ["rfc4271:4.2.2"]
    assert (after["pairs"] == before["pairs"], after["stale"] == []) == (
        still_current,
        still_current,
    )


@pytest.mark.mcp
def test_the_same_words_in_two_handlers_have_an_answer_each(tmp_path):
    """Also beside one requirement: the user compared one of the two checks."""
    index_dir = _protocol(tmp_path, HANDLERS.replace("4.3", "4.2.2"))
    path = str(tmp_path / "protocol-testing" / "bgp" / "bgp.ivy")
    sent, acked = (
        prepare_readback(path, line, "h = 0", "require")["witness_hash"]
        for line in (5, 8)
    )
    for key in (sent, acked):
        _record(index_dir, key)
    answer_readback(index_dir, sent, _RENDERING, ["rfc4271:4.2.2"], "matches")

    out = report_readbacks(index_dir, str(tmp_path), "bgp", ())

    assert [(pair["req_id"], pair["answer"]) for pair in out["pairs"]] == [
        ("rfc4271:4.2.2", "matches"),
        ("rfc4271:4.2.2", None),
    ]


#: The same words in two handlers, in both branches of a test and in no handler.
ALIKE = """#lang ivy1.7
action sent(h:t)
action acked(h:t)
before sent {
    require h = 0; # [rfc4271:4.2.2]
}
before acked {
    if g(h) {
        while h < n {
            require h = 0; # [rfc4271:4.2.2]
        }
    } else {
        require h = 0; # [rfc4271:4.2.2]
    }
}
invariant h = 0 # [rfc4271:4.2.2]
"""


@pytest.fixture
def report_of_alike(tmp_path):
    """The report over one read-back of each statement of ``ALIKE``."""
    index_dir = _protocol(tmp_path, ALIKE)
    path = str(tmp_path / "protocol-testing" / "bgp" / "bgp.ivy")
    for line in (4, 9, 12, 15):
        kind = "invariant" if line == 15 else "require"
        _record(index_dir, prepare_readback(path, line, "h = 0", kind)["witness_hash"])
    return report_readbacks(index_dir, str(tmp_path), "bgp", ())


@pytest.mark.mcp
def test_a_pair_names_its_event_and_the_tests_around_its_assertion(report_of_alike):
    """The four differ in nothing else that a user can read."""
    pairs = report_of_alike["pairs"]

    assert [(pair["event"], pair["conditions"]) for pair in pairs] == [
        ("before sent", []),
        ("before acked", ["if g(h)", "while h < n"]),
        ("before acked", ["else g(h)"]),
        (None, []),
    ]
    assert len({(pair["req_id"], pair["rendering"]) for pair in pairs}) == 1


@pytest.mark.mcp
def test_the_reports_text_shows_the_event_and_the_tests_beside_the_rendering(
    report_of_alike,
):
    text = format_tool_body("ivy_readback", {"mode": "report", **report_of_alike})

    rendering = "| Asserts h is zero or at least three. |"
    rows = [line.split(rendering)[1] for line in text.split("\n") if rendering in line]
    assert [[cell.strip() for cell in row.split("|")[:2]] for row in rows] == [
        ["before sent", ""],
        ["before acked", "if g(h) and while h < n"],
        ["before acked", "else g(h)"],
        ["None", ""],
    ]


@pytest.mark.mcp
def test_a_report_without_a_pair_has_its_text_too(tmp_path):
    """A stale entry has no statement left, so it names no event."""
    index_dir = _protocol(tmp_path)
    _record(index_dir, "0" * 64, ["rfc4271:4.2.2"])

    out = report_readbacks(index_dir, str(tmp_path), "bgp", ())
    text = format_tool_body("ivy_readback", {"mode": "report", **out})

    assert "### pairs\n*(none)*" in text
    assert f"- witness_hash={'0' * 64}; req_ids=rfc4271:4.2.2" in text


@pytest.mark.mcp
def test_two_handlers_of_one_event_with_the_same_words_are_one_witness(tmp_path):
    """The same check at the same moment, so one description says both."""
    path = tmp_path / "bgp.ivy"
    path.write_text(HANDLERS.replace("before acked", "before sent"))

    keys = {
        prepare_readback(str(path), line, "h = 0", "require")["witness_hash"]
        for line in (5, 8)
    }

    assert len(keys) == 1


@pytest.mark.mcp
def test_a_readback_goes_with_its_handler_when_an_included_file_declares_the_action(
    tmp_path,
):
    """The same words in another object's handler are not what was read back."""
    handler = "\n    before replay {\n        require h = 0; # [rfc4271:4.2.2]\n    }"
    head = "#lang ivy1.7\ninclude packets\nobject p = { ..."
    rest = "\n}\nobject q = { ..." + handler + "\n}\n"
    index_dir = _protocol(tmp_path, head + handler + rest)
    path = tmp_path / "protocol-testing" / "bgp" / "bgp.ivy"
    of_p, of_q = (
        prepare_readback(str(path), line, "h = 0", "require")["witness_hash"]
        for line in (4, 9)
    )
    _record(index_dir, of_p)
    before = report_readbacks(index_dir, str(tmp_path), "bgp", ())
    path.write_text(head + rest)

    after = report_readbacks(index_dir, str(tmp_path), "bgp", ())

    assert of_p != of_q
    assert [pair["witness_hash"] for pair in before["pairs"]] == [of_p]
    assert after["pairs"] == []
    assert [entry["witness_hash"] for entry in after["stale"]] == [of_p]


@pytest.mark.mcp
def test_the_auditor_is_told_the_event_that_the_excerpt_does_not_reach(tmp_path):
    """And no comment of the header, which may name the requirement."""
    path = tmp_path / "bgp.ivy"
    header = "before sent { # [rfc4271:4.2] when it is sent"
    filler = "    x := x + 1;\n" * 20
    path.write_text(HANDLERS.replace("before sent {\n", f"{header}\n{filler}"))

    blind = prepare_readback(str(path), 25, "h = 0", "require")["blind_input"]

    assert blind.startswith("Event of the predicate: before sent\n\n    x := x + 1;")
    assert "require h = 0;" in blind
    assert "rfc4271" not in blind and "when it is sent" not in blind


@pytest.mark.mcp
def test_an_assertion_outside_every_handler_is_shown_without_an_event(tmp_path):
    path = tmp_path / "bgp.ivy"
    path.write_text("#lang ivy1.7\ninvariant h = 0 # [rfc4271:4.3]\n")

    out = prepare_readback(str(path), 1, "h = 0", "invariant")

    assert out["blind_input"].split("\n")[-1].strip() == "invariant h = 0"
    assert "Event" not in out["blind_input"]
    assert out["witness_hash"] == witness_hash("h = 0", "invariant")


@pytest.mark.mcp
def test_a_readback_stands_for_every_requirement_its_assertion_is_tagged_with(tmp_path):
    """The source's tags pair it, not those a caller gave when it was recorded."""
    source = SOURCE.replace("h >= 3;", "h >= 3; # [rfc4271:4.3]")
    index_dir = _protocol(tmp_path, source)
    _record(index_dir, KEY, ["rfc4271:4.2.2"])

    out = report_readbacks(index_dir, str(tmp_path), "bgp", ())

    assert [pair["req_id"] for pair in out["pairs"]] == ["rfc4271:4.2.2", "rfc4271:4.3"]
    assert _answers(out) == (0, 0, 2)


@pytest.mark.mcp
def test_a_tag_no_manifest_defines_is_reported_beside_the_ones_that_pair(tmp_path):
    source = SOURCE.replace("h >= 3;", "h >= 3; # [rfc4271:9.9.9]")
    index_dir = _protocol(tmp_path, source)
    _record(index_dir, KEY)

    out = report_readbacks(index_dir, str(tmp_path), "bgp", ())

    assert [pair["req_id"] for pair in out["pairs"]] == ["rfc4271:4.2.2"]
    assert out["unpaired"] == [
        {
            "witness_hash": KEY,
            "req_ids": ["rfc4271:9.9.9"],
            "reason": "unknown_req_ids",
        }
    ]


@pytest.mark.mcp
def test_a_source_that_cannot_be_read_is_named_beside_what_it_makes_stale(tmp_path):
    """Its assertions are not known, so a stale entry may be one of them."""
    index_dir = _protocol(tmp_path)
    _record(index_dir, KEY, ["rfc4271:4.2.2"])
    source = tmp_path / "protocol-testing" / "bgp" / "bgp.ivy"
    source.unlink()
    source.symlink_to(tmp_path / "gone.ivy")

    out = report_readbacks(index_dir, str(tmp_path), "bgp", ())

    assert [entry["witness_hash"] for entry in out["stale"]] == [KEY]
    (warning,) = out["warnings"]
    assert warning.startswith("Ivy source not read: protocol-testing/bgp/bgp.ivy: ")
    assert warning.endswith("count as stale, and its tags cover no requirement here.")


@pytest.mark.mcp
def test_an_excluded_folder_holds_no_assertion_that_keeps_a_readback(tmp_path):
    index_dir = _protocol(tmp_path)
    _record(index_dir, KEY, ["rfc4271:4.2.2"])

    out = report_readbacks(index_dir, str(tmp_path), "bgp", ("protocol-testing/bgp",))

    assert [entry["witness_hash"] for entry in out["stale"]] == [KEY]


class _StubIndex:
    def __init__(self, index_dir):
        self.index_dir = index_dir


class _StubWorkspaceContext:
    def __init__(self, protocol_indexes):
        self.protocol_indexes = protocol_indexes


class _StubCtx:
    def __init__(self, protocol_indexes, root="/w"):
        self.workspace_context = _StubWorkspaceContext(protocol_indexes)
        self.root = root

    def build_context_metadata(self):
        """Non-empty on purpose.

        ``safe_tool`` only writes ``result["_context"]`` when this is
        truthy, so an empty dict would skip the very injection path the
        no-path test needs to cover. These are the shapes the real
        ``ToolContext.build_context_metadata`` emits: names, never paths.
        """
        return {"workspace": "bgp", "layers": ["bgp_stack"], "set_by": "explicit"}

    def validate_path(self, relative_path):
        return str(Path(self.root) / relative_path)


#: A record call's own arguments, for a test that asks where it is written.
_ONE_RENDERING = {
    "mode": "record",
    "witness_hash": KEY,
    "rendering": "Asserts h is zero.",
    "model": "m",
}


@pytest.mark.mcp
async def test_index_dir_comes_from_the_loaded_protocol_index(tmp_path):
    """A record goes to ProtocolIndex.index_dir; the path is never rebuilt.

    The brief invented ``ctx.index_dir_for()``. Reconstructing
    ``protocol-testing/<p>/.ivy-index`` here instead would be a second copy
    of a layout ``WorkspaceContext.load_indexes`` already owns.
    """
    (tmp_path / "bgp.ivy").write_text(SOURCE)
    index_dir = tmp_path / "another-place" / "bgp-index"
    ctx = _StubCtx({"bgp": _StubIndex(str(index_dir))}, root=str(tmp_path))

    result = await _register_and_capture(ctx)(protocol="bgp", **_ONE_RENDERING)

    assert list(read_stored_readbacks(str(index_dir))[0]) == [result["recorded"]]
    assert not (tmp_path / "protocol-testing").exists()


@pytest.mark.mcp
async def test_index_dir_is_inferred_when_exactly_one_protocol_is_indexed(tmp_path):
    index_dir = _protocol(tmp_path, name="quic")
    ctx = _StubCtx({"quic": _StubIndex(index_dir)}, root=str(tmp_path))

    result = await _register_and_capture(ctx)(**_ONE_RENDERING)

    assert list(read_stored_readbacks(index_dir)[0]) == [result["recorded"]]


@pytest.mark.mcp
async def test_unindexed_protocol_is_an_error_rather_than_a_guessed_path(tmp_path):
    (tmp_path / "bgp.ivy").write_text(SOURCE)
    coap = tmp_path / "protocol-testing" / "coap"
    write_ivy_files(coap, {"coap.ivy": "type t\n"})
    ctx = _StubCtx(
        {"bgp": _StubIndex("/w/protocol-testing/bgp/.ivy-index")}, root=str(tmp_path)
    )

    result = await _register_and_capture(ctx)(protocol="coap", **_ONE_RENDERING)

    assert result["success"] is False
    assert "run ivy_index first" in result["message"]
    # A loaded context lacking the protocol has no stored index for it, and
    # ivy_index is its remedy: it rebuilds one and this context reloads.
    assert result["outcome"]["reason"] == "no_stored_index"
    assert result["outcome"]["detail"] == result["message"]
    assert [path.name for path in coap.iterdir()] == ["coap.ivy"]


@pytest.mark.mcp
async def test_a_protocol_with_no_folder_is_refused_rather_than_sent_to_ivy_index(
    tmp_path,
):
    ctx = _StubCtx(
        {"bgp": _StubIndex("/w/protocol-testing/bgp/.ivy-index")}, root=str(tmp_path)
    )

    result = await _register_and_capture(ctx)(mode="report", protocol="coap")

    assert result["outcome"]["reason"] == "invalid_argument"
    assert "'protocol'" in result["outcome"]["detail"]
    assert "ivy_index" not in result["message"]


@pytest.mark.mcp
async def test_ambiguous_protocol_is_an_error():
    ctx = _StubCtx(
        {
            "bgp": _StubIndex("/w/protocol-testing/bgp/.ivy-index"),
            "quic": _StubIndex("/w/protocol-testing/quic/.ivy-index"),
        }
    )

    result = await _register_and_capture(ctx)(mode="report")

    assert result["success"] is False
    assert "pass protocol=" in result["message"]
    # An argument error: the call left out what only the caller can give.
    assert result["outcome"]["reason"] == "invalid_argument"


def _register_and_capture(ctx):
    """Register the readback tool on a mock MCP and return the tool function."""
    mcp = MagicMock()
    tool_fn = None

    def capture_tool():
        def decorator(fn):
            nonlocal tool_fn
            tool_fn = fn
            return fn

        return decorator

    mcp.tool = capture_tool
    register_readback_tools(mcp, ctx)
    assert tool_fn is not None, "ivy_readback tool was not registered"
    return tool_fn


@pytest.mark.mcp
async def test_record_refuses_a_rendering_that_names_no_witness(tmp_path):
    """The line and the words of the statement do not stand in for it.

    The statement may have been edited since the auditor read it, and only the
    witness that ``prepare`` gave says which one the rendering is of.
    """
    (tmp_path / "bgp.ivy").write_text(SOURCE)
    ctx = _StubCtx({"bgp": _StubIndex(str(tmp_path))}, root=str(tmp_path))
    tool_fn = _register_and_capture(ctx)

    result = await tool_fn(
        **{**_PREPARE, "mode": "record"}, rendering="Asserts something.", model="m"
    )

    assert result["success"] is False
    assert "witness_hash" in result["message"]
    assert read_stored_readbacks(str(tmp_path))[0] == {}


@pytest.mark.mcp
async def test_report_does_not_require_formula_text(tmp_path):
    """The report mode derives no witness hash, so the guard exempts it."""
    ctx = _StubCtx({"bgp": _StubIndex(str(tmp_path))}, root=str(tmp_path))
    tool_fn = _register_and_capture(ctx)

    result = await tool_fn(mode="report")

    assert result["pairs"] == []
    assert _answers(result) == (0, 0, 0)


@pytest.mark.mcp
async def test_prepare_refuses_a_negative_line(tmp_path):
    """The -1 default is a sentinel, not a line; it must not reach masking."""
    ctx = _StubCtx({"bgp": _StubIndex(str(tmp_path))}, root=str(tmp_path))
    tool_fn = _register_and_capture(ctx)

    result = await tool_fn(
        mode="prepare", relative_path="bgp.ivy", formula_text="h = 0"
    )

    assert result["success"] is False
    assert "line" in result["message"]


@pytest.mark.mcp
@pytest.mark.parametrize("line", [3, 4], ids=["its tag's", "its own"])
async def test_the_assertion_is_named_by_a_one_based_line(tmp_path, line):
    (tmp_path / "bgp.ivy").write_text(SOURCE)
    ctx = _StubCtx({"bgp": _StubIndex(str(tmp_path))}, root=str(tmp_path))
    tool_fn = _register_and_capture(ctx)

    result = await tool_fn(**{**_PREPARE, "line": line})

    assert result["witness_hash"] == KEY


@pytest.mark.mcp
@pytest.mark.parametrize(
    "wrong, said",
    [
        ({"line": 5}, "line 5 holds no require, ensure, assume, assert or invariant"),
        ({"line": 99}, "line 99 holds no require"),
        ({"formula_text": "h >= 3"}, "line 4 holds require h = 0 | h >= 3"),
        ({"kind": "assume"}, "line 4 holds require h = 0 | h >= 3"),
    ],
    ids=["another line", "past the end", "other words", "another keyword"],
)
async def test_an_assertion_that_does_not_stand_on_the_line_is_refused(
    tmp_path, wrong, said
):
    """A rendering of it would be of nothing that stands."""
    (tmp_path / "bgp.ivy").write_text(SOURCE)
    ctx = _StubCtx({"bgp": _StubIndex(str(tmp_path))}, root=str(tmp_path))
    tool_fn = _register_and_capture(ctx)

    result = await tool_fn(**{**_PREPARE, **wrong})

    assert result["outcome"]["reason"] == "invalid_argument"
    assert said in result["message"]
    assert "blind_input" not in result


@pytest.mark.mcp
@pytest.mark.parametrize(
    "body, said",
    [
        ("require h = 0;", "line 3 holds it without an RFC tag"),
        (
            "if g { require h = 0; } else { require h = 0; }; # [rfc4271:4.3]",
            "line 3 holds it at different events or under different tests "
            "(action a and if g; action a and else g)",
        ),
    ],
    ids=["no tag", "two tests"],
)
async def test_an_assertion_that_no_pair_could_be_made_of_is_not_prepared(
    tmp_path, body, said
):
    """An auditor's run is paid, and its rendering would be lost or another's."""
    source = f"#lang ivy1.7\naction a(h:nat) = {{\n    {body}\n}}\n"
    (tmp_path / "bgp.ivy").write_text(source)
    ctx = _StubCtx({"bgp": _StubIndex(str(tmp_path))}, root=str(tmp_path))
    tool_fn = _register_and_capture(ctx)

    result = await tool_fn(**{**_PREPARE, "line": 3, "formula_text": "h = 0"})

    assert result["outcome"]["reason"] == "invalid_argument"
    assert said in result["message"]


@pytest.mark.mcp
@pytest.mark.parametrize(
    "edited",
    [
        SOURCE.replace("require h = 0 | h >= 3;", "if g { require h = 0 | h >= 3; }"),
        SOURCE.replace("h >= 3;", "h > 3;"),
        SOURCE.replace("action open_msg", "action update_msg"),
        SOURCE.replace("# [rfc4271:4.2.2]", "#"),
    ],
    ids=["the conditions around it", "its words", "its event", "its tag"],
)
async def test_a_rendering_of_what_was_edited_since_prepare_is_refused(
    tmp_path, edited
):
    """It is of the old statement, so it is never stored as the new one's."""
    index_dir = _protocol(tmp_path)
    ctx = _StubCtx({"bgp": _StubIndex(index_dir)}, root=str(tmp_path))
    tool_fn = _register_and_capture(ctx)
    path = "protocol-testing/bgp/bgp.ivy"
    prepared = await tool_fn(**{**_PREPARE, "relative_path": path})
    (tmp_path / path).write_text(edited)

    result = await tool_fn(
        **{**_ONE_RENDERING, "witness_hash": prepared["witness_hash"]}
    )

    assert result["outcome"]["reason"] == "invalid_argument"
    said = "its words, its event, the tests around it or its tag changed since"
    assert said in result["message"]
    assert read_stored_readbacks(index_dir)[0] == {}


@pytest.mark.mcp
async def test_a_rendering_goes_to_no_other_protocols_index(tmp_path):
    """There it would be stale from the start."""
    _protocol(tmp_path)
    quic = _protocol(tmp_path, SOURCE.replace("h >= 3", "h >= 4"), name="quic")
    gone = Path(quic).parent / "gone.ivy"
    gone.symlink_to(tmp_path / "nowhere.ivy")
    ctx = _StubCtx({"quic": _StubIndex(quic)}, root=str(tmp_path))

    result = await _register_and_capture(ctx)(**_ONE_RENDERING)

    assert result["outcome"]["reason"] == "invalid_argument"
    assert "No tagged statement of 'quic'" in result["message"]
    assert "Ivy source not read: protocol-testing/quic/gone.ivy" in result["message"]
    assert read_stored_readbacks(quic)[0] == {}


@pytest.mark.mcp
async def test_the_same_words_under_other_conditions_are_kept_apart(tmp_path):
    source = SOURCE.replace(
        "}\n", "    if g {\n        require h = 0 | h >= 3; # [rfc4271:4.3]\n    }\n}\n"
    )
    index_dir = _protocol(tmp_path, source)
    ctx = _StubCtx({"bgp": _StubIndex(index_dir)}, root=str(tmp_path))
    tool_fn = _register_and_capture(ctx)
    call = {**_PREPARE, "relative_path": "protocol-testing/bgp/bgp.ivy"}
    keys = [
        (await tool_fn(**{**call, "line": line}))["witness_hash"] for line in (4, 6)
    ]

    first = await tool_fn(**{**_ONE_RENDERING, "witness_hash": keys[0]})
    second = await tool_fn(
        **{
            **_ONE_RENDERING,
            "witness_hash": keys[1],
            "rendering": "Only while g holds.",
        }
    )

    assert (first["total"], second["total"]) == (1, 2)
    report = await tool_fn(mode="report")
    assert [(p["req_id"], p["rendering"]) for p in report["pairs"]] == [
        ("rfc4271:4.2.2", "Asserts h is zero."),
        ("rfc4271:4.3", "Only while g holds."),
    ]


@pytest.mark.mcp
async def test_a_record_without_requirement_ids_keeps_the_assertions_own_tags(tmp_path):
    index_dir = _protocol(tmp_path)
    ctx = _StubCtx({"bgp": _StubIndex(index_dir)}, root=str(tmp_path))

    result = await _register_and_capture(ctx)(**_ONE_RENDERING)

    stored = read_stored_readbacks(index_dir)[0][result["recorded"]]
    assert stored.req_ids == ["rfc4271:4.2.2"]


@pytest.mark.mcp
async def test_prepare_refuses_line_zero_as_not_a_one_based_line(tmp_path):
    (tmp_path / "bgp.ivy").write_text(SOURCE)
    ctx = _StubCtx({"bgp": _StubIndex(str(tmp_path))}, root=str(tmp_path))
    tool_fn = _register_and_capture(ctx)

    result = await tool_fn(
        mode="prepare", relative_path="bgp.ivy", line=0, formula_text="h = 0"
    )

    assert result["success"] is False
    assert "1-based line >= 1" in result["message"]


@pytest.mark.mcp
async def test_a_recorded_rendering_comes_back_as_a_pair_through_the_tool(tmp_path):
    """The success path both invariants live on, driven through ``tool_fn``.

    Every other tool-level test asserts a *rejection*. Without this one,
    deleting ``req_ids=req_ids`` from the record branch -- reinstating the
    brief's worst defect, a report that returns no pairs forever -- leaves
    the suite green.
    """
    index_dir = _protocol(tmp_path)
    ctx = _StubCtx({"bgp": _StubIndex(index_dir)}, root=str(tmp_path))
    tool_fn = _register_and_capture(ctx)

    recorded = await tool_fn(
        mode="record",
        witness_hash=KEY,
        rendering="Asserts h is zero or at least three.",
        model="claude-opus-5",
        req_ids=["rfc4271:4.2.2"],
    )
    assert recorded["recorded"] == KEY
    assert recorded["total"] == 1

    reported = await tool_fn(mode="report")

    assert reported["unpaired"] == []
    assert len(reported["pairs"]) == 1
    pair = reported["pairs"][0]
    assert pair["req_id"] == "rfc4271:4.2.2"
    assert pair["rfc_text"].startswith("Hold Time MUST be zero")
    assert pair["rendering"].startswith("Asserts h is zero")
    assert _answers(reported) == (0, 0, 1)


@pytest.fixture
def recorded(tmp_path):
    """The tool over a protocol with one read-back, of ``SOURCE``'s statement."""
    index_dir = _protocol(tmp_path)
    _record(index_dir, KEY, ["rfc4271:4.2.2"])
    ctx = _StubCtx({"bgp": _StubIndex(index_dir)}, root=str(tmp_path))
    return _register_and_capture(ctx)


def _answer(answer, *req_ids):
    """An answer on ``SOURCE``'s read-back, about its own tag when none is given."""
    ids = list(req_ids) or ["rfc4271:4.2.2"]
    return {"mode": "answer", "witness_hash": KEY, "req_ids": ids, "answer": answer}


@pytest.mark.mcp
@pytest.mark.parametrize("answer", ["matches", "does_not_match", "unsure"])
async def test_the_users_answer_and_its_time_are_kept_on_the_readback(recorded, answer):
    answered = await recorded(**_answer(answer))
    report = await recorded(mode="report")

    assert (answered["answered"], answered["mode"]) == (KEY, "answer")
    (pair,) = report["pairs"]
    assert (pair["answer"], pair["rendering"]) == (
        answer,
        "Asserts h is zero or at least three.",
    )
    assert pair["answered_at"] == answered["answered_at"]
    assert datetime.fromisoformat(pair["answered_at"]).tzinfo is not None


@pytest.mark.mcp
async def test_a_second_answer_replaces_the_first(recorded):
    await recorded(**_answer("unsure"))
    unsure = await recorded(mode="report")
    await recorded(**_answer("matches"))
    matches = await recorded(mode="report")

    assert (_answers(unsure), _answers(matches)) == ((0, 0, 1), (1, 0, 0))
    assert matches["pairs"][0]["answer"] == "matches"


@pytest.mark.mcp
def test_the_report_counts_the_covered_requirements_alone(tmp_path):
    """As coverage does: a trivial assertion covers nothing, and no tag, nothing."""
    source = "action a(h:nat)\nbefore a {\n    require true; # [rfc4271:4.2.2]\n}\n"
    index_dir = _protocol(tmp_path, source)
    key = witness_hash("true", "require", event="before a")
    _record(index_dir, key)
    answer_readback(index_dir, key, _RENDERING, ["rfc4271:4.2.2"], "matches")

    out = report_readbacks(index_dir, str(tmp_path), "bgp", ())

    assert [pair["answer"] for pair in out["pairs"]] == ["matches"]
    assert _answers(out) == (0, 0, 0)


@pytest.mark.mcp
async def test_an_answer_is_about_one_requirement_and_no_other_of_the_same_words(
    recorded, tmp_path
):
    """The user compared one sentence; the others are other questions."""
    source = tmp_path / "protocol-testing" / "bgp" / "bgp.ivy"

    async def given():
        report = await recorded(mode="report")
        answers = {pair["req_id"]: pair["answer"] for pair in report["pairs"]}
        return answers, _answers(report)

    await recorded(**_answer("matches"))
    # The tag is no part of the witness, so the read-back stands with one more.
    source.write_text(SOURCE.replace("h >= 3;", "h >= 3; # [rfc4271:4.3]"))
    tagged = await given()
    await recorded(**_answer("does_not_match", "rfc4271:4.3"))

    both = {"rfc4271:4.2.2": "matches", "rfc4271:4.3": None}
    assert tagged == (both, (1, 0, 1))
    both["rfc4271:4.3"] = "does_not_match"
    assert await given() == (both, (1, 1, 0))


@pytest.mark.mcp
async def test_a_new_rendering_has_no_answer_yet(recorded):
    """The user answered about the old one."""
    await recorded(**_answer("matches"))

    await recorded(**_ONE_RENDERING)

    (pair,) = (await recorded(mode="report"))["pairs"]
    assert (pair["answer"], pair["answered_at"]) == (None, None)


@pytest.mark.mcp
@pytest.mark.parametrize(
    "wrong, said",
    [
        ({"witness_hash": ""}, "answer requires the witness_hash"),
        ({"req_ids": None}, "answer requires the witness_hash"),
        ({"answer": None}, "answer requires the witness_hash"),
        ({"witness_hash": "0" * 64}, "No pair of 'bgp' has the witness_hash '000"),
        ({"req_ids": ["rfc4271:4.2.2", "rfc4271:4.3"]}, "beside rfc4271:4.3: take"),
    ],
    ids=["no witness", "no requirement", "no answer", "no read-back", "no tag of it"],
)
async def test_an_answer_to_nothing_is_refused(recorded, wrong, said):
    result = await recorded(**{**_answer("matches"), **wrong})

    assert result["outcome"]["reason"] == "invalid_argument"
    assert said in result["message"]
    (pair,) = (await recorded(mode="report"))["pairs"]
    assert pair["answer"] is None


@pytest.mark.mcp
async def test_an_answer_that_would_lose_another_entry_is_not_written(
    recorded, tmp_path
):
    [path] = tmp_path.rglob("readbacks.json")
    stored = json.loads(path.read_text())
    stored["another"] = {"a_later_field": 1}
    path.write_text(json.dumps(stored))
    before = path.read_bytes()

    result = await recorded(**_answer("matches"))

    assert path.read_bytes() == before
    assert result["success"] is False
    assert result["message"].startswith(f"Cannot write the answer: {path} is left")


async def test_an_answer_goes_to_no_rendering_recorded_while_it_was_checked(
    recorded, monkeypatch
):
    """The user compared the one before, and is to be asked about the new one."""

    def report_then_record(index_dir, *where):
        report = report_readbacks(index_dir, *where)
        record_readback(index_dir, KEY, "Asserts something else.", "m")
        return report

    with monkeypatch.context() as patched:
        patched.setattr(
            "ivy_lsp.mcp.tools.readback.report_readbacks", report_then_record
        )
        refused = await recorded(**_answer("matches"))
    report = await recorded(mode="report")

    assert refused["outcome"]["reason"] == "invalid_argument"
    assert "mode=report" in refused["message"]
    (pair,) = report["pairs"]
    assert (pair["rendering"], pair["answer"]) == ("Asserts something else.", None)
    assert _answers(report) == (0, 0, 1)


@pytest.mark.mcp
def test_writers_that_run_at_once_lose_nothing_of_each_other(tmp_path):
    """Each writes the whole file, and sessions side by side share one."""
    ready = threading.Barrier(4)

    def write(writer):
        ready.wait()
        for n in range(8):
            key = f"{writer}-{n}"
            _record(str(tmp_path), key)
            answer_readback(str(tmp_path), key, _RENDERING, ["rfc4271:4.3"], "matches")

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(write, range(4)))

    stored = read_stored_readbacks(str(tmp_path))[0]
    assert len(stored) == 32
    answers = {record.answer_on("rfc4271:4.3")["answer"] for record in stored.values()}
    assert answers == {"matches"}


@pytest.mark.mcp
async def test_a_prepare_result_carries_no_file_path(tmp_path):
    """The auditor's blindness rests on the dispatch carrying no path.

    The auditor holds a ``Read`` grant, so any path in this payload lets it
    open the unmasked source and recover the RFC tag masking removed. The
    guarantee spans two modules -- this tool's return *and* whatever
    ``safe_tool`` injects from ``ctx.build_context_metadata()`` -- so assert
    on the whole serialized result, not just the keys this module sets.
    """
    source_path = tmp_path / "bgp.ivy"
    source_path.write_text(SOURCE)

    ctx = _StubCtx({"bgp": _StubIndex(str(tmp_path))}, root=str(tmp_path))
    tool_fn = _register_and_capture(ctx)

    result = await tool_fn(
        mode="prepare",
        relative_path="bgp.ivy",
        line=4,
        formula_text="h = 0 | h >= 3",
        kind="require",
    )

    assert result["blind_input"], "guard against a vacuously path-free empty result"
    serialized = json.dumps(result)
    assert str(tmp_path) not in serialized
    assert "bgp.ivy" not in serialized
    assert os.sep not in serialized
    assert "rfc4271" not in serialized


class _StubCtxWithBuildingModel(_StubCtx):
    """A ctx whose semantic model is mid-build."""

    def get_model_status(self):
        return {"state": "building"}


@pytest.mark.mcp
async def test_readback_runs_while_the_semantic_model_is_building(tmp_path):
    """ivy_readback answers mid-build.

    It reads source, requirement manifests and readbacks.json, never the
    semantic model, so a model build in progress does not stop it.
    """
    protocol_dir = tmp_path / "protocol-testing" / "bgp"
    index_dir = protocol_dir / ".ivy-index"
    protocol_dir.mkdir(parents=True)
    (protocol_dir / "bgp_requirements.yaml").write_text(MANIFEST)

    ctx = _StubCtxWithBuildingModel(
        {"bgp": _StubIndex(str(index_dir))}, root=str(tmp_path)
    )
    tool_fn = _register_and_capture(ctx)

    result = await tool_fn(mode="report")

    assert "pairs" in result, f"tool refused to run while model built: {result}"
    assert _answers(result) == (0, 0, 0)


@pytest.mark.mcp
async def test_every_mode_stamps_its_dispatch_key(tmp_path):
    """The formatter registry routes on result["mode"]; an unstamped branch loses it."""
    index_dir = _protocol(tmp_path)
    (tmp_path / "bgp.ivy").write_text(SOURCE)

    ctx = _StubCtx({"bgp": _StubIndex(index_dir)}, root=str(tmp_path))
    tool_fn = _register_and_capture(ctx)

    prepared = await tool_fn(
        mode="prepare", relative_path="bgp.ivy", line=4, formula_text="h = 0 | h >= 3"
    )
    recorded = await tool_fn(
        **{**_ONE_RENDERING, "rendering": "Asserts."},
    )
    reported = await tool_fn(mode="report")
    rejected = await tool_fn(mode="record", witness_hash="", rendering="Asserts.")

    assert prepared["mode"] == "prepare"
    assert recorded["mode"] == "record"
    assert reported["mode"] == "report"
    # Error branches are stamped too -- they route through the same formatter.
    assert rejected["mode"] == "record"


# ---------------------------------------------------------------------------
# A tool context that holds no stored-index context says why it consulted none
# ---------------------------------------------------------------------------

NOT_STARTED_TEXT = (
    "No stored-index load was started for this server's tools, so no read-back "
    "index can be consulted. Restart the MCP server: it loads them and answers "
    "ivy_readback itself."
)


def _failed_load_text(error):
    return (
        f"This server's stored-index load failed ({error}), so no read-back index "
        "can be consulted. Restart the MCP server to load the stored indexes again."
    )


def _sidecar_context_before_the_handshake(root):
    """A Language Server's sidecar context, built when the server builds it.

    The server starts its sidecar before the LSP handshake gives it an indexer
    or a workspace context, so the context sees no root, loads no stored index
    and holds ``workspace_context`` None for the server's whole life; the
    indexer arrives later, and the sidecar takes its root from the launcher.
    A context built with the indexer's root already set loads an empty
    workspace context instead, which is the loaded-context case, not this one.
    """
    server = MagicMock()
    server.indexer = None
    server.workspace_context = None
    ctx = ToolContext.from_lsp_server(server)
    server.indexer = SimpleNamespace(workspace_root=str(root), resolver=None)
    ctx.root = str(root)
    assert ctx.workspace_context is None
    assert ctx._lsp_server_ref is server
    return ctx


def _failed_load_app(root):
    """An MCP process whose stored-index load failed: no context, the error kept."""
    from ivy_lsp.mcp.startup import start_mcp

    with patch.object(WorkspaceContext, "load", side_effect=RuntimeError("boom")):
        return start_mcp(workspace_root=str(root), _return_app=True)


async def _readback(app, **args):
    return json.loads(extract_text(await app.call_tool("ivy_readback", args)))


def _assert_no_stored_index(data, text):
    assert data["success"] is False
    assert data["message"] == text
    outcome = data.get("outcome") or {}
    assert (outcome.get("status"), outcome.get("reason")) == (
        "ERROR",
        "no_stored_index",
    )
    assert outcome["detail"] == text
    assert outcome["partial"] is False
    # ivy_index reloads only a context that exists, so it would change nothing.
    assert "ivy_index" not in json.dumps(data)


_RECORD = {key: value for key, value in _ONE_RENDERING.items() if key != "mode"}
_RECORD |= {"req_ids": ["rfc4271:4.2.2"], "answer": "matches"}


@pytest.fixture
def root(tmp_path):
    """A workspace root with the source that ``_RECORD`` names."""
    (tmp_path / "bgp.ivy").write_text(SOURCE)
    return tmp_path


@pytest.mark.mcp
@pytest.mark.parametrize("mode", ["record", "answer", "report"])
@pytest.mark.parametrize("protocol", [None, "bgp"], ids=["inferred", "named"])
async def test_a_sidecar_asked_itself_sends_a_readback_to_the_mcp_server(
    root, mode, protocol
):
    """Only an MCP server of another engine version asks it.

    The refusal comes before any protocol is resolved: "No protocol resolved" and
    "run ivy_index first" would send the caller to what changes nothing there.
    """
    app = create_mcp_app(_sidecar_context_before_the_handshake(root))
    args = {"mode": mode, **_RECORD}
    if protocol is not None:
        args["protocol"] = protocol

    _assert_no_stored_index(await _readback(app, **args), NOT_STARTED_TEXT)


@pytest.mark.mcp
@pytest.mark.parametrize("mode", ["record", "answer", "report"])
async def test_an_mcp_process_whose_load_failed_names_the_error_and_the_restart(
    root, mode
):
    app = _failed_load_app(root)

    data = await _readback(app, mode=mode, protocol="bgp", **_RECORD)

    _assert_no_stored_index(data, _failed_load_text("RuntimeError: boom"))


@pytest.mark.mcp
async def test_a_failed_load_known_only_to_its_record_names_that_records_error(
    tmp_path,
):
    """A pre-warm thread that stops mid-load leaves its error on the record alone."""
    error = "the pre-warm thread stopped before the stored-index load ended"
    ctx = ToolContext(
        root=str(tmp_path),
        get_stored_index_load=lambda: {"state": "failed", "error": error},
    )
    assert (ctx.workspace_context, ctx.workspace_context_error) == (None, None)

    data = await _readback(create_mcp_app(ctx), mode="report", protocol="bgp")

    _assert_no_stored_index(data, _failed_load_text(error))


@pytest.mark.mcp
async def test_a_context_no_load_was_asked_for_says_so(tmp_path):
    app = create_mcp_app(ToolContext(root=str(tmp_path)))

    data = await _readback(app, mode="report", protocol="bgp")

    _assert_no_stored_index(data, NOT_STARTED_TEXT)


@pytest.mark.mcp
async def test_a_loaded_context_lacking_the_protocol_keeps_its_advice(tmp_path):
    """There ivy_index rebuilds the protocol's stored index and the context reloads."""
    write_ivy_files(tmp_path, {"protocol-testing/bgp/bgp.ivy": "type t\n"})
    app = get_mcp_app(workspace_root=str(tmp_path))

    data = await _readback(app, mode="report", protocol="bgp")

    text = "No loaded index for protocol 'bgp'; run ivy_index first."
    outcome = data.get("outcome") or {}
    assert data["message"] == text
    assert (outcome.get("status"), outcome.get("reason")) == (
        "ERROR",
        "no_stored_index",
    )
    assert outcome["detail"] == text


@pytest.mark.mcp
@pytest.mark.parametrize("mode", ["record", "answer", "report"])
@pytest.mark.parametrize(
    "folder, excluded, why",
    [
        (
            "old",
            ["protocol-testing/old"],
            "protocol-testing/old/ is not searched: the project excludes "
            "protocol-testing/old",
        ),
        ("some", ["protocol-testing/some/a"], None),
        ("none", [], None),
    ],
    ids=["its folder is excluded", "its files' folder is excluded", "it has no file"],
)
async def test_a_protocol_that_ivy_index_does_not_build_is_not_sent_to_it(
    root, mode, folder, excluded, why
):
    protocols = root / "protocol-testing"
    write_ivy_files(protocols, {"old/a/f.ivy": "type t\n", "some/a/f.ivy": "type t\n"})
    (protocols / "none").mkdir()
    marker = {"version": 3, "exclude_paths": excluded}
    (root / ".ivyworkspace").write_text(json.dumps(marker))
    app = get_mcp_app(workspace_root=str(root))
    built = json.loads(
        extract_text(await app.call_tool("ivy_index", {"protocol": folder}))
    )
    # What the call does: it refuses, or builds nothing.
    assert "summaries" not in built if why else built["summaries"][0]["files"] == 0

    data = await _readback(app, mode=mode, protocol=folder, **_RECORD)

    why = why or f"it finds no .ivy file to index in protocol-testing/{folder}/"
    text = f"No loaded index for protocol '{folder}', and ivy_index builds none: {why}."
    assert data["message"] == data["outcome"]["detail"] == text
    assert data["outcome"]["reason"] == "no_stored_index"
    assert not (protocols / folder / ".ivy-index").exists()


@pytest.mark.mcp
async def test_a_protocol_without_a_marker_that_is_not_indexed_yet_draws_no_warning(
    tmp_path, caplog
):
    """Its answer sends the caller to ``ivy_index``: the search of its files worked."""
    write_ivy_files(tmp_path / "protocol-testing", {"p/f.ivy": "type t\n"})
    app = get_mcp_app(workspace_root=str(tmp_path))
    await _readback(app, mode="report")
    caplog.clear()

    data = await _readback(app, mode="report", protocol="p")

    assert data["message"] == "No loaded index for protocol 'p'; run ivy_index first."
    assert [r.getMessage() for r in caplog.records if r.levelname == "WARNING"] == []


@pytest.mark.mcp
async def test_a_loaded_context_where_no_protocol_resolves_is_an_argument_error(
    tmp_path,
):
    """A loaded context holding no protocol is the argument error, not an absent one."""
    app = get_mcp_app(workspace_root=str(tmp_path))

    data = await _readback(app, mode="report")

    assert data["message"].startswith("No protocol resolved; pass protocol=")
    assert data["outcome"]["reason"] == "invalid_argument"


# ---------------------------------------------------------------------------
# A stored file that this version cannot read is never written over
# ---------------------------------------------------------------------------


def _cut(text):
    return text[:-3]


def _newer(text):
    stored = json.loads(text)
    next(iter(stored.values()))["a_later_field"] = 1
    return json.dumps(stored)


def _another_answer(text):
    stored = json.loads(text)
    next(iter(stored.values()))["answers"] = {"rfc4271:4.2.2": {"answer": "partly"}}
    return json.dumps(stored)


#: What happened to the file, and what the refusal says of it.
DAMAGE = {
    "cut off": (_cut, "it is not valid JSON"),
    "not text": (lambda text: "\udcff" + text, "it is not valid JSON"),
    "another shape": (lambda text: f"[{text}]", "expected an object, got list"),
    "a newer version's": (_newer, "has a missing or an unknown field"),
    "an unknown answer": (_another_answer, "has an answer that is none of"),
}


@pytest.fixture
def damaged(tmp_path, request):
    """A protocol with two read-backs, one of them answered, in a damaged file."""
    index_dir = _protocol(tmp_path)
    record_readback(index_dir, KEY, "Asserts h is zero.", "m", ["rfc4271:4.2.2"])
    answer_readback(index_dir, KEY, "Asserts h is zero.", ["rfc4271:4.2.2"], "matches")
    record_readback(index_dir, "another", "Asserts more.", "m")
    path = Path(index_dir) / "readbacks.json"
    damage, said = DAMAGE[request.param]
    path.write_text(damage(path.read_text()), errors="surrogateescape")
    return SimpleNamespace(root=tmp_path, index_dir=index_dir, path=path, said=said)


@pytest.mark.mcp
@pytest.mark.parametrize("damaged", DAMAGE, indirect=True)
async def test_a_file_that_is_not_understood_is_never_written_over(damaged):
    """The answers in it are the user's own, and a rendering is paid for."""
    before = damaged.path.read_bytes()
    ctx = _StubCtx({"bgp": _StubIndex(damaged.index_dir)}, root=str(damaged.root))
    tool_fn = _register_and_capture(ctx)

    result = await tool_fn(**{**_ONE_RENDERING, "witness_hash": KEY})

    assert damaged.path.read_bytes() == before
    assert result["success"] is False
    for part in (str(damaged.path), damaged.said, "is left as it is", "Repair the"):
        assert part in result["message"]


@pytest.mark.parametrize("damaged", DAMAGE, indirect=True)
def test_nor_does_an_answer_write_over_it(damaged):
    before = damaged.path.read_bytes()

    with pytest.raises(ValueError, match="is left as it is"):
        answer_readback(
            damaged.index_dir, KEY, "Asserts h is zero.", ["rfc4271:4.2.2"], "matches"
        )

    assert damaged.path.read_bytes() == before


@pytest.mark.parametrize("damaged", DAMAGE, indirect=True)
def test_a_report_says_what_it_could_not_read(damaged):
    report = report_readbacks(damaged.index_dir, str(damaged.root), "bgp", [])

    [told] = report["warnings"]
    assert "protocol-testing/bgp/.ivy-index/readbacks.json" in told
    assert damaged.said in told


def test_a_file_that_the_system_does_not_give_is_kept(tmp_path, monkeypatch):
    index_dir = _protocol(tmp_path)
    record_readback(index_dir, KEY, "Asserts h is zero.", "m")

    def _refused(path, *args, **kwargs):
        if os.path.basename(path) == "readbacks.json":
            raise PermissionError(errno.EACCES, "Permission denied", path)
        return open(path, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr("ivy_lsp.core.semantic.readback.open", _refused, raising=False)
        with pytest.raises(ValueError, match=r"cannot be read \(Permission denied\)"):
            record_readback(index_dir, "another", "Asserts more.", "m")

    assert list(read_stored_readbacks(index_dir)[0]) == [KEY]
