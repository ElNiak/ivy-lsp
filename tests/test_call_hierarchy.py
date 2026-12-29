"""Tests for the call hierarchy feature."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import ivy.ivy_ast  # noqa: F401
import pytest
from lsprotocol import types as lsp

from ivy_lsp.core.parsing.symbols import is_monitor_symbol
from ivy_lsp.infra.utils import uri_to_path
from ivy_lsp.lsp.navigation.call_hierarchy import (
    get_incoming_calls,
    get_outgoing_calls,
    prepare_call_hierarchy,
    register,
)
from tests.helpers.call_edges import build_stored
from tests.helpers.navigation_texts import NAV_FILES


def _make_workspace(tmp_path: Path, files: dict[str, str]) -> str:
    for name, content in files.items():
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
    return str(tmp_path)


def _index(workspace_root: str):
    from ivy_lsp.core.indexer.include_resolver import IncludeResolver
    from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
    from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

    parser = IvyParserWrapper()
    resolver = IncludeResolver(workspace_root)
    indexer = WorkspaceIndexer(workspace_root, parser, resolver)
    indexer.index_workspace()
    return indexer


SAMPLE_SOURCE = (
    "#lang ivy1.7\n"
    "\n"
    "type cid\n"
    "\n"
    "action connect(src:cid, dst:cid)\n"
    "\n"
    "action process(c:cid) = {\n"
    "    connect(c, c);\n"
    "}\n"
    "\n"
    "before connect {\n"
    "    require src ~= dst;\n"
    "}\n"
)


class TestPrepareCallHierarchy:
    """prepareCallHierarchy: return CallHierarchyItem for symbol at cursor."""

    @pytest.mark.unit
    def test_action_returns_item(self, tmp_path):
        ws = _make_workspace(tmp_path, {"proto.ivy": SAMPLE_SOURCE})
        indexer = _index(ws)
        filepath = str(tmp_path / "proto.ivy")
        lines = Path(filepath).read_text().split("\n")
        # Cursor on "connect" in "action connect" — line 4, char 7
        result = prepare_call_hierarchy(
            indexer, filepath, lsp.Position(line=4, character=7), lines
        )
        assert result is not None
        assert len(result) == 1
        item = result[0]
        assert item.name == "connect"
        assert item.kind == lsp.SymbolKind.Method

    @pytest.mark.unit
    def test_type_returns_none(self, tmp_path):
        ws = _make_workspace(tmp_path, {"proto.ivy": SAMPLE_SOURCE})
        indexer = _index(ws)
        filepath = str(tmp_path / "proto.ivy")
        lines = Path(filepath).read_text().split("\n")
        # Cursor on "cid" — a type, not callable
        result = prepare_call_hierarchy(
            indexer, filepath, lsp.Position(line=2, character=5), lines
        )
        # Types are SymbolKind.Class, should return None
        assert result is None

    @pytest.mark.unit
    def test_empty_returns_none(self, tmp_path):
        ws = _make_workspace(tmp_path, {"proto.ivy": "#lang ivy1.7\n\n\n"})
        indexer = _index(ws)
        filepath = str(tmp_path / "proto.ivy")
        lines = Path(filepath).read_text().split("\n")
        result = prepare_call_hierarchy(
            indexer, filepath, lsp.Position(line=2, character=0), lines
        )
        assert result is None

    @pytest.mark.unit
    def test_before_block_returns_item(self, tmp_path):
        ws = _make_workspace(tmp_path, {"proto.ivy": SAMPLE_SOURCE})
        indexer = _index(ws)
        filepath = str(tmp_path / "proto.ivy")
        lines = Path(filepath).read_text().split("\n")
        # Cursor on "connect" in "before connect" — line 10, char 7
        result = prepare_call_hierarchy(
            indexer, filepath, lsp.Position(line=10, character=7), lines
        )
        assert result is not None
        assert len(result) >= 1


class TestIncomingCalls:
    """incomingCalls: who calls this action?"""

    @pytest.mark.unit
    def test_action_called_from_another_action(self, tmp_path):
        ws = _make_workspace(tmp_path, {"proto.ivy": SAMPLE_SOURCE})
        indexer = _index(ws)
        filepath = str(tmp_path / "proto.ivy")
        result = get_incoming_calls(indexer, "connect", filepath)
        # "process" calls "connect" in its body, and "before connect" references it
        assert len(result) >= 1
        caller_names = [call.from_.name for call in result]
        assert "process" in caller_names

    @pytest.mark.unit
    @pytest.mark.xfail(
        strict=True,
        raises=AssertionError,
        reason=(
            "the regex fallback skips every declaration line of 'connect', and"
            " lookup_symbol returns the before block's header with the action's,"
            " so the block's only mention is dropped before the monitor exemption"
            " can admit it"
        ),
    )
    def test_before_is_incoming_caller(self, tmp_path):
        ws = _make_workspace(tmp_path, {"proto.ivy": SAMPLE_SOURCE})
        indexer = _index(ws)
        filepath = str(tmp_path / "proto.ivy")
        result = get_incoming_calls(indexer, "connect", filepath)
        # The "before connect" block (header on line 10) is an incoming caller.
        # It is keyed on being a monitor and on its line, not on its name:
        # this fallback names it "connect", the semantic model "connect[before2]".
        assert any(
            is_monitor_symbol(call.from_.detail) and call.from_.range.start.line == 10
            for call in result
        )

    @pytest.mark.unit
    def test_no_callers_returns_empty(self, tmp_path):
        ws = _make_workspace(
            tmp_path,
            {
                "proto.ivy": "#lang ivy1.7\n\ntype cid\n\naction unused(c:cid)\n",
            },
        )
        indexer = _index(ws)
        filepath = str(tmp_path / "proto.ivy")
        result = get_incoming_calls(indexer, "unused", filepath)
        assert result == []


class TestOutgoingCalls:
    """outgoingCalls: what does this action call?"""

    @pytest.mark.unit
    def test_action_calls_another(self, tmp_path):
        ws = _make_workspace(tmp_path, {"proto.ivy": SAMPLE_SOURCE})
        indexer = _index(ws)
        filepath = str(tmp_path / "proto.ivy")
        # "process" calls "connect" in its body
        result = get_outgoing_calls(indexer, "process", filepath)
        assert len(result) >= 1
        callee_names = [call.to.name for call in result]
        assert "connect" in callee_names

    @pytest.mark.unit
    def test_action_with_no_body_returns_empty(self, tmp_path):
        ws = _make_workspace(
            tmp_path,
            {
                "proto.ivy": (
                    "#lang ivy1.7\n\ntype cid\n\naction connect(src:cid, dst:cid)\n"
                ),
            },
        )
        indexer = _index(ws)
        filepath = str(tmp_path / "proto.ivy")
        result = get_outgoing_calls(indexer, "connect", filepath)
        assert result == []

    @pytest.mark.unit
    def test_file_not_found_returns_empty(self, tmp_path):
        ws = _make_workspace(
            tmp_path,
            {
                "proto.ivy": "#lang ivy1.7\n\ntype cid\n",
            },
        )
        indexer = _index(ws)
        result = get_outgoing_calls(indexer, "connect", "/nonexistent/file.ivy")
        assert result == []


# ---------------------------------------------------------------------------
# Model-based call hierarchy tests
# ---------------------------------------------------------------------------


class TestModelBasedIncomingCalls:
    """Test incoming calls via semantic model."""

    @pytest.mark.unit
    def test_model_based_incoming_calls(self):
        """When model has CALLS edges, use them instead of regex."""
        from unittest.mock import MagicMock

        from ivy_lsp.core.semantic.edges import SemanticEdgeType
        from ivy_lsp.core.semantic.model import SemanticModel
        from ivy_lsp.core.semantic.nodes import SymbolNode

        model = SemanticModel()
        s1 = SymbolNode(
            id="s1",
            name="process",
            qualified_name="process",
            kind="action",
            file="test.ivy",
            line=3,
        )
        s2 = SymbolNode(
            id="s2",
            name="connect",
            qualified_name="connect",
            kind="action",
            file="test.ivy",
            line=1,
        )
        model.add_node(s1)
        model.add_node(s2)
        model.add_edge("s1", SemanticEdgeType.CALLS, "s2")

        # The model path doesn't use the indexer, so a mock is sufficient.
        indexer = MagicMock()
        result = get_incoming_calls(indexer, "connect", "test.ivy", model=model)
        assert len(result) >= 1
        assert any(c.from_.name == "process" for c in result)

    @pytest.mark.unit
    def test_fallback_to_regex_when_model_is_none(self, tmp_path):
        """model=None should fall back to the regex scanner."""
        ws = _make_workspace(tmp_path, {"proto.ivy": SAMPLE_SOURCE})
        indexer = _index(ws)
        filepath = str(tmp_path / "proto.ivy")
        result = get_incoming_calls(indexer, "connect", filepath, model=None)
        assert len(result) >= 1

    @pytest.mark.unit
    def test_fallback_to_regex_when_model_empty(self, tmp_path):
        """Empty model (no matching node) falls back to regex."""
        from ivy_lsp.core.semantic.model import SemanticModel

        model = SemanticModel()  # no nodes

        ws = _make_workspace(tmp_path, {"proto.ivy": SAMPLE_SOURCE})
        indexer = _index(ws)
        filepath = str(tmp_path / "proto.ivy")
        result = get_incoming_calls(indexer, "connect", filepath, model=model)
        # Should still find callers via regex fallback
        assert len(result) >= 1


class TestModelBasedOutgoingCalls:
    """Test outgoing calls via semantic model."""

    @pytest.mark.unit
    def test_model_based_outgoing_calls(self):
        """When model has CALLS edges, use them instead of regex."""
        from unittest.mock import MagicMock

        from ivy_lsp.core.semantic.edges import SemanticEdgeType
        from ivy_lsp.core.semantic.model import SemanticModel
        from ivy_lsp.core.semantic.nodes import SymbolNode

        model = SemanticModel()
        s1 = SymbolNode(
            id="s1",
            name="process",
            qualified_name="process",
            kind="action",
            file="test.ivy",
            line=3,
        )
        s2 = SymbolNode(
            id="s2",
            name="connect",
            qualified_name="connect",
            kind="action",
            file="test.ivy",
            line=1,
        )
        model.add_node(s1)
        model.add_node(s2)
        model.add_edge("s1", SemanticEdgeType.CALLS, "s2")

        indexer = MagicMock()
        result = get_outgoing_calls(indexer, "process", "test.ivy", model=model)
        assert len(result) >= 1
        assert any(c.to.name == "connect" for c in result)

    @pytest.mark.unit
    def test_fallback_to_regex_when_model_is_none(self, tmp_path):
        """model=None should fall back to the regex scanner."""
        ws = _make_workspace(tmp_path, {"proto.ivy": SAMPLE_SOURCE})
        indexer = _index(ws)
        filepath = str(tmp_path / "proto.ivy")
        result = get_outgoing_calls(indexer, "process", filepath, model=None)
        assert len(result) >= 1

    @pytest.mark.unit
    def test_fallback_to_regex_when_model_empty(self, tmp_path):
        """Empty model (no matching node) falls back to regex."""
        from ivy_lsp.core.semantic.model import SemanticModel

        model = SemanticModel()  # no nodes

        ws = _make_workspace(tmp_path, {"proto.ivy": SAMPLE_SOURCE})
        indexer = _index(ws)
        filepath = str(tmp_path / "proto.ivy")
        result = get_outgoing_calls(indexer, "process", filepath, model=model)
        # Should still find callees via regex fallback
        assert len(result) >= 1


# Three blocks of one object, merged by Ivy: each ``handle`` is a nested row, at
# lines 4, 9 and 14 (0-based), its name at character 15 (bgp_error_code.ivy's shape).
MERGED_SOURCE = (
    "#lang ivy1.7\n"
    "type t\n"
    "object err = {\n"
    "    object a = {\n"
    "        action handle(x:t)\n"
    "    }\n"
    "}\n"
    "object err = {\n"
    "    object b = {\n"
    "        action handle(y:t, z:t)\n"
    "    }\n"
    "}\n"
    "object err = {\n"
    "    object c = {\n"
    "        action handle(w:t)\n"
    "    }\n"
    "}\n"
)


def _prepared(indexer, path: Path, line: int, character: int):
    """The one item ``prepare_call_hierarchy`` gives at (*line*, *character*)."""
    lines = path.read_text().split("\n")
    result = prepare_call_hierarchy(
        indexer, str(path), lsp.Position(line=line, character=character), lines
    )
    assert result is not None
    assert len(result) == 1
    return result[0]


class TestPrepareTakesTheLabelsRow:
    """Engine-landing 388: prepare takes the row hover shows (379's R4, R10)."""

    @pytest.mark.unit
    def test_each_merged_declaration_prepares_itself(self, tmp_path):
        ws = _make_workspace(tmp_path, {"merged.ivy": MERGED_SOURCE})
        indexer = _index(ws)

        for line in (4, 9, 14):
            item = _prepared(indexer, tmp_path / "merged.ivy", line, 15)
            assert item.uri == (tmp_path / "merged.ivy").as_uri()
            assert item.range.start.line == line

    @pytest.mark.unit
    def test_a_top_level_namesake_elsewhere_does_not_hide_it(self, tmp_path):
        ws = _make_workspace(
            tmp_path,
            {
                "merged.ivy": MERGED_SOURCE,
                "other.ivy": "#lang ivy1.7\ntype t\naction handle(q:t)\n",
            },
        )
        indexer = _index(ws)

        item = _prepared(indexer, tmp_path / "merged.ivy", 9, 15)

        assert item.uri == (tmp_path / "merged.ivy").as_uri()
        assert item.range.start.line == 9

    @pytest.mark.unit
    def test_an_after_line_prepares_the_declaration(self, tmp_path):
        ws = _make_workspace(
            tmp_path,
            {
                "proto.ivy": "#lang ivy1.7\ntype cid\n"
                "action send(src:cid, dst:cid) returns (ok:bool)\n",
                "mon.ivy": "#lang ivy1.7\ninclude proto\nafter send {\n}\n",
            },
        )
        indexer = _index(ws)

        item = _prepared(indexer, tmp_path / "mon.ivy", 2, 6)

        assert item.uri == (tmp_path / "proto.ivy").as_uri()
        assert item.range.start.line == 2


# -- The model path: an item's node is the one on its line (engine-landing 393) --

# As if behavior.ivy's test included frames.ivy, so its monitor of frame.ack.handle
# is a call by that action.
_NAV_SCOPES = {"behavior.ivy": {"behavior.ivy", "frames.ivy"}}

# Two same-named callees in one file, each with its own caller.
TWINS = """#lang ivy1.7

type cid

object a = {
    action log(c:cid)
    action go(c:cid) = {
        call log(c)
    }
}

object b = {
    action log(c:cid)
    action run(c:cid) = {
        call log(c)
    }
}
"""


def _stored_model(tmp_path: Path, files: dict, scopes: dict):
    """The model an index build stores for *files*, and the folder holding them."""
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    return build_stored(str(tmp_path), scopes), tmp_path


def _ends(items) -> set:
    """Each item as (name, file name, 0-based start line)."""
    return {(i.name, Path(uri_to_path(i.uri)).name, i.range.start.line) for i in items}


def _item(path: Path, name: str, line: int) -> lsp.CallHierarchyItem:
    """An item as ``prepare_call_hierarchy`` makes one, on 0-based *line*."""
    r = lsp.Range(
        start=lsp.Position(line=line, character=0),
        end=lsp.Position(line=line, character=len(name)),
    )
    return lsp.CallHierarchyItem(
        name=name,
        kind=lsp.SymbolKind.Method,
        uri=path.as_uri(),
        range=r,
        selection_range=r,
        data=json.dumps({"name": name, "filepath": str(path)}),
    )


def _handlers(model) -> dict:
    """The call-hierarchy handlers registered on a server holding *model*."""
    server = MagicMock()
    server.semantic_model = model
    handlers: dict = {}

    def feature(*registration):
        def decorator(fn):
            handlers[registration[0]] = fn
            return fn

        return decorator

    server.feature = feature
    register(server)
    return handlers


class TestTheModelPathFindsTheItemsNode:
    """An item maps back to the node on its line; an item's range is its row's."""

    @pytest.mark.unit
    def test_the_ack_handle_items_outgoing_calls_are_its_own(self, tmp_path):
        model, root = _stored_model(tmp_path, NAV_FILES, _NAV_SCOPES)
        frames = str(root / "frames.ivy")
        calls = get_outgoing_calls(None, "handle", frames, model=model, start_line=15)
        assert _ends(c.to for c in calls) == {
            ("log_ack", "frames.ivy", 12),
            ("audit", "frames.ivy", 13),
            ("foo", "behavior.ivy", 4),
        }

    @pytest.mark.unit
    def test_each_twin_callee_has_its_own_caller(self, tmp_path):
        model, root = _stored_model(tmp_path, {"twins.ivy": TWINS}, {})
        twins = str(root / "twins.ivy")
        a_log = get_incoming_calls(None, "log", twins, model=model, start_line=5)
        b_log = get_incoming_calls(None, "log", twins, model=model, start_line=12)
        assert _ends(c.from_ for c in a_log) == {("go", "twins.ivy", 6)}
        assert _ends(c.from_ for c in b_log) == {("run", "twins.ivy", 13)}

    @pytest.mark.unit
    def test_the_line_is_read_in_the_items_own_file(self, tmp_path):
        # The same declaration line in two files; the first file's log is found first.
        files = {
            f"{n}.ivy": "#lang ivy1.7\n\ntype cid\n\naction log(c:cid)\n"
            f"action {caller}(c:cid) = {{\n    call log(c)\n}}\n"
            for n, caller in (("one", "go"), ("two", "run"))
        }
        model, root = _stored_model(tmp_path, files, {})
        two = str(root / "two.ivy")
        calls = get_incoming_calls(None, "log", two, model=model, start_line=4)
        assert _ends(c.from_ for c in calls) == {("run", "two.ivy", 5)}

    @pytest.mark.unit
    def test_an_items_range_starts_on_its_declarations_line(self, tmp_path):
        model, root = _stored_model(tmp_path, NAV_FILES, _NAV_SCOPES)
        frames = str(root / "frames.ivy")
        calls = get_incoming_calls(None, "log_ack", frames, model=model, start_line=12)
        assert _ends(c.from_ for c in calls) == {("handle", "frames.ivy", 15)}
        assert (
            NAV_FILES["frames.ivy"].split("\n")[15].strip().startswith("action handle(")
        )

    @pytest.mark.unit
    def test_a_caller_item_maps_back_to_its_node(self, tmp_path):
        model, root = _stored_model(tmp_path, NAV_FILES, _NAV_SCOPES)
        frames = str(root / "frames.ivy")
        (incoming,) = get_incoming_calls(
            None, "log_ack", frames, model=model, start_line=12
        )
        caller = incoming.from_
        calls = get_outgoing_calls(
            None,
            caller.name,
            uri_to_path(caller.uri),
            model=model,
            start_line=caller.range.start.line,
        )
        assert ("log_ack", "frames.ivy", 12) in _ends(c.to for c in calls)
        assert "log_ping" not in {c.to.name for c in calls}

    @pytest.mark.unit
    def test_a_line_with_no_node_of_the_name_falls_back_to_the_name(self, tmp_path):
        model, root = _stored_model(tmp_path, NAV_FILES, _NAV_SCOPES)
        frames = str(root / "frames.ivy")
        # Line 1 is blank; line 15 holds frame.ack.handle, not log_ack.
        for start_line in (1, 15, None):
            calls = get_incoming_calls(
                None, "log_ack", frames, model=model, start_line=start_line
            )
            assert _ends(c.from_ for c in calls) == {("handle", "frames.ivy", 15)}

    @pytest.mark.unit
    async def test_the_handlers_pass_the_items_start_line(self, tmp_path):
        nav, nav_root = _stored_model(tmp_path, NAV_FILES, _NAV_SCOPES)
        outgoing = await _handlers(nav)[lsp.CALL_HIERARCHY_OUTGOING_CALLS](
            lsp.CallHierarchyOutgoingCallsParams(
                item=_item(nav_root / "frames.ivy", "handle", 15)
            )
        )
        assert {c.to.name for c in outgoing} == {"log_ack", "audit", "foo"}

        (tmp_path / "twins").mkdir()
        twins, twins_root = _stored_model(tmp_path / "twins", {"twins.ivy": TWINS}, {})
        incoming = await _handlers(twins)[lsp.CALL_HIERARCHY_INCOMING_CALLS](
            lsp.CallHierarchyIncomingCallsParams(
                item=_item(twins_root / "twins.ivy", "log", 12)
            )
        )
        assert _ends(c.from_ for c in incoming) == {("run", "twins.ivy", 13)}
