"""Tests for propagation analysis MCP tools."""

import json
import os
import sys
from types import SimpleNamespace

import pytest

from ivy_lsp.core.workspace.detection import WorkspaceLayer, detect_ivy_workspace
from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.utils.ivy_output import find_ivy_files
from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import create_mcp_app
from ivy_lsp.mcp.startup import start_mcp
from ivy_lsp.mcp.tools.propagation import (
    change_impact_impl,
    find_variants_impl,
    serdes_correlation_impl,
)
from tests.helpers.mcp_helpers import extract_text, get_mcp_app
from tests.helpers.two_protocols import server_resolver


def _files(folder):
    """The folder's files as the tool gives them: absolute, found by a search."""
    return [os.path.join(folder, name) for name in find_ivy_files(folder)]


class TestFindVariants:
    def test_struct_type_ping_packet(self, minip_protocol_dir):
        """ping_packet is a struct with one field: payload : frame.arr."""
        result = find_variants_impl(
            "ping_packet", minip_protocol_dir, _files(minip_protocol_dir)
        )
        assert result["type_name"] == "ping_packet"
        assert result["kind"] == "struct"
        assert result["file"].endswith("ping_packet.ivy")
        assert len(result["fields"]) == 1
        f = result["fields"][0]
        assert f["name"] == "payload"
        assert f["type"] == "frame.arr"
        assert f["is_array"] is True

    def test_variant_type_frame(self, minip_protocol_dir):
        """Frame has 3 variants: ping(tag=0), pong(tag=1), timestamp(tag=2)."""
        result = find_variants_impl(
            "frame", minip_protocol_dir, _files(minip_protocol_dir)
        )
        assert result["type_name"] == "frame"
        assert result["kind"] == "variant"
        assert result["file"].endswith("ping_frame.ivy")
        assert len(result["members"]) == 3

        ping = result["members"][0]
        assert ping["name"] == "ping"
        assert ping["tag"] == 0
        assert ping["wire_type"] == "0x01"
        assert ping["fields"][0]["name"] == "data"

        pong = result["members"][1]
        assert pong["name"] == "pong"
        assert pong["tag"] == 1
        assert pong["wire_type"] == "0x02"

        ts = result["members"][2]
        assert ts["name"] == "timestamp"
        assert ts["tag"] == 2
        assert ts["wire_type"] == "0x03"
        assert ts["fields"][0]["name"] == "time"

    def test_tag_ordering_cross_check(self, minip_protocol_dir):
        """Tag integers match open_tag() dispatch order in serializer."""
        result = find_variants_impl(
            "frame", minip_protocol_dir, _files(minip_protocol_dir)
        )
        for i, member in enumerate(result["members"]):
            assert (
                member["tag"] == i
            ), f"Tag mismatch for {member['name']}: expected {i}, got {member['tag']}"

    def test_type_not_found_returns_error(self, minip_protocol_dir):
        """Unknown type name returns an error dict without crashing."""
        result = find_variants_impl(
            "nonexistent_type", minip_protocol_dir, _files(minip_protocol_dir)
        )
        assert "error" in result
        assert result["type_name"] == "nonexistent_type"


class TestSerdesCorrelation:
    def test_ping_packet(self, minip_protocol_dir):
        """ping_packet maps to ping_ser + ping_deser via ping_packet_serdes."""
        result = serdes_correlation_impl(
            "ping_packet", minip_protocol_dir, _files(minip_protocol_dir)
        )
        assert result["type_name"] == "ping_packet"
        assert len(result["correlations"]) == 1
        c = result["correlations"][0]
        assert c["serializer"]["file"].endswith("ping_ser.ivy")
        assert c["serializer"]["class"] == "ping_ser"
        assert c["serializer"]["base"] == "ivy_binary_ser_128"
        assert c["serializer"]["states"] == 4
        assert c["deserializer"]["file"].endswith("ping_deser.ivy")
        assert c["deserializer"]["class"] == "ping_deser"
        assert c["deserializer"]["base"] == "ivy_binary_deser_128"
        assert c["deserializer"]["states"] == 4
        assert c["instance"]["name"] == "ping_packet_serdes"
        assert c["instance"]["file"].endswith("ping_shim.ivy")

    def test_unknown_type(self, minip_protocol_dir):
        result = serdes_correlation_impl(
            "nonexistent_type", minip_protocol_dir, _files(minip_protocol_dir)
        )
        assert result["type_name"] == "nonexistent_type"
        assert len(result["correlations"]) == 0


class TestChangeImpact:
    def test_add_field_to_ping_packet(self, minip_protocol_dir):
        result = change_impact_impl(
            "ping_packet", "add_field", minip_protocol_dir, _files(minip_protocol_dir)
        )
        assert result["type_name"] == "ping_packet"
        assert result["change_type"] == "add_field"
        assert len(result["auto_propagate"]) == 3
        auto_files = [e["file"] for e in result["auto_propagate"]]
        assert any("ping_packet.ivy" in f for f in auto_files)
        assert any("ping_ser.ivy" in f for f in auto_files)
        assert any("ping_deser.ivy" in f for f in auto_files)
        assert len(result["manual_review"]) >= 7
        assert len(result["unaffected"]) >= 4

    def test_add_variant_to_frame(self, minip_protocol_dir):
        result = change_impact_impl(
            "frame", "add_variant", minip_protocol_dir, _files(minip_protocol_dir)
        )
        assert len(result["auto_propagate"]) == 3
        auto_files = [e["file"] for e in result["auto_propagate"]]
        assert any("ping_frame.ivy" in f for f in auto_files)
        assert any("ping_ser.ivy" in f for f in auto_files)
        assert any("ping_deser.ivy" in f for f in auto_files)

    def test_auto_propagate_categories(self, minip_protocol_dir):
        result = change_impact_impl(
            "ping_packet", "add_field", minip_protocol_dir, _files(minip_protocol_dir)
        )
        categories = {e["category"] for e in result["auto_propagate"]}
        assert "type_definition" in categories
        assert "serializer" in categories
        assert "deserializer" in categories

    def test_manual_review_has_categories(self, minip_protocol_dir):
        result = change_impact_impl(
            "ping_packet", "add_field", minip_protocol_dir, _files(minip_protocol_dir)
        )
        for entry in result["manual_review"]:
            assert "category" in entry
            assert entry["category"] in ("shim", "entity", "behavior", "test", "other")
            assert "reason" in entry

    def test_unknown_type_returns_error(self, minip_protocol_dir):
        result = change_impact_impl(
            "nonexistent", "add_field", minip_protocol_dir, _files(minip_protocol_dir)
        )
        assert "error" in result


# 1-based: object pkt@2, its serdes instance@6, the frame variant@11. No blank
# line precedes a declaration, so each detector's match starts on its own line.
_PROPAGATION_LINES_SOURCE = """#lang ivy1.7
object pkt = {
    type this = struct {
        len : u16
    }
    instance ser : serdes(pkt, bytes, pkt_ser, pkt_deser)
}
object frame = {
    type this
    object ping = {
        variant this of frame = struct {
            data : u16
        }
    }
}
"""


def _write_propagation_line_fixture(tmp_path, protocol="linep") -> str:
    protocol_dir = tmp_path / protocol
    (protocol_dir / "linep_stack").mkdir(parents=True)
    (protocol_dir / "linep_stack" / "linep_frame.ivy").write_text(
        _PROPAGATION_LINES_SOURCE
    )
    return str(protocol_dir)


class TestPropagationLinesAreOneBased:
    def test_a_struct_is_reported_at_its_one_based_line(self, tmp_path):
        folder = _write_propagation_line_fixture(tmp_path)
        result = find_variants_impl("pkt", folder, _files(folder))
        assert result["kind"] == "struct"
        assert result["line"] == 2

    def test_a_variant_is_reported_at_its_one_based_line(self, tmp_path):
        folder = _write_propagation_line_fixture(tmp_path)
        result = find_variants_impl("frame", folder, _files(folder))
        assert result["kind"] == "variant"
        assert result["line"] == 11

    def test_a_serdes_instance_is_reported_at_its_one_based_line(self, tmp_path):
        folder = _write_propagation_line_fixture(tmp_path)
        result = serdes_correlation_impl("pkt", folder, _files(folder))
        (correlation,) = result["correlations"]
        assert correlation["instance"]["name"] == "ser"
        assert correlation["instance"]["line"] == 6


# 1-based: object pkt@3 after a blank line, its serdes instance@8 after an
# indented blank line, the frame variant@16 after a blank line inside its object.
# The indented blank line is spelled in the list so no whitespace trim can drop it.
_PROPAGATION_BLANK_LINES_SOURCE = "\n".join(
    [
        "#lang ivy1.7",
        "",
        "object pkt = {",
        "    type this = struct {",
        "        len : u16",
        "    }",
        "    ",
        "    instance ser : serdes(pkt, bytes, pkt_ser, pkt_deser)",
        "}",
        "",
        "",
        "object frame = {",
        "    type this",
        "    object ping = {",
        "",
        "        variant this of frame = struct {",
        "            data : u16",
        "        }",
        "    }",
        "}",
        "",
    ]
)


def _write_propagation_blank_lines_fixture(tmp_path) -> str:
    protocol_dir = tmp_path / "linep"
    (protocol_dir / "linep_stack").mkdir(parents=True)
    (protocol_dir / "linep_stack" / "linep_frame.ivy").write_text(
        _PROPAGATION_BLANK_LINES_SOURCE
    )
    return str(protocol_dir)


class TestPropagationLinesAfterBlankLines:
    def test_a_struct_opens_on_its_declaration(self, tmp_path):
        folder = _write_propagation_blank_lines_fixture(tmp_path)
        result = find_variants_impl("pkt", folder, _files(folder))
        assert result["kind"] == "struct"
        assert result["line"] == 3

    def test_a_variant_opens_on_its_declaration(self, tmp_path):
        folder = _write_propagation_blank_lines_fixture(tmp_path)
        result = find_variants_impl("frame", folder, _files(folder))
        assert result["kind"] == "variant"
        assert result["line"] == 16

    def test_a_serdes_instance_opens_on_its_declaration(self, tmp_path):
        folder = _write_propagation_blank_lines_fixture(tmp_path)
        result = serdes_correlation_impl("pkt", folder, _files(folder))
        (correlation,) = result["correlations"]
        assert correlation["instance"]["line"] == 8


@pytest.mark.parametrize(
    "source, type_name, serializers",
    [
        (
            "object pkt = {\n    type this = struct {\n        len : u16\n    }\n}\n",
            "pkt",
            0,
        ),
        ("instance ser : serdes(elsewhere, bytes, a_ser, a_deser)\n", "elsewhere", 1),
        ("type color = {red, green}\n", "color", 0),
        ("object side = {\n    type this = {left, right}\n}\n", "side", 0),
        ("type stamp\n", "stamp", 0),
        ("type stamp\nalias moment = stamp\n", "moment", 0),
        ("instance seq_num : unbounded_sequence\n", "seq_num", 0),
        ("type frame\nvariant ping of frame = struct { d : bool }\n", "ping", 0),
        ("object wrap = {\n    type color\n}\n", "color", 0),
        ("module counter = {\n    type this\n}\n", "counter", 0),
        ("isolate cid = {\n    type this\n    action f\n} with x\n", "cid", 0),
        ("object o = {\n    isolate cid = {\n        type this\n    }\n}\n", "cid", 0),
        ("object o.cid = {\n    type this\n}\n", "cid", 0),
        ("object o.cid = {\n    type this\n}\n", "o.cid", 0),
        ("isolate o.cid = {\n    type this\n}\n", "o.cid", 0),
    ],
    ids=[
        "a-type-with-no-serializer",
        "a-type-defined-in-another-folder",
        "an-enum",
        "an-object-that-is-an-enum",
        "a-plain-type",
        "an-alias",
        "an-instance-of-a-type-module",
        "a-variant",
        "a-type-inside-an-object",
        "a-module-that-is-a-type",
        "an-isolate-that-is-a-type",
        "an-isolate-inside-an-object",
        "an-object-of-a-dotted-name",
        "an-object-asked-by-its-whole-dotted-name",
        "an-isolate-asked-by-its-whole-dotted-name",
    ],
)
async def test_serdes_mode_answers_for_a_type_it_can_place(
    tmp_path, source, type_name, serializers
):
    """Only a type that neither has a serializer nor is defined here is refused."""
    folder = tmp_path / "protocol-testing" / "p"
    folder.mkdir(parents=True)
    (folder / "p.ivy").write_text("#lang ivy1.7\n" + source)

    reply = await get_mcp_app(workspace_root=str(tmp_path)).call_tool(
        "ivy_propagation", {"mode": "serdes", "type_name": type_name, "protocol": "p"}
    )

    result = json.loads(extract_text(reply))
    assert "error" not in result
    assert len(result["correlations"]) == serializers


@pytest.mark.parametrize(
    "source, type_name",
    [
        ("# type color = {red, green}\ntype other\n", "color"),
        ("action color = {}\n", "color"),
        ("object color = {\n    individual x : bool\n}\n", "color"),
        ("object wrap = {\n    type color\n}\n", "wrap"),
        ("object side = {\n    type this = {left, right}\n}\n", "this"),
        ("object o = {\n    isolate cid = {\n        type this\n    }\n}\n", "o"),
        ("isolate cid = {\n    type other\n}\n", "cid"),
    ],
    ids=[
        "named-in-a-comment",
        "an-action",
        "an-object-that-is-no-type",
        "an-object-that-holds-a-type",
        "the-word-this",
        "an-object-around-an-isolate-that-is-a-type",
        "an-isolate-that-holds-a-type",
    ],
)
async def test_serdes_mode_refuses_a_name_that_is_no_type(tmp_path, source, type_name):
    folder = tmp_path / "protocol-testing" / "p"
    folder.mkdir(parents=True)
    (folder / "p.ivy").write_text("#lang ivy1.7\n" + source)

    reply = await get_mcp_app(workspace_root=str(tmp_path)).call_tool(
        "ivy_propagation", {"mode": "serdes", "type_name": type_name, "protocol": "p"}
    )

    outcome = json.loads(extract_text(reply))["outcome"]
    assert (outcome["status"], outcome["reason"]) == ("ERROR", "invalid_argument")
    assert f"type '{type_name}' not found" in outcome["detail"]
    assert outcome["detail"].endswith("it takes the bare name of a type.")


@pytest.mark.parametrize("mode", ["variants", "impact"])
@pytest.mark.parametrize(
    "source, type_name",
    [
        ("type color = {red, green}\n", "color"),
        ("object side = {\n    type this = {left, right}\n}\n", "side"),
        ("type stamp\nalias moment = stamp\n", "moment"),
        ("type stamp\n", "stamp"),
        ("instance seq_num : unbounded_sequence\n", "seq_num"),
        ("type pair = struct { a : bool }\n", "pair"),
        ("isolate cid = {\n    type this = struct { a : bool }\n}\n", "cid"),
        ("object a.cid = {\n    type this = struct {\n    a : bool\n}\n}\n", "cid"),
        ("class cid = {\n    type this\n}\n", "cid"),
    ],
    ids=[
        "an-enum",
        "an-object-that-is-an-enum",
        "an-alias",
        "a-plain-type",
        "an-instance-of-a-type-module",
        "a-struct-with-no-object",
        "a-struct-in-an-isolate",
        "a-struct-asked-by-its-last-part",
        "a-class",
    ],
)
async def test_a_type_of_another_form_is_not_called_unknown(
    tmp_path, source, type_name, mode
):
    """The two modes read two forms of a type, and say so for any other."""
    folder = tmp_path / "protocol-testing" / "p"
    folder.mkdir(parents=True)
    (folder / "p.ivy").write_text("#lang ivy1.7\n" + source)
    call = {"mode": mode, "type_name": type_name, "protocol": "p"}
    if mode == "impact":
        call["change_type"] = "add_field"

    reply = await get_mcp_app(workspace_root=str(tmp_path)).call_tool(
        "ivy_propagation", call
    )

    result = json.loads(extract_text(reply))
    assert "not found" not in result["error"]
    assert f"type '{type_name}' is declared in {folder}" in result["error"]
    assert "an object with a line `type this = struct`" in result["error"]
    assert result["error"].endswith("Ask for a dotted name whole")
    outcome = result["outcome"]
    assert (outcome["status"], outcome["reason"]) == ("ERROR", "invalid_argument")
    assert "'type_name'" in outcome["detail"] and result["error"] in outcome["detail"]


@pytest.mark.parametrize("mode", ["variants", "serdes"])
async def test_an_unknown_type_is_refused_with_ivy_missing(tmp_path, monkeypatch, mode):
    (tmp_path / "p.ivy").write_text("#lang ivy1.7\nobject cid = { action f }\n")
    app = get_mcp_app(workspace_root=str(tmp_path))
    monkeypatch.setitem(sys.modules, "ivy.ivy_lexer", None)

    reply = await app.call_tool("ivy_propagation", {"mode": mode, "type_name": "cid"})

    outcome = json.loads(extract_text(reply))["outcome"]
    assert (outcome["status"], outcome["reason"]) == ("ERROR", "invalid_argument")


@pytest.mark.parametrize("mode", ["variants", "serdes", "impact"])
@pytest.mark.parametrize("name", ["excluded", "build"])
async def test_a_protocol_folder_that_no_search_reads_is_refused(tmp_path, name, mode):
    folder = f"protocol-testing/{name}"
    _write_propagation_line_fixture(tmp_path / "protocol-testing", name)
    why = "every search skips a folder named build"
    if name == "excluded":
        _exclude(tmp_path, folder)
        why = f"the project excludes {folder}"

    outcome = (await _propagation(tmp_path, "pkt", mode, name))["outcome"]

    assert (outcome["status"], outcome["reason"]) == ("ERROR", "no_files_matched")
    assert outcome["detail"].endswith(f"; {folder}/ is not searched: {why}")


@pytest.mark.parametrize("protocol", ["linep", None])
async def test_a_type_is_looked_for_in_the_folders_a_search_reads(tmp_path, protocol):
    """Each other folder holds the type, a serializer for it, and a plain type."""
    linep = tmp_path / "protocol-testing" / "linep"
    _write_propagation_line_fixture(tmp_path / "protocol-testing")
    for name in ("old", "build"):
        (linep / name).mkdir()
        (linep / name / f"{name}.ivy").write_text(
            _PROPAGATION_LINES_SOURCE + "object lost = {\n    type this = struct {\n"
            "        len : u16\n    }\n}\ntype plain\n"
        )
    _exclude(tmp_path, "protocol-testing/linep/old")

    serdes = await _propagation(tmp_path, "pkt", "serdes", protocol)
    assert len(serdes["correlations"]) == 1

    impact = await _propagation(tmp_path, "pkt", "impact", protocol)
    listed = [
        entry["file"]
        for bucket in ("auto_propagate", "manual_review", "unaffected")
        for entry in impact[bucket]
    ]
    assert listed and {os.path.basename(f) for f in listed} == {"linep_frame.ivy"}

    for type_name in ("lost", "plain"):
        refused = await _propagation(tmp_path, type_name, "variants", protocol)
        assert f"type '{type_name}' not found in " in refused["error"]
        assert refused["outcome"]["reason"] == "invalid_argument"


async def test_a_protocol_asked_for_in_another_letter_case(tmp_path):
    protocols = tmp_path / "protocol-testing"
    _write_propagation_line_fixture(protocols)
    # On a disk that tells letter case apart, LINEP must be a folder of its own.
    name = "linep" if (protocols / "LINEP").exists() else "LINEP"
    (protocols / "linep").rename(protocols / name)

    found = await _propagation(tmp_path, "pkt", "variants", "LINEP")
    assert found["file"] == os.path.join("linep_stack", "linep_frame.ivy")

    folder = f"protocol-testing/{name}"
    _exclude(tmp_path, folder)
    outcome = (await _propagation(tmp_path, "pkt", "variants", "LINEP"))["outcome"]
    assert outcome["detail"].endswith(
        f"; {folder}/ is not searched: the project excludes {folder}"
    )


@pytest.mark.parametrize("mode", ["variants", "serdes", "impact"])
async def test_a_workspace_with_no_file_to_read_says_nothing_of_the_type(
    tmp_path, mode
):
    _write_propagation_line_fixture(tmp_path / "protocol-testing")
    _exclude(tmp_path, "protocol-testing")

    reply = await _propagation(tmp_path, "pkt", mode, None)

    outcome = reply["outcome"]
    assert (outcome["status"], outcome["reason"]) == ("ERROR", "no_files_matched")
    assert outcome["detail"] == (
        f"no .ivy file under root {tmp_path} is searched; protocol-testing/ is not "
        "searched: the project excludes protocol-testing"
    )


class TestTheFilesOfALanguageServer:
    """Its discovery gives absolute paths, and its active workspace's files only."""

    @pytest.fixture
    def server(self, tmp_path):
        """Two layers in ``linep``, and ``userp``, whose file uses linep's type."""
        protocols = tmp_path / "protocol-testing"
        _write_propagation_line_fixture(protocols)
        for name in ("linep/linep_tests/linep_test.ivy", "userp/userp.ivy"):
            path = protocols / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("#lang ivy1.7\ninclude linep_frame\naction use(p:pkt)\n")
        layers = [
            WorkspaceLayer(id=name, include_paths=[f"protocol-testing/{folder}"])
            for name, folder in (
                ("linep", "linep/linep_stack"),
                ("linep_tests", "linep/linep_tests"),
                ("userp", "userp"),
            )
        ]
        resolver = server_resolver(tmp_path, layers)
        yield SimpleNamespace(
            indexer=SimpleNamespace(resolver=resolver, workspace_root=str(tmp_path)),
            semantic_model=None,
            initializing=False,
            workspace_context=None,
        )
        resolver.cleanup_staging()

    @pytest.mark.parametrize(
        "active, protocol, listed, unread",
        [
            (set(), None, 3, None),
            (set(), "linep", 2, None),
            ({"linep", "linep_tests"}, None, 2, "1 .ivy file of the workspace"),
            ({"linep", "linep_tests"}, "linep", 2, None),
            ({"linep"}, None, 1, "2 .ivy files of the workspace"),
            ({"linep"}, "linep", 1, "1 .ivy file of protocol-testing/linep/"),
        ],
    )
    async def test_the_files_outside_the_active_workspace_are_counted(
        self, server, active, protocol, listed, unread
    ):
        server.indexer.resolver.set_active_workspace(active)
        reply = await _call(
            create_mcp_app(ToolContext.from_lsp_server(server)),
            "pkt",
            "impact",
            protocol,
        )

        files = {
            os.path.basename(entry["file"])
            for bucket in ("auto_propagate", "manual_review", "unaffected")
            for entry in reply[bucket]
        }
        assert "linep_frame.ivy" in files and len(files) == listed
        said = [
            f"Not read: {unread}, outside the active workspace; "
            "ivy_workspace(action='clear') widens the answer."
        ]
        assert reply.get("warnings") == (said if unread else None)

    async def test_a_type_not_found_carries_the_warning(self, server):
        server.indexer.resolver.set_active_workspace({"userp"})
        app = create_mcp_app(ToolContext.from_lsp_server(server))

        reply = await _call(app, "pkt", "variants", None)

        assert "type 'pkt' not found in " in reply["error"]
        (warning,) = reply["warnings"]
        assert warning.startswith("Not read: 2 .ivy files of the workspace, outside ")

    async def test_a_cut_reply_still_shows_the_warning(self, server, monkeypatch):
        """A client reads the reply's text, whose body is cut at a fixed length."""
        server.indexer.resolver.set_active_workspace({"linep"})
        app = create_mcp_app(ToolContext.from_lsp_server(server))
        monkeypatch.delenv("IVY_LSP_RAW_JSON")
        monkeypatch.setenv("IVY_LSP_MAX_RESULT_CHARS", "200")
        reset_config()

        reply = await app.call_tool(
            "ivy_propagation",
            {"mode": "impact", "type_name": "pkt", "change_type": "add_field"},
        )

        text = extract_text(reply)
        assert "*Cut at 200 of " in text
        assert "Not read: 2 .ivy files of the workspace, outside " in text

    @pytest.mark.parametrize("change_type", ["", "rename"])
    async def test_a_wrong_change_type_is_refused_before_any_file_is_read(
        self, server, change_type
    ):
        server.indexer.resolver.set_active_workspace({"linep"})
        app = create_mcp_app(ToolContext.from_lsp_server(server))

        reply = json.loads(
            extract_text(
                await app.call_tool(
                    "ivy_propagation",
                    {"mode": "impact", "type_name": "pkt", "change_type": change_type},
                )
            )
        )

        assert reply["outcome"]["reason"] == "invalid_argument"
        assert "change_type" in reply["outcome"]["detail"]
        assert "warnings" not in reply


def _exclude(root, folder):
    marker = {"version": 3, "exclude_paths": [folder]}
    (root / ".ivyworkspace").write_text(json.dumps(marker))


async def _propagation(root, type_name, mode, protocol):
    app = start_mcp(
        workspace_root=str(root),
        ws_config=detect_ivy_workspace(start_dir=str(root)),
        _return_app=True,
    )
    return await _call(app, type_name, mode, protocol)


async def _call(app, type_name, mode, protocol):
    args = {"mode": mode, "type_name": type_name, "protocol": protocol}
    if mode == "impact":
        args["change_type"] = "add_field"
    return json.loads(extract_text(await app.call_tool("ivy_propagation", args)))
