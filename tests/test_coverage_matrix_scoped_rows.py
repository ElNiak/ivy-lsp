"""A scoped coverage matrix returns its scope's rows and lists the rest by id.

A matrix read over any scope but the whole model -- a test's test scope, a
directory, one file, or a protocol's folder (a protocol and no path) -- returns one
row per requirement with an assertion site in that scope, exact or coarse, and
names every other requirement under ``unasserted_ids``, counted by
``unasserted_total``. ``max_items`` cuts that list as it cuts every list, and the
reply's whole result keeps every row. Every count and the outcome are taken over
every requirement, and a whole-model matrix lists every requirement as a row.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ivy_lsp.mcp.tools.formatters import format_tool_result
from tests.helpers.kept_wholes import closing_line, kept_files, session_folder
from tests.helpers.preserved_outputs import preserved_bytes
from tests.helpers.quic_coverage import (
    FRAME,
    HELD,
    QUIC,
    STACK,
    TYPES,
    app_with_graph,
    coverage,
    graph_holding,
    quic_test_scope,
)
from tests.helpers.reply import reply_text

pytestmark = pytest.mark.unit

EXACT, COARSE, IN_TEST, UNTAGGED = (
    "rfc9000:4.1",
    "rfc9000:4.2",
    "rfc9000:8.1",
    "rfc9000:9.1",
)
EVERY = [EXACT, COARSE, IN_TEST, UNTAGGED]


@pytest.fixture
def workspace(tmp_path) -> Path:
    """A quic folder with four requirements, in manifest order 4.1, 4.2, 8.1, 9.1.

    ``quic_frame.ivy`` tags 4.1 exactly and carries a coarse ``[rfc9000:4]``, so 4.2's
    only sites are coarse ones there; the held test tags 8.1; 9.1 is tagged nowhere;
    ``quic_types.ivy`` holds no tag.
    """
    root = tmp_path.resolve()
    quic = root / QUIC
    (quic / "quic_stack").mkdir(parents=True)
    (quic / "quic_tests" / "client_tests").mkdir(parents=True)
    manifest = "rfc: RFC9000\nrequirements:\n"
    for req_id, text, level in (
        (EXACT, "Sender MUST open connection before sending.", "MUST"),
        (COARSE, "Sender MUST NOT reuse a closed connection.", "MUST"),
        (IN_TEST, "Receiver SHOULD validate address.", "SHOULD"),
        (UNTAGGED, "Endpoint MAY migrate.", "MAY"),
    ):
        section = req_id.split(":", 1)[1]
        manifest += (
            f"  {req_id}:\n"
            f"    text: {text}\n"
            f"    section: '{section}'\n"
            f"    level: {level}\n"
            "    layer: transport\n"
            "    testable: true\n"
        )
    (quic / "quic_requirements.yaml").write_text(manifest)
    (root / TYPES).write_text("#lang ivy1.7\n\ntype cid\n")
    (root / FRAME).write_text(
        "#lang ivy1.7\n"
        "\n"
        "include quic_types\n"
        "\n"
        "action send(src:cid, dst:cid)\n"
        "\n"
        "before send {\n"
        "    require src ~= dst; # [rfc9000:4.1]\n"
        "    require src ~= dst; # [rfc9000:4]\n"
        "}\n"
    )
    (root / HELD).write_text(
        "#lang ivy1.7\n"
        "\n"
        "include quic_frame\n"
        "\n"
        "action recv(src:cid, dst:cid)\n"
        "\n"
        "before recv {\n"
        "    require src ~= dst; # [rfc9000:8.1]\n"
        "}\n"
        "\n"
        "export send\n"
    )
    return root


def _app(root: Path):
    graph = graph_holding(quic_test_scope(root, HELD, [HELD, FRAME, TYPES]))
    app, _ = app_with_graph(root, graph)
    return app


async def _matrix(root: Path, **args) -> dict:
    return await coverage(_app(root), mode="matrix", **args)


def _ids(data: dict) -> list[str]:
    return [row["id"] for row in data["matrix"]]


# Each reading but the whole model: (arguments, read_as, rows, ids with no site).
_SCOPED = [
    pytest.param(
        {"relative_path": FRAME},
        "file",
        [EXACT, COARSE],
        [IN_TEST, UNTAGGED],
        id="file",
    ),
    pytest.param(
        {"relative_path": STACK},
        "directory",
        [EXACT, COARSE],
        [IN_TEST, UNTAGGED],
        id="directory",
    ),
    pytest.param(
        {"relative_path": HELD},
        "test_scope",
        [EXACT, COARSE, IN_TEST],
        [UNTAGGED],
        id="test_scope",
    ),
    pytest.param(
        {"protocol": "quic"},
        "protocol",
        [EXACT, COARSE, IN_TEST],
        [UNTAGGED],
        id="protocol",
    ),
    pytest.param({"relative_path": TYPES}, "file", [], EVERY, id="untagged_file"),
]


class TestAScopedMatrixReturnsItsScopesRows:
    @pytest.mark.parametrize(("args", "read_as", "rows", "ids"), _SCOPED)
    async def test_the_rows_are_the_scopes_and_the_rest_are_ids(
        self, workspace, args, read_as, rows, ids
    ):
        data = await _matrix(workspace, **args)

        assert data["scope_reading"]["read_as"] == read_as
        assert _ids(data) == rows
        assert data["unasserted_ids"] == ids
        assert data["unasserted_total"] == len(ids)

    async def test_a_requirement_with_only_coarse_sites_keeps_its_row(self, workspace):
        data = await _matrix(workspace, relative_path=FRAME)

        row = next(row for row in data["matrix"] if row["id"] == COARSE)
        assert row["covered"] is False
        assert row["assertions"]
        assert not any(site["exact"] for site in row["assertions"])

    async def test_the_counts_read_every_requirement(self, workspace):
        frame = await _matrix(workspace, relative_path=FRAME)
        held = await _matrix(workspace, relative_path=HELD)

        assert (frame["total_requirements"], frame["covered"], frame["uncovered"]) == (
            4,
            1,
            3,
        )
        assert (held["total_requirements"], held["covered"], held["uncovered"]) == (
            4,
            2,
            2,
        )


class TestTheWholeModelMatrixIsUnchanged:
    async def test_every_requirement_is_a_row_and_no_id_is_listed(self, workspace):
        data = await _matrix(workspace)

        assert data["scope_reading"]["read_as"] == "whole_model"
        assert _ids(data) == EVERY
        assert "unasserted_ids" not in data
        assert "unasserted_total" not in data


class TestTheIdsAreCutLikeEveryList:
    async def test_max_items_cuts_the_ids_and_one_key_counts_them(self, workspace):
        data = await _matrix(workspace, relative_path=FRAME, max_items=1)

        assert _ids(data) == [EXACT]
        assert (data["matrix_truncated"], data["matrix_total"]) == (True, 2)
        assert data["unasserted_ids"] == [IN_TEST]
        assert data["unasserted_ids_truncated"] is True
        assert data["unasserted_total"] == 2
        assert "unasserted_ids_total" not in data

    async def test_zero_lists_every_id_uncut(self, workspace):
        data = await _matrix(workspace, relative_path=FRAME, max_items=0)

        assert data["unasserted_ids"] == [IN_TEST, UNTAGGED]
        assert data["unasserted_total"] == 2
        assert "unasserted_ids_truncated" not in data
        assert "matrix_truncated" not in data


class TestTheWholeResultKeepsEveryRow:
    async def test_the_preserved_output_holds_every_row(self, workspace):
        data = await _matrix(workspace, protocol="quic")

        whole = json.loads(preserved_bytes(workspace / QUIC, data["preserved_output"]))
        assert _ids(whole) == EVERY
        assert _ids(data) == [EXACT, COARSE, IN_TEST]


@pytest.fixture
def rendered(monkeypatch, workspace):
    """Replies rendered as a client receives them, with a Session folder."""
    yield from session_folder(monkeypatch, workspace)


class TestTheReplyTheModelReads:
    async def test_the_ids_follow_the_table_and_the_reply_names_its_whole(
        self, workspace, rendered
    ):
        text = reply_text(
            await _app(workspace).call_tool(
                "ivy_coverage", {"mode": "matrix", "relative_path": FRAME}
            )
        )

        assert f"| `{COARSE}` |" in text
        assert f"| `{UNTAGGED}` |" not in text
        ids = text.split("### No assertion in this scope (2)\n", 1)[1]
        assert ids.startswith(f"- `{IN_TEST}`\n- `{UNTAGGED}`")
        # Under max_items, nothing is truncated: the left-out rows alone are the
        # cut the closing line names, and the kept whole holds them.
        assert closing_line(text).startswith("*The whole result: `")
        (kept,) = kept_files(workspace)
        assert _ids(json.loads(kept.read_text())) == EVERY

    async def test_a_whole_model_reply_lists_no_ids(self, workspace, rendered):
        text = reply_text(
            await _app(workspace).call_tool("ivy_coverage", {"mode": "matrix"})
        )

        assert f"| `{UNTAGGED}` |" in text
        assert "No assertion in this scope" not in text


class TestTheFormatter:
    def _md(self, **extra) -> str:
        return format_tool_result(
            "ivy_coverage",
            {
                "total_requirements": 3,
                "covered": 0,
                "uncovered": 3,
                "matrix": [],
                **extra,
            },
        )

    def test_the_ids_are_listed_under_their_count(self):
        md = self._md(unasserted_ids=["a:1", "a:2"], unasserted_total=2)

        assert "### No assertion in this scope (2)\n- `a:1`\n- `a:2`" in md
        assert "more" not in md

    def test_a_cut_list_counts_what_it_leaves_out(self):
        md = self._md(
            unasserted_ids=["a:1", "a:2"],
            unasserted_total=5,
            unasserted_ids_truncated=True,
        )

        assert (
            "### No assertion in this scope (5)\n- `a:1`\n- `a:2`\n- ... and 3 more"
            in md
        )

    def test_no_list_no_heading(self):
        assert "No assertion in this scope" not in self._md()


class TestTheDescription:
    async def test_the_mode_field_names_the_ids_and_their_count(self, workspace):
        # The tool's description is held to its budget; the mode field says it.
        tools = {t.name: t for t in await _app(workspace).list_tools()}
        schema = tools["ivy_coverage"].inputSchema["properties"]["mode"]

        assert "whole_model" in schema["description"]
        assert "unasserted_ids" in schema["description"]
        assert "unasserted_total" in schema["description"]
