"""Tests for the five tool-description cuts (engine-landing 04, ivy-lsp half).

``ivy_workflow_state``, ``ivy_search``, ``ivy_coverage``, ``ivy_verify`` and
``ivy_visualize`` were over (or within a few characters of) the description
budget because per-parameter caveats, return shapes and interpretation
guidance sat in the docstring. The cut moves each parameter caveat into an
``Annotated[..., Field(description=...)]`` schema entry; shapes and guidance
go to the plugin catalog. This module pins:

1. the ``ivy_search`` ``note`` field states, at runtime, what the removed
   two-counter paragraph used to say (so the paragraph can go);
2. every parameter of the five tools, and of the eight in ``_OPENINGS``, has a
   non-empty schema description, with no length cap (the schema-truncation
   probe found the client does not truncate schema text);
3. the verbatim texts ruled on tickets 41 and 42;
4. ticket 42 R7: every key an ``ivy_visualize`` mode's description documents
   appears in that mode's real result;
5. the one layout of the eight descriptions in ``_OPENINGS``.
"""

from __future__ import annotations

import json
import re

import pytest

from ivy_lsp.mcp.context import ToolContext
from ivy_lsp.mcp.server import create_mcp_app
from ivy_lsp.mcp.tools.workflow_state import _KNOWN_WORKFLOWS
from tests.helpers.graph_views import three_read_vars_graph
from tests.helpers.mcp_helpers import extract_text, get_mcp_app
from tests.helpers.search_tool import (
    SearchContext,
    graph_without_manifests,
    registered_search,
    two_protocol_graph,
)

_CUT_TOOLS = (
    "ivy_workflow_state",
    "ivy_search",
    "ivy_coverage",
    "ivy_verify",
    "ivy_visualize",
)

# Ticket 41's row: the whole registered description of ivy_verify (458 chars),
# plus the one per-action sentence 41 keeps in the description for 22 (616),
# plus the Returns key and the sentence naming the preserved output (1025).
_VERIFY_DESCRIPTION = """Runs ivy_check on an Ivy file to verify formal properties.

Returns: {success, diagnostics: [{file, line, severity, message}], check_results, \
cached, duration_seconds, warnings?, journal_event_ids?, journal_protocol_dir?, \
full_output?, preserved_output?, recovered_from?, completed_at?}

When raw_output is left out (compact) or cut, full_output is the path of a file in the \
session's folder holding the checker's whole output (its list of checks, not a trace), \
or says why none was kept.

preserved_output names the run's whole output kept, never rotated, in the protocol's \
preserved-output store ({digest, size, sub_kind, protocol}), or says why none was kept.

Run ivy_compile first to catch compilation errors. For fast structural lint, use \
ivy_diagnostics mode=structural.

A per-action check (action=) is not an isolate verdict: only that action's \
preservation of the invariants is checked; initialization and properties are not.

IMPORTANT: verification takes 30s-10min depending on model complexity. Use \
compact=True (default) to reduce output size."""

# Ticket 41 ruling 2: ivy_verify's ``protocol`` Field text (174 chars).
_VERIFY_PROTOCOL_FIELD = (
    "Where this run's verify_result rows are journalled: the workflow's protocol, "
    'or "plugin". Never derived from relative_path; omitted means not journalled, '
    "and warnings say so."
)

# The whole registered description of ivy_visualize (1877 chars).
_VISUALIZE_DESCRIPTION = """Visualizes Ivy model structure.

It shows dependency graphs, state machines, layers, and action summaries.

Use it to understand a model before you change it: what an action affects, \
what constrains it, and where state is read and written.

Modes (each result also carries mode and scopeInfo):
- dependencies: action dependency graph: which action writes state that a \
requirement on another reads. Choose it to see what a change to an action affects → \
{nodes, edges, truncated}
- state_machine: state variables as nodes. An action gives a transition from each \
variable its requirements read to each one it writes; if it only reads, or only \
writes, between those. Choose it to see one variable's actions and their guards \
(state_var_filter: transitions from it to itself alone) → {nodes, transitions, \
truncated}
- layers: actions and state variables grouped by file or module. Choose it for \
a first look at an unknown model → {layers}
- summary: per-action file, requirement and state-var counts. Choose it to \
compare actions, or to find those with the most requirements (sort_by) → {rows, totals}
- requirements: per-action monitors, state variables and RFC tags, paged. \
Choose it to read what constrains one action (action_name) → {actions, pagination}

scopeInfo.scoped says whether a test scope narrowed the view; when false, it \
covers the whole model, or the protocol asked for. A view of a requirement graph that \
is not ready is empty and says nothing of the model: INCOMPLETE still_computing means \
try again shortly, ERROR model_not_ready that its build failed or found nothing to read.

For RFC coverage stats (not per-action), use ivy_coverage mode=stats instead; \
for the actions no monitor constrains, ivy_quality mode=suggestions; for the includes \
between files, ivy_analysis mode=includes; for one file's isolates and exports as Ivy \
itself reads them, ivy_model_info."""

# How eight descriptions open: one short sentence on what the tool does, then,
# below it, what else it covers.
_OPENINGS = {
    "ivy_status": (
        "Reports whether the Ivy tool server works.",
        "It covers whether Ivy can be imported, the tools offered, the runtime "
        "health, and running calls.",
    ),
    "ivy_analysis": (
        "Shows how Ivy files depend on each other.",
        "It covers include dependencies, test scopes, and endpoint mirrors.",
    ),
    "ivy_index": (
        "Builds or checks a protocol's stored index (.ivy-index/).",
        "It can also stop a running build. It never reloads a Language Server's "
        "model.",
    ),
    "ivy_diagnostics": (
        "Reports errors and warnings in Ivy files without compiling or proving them.",
        "It also covers include-name collisions and what ivy_verify has checked.",
    ),
    "ivy_quality": (
        "Suggests improvements to an Ivy spec.",
        "It can also check a protocol's files against a quality gate.",
    ),
    "ivy_compile": (
        "Checks that an Ivy file compiles with ivyc.",
        "It runs in this server's own interpreter, in a private folder removed "
        "after; it keeps no binary.",
    ),
    "ivy_visualize": (
        "Visualizes Ivy model structure.",
        "It shows dependency graphs, state machines, layers, and action summaries.",
    ),
    "ivy_workspace": (
        "Sets or shows the protocol or test this session works on.",
        "It can also list the groups to choose from and clear the scope.",
    ),
}

# The tools whose parameters each have a text of their own, and no Args block.
_DESCRIBED_TOOLS = tuple(dict.fromkeys([*_CUT_TOOLS, *_OPENINGS]))

# What each tool that once advised running ivy_index first says instead.
_INDEX_ADVICE_SENTENCES = {
    "ivy_index": "It never reloads a Language Server's model.",
    "ivy_diagnostics": (
        "IMPORTANT: full mode's semantic and coverage layers read the semantic model "
        "and the requirement graph; structural mode works without them."
    ),
    "ivy_coverage": (
        "Requirements come from the protocol directory's saved manifests "
        "(ivy_manifest mode=info)."
    ),
    "ivy_extract_requirements": (
        "It writes nothing: save a manifest's YAML in the protocol directory for "
        "ivy_coverage to read it."
    ),
}

_VISUALIZE_MODES = (
    "dependencies",
    "state_machine",
    "layers",
    "summary",
    "requirements",
)


# Each tool's input schema with every ``description`` key stripped: parameter
# names, order, types, defaults and the required set. Generated from the
# pre-change (HEAD 643b48c) signatures, which the cut must reproduce exactly.
# FastMCP builds the schema from the handler itself, so comparing the schema
# with the handler's signature is circular; this literal is not. ``scope`` left
# ivy_coverage and ivy_verify when no tool took a test's name any more.
_STRIPPED_SCHEMAS = {
    "ivy_workflow_state": {
        "properties": {
            "action": {
                "enum": [
                    "set",
                    "get",
                    "clear",
                    "get_build",
                    "set_build",
                    "append_journal",
                    "get_journal",
                    "record",
                    "standing",
                    "dossier",
                ],
                "title": "Action",
                "type": "string",
            },
            "workflow": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
                "title": "Workflow",
            },
            "phase": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
                "title": "Phase",
            },
            "protocol": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
                "title": "Protocol",
            },
            "state": {
                "anyOf": [
                    {"type": "string"},
                    {"additionalProperties": True, "type": "object"},
                    {"type": "null"},
                ],
                "default": None,
                "title": "State",
            },
            "act": {
                "anyOf": [
                    {
                        "enum": [
                            "determine",
                            "withdraw",
                            "correct",
                            "attach",
                            "open_ticket",
                            "claim",
                            "release",
                            "close",
                            "note",
                            "amend_ticket",
                            "defer",
                            "open_effort",
                            "close_effort",
                            "set_goal",
                            "amend_effort",
                        ],
                        "type": "string",
                    },
                    {"type": "null"},
                ],
                "default": None,
                "title": "Act",
            },
            "event_type": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
                "title": "Event Type",
            },
            "last_n": {"default": 20, "title": "Last N", "type": "integer"},
            "outcome": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
                "title": "Outcome",
            },
            "detail": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
                "title": "Detail",
            },
            "effort_id": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
                "title": "Effort Id",
            },
            "subject_prefix": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
                "title": "Subject Prefix",
            },
            "limit": {
                "anyOf": [{"type": "integer"}, {"type": "null"}],
                "default": None,
                "title": "Limit",
            },
        },
        "required": ["action"],
        "title": "ivy_workflow_stateArguments",
        "type": "object",
    },
    "ivy_search": {
        "properties": {
            "q": {"default": "", "title": "Q", "type": "string"},
            "protocol": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
                "title": "Protocol",
            },
            "limit": {"default": 25, "title": "Limit", "type": "integer"},
        },
        "title": "ivy_searchArguments",
        "type": "object",
    },
    "ivy_coverage": {
        "properties": {
            "mode": {
                "default": "stats",
                "enum": ["matrix", "stats", "gaps", "diff"],
                "title": "Mode",
                "type": "string",
            },
            "relative_path": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
                "title": "Relative Path",
            },
            "protocol": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
                "title": "Protocol",
            },
            "compact": {"default": True, "title": "Compact", "type": "boolean"},
            "max_items": {"default": 50, "title": "Max Items", "type": "integer"},
        },
        "title": "ivy_coverageArguments",
        "type": "object",
    },
    "ivy_verify": {
        "properties": {
            "relative_path": {"title": "Relative Path", "type": "string"},
            "isolate": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
                "title": "Isolate",
            },
            "use_cache": {"default": False, "title": "Use Cache", "type": "boolean"},
            "compact": {"default": True, "title": "Compact", "type": "boolean"},
            "timeout": {"default": 120.0, "title": "Timeout", "type": "number"},
            "fan_out": {"default": False, "title": "Fan Out", "type": "boolean"},
            "protocol": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
                "title": "Protocol",
            },
            # Engine Landing 22: appended, so every earlier position is kept.
            "action": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
                "title": "Action",
            },
            "seed": {
                "anyOf": [{"type": "integer"}, {"type": "null"}],
                "default": None,
                "title": "Seed",
            },
        },
        "required": ["relative_path"],
        "title": "ivy_verifyArguments",
        "type": "object",
    },
    "ivy_visualize": {
        "properties": {
            "mode": {
                "default": "dependencies",
                "enum": [
                    "dependencies",
                    "state_machine",
                    "layers",
                    "summary",
                    "requirements",
                ],
                "title": "Mode",
                "type": "string",
            },
            "relative_path": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
                "title": "Relative Path",
            },
            "protocol": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
                "title": "Protocol",
            },
            "include_state_vars": {
                "default": False,
                "title": "Include State " "Vars",
                "type": "boolean",
            },
            "state_var_filter": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
                "title": "State Var Filter",
            },
            "group_by": {
                "default": "file",
                "enum": ["file", "module"],
                "title": "Group By",
                "type": "string",
            },
            "max_items": {"default": 50, "title": "Max Items", "type": "integer"},
            "sort_by": {
                "anyOf": [
                    {"enum": ["name", "requirement_count"], "type": "string"},
                    {"type": "null"},
                ],
                "default": None,
                "title": "Sort By",
            },
            "action_name": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
                "title": "Action Name",
            },
            "action_file": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
                "title": "Action File",
            },
            "offset": {"default": 0, "title": "Offset", "type": "integer"},
            "limit": {
                "anyOf": [{"type": "integer"}, {"type": "null"}],
                "default": None,
                "title": "Limit",
            },
        },
        "title": "ivy_visualizeArguments",
        "type": "object",
    },
}


@pytest.fixture(scope="module")
def app():
    """The real FastMCP app, built once (registration only, no I/O)."""
    ctx = ToolContext(root="/tmp/test-tool-description-cuts")
    return create_mcp_app(ctx)


async def _tool(app, name):
    tools = {t.name: t for t in await app.list_tools()}
    return tools[name]


# ---------------------------------------------------------------------------
# 1. ivy_search: the runtime ``note`` carries the removed interpretation text.
# ---------------------------------------------------------------------------


class TestSearchNoteCarriesTheInterpretation:
    @pytest.mark.mcp
    async def test_corpus_size_zero_note_says_the_scope_matched_nothing(self, tmp_path):
        """corpus_size 0: the note says nothing was searched, not that q missed."""
        (tmp_path / "protocol-testing" / "coap").mkdir(parents=True)
        ctx = SearchContext(two_protocol_graph(), root=str(tmp_path))
        result = await registered_search(ctx)(q="zzz", protocol="coap")
        assert result["corpus_size"] == 0
        note = result["note"]
        assert "empty" in note
        assert "nothing was searched" in note
        assert "not that the query missed" in note

    @pytest.mark.mcp
    async def test_described_records_zero_note_says_a_miss_proves_nothing(self):
        """described_records 0: the note says the RFC half matched empty strings."""
        tool_fn = registered_search(SearchContext(two_protocol_graph()))
        result = await tool_fn(q="zzz", protocol="quic")
        assert result["corpus_size"] == 1
        assert result["described_records"] == 0
        note = result["note"]
        assert "empty strings" in note
        assert "proves nothing" in note

    @pytest.mark.mcp
    async def test_described_records_zero_note_names_which_of_two_causes(self):
        """The note says untagged scope vs manifests-never-loaded, unconfusably."""
        loaded = registered_search(SearchContext(two_protocol_graph()))
        absent = registered_search(SearchContext(graph_without_manifests()))
        untagged = (await loaded(q="zzz", protocol="quic"))["note"]
        no_manifests = (await absent(q="zzz"))["note"]
        assert "not a broken workspace" in untagged
        assert "appear not to have loaded" in no_manifests

    @pytest.mark.mcp
    async def test_no_note_when_both_counters_are_nonzero(self):
        """A real miss carries no note: the note is present only on a zero counter."""
        tool_fn = registered_search(SearchContext(two_protocol_graph()))
        result = await tool_fn(q="zzz", protocol="bgp")
        assert result["corpus_size"] == 2
        assert result["described_records"] == 1
        assert "note" not in result


# ---------------------------------------------------------------------------
# 2. Schema: every parameter of these tools carries a description.
# ---------------------------------------------------------------------------


def _strip_descriptions(node):
    if isinstance(node, dict):
        return {
            k: _strip_descriptions(v) for k, v in node.items() if k != "description"
        }
    if isinstance(node, list):
        return [_strip_descriptions(v) for v in node]
    return node


class TestSignaturesUnchanged:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool_name", _CUT_TOOLS)
    async def test_input_schema_minus_descriptions_matches_the_snapshot(
        self, app, tool_name
    ):
        """Names, order, types, defaults and required set are the pre-change ones."""
        tool = await _tool(app, tool_name)
        assert _strip_descriptions(tool.inputSchema) == _STRIPPED_SCHEMAS[tool_name]
        assert list(tool.inputSchema["properties"]) == list(
            _STRIPPED_SCHEMAS[tool_name]["properties"]
        )


class TestEveryParameterIsDescribed:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool_name", _DESCRIBED_TOOLS)
    async def test_every_schema_property_has_a_nonempty_description(
        self, app, tool_name
    ):
        tool = await _tool(app, tool_name)
        properties = tool.inputSchema["properties"]
        missing = [
            name
            for name, schema in properties.items()
            if not str(schema.get("description", "")).strip()
        ]
        assert missing == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool_name", _DESCRIBED_TOOLS)
    async def test_the_args_block_left_the_docstring(self, app, tool_name):
        """The Args: block's content lives in Field(description=) now."""
        tool = await _tool(app, tool_name)
        assert "Args:" not in tool.description

    @pytest.mark.asyncio
    async def test_workflow_field_names_the_six_canonical_workflows(self, app):
        tool = await _tool(app, "ivy_workflow_state")
        text = tool.inputSchema["properties"]["workflow"]["description"]
        assert _KNOWN_WORKFLOWS == {
            "build",
            "refine",
            "experiment",
            "review",
            "triage",
            "meta",
        }
        for name in _KNOWN_WORKFLOWS:
            assert f'"{name}"' in text
        for retired in ("scaffold", "navigate"):
            assert retired not in text

    @pytest.mark.asyncio
    async def test_outcome_field_names_the_four_closed_values(self, app):
        tool = await _tool(app, "ivy_workflow_state")
        text = tool.inputSchema["properties"]["outcome"]["description"]
        for value in ("completed", "abandoned", "expired", "superseded"):
            assert value in text

    @pytest.mark.asyncio
    async def test_detail_field_states_the_truncation(self, app):
        tool = await _tool(app, "ivy_workflow_state")
        text = tool.inputSchema["properties"]["detail"]["description"]
        assert "500" in text

    @pytest.mark.asyncio
    async def test_workflow_state_protocol_field_states_the_write_contract(self, app):
        tool = await _tool(app, "ivy_workflow_state")
        text = tool.inputSchema["properties"]["protocol"]["description"]
        for fragment in (
            "plugin",
            "set",
            "clear",
            "append_journal",
            "set_build",
            "record",
            "dossier",
        ):
            assert fragment in text

    @pytest.mark.asyncio
    async def test_workflow_state_state_field_states_the_hand_kept_rule(self, app):
        tool = await _tool(app, "ivy_workflow_state")
        text = tool.inputSchema["properties"]["state"]["description"]
        for fragment in (
            "`decisions`",
            "`layers`",
            "`tracks`",
            "`open_items`",
            "kept",
            "refused",
        ):
            assert fragment in text

    @pytest.mark.asyncio
    async def test_coverage_relative_path_field_carries_the_full_resolution_rule(
        self, app
    ):
        tool = await _tool(app, "ivy_coverage")
        text = tool.inputSchema["properties"]["relative_path"]["description"]
        for fragment in (
            "directory",
            "test scope",
            "itself",
            "no_test_scope",
            "scope_reading",
        ):
            assert fragment in text

    @pytest.mark.asyncio
    async def test_visualize_max_items_field_states_the_zero_and_total_rule(self, app):
        tool = await _tool(app, "ivy_visualize")
        text = tool.inputSchema["properties"]["max_items"]["description"]
        assert "50" in text
        assert "total_<list>" in text


# ---------------------------------------------------------------------------
# 3. Verbatim texts ruled on tickets 41 and 42.
# ---------------------------------------------------------------------------


class TestTheLayoutOfTheEight:
    """Purpose, coverage, use case, modes, how to read the reply, other tools."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool_name", _OPENINGS)
    async def test_the_use_case_stands_after_the_opening(self, app, tool_name):
        tool = await _tool(app, tool_name)
        assert re.match(r"Use it (to|when) ", tool.description.split("\n\n")[2])

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool_name", _OPENINGS)
    async def test_each_mode_or_action_says_when_to_choose_it(self, app, tool_name):
        tool = await _tool(app, tool_name)
        properties = tool.inputSchema["properties"]
        chosen = properties.get("mode", properties.get("action", {})).get("enum", [])
        lines = tool.description.splitlines()
        for value in chosen:
            assert [
                line
                for line in lines
                if line.startswith(f"- {value}: ") and "Choose it " in line
            ], value

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool_name", _OPENINGS)
    async def test_the_last_paragraph_names_another_tool(self, app, tool_name):
        names = {tool.name for tool in await app.list_tools()} - {tool_name}
        last = (await _tool(app, tool_name)).description.split("\n\n")[-1]
        assert names & set(re.findall(r"ivy_\w+", last))


class TestVerbatimTexts:
    @pytest.mark.asyncio
    async def test_ivy_verify_description_is_verbatim(self, app):
        tool = await _tool(app, "ivy_verify")
        assert tool.description == _VERIFY_DESCRIPTION
        # 1025, plus the recovered answer's ", recovered_from?, completed_at?".
        assert len(tool.description) == 1057

    @pytest.mark.asyncio
    async def test_ivy_verify_protocol_field_is_verbatim(self, app):
        tool = await _tool(app, "ivy_verify")
        text = tool.inputSchema["properties"]["protocol"]["description"]
        assert text == _VERIFY_PROTOCOL_FIELD
        assert len(text) == 174

    @pytest.mark.asyncio
    async def test_ivy_visualize_description_is_verbatim(self, app):
        tool = await _tool(app, "ivy_visualize")
        assert tool.description == _VISUALIZE_DESCRIPTION
        assert len(tool.description) == 1877

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("tool_name", "opening"), _OPENINGS.items())
    async def test_the_description_opens_with_what_the_tool_does(
        self, app, tool_name, opening
    ):
        tool = await _tool(app, tool_name)
        assert tuple(tool.description.split("\n\n")[:2]) == opening

    @pytest.mark.asyncio
    async def test_ivy_index_no_longer_advertises_fast_as_a_fallback(self, app):
        """Ticket 23: fast=True is a bootstrap, never a fallback; sentence deleted."""
        tool = await _tool(app, "ivy_index")
        assert "Use fast=True for Tier 2" not in tool.description
        assert (
            "IMPORTANT: a full build of hundreds of files can take over 10 min."
        ) in tool.description

    @pytest.mark.asyncio
    async def test_ivy_coverage_names_the_window_and_what_ivy_index_does(self, app):
        """ivy_coverage names the window and no longer advises ivy_index first."""
        tool = await _tool(app, "ivy_coverage")
        assert "Run ivy_index first" not in tool.description
        assert (
            "analysed.files < analysed.of (a Language Server still analysing) answers "
            "INCOMPLETE still_computing over the analysed files only."
        ) in tool.description
        assert (
            "ivy_index rewrites a protocol's stored index; it never reloads a Language "
            "Server's model."
        ) in tool.description

    @pytest.mark.asyncio
    async def test_descriptions_advise_ivy_index_only_where_it_changes_the_next_read(
        self, app
    ):
        """No registered text makes ivy_index a prerequisite of another tool.

        Running ivy_index changes nothing those tools read next, so each one that
        carried the advice says instead what is true: what ivy_index builds and
        where coverage's requirements come from. A .ivy file added since the server
        started is listed at the next call's look at the folders, so ivy_analysis
        names ivy_index for it no more.
        """
        tools = {t.name: t for t in await app.list_tools()}
        for tool in tools.values():
            texts = [tool.description or ""] + [
                schema.get("description", "")
                for schema in tool.inputSchema["properties"].values()
            ]
            for text in texts:
                assert "ivy_index first" not in text, tool.name
                assert "Run before ivy_coverage" not in text, tool.name
        for name, sentence in _INDEX_ADVICE_SENTENCES.items():
            assert sentence in tools[name].description, name
        analysis = tools["ivy_analysis"].description
        assert "ivy_index" not in analysis
        assert "added since the server started" not in analysis

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool_name", _CUT_TOOLS)
    async def test_no_changelog_prose_survives(self, app, tool_name):
        tool = await _tool(app, tool_name)
        assert "journal map ticket" not in tool.description
        assert "This line used to give" not in tool.description
        for schema in tool.inputSchema["properties"].values():
            text = schema.get("description", "")
            assert "journal map ticket" not in text
            assert "This line used to give" not in text


# ---------------------------------------------------------------------------
# 4. Ticket 42 R7: every documented key appears in a real result.
# ---------------------------------------------------------------------------


def _documented_keys(description: str, mode: str) -> list[str]:
    """Parse ``- <mode>: ... → {a, b, c}`` from a registered description."""
    for line in description.splitlines():
        match = re.match(rf"^- {re.escape(mode)}: .*→ \{{([^}}]*)\}}\s*$", line)
        if match:
            return [key.strip() for key in match.group(1).split(",") if key.strip()]
    raise AssertionError(f"no '→ {{...}}' line documented for mode {mode!r}")


class TestVisualizeDocumentedKeysAreReturned:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", _VISUALIZE_MODES)
    async def test_every_documented_key_is_in_the_result(self, tmp_path, mode):
        mcp = get_mcp_app(str(tmp_path), three_read_vars_graph())
        tools = {t.name: t for t in await mcp.list_tools()}
        keys = _documented_keys(tools["ivy_visualize"].description, mode)
        assert keys, f"mode {mode!r} documents no keys"

        result = await mcp.call_tool("ivy_visualize", {"mode": mode})
        parsed = json.loads(extract_text(result))

        missing = [key for key in keys if key not in parsed]
        assert missing == [], f"mode {mode!r} result lacks documented keys {missing}"


_COVERAGE_MODES = ("matrix", "stats", "gaps", "diff")


def _documented_coverage_keys(description: str, mode: str) -> list[str]:
    """Parse ``- <mode>: ... -> {a, b}`` (or ``→``) from ivy_coverage's text."""
    for line in description.splitlines():
        match = re.match(rf"^- {re.escape(mode)}: .*(?:->|→) \{{([^}}]*)\}}\s*$", line)
        if match:
            keys = [k.strip() for k in match.group(1).split(",") if k.strip()]
            return [k.rstrip("[]{}?") for k in keys]
    raise AssertionError(f"no '-> {{...}}' line documented for mode {mode!r}")


class TestCoverageDocumentedKeysAreReturned:
    """Mirror of 42 R7 for ivy_coverage: a documented key must really be returned."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", _COVERAGE_MODES)
    async def test_every_documented_key_is_in_the_result(
        self, coarse_tag_workspace, mode
    ):
        mcp = get_mcp_app(workspace_root=str(coarse_tag_workspace))
        tools = {t.name: t for t in await mcp.list_tools()}
        keys = _documented_coverage_keys(tools["ivy_coverage"].description, mode)
        assert keys, f"mode {mode!r} documents no keys"

        if mode == "diff":  # diff compares against a prior stats baseline
            await mcp.call_tool("ivy_coverage", {"mode": "stats"})
        result = await mcp.call_tool("ivy_coverage", {"mode": mode})
        parsed = json.loads(extract_text(result))
        assert parsed.get("success") is not False, parsed

        missing = [key for key in keys if key not in parsed]
        assert missing == [], f"mode {mode!r} result lacks documented keys {missing}"
