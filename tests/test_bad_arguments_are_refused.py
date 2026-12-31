"""Per tool, a bad value of each argument is refused by name, and nothing runs.

A bad value is the caller's to put right: ERROR ``invalid_argument``, or ERROR
``file_not_found`` for a path that is not there. It never reads ``internal_error``,
which says that the server is at fault, and it is never replaced by a default.

``_REFUSED`` holds the calls and ``_TAKES_ANY`` the arguments that have no bad value,
each with its reason. Together with the arguments whose schema lists their values,
which are refused before a handler runs, they name every argument of every
registered tool: a new argument fails here until it is put in one of the two.
"""

import asyncio
import json
import re
import subprocess

import pytest

from ivy_lsp.core.semantic.readback import witness_hash
from ivy_lsp.mcp.tools import verification
from tests.helpers.fake_urlopen import URLOPEN
from tests.helpers.iut_tool import panther_root
from tests.helpers.mcp_helpers import get_mcp_app
from tests.helpers.pattern_fixtures import write_pattern_catalog
from tests.helpers.reply import reply_header
from tests.helpers.scripted_interpreter import ScriptedInterpreter
from tests.helpers.search_tool import two_protocol_graph

pytestmark = [
    pytest.mark.unit,
    pytest.mark.mcp,
    pytest.mark.usefixtures("no_panther_on_path"),
]

_MODEL = "protocol-testing/bgp/model.ivy"
_RFC = "protocol-testing/bgp/rfc.txt"
_GONE = "protocol-testing/bgp/gone.ivy"
_OUTSIDE = "../outside.ivy"

_INVALID = "invalid_argument"
_MISSING = "file_not_found"

_CATALOG = """patterns:
  serdes:
    templates: {binary_ser: a.ivy, binary_deser: a.ivy}
  variants:
    templates: {frame: a.ivy}
  shim:
    templates: {main: a.ivy}
  module:
    templates: {main: a.ivy}
  entity:
    templates: {symmetric: a.ivy}
"""


def _path_cases(**call):
    """A path that is not there, and one that leaves the workspace."""
    return [
        ({**call, "relative_path": _GONE}, _MISSING),
        ({**call, "relative_path": _OUTSIDE}, _INVALID),
    ]


def _file_cases(**call):
    """The same, and no path at all, for a tool that needs one."""
    none = [({**call, "relative_path": path}, _INVALID) for path in ("", "  ")]
    return [*_path_cases(**call), *none]


def _ivy_file_cases():
    """The same, and a file that Ivy cannot read as a model."""
    return [*_file_cases(), ({"relative_path": _RFC}, _INVALID)]


def _scaffold(**call):
    return {"mode": "scaffold", "protocol": "bgp", **call}


def _state(action, **call):
    return {"action": action, "protocol": "bgp", **call}


_ON_MODEL = {"relative_path": _MODEL}
_PREPARE = {
    "mode": "prepare",
    "formula_text": "p(X)",
    "kind": "invariant",
    "line": 4,
    **_ON_MODEL,
}
_RECORD = {
    "mode": "record",
    "witness_hash": witness_hash("p(X)", "invariant"),
    "rendering": "r",
    "protocol": "bgp",
}
_ANSWER = {
    "mode": "answer",
    "witness_hash": _RECORD["witness_hash"],
    "req_ids": ["rfc1:1"],
    "answer": "matches",
    "protocol": "bgp",
}
_SECTION = {"mode": "section", "number": "9000", "section": "1"}
_IMPACT = {
    "mode": "impact",
    "type_name": "t",
    "change_type": "add_field",
    "protocol": "bgp",
}
_DIAGNOSTIC_MODES = ("full", "structural", "collisions", "dashboard")
_IUT = {"protocol": "bgp", "test_name": "t", "iut_name": "frr_bgp"}

#: ``{(tool, argument): [(the call, the reason), ...]}``. Every other argument of a
#: call is a good one, so the refusal can only be about the one it is filed under.
_REFUSED = {
    ("ivy_verify", "relative_path"): _ivy_file_cases(),
    ("ivy_verify", "isolate"): [({**_ON_MODEL, "isolate": "a b"}, _INVALID)],
    ("ivy_verify", "timeout"): [
        ({**_ON_MODEL, "timeout": -1}, _INVALID),
        ({**_ON_MODEL, "timeout": 0}, _INVALID),
        ({**_ON_MODEL, "timeout": 1e6}, _INVALID),
    ],
    ("ivy_verify", "protocol"): [
        ({**_ON_MODEL, "protocol": "nosuch"}, _INVALID),
        ({**_ON_MODEL, "protocol": "../bgp"}, _INVALID),
    ],
    ("ivy_verify", "action"): [
        ({**_ON_MODEL, "action": "act"}, _INVALID),
        ({**_ON_MODEL, "action": "a b", "isolate": "c"}, _INVALID),
        ({**_ON_MODEL, "action": "a", "isolate": "c", "fan_out": True}, _INVALID),
    ],
    ("ivy_verify", "seed"): [({**_ON_MODEL, "seed": -1}, _INVALID)],
    ("ivy_compile", "relative_path"): _ivy_file_cases(),
    ("ivy_compile", "target"): [
        ({**_ON_MODEL, "target": "a b"}, _INVALID),
        ({**_ON_MODEL, "target": ""}, _INVALID),
    ],
    ("ivy_compile", "isolate"): [({**_ON_MODEL, "isolate": "a b"}, _INVALID)],
    ("ivy_compile", "protocol"): [({**_ON_MODEL, "protocol": "nosuch"}, _INVALID)],
    ("ivy_model_info", "relative_path"): _ivy_file_cases(),
    ("ivy_model_info", "isolate"): [({**_ON_MODEL, "isolate": "a b"}, _INVALID)],
    ("ivy_diagnostics", "relative_path"): [
        *_file_cases(mode="full"),
        *_file_cases(mode="structural"),
        ({}, _INVALID),
    ],
    ("ivy_diagnostics", "layers"): [
        ({**_ON_MODEL, "mode": mode, "layers": layers}, _INVALID)
        for mode in _DIAGNOSTIC_MODES
        for layers in (["nosuch"], [])
    ],
    ("ivy_diagnostics", "min_severity"): [
        ({**_ON_MODEL, "mode": mode, "min_severity": "fatal"}, _INVALID)
        for mode in _DIAGNOSTIC_MODES
    ],
    ("ivy_status", "call_id"): [({"mode": "health", "call_id": "x"}, _INVALID)],
    ("ivy_analysis", "relative_path"): [
        *_file_cases(mode="includes"),
        *_file_cases(mode="scope"),
        ({"mode": "scope"}, _INVALID),
    ],
    ("ivy_analysis", "detail"): [({"mode": "includes", "detail": "all"}, _INVALID)],
    ("ivy_analysis", "limit"): [({"mode": "includes", "limit": -1}, _INVALID)],
    ("ivy_index", "protocol"): [
        ({"protocol": "nosuch"}, _INVALID),
        ({"protocol": "../bgp"}, _INVALID),
    ],
    ("ivy_coverage", "relative_path"): _path_cases(mode="stats"),
    ("ivy_coverage", "protocol"): [({"mode": "stats", "protocol": "nosuch"}, _INVALID)],
    ("ivy_extract_requirements", "rfc_text"): [({"rfc_text": ""}, _INVALID)],
    ("ivy_extract_requirements", "rfc_name"): [
        ({"rfc_text": "It MUST.", "mode": "manifest"}, _INVALID)
    ],
    ("ivy_extract_requirements", "protocol"): [
        ({"rfc_text": "It MUST.", "protocol": "../bgp"}, _INVALID)
    ],
    ("ivy_extract_requirements", "rfc_source"): [
        ({"rfc_source": "nosuch"}, _INVALID),
        ({"rfc_source": "https://"}, _INVALID),
        ({"rfc_source": "/gone/rfc.txt"}, _MISSING),
    ],
    ("ivy_extract_requirements", "sections"): [
        ({"rfc_source": _RFC, "sections": "99"}, _INVALID)
    ],
    ("ivy_manifest", "protocol"): [({"protocol": "../bgp"}, _INVALID)],
    ("ivy_manifest", "rfc_source"): [
        ({"mode": "refresh"}, _INVALID),
        ({"mode": "refresh", "rfc_source": "nosuch"}, _INVALID),
        ({"mode": "refresh", "rfc_source": "https://"}, _INVALID),
        ({"mode": "refresh", "rfc_source": "/gone/rfc.txt"}, _MISSING),
    ],
    ("ivy_readback", "relative_path"): [
        ({**_PREPARE, "relative_path": _GONE}, _MISSING),
        ({**_PREPARE, "relative_path": _OUTSIDE}, _INVALID),
        ({**_PREPARE, "relative_path": None}, _INVALID),
    ],
    ("ivy_readback", "line"): [
        ({**_PREPARE, "line": line}, _INVALID) for line in (0, 2, 99)
    ],
    ("ivy_readback", "formula_text"): [
        ({**_PREPARE, "formula_text": text}, _INVALID) for text in (" ", "p(Y)")
    ],
    ("ivy_readback", "kind"): [({**_PREPARE, "kind": "nosuch"}, _INVALID)],
    ("ivy_readback", "rendering"): [({**_RECORD, "rendering": ""}, _INVALID)],
    ("ivy_readback", "witness_hash"): [
        ({**call, "witness_hash": ""}, _INVALID) for call in (_RECORD, _ANSWER)
    ],
    ("ivy_readback", "req_ids"): [({**_ANSWER, "req_ids": []}, _INVALID)],
    ("ivy_readback", "protocol"): [
        ({"mode": "report", "protocol": "nosuch"}, _INVALID),
        ({"mode": "report"}, _INVALID),
    ],
    ("ivy_search", "q"): [({"q": " "}, _INVALID)],
    ("ivy_search", "protocol"): [({"q": "x", "protocol": "nosuch"}, _INVALID)],
    ("ivy_search", "limit"): [({"q": "x", "limit": 0}, _INVALID)],
    ("ivy_visualize", "relative_path"): _path_cases(mode="layers"),
    ("ivy_visualize", "protocol"): [
        ({"mode": "layers", "protocol": "nosuch"}, _INVALID)
    ],
    ("ivy_visualize", "action_file"): [
        (
            {"mode": "requirements", "action_name": "a", "action_file": _GONE},
            _MISSING,
        )
    ],
    ("ivy_visualize", "offset"): [({"mode": "summary", "offset": -1}, _INVALID)],
    ("ivy_visualize", "limit"): [({"mode": "summary", "limit": -1}, _INVALID)],
    ("ivy_patterns", "protocol"): [
        ({"protocol": "nosuch"}, _INVALID),
        ({"mode": "check", "protocol": "nosuch"}, _INVALID),
    ],
    ("ivy_patterns", "pattern"): [
        (_scaffold(pattern="nosuch"), _INVALID),
        (_scaffold(), _INVALID),
    ],
    ("ivy_patterns", "reference_protocol"): [
        (
            {"mode": "compare", "protocol": "bgp", "reference_protocol": "nosuch"},
            _INVALID,
        )
    ],
    ("ivy_patterns", "wire_format"): [
        (_scaffold(pattern="serdes", wire_format="nosuch"), _INVALID),
        (_scaffold(pattern="shim", wire_format="nosuch"), _INVALID),
    ],
    ("ivy_patterns", "role_type"): [
        (_scaffold(pattern="entity", role_type="nosuch"), _INVALID)
    ],
    ("ivy_patterns", "variant_names"): [
        (_scaffold(pattern="variants", variant_names=["a b"]), _INVALID)
    ],
    ("ivy_patterns", "roles"): [
        (_scaffold(pattern="entity", role_type="symmetric", roles=["a b"]), _INVALID)
    ],
    ("ivy_quality", "relative_path"): _path_cases(mode="suggestions"),
    ("ivy_quality", "protocol"): [
        ({"mode": "gate", "protocol": "nosuch"}, _INVALID),
        ({"mode": "gate"}, _INVALID),
    ],
    ("ivy_quality", "gate_level"): [
        ({"mode": "gate", "protocol": "bgp", "gate_level": "nosuch"}, _INVALID)
    ],
    ("ivy_workspace", "group"): [
        ({"action": "set", "group": "nosuch"}, _INVALID),
        ({"action": "set"}, _INVALID),
    ],
    ("ivy_workspace", "relative_path"): _path_cases(action="set"),
    ("ivy_workspace", "roles"): [
        ({"action": "set", **_ON_MODEL, "roles": "server"}, _INVALID)
    ],
    ("ivy_propagation", "type_name"): [
        ({**_IMPACT, "type_name": "nosuch", "mode": mode}, _INVALID)
        for mode in ("variants", "serdes", "impact")
    ],
    ("ivy_propagation", "change_type"): [
        ({**_IMPACT, "change_type": "nosuch"}, _INVALID),
        ({**_IMPACT, "change_type": ""}, _INVALID),
    ],
    ("ivy_propagation", "protocol"): [({**_IMPACT, "protocol": "nosuch"}, _INVALID)],
    ("ivy_iut_test", "protocol"): [({**_IUT, "protocol": "nosuch"}, _INVALID)],
    ("ivy_iut_test", "test_name"): [({**_IUT, "test_name": " "}, _INVALID)],
    ("ivy_iut_test", "iut_name"): [({**_IUT, "iut_name": "nosuch"}, _INVALID)],
    ("ivy_iut_test", "timeout"): [
        ({**_IUT, "timeout": 0}, _INVALID),
        ({**_IUT, "timeout": 10**6}, _INVALID),
    ],
    ("ivy_iut_test", "config_path"): [
        ({**_IUT, "config_path": "/outside.yaml"}, _INVALID),
        ({**_IUT, "config_path": "gone.yaml"}, _MISSING),
    ],
    ("ivy_workflow_state", "workflow"): [(_state("set", phase="p"), _INVALID)],
    ("ivy_workflow_state", "phase"): [(_state("set", workflow="build"), _INVALID)],
    ("ivy_workflow_state", "protocol"): [
        ({"action": action, "protocol": protocol}, _INVALID)
        for action in ("get", "clear", "get_build", "get_journal")
        for protocol in ("nosuch", "../bgp")
    ],
    ("ivy_workflow_state", "state"): [
        (_state("set_build"), _INVALID),
        (_state("set_build", state="{"), _INVALID),
        (_state("set_build", state="3"), _INVALID),
        (_state("append_journal", event_type="decision", state="{"), _INVALID),
        (_state("record", act="determine", state="3"), _INVALID),
    ],
    ("ivy_workflow_state", "event_type"): [
        (_state("append_journal"), _INVALID),
        (_state("append_journal", event_type="nosuch"), _INVALID),
    ],
    ("ivy_workflow_state", "last_n"): [(_state("get_journal", last_n=0), _INVALID)],
    ("ivy_workflow_state", "effort_id"): [
        (_state("standing", effort_id="nosuch"), _INVALID),
        (_state("dossier", effort_id="nosuch"), _INVALID),
    ],
    ("ivy_workflow_state", "limit"): [(_state("standing", limit=0), _INVALID)],
    ("ivy_rfc", "number"): [
        ({"mode": "get"}, _INVALID),
        ({"mode": "get", "number": "nosuch"}, _INVALID),
        ({"mode": "get", "number": " "}, _INVALID),
        ({"mode": "get", "number": "gone.txt"}, _INVALID),
        ({"mode": "get", "number": "here.txt"}, _INVALID),
        ({"mode": "get", "number": "draft-"}, _INVALID),
        ({"mode": "get", "format": "metadata", "number": "draft-a-b"}, _INVALID),
        ({**_SECTION, "number": "here.txt"}, _INVALID),
    ],
    ("ivy_rfc", "query"): [({"mode": "search", "query": " "}, _INVALID)],
    ("ivy_rfc", "section"): [({**_SECTION, "section": " "}, _INVALID)],
    ("ivy_rfc", "limit"): [({"mode": "search", "query": "x", "limit": 0}, _INVALID)],
    ("ivy_rfc", "protocol"): [({**_SECTION, "protocol": "nosuch"}, _INVALID)],
    ("ivy_assumptions", "relative_path"): _ivy_file_cases(),
}

_FILTER = "a filter: a text that nothing matches is an empty answer"
_KEPT = "kept as the caller words it"
_UNCUT = "0 or less cuts no list"

#: ``{(tool, argument): why no value of it is a bad one}``.
_TAKES_ANY = {
    ("ivy_coverage", "max_items"): _UNCUT,
    ("ivy_quality", "line"): "0 or less is no line",
    ("ivy_quality", "max_items"): _UNCUT,
    ("ivy_rfc", "max_items"): _UNCUT,
    ("ivy_visualize", "max_items"): _UNCUT,
    ("ivy_extract_requirements", "base_section"): _KEPT,
    ("ivy_readback", "model"): _KEPT,
    ("ivy_visualize", "action_name"): _FILTER,
    ("ivy_visualize", "state_var_filter"): _FILTER,
    ("ivy_workflow_state", "detail"): _KEPT,
    ("ivy_workflow_state", "outcome"): "an unknown word is recorded as unspecified",
    ("ivy_workflow_state", "subject_prefix"): _FILTER,
    ("ivy_iut_test", "extra_params"): "PANTHER alone knows its parameters",
    ("ivy_iut_test", "version"): "PANTHER alone knows an implementation's versions",
}


class _Watch:
    """What a call ran, fetched or wrote under the workspace's PANTHER root."""

    def __init__(self, root, interpreter):
        self._root = root
        self._interpreter = interpreter
        self.started: list = []
        self._before = self._files()

    def _files(self):
        return {
            str(path): (path.stat().st_mtime_ns, path.stat().st_size)
            for path in self._root.rglob("*")
        }

    def start(self, *args, **_kwargs):
        """Stand where a process or a fetch starts: note it, and refuse it."""
        self.started.append(args)
        raise OSError("a refused call starts nothing")

    def seen(self):
        """Every trace so far; empty when the call did nothing."""
        now = self._files()
        changed = {
            path
            for path in now | self._before
            if now.get(path) != (self._before.get(path))
        }
        return [*self._interpreter.calls, *self.started, *sorted(changed)]


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """The registered tools over a small workspace, and a watch on what they do."""
    monkeypatch.delenv("IVY_LSP_RAW_JSON", raising=False)
    root, inner = panther_root(tmp_path, "#!/bin/sh\nexit 0\n")
    bgp = inner / "protocol-testing" / "bgp"
    bgp.mkdir(parents=True)
    # Its layer makes it a workspace group, so another name is a bad one.
    layer = {"id": "bgp", "include_paths": ["protocol-testing/bgp"]}
    marker = {"version": 3, "workspace_layers": [layer]}
    (inner / ".ivyworkspace").write_text(json.dumps(marker))
    (bgp / "model.ivy").write_text(
        "#lang ivy1.7\ntype t\nrelation p(X:t)\ninvariant p(X) # [rfc1:1]\n"
    )
    (bgp / "rfc.txt").write_text("1.  Scope\n\n   A speaker MUST answer.\n")
    # A file that a number could name, where the server runs.
    (inner / "here.txt").write_text("1.  Scope\n\n   A speaker MUST answer.\n")
    write_pattern_catalog(inner, _CATALOG, {"a.ivy": "#lang ivy1.7\n"})
    interpreter = ScriptedInterpreter("OK")
    monkeypatch.setattr(verification, "ServerInterpreter", lambda: interpreter)
    app = get_mcp_app(workspace_root=str(inner), requirement_graph=two_protocol_graph())
    monkeypatch.chdir(inner)
    watch = _Watch(root, interpreter)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", watch.start)
    monkeypatch.setattr(subprocess, "Popen", watch.start)
    monkeypatch.setattr(URLOPEN, watch.start)
    return app, watch


async def _outcome(app, tool, call):
    """The outcome a client reads in the reply's header."""
    return reply_header(await app.call_tool(tool, call))["outcome"]


def _cases():
    for (tool, argument), calls in _REFUSED.items():
        for number, (call, reason) in enumerate(calls):
            yield pytest.param(
                tool, argument, call, reason, id=f"{tool}-{argument}-{number}"
            )


@pytest.mark.parametrize("tool, argument, call, reason", _cases())
async def test_a_bad_value_is_refused_by_name_and_runs_nothing(
    workspace, tool, argument, call, reason
):
    app, watch = workspace

    outcome = await _outcome(app, tool, call)

    assert (outcome["status"], outcome["reason"]) == ("ERROR", reason)
    named = re.escape(call[argument] if reason == _MISSING else argument)
    # A word of its own: "protocol-testing/" names no argument.
    assert re.search(rf"(?<![\w-]){named}(?![\w-])", outcome["detail"]), outcome
    assert watch.seen() == []


@pytest.mark.parametrize(
    "tool", ["ivy_verify", "ivy_compile", "ivy_model_info", "ivy_assumptions"]
)
async def test_a_file_that_is_no_ivy_file_is_named_as_one(workspace, tool):
    app, _ = workspace

    outcome = await _outcome(app, tool, {"relative_path": _RFC})

    assert f"{_RFC} is not an .ivy file" in outcome["detail"]


async def test_every_argument_is_refused_or_has_no_bad_value(workspace):
    app, _ = workspace
    free = set()
    for tool in await app.list_tools():
        for argument, schema in tool.inputSchema["properties"].items():
            kinds = [k for k in schema.get("anyOf", [schema]) if k["type"] != "null"]
            if not all("enum" in k or k["type"] == "boolean" for k in kinds):
                free.add((tool.name, argument))

    assert free == set(_REFUSED) | set(_TAKES_ANY)
    assert not set(_REFUSED) & set(_TAKES_ANY)


@pytest.mark.parametrize(
    "tool, call",
    [
        ("ivy_compile", _ON_MODEL),
        ("ivy_iut_test", _IUT),
        ("ivy_rfc", _SECTION),
        ("ivy_workflow_state", _state("append_journal", event_type="decision")),
    ],
    ids=["an-ivy-run", "a-process", "a-fetch", "a-write"],
)
async def test_the_watch_sees_a_good_call_run(workspace, tool, call):
    app, watch = workspace

    await app.call_tool(tool, call)

    assert watch.seen()


async def test_the_readback_calls_name_an_assertion_that_stands(workspace):
    """So each refusal of one is about the argument it is filed under."""
    app, _watch = workspace

    header = reply_header(await app.call_tool("ivy_readback", _PREPARE))

    assert header["outcome"]["status"] == "PASS"
