"""Where one call can fail on its argument or on the server's side, two words tell.

A bad argument is ERROR ``invalid_argument``, a path that is not there ERROR
``file_not_found``: the caller calls again with another value. A file of the home, a
folder or a host that does not serve reads as the server's side, ERROR
``internal_error``: no other argument would help.
"""

import asyncio
import builtins
import errno
import json
import urllib.error
from unittest.mock import patch

import pytest
import yaml

from ivy_lsp.infra.config import reset_config
from ivy_lsp.mcp.outcome import default_outcome
from tests import record_fixtures as fx
from tests.helpers.fake_urlopen import URLOPEN, respond_with
from tests.helpers.iut_tool import iut_test_tool, panther_root
from tests.helpers.mcp_helpers import extract_text, get_mcp_app
from tests.helpers.record_acts import record_act
from tests.helpers.workflow_state_tool import MockToolContext, registered_workflow_state

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("no_panther_on_path")]

_TICKET = "t-000000000001"
_EFFORT = "e-000000000001"


def _reason(result: dict) -> str:
    """The reason a client reads: the reply's own, else the server's default."""
    outcome = result.get("outcome") or default_outcome("the_tool", result)
    assert outcome["status"] == "ERROR"
    return outcome["reason"]


# -- the record acts ----------------------------------------------------------


@pytest.mark.parametrize(
    "stored, reason",
    [(None, "invalid_argument"), ("[bad\n", "internal_error"), ("3", "internal_error")],
    ids=["no-such-ticket", "a-file-yaml-cannot-parse", "a-file-that-is-no-mapping"],
)
async def test_an_act_on_a_ticket(record_tool, stored, reason):
    fn, root = record_tool
    if stored is not None:
        folder = fx.state(root) / "tickets"
        folder.mkdir(parents=True)
        (folder / f"{_TICKET}.yaml").write_text(stored)

    assert _reason(await record_act(fn, "claim", ticket_id=_TICKET)) == reason


async def test_a_claim_on_a_claimed_ticket_is_the_callers_to_change(record_tool):
    fn, root = record_tool
    fx.ticket(root, _TICKET)
    assert (await record_act(fn, "claim", ticket_id=_TICKET))["success"] is True

    assert _reason(await record_act(fn, "claim", ticket_id=_TICKET)) == (
        "invalid_argument"
    )


async def test_a_claim_over_a_value_that_is_no_claim_is_the_homes_fault(record_tool):
    fn, root = record_tool
    ticket = fx.ticket(root, _TICKET)
    fx.write(root, "tickets", {**ticket, "claim": "a text"})

    assert _reason(await record_act(fn, "claim", ticket_id=_TICKET)) == (
        "internal_error"
    )


@pytest.mark.parametrize(
    "stored, reason",
    [(None, "invalid_argument"), ("[bad\n", "internal_error")],
    ids=["no-such-effort", "a-file-yaml-cannot-parse"],
)
@pytest.mark.parametrize("action", ["standing", "dossier"])
async def test_a_report_narrowed_to_an_effort(record_tool, action, stored, reason):
    fn, root = record_tool
    folder = fx.state(root) / "efforts"
    folder.mkdir(parents=True)
    if stored is not None:
        (folder / f"{_EFFORT}.yaml").write_text(stored)

    result = await fn(action=action, protocol="bgp", effort_id=_EFFORT)

    assert _reason(result) == reason


@pytest.mark.parametrize(
    "stored, reason",
    [(None, "invalid_argument"), ("[bad\n", "internal_error")],
    ids=["an-open-ticket", "a-ticket-yaml-cannot-parse"],
)
async def test_a_close_of_an_effort_that_may_hold_open_tickets(
    record_tool, stored, reason
):
    fn, root = record_tool
    fx.effort(root, _EFFORT)
    fx.ticket(root, _TICKET, effort=_EFFORT)
    if stored is not None:
        (fx.state(root) / "tickets" / f"{_TICKET}.yaml").write_text(stored)

    result = await record_act(
        fn, "close_effort", effort_id=_EFFORT, by="user", record_id="q1"
    )

    assert _reason(result) == reason


# -- the workflow state -------------------------------------------------------

_WRITES = {
    "set": {"workflow": "build", "phase": "p"},
    "set_build": {"state": "{}"},
    "append_journal": {"event_type": "decision"},
    "dossier": {},
}


@pytest.mark.parametrize("action", _WRITES)
@pytest.mark.parametrize(
    "folder, reason",
    [("protocol-testing/quic", "invalid_argument"), ("", "internal_error")],
    ids=["no-home-of-that-name", "no-home-at-all"],
)
async def test_a_write_to_a_home_that_is_not_there(tmp_path, action, folder, reason):
    (tmp_path / folder).mkdir(parents=True, exist_ok=True)
    fn = registered_workflow_state(MockToolContext(root=str(tmp_path)))

    result = await fn(action=action, protocol="bgp", **_WRITES[action])

    assert _reason(result) == reason


@pytest.mark.parametrize(
    "stored, reason",
    [
        ("decisions: [{id: d1}]\n", "invalid_argument"),
        ("[bad\n", "internal_error"),
        ("- a list\n", "internal_error"),
    ],
    ids=["another-value-for-a-hand-kept-block", "an-unreadable-file", "no-mapping"],
)
async def test_a_build_state_that_would_lose_a_hand_kept_block(
    record_tool, stored, reason
):
    fn, root = record_tool
    folder = fx.state(root)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "build-state.yaml").write_text(stored)

    result = await fn(
        action="set_build", protocol="bgp", state=json.dumps({"decisions": []})
    )

    assert _reason(result) == reason
    assert (folder / "build-state.yaml").read_text() == stored


# -- an RFC text --------------------------------------------------------------


def _http(code):
    return urllib.error.HTTPError("https://host", code, "text", None, None)


@pytest.mark.parametrize(
    "source, answer, reason",
    [
        ("nosuch", None, "invalid_argument"),
        ("https://", None, "invalid_argument"),
        ("http:///rfc.txt", None, "invalid_argument"),
        ("https://[bad/rfc.txt", None, "invalid_argument"),
        ("HTTPS:///rfc.txt", None, "invalid_argument"),
        ("https://host:99999/rfc.txt", None, "invalid_argument"),
        ("https://host:0/rfc.txt", None, "invalid_argument"),
        ("https://host:x/rfc.txt", None, "invalid_argument"),
        ("/gone/rfc.txt", None, "file_not_found"),
        ("/gone/rfc", None, "file_not_found"),
        ("rfc99999", _http(404), "invalid_argument"),
        ("rfc99999", _http(503), "environment_missing"),
        ("rfc99999", OSError("no route"), "environment_missing"),
    ],
    ids=[
        "no-form-of-a-source",
        "no-host",
        "a-path-and-no-host",
        "a-host-no-parser-reads",
        "a-scheme-in-capitals",
        "a-port-too-high",
        "the-port-zero",
        "a-port-that-is-no-number",
        "no-text-file",
        "no-file",
        "no-document",
        "a-host-down",
        "no-network",
    ],
)
@pytest.mark.parametrize(
    "tool, fixed, argument",
    [
        ("ivy_extract_requirements", {}, "rfc_source"),
        ("ivy_manifest", {"mode": "refresh"}, "rfc_source"),
        ("ivy_rfc", {"mode": "get"}, "number"),
    ],
)
async def test_an_rfc_text_that_could_not_be_had(
    tmp_path, monkeypatch, tool, fixed, argument, source, answer, reason
):
    monkeypatch.setenv("HOME", str(tmp_path))
    app = get_mcp_app(workspace_root=str(tmp_path))
    if argument == "number" and reason == "file_not_found":
        reason = "invalid_argument"  # a number never takes a path

    with patch(URLOPEN, side_effect=answer or AssertionError("no fetch")) as network:
        result = await app.call_tool(tool, {**fixed, argument: source})

    assert _reason(json.loads(extract_text(result))) == reason
    assert network.called is (answer is not None)


_KEPT_TEXT = "1.  Scope\n\n   A speaker MUST answer.\n"


@pytest.fixture
def rfc_call(tmp_path, monkeypatch):
    """Call ``ivy_rfc`` with a local RFC folder, in a folder of files of its own.

    The files where the server runs are named as a document could be. Each says it
    is the wrong text.
    """
    kept, cwd = tmp_path / "kept", tmp_path / "cwd"
    for folder in (kept, cwd):
        folder.mkdir()
    for name in ("9000", "draft-a-b", "MQTT-3.1.1"):
        (cwd / name).write_text(_KEPT_TEXT.replace("answer", "stay unread"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("IVY_LSP_RFC_LOCAL_DIR", str(kept))
    reset_config()
    app = get_mcp_app(workspace_root=str(tmp_path))
    monkeypatch.chdir(cwd)

    async def call(number, mode, answer=None):
        args = {"number": number, "mode": mode}
        if mode == "section":
            args.update(section="1", analyze=False)
        with patch(URLOPEN, side_effect=answer or AssertionError("no fetch")):
            return json.loads(extract_text(await app.call_tool("ivy_rfc", args)))

    yield kept, call
    reset_config()


@pytest.mark.parametrize("mode", ["get", "section"])
@pytest.mark.parametrize("name", ["MQTT-3.1.1", "draft-a-b", "rfc9000"])
async def test_a_text_in_the_local_folder_is_served_under_any_name(
    rfc_call, name, mode
):
    kept, call = rfc_call
    (kept / f"{name}.txt").write_text(_KEPT_TEXT)

    result = await call(name, mode)

    assert "MUST answer" in json.dumps(result)


@pytest.mark.parametrize("mode", ["get", "section"])
async def test_a_name_that_no_folder_holds_is_the_callers_to_change(rfc_call, mode):
    _, call = rfc_call

    assert _reason(await call("MQTT-3.1.1", mode)) == "invalid_argument"


@pytest.mark.parametrize("mode", ["get", "section"])
@pytest.mark.parametrize("name", ["9000", "draft-a-b"])
async def test_a_documents_name_reaches_no_file_where_the_server_runs(
    rfc_call, name, mode
):
    _, call = rfc_call

    result = await call(name, mode, answer=respond_with(_KEPT_TEXT))

    assert "MUST answer" in json.dumps(result)


# -- an IUT run's configuration -----------------------------------------------


@pytest.mark.parametrize(
    "text, reason",
    [
        (None, "file_not_found"),
        (yaml.dump({"tests": []}), "invalid_argument"),
        ("tests: [bad\n", "invalid_argument"),
        ("tests:\n  - name: !!int text\n", "invalid_argument"),
    ],
    ids=["no-file", "no-tests", "no-yaml", "a-value-yaml-cannot-build"],
)
def test_a_users_configuration(tmp_path, text, reason):
    root, submodule = panther_root(tmp_path, "#!/bin/sh\nexit 0\n")
    config = root / "cfg.yaml"
    if text is not None:
        config.write_text(text)
    tool = iut_test_tool(str(submodule))

    result = asyncio.run(
        tool(
            protocol="bgp",
            test_name="t",
            iut_name="frr_bgp",
            config_path=str(config),
        )
    )

    assert _reason(result) == reason
    assert result["error"] == result["outcome"]["detail"]


def test_a_users_configuration_the_server_cannot_read(tmp_path, monkeypatch):
    root, submodule = panther_root(tmp_path, "#!/bin/sh\nexit 0\n")
    config = root / "cfg.yaml"
    config.write_text(yaml.dump({"tests": []}))
    tool = iut_test_tool(str(submodule))
    opened = builtins.open

    def closed(file, *args, **kwargs):
        if str(file) == str(config):
            raise PermissionError(errno.EACCES, "Permission denied", str(file))
        return opened(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", closed)
    result = asyncio.run(
        tool(
            protocol="bgp",
            test_name="t",
            iut_name="frr_bgp",
            config_path=str(config),
        )
    )

    assert "PermissionError" in result["error"]
    assert _reason(result) == "internal_error"


def test_a_configuration_the_server_cannot_write(tmp_path):
    _, submodule = panther_root(tmp_path, "#!/bin/sh\nexit 0\n")
    tool = iut_test_tool(str(submodule))

    with patch("yaml.dump", side_effect=OSError("no space")):
        result = asyncio.run(tool(protocol="bgp", test_name="t", iut_name="frr_bgp"))

    assert "could not write the temporary config" in result["error"]
    assert _reason(result) == "internal_error"
