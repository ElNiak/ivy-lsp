"""The ``ivy_iut_test`` tool, run over a made PANTHER folder and a stand-in command.

The ``panther`` command of these tests is a shell script that writes what PANTHER
would leave. No test starts PANTHER, Docker or a container.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shlex
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import yaml

from ivy_lsp.infra.utils.async_subprocess import register_pid, unregister_pid
from ivy_lsp.mcp import outcome as oc
from ivy_lsp.mcp.tools.formatters import format_tool_body
from tests.helpers.iut_tool import iut_test_tool, panther_root
from tests.helpers.stand_in_runs import TIDY

pytestmark = pytest.mark.usefixtures("no_panther_on_path")


def _grade(verdict: str, *failures: str, **other_rows: str) -> dict[str, Any]:
    """PANTHER's grade of a run, as ``analysis/analysis_results.json`` holds it.

    Args:
        verdict: The tester's own row's verdict.
        failures: The run's failure messages, the verdict's cause first.
        other_rows: Verdicts of the other services' rows, by service name.

    Returns:
        The file's content: one entry per tester.
    """
    rows = {"ivy_tester": verdict, **other_rows}
    passed = set(rows.values()) <= {"NO_VIOLATION_FOUND", "UNKNOWN"} and (
        verdict == "NO_VIOLATION_FOUND"
    )
    return {
        "ivy_tester": {
            "results": {
                "passed": passed,
                "analysis_summary": "",
                "detailed_results": {
                    name: {"verdict": word, "error_messages": []}
                    for name, word in rows.items()
                },
                "failures": list(failures),
            },
            "duration": 0.01,
            "status": "completed",
        }
    }


def _panther_script(
    grade: dict[str, Any] | None,
    tester_stdout: str | None,
    ending: str = "exit 1",
    status: str = "failed",
) -> str:
    """A fake ``panther`` that records its config, then plays PANTHER's writer.

    The experiment directory is ``<paths.output_dir>/<timestamp>`` relative to
    the cwd. It holds the summary and, for the configuration's first test, the
    directory ``0_My_Test`` with a test log, the grade and the tester's stdout.
    A plain sh script, never Python: a Python child loads the venv's coverage
    .pth files and can break the suite's coverage combine.

    Args:
        grade: ``analysis_results.json``'s content; None writes no such file.
        tester_stdout: The tester's output; None writes no such file.
        ending: The script's last command.
        status: The test's status in the experiment summary.

    Returns:
        The script's text.
    """
    summary = json.dumps({"tests": {"results": [{"status": status}]}})
    lines = [
        "#!/bin/sh",
        'cp "$3" "$(dirname "$0")/captured-config.yaml"',
        "out=$(sed -n 's/^  output_dir: //p' \"$3\")",
        "out=${out:-outputs}",
        'exp="$out/2000-01-01_08-00-00"',
        'run="$exp/0_My_Test"',
        'mkdir -p "$run/analysis" "$run/logs/ivy_tester"',
        f'printf %s {shlex.quote(summary)} > "$exp/experiment_summary.json"',
        "echo 'tester log line' > \"$run/test.log\"",
    ]
    if grade is not None:
        text = shlex.quote(json.dumps(grade))
        lines.append(f'printf %s {text} > "$run/analysis/analysis_results.json"')
    if tester_stdout is not None:
        text = shlex.quote(tester_stdout)
        lines.append(f'printf %s {text} > "$run/logs/ivy_tester/stdout.log"')
    return "\n".join([*lines, ending, ""])


_FAKE_PANTHER_WRITER = _panther_script(
    _grade("NO_VIOLATION_FOUND"), "> open\ntest_completed\n", status="passed"
)


def _run_tool(tool, **kwargs):
    kwargs.setdefault("test_name", "My_Test")
    kwargs.setdefault("iut_name", "frr_bgp")
    return asyncio.run(tool(**kwargs))


def _captured_config(root: Path) -> dict[str, Any]:
    """Return the configuration :func:`_panther_script`'s command was given."""
    captured = root / ".venv" / "bin" / "captured-config.yaml"
    return yaml.safe_load(captured.read_text())


class TestIutTestTool:
    """Tests for the registered ivy_iut_test MCP tool."""

    def _make_tool(self, root: str):
        return iut_test_tool(root)

    def test_panther_not_found(self, tmp_path, monkeypatch):
        """A valid root, so the missing CLI is the branch under test.

        The one on PATH stands for a real one, which no test here may start.
        """
        root, submodule = panther_root(tmp_path)
        on_path = tmp_path / "bin" / "panther"
        on_path.parent.mkdir()
        on_path.write_text('#!/bin/sh\n: > "$0.started"\n')
        on_path.chmod(0o755)
        monkeypatch.setenv("PATH", str(on_path.parent), prepend=os.pathsep)
        result = _run_tool(self._make_tool(str(submodule)), protocol="bgp")
        assert result["success"] is False
        assert "panther CLI not found" in result["error"]
        assert not Path(f"{on_path}.started").exists()

    def test_the_repositorys_own_panther_comes_before_one_on_path(self, tmp_path):
        _root, submodule = panther_root(tmp_path, _FAKE_PANTHER_WRITER)
        tool = self._make_tool(str(submodule))
        with patch("shutil.which", return_value="/no/such/panther"):
            result = _run_tool(tool, protocol="bgp")
        assert result["verdict"] == "pass"

    def test_validation_failure(self, tmp_path):
        """A valid root, so the protocol lookup is the branch under test."""
        root, submodule = panther_root(tmp_path)
        tool = self._make_tool(str(submodule))
        with patch("shutil.which", return_value="/usr/bin/panther"):
            result = asyncio.run(
                tool(protocol="nonexistent", test_name="t", iut_name="i")
            )
        assert result["success"] is False
        assert "Protocol 'nonexistent' not found" in result["error"]
        # ``__pycache__`` and the two files in ``client_server/`` are no protocols.
        assert result["error"].endswith("Known protocols: bgp, quic")

    def test_unlisted_protocol_is_refused_and_not_advertised(self, tmp_path):
        root, submodule = panther_root(tmp_path)
        tool = self._make_tool(str(submodule))
        with patch("shutil.which", return_value="/usr/bin/panther"):
            result = asyncio.run(tool(protocol="coap", test_name="t", iut_name="i"))
        assert result["success"] is False
        assert "Protocol 'coap' not found" in result["error"]
        assert "coap" not in result["error"].split("Known protocols:")[-1]

    @pytest.mark.parametrize("blank", ["", "   "])
    @pytest.mark.parametrize("argument", ["protocol", "test_name", "iut_name"])
    def test_a_blank_argument_is_refused_by_name(self, tmp_path, argument, blank):
        root, submodule = panther_root(tmp_path, _FAKE_PANTHER_WRITER)
        tool = self._make_tool(str(submodule))
        result = _run_tool(tool, **{"protocol": "bgp", argument: blank})
        assert (result["success"], result["error"]) == (
            False,
            f"{argument} is required",
        )
        assert result["outcome"]["reason"] == "invalid_argument"
        assert not (root / "outputs").exists()

    def test_a_tree_without_protocols_gives_no_hint(self, tmp_path):
        root = tmp_path / "repo"
        (root / "panther" / "plugins").mkdir(parents=True)
        with patch("shutil.which", return_value="/no/such/panther"):
            result = _run_tool(self._make_tool(str(root)), protocol="nonexistent")
        assert "Protocol 'nonexistent' not found" in result["error"]
        assert "Known protocols" not in result["error"]

    def test_an_unknown_implementation_is_refused_by_name(self, tmp_path):
        root, submodule = panther_root(tmp_path, _FAKE_PANTHER_WRITER)
        tool = self._make_tool(str(submodule))
        result = _run_tool(tool, protocol="bgp", iut_name="bad_iut")
        assert "IUT plugin 'bad_iut' not found" in result["error"]
        assert result["outcome"]["reason"] == "invalid_argument"
        assert not (root / "outputs").exists()

    @pytest.mark.parametrize("test_name", ["", "   "])
    def test_empty_test_name_with_config_path_is_refused(self, tmp_path, test_name):
        """Otherwise it would blank the config's own implementation.test."""
        root, submodule = panther_root(tmp_path)
        config_file = root / "config.yaml"
        config_file.write_text("tests: []\n")
        tool = self._make_tool(str(submodule))
        with patch("shutil.which", return_value="/usr/bin/panther"):
            with patch("asyncio.create_subprocess_exec") as spawn:
                result = asyncio.run(
                    tool(
                        protocol="bgp",
                        test_name=test_name,
                        iut_name="frr_bgp",
                        config_path=str(config_file),
                    )
                )
        assert (result["success"], result["error"]) == (
            False,
            "test_name is required",
        )
        assert result["outcome"]["reason"] == "invalid_argument"
        spawn.assert_not_called()

    def test_timeout_verdict(self, tmp_path):
        _root, submodule = panther_root(tmp_path, "#!/bin/sh\nexec sleep 30\n")
        tool = self._make_tool(str(submodule))

        result = asyncio.run(
            tool(protocol="bgp", test_name="test", iut_name="frr_bgp", timeout=1)
        )

        assert result["verdict"] == "timeout"
        assert result["error"] == "Timeout exceeded"


class TestNoRootRefusal:
    """No ancestor with ``panther/plugins`` is a refusal, not a fallback."""

    @pytest.mark.parametrize(
        ("start", "levels"),
        [("/a/b/c/d/e/f/g/h/i/j", 8), ("/a/b", 3)],
    )
    def test_refusal_names_the_start_directory_and_levels_searched(self, start, levels):
        tool = iut_test_tool(start)
        with patch("os.path.isdir", return_value=False):
            with patch("shutil.which", return_value="/usr/bin/panther"):
                result = asyncio.run(tool(protocol="bgp", test_name="t", iut_name="i"))
        assert result["success"] is False
        assert start in result["error"]
        assert re.search(rf"\b{levels}\b", result["error"]), result["error"]

    def test_refusal_is_typed_environment_missing(self):
        tool = iut_test_tool("/a/b")
        with patch("os.path.isdir", return_value=False):
            with patch("shutil.which", return_value="/usr/bin/panther"):
                result = asyncio.run(tool(protocol="bgp", test_name="t", iut_name="i"))
        assert result["outcome"]["status"] == "ERROR"
        assert result["outcome"]["reason"] == "environment_missing"
        assert result["outcome"]["detail"] == result["error"]

    def test_root_is_resolved_before_the_panther_binary(self):
        tool = iut_test_tool("/a/b")
        with patch("os.path.isdir", return_value=False):
            with patch("shutil.which", return_value=None):
                result = asyncio.run(tool(protocol="bgp", test_name="t", iut_name="i"))
        assert "panther CLI not found" not in result["error"]
        assert result["outcome"]["reason"] == "environment_missing"


class TestSubprocessIsolation:
    """The child leads its own session and is registered for the shutdown sweep."""

    @staticmethod
    @contextlib.contextmanager
    def _recording_registry():
        """Wrap the PID registry's two functions where a run of the tool calls them.

        Each wrapper records its call, then calls the real function, so the
        registry behaves as in production.

        Yields:
            ``(registered, unregistered)``: every registration as
            ``(pid, description, session id read at registration)``, and every
            unregistered PID, in call order.
        """
        registered: list[tuple[int, str, int]] = []
        unregistered: list[int] = []

        def record_register(pid: int, description: str, **how: bool) -> None:
            registered.append((pid, description, os.getsid(pid)))
            register_pid(pid, description, **how)

        def record_unregister(pid: int) -> None:
            unregistered.append(pid)
            unregister_pid(pid)

        # The start registers the process. The tool takes it out, and registers none.
        start = "ivy_lsp.infra.utils.async_subprocess"
        module = "ivy_lsp.mcp.tools.iut_testing"
        with (
            patch(f"{start}.register_pid", record_register),
            patch(f"{module}.register_pid", record_register, create=True),
        ):
            with patch(f"{module}.unregister_pid", record_unregister, create=True):
                yield registered, unregistered

    def _run_recording(self, tool, **kwargs):
        """Run the tool to its end inside :meth:`_recording_registry`.

        Returns:
            ``(result, registered, unregistered)``.
        """
        with self._recording_registry() as (registered, unregistered):
            result = asyncio.run(tool(**kwargs))
        return result, registered, unregistered

    def test_child_leads_its_own_session_and_is_registered_while_running(
        self, tmp_path
    ):
        root, submodule = panther_root(tmp_path, "#!/bin/sh\nexec sleep 1\n")
        tool = iut_test_tool(str(submodule))
        result, registered, unregistered = self._run_recording(
            tool, protocol="bgp", test_name="t", iut_name="frr_bgp"
        )
        assert registered, "the child's PID was never registered"
        assert len(registered) == 1
        pid, description, sid = registered[0]
        assert sid == pid
        # The command joined with spaces: binary, then `run --config <file>`.
        binary = os.path.realpath(root / ".venv" / "bin" / "panther")
        assert description.startswith(f"{binary} run --config ")
        assert description.endswith("config.yaml")
        assert result["verdict"] == "error"  # it wrote nothing to judge
        assert unregistered == [pid]

    def test_timeout_unregisters_the_pid(self, tmp_path):
        root, submodule = panther_root(tmp_path, "#!/bin/sh\nexec sleep 30\n")
        tool = iut_test_tool(str(submodule))
        result, registered, unregistered = self._run_recording(
            tool, protocol="bgp", test_name="t", iut_name="frr_bgp", timeout=1
        )
        assert registered, "the child's PID was never registered"
        pid = registered[0][0]
        assert result["verdict"] == "timeout"
        assert unregistered == [pid]

    @pytest.mark.parametrize("ends_by", ["cancel", "timeout"])
    def test_panther_has_time_to_tidy_up_before_it_is_gone(
        self, tmp_path, stand_in, ends_by
    ):
        """SIGTERM comes first, then the grace; its containers are not reached."""
        command = stand_in(TIDY)
        _root, submodule = panther_root(tmp_path, command.script)
        tool = iut_test_tool(str(submodule))

        async def run():
            limit = 600 if ends_by == "cancel" else 2
            call = asyncio.ensure_future(
                tool(protocol="bgp", test_name="t", iut_name="frr_bgp", timeout=limit)
            )
            await command.started()
            deadline = time.monotonic() + 15
            while not registered:  # Its start may still be under way here.
                assert time.monotonic() < deadline, "the run was never registered"
                await asyncio.sleep(0.01)
            if ends_by == "timeout":
                assert (await call)["verdict"] == "timeout"
            else:
                call.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await call
            assert await command.left() == []

        with self._recording_registry() as (registered, unregistered):
            asyncio.run(run())
        assert command.tidied
        assert unregistered == [registered[0][0]]


class TestConfigurationPantherReceives:
    """The generated configuration, and the caller's own with two overrides."""

    def test_the_generated_one_names_the_test_and_the_implementation(self, tmp_path):
        root, submodule = panther_root(tmp_path, _FAKE_PANTHER_WRITER)
        tool = iut_test_tool(str(submodule))
        result = _run_tool(tool, protocol="bgp", timeout=77)
        config = _captured_config(root)
        services = config["tests"][0]["services"]
        assert services["iut"]["implementation"] == {"name": "frr_bgp", "type": "iut"}
        assert services["ivy_tester"]["implementation"] == {
            "name": "panther_ivy",
            "type": "testers",
            "test": "My_Test",
        }
        for service in services.values():
            assert service["timeout"] == 77
        assert services["iut"]["protocol"] == {"name": "bgp", "role": "server"}
        assert services["ivy_tester"]["protocol"] == {
            "name": "bgp",
            "role": "client",
            "target": "iut",
        }
        assert config["paths"]["plugin_dir"] == "panther/plugins"
        # The run's own folder: a run id nobody else has, found again afterwards.
        output_dir = config["paths"]["output_dir"]
        assert re.fullmatch(r"outputs/ivy-iut-[0-9a-f]{8}", output_dir), output_dir
        assert Path(result["output_dir"]).parent == root / output_dir

    def test_the_version_and_the_extra_parameters_reach_both_services(self, tmp_path):
        root, submodule = panther_root(tmp_path, _FAKE_PANTHER_WRITER)
        extra = {"speaker_as": "99"}
        tool = iut_test_tool(str(submodule))
        _run_tool(tool, protocol="bgp", version="rfc4271", extra_params=extra)
        services = _captured_config(root)["tests"][0]["services"]
        for service in services.values():
            assert service["implementation"]["version_config"] == extra
            assert service["protocol"]["version"] == "rfc4271"

    def test_the_callers_own_gets_the_test_name_and_the_timeout(self, tmp_path):
        root, submodule = panther_root(tmp_path, _FAKE_PANTHER_WRITER)
        services = {
            "iut": {
                "timeout": 30,
                "implementation": {"name": "frr_bgp", "type": "iut"},
            },
            "ivy_tester": {
                "timeout": 30,
                "implementation": {**_TESTER, "test": "old_test"},
            },
        }
        tests = [{"name": "Original", "services": services}]
        (root / "cfg.yaml").write_text(yaml.dump({"tests": tests}))
        tool = iut_test_tool(str(submodule))
        _run_tool(tool, protocol="bgp", timeout=99, config_path=str(root / "cfg.yaml"))
        services["iut"]["timeout"] = services["ivy_tester"]["timeout"] = 99
        services["ivy_tester"]["implementation"]["test"] = "My_Test"
        assert _captured_config(root) == {"tests": tests}


class TestNormalisedProtocol:
    """The value that was validated is the value PANTHER receives."""

    def test_generated_config_and_payload_carry_the_normalised_protocol(self, tmp_path):
        root, submodule = panther_root(tmp_path, _FAKE_PANTHER_WRITER)
        tool = iut_test_tool(str(submodule))
        result = _run_tool(tool, protocol=" BGP ")
        services = _captured_config(root)["tests"][0]["services"]
        assert services["iut"]["protocol"]["name"] == "bgp"
        assert services["ivy_tester"]["protocol"]["name"] == "bgp"
        assert result["protocol"] == "bgp"

    def test_user_config_payload_carries_the_normalised_protocol(self, tmp_path):
        root, submodule = panther_root(tmp_path, _FAKE_PANTHER_WRITER)
        (root / "cfg.yaml").write_text(
            yaml.dump({"tests": [{"name": "t", "services": {}}]})
        )
        tool = iut_test_tool(str(submodule))
        result = _run_tool(tool, protocol=" BGP ", config_path=str(root / "cfg.yaml"))
        assert result["protocol"] == "bgp"


class TestConfigErrorLeaksNoFileBytes:
    """A binary config_path must not echo a byte of the file."""

    def test_decode_error_names_the_argument_and_type_only(self, tmp_path):
        root, submodule = panther_root(tmp_path, _FAKE_PANTHER_WRITER)
        (root / "binary.yaml").write_bytes(b"\xff\xfe\x00\x81tests")
        tool = iut_test_tool(str(submodule))
        result = _run_tool(tool, protocol="bgp", config_path=str(root / "binary.yaml"))
        assert result["success"] is False
        assert "config_path" in result["error"]
        assert "UnicodeDecodeError" in result["error"]
        assert "0xff" not in result["error"]
        assert "position" not in result["error"]

    def test_yaml_tag_error_quotes_nothing_from_the_file(self, tmp_path):
        """A tag's constructor raises a plain ValueError quoting the value."""
        root, submodule = panther_root(tmp_path, _FAKE_PANTHER_WRITER)
        (root / "tagged.yaml").write_text("tests:\n  - name: !!int secretvalue\n")
        tool = iut_test_tool(str(submodule))
        result = _run_tool(tool, protocol="bgp", config_path=str(root / "tagged.yaml"))
        assert result["success"] is False
        assert result["error"] == "Config error in 'config_path': ValueError"

    def test_a_config_without_tests_still_names_the_path(self, tmp_path):
        root, submodule = panther_root(tmp_path, _FAKE_PANTHER_WRITER)
        (root / "empty.yaml").write_text(yaml.dump({"tests": []}))
        tool = iut_test_tool(str(submodule))
        result = _run_tool(tool, protocol="bgp", config_path=str(root / "empty.yaml"))
        assert result["error"] == f"No tests found in config at {root / 'empty.yaml'}"

    def test_missing_file_still_names_the_path(self, tmp_path):
        root, submodule = panther_root(tmp_path, _FAKE_PANTHER_WRITER)
        tool = iut_test_tool(str(submodule))
        result = _run_tool(tool, protocol="bgp", config_path=str(root / "gone.yaml"))
        assert "Config file not found" in result["error"]
        assert str(root / "gone.yaml") in result["error"]

    @pytest.mark.parametrize("value", ["many", -1, 1001, [3], "${oc.env:N}"])
    def test_a_config_whose_number_of_replays_is_unknown_is_refused(
        self, tmp_path, value
    ):
        """Else one replay of an unknown number would be graded for them all."""
        root, submodule = panther_root(tmp_path, _FAKE_PANTHER_WRITER)
        tests = [{"name": "t", "iterations": value, "services": {}}]
        (root / "cfg.yaml").write_text(yaml.dump({"tests": tests}))
        tool = iut_test_tool(str(submodule))
        result = _run_tool(tool, protocol="bgp", config_path=str(root / "cfg.yaml"))
        assert result["error"] == (
            "'iterations' of the first test is no whole number from 1 to 1000 in "
            f"config at {root / 'cfg.yaml'}"
        )
        assert result["outcome"]["reason"] == "invalid_argument"


_GUARD = 'assumption_failed("m.ivy: line 3")\n'
_VIOLATION = 'assertion_failed("m.ivy: line 9")\n'
_TESTER = {"name": "panther_ivy", "type": "testers"}


#: How a replay can end: its grade and what the tester printed.
_ENDS = {
    "pass": (_grade("NO_VIOLATION_FOUND"), "test_completed\n"),
    "fail": (_grade("NON_COMPLIANT", "Assertion failed"), _VIOLATION),
    "unfinished": (_grade("NO_VIOLATION_FOUND"), "> open\n"),
    "nothing": (None, None),
}


def _replays_script(ends: tuple[str, ...], of: int, ending: str = "exit 1") -> str:
    """A fake ``panther`` that leaves a folder per replay, as PANTHER names them.

    Args:
        ends: The key of ``_ENDS`` for each replay, in order.
        of: The configured number, which can be more than *ends* has.
        ending: The script's last command.

    Returns:
        The script's text.
    """
    lines = [
        "#!/bin/sh",
        # Linux gives a new folder a time that can lie a clock tick, some milliseconds,
        # before the moment at which the tool started this script.
        "sleep 0.1",
        "exp=outputs/2000-01-01_08-00-00",
    ]
    for number, end in enumerate(ends, start=1):
        run = f'"$exp/0_My_Test_replay_{number:0{len(str(of))}d}_of_{of}"'
        lines.append(f"mkdir -p {run}/analysis {run}/logs/ivy_tester")
        grade, stdout = _ENDS[end]
        if grade is not None:
            text = shlex.quote(json.dumps(grade))
            lines.append(f"printf %s {text} > {run}/analysis/analysis_results.json")
        if stdout is not None:
            text = shlex.quote(stdout)
            lines.append(f"printf %s {text} > {run}/logs/ivy_tester/stdout.log")
    return "\n".join([*lines, ending, ""])


class TestVerdictOfAllReplays:
    """A first test with ``iterations: N`` runs N times, and each run counts."""

    def _run(self, tmp_path, ends, of, ending="exit 1", script=None, **kwargs):
        script = script or _replays_script(ends, of, ending)
        root, submodule = panther_root(tmp_path, script)
        services = {"ivy_tester": {"implementation": _TESTER}}
        tests = [{"name": "My Test", "iterations": of, "services": services}]
        (root / "cfg.yaml").write_text(json.dumps({"tests": tests}))
        tool = iut_test_tool(str(submodule))
        return _run_tool(
            tool, protocol="bgp", config_path=str(root / "cfg.yaml"), **kwargs
        )

    @pytest.mark.parametrize(
        ("ends", "verdict", "decides"),
        [
            (("pass", "pass", "pass"), "pass", None),
            (("pass", "fail", "pass"), "fail", "replay 2 of 3: fail"),
            (("unfinished", "nothing", "fail"), "fail", "replay 3 of 3: fail"),
            (("pass", "pass", "unfinished"), "incomplete", "replay 3 of 3: incomplete"),
            (("pass", "nothing", "pass"), "incomplete", "replay 2 of 3: error (no "),
            (("pass", "pass"), "incomplete", "replay 3 of 3: error (no grade"),
            (
                ("nothing", "unfinished", "pass"),
                "incomplete",
                "replay 2 of 3: incomplete",
            ),
            (("nothing",) * 3, "error", "replay 1 of 3: error (no grade"),
        ],
    )
    def test_the_worst_replay_decides(self, tmp_path, ends, verdict, decides):
        """Whatever the last one is; one that left no folder is no pass."""
        result = self._run(tmp_path, ends, of=3)

        assert result["verdict"] == verdict
        assert (result["error"] or "").startswith(decides or "")
        assert (result["error"] is None) is (decides is None)
        assert len(result["replays"]) == 3

    def test_the_number_in_a_folders_name_is_padded(self, tmp_path):
        result = self._run(tmp_path, ("pass",) * 9 + ("fail", "pass"), of=11)

        assert (result["verdict"], len(result["replays"])) == ("fail", 11)
        assert result["replays"][8:] == [
            "replay 9 of 11: pass",
            "replay 10 of 11: fail",
            "replay 11 of 11: pass",
        ]

    @pytest.mark.parametrize(
        ("ends", "verdict"),
        [
            (("pass",), "timeout"),
            (("pass", "fail"), "fail"),
            (("pass", "unfinished"), "timeout"),
        ],
    )
    def test_a_stopped_run_is_no_pass_of_the_replays_it_did_not_reach(
        self, tmp_path, ends, verdict
    ):
        result = self._run(tmp_path, ends, 3, "exec sleep 30", timeout=2)

        assert result["verdict"] == verdict
        assert result["replays"][0] == "replay 1 of 3: pass"
        assert result["replays"][2] == "replay 3 of 3: timeout"

    @pytest.mark.parametrize(
        ("end", "verdict", "cause"),
        [
            ("pass", "incomplete", "That run: pass"),
            ("unfinished", "incomplete", "That run: incomplete"),
            ("nothing", "incomplete", "That run: error (no grade"),
            ("fail", "fail", None),
        ],
    )
    def test_an_older_panther_runs_the_test_once(self, tmp_path, end, verdict, cause):
        """It does not know the field, and names the folder as for a single run."""
        script = _replays_script((end,), of=3).replace("_replay_1_of_3", "")

        result = self._run(tmp_path, (), of=3, script=script)

        assert result["verdict"] == verdict
        if cause is None:
            assert "newer PANTHER" not in (result["error"] or "")
        else:
            assert result["error"].startswith(
                "this PANTHER ran the test once, not 3 times: iterations needs a "
                "newer PANTHER"
            )
            assert cause in result["error"] or end == "pass"
        assert "replays" not in result

    def test_one_that_was_stopped_is_a_timeout(self, tmp_path):
        script = _replays_script(("nothing",), 3, "exec sleep 30")
        script = script.replace("_replay_1_of_3", "")

        result = self._run(tmp_path, (), of=3, script=script, timeout=2)

        assert result["verdict"] == "timeout"

    def test_replays_that_ended_alike_share_a_line(self, tmp_path):
        """A thousand lines would push the rest of the reply out of it."""
        ends = ("pass",) * 4 + ("fail", "pass", "pass")
        body = format_tool_body("ivy_iut_test", self._run(tmp_path, ends, of=7))

        assert (
            "- replays 1 to 4 of 7: pass\n- replay 5 of 7: fail\n"
            "- replays 6 to 7 of 7: pass\n"
        ) in body

    def test_a_long_list_leaves_room_for_the_rest(self):
        replays = [
            f"replay {n} of 60: {'pass' if n % 2 else 'incomplete'}"
            for n in range(1, 61)
        ]
        body = format_tool_body(
            "ivy_iut_test", {"verdict": "incomplete", "replays": replays}
        )

        assert body.count("\n- replay ") == 20
        assert "- and 40 more lines like these" in body

    def test_the_reply_shows_a_line_for_each(self, tmp_path):
        result = self._run(tmp_path, ("pass", "fail"), of=2)

        body = format_tool_body("ivy_iut_test", result)

        assert "- replay 1 of 2: pass\n- replay 2 of 2: fail\n" in body

    def test_a_test_that_runs_once_has_no_lines(self, tmp_path):
        """Its folder's name has no replay in it, whatever the test is called."""
        root, submodule = panther_root(tmp_path, _FAKE_PANTHER_WRITER)
        services = {"ivy_tester": {"implementation": _TESTER}}
        tests = [{"name": "My Test", "iterations": 1, "services": services}]
        (root / "cfg.yaml").write_text(json.dumps({"tests": tests}))
        tool = iut_test_tool(str(submodule))
        result = _run_tool(tool, protocol="bgp", config_path=str(root / "cfg.yaml"))
        assert result["verdict"] == "pass"
        assert "replays" not in result


class TestVerdictOfAFinishedRun:
    """PANTHER's grade decides; a pass also needs the tester's finish line."""

    def _run(self, tmp_path, *args, **kwargs):
        root, submodule = panther_root(tmp_path, _panther_script(*args, **kwargs))
        return root, _run_tool(iut_test_tool(str(submodule)), protocol="bgp")

    def _run_config(self, tmp_path, script, *tests_services):
        """Run a user configuration with one test per mapping of services."""
        root, submodule = panther_root(tmp_path, script)
        tests = [
            {"name": f"t{number}", "services": services}
            for number, services in enumerate(tests_services)
        ]
        (root / "cfg.yaml").write_text(json.dumps({"tests": tests}))
        tool = iut_test_tool(str(submodule))
        return _run_tool(tool, protocol="bgp", config_path=str(root / "cfg.yaml"))

    @pytest.mark.parametrize(
        ("grade", "stdout"),
        [
            pytest.param(
                _grade("NON_COMPLIANT", "Assertion failed at m.ivy: line 9"),
                _VIOLATION,
                id="violation",
            ),
            pytest.param(
                _grade("NON_COMPLIANT", "Assumption failed at m.ivy: line 3"),
                _GUARD + "test_completed\n",
                id="violation-then-finish-line",
            ),
            pytest.param(
                _grade("IUT_CRASH", "IUT crash indicator: connection reset"),
                "",
                id="implementation-crash",
            ),
            pytest.param(
                _grade("INCONCLUSIVE", "link_lost(reason=0x08)", device="IUT_CRASH"),
                "test_inconclusive(link_lost(reason=0x08))\n",
                id="implementation-crash-in-its-own-row",
            ),
            pytest.param(None, "> open\n" + _VIOLATION, id="violation-ungraded"),
        ],
    )
    def test_a_violation_or_a_crashed_implementation_fails(
        self, tmp_path, grade, stdout
    ):
        _, result = self._run(tmp_path, grade, stdout)
        assert result["verdict"] == "fail"
        assert result["outcome"]["status"] == "FAIL"
        assert result["outcome"]["reason"] == "check_failed"

    @pytest.mark.parametrize(
        ("verdict", "cause", "stdout"),
        [
            ("INCONCLUSIVE", "The tester was still running when graded", ""),
            ("INCONCLUSIVE", "Assumption failed at m.ivy: line 3", _GUARD),
            ("TESTER_CRASH", "The tester exited 139 (signal 11)", "> open\n"),
            ("UNKNOWN", "No confirmation of test execution", "test_completed\n"),
        ],
    )
    def test_a_run_that_did_not_test_the_implementation_gives_panthers_cause(
        self, tmp_path, verdict, cause, stdout
    ):
        grade = _grade(verdict, cause, "a later message")
        _, result = self._run(tmp_path, grade, stdout)
        assert result["verdict"] == "incomplete"
        assert result["error"] == cause
        outcome = result["outcome"]
        assert (outcome["status"], outcome["reason"]) == ("INCOMPLETE", "aborted")
        assert outcome["detail"] == cause
        assert outcome["partial"] is True
        assert outcome["evidence"]["evaluated"] == 0
        assert outcome["evidence"]["unevaluated"] == ["My_Test"]

    def test_a_grade_with_no_cause_names_its_verdict(self, tmp_path):
        _, result = self._run(tmp_path, _grade("UNKNOWN"), "")
        assert result["verdict"] == "incomplete"
        assert "UNKNOWN" in result["outcome"]["detail"]

    @pytest.mark.parametrize("stdout", ["> open\n", "> open\n" + _VIOLATION, None])
    def test_a_passing_grade_without_the_finish_line_is_incomplete(
        self, tmp_path, stdout
    ):
        grade = _grade("NO_VIOLATION_FOUND")
        _, result = self._run(tmp_path, grade, stdout, "exit 0", "passed")
        assert result["verdict"] == "incomplete"
        assert "test_completed" in result["outcome"]["detail"]

    def test_a_passing_grade_with_the_finish_line_outranks_a_printed_violation(
        self, tmp_path
    ):
        grade = _grade("NO_VIOLATION_FOUND")
        _, result = self._run(tmp_path, grade, _VIOLATION + "test_completed\n")
        assert result["verdict"] == "pass"

    @pytest.mark.parametrize(
        ("stdout", "named"),
        [
            ("> open\n", "test_completed"),
            (_GUARD, "assumption_failed"),
            ("> open\ntest_completed\n", "no grade"),
        ],
    )
    @pytest.mark.parametrize("status", ["passed", "timeout"])
    def test_an_ungraded_run_without_a_violation_is_incomplete(
        self, tmp_path, stdout, named, status
    ):
        """Whatever the experiment summary says: it is no grade."""
        _, result = self._run(tmp_path, None, stdout, "exit 0", status)
        assert result["verdict"] == "incomplete"
        assert result["outcome"]["reason"] == "aborted"
        assert named in result["outcome"]["detail"]

    @pytest.mark.parametrize("stdout", [None, "\n"])
    @pytest.mark.parametrize("status", ["failed", "timeout"])
    def test_no_grade_and_no_output_is_an_error_naming_where_it_looked(
        self, tmp_path, stdout, status
    ):
        """A summary's ``timeout`` is a guess from the log, not the tool's stop."""
        _, result = self._run(tmp_path, None, stdout, "exit 3", status)
        assert result["verdict"] == "error"
        assert result["outcome"]["status"] == "ERROR"
        assert result["output_dir"] in result["outcome"]["detail"]
        assert "code 3" in result["outcome"]["detail"]

    @pytest.mark.parametrize("code", [0, 4])
    def test_no_output_folder_is_an_error_naming_the_folder_searched(
        self, tmp_path, code
    ):
        """An exit status alone, 0 included, is no verdict on the implementation."""
        root, submodule = panther_root(tmp_path, f"#!/bin/sh\nexit {code}\n")
        result = _run_tool(iut_test_tool(str(submodule)), protocol="bgp")
        assert result["output_dir"] == ""
        assert (result["experiment_summary"], result["iut_logs"]) == (None, "")
        assert result["verdict"] == "error"
        assert result["outcome"]["status"] == "ERROR"
        assert f"{root / 'outputs' / 'ivy-iut-'}" in result["error"]
        assert f"code {code}" in result["error"]

    @pytest.mark.parametrize(
        ("grade", "stdout", "verdict"),
        [
            (None, None, "timeout"),
            (None, "> open\n", "timeout"),
            (None, "test_completed\n", "timeout"),
            (None, _VIOLATION, "fail"),
            (_grade("INCONCLUSIVE", "The tester exited 124"), "", "incomplete"),
            (_grade("NO_VIOLATION_FOUND"), "test_completed\n", "pass"),
        ],
    )
    def test_a_stopped_run_is_a_timeout_unless_its_output_decides(
        self, tmp_path, grade, stdout, verdict
    ):
        _, submodule = panther_root(
            tmp_path, _panther_script(grade, stdout, "exec sleep 30")
        )
        tool = iut_test_tool(str(submodule))
        result = _run_tool(tool, protocol="bgp", timeout=2)
        assert result["verdict"] == verdict

    @pytest.mark.parametrize(
        ("grade", "stdout"),
        [(_grade("NO_VIOLATION_FOUND"), "test_completed\n"), (None, _VIOLATION)],
        ids=["a-pass", "a-violation-ungraded"],
    )
    def test_a_run_that_never_started_takes_no_verdict_from_another_run(
        self, tmp_path, grade, stdout
    ):
        """A configuration's own output folder can hold another run's experiment."""
        root, submodule = panther_root(tmp_path, "#!/no/such/shell\n")
        experiment = root / "outputs" / "2000-01-01_08-00-00"
        for name, text in {
            "analysis/analysis_results.json": json.dumps(grade),
            "logs/ivy_tester/stdout.log": stdout,
        }.items():
            path = experiment / "0_Other" / name
            path.parent.mkdir(parents=True)
            path.write_text(text)
        later = time.time() + 60
        os.utime(experiment, (later, later))
        tests = [{"name": "t", "services": {"ivy_tester": {"implementation": _TESTER}}}]
        (root / "cfg.yaml").write_text(json.dumps({"tests": tests}))
        tool = iut_test_tool(str(submodule))
        result = _run_tool(tool, protocol="bgp", config_path=str(root / "cfg.yaml"))
        assert result["output_dir"] == str(experiment)
        assert result["verdict"] == "error"
        assert "No such file" in result["error"]

    @pytest.mark.parametrize(
        ("grade", "stdout", "ending", "expected"),
        [
            pytest.param(
                _grade("NO_VIOLATION_FOUND"),
                "test_completed\n",
                "exit 0",
                ("pass", oc.PASS, None, False, None),
                id="pass",
            ),
            pytest.param(
                None,
                _VIOLATION,
                "exit 1",
                (
                    "fail",
                    oc.FAIL,
                    "check_failed",
                    False,
                    "My_Test failed against frr_bgp",
                ),
                id="fail",
            ),
            pytest.param(
                _grade("INCONCLUSIVE", "The tester was still running when graded"),
                "",
                "exit 1",
                (
                    "incomplete",
                    oc.INCOMPLETE,
                    "aborted",
                    True,
                    "The tester was still running when graded",
                ),
                id="incomplete",
            ),
            pytest.param(
                None,
                "> open\n",
                "exec sleep 30",
                ("timeout", oc.INCOMPLETE, "timeout", True, "Timeout exceeded"),
                id="timeout",
            ),
            pytest.param(
                None,
                None,
                "exit 1",
                ("error", oc.ERROR, "internal_error", False, "no grade and no tester"),
                id="error",
            ),
        ],
    )
    def test_the_outcome_follows_the_verdict_and_counts_the_run(
        self, tmp_path, grade, stdout, ending, expected
    ):
        """``evaluated`` is the run, not the properties the tester checks in it.

        A tester reports no tally of those, so ``granularity`` says what the 1
        counts. ``error`` alone cannot give the outcome: a failed test leaves it None.
        """
        _, submodule = panther_root(tmp_path, _panther_script(grade, stdout, ending))
        verdict, status, reason, partial, detail = expected
        tool = iut_test_tool(str(submodule))
        limit = 3 if verdict == "timeout" else 120
        result = _run_tool(tool, protocol="bgp", timeout=limit)
        outcome = result["outcome"]
        oc.validate(outcome)
        assert result["verdict"] == verdict
        assert (outcome["status"], outcome["reason"]) == (status, reason)
        assert outcome["partial"] is partial
        if detail is None:
            assert not outcome["detail"]
        else:
            assert outcome["detail"].startswith(detail)
        decided = verdict in ("pass", "fail")
        assert result["error"] == (None if decided else outcome["detail"])
        evidence = outcome["evidence"]
        assert evidence["kind"] == "checks"
        assert (
            evidence["evaluated"],
            evidence["discharged"],
            evidence["refuted"],
        ) == (int(decided), int(verdict == "pass"), int(verdict == "fail"))
        named = evidence["subjects" if decided else "unevaluated"]
        assert named == ["My_Test"]
        assert result["output_dir"]
        assert evidence["witness"] == {
            "granularity": "test_run",
            "output_dir": result["output_dir"],
            "experiment_summary": {"tests": {"results": [{"status": "failed"}]}},
        }

    def test_only_a_true_passed_is_a_pass(self, tmp_path):
        grade = _grade("NO_VIOLATION_FOUND")
        grade["ivy_tester"]["results"]["passed"] = "False"
        _, result = self._run(tmp_path, grade, "test_completed\n")
        assert result["verdict"] == "incomplete"

    @pytest.mark.parametrize(
        ("ungraded", "cause"),
        [
            ({"error": "no such log\nmore", "status": "failed"}, "no such log"),
            ({"status": "no_results"}, "no_results"),
        ],
    )
    def test_a_tester_panther_could_not_grade_gives_its_own_cause(
        self, tmp_path, ungraded, cause
    ):
        """Its results are null, beside a passing tester or alone."""
        entry = {"checker": {"results": None, **ungraded}}
        for number, grade in enumerate(
            [{**_grade("NO_VIOLATION_FOUND"), **entry}, entry]
        ):
            case = tmp_path / str(number)
            case.mkdir()
            _, result = self._run(case, grade, "test_completed\n")
            assert result["verdict"] == "incomplete"
            assert f"did not grade checker ({cause})" in result["error"]
            assert "\n" not in result["error"]

    @pytest.mark.parametrize(
        ("stdout", "verdict"), [("", "error"), (_VIOLATION, "fail")]
    )
    def test_a_grade_file_that_grades_nothing_is_no_grade(
        self, tmp_path, stdout, verdict
    ):
        grade = {"ivy_tester": {"results": None, "error": "boom", "status": "failed"}}
        _, result = self._run(tmp_path, grade, stdout)
        assert result["verdict"] == verdict

    @pytest.mark.parametrize("content", ["{", r"\377\376{"])
    def test_an_unreadable_grade_is_no_grade(self, tmp_path, content):
        ending = f"printf '{content}' > \"$run/analysis/analysis_results.json\"; exit 1"
        _, result = self._run(tmp_path, None, "test_completed\n", ending)
        assert result["verdict"] == "incomplete"
        assert "no grade" in result["outcome"]["detail"]

    def test_the_tester_is_the_one_the_configuration_names(self, tmp_path):
        """Its log directory is its service name, whatever the service is called."""
        script = _panther_script(None, _VIOLATION).replace("ivy_tester", "checker")
        services = {
            "iut": {"implementation": {"name": "frr_bgp", "type": "iut"}},
            "tester": {"name": "checker", "implementation": _TESTER},
        }
        result = self._run_config(tmp_path, script, services)
        assert result["verdict"] == "fail"

    @pytest.mark.parametrize(
        ("finish_line", "verdict"), [("", "incomplete"), ("test_completed", "pass")]
    )
    def test_a_pass_needs_the_finish_line_of_every_tester(
        self, tmp_path, finish_line, verdict
    ):
        grade = _grade("NO_VIOLATION_FOUND")
        grade["checker"] = grade["ivy_tester"]
        ending = (
            'mkdir "$run/logs/checker"\n'
            f'echo "> open {finish_line}" > "$run/logs/checker/stdout.log"'
        )
        script = _panther_script(grade, "test_completed\n", ending)
        services = {name: {"implementation": _TESTER} for name in grade}
        result = self._run_config(tmp_path, script, services)
        assert result["verdict"] == verdict

    @pytest.mark.parametrize(
        ("ending", "verdict"),
        [
            pytest.param("", "fail", id="every-test-ran"),
            pytest.param('rm -r "$run"', "error", id="the-first-never-started"),
        ],
    )
    def test_the_verdict_is_the_configurations_first_tests(
        self, tmp_path, ending, verdict
    ):
        """The tool names that test; the others passing says nothing of it."""
        passed = shlex.quote(json.dumps(_grade("NO_VIOLATION_FOUND")))
        others = "\n".join(
            [
                "for n in 1 2 10; do",
                '  other="$exp/${n}_Other"',
                '  mkdir -p "$other/analysis" "$other/logs/ivy_tester"',
                f'  printf %s {passed} > "$other/analysis/analysis_results.json"',
                '  echo test_completed > "$other/logs/ivy_tester/stdout.log"',
                "done",
            ]
        )
        script = _panther_script(None, _VIOLATION, f"{others}\n{ending}")
        first = {"ivy_tester": {"implementation": _TESTER}}
        other = {"other_tester": {"implementation": _TESTER}}
        result = self._run_config(tmp_path, script, first, other)
        assert result["verdict"] == verdict


class TestOutputLookupIsRootedAtPanther:
    """PANTHER writes relative to ``panther run``'s cwd, the repository root."""

    @pytest.mark.parametrize("started_at", ["the-submodule", "the-repository"])
    def test_generated_config_finds_the_experiment_under_panther_root(
        self, tmp_path, started_at
    ):
        root, submodule = panther_root(tmp_path, _FAKE_PANTHER_WRITER)
        start = submodule if started_at == "the-submodule" else root
        result = _run_tool(iut_test_tool(str(start)), protocol="bgp")
        experiment = Path(result["output_dir"])
        assert experiment.name == "2000-01-01_08-00-00"
        assert experiment.parent.parent == root / "outputs"
        assert result["experiment_summary"] == {
            "tests": {"results": [{"status": "passed"}]}
        }
        assert result["iut_logs"] == "--- 0_My_Test/test.log ---\ntester log line\n"
        assert result["verdict"] == "pass"  # PANTHER's grade decides, rc was 1

    @pytest.mark.parametrize("output_dir", ["custom_out", None])
    def test_user_config_finds_the_experiment_under_its_output_dir(
        self, tmp_path, output_dir
    ):
        root, submodule = panther_root(tmp_path, _FAKE_PANTHER_WRITER)
        config: dict[str, Any] = {
            "tests": [
                {
                    "name": "t",
                    "services": {
                        "ivy_tester": {
                            "implementation": {"name": "panther_ivy", "type": "testers"}
                        }
                    },
                }
            ]
        }
        if output_dir:
            config["paths"] = {"output_dir": output_dir}
        (root / "cfg.yaml").write_text(yaml.dump(config))
        tool = iut_test_tool(str(submodule))
        result = _run_tool(tool, protocol="bgp", config_path=str(root / "cfg.yaml"))
        expected = root / (output_dir or "outputs") / "2000-01-01_08-00-00"
        assert result["output_dir"] == str(expected)
        assert result["experiment_summary"] is not None
        assert "tester log line" in result["iut_logs"]

    @pytest.mark.parametrize("config", ["generated", "the-callers"])
    def test_the_newest_experiment_is_the_runs(self, tmp_path, config):
        """The folder modified last, whatever the others beside it are called."""
        ending = (
            'for other in "$out/0000_older" "$out/zzzz_older"; do\n'
            '  mkdir -p "$other/0_Other"\n'
            '  touch -t 200001010000 "$other"\n'
            "done\n"
        )
        script = _panther_script(None, "> open\n", ending)
        root, submodule = panther_root(tmp_path, script)
        arguments = {}
        if config == "the-callers":
            tests = [{"name": "t", "services": {"t": {"implementation": _TESTER}}}]
            (root / "cfg.yaml").write_text(json.dumps({"tests": tests}))
            arguments["config_path"] = str(root / "cfg.yaml")
        tool = iut_test_tool(str(submodule))
        result = _run_tool(tool, protocol="bgp", **arguments)
        assert Path(result["output_dir"]).name == "2000-01-01_08-00-00"

    @pytest.mark.parametrize("earlier_run", [True, False])
    def test_a_folder_older_than_the_run_is_not_its_experiment(
        self, tmp_path, earlier_run
    ):
        """A caller's configuration shares its output folder with other runs."""
        root, submodule = panther_root(tmp_path, "#!/bin/sh\nexit 4\n")
        if earlier_run:
            experiment = root / "outputs" / "2000-01-01_08-00-00"
            experiment.mkdir(parents=True)
            before = time.time() - 60
            os.utime(experiment, (before, before))
        (root / "cfg.yaml").write_text(json.dumps({"tests": [{"name": "t"}]}))
        tool = iut_test_tool(str(submodule))
        result = _run_tool(tool, protocol="bgp", config_path=str(root / "cfg.yaml"))
        assert result["output_dir"] == ""
        assert f"no tester output in {root / 'outputs'}:" in result["error"]

    def test_a_missing_summary_or_test_log_leaves_its_field_empty(self, tmp_path):
        ending = 'rm "$exp/experiment_summary.json" "$run/test.log"'
        script = _panther_script(None, "> open\n", ending)
        _, submodule = panther_root(tmp_path, script)
        result = _run_tool(iut_test_tool(str(submodule)), protocol="bgp")
        assert result["output_dir"]
        assert (result["experiment_summary"], result["iut_logs"]) == (None, "")

    def test_the_log_of_every_test_is_there_under_its_folders_name(self, tmp_path):
        ending = "\n".join(
            [
                "for n in 3 1 2; do",
                '  mkdir "$exp/${n}_Other"',
                '  echo "log of $n" > "$exp/${n}_Other/test.log"',
                "done",
            ]
        )
        script = _panther_script(None, "> open\n", ending)
        _, submodule = panther_root(tmp_path, script)
        result = _run_tool(iut_test_tool(str(submodule)), protocol="bgp")
        assert result["iut_logs"].splitlines() == [
            "--- 0_My_Test/test.log ---",
            "tester log line",
            "",
            "--- 1_Other/test.log ---",
            "log of 1",
            "",
            "--- 2_Other/test.log ---",
            "log of 2",
            "",
            "--- 3_Other/test.log ---",
            "log of 3",
        ]

    def test_a_long_test_log_keeps_its_tail_and_names_its_whole_length(self, tmp_path):
        ending = (
            "printf '%5000s' '' | tr ' ' x > \"$run/test.log\"\n"
            'echo end >> "$run/test.log"'
        )
        script = _panther_script(None, "> open\n", ending)
        _, submodule = panther_root(tmp_path, script)
        result = _run_tool(iut_test_tool(str(submodule)), protocol="bgp")
        whole = "--- 0_My_Test/test.log ---\n" + "x" * 5000 + "end\n"
        assert result["iut_logs"] == whole[-3000:]
        assert result["iut_logs_total"] == len(whole)
