"""Unit tests for ivy_iut_test MCP tool helpers."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import signal
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml

from ivy_lsp.infra.utils.async_subprocess import register_pid, unregister_pid
from ivy_lsp.mcp.tools.iut_testing import (
    _build_experiment_config,
    _collect_iut_logs,
    _find_output_dir_by_timestamp,
    _find_output_dir_deterministic,
    _load_experiment_summary,
    _prepare_user_config,
    _refine_verdict,
    _resolve_panther_root,
    _validate_inputs,
)
from tests._silent_handlers import find_silent_broad_handlers


def _seed_protocols(tmp_path):
    """A fake PANTHER root whose ``client_server/`` holds two protocols plus noise."""
    root = tmp_path / "repo"
    base = root / "panther" / "plugins" / "protocols" / "client_server"
    for name in ("bgp", "quic", "__pycache__"):
        (base / name).mkdir(parents=True)
    (base / "__init__.py").write_text("")
    (base / "client_server.py").write_text("")
    return root


class TestResolvePantherRoot:
    """Cover the walk from the workspace root up to the repository root.

    The MCP workspace root is the panther_ivy tester submodule, which itself
    lives at panther/plugins/services/testers/panther_ivy. Plugin lookups and the
    `panther run` cwd need the repository root ABOVE that, so passing the
    workspace root straight through builds panther_ivy/panther/plugins/... --
    a path that can never exist.
    """

    def _make_repo(self, tmp_path):
        repo = tmp_path / "repo"
        (repo / "panther" / "plugins" / "protocols" / "client_server" / "bgp").mkdir(
            parents=True
        )
        (repo / "panther" / "plugins" / "services" / "iut" / "bgp" / "frr_bgp").mkdir(
            parents=True
        )
        return repo

    def test_walks_up_from_tester_submodule(self, tmp_path):
        repo = self._make_repo(tmp_path)
        submodule = (
            repo / "panther" / "plugins" / "services" / "testers" / "panther_ivy"
        )
        submodule.mkdir(parents=True)
        assert _resolve_panther_root(str(submodule)) == str(repo.resolve())

    def test_returns_input_when_already_repo_root(self, tmp_path):
        repo = self._make_repo(tmp_path)
        assert _resolve_panther_root(str(repo)) == str(repo.resolve())

    def test_never_returns_the_start_directory_when_no_repo_above(self, tmp_path):
        """The silent fallback to the start directory is gone."""
        orphan = tmp_path / "nowhere"
        orphan.mkdir()
        assert _resolve_panther_root(str(orphan)) is None

    def test_resolved_root_satisfies_validate_inputs(self, tmp_path):
        """The regression: validation must pass when handed the workspace root."""
        repo = self._make_repo(tmp_path)
        submodule = (
            repo / "panther" / "plugins" / "services" / "testers" / "panther_ivy"
        )
        submodule.mkdir(parents=True)
        resolved = _resolve_panther_root(str(submodule))
        assert _validate_inputs("bgp", "some_test", "frr_bgp", resolved) is None
        # And the unresolved workspace root is exactly what used to fail.
        assert (
            _validate_inputs("bgp", "some_test", "frr_bgp", str(submodule)) is not None
        )


class TestValidateInputs:
    def test_missing_protocol(self, tmp_path):
        assert (
            _validate_inputs("", "test", "iut", str(tmp_path)) == "protocol is required"
        )

    def test_missing_test_name(self, tmp_path):
        assert (
            _validate_inputs("bgp", "", "iut", str(tmp_path)) == "test_name is required"
        )

    def test_missing_iut_name(self, tmp_path):
        assert (
            _validate_inputs("bgp", "test", "", str(tmp_path)) == "iut_name is required"
        )

    def test_unknown_protocol_with_nothing_discovered_omits_the_hint(self, tmp_path):
        result = _validate_inputs("nonexistent", "test", "iut", str(tmp_path))
        assert "not found" in result
        assert "Known protocols" not in result

    def test_hint_lists_exactly_the_discovered_protocol_directories(self, tmp_path):
        """``__pycache__`` and the two files in ``client_server/`` are not protocols."""
        root = _seed_protocols(tmp_path)
        result = _validate_inputs("nonexistent", "test", "iut", str(root))
        assert result.endswith("Known protocols: bgp, quic"), result

    def test_a_protocol_absent_from_the_tree_is_not_listed_as_known(self, tmp_path):
        root = _seed_protocols(tmp_path)
        result = _validate_inputs("coap", "test", "iut", str(root))
        assert "Protocol 'coap' not found" in result
        assert "coap" not in result.split("Known protocols:")[-1]

    def test_unknown_iut(self, tmp_path):
        proto_dir = (
            tmp_path / "panther" / "plugins" / "protocols" / "client_server" / "bgp"
        )
        proto_dir.mkdir(parents=True)
        result = _validate_inputs("bgp", "test", "bad_iut", str(tmp_path))
        assert "IUT plugin 'bad_iut' not found" in result

    def test_valid_inputs(self, tmp_path):
        proto_dir = (
            tmp_path / "panther" / "plugins" / "protocols" / "client_server" / "bgp"
        )
        proto_dir.mkdir(parents=True)
        iut_dir = (
            tmp_path / "panther" / "plugins" / "services" / "iut" / "bgp" / "frr_bgp"
        )
        iut_dir.mkdir(parents=True)
        assert _validate_inputs("bgp", "test", "frr_bgp", str(tmp_path)) is None


class TestBuildExperimentConfig:
    def test_default_config(self):
        config = _build_experiment_config(
            protocol="bgp",
            test_name="bgp_speaker_test_join",
            iut_name="frr_bgp",
            version="",
            timeout=120,
            run_id="abc12345",
        )
        assert config["paths"]["output_dir"] == "outputs/ivy-iut-abc12345"
        test_entry = config["tests"][0]
        assert test_entry["services"]["iut"]["implementation"]["name"] == "frr_bgp"
        assert (
            test_entry["services"]["ivy_tester"]["implementation"]["test"]
            == "bgp_speaker_test_join"
        )
        assert "version" not in test_entry["services"]["iut"]["protocol"]

    def test_with_extra_params(self):
        config = _build_experiment_config(
            protocol="bgp",
            test_name="test",
            iut_name="frr_bgp",
            version="rfc4271",
            timeout=60,
            run_id="xyz",
            extra_params={"speaker_as": "99"},
        )
        test_entry = config["tests"][0]
        assert test_entry["services"]["iut"]["implementation"]["version_config"] == {
            "speaker_as": "99"
        }
        assert test_entry["services"]["ivy_tester"]["implementation"][
            "version_config"
        ] == {"speaker_as": "99"}
        assert test_entry["services"]["iut"]["protocol"]["version"] == "rfc4271"

    def test_deterministic_output_dir(self):
        config = _build_experiment_config(
            protocol="quic",
            test_name="t",
            iut_name="i",
            version="",
            timeout=60,
            run_id="deadbeef",
        )
        assert "deadbeef" in config["paths"]["output_dir"]


class TestPrepareUserConfig:
    def test_overrides_test_name_and_timeout(self, tmp_path):
        original = {
            "tests": [
                {
                    "name": "Original",
                    "services": {
                        "iut": {
                            "timeout": 30,
                            "implementation": {"name": "frr_bgp", "type": "iut"},
                        },
                        "ivy_tester": {
                            "timeout": 30,
                            "implementation": {
                                "name": "panther_ivy",
                                "type": "testers",
                                "test": "old_test",
                            },
                        },
                    },
                }
            ]
        }
        config_file = tmp_path / "config.yaml"
        with open(config_file, "w") as f:
            yaml.dump(original, f)

        result = _prepare_user_config(str(config_file), "new_test", 999)
        svc = result["tests"][0]["services"]
        assert svc["ivy_tester"]["implementation"]["test"] == "new_test"
        assert svc["ivy_tester"]["timeout"] == 999
        assert svc["iut"]["timeout"] == 999

    def test_raises_on_empty_tests(self, tmp_path):
        config_file = tmp_path / "config.yaml"
        with open(config_file, "w") as f:
            yaml.dump({"tests": []}, f)

        with pytest.raises(ValueError, match="No tests found"):
            _prepare_user_config(str(config_file), "test", 60)


class TestFindOutputDir:
    def test_deterministic_returns_the_experiment_dir_panther_created(self, tmp_path):
        """PANTHER nests ``<timestamp>`` inside ``paths.output_dir``.

        That nested directory is the one holding ``experiment_summary.json``.
        """
        experiment = tmp_path / "outputs" / "ivy-iut-abc123" / "2000-01-01_08-00-00"
        experiment.mkdir(parents=True)
        assert _find_output_dir_deterministic(str(tmp_path), "abc123") == str(
            experiment
        )

    def test_deterministic_returns_the_newest_child(self, tmp_path):
        base = tmp_path / "outputs" / "ivy-iut-abc123"
        older = base / "2000-01-01_07-00-00"
        newer = base / "2000-01-01_08-00-00"
        older.mkdir(parents=True)
        newer.mkdir()
        os.utime(older, (1_000_000, 1_000_000))
        os.utime(newer, (2_000_000, 2_000_000))
        assert _find_output_dir_deterministic(str(tmp_path), "abc123") == str(newer)

    def test_deterministic_not_found(self, tmp_path):
        assert _find_output_dir_deterministic(str(tmp_path), "nope") is None

    def test_timestamp_finds_newest(self, tmp_path):
        import time as _time

        outputs = tmp_path / "outputs"
        outputs.mkdir()
        old_dir = outputs / "old-run"
        old_dir.mkdir()
        _time.sleep(0.05)
        start = _time.time()
        _time.sleep(0.05)
        new_dir = outputs / "new-run"
        new_dir.mkdir()

        result = _find_output_dir_by_timestamp(str(tmp_path), start)
        assert result == str(new_dir)

    def test_timestamp_no_outputs(self, tmp_path):
        assert _find_output_dir_by_timestamp(str(tmp_path), 0.0) is None


class TestLoadExperimentSummary:
    def test_loads_valid_json(self, tmp_path):
        summary = {"tests": {"results": [{"status": "passed"}]}}
        summary_file = tmp_path / "experiment_summary.json"
        summary_file.write_text(json.dumps(summary))
        result = _load_experiment_summary(str(tmp_path))
        assert result == summary

    def test_returns_none_for_missing_file(self, tmp_path):
        assert _load_experiment_summary(str(tmp_path)) is None

    def test_returns_none_for_none_dir(self):
        assert _load_experiment_summary(None) is None


class TestCollectIutLogs:
    def test_collects_test_log(self, tmp_path):
        test_dir = tmp_path / "0_My_Test_"
        test_dir.mkdir()
        (test_dir / "test.log").write_text("some log output")
        result = _collect_iut_logs(str(tmp_path))
        assert "some log output" in result
        assert "0_My_Test_/test.log" in result

    def test_empty_dir(self, tmp_path):
        assert _collect_iut_logs(str(tmp_path)) == ""

    def test_none_dir(self):
        assert _collect_iut_logs(None) == ""

    def test_no_truncation_at_helper_level(self, tmp_path):
        test_dir = tmp_path / "0_Test_"
        test_dir.mkdir()
        (test_dir / "test.log").write_text("x" * 5000)
        result = _collect_iut_logs(str(tmp_path))
        assert len(result) > 3000


class TestRefineVerdict:
    def test_summary_passed_overrides_fail(self):
        summary = {"tests": {"results": [{"status": "passed"}]}}
        assert _refine_verdict("fail", summary) == "pass"

    def test_summary_failed_overrides_pass(self):
        summary = {"tests": {"results": [{"status": "failed"}]}}
        assert _refine_verdict("pass", summary) == "fail"

    def test_summary_timeout(self):
        summary = {"tests": {"results": [{"status": "timeout"}]}}
        assert _refine_verdict("fail", summary) == "timeout"

    def test_summary_unknown_keeps_subprocess(self):
        summary = {"tests": {"results": [{"status": "unknown"}]}}
        assert _refine_verdict("fail", summary) == "fail"

    def test_no_results_keeps_subprocess(self):
        assert _refine_verdict("pass", {"tests": {}}) == "pass"

    def test_empty_summary_keeps_subprocess(self):
        assert _refine_verdict("error", {}) == "error"


class MockToolContext:
    """Minimal mock for the MCP ToolContext."""

    def __init__(self, root: str):
        self.root = root


def _make_iut_tool(root: str):
    """Create the tool function by calling register_iut_testing_tools.

    Patches safe_tool to be a no-op so we test the tool logic directly
    without needing the full MCP infrastructure (sidecar, config, etc.).
    """
    from ivy_lsp.mcp.tools.iut_testing import register_iut_testing_tools

    mock_mcp = MagicMock()
    captured_fn = None

    def capture_tool():
        def decorator(fn):
            nonlocal captured_fn
            captured_fn = fn
            return fn

        return decorator

    mock_mcp.tool = capture_tool
    ctx = MockToolContext(root)

    def noop_safe_tool(**_kwargs):
        def passthrough(fn):
            return fn

        return passthrough

    with patch("ivy_lsp.mcp.tools.iut_testing.safe_tool", noop_safe_tool, create=True):
        with patch("ivy_lsp.mcp.tools.safe_tool", noop_safe_tool):
            register_iut_testing_tools(mock_mcp, ctx)
    return captured_fn


# Records the config it was handed, then plays PANTHER's writer: the experiment
# directory ``<paths.output_dir>/<timestamp>`` relative to the cwd, holding the
# summary and one test log. A plain sh script, never Python: a Python child
# loads the venv's coverage .pth files and can break the suite's coverage combine.
_FAKE_PANTHER_WRITER = """#!/bin/sh
cp "$3" "$(dirname "$0")/captured-config.yaml"
out=$(sed -n 's/^  output_dir: //p' "$3")
out=${out:-outputs}
exp="$out/2000-01-01_08-00-00"
mkdir -p "$exp/My_Test"
echo '{"tests": {"results": [{"status": "passed"}]}}' > "$exp/experiment_summary.json"
echo 'tester log line' > "$exp/My_Test/test.log"
exit 1
"""


def _fake_root(tmp_path, panther_script: str | None = None):
    """A fake PANTHER root: bgp, one IUT, the tester submodule, optionally a CLI.

    Returns:
        ``(root, submodule)``. The tool's workspace root is ``submodule``, as in
        production, so anything joined onto it instead of ``root`` misses.
    """
    root = _seed_protocols(tmp_path)
    (root / "panther" / "plugins" / "services" / "iut" / "bgp" / "frr_bgp").mkdir(
        parents=True
    )
    submodule = root / "panther" / "plugins" / "services" / "testers" / "panther_ivy"
    submodule.mkdir(parents=True)
    if panther_script is not None:
        script = root / ".venv" / "bin" / "panther"
        script.parent.mkdir(parents=True)
        script.write_text(panther_script)
        script.chmod(0o755)
    return root, submodule


def _run_tool(tool, **kwargs):
    kwargs.setdefault("test_name", "My_Test")
    kwargs.setdefault("iut_name", "frr_bgp")
    return asyncio.run(tool(**kwargs))


class TestIutTestTool:
    """Tests for the registered ivy_iut_test MCP tool."""

    def _make_tool(self, root: str):
        return _make_iut_tool(root)

    def test_panther_not_found(self, tmp_path):
        """A valid root, so the missing CLI is the branch under test."""
        root, submodule = _fake_root(tmp_path)
        tool = self._make_tool(str(submodule))
        with patch("shutil.which", return_value=None):
            result = asyncio.run(tool(protocol="bgp", test_name="t", iut_name="i"))
        assert result["success"] is False
        assert "panther CLI not found" in result["error"]

    def test_validation_failure(self, tmp_path):
        """A valid root, so the protocol lookup is the branch under test."""
        root, submodule = _fake_root(tmp_path)
        tool = self._make_tool(str(submodule))
        with patch("shutil.which", return_value="/usr/bin/panther"):
            result = asyncio.run(
                tool(protocol="nonexistent", test_name="t", iut_name="i")
            )
        assert result["success"] is False
        assert "Protocol 'nonexistent' not found" in result["error"]
        assert "Known protocols: bgp, quic" in result["error"]

    def test_unlisted_protocol_is_refused_and_not_advertised(self, tmp_path):
        root, submodule = _fake_root(tmp_path)
        tool = self._make_tool(str(submodule))
        with patch("shutil.which", return_value="/usr/bin/panther"):
            result = asyncio.run(tool(protocol="coap", test_name="t", iut_name="i"))
        assert result["success"] is False
        assert "Protocol 'coap' not found" in result["error"]
        assert "coap" not in result["error"].split("Known protocols:")[-1]

    def test_timeout_verdict(self, tmp_path):
        proto = tmp_path / "panther" / "plugins" / "protocols" / "client_server" / "bgp"
        proto.mkdir(parents=True)
        iut = tmp_path / "panther" / "plugins" / "services" / "iut" / "bgp" / "frr_bgp"
        iut.mkdir(parents=True)

        tool = self._make_tool(str(tmp_path))

        async def mock_communicate():
            await asyncio.sleep(10)
            return b"", b""

        mock_proc = AsyncMock()
        mock_proc.communicate = mock_communicate
        mock_proc.kill = MagicMock()

        with patch("shutil.which", return_value="/usr/bin/panther"):
            with patch(
                "asyncio.create_subprocess_exec",
                return_value=mock_proc,
            ):
                result = asyncio.run(
                    tool(
                        protocol="bgp",
                        test_name="test",
                        iut_name="frr_bgp",
                        timeout=1,
                    )
                )

        assert result["verdict"] == "timeout"
        assert result["error"] is not None


class TestNoRootRefusal:
    """No ancestor with ``panther/plugins`` is a refusal, not a fallback."""

    @pytest.mark.parametrize(
        ("start", "levels"),
        [("/a/b/c/d/e/f/g/h/i/j", 8), ("/a/b", 3)],
    )
    def test_refusal_names_the_start_directory_and_levels_searched(self, start, levels):
        tool = _make_iut_tool(start)
        with patch("os.path.isdir", return_value=False):
            with patch("shutil.which", return_value="/usr/bin/panther"):
                result = asyncio.run(tool(protocol="bgp", test_name="t", iut_name="i"))
        assert result["success"] is False
        assert start in result["error"]
        assert re.search(rf"\b{levels}\b", result["error"]), result["error"]

    def test_refusal_is_typed_environment_missing(self):
        tool = _make_iut_tool("/a/b")
        with patch("os.path.isdir", return_value=False):
            with patch("shutil.which", return_value="/usr/bin/panther"):
                result = asyncio.run(tool(protocol="bgp", test_name="t", iut_name="i"))
        assert result["outcome"]["status"] == "ERROR"
        assert result["outcome"]["reason"] == "environment_missing"
        assert result["outcome"]["detail"] == result["error"]

    def test_root_is_resolved_before_the_panther_binary(self):
        tool = _make_iut_tool("/a/b")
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
        """Wrap the PID registry's two functions as the tool module sees them.

        Each wrapper records its call, then calls the real function, so the
        registry behaves as in production.

        Yields:
            ``(registered, unregistered)``: every registration as
            ``(pid, description, session id read at registration)``, and every
            unregistered PID, in call order.
        """
        registered: list[tuple[int, str, int]] = []
        unregistered: list[int] = []

        def record_register(pid: int, description: str) -> None:
            registered.append((pid, description, os.getsid(pid)))
            register_pid(pid, description)

        def record_unregister(pid: int) -> None:
            unregistered.append(pid)
            unregister_pid(pid)

        module = "ivy_lsp.mcp.tools.iut_testing"
        with patch(f"{module}.register_pid", record_register, create=True):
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
        root, submodule = _fake_root(tmp_path, "#!/bin/sh\nexec sleep 1\n")
        tool = _make_iut_tool(str(submodule))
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
        assert result["verdict"] == "pass"
        assert unregistered == [pid]

    def test_timeout_unregisters_the_pid(self, tmp_path):
        root, submodule = _fake_root(tmp_path, "#!/bin/sh\nexec sleep 30\n")
        tool = _make_iut_tool(str(submodule))
        result, registered, unregistered = self._run_recording(
            tool, protocol="bgp", test_name="t", iut_name="frr_bgp", timeout=1
        )
        assert registered, "the child's PID was never registered"
        pid = registered[0][0]
        assert result["verdict"] == "timeout"
        assert unregistered == [pid]

    def test_a_cancelled_run_stays_registered_for_the_shutdown_sweep(self, tmp_path):
        root, submodule = _fake_root(tmp_path, "#!/bin/sh\nexec sleep 30\n")
        tool = _make_iut_tool(str(submodule))

        async def cancel_once_registered(registered):
            task = asyncio.ensure_future(
                tool(protocol="bgp", test_name="t", iut_name="frr_bgp")
            )
            for _ in range(100):
                if registered:
                    break
                await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        with self._recording_registry() as (registered, unregistered):
            asyncio.run(cancel_once_registered(registered))
        assert registered, "the child's PID was never registered"
        pid = registered[0][0]
        try:
            assert unregistered == []
        finally:
            # The test plays the shutdown sweep: kill the child's session.
            unregister_pid(pid)
            try:
                os.killpg(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
            except (ProcessLookupError, ChildProcessError):
                pass


class TestNormalisedProtocol:
    """The value that was validated is the value PANTHER receives."""

    def test_generated_config_and_payload_carry_the_normalised_protocol(self, tmp_path):
        root, submodule = _fake_root(tmp_path, _FAKE_PANTHER_WRITER)
        tool = _make_iut_tool(str(submodule))
        result = _run_tool(tool, protocol=" BGP ")
        captured = yaml.safe_load(
            (root / ".venv" / "bin" / "captured-config.yaml").read_text()
        )
        services = captured["tests"][0]["services"]
        assert services["iut"]["protocol"]["name"] == "bgp"
        assert services["ivy_tester"]["protocol"]["name"] == "bgp"
        assert result["protocol"] == "bgp"

    def test_user_config_payload_carries_the_normalised_protocol(self, tmp_path):
        root, submodule = _fake_root(tmp_path, _FAKE_PANTHER_WRITER)
        (root / "cfg.yaml").write_text(
            yaml.dump({"tests": [{"name": "t", "services": {}}]})
        )
        tool = _make_iut_tool(str(submodule))
        result = _run_tool(tool, protocol=" BGP ", config_path=str(root / "cfg.yaml"))
        assert result["protocol"] == "bgp"


class TestConfigErrorLeaksNoFileBytes:
    """A binary config_path must not echo a byte of the file."""

    def test_decode_error_names_the_argument_and_type_only(self, tmp_path):
        root, submodule = _fake_root(tmp_path, _FAKE_PANTHER_WRITER)
        (root / "binary.yaml").write_bytes(b"\xff\xfe\x00\x81tests")
        tool = _make_iut_tool(str(submodule))
        result = _run_tool(tool, protocol="bgp", config_path=str(root / "binary.yaml"))
        assert result["success"] is False
        assert "config_path" in result["error"]
        assert "UnicodeDecodeError" in result["error"]
        assert "0xff" not in result["error"]
        assert "position" not in result["error"]

    def test_yaml_tag_error_quotes_nothing_from_the_file(self, tmp_path):
        """A tag's constructor raises a plain ValueError quoting the value."""
        root, submodule = _fake_root(tmp_path, _FAKE_PANTHER_WRITER)
        (root / "tagged.yaml").write_text("tests:\n  - name: !!int secretvalue\n")
        tool = _make_iut_tool(str(submodule))
        result = _run_tool(tool, protocol="bgp", config_path=str(root / "tagged.yaml"))
        assert result["success"] is False
        assert result["error"] == "Config error in 'config_path': ValueError"

    def test_a_config_without_tests_still_names_the_path(self, tmp_path):
        root, submodule = _fake_root(tmp_path, _FAKE_PANTHER_WRITER)
        (root / "empty.yaml").write_text(yaml.dump({"tests": []}))
        tool = _make_iut_tool(str(submodule))
        result = _run_tool(tool, protocol="bgp", config_path=str(root / "empty.yaml"))
        assert result["error"] == f"No tests found in config at {root / 'empty.yaml'}"

    def test_missing_file_still_names_the_path(self, tmp_path):
        root, submodule = _fake_root(tmp_path, _FAKE_PANTHER_WRITER)
        tool = _make_iut_tool(str(submodule))
        result = _run_tool(tool, protocol="bgp", config_path=str(root / "gone.yaml"))
        assert "Config file not found" in result["error"]
        assert str(root / "gone.yaml") in result["error"]


class TestOutputLookupIsRootedAtPanther:
    """PANTHER writes relative to ``panther run``'s cwd, the repository root."""

    def test_generated_config_finds_the_experiment_under_panther_root(self, tmp_path):
        root, submodule = _fake_root(tmp_path, _FAKE_PANTHER_WRITER)
        tool = _make_iut_tool(str(submodule))
        result = _run_tool(tool, protocol="bgp")
        experiment = Path(result["output_dir"])
        assert experiment.name == "2000-01-01_08-00-00"
        assert experiment.parent.parent == root / "outputs"
        assert result["experiment_summary"] is not None
        assert "tester log line" in result["iut_logs"]
        assert result["verdict"] == "pass"  # refined from the summary, rc was 1

    @pytest.mark.parametrize("output_dir", ["custom_out", None])
    def test_user_config_finds_the_experiment_under_its_output_dir(
        self, tmp_path, output_dir
    ):
        root, submodule = _fake_root(tmp_path, _FAKE_PANTHER_WRITER)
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
        tool = _make_iut_tool(str(submodule))
        result = _run_tool(tool, protocol="bgp", config_path=str(root / "cfg.yaml"))
        expected = root / (output_dir or "outputs") / "2000-01-01_08-00-00"
        assert result["output_dir"] == str(expected)
        assert result["experiment_summary"] is not None
        assert "tester log line" in result["iut_logs"]


class TestNoSilentBroadHandlers:
    def test_iut_testing_has_no_silent_broad_handlers(self):
        path = os.path.join(
            os.path.dirname(__file__), "..", "ivy_lsp", "mcp", "tools", "iut_testing.py"
        )
        assert find_silent_broad_handlers(path) == []
