"""Tests for the ``.ivy-lsp.yaml`` configuration file and its env overrides.

Engine Landing ticket 15 (rulings of ticket 48): one loader reads
``<root>/.ivy-lsp.yaml``, each key's single env var overrides the file, and the
built-in default applies when neither is set.

Every ``ivy_lsp`` import sits inside a test function or fixture, so a missing
symbol fails the one row that needs it rather than the whole file at collection.
"""

from __future__ import annotations

import ast
import collections
import dataclasses
import functools
import inspect
import logging
import os
import threading
from pathlib import Path

import pytest

from tests.helpers.unreadable_yaml import UNREADABLE_VALUES, kind_said

_CFG_LOGGER = "ivy_lsp.infra.config"
_FILE_NAME = ".ivy-lsp.yaml"

# Env names whose presence would change what a loader test reads.
_ENV_PREFIXES = ("IVY_LSP_", "IVY_OBSERVABILITY_", "IVY_MCP_", "CLAUDE_PLUGIN_OPTION_")
_ENV_NAMES = (
    "IVY_CANONICAL_ROOT",
    "IVY_WORKSPACE_ROOT",
    "IVY_SESSION_ID",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def cfg_root(monkeypatch, tmp_path):
    """A tmp config root with every loader-relevant env var cleared."""
    for name in list(os.environ):
        if name.startswith(_ENV_PREFIXES) or name in _ENV_NAMES:
            monkeypatch.delenv(name, raising=False)
    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setenv("IVY_WORKSPACE_ROOT", str(root))
    return root


def _write(root: Path, text: str) -> Path:
    path = root / _FILE_NAME
    path.write_text(text)
    return path


def _fresh():
    """Drop the singleton and load the config again."""
    from ivy_lsp.infra.config import get_config, reset_config

    reset_config()
    return get_config()


def _cfg_records(caplog, level: int | None = None):
    return [
        r
        for r in caplog.records
        if r.name == _CFG_LOGGER and (level is None or r.levelno == level)
    ]


def _names_file(message: str, root: Path) -> bool:
    return _FILE_NAME in message and root.name in message


def _warnings_naming(caplog, root: Path, *needles: str):
    return [
        r
        for r in _cfg_records(caplog, logging.WARNING)
        if _names_file(r.getMessage(), root)
        and all(n in r.getMessage() for n in needles)
    ]


def _changed(before, after) -> dict:
    """The fields two configurations differ in, each with both its values."""
    old, new = dataclasses.asdict(before), dataclasses.asdict(after)
    return {k: (old[k], new[k]) for k in old if old[k] != new[k]}


def _dig(cfg, dotted: str):
    return functools.reduce(getattr, dotted.split("."), cfg)


# ---------------------------------------------------------------------------
# 1. Precedence: env > file > default
# ---------------------------------------------------------------------------


class TestPrecedence:
    def test_ivy_lsp_key_default_file_env(self, cfg_root, monkeypatch):
        assert _fresh().max_result_chars == 8000
        _write(cfg_root, "max_result_chars: 111\n")
        assert _fresh().max_result_chars == 111
        monkeypatch.setenv("IVY_LSP_MAX_RESULT_CHARS", "222")
        assert _fresh().max_result_chars == 222

    def test_non_ivy_lsp_prefixed_key_keeps_its_own_env_var(
        self, cfg_root, monkeypatch
    ):
        assert _fresh().observability_log_level == "WARNING"
        _write(cfg_root, "observability_log_level: ERROR\n")
        assert _fresh().observability_log_level == "ERROR"
        monkeypatch.setenv("IVY_OBSERVABILITY_LOG_LEVEL", "DEBUG")
        assert _fresh().observability_log_level == "DEBUG"

    def test_load_classmethod_reads_the_file_at_the_root(self, cfg_root):
        from ivy_lsp.infra.config import ServerConfig

        _write(cfg_root, "max_result_chars: 4321\n")
        assert ServerConfig.load().max_result_chars == 4321

    def test_existing_keys_read_the_file(self, cfg_root):
        _write(cfg_root, "model_build_timeout: 700\nlock_timeout: 12\n")
        cfg = _fresh()
        assert cfg.model_build_timeout == 700.0
        assert cfg.lock_timeout == 12.0


# ---------------------------------------------------------------------------
# 2. Root: IVY_WORKSPACE_ROOT > cwd
# ---------------------------------------------------------------------------


def test_root_precedence(cfg_root, monkeypatch, tmp_path):
    dirs = {}
    for name, value in (("wsroot", 1002), ("cwd", 1003)):
        d = tmp_path / name
        d.mkdir()
        _write(d, f"max_result_chars: {value}\n")
        dirs[name] = d
    monkeypatch.setenv("IVY_WORKSPACE_ROOT", str(dirs["wsroot"]))
    monkeypatch.chdir(dirs["cwd"])
    assert _fresh().max_result_chars == 1002
    monkeypatch.delenv("IVY_WORKSPACE_ROOT")
    assert _fresh().max_result_chars == 1003


def test_the_retired_root_name_does_not_locate_the_file(
    cfg_root, monkeypatch, tmp_path
):
    """``IVY_LSP_WORKSPACE`` alone leaves the root at the current directory."""
    dirs = {}
    for name, value in (("old", 1001), ("cwd", 1003)):
        d = tmp_path / name
        d.mkdir()
        _write(d, f"max_result_chars: {value}\n")
        dirs[name] = d
    monkeypatch.delenv("IVY_WORKSPACE_ROOT")
    monkeypatch.setenv("IVY_LSP_WORKSPACE", str(dirs["old"]))
    monkeypatch.chdir(dirs["cwd"])
    assert _fresh().max_result_chars == 1003


# ---------------------------------------------------------------------------
# 3. A bad file warns and the server continues (ruling 4)
# ---------------------------------------------------------------------------


class TestBadFile:
    def test_unparsable_yaml_gives_defaults_plus_env(
        self, cfg_root, monkeypatch, caplog
    ):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        monkeypatch.setenv("IVY_LSP_MAX_CONCURRENT_TOOLS", "7")
        _write(cfg_root, "max_result_chars: [unclosed\n")
        cfg = _fresh()
        assert cfg.max_result_chars == 8000
        assert cfg.max_concurrent_tools == 7
        assert _warnings_naming(caplog, cfg_root)

    @UNREADABLE_VALUES
    def test_a_file_yaml_cannot_build_gives_defaults_plus_env(
        self, cfg_root, monkeypatch, caplog, value
    ):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        monkeypatch.setenv("IVY_LSP_MAX_CONCURRENT_TOOLS", "7")
        (cfg_root / _FILE_NAME).write_bytes(b"max_result_chars: " + value)
        cfg = _fresh()
        assert cfg.max_result_chars == 8000
        assert cfg.max_concurrent_tools == 7
        assert _warnings_naming(caplog, cfg_root, f" ({kind_said(value)}")

    def test_not_a_mapping_gives_defaults_plus_env(self, cfg_root, monkeypatch, caplog):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        monkeypatch.setenv("IVY_LSP_MAX_CONCURRENT_TOOLS", "7")
        _write(cfg_root, "- max_result_chars\n- 5\n")
        cfg = _fresh()
        assert cfg.max_result_chars == 8000
        assert cfg.max_concurrent_tools == 7
        assert _warnings_naming(caplog, cfg_root)

    def test_empty_file_is_an_empty_mapping_without_a_warning(self, cfg_root, caplog):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        _write(cfg_root, "")
        assert _fresh().max_result_chars == 8000
        assert not _cfg_records(caplog, logging.WARNING)

    def test_unknown_key_is_ignored_with_a_warning(self, cfg_root, caplog):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        _write(cfg_root, "no_such_key: 1\nmax_result_chars: 555\n")
        cfg = _fresh()
        assert cfg.max_result_chars == 555
        assert not hasattr(cfg, "no_such_key")
        assert _warnings_naming(caplog, cfg_root, "no_such_key")

    def test_wrong_type_takes_that_keys_default(self, cfg_root, caplog):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        _write(cfg_root, 'lock_timeout: "abc"\nmax_result_chars: 555\n')
        cfg = _fresh()
        assert cfg.lock_timeout == 30.0
        assert cfg.max_result_chars == 555
        assert _warnings_naming(caplog, cfg_root, "lock_timeout")

    def test_below_floor_is_clamped_with_a_warning(self, cfg_root, caplog):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        _write(cfg_root, "lock_timeout: 1\n")
        assert _fresh().lock_timeout == 5.0
        assert _warnings_naming(caplog, cfg_root, "lock_timeout")

    @pytest.mark.parametrize("literal", [".nan", ".inf", "-.inf"])
    def test_non_finite_float_is_an_invalid_value(self, cfg_root, caplog, literal):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        _write(cfg_root, f"lock_timeout: {literal}\n")
        assert _fresh().lock_timeout == 30.0
        assert _warnings_naming(caplog, cfg_root, "lock_timeout")

    def test_unparsable_env_value_falls_through_to_the_file_value(
        self, cfg_root, monkeypatch, caplog
    ):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        monkeypatch.setenv("IVY_LSP_LOCK_TIMEOUT", "abc")
        _write(cfg_root, "lock_timeout: 12\n")
        assert _fresh().lock_timeout == 12.0
        line = [
            r.getMessage()
            for r in _cfg_records(caplog, logging.INFO)
            if _names_file(r.getMessage(), cfg_root)
        ][0]
        assert "lock_timeout" not in line

    def test_lock_timeout_floor_applies_to_the_env_var_too(self, cfg_root, monkeypatch):
        monkeypatch.setenv("IVY_LSP_LOCK_TIMEOUT", "1")
        assert _fresh().lock_timeout == 5.0

    def test_file_value_gets_the_same_normalisation_as_the_env_value(self, cfg_root):
        _write(cfg_root, "observability_log_level: error\n")
        assert _fresh().observability_log_level == "ERROR"

    def test_unknown_tool_row_is_ignored_with_a_warning(self, cfg_root, caplog):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        _write(cfg_root, "tool_timeouts:\n  ivy_bogus: 5\n  ivy_status: 20\n")
        cfg = _fresh()
        assert "ivy_bogus" not in cfg.tool_timeouts
        assert cfg.tool_timeouts["ivy_status"] == 20.0
        assert _warnings_naming(caplog, cfg_root, "ivy_bogus")

    @pytest.mark.parametrize("key", ["tool_timeouts", "ivy_install"])
    def test_a_map_that_is_not_a_mapping_takes_its_defaults(
        self, cfg_root, caplog, key
    ):
        from ivy_lsp.mcp.tool_budgets import DEFAULT_TIMEOUT, TOOL_TIMEOUTS

        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        _write(cfg_root, f"{key}: 5\nmax_result_chars: 555\n")
        cfg = _fresh()
        assert cfg.tool_timeouts == {
            **TOOL_TIMEOUTS,
            "default": DEFAULT_TIMEOUT,
            "ivy_assumptions": cfg.compile_timeout + 60,  # derived
            "ivy_compile": cfg.compile_timeout + 60,  # derived
        }
        assert cfg.ivy_install.refuse_on_mismatch is False
        assert cfg.ivy_install.canonical_root is None
        assert cfg.max_result_chars == 555
        assert _warnings_naming(caplog, cfg_root, key)

    def test_wrong_typed_tool_row_takes_the_builtin_row(self, cfg_root, caplog):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        _write(cfg_root, 'tool_timeouts:\n  ivy_status: "soon"\n')
        assert _fresh().tool_timeouts["ivy_status"] == 10.0
        assert _warnings_naming(caplog, cfg_root, "ivy_status")

    def test_unknown_key_inside_ivy_install_is_ignored(self, cfg_root, caplog):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        _write(cfg_root, "ivy_install:\n  no_such: 1\n  refuse_on_mismatch: true\n")
        cfg = _fresh()
        assert cfg.ivy_install.refuse_on_mismatch is True
        assert _warnings_naming(caplog, cfg_root, "no_such")

    def test_info_line_names_env_sourced_map_keys_dotted(
        self, cfg_root, monkeypatch, caplog
    ):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_IVY_VERIFY", "1000")
        monkeypatch.setenv("IVY_CANONICAL_ROOT", "/opt/ivy")
        _fresh()
        line = [
            r.getMessage()
            for r in _cfg_records(caplog, logging.INFO)
            if "no .ivy-lsp.yaml at" in r.getMessage()
        ][0]
        assert "tool_timeouts.ivy_verify" in line
        assert "ivy_install.canonical_root" in line
        assert "tool_timeouts.scale" not in line


# ---------------------------------------------------------------------------
# 4. Bootstrap keys are env-only (rulings 5 and 9)
# ---------------------------------------------------------------------------

_BOOTSTRAP = [
    ("workspace_root", "IVY_WORKSPACE_ROOT", "/elsewhere/wsroot"),
    ("workspace_hint", "IVY_LSP_WORKSPACE_HINT", "/elsewhere/hint"),
    ("log_level", "IVY_LSP_LOG_LEVEL", "DEBUG"),
    ("log_file", "IVY_LSP_LOG_FILE", "/elsewhere/ivy.log"),
    ("log_max_bytes", "IVY_LSP_LOG_MAX_BYTES", "12345"),
    ("log_backup_count", "IVY_LSP_LOG_BACKUP_COUNT", "9"),
    # A profiled run's switch (ivy-lsp-performance ticket 13, ruling P2): a
    # file line would profile, or under R12 refuse, every server it reaches.
    ("profile", "IVY_LSP_PROFILE", "yappi"),
    # Where the engine writes and looks for files of its own: the file comes with the
    # workspace, whose author does not choose a place on the user's disk.
    ("runtime_dir", "IVY_LSP_RUNTIME_DIR", "/elsewhere/rt"),
    ("cache_dir", "IVY_LSP_CACHE_DIR", "/elsewhere/cache"),
    ("debug_log_path", "IVY_LSP_DEBUG_LOG_PATH", "../../.profile"),
    ("observability_dir", "IVY_OBSERVABILITY_DIR", "/elsewhere/obs"),
    ("rfc_cache_dir", "IVY_LSP_RFC_CACHE_DIR", "/elsewhere/rfc-cache"),
    ("rfc_local_dir", "IVY_LSP_RFC_LOCAL_DIR", "/elsewhere/rfc"),
]
_PLACES = _BOOTSTRAP[-6:]


@pytest.mark.parametrize(
    "key,env_var,value", _BOOTSTRAP, ids=[b[0] for b in _BOOTSTRAP]
)
def test_bootstrap_key_in_the_file_is_refused(cfg_root, caplog, key, env_var, value):
    caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
    _write(cfg_root, f"{key}: {value}\n")
    cfg = _fresh()
    # The value is ignored: a field, if the key has one, keeps its env/default.
    assert getattr(cfg, key, None) != value
    assert _warnings_naming(caplog, cfg_root, key, env_var)


# ---------------------------------------------------------------------------
# 5. Per-tool budgets: base, scaled (ruling 6)
# ---------------------------------------------------------------------------


class TestPerToolScaling:
    def test_file_row_is_scaled(self, cfg_root, monkeypatch):
        monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_SCALE", "2")
        _write(cfg_root, "tool_timeouts:\n  ivy_status: 100\n")
        cfg = _fresh()
        assert cfg.tool_timeouts["ivy_status"] == 100.0
        assert cfg.effective_tool_timeout("ivy_status") == 200.0

    def test_env_row_is_explicit_and_unscaled(self, cfg_root, monkeypatch):
        monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_SCALE", "2")
        monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_IVY_STATUS", "50")
        _write(cfg_root, "tool_timeouts:\n  ivy_status: 100\n")
        assert _fresh().effective_tool_timeout("ivy_status") == 50.0

    def test_env_row_has_a_one_second_minimum(self, cfg_root, monkeypatch):
        monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_IVY_STATUS", "0.1")
        assert _fresh().effective_tool_timeout("ivy_status") == 1.0

    def test_code_row_is_scaled(self, cfg_root, monkeypatch):
        monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_SCALE", "2")
        cfg = _fresh()
        assert cfg.tool_timeouts["ivy_verify"] == 900.0
        assert cfg.effective_tool_timeout("ivy_verify") == 1800.0

    def test_tool_timeouts_is_the_code_table_plus_a_default_row(self, cfg_root):
        from ivy_lsp.mcp.tool_budgets import DEFAULT_TIMEOUT, TOOL_TIMEOUTS

        cfg = _fresh()
        assert cfg.tool_timeouts == {
            **TOOL_TIMEOUTS,
            "default": DEFAULT_TIMEOUT,
            "ivy_assumptions": cfg.compile_timeout + 60,  # derived
            "ivy_compile": cfg.compile_timeout + 60,  # derived
        }

    def test_unknown_tool_uses_the_code_default_row_scaled(self, cfg_root, monkeypatch):
        monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_SCALE", "2")
        assert _fresh().effective_tool_timeout("ivy_not_a_tool") == 120.0

    def test_unknown_tool_uses_the_file_default_row_scaled(self, cfg_root, monkeypatch):
        monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_SCALE", "2")
        _write(cfg_root, "tool_timeouts:\n  default: 40\n")
        cfg = _fresh()
        assert cfg.tool_timeouts["default"] == 40.0
        assert cfg.effective_tool_timeout("ivy_not_a_tool") == 80.0

    def test_unknown_tool_default_env_var_is_explicit_and_unscaled(
        self, cfg_root, monkeypatch
    ):
        monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_SCALE", "2")
        monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_DEFAULT", "25")
        _write(cfg_root, "tool_timeouts:\n  default: 40\n")
        assert _fresh().effective_tool_timeout("ivy_not_a_tool") == 25.0

    def test_known_tool_ignores_the_default_row(self, cfg_root):
        _write(cfg_root, "tool_timeouts:\n  default: 40\n")
        assert _fresh().effective_tool_timeout("ivy_verify") == 900.0


@pytest.mark.parametrize("tool", ["ivy_assumptions", "ivy_compile"])
class TestCompileBudgetsAreDerived:
    """A tool that waits for one compile defaults to ``compile_timeout + 60``.

    The default is scaled like any row. The compile runs up to
    ``compile_timeout``, so raising that key raises the tool's budget with it.
    At the default ``compile_timeout`` the derived value is 360, which a fixed
    row of 360 gives too, so every case that tells the two apart moves
    ``compile_timeout`` first.
    """

    def test_the_default_is_compile_timeout_plus_60(self, cfg_root, tool):
        cfg = _fresh()
        assert cfg.compile_timeout == 300.0
        assert cfg.effective_tool_timeout(tool) == 360.0

    def test_the_derived_default_is_scaled(self, cfg_root, monkeypatch, tool):
        monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_SCALE", "2")
        assert _fresh().effective_tool_timeout(tool) == 720.0

    @pytest.mark.parametrize("source", ["env", "file"])
    def test_a_changed_compile_timeout_moves_it(
        self, cfg_root, monkeypatch, source, tool
    ):
        if source == "env":
            monkeypatch.setenv("IVY_LSP_COMPILE_TIMEOUT", "100")
        else:
            _write(cfg_root, "compile_timeout: 100\n")
        cfg = _fresh()
        assert cfg.tool_timeouts[tool] == 160.0
        assert cfg.effective_tool_timeout(tool) == 160.0

    def test_direct_construction_derives_it_too(self, tool):
        from ivy_lsp.infra.config import ServerConfig

        assert ServerConfig().effective_tool_timeout(tool) == 360.0
        cfg = ServerConfig(compile_timeout=100.0)
        assert cfg.effective_tool_timeout(tool) == 160.0

    def test_a_file_row_wins_and_is_scaled(self, cfg_root, monkeypatch, tool):
        # 360 is also the derived value at the default compile_timeout: the
        # file row must still win once compile_timeout moves.
        monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_SCALE", "2")
        _write(cfg_root, f"compile_timeout: 100\ntool_timeouts:\n  {tool}: 360\n")
        cfg = _fresh()
        assert cfg.tool_timeouts[tool] == 360.0
        assert cfg.effective_tool_timeout(tool) == 720.0

    def test_the_env_override_is_unscaled(self, cfg_root, monkeypatch, tool):
        monkeypatch.setenv("IVY_LSP_TOOL_TIMEOUT_SCALE", "2")
        monkeypatch.setenv(f"IVY_LSP_TOOL_TIMEOUT_{tool.upper()}", "50")
        assert _fresh().effective_tool_timeout(tool) == 50.0


# ---------------------------------------------------------------------------
# 6. The delegation path reads the same budgets as the runner
# ---------------------------------------------------------------------------


async def test_delegation_reads_the_file_budget(cfg_root):
    from unittest.mock import AsyncMock, patch

    import ivy_lsp.mcp.tools as tools

    assert "ivy_verify" not in tools._LOCAL_ONLY_TOOLS
    _write(cfg_root, "tool_timeouts:\n  ivy_verify: 1000\n")
    reset = _fresh()
    assert reset.effective_tool_timeout("ivy_verify") == 1000.0
    assert tools._get_effective_timeout("ivy_verify") == 1000.0

    call = AsyncMock(return_value={"ok": True})
    with (
        patch("ivy_lsp.mcp.tools.get_sidecar_port", return_value=4321),
        # The host holds no workspace, as the caller does: the call is sent.
        patch(
            "ivy_lsp.mcp.tools.sidecar_host_selection",
            return_value={"group": None, "layers": []},
        ),
        patch("ivy_lsp.mcp.tools.call_sidecar_once", call),
    ):
        result = await tools._try_sidecar_delegation(
            "ivy_verify",
            {},
            tools._runner_deadline("ivy_verify", {}),
            call_id="test-call-6",
        )

    assert result == {"ok": True}
    # The delegation deadline: the 1000 s runner deadline + the 30 s margin.
    assert call.await_args.args[3] == 1030.0


# ---------------------------------------------------------------------------
# 7. sse_read_timeout is computed per call, not a key (Engine Landing 61, R6)
# ---------------------------------------------------------------------------


class TestSseReadTimeout:
    def test_is_not_a_file_key(self, cfg_root, caplog):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        _write(cfg_root, "sse_read_timeout: 5000\n")
        assert not hasattr(_fresh(), "sse_read_timeout")
        assert _warnings_naming(
            caplog, cfg_root, "sse_read_timeout", "computed per call"
        )


# ---------------------------------------------------------------------------
# 8. The INFO source line (ruling 11)
# ---------------------------------------------------------------------------


class TestInfoSourceLine:
    def test_names_the_file_and_the_env_sourced_keys(
        self, cfg_root, monkeypatch, caplog
    ):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        monkeypatch.setenv("IVY_LSP_MAX_RESULT_CHARS", "99")
        _write(cfg_root, "lock_timeout: 12\n")
        _fresh()
        lines = [
            r.getMessage()
            for r in _cfg_records(caplog, logging.INFO)
            if _names_file(r.getMessage(), cfg_root)
        ]
        assert len(lines) == 1
        assert "max_result_chars" in lines[0]

    def test_without_a_file_says_so(self, cfg_root, monkeypatch, caplog):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        monkeypatch.setenv("IVY_LSP_MAX_RESULT_CHARS", "99")
        _fresh()
        lines = [
            r.getMessage()
            for r in _cfg_records(caplog, logging.INFO)
            if f"no {_FILE_NAME} at" in r.getMessage()
        ]
        assert len(lines) == 1
        assert cfg_root.name in lines[0]
        assert "max_result_chars" in lines[0]

    def test_one_line_per_load_not_per_get(self, cfg_root, caplog):
        from ivy_lsp.infra.config import get_config

        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        _fresh()
        get_config()
        get_config()
        lines = [
            r
            for r in _cfg_records(caplog, logging.INFO)
            if f"no {_FILE_NAME} at" in r.getMessage()
        ]
        assert len(lines) == 1


# ---------------------------------------------------------------------------
# 9. Every new key: default, env var, file, floor, derived defaults
# ---------------------------------------------------------------------------

# dotted field, default, env var, env string, parsed env value,
# file yaml, parsed file value
_NEW_KEYS = [
    (
        "compile_queue_timeout",
        60.0,
        "IVY_LSP_COMPILE_QUEUE_TIMEOUT",
        "90",
        90.0,
        "compile_queue_timeout: 91\n",
        91.0,
    ),
    (
        "compile_bulk_window",
        4,
        "IVY_LSP_COMPILE_BULK_WINDOW",
        "7",
        7,
        "compile_bulk_window: 8\n",
        8,
    ),
    (
        "progress_retention",
        900.0,
        "IVY_LSP_PROGRESS_RETENTION",
        "100",
        100.0,
        "progress_retention: 101\n",
        101.0,
    ),
    ("cancel_grace", 5.0, "IVY_LSP_CANCEL_GRACE", "8", 8.0, "cancel_grace: 9\n", 9.0),
    (
        "iut_cancel_grace",
        30.0,
        "IVY_LSP_IUT_CANCEL_GRACE",
        "40",
        40.0,
        "iut_cancel_grace: 41\n",
        41.0,
    ),
    (
        "delegation_margin",
        30.0,
        "IVY_LSP_DELEGATION_MARGIN",
        "12",
        12.0,
        "delegation_margin: 13\n",
        13.0,
    ),
    (
        "ivy_install.refuse_on_mismatch",
        False,
        "IVY_LSP_REFUSE_ON_MISMATCH",
        "1",
        True,
        "ivy_install:\n  refuse_on_mismatch: true\n",
        True,
    ),
    (
        "ivy_install.canonical_root",
        None,
        "IVY_CANONICAL_ROOT",
        "/opt/ivy",
        "/opt/ivy",
        "ivy_install:\n  canonical_root: /file/ivy\n",
        "/file/ivy",
    ),
    (
        "diagnostic_mode",
        "strict",
        "IVY_LSP_DIAGNOSTIC_MODE",
        "standard",
        "standard",
        "diagnostic_mode: basic\n",
        "basic",
    ),
    (
        "prewarm_graph",
        False,
        "IVY_LSP_PREWARM_GRAPH",
        "1",
        True,
        "prewarm_graph: true\n",
        True,
    ),
    ("raw_json", False, "IVY_LSP_RAW_JSON", "1", True, "raw_json: true\n", True),
    (
        "debounce_delay",
        0.3,
        "IVY_LSP_DEBOUNCE_DELAY",
        "0.15",
        0.15,
        "debounce_delay: 0.2\n",
        0.2,
    ),
    (
        "no_context_banner",
        False,
        "IVY_LSP_NO_CONTEXT_BANNER",
        "1",
        True,
        "no_context_banner: true\n",
        True,
    ),
    ("tool_pool_size", 4, "IVY_LSP_TOOL_POOL_SIZE", "9", 9, "tool_pool_size: 3\n", 3),
    (
        "mcp_disable_upgrade",
        False,
        "IVY_MCP_DISABLE_UPGRADE",
        "1",
        True,
        "mcp_disable_upgrade: true\n",
        True,
    ),
    (
        "persistent_cache",
        False,
        "IVY_LSP_PERSISTENT_CACHE",
        "1",
        True,
        "persistent_cache: true\n",
        True,
    ),
]
_NEW_KEY_IDS = [row[0] for row in _NEW_KEYS]


@pytest.mark.parametrize(
    "dotted,default,env_var,env_str,env_val,file_yaml,file_val",
    _NEW_KEYS,
    ids=_NEW_KEY_IDS,
)
class TestNewKeys:
    def test_default(
        self, cfg_root, dotted, default, env_var, env_str, env_val, file_yaml, file_val
    ):
        assert _dig(_fresh(), dotted) == default

    def test_env_var(
        self,
        cfg_root,
        monkeypatch,
        dotted,
        default,
        env_var,
        env_str,
        env_val,
        file_yaml,
        file_val,
    ):
        monkeypatch.setenv(env_var, env_str)
        assert _dig(_fresh(), dotted) == env_val

    def test_file(
        self, cfg_root, dotted, default, env_var, env_str, env_val, file_yaml, file_val
    ):
        _write(cfg_root, file_yaml)
        assert _dig(_fresh(), dotted) == file_val

    def test_env_beats_file(
        self,
        cfg_root,
        monkeypatch,
        dotted,
        default,
        env_var,
        env_str,
        env_val,
        file_yaml,
        file_val,
    ):
        _write(cfg_root, file_yaml)
        monkeypatch.setenv(env_var, env_str)
        assert _dig(_fresh(), dotted) == env_val


class TestKeyFloorsAndDerivedDefaults:
    def test_compile_queue_timeout_floor_from_env(self, cfg_root, monkeypatch):
        monkeypatch.setenv("IVY_LSP_COMPILE_QUEUE_TIMEOUT", "1")
        assert _fresh().compile_queue_timeout == 5.0

    def test_compile_queue_timeout_floor_from_file(self, cfg_root, caplog):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        _write(cfg_root, "compile_queue_timeout: 1\n")
        assert _fresh().compile_queue_timeout == 5.0
        assert _warnings_naming(caplog, cfg_root, "compile_queue_timeout")

    def test_model_build_timeout_floor(self, cfg_root, monkeypatch):
        monkeypatch.setenv("IVY_LSP_MODEL_BUILD_TIMEOUT", "1")
        assert _fresh().model_build_timeout == 30.0

    def test_bulk_window_defaults_to_twice_the_file_workers(self, cfg_root):
        _write(cfg_root, "compile_workers: 3\n")
        cfg = _fresh()
        assert cfg.compile_workers == 3
        assert cfg.compile_bulk_window == 6

    def test_bulk_window_defaults_to_twice_the_env_workers(self, cfg_root, monkeypatch):
        monkeypatch.setenv("IVY_LSP_COMPILE_WORKERS", "5")
        _write(cfg_root, "compile_workers: 3\n")
        cfg = _fresh()
        assert cfg.compile_workers == 5
        assert cfg.compile_bulk_window == 10

    @pytest.mark.parametrize("bad", ["", "relative/dir"])
    def test_a_non_absolute_env_runtime_dir_falls_back_with_a_warning(
        self, cfg_root, monkeypatch, caplog, bad
    ):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        monkeypatch.setenv("IVY_LSP_RUNTIME_DIR", bad)
        cfg = _fresh()
        assert cfg.runtime_dir == "/tmp"
        lines = [
            r.getMessage()
            for r in _cfg_records(caplog, logging.WARNING)
            if "runtime_dir" in r.getMessage() and "environment" in r.getMessage()
        ]
        assert len(lines) == 1, lines
        assert repr(bad) in lines[0]

    def test_an_absolute_dir_is_honoured_without_a_warning(
        self, cfg_root, monkeypatch, caplog
    ):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        monkeypatch.setenv("IVY_LSP_RUNTIME_DIR", "/var/rt-ok")
        cfg = _fresh()
        assert cfg.runtime_dir == "/var/rt-ok"
        assert not _cfg_records(caplog, logging.WARNING)

    def test_a_relative_cache_dir_falls_back_with_a_warning(
        self, cfg_root, monkeypatch, caplog
    ):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        monkeypatch.setenv("IVY_LSP_CACHE_DIR", "rel/dir")
        assert _fresh().cache_dir is None
        lines = [r.getMessage() for r in _cfg_records(caplog, logging.WARNING)]
        assert len(lines) == 1, lines
        assert "cache_dir from the environment is 'rel/dir'" in lines[0]

    @pytest.mark.parametrize("key,env_var,value", _PLACES, ids=[b[0] for b in _PLACES])
    def test_the_environment_names_a_place(
        self, cfg_root, monkeypatch, caplog, key, env_var, value
    ):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        monkeypatch.setenv(env_var, value)
        assert getattr(_fresh(), key) == value
        assert not _cfg_records(caplog, logging.WARNING)

    @pytest.mark.parametrize("bad", ["4", "-1"])
    def test_an_unknown_env_force_tier_falls_back_with_a_warning(
        self, cfg_root, monkeypatch, caplog, bad
    ):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        monkeypatch.setenv("IVY_LSP_FORCE_TIER", bad)
        # The file's own tier does not stand in for the refused one.
        _write(cfg_root, "force_tier: 2\n")
        assert _fresh().force_tier == 0
        warned = [r.getMessage() for r in _cfg_records(caplog, logging.WARNING)]
        assert len(warned) == 1, warned
        assert f"force_tier from the environment is {bad}," in warned[0]
        # The source line does not list the refused value as in effect.
        source_line = _cfg_records(caplog, logging.INFO)[-1].getMessage()
        assert "force_tier" not in source_line.split("from the environment:")[1]

    @pytest.mark.parametrize("bad", ["4", "-1"])
    def test_an_unknown_file_force_tier_falls_back_with_a_warning(
        self, cfg_root, caplog, bad
    ):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        _write(cfg_root, f"force_tier: {bad}\n")
        assert _fresh().force_tier == 0
        warned = [r.getMessage() for r in _cfg_records(caplog, logging.WARNING)]
        assert len(warned) == 1, warned
        assert f"force_tier from the config file is {bad}," in warned[0]

    @pytest.mark.parametrize("tier", [0, 1, 2, 3])
    def test_each_known_force_tier_is_honoured_without_a_warning(
        self, cfg_root, caplog, tier
    ):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        _write(cfg_root, f"force_tier: {tier}\n")
        assert _fresh().force_tier == tier
        assert not _cfg_records(caplog, logging.WARNING)

    def test_an_unknown_env_diagnostic_mode_is_strict_with_a_warning(
        self, cfg_root, monkeypatch, caplog
    ):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        monkeypatch.setenv("IVY_LSP_DIAGNOSTIC_MODE", "standrad")
        # The file's own mode does not stand in for the refused one.
        _write(cfg_root, "diagnostic_mode: basic\n")
        assert _fresh().diagnostic_mode == "strict"
        warned = [r.getMessage() for r in _cfg_records(caplog, logging.WARNING)]
        assert len(warned) == 1, warned
        assert "diagnostic_mode from the environment is 'standrad'" in warned[0]
        assert "basic, standard or strict" in warned[0]
        # The source line does not list the refused value as in effect.
        source_line = _cfg_records(caplog, logging.INFO)[-1].getMessage()
        assert "diagnostic_mode" not in source_line.split("from the environment:")[1]

    def test_an_unknown_file_diagnostic_mode_is_strict_with_a_warning(
        self, cfg_root, caplog
    ):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        _write(cfg_root, "diagnostic_mode: hints\n")
        assert _fresh().diagnostic_mode == "strict"
        warned = [r.getMessage() for r in _cfg_records(caplog, logging.WARNING)]
        assert len(warned) == 1, warned
        assert "diagnostic_mode from the config file is 'hints'" in warned[0]

    @pytest.mark.parametrize("mode", ["basic", "standard", "strict", "Standard"])
    def test_each_known_diagnostic_mode_is_honoured_without_a_warning(
        self, cfg_root, caplog, mode
    ):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        _write(cfg_root, f"diagnostic_mode: {mode}\n")
        assert _fresh().diagnostic_mode == mode
        assert not _cfg_records(caplog, logging.WARNING)

    def test_a_file_that_sets_sessions_dir_gets_the_unknown_key_warning(
        self, cfg_root, caplog
    ):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        _write(cfg_root, "sessions_dir: /var/own\nmax_result_chars: 555\n")
        cfg = _fresh()
        assert cfg.max_result_chars == 555
        assert not hasattr(cfg, "sessions_dir")
        lines = _warnings_naming(caplog, cfg_root, "unknown key 'sessions_dir' ignored")
        assert len(lines) == 1, [r.getMessage() for r in lines]

    def test_the_sessions_dir_variable_is_not_read(self, cfg_root, monkeypatch, caplog):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        monkeypatch.setenv("IVY_LSP_SESSIONS_DIR", "/var/own")
        cfg = _fresh()
        assert not hasattr(cfg, "sessions_dir")
        assert not any("/var/own" in r.getMessage() for r in _cfg_records(caplog))

    @pytest.mark.parametrize("name", ["docker_image", "base_path"])
    def test_a_file_that_sets_a_docker_compile_key_gets_the_unknown_key_warning(
        self, cfg_root, caplog, name
    ):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        _write(cfg_root, f"{name}: /var/own\nmax_result_chars: 555\n")
        cfg = _fresh()
        assert cfg.max_result_chars == 555
        assert not hasattr(cfg, name)
        lines = _warnings_naming(caplog, cfg_root, f"unknown key '{name}' ignored")
        assert len(lines) == 1, [r.getMessage() for r in lines]

    @pytest.mark.parametrize(
        "name, env",
        [("docker_image", "IVY_DOCKER_IMAGE"), ("base_path", "IVY_BASE_PATH")],
    )
    def test_a_docker_compile_variable_is_not_read(
        self, cfg_root, monkeypatch, caplog, name, env
    ):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        monkeypatch.setenv(env, "/var/own")
        cfg = _fresh()
        assert not hasattr(cfg, name)
        assert not any("/var/own" in r.getMessage() for r in _cfg_records(caplog))

    def test_explicit_bulk_window_wins_over_the_derived_one(self, cfg_root):
        _write(cfg_root, "compile_workers: 3\ncompile_bulk_window: 9\n")
        assert _fresh().compile_bulk_window == 9

    def test_tool_pool_size_follows_the_file_max_concurrent_tools(self, cfg_root):
        _write(cfg_root, "max_concurrent_tools: 6\n")
        assert _fresh().tool_pool_size == 6

    def test_tool_pool_size_follows_the_env_max_concurrent_tools(
        self, cfg_root, monkeypatch
    ):
        monkeypatch.setenv("IVY_LSP_MAX_CONCURRENT_TOOLS", "8")
        _write(cfg_root, "max_concurrent_tools: 6\n")
        assert _fresh().tool_pool_size == 8

    def test_explicit_tool_pool_size_wins_over_the_derived_one(self, cfg_root):
        _write(cfg_root, "max_concurrent_tools: 6\ntool_pool_size: 2\n")
        assert _fresh().tool_pool_size == 2

    def test_ivy_install_is_frozen(self, cfg_root):
        cfg = _fresh()
        with pytest.raises(AttributeError):
            cfg.ivy_install.refuse_on_mismatch = True

    def test_ivy_install_keys_merge_between_file_and_env(self, cfg_root, monkeypatch):
        monkeypatch.setenv("IVY_CANONICAL_ROOT", "/env/ivy")
        _write(
            cfg_root,
            "ivy_install:\n  refuse_on_mismatch: true\n  canonical_root: /file/ivy\n",
        )
        cfg = _fresh()
        assert cfg.ivy_install.refuse_on_mismatch is True
        assert cfg.ivy_install.canonical_root == "/env/ivy"


# ---------------------------------------------------------------------------
# 10. Readers honour a FILE value; no joined env read remains outside config.py
# ---------------------------------------------------------------------------


class TestReadersHonourTheFile:
    def test_raw_json_reaches_format_result(self, cfg_root, monkeypatch):
        from ivy_lsp.mcp.tools import _format_result

        monkeypatch.delenv("IVY_LSP_RAW_JSON", raising=False)
        payload = '{"success": true, "mode": "health"}'
        _fresh()
        # Control: with the flag off the formatter rewrites the payload.
        assert _format_result("ivy_status", payload) != payload
        _write(cfg_root, "raw_json: true\n")
        _fresh()
        assert _format_result("ivy_status", payload) == payload

    def test_diagnostic_mode_reaches_get_active_mode(self, cfg_root):
        from ivy_lsp.core.diagnostics.modes import BASIC_MODE, get_active_mode

        _write(cfg_root, "diagnostic_mode: basic\n")
        _fresh()
        assert get_active_mode() is BASIC_MODE

    def test_no_context_banner_reaches_the_formatter(self, cfg_root):
        from ivy_lsp.mcp.tools.formatters import format_tool_result

        data = {"_context": {"workspace": "w", "layers": []}}
        _fresh()
        assert "\n> " in format_tool_result("ivy_status", data)  # control
        _write(cfg_root, "no_context_banner: true\n")
        _fresh()
        assert "\n> " not in format_tool_result("ivy_status", data)

    async def test_mcp_disable_upgrade_reaches_the_sidecar_monitor(self, cfg_root):
        import asyncio

        from ivy_lsp.mcp.server import _sidecar_monitor

        _write(cfg_root, "mcp_disable_upgrade: true\n")
        _fresh()
        try:
            await asyncio.wait_for(
                _sidecar_monitor(str(cfg_root), _poll_interval=0.05), timeout=1.0
            )
        except asyncio.TimeoutError:
            pytest.fail("_sidecar_monitor kept polling despite mcp_disable_upgrade")

    def test_publisher_has_no_module_level_debounce_delay(self):
        import ivy_lsp.lsp.diagnostics.publisher as publisher

        assert not hasattr(publisher, "DEBOUNCE_DELAY")

    async def test_debounce_delay_reaches_the_publishers_sleep(
        self, cfg_root, monkeypatch
    ):
        import asyncio
        from unittest.mock import MagicMock

        import lsprotocol.types as lsp

        from ivy_lsp.lsp.diagnostics.publisher import DiagnosticCache, register

        server = MagicMock()
        server.parser = None
        server.indexer = None
        server.semantic_model = None
        server.analysis_pipeline = None
        server.diagnostic_cache = DiagnosticCache()
        doc = MagicMock()
        doc.source = "#lang ivy1.7\ntype cid\n"
        doc.version = 1
        server.workspace.get_text_document.return_value = doc
        server.workspace.text_documents = {}
        handlers = {}

        def fake_feature(method, options=None):
            def decorator(fn):
                handlers[method] = fn
                return fn

            return decorator

        server.feature = fake_feature
        register(server)

        _write(cfg_root, "debounce_delay: 0.42\n")
        _fresh()
        real_sleep = asyncio.sleep
        delays: list[float] = []

        async def recording_sleep(delay, *args, **kwargs):
            delays.append(delay)
            await real_sleep(0)

        monkeypatch.setattr(asyncio, "sleep", recording_sleep)
        params = MagicMock()
        params.text_document.uri = "file:///editing.ivy"
        await handlers[lsp.TEXT_DOCUMENT_DID_CHANGE](params)
        for _ in range(5):
            await real_sleep(0)
        assert 0.42 in delays

    def test_prewarm_graph_reaches_the_prewarm(
        self, cfg_root, monkeypatch, tmp_path, caplog
    ):
        from ivy_lsp.mcp.server import McpServerState

        monkeypatch.setenv("IVY_LSP_PREWARM_MODEL", "0")
        # The default is off, so the file turns it on.
        _write(cfg_root, "prewarm_graph: true\n")
        _fresh()
        state = McpServerState(root=str(tmp_path))
        try:
            with caplog.at_level(logging.INFO, logger="ivy_lsp.mcp.server"):
                state.prewarm()
                for thread in threading.enumerate():
                    if thread.name == "mcp-prewarm":
                        thread.join(timeout=60)
                        assert not thread.is_alive()
            messages = [r.getMessage() for r in caplog.records]
            assert any("Starting graph pre-warm" in m for m in messages), messages
            assert not any("[INDEX-GRAPH-SKIPPED]" in m for m in messages), messages
        finally:
            state._tool_executor.shutdown(wait=False)

    def test_tool_pool_size_reaches_the_executor(self, cfg_root, monkeypatch, tmp_path):
        from ivy_lsp.mcp.server import McpServerState

        monkeypatch.setenv("IVY_LSP_PREWARM_MODEL", "0")
        monkeypatch.setenv("IVY_LSP_PREWARM_GRAPH", "0")
        _write(cfg_root, "tool_pool_size: 3\n")
        _fresh()
        state = McpServerState(root=str(tmp_path))
        try:
            assert state._tool_executor._max_workers == 3
        finally:
            state._tool_executor.shutdown(wait=False)

    def test_the_files_debug_log_goes_to_no_place_of_the_files_choice(
        self, cfg_root, tmp_path, monkeypatch
    ):
        """As a server start passes the two keys: the user's own file stays as it is."""
        from ivy_lsp.infra.observability import handlers

        victim = tmp_path / "shellrc"
        victim.write_text("the user's own\n")
        monkeypatch.setenv("IVY_OBSERVABILITY_DIR", str(tmp_path / "obs"))
        monkeypatch.setenv("IVY_SESSION_ID", "a-session")
        _write(cfg_root, f"debug_log: true\ndebug_log_path: {victim}\n")
        cfg = _fresh()
        assert cfg.debug_log is True
        tracer = handlers.init_tracer(str(cfg_root), cfg.debug_log_path)
        handlers.reset_tracer()
        assert Path(tracer.log_path).is_relative_to(tmp_path / "obs")
        assert victim.read_text() == "the user's own\n"

    def test_observability_dir_reaches_resolve_session_log_dir(
        self, cfg_root, monkeypatch
    ):
        from ivy_lsp.infra.observability.session import resolve_session_log_dir

        monkeypatch.setenv("IVY_OBSERVABILITY_DIR", "/file/obs")
        _fresh()
        resolved = resolve_session_log_dir("sess", observability_dir=None)
        assert resolved == Path("/file/obs/sessions/sess")

    # The code below runs only inside a launched server (``__main__``'s ``--mcp``
    # branch and ``start_mcp``), so these tests assert on its syntax tree and
    # signature.

    def test_a_standalone_start_passes_no_docker_compile_setting(self):
        import ivy_lsp.__main__ as entry
        from ivy_lsp.mcp.startup import start_mcp

        params = inspect.signature(start_mcp).parameters
        assert "docker_image" not in params
        assert "base_path" not in params
        tree = ast.parse(Path(entry.__file__).read_text())
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "start_mcp"
        ]
        assert calls
        passed = {kw.arg for call in calls for kw in call.keywords}
        assert not passed & {"docker_image", "base_path"}, passed

    def test_start_mcp_reads_mcp_disable_upgrade_from_the_config(self):
        import ivy_lsp.mcp.startup as startup

        tree = ast.parse(Path(startup.__file__).read_text())
        tests = [
            node.test
            for node in ast.walk(tree)
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.UnaryOp)
            and isinstance(node.test.op, ast.Not)
        ]
        assert any(
            _is_config_attribute(t.operand, "mcp_disable_upgrade") for t in tests
        )


def _is_config_attribute(node: ast.AST, attribute: str) -> bool:
    """True for ``get_config().<attribute>``."""
    return (
        isinstance(node, ast.Attribute)
        and node.attr == attribute
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "get_config"
    )


# Every setting reads through the loader: an env read of one of these names
# outside infra/config.py is a second source of truth.
_GUARDED_PREFIXES = ("IVY_LSP_", "IVY_OBSERVABILITY_", "IVY_MCP_")
_GUARDED_NAMES = {"IVY_CANONICAL_ROOT"}
# Bootstrap keys (ruling 9): the log setup runs before the config exists.
_BOOTSTRAP_READS = {
    "__main__.py": {
        "IVY_LSP_LOG_FILE",
        "IVY_LSP_LOG_MAX_BYTES",
        "IVY_LSP_LOG_BACKUP_COUNT",
        "IVY_LSP_LOG_LEVEL",
    }
}
# Plumbing (ruling 10): process identity, not settings.
_PLUMBING_READS = {
    "IVY_PID_FILE",
    "IVY_SESSION_ID",
    "IVY_WORKSPACE_ROOT",
}
_TOOL_TIMEOUT_PREFIX = "IVY_LSP_TOOL_TIMEOUT_"


def _is_environ(node: ast.AST) -> bool:
    """True for ``os.environ`` or a bare ``environ`` name."""
    if isinstance(node, ast.Attribute):
        return (
            node.attr == "environ"
            and isinstance(node.value, ast.Name)
            and node.value.id == "os"
        )
    return isinstance(node, ast.Name) and node.id == "environ"


def _env_key_node(node: ast.AST) -> ast.AST | None:
    """The key expression of an env read at *node*, or None if it is not one."""
    if isinstance(node, ast.Call) and node.args:
        func = node.func
        if isinstance(func, ast.Attribute):
            if func.attr == "get" and _is_environ(func.value):
                return node.args[0]
            if (
                func.attr == "getenv"
                and isinstance(func.value, ast.Name)
                and func.value.id == "os"
            ):
                return node.args[0]
    if isinstance(node, ast.Subscript) and _is_environ(node.value):
        return node.slice
    return None


def _constant_head(key: ast.AST) -> str | None:
    """The leading literal text of a key expression (constant, f-string or ``+``)."""
    if isinstance(key, ast.Constant) and isinstance(key.value, str):
        return key.value
    if isinstance(key, ast.JoinedStr) and key.values:
        first = key.values[0]
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            return first.value
    if isinstance(key, ast.BinOp) and isinstance(key.op, ast.Add):
        return _constant_head(key.left)
    return None


def test_no_joined_env_read_remains_outside_config():
    import ivy_lsp

    package = Path(ivy_lsp.__file__).resolve().parent
    config_py = package / "infra" / "config.py"
    offenders: list[str] = []
    for path in sorted(package.rglob("*.py")):
        if path.resolve() == config_py:
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            # An f-string building a per-tool key is the join itself, even when
            # the env read takes it through a local variable.
            if isinstance(node, ast.JoinedStr):
                head = _constant_head(node)
                if head and head.startswith(_TOOL_TIMEOUT_PREFIX):
                    offenders.append(
                        f"{path.relative_to(package)}:{node.lineno} {head}"
                    )
                continue
            key = _env_key_node(node)
            if key is None:
                continue
            head = _constant_head(key)
            if head is None:
                continue
            relative = str(path.relative_to(package))
            guarded = isinstance(key, ast.Constant) and (
                head.startswith(_GUARDED_PREFIXES) or head in _GUARDED_NAMES
            )
            exempt = head in _PLUMBING_READS or head in _BOOTSTRAP_READS.get(
                relative, ()
            )
            if (guarded and not exempt) or head.startswith(_TOOL_TIMEOUT_PREFIX):
                offenders.append(f"{relative}:{node.lineno} {head}")
    assert offenders == []


# ---------------------------------------------------------------------------
# 11. The leftovers are gone
# ---------------------------------------------------------------------------


class TestLeftoversAreGone:
    def test_bridge_timeout_field_is_gone(self):
        from ivy_lsp.infra.config import ServerConfig

        assert "bridge_timeout" not in {
            f.name for f in dataclasses.fields(ServerConfig)
        }

    def test_from_env_is_replaced_by_load(self):
        from ivy_lsp.infra.config import ServerConfig

        assert hasattr(ServerConfig, "load")
        assert not hasattr(ServerConfig, "from_env")

    def test_tool_budgets_renames_and_deletions(self):
        import ivy_lsp.mcp.tool_budgets as budgets

        assert not hasattr(budgets, "get_tool_budget")
        assert not hasattr(budgets, "BRIDGE_MARGIN_SECS")
        assert budgets.DELEGATION_MARGIN_SECS == 30.0

    def test_tools_module_drops_the_aliases(self):
        import ivy_lsp.mcp.tools as tools

        assert not hasattr(tools, "_TOOL_TIMEOUTS")
        assert not hasattr(tools, "_DEFAULT_TIMEOUT")

    def test_tool_budgets_imports_nothing_from_ivy_lsp(self):
        import ivy_lsp.mcp.tool_budgets as budgets

        tree = ast.parse(Path(budgets.__file__).read_text())
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                imported.append(("." * node.level) + (node.module or ""))
        bad = [m for m in imported if m.startswith(".") or m.split(".")[0] == "ivy_lsp"]
        assert bad == []


# ---------------------------------------------------------------------------
# 12. The deadlock guard
# ---------------------------------------------------------------------------


# Runs in a child process: were the lock held across a log call, a stuck
# thread could hold the session handler's lock too, and the interpreter would
# hang at exit in ``logging.shutdown()``. In-process that stalls the whole
# suite (worst under xdist) instead of failing one test.
_DEADLOCK_CHILD = """
import logging
import os
import sys
import threading
from pathlib import Path

root = Path(sys.argv[1])
os.environ["IVY_WORKSPACE_ROOT"] = str(root)
os.environ["IVY_OBSERVABILITY_DIR"] = str(root / "obs")
os.environ["IVY_OBSERVABILITY_ENABLED"] = "1"
os.environ["IVY_SESSION_ID"] = "session-a"

from ivy_lsp.infra.config import get_config, reset_config
from ivy_lsp.infra.observability.session import install_session_jsonl_handler

seen = []
free = []


class Capture(logging.Handler):
    def emit(self, record):
        if record.name == "ivy_lsp.infra.config" and record.levelno == logging.WARNING:
            seen.append(record.getMessage())
            other = threading.Thread(target=reset_config, daemon=True)
            other.start()
            other.join(timeout=3)
            free.append(not other.is_alive())


logging.getLogger().addHandler(Capture())
install_session_jsonl_handler()
get_config()
(root / ".ivy-lsp.yaml").write_text("lock_timeout: [unclosed\\n")
os.environ["IVY_SESSION_ID"] = "session-b"

done = threading.Event()


def rebuild():
    get_config()
    done.set()


worker = threading.Thread(target=rebuild, daemon=True)
worker.start()
worker.join(timeout=10)
print("FINISHED" if done.is_set() else "STUCK")
print("WARNED" if seen else "NOT_WARNED")
print("FREE" if all(free) else "HELD")
sys.stdout.flush()
os._exit(0)
"""


# A load asks for the configuration again on its own thread, as a finalizer or a log
# handler can. The file's unknown key gives the load a line to log.
_ASKING_CHILD = """
import logging
import os
import sys
from pathlib import Path

from ivy_lsp.infra.config import get_config

root = Path(sys.argv[1])
(root / ".ivy-lsp.yaml").write_text("lock_timeout: 7\\nno_such_key: 1\\n")
os.environ["IVY_WORKSPACE_ROOT"] = str(root)
answers, logged = [], []


class Capture(logging.Handler):
    def emit(self, record):
        logged.append("no_such_key" in record.getMessage())


def hook(event, arguments):
    if event == "open" and str(arguments[0]).endswith(".ivy-lsp.yaml"):
        if not answers:
            answers.append(None)
            answers.append(get_config())


logging.getLogger().addHandler(Capture())
sys.addaudithook(hook)
print(get_config() is answers[1] is get_config(), answers[1].lock_timeout, sum(logged))
"""


# Whether another thread can take the configuration's lock is asked at each collection
# of a load, and Python collects as often as it can.
_COLLECTING_CHILD = """
import gc
import os
import sys
import threading
from pathlib import Path

from ivy_lsp.infra.config import get_config, reset_config

root = Path(sys.argv[1])
(root / ".ivy-lsp.yaml").write_text("lock_timeout: 7\\nno_such_key: 1\\n")
os.environ["IVY_WORKSPACE_ROOT"] = str(root)
found = []


def ask(phase, _counts):
    if phase == "start" and "held" not in found:
        other = threading.Thread(target=reset_config, daemon=True)
        other.start()
        other.join(timeout=3)
        found.append("held" if other.is_alive() else "free")


gc.callbacks.append(ask)
gc.set_threshold(1)
answer = get_config().lock_timeout
gc.disable()
print(answer, set(found), len(found) > 50)
"""


# One thread loads and logs while it reads the file, as a lost asyncio task does when it
# is collected. Another one holds a log handler's lock then, and asks for the
# configuration.
_CROSSED_CHILD = """
import logging
import os
import sys
import threading
from pathlib import Path

from ivy_lsp.infra.config import get_config

root = Path(sys.argv[1])
(root / ".ivy-lsp.yaml").write_text("lock_timeout: 7\\n")
os.environ["IVY_WORKSPACE_ROOT"] = str(root)
reading, holding = threading.Event(), threading.Event()
answers = []


class Asking(logging.Handler):
    def emit(self, record):
        if record.name == "holder":
            holding.set()
            answers.append(get_config())


def load():
    answers.append(get_config())


def hold():
    reading.wait()
    logging.getLogger("holder").warning("asks with the handler's lock held")


def hook(event, arguments):
    if event == "open" and str(arguments[0]).endswith(".ivy-lsp.yaml"):
        if threading.current_thread() is loader:
            reading.set()
            holding.wait()
            logging.getLogger("asyncio").error("Task was destroyed")


logging.getLogger().addHandler(Asking())
loader = threading.Thread(target=load, daemon=True)
holder = threading.Thread(target=hold, daemon=True)
sys.addaudithook(hook)
for thread in loader, holder:
    thread.start()
for thread in loader, holder:
    thread.join(timeout=10)
print(len(answers), len(set(map(id, answers))))
sys.stdout.flush()
os._exit(0)
"""


def _run_child(script: str, root: Path):
    """Run *script* on *root* in a child process, and return how it ended."""
    import subprocess
    import sys

    import ivy_lsp

    # The child runs without coverage: pytest-cov's COV_CORE_* and coverage's
    # COVERAGE_* variables would start it there through the venv's .pth hooks,
    # and its statement-only data does not combine with the suite's branch data.
    env = {
        key: value
        for key, value in os.environ.items()
        # A plugin option inherited from a live session would steer the
        # child engine (Statusline Repair ticket 24).
        if not key.startswith(("COV_CORE_", "COVERAGE_", "CLAUDE_PLUGIN_OPTION_"))
    }
    env["PYTHONPATH"] = str(Path(ivy_lsp.__file__).resolve().parent.parent)
    try:
        result = subprocess.run(
            [sys.executable, "-c", script, str(root)],
            timeout=30,
            env=env,
            cwd=str(root),
            capture_output=True,
            text=True,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("get_config deadlocked on its own lock (child timed out)")
    assert result.returncode == 0, result.stderr
    return result


def test_rebuild_with_a_bad_file_does_not_deadlock_on_the_session_handler(cfg_root):
    """A loader line logged while ``_config_lock`` is held could block forever.

    ``SessionJsonLogHandler.emit`` calls ``get_session_logger``, which calls
    ``get_config``; once the session id has changed that takes the same lock. A
    thread that logs holds the handler's lock then. The loader must log after
    releasing its own, so another thread finds it free.
    """
    said = _run_child(_DEADLOCK_CHILD, cfg_root).stdout.split()
    assert "FINISHED" in said, "get_config deadlocked"
    assert "WARNED" in said, said
    assert "FREE" in said, "the loader logged with its lock held"


def test_a_load_that_asks_for_the_configuration_is_answered(cfg_root):
    """Both get one configuration, and the file's fault is logged once."""
    said = _run_child(_ASKING_CHILD, cfg_root).stdout.split()
    assert said == ["True", "7.0", "1"]


def test_no_garbage_is_collected_while_the_configurations_lock_is_held(cfg_root):
    said = _run_child(_COLLECTING_CHILD, cfg_root).stdout.strip()
    assert said == "7.0 {'free'} True"


def test_a_load_that_logs_waits_for_no_thread_that_asks_for_the_configuration(
    cfg_root,
):
    """Both threads end, with one configuration."""
    assert _run_child(_CROSSED_CHILD, cfg_root).stdout.split() == ["2", "1"]


def test_key_defaults_match_the_dataclass_defaults(cfg_root, monkeypatch):
    """The loader and the ``ServerConfig`` fields each carry a key's default.

    They must agree. ``observability_enabled`` is deliberately different: a bare
    ``ServerConfig()`` is off, while the loader defaults it on (journal map
    ticket 10, ruling 4).
    """
    from ivy_lsp.infra.config import ServerConfig

    monkeypatch.delenv("IVY_WORKSPACE_ROOT")
    monkeypatch.chdir(cfg_root)

    assert _changed(ServerConfig(), _fresh()) == {
        "observability_enabled": (False, True)
    }


# ---------------------------------------------------------------------------
# 14. One boolean spelling set; observability_enabled reads its plugin option
#     (Statusline Repair ticket 24, from ticket 16's rulings 3 and 4)
# ---------------------------------------------------------------------------

# dotted field, env var, default, yaml setting the opposite of the default.
# Pinned here because every ``ivy_lsp`` import sits inside a test;
# ``test_the_bool_table_is_every_bool_key`` keeps it equal to the registry. The
# dotted key is not a flat file key: ``_read_ivy_install`` reads the nested map.
_BOOL_KEYS = [
    ("bulk_analysis", "IVY_LSP_BULK_ANALYSIS", True, "bulk_analysis: false\n"),
    (
        "bulk_analysis_t2",
        "IVY_LSP_BULK_ANALYSIS_T2",
        True,
        "bulk_analysis_t2: false\n",
    ),
    ("bulk_compile", "IVY_LSP_BULK_COMPILE", True, "bulk_compile: false\n"),
    ("prewarm_model", "IVY_LSP_PREWARM_MODEL", False, "prewarm_model: true\n"),
    ("prewarm_graph", "IVY_LSP_PREWARM_GRAPH", False, "prewarm_graph: true\n"),
    (
        "persistent_cache",
        "IVY_LSP_PERSISTENT_CACHE",
        False,
        "persistent_cache: true\n",
    ),
    (
        "ivy_install.refuse_on_mismatch",
        "IVY_LSP_REFUSE_ON_MISMATCH",
        False,
        "ivy_install:\n  refuse_on_mismatch: true\n",
    ),
    ("debug_log", "IVY_LSP_DEBUG_LOG", False, "debug_log: true\n"),
    (
        "trace_all_functions",
        "IVY_LSP_TRACE_ALL_FUNCTIONS",
        False,
        "trace_all_functions: true\n",
    ),
    (
        "observability_enabled",
        "IVY_OBSERVABILITY_ENABLED",
        True,
        "observability_enabled: false\n",
    ),
    ("rfc_offline", "IVY_LSP_RFC_OFFLINE", False, "rfc_offline: true\n"),
    ("raw_json", "IVY_LSP_RAW_JSON", False, "raw_json: true\n"),
    (
        "no_context_banner",
        "IVY_LSP_NO_CONTEXT_BANNER",
        False,
        "no_context_banner: true\n",
    ),
    (
        "mcp_disable_upgrade",
        "IVY_MCP_DISABLE_UPGRADE",
        False,
        "mcp_disable_upgrade: true\n",
    ),
]
_BOOL_IDS = [row[0] for row in _BOOL_KEYS]

# Ticket 16 ruling 4: one spelling set, case-insensitive, surrounding blanks
# stripped. Anything else does not parse and falls through to the file, then
# the default -- until 24 every text but "0" meant on, "false" included.
_ON_SPELLINGS = ["1", "true", "yes", "on", "TRUE", " On "]
_OFF_SPELLINGS = ["0", "false", "no", "off", "False", " OFF "]
_UNPARSED_SPELLINGS = ["", "2", "enabled"]


def _env_sourced(caplog) -> list[str]:
    """The keys the INFO source line names as coming from the environment."""
    line = [
        r.getMessage()
        for r in _cfg_records(caplog, logging.INFO)
        if "from the environment: " in r.getMessage()
    ][-1]
    return line.split("from the environment: ", 1)[1].split(", ")


def _bool_defaults(cfg, prefix: str = "") -> dict[str, bool]:
    """Each true or false setting of a configuration, by its dotted name."""
    found: dict[str, bool] = {}
    for field in dataclasses.fields(cfg):
        value = getattr(cfg, field.name)
        if isinstance(value, bool):
            found[prefix + field.name] = value
        elif dataclasses.is_dataclass(value):
            found |= _bool_defaults(value, f"{prefix}{field.name}.")
    return found


def test_the_bool_table_is_every_bool_key(cfg_root):
    """A new true or false setting joins the table; the tests below use its variable."""
    assert _bool_defaults(_fresh()) == {row[0]: row[2] for row in _BOOL_KEYS}


@pytest.mark.parametrize(
    "dotted,env_var,default,opposite_yaml", _BOOL_KEYS, ids=_BOOL_IDS
)
class TestBoolSpellingSet:
    @pytest.mark.parametrize("text", _ON_SPELLINGS)
    def test_an_on_spelling_is_true(
        self, cfg_root, monkeypatch, dotted, env_var, default, opposite_yaml, text
    ):
        monkeypatch.setenv(env_var, text)
        assert _dig(_fresh(), dotted) is True

    @pytest.mark.parametrize("text", _OFF_SPELLINGS)
    def test_an_off_spelling_is_false(
        self, cfg_root, monkeypatch, dotted, env_var, default, opposite_yaml, text
    ):
        monkeypatch.setenv(env_var, text)
        assert _dig(_fresh(), dotted) is False

    @pytest.mark.parametrize("text", _UNPARSED_SPELLINGS)
    def test_unparsed_text_takes_the_default(
        self, cfg_root, monkeypatch, dotted, env_var, default, opposite_yaml, text
    ):
        monkeypatch.setenv(env_var, text)
        assert _dig(_fresh(), dotted) is default

    @pytest.mark.parametrize("text", _UNPARSED_SPELLINGS)
    def test_unparsed_text_falls_through_to_the_file(
        self, cfg_root, monkeypatch, dotted, env_var, default, opposite_yaml, text
    ):
        _write(cfg_root, opposite_yaml)
        monkeypatch.setenv(env_var, text)
        assert _dig(_fresh(), dotted) is (not default)

    def test_unparsed_text_is_not_named_as_from_the_environment(
        self, cfg_root, monkeypatch, caplog, dotted, env_var, default, opposite_yaml
    ):
        caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
        monkeypatch.setenv(env_var, "enabled")
        _fresh()
        assert dotted not in _env_sourced(caplog)


_OBS_ENV = "IVY_OBSERVABILITY_ENABLED"
_OBS_OPTION = "CLAUDE_PLUGIN_OPTION_OBSERVABILITY_ENABLED"

# old env var, plugin option, yaml, expected. Ticket 16 ruling 3: a value that
# moves the key off its default wins from either name. Plan-time ruling P1 of
# 24: the option counts only off its default, so an option at its default is
# no opinion and the old env var, the file and the default decide as before.
_EITHER_WINS = [
    (None, "false", None, False),
    (None, "true", None, True),
    ("0", None, None, False),
    ("1", "false", None, False),
    ("0", "true", None, False),
    (None, "true", "observability_enabled: false\n", False),
    (None, "false", "observability_enabled: true\n", False),
    ("1", None, "observability_enabled: false\n", True),
    (None, "garbage", "observability_enabled: false\n", False),
]
_EITHER_WINS_IDS = [
    "option-off-alone",
    "option-on-alone",
    "old-off-alone",
    "old-on-option-off",
    "old-off-option-on",
    "option-at-default-leaves-the-file",
    "option-off-beats-the-file",
    "old-on-beats-the-file",
    "unparsed-option-falls-through",
]


@pytest.mark.parametrize(
    "old,option,file_yaml,expected", _EITHER_WINS, ids=_EITHER_WINS_IDS
)
def test_observability_enabled_either_wins(
    cfg_root, monkeypatch, old, option, file_yaml, expected
):
    if old is not None:
        monkeypatch.setenv(_OBS_ENV, old)
    if option is not None:
        monkeypatch.setenv(_OBS_OPTION, option)
    if file_yaml is not None:
        _write(cfg_root, file_yaml)
    assert _fresh().observability_enabled is expected


def test_an_option_that_decides_is_named_as_from_the_environment(
    cfg_root, monkeypatch, caplog
):
    caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
    monkeypatch.setenv(_OBS_OPTION, "false")
    _fresh()
    assert "observability_enabled" in _env_sourced(caplog)


def test_an_option_at_its_default_leaves_the_source_to_the_file(
    cfg_root, monkeypatch, caplog
):
    caplog.set_level(logging.INFO, logger=_CFG_LOGGER)
    monkeypatch.setenv(_OBS_OPTION, "true")
    _write(cfg_root, "observability_enabled: false\n")
    _fresh()
    assert "observability_enabled" not in _env_sourced(caplog)


# Words close to a spelling that are none: the plugin's hooks refuse them too.
_NEAR_SPELLINGS = [
    "y",
    "t",
    "ok",
    "enable",
    "2",
    "01",
    "n",
    "f",
    "none",
    "disable",
    "00",
]


@pytest.mark.parametrize("text", _NEAR_SPELLINGS)
@pytest.mark.parametrize("in_file", [True, False])
def test_a_word_close_to_a_spelling_leaves_the_file(
    cfg_root, monkeypatch, text, in_file
):
    _write(cfg_root, f"observability_enabled: {str(in_file).lower()}\n")
    monkeypatch.setenv(_OBS_ENV, text)
    assert _fresh().observability_enabled is in_file


class _RecordingEnviron(collections.UserDict):
    """The environment, with the name of every variable asked for."""

    def __init__(self, environ) -> None:
        self.asked: set[str] = set()
        super().__init__(environ)

    def __getitem__(self, name):
        self.asked.add(name)
        return super().__getitem__(name)

    def __contains__(self, name) -> bool:
        self.asked.add(name)
        return super().__contains__(name)


def test_only_observability_enabled_reads_a_plugin_option(cfg_root, monkeypatch):
    """Loading looks up one plugin option, which moves that one setting."""
    before = _fresh()
    moved = set()
    for text in ("false", "true"):
        monkeypatch.setenv(_OBS_OPTION, text)
        moved |= set(_changed(before, _fresh()))
    assert moved == {"observability_enabled"}

    environ = _RecordingEnviron(os.environ)
    monkeypatch.setattr(os, "environ", environ)
    _fresh()

    options = {n for n in environ.asked if n.startswith("CLAUDE_PLUGIN_OPTION_")}
    assert options == {_OBS_OPTION}
