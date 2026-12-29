"""The ``subsystem_levels`` setting sets the log level of a package's loggers.

The level goes on the logger of the package a subsystem names, and the module
loggers under it inherit it. The server applies the setting when it starts,
once its configuration is loaded.
"""

from __future__ import annotations

import ast
import logging
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

import ivy_lsp
from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.observability import apply_subsystem_levels, get_logger
from ivy_lsp.infra.observability.core import SUBSYSTEM_MAP
from tests.helpers.listed_files import python_files

pytestmark = pytest.mark.unit

#: The package whose loggers each subsystem's level is for, written out here so
#: that a wrong name in the engine's own table fails.
PACKAGES = {
    "adapters": "ivy_lsp.core.adapters",
    "analysis": "ivy_lsp.core.analysis",
    "compilation": "ivy_lsp.core.compilation",
    "features": "ivy_lsp.lsp",
    "indexer": "ivy_lsp.core.indexer",
    "mcp": "ivy_lsp.mcp",
    "parsing": "ivy_lsp.core.parsing",
    "rfc": "ivy_lsp.core.rfc",
    "semantic": "ivy_lsp.core.semantic",
    "tools": "ivy_lsp.mcp.tools",
}

#: The modules that name ``logging.getLogger(__name__)`` themselves: the package
#: that holds ``get_logger``, the configuration that it reads, and the entry point,
#: which sets the handlers up.
ASKS_LOGGING_ITSELF = {
    "ivy_lsp/__main__.py",
    "ivy_lsp/infra/config.py",
    "ivy_lsp/infra/observability/core.py",
    "ivy_lsp/infra/observability/footprint.py",
    "ivy_lsp/infra/observability/handlers.py",
    "ivy_lsp/infra/observability/profile.py",
    "ivy_lsp/infra/observability/session.py",
}


@pytest.fixture(autouse=True)
def _restore_levels():
    """Start with no subsystem level set, and put back every level found."""
    loggers = [logging.getLogger(name) for name in ("ivy_lsp", *PACKAGES.values())]
    levels = [(logger, logger.level) for logger in loggers]
    for logger in loggers:
        logger.setLevel(logging.NOTSET)
    yield
    for logger, level in levels:
        logger.setLevel(level)


def _apply(monkeypatch, setting: str) -> None:
    monkeypatch.setenv("IVY_LSP_SUBSYSTEM_LEVELS", setting)
    reset_config()
    apply_subsystem_levels()


def test_every_subsystem_is_listed_here():
    """A subsystem added to the engine is given its package above."""
    assert set(SUBSYSTEM_MAP) == set(PACKAGES)


@pytest.mark.parametrize(("subsystem", "package"), PACKAGES.items())
def test_a_configured_level_reaches_the_subsystems_module_loggers(
    monkeypatch, subsystem, package
):
    """A module logger made before or after the level is set has it."""
    before = get_logger(f"{package}.module_before")

    _apply(monkeypatch, f"{subsystem}=error")

    after = logging.getLogger(f"{package}.module_after")
    assert before.getEffectiveLevel() == logging.ERROR
    assert after.getEffectiveLevel() == logging.ERROR


def test_an_empty_setting_changes_no_level(monkeypatch):
    """The default leaves every subsystem to the level above it."""
    _apply(monkeypatch, "")

    assert {logging.getLogger(p).level for p in PACKAGES.values()} == {0}


@pytest.mark.parametrize("package_first", [True, False])
def test_a_subsystems_level_wins_over_the_ivy_lsp_loggers(monkeypatch, package_first):
    """The Language Server sets ``ivy_lsp`` to INFO in its set-up, on either side."""
    if package_first:
        logging.getLogger("ivy_lsp").setLevel(logging.INFO)
    _apply(monkeypatch, "parsing=DEBUG")
    if not package_first:
        logging.getLogger("ivy_lsp").setLevel(logging.INFO)

    parsing = get_logger("ivy_lsp.core.parsing.module")
    assert parsing.getEffectiveLevel() == logging.DEBUG
    assert get_logger("ivy_lsp.core.rfc.module").getEffectiveLevel() == logging.INFO


def test_the_tools_take_their_own_level_before_the_mcp_level(monkeypatch):
    """The tools package lies inside the MCP package."""
    _apply(monkeypatch, "mcp=ERROR")
    tools = get_logger("ivy_lsp.mcp.tools.module")
    assert tools.getEffectiveLevel() == logging.ERROR

    _apply(monkeypatch, "tools=DEBUG,mcp=ERROR")
    assert tools.getEffectiveLevel() == logging.DEBUG
    assert get_logger("ivy_lsp.mcp.module").getEffectiveLevel() == logging.ERROR


@pytest.mark.parametrize("entry", ["parser=DEBUG", "parsing=LOUD"])
def test_an_entry_that_names_nothing_is_skipped_with_a_warning(
    monkeypatch, caplog, entry
):
    """The other entries still apply."""
    with caplog.at_level(logging.WARNING):
        _apply(monkeypatch, f"{entry},rfc=ERROR")

    [record] = [r for r in caplog.records if "subsystem_levels" in r.getMessage()]
    assert record.levelno == logging.WARNING
    assert entry in record.getMessage()
    assert logging.getLogger("ivy_lsp.core.parsing").level == logging.NOTSET
    assert logging.getLogger("ivy_lsp.core.rfc").level == logging.ERROR


def test_get_logger_only_returns_the_logger(monkeypatch):
    """It reads no setting, so a module may call it before one is loaded."""
    monkeypatch.setenv("IVY_LSP_SUBSYSTEM_LEVELS", "parsing=DEBUG")
    reset_config()

    logger = get_logger("ivy_lsp.core.parsing.asked_early")

    assert logger is logging.getLogger("ivy_lsp.core.parsing.asked_early")
    assert logger.level == logging.NOTSET


def _asks_logging_itself(path: str, source: str) -> bool:
    """Tell whether the module at *path* asks ``getLogger`` for its own logger."""
    own = path.removesuffix(".py").removesuffix("/__init__").replace("/", ".")
    return any(
        isinstance(node, ast.Call)
        and ast.unparse(node.func).rpartition(".")[2] == "getLogger"
        and any(
            ast.unparse(value) in ("__name__", repr(own))
            for value in (*node.args, *(keyword.value for keyword in node.keywords))
        )
        for node in ast.walk(ast.parse(source))
    )


@pytest.mark.parametrize(
    "call",
    [
        "logging.getLogger(__name__)",
        "logging.getLogger(name=__name__)",
        "getLogger(__name__)",
        "logging.getLogger('ivy_lsp.core.a_module')",
        "logging.getLogger(name='ivy_lsp.core.a_module')",
    ],
)
def test_the_rule_sees_each_way_to_ask_for_ones_own_logger(call):
    """Another logger's name, or no name, is not the module's own."""
    module = "ivy_lsp/core/a_module.py"

    assert _asks_logging_itself(module, f"logger = {call}")
    assert _asks_logging_itself("ivy_lsp/core/a_module/__init__.py", f"x = {call}")
    assert not _asks_logging_itself(module, "root = logging.getLogger()")
    assert not _asks_logging_itself(module, "logging.getLogger('ivy_lsp')")
    assert not _asks_logging_itself(module, "logger = get_logger(__name__)")


def test_every_module_takes_its_logger_from_get_logger():
    """A new module does too; a listed one that changes leaves the list."""
    root = Path(ivy_lsp.__file__).resolve().parent.parent
    asking = {
        path.as_posix()
        for path in python_files(root, ("ivy_lsp",))
        if _asks_logging_itself(
            path.as_posix(), (root / path).read_text(encoding="utf-8")
        )
    }
    assert asking == ASKS_LOGGING_ITSELF


# The real entry point, with the server it would start replaced by a few records.
_CHILD_SCRIPT = """
import logging
import sys

import ivy_lsp.mcp.startup as startup


def start_mcp(**_kwargs):
    for name in ("core.parsing", "core.rfc"):
        logging.getLogger(f"ivy_lsp.{name}.module").debug("a debug line of %s", name)
        logging.getLogger(f"ivy_lsp.{name}.module").warning("a warning of %s", name)


startup.start_mcp = start_mcp
sys.argv = ["ivy_lsp", "--mcp", "--workspace", sys.argv[1]]

import ivy_lsp.__main__ as entry

entry.main()
"""


def test_a_started_server_writes_a_debug_subsystem_to_its_log_file_only(tmp_path):
    """The log file has no level of its own; the stderr handler stands at WARNING."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    log_file = tmp_path / "server.log"
    package_root = str(Path(ivy_lsp.__file__).resolve().parent.parent)
    dropped = ("IVY_", "CLAUDE_")
    env = {k: v for k, v in os.environ.items() if not k.startswith(dropped)}
    env.update(
        {
            "HOME": str(tmp_path),
            "IVY_LSP_LOG_FILE": str(log_file),
            "IVY_LSP_RUNTIME_DIR": str(tmp_path / "run"),
            "IVY_OBSERVABILITY_DIR": str(tmp_path / "obs"),
            "IVY_WORKSPACE_ROOT": str(workspace),
            "IVY_SESSION_ID": f"subsystem-levels-test-{uuid.uuid4().hex}",
            "IVY_LSP_SUBSYSTEM_LEVELS": "parsing=DEBUG",
            "TMPDIR": str(tmp_path),
            "PYTHONPATH": package_root,
        }
    )

    child = subprocess.run(
        [sys.executable, "-c", _CHILD_SCRIPT, str(workspace)],
        cwd=str(tmp_path),
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert child.returncode == 0, child.stderr[-2000:]
    logged = log_file.read_text(encoding="utf-8")
    assert "a debug line of core.parsing" in logged
    assert "a debug line of core.rfc" not in logged
    assert "a debug line" not in child.stderr
    assert "a warning of core.parsing" in child.stderr
