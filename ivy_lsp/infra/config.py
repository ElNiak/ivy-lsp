"""Centralized configuration for the Ivy Language Server.

One loader builds a frozen :class:`ServerConfig` from three sources, in this
order of precedence:

1. the environment -- each key has exactly one env var, the one it has always
   had, whatever its prefix (``IVY_LSP_*``, ``IVY_OBSERVABILITY_*``, ...). A key
   may also name its plugin option's ``CLAUDE_PLUGIN_OPTION_<KEY>``
   (``_Key.option_env``), which counts only when it moves the key off its
   default, and then wins. A ``bool`` parses one spelling set: ``1``/``true``/
   ``yes``/``on`` and ``0``/``false``/``no``/``off``; other text does not parse;
2. ``<root>/.ivy-lsp.yaml`` -- flat keys named as the ``ServerConfig`` fields,
   plus two maps: ``tool_timeouts`` (tool name to seconds, plus a ``default``
   row) and ``ivy_install`` (``refuse_on_mismatch``, ``canonical_root``);
3. the built-in default.

The root is ``IVY_WORKSPACE_ROOT``, else the current directory. The file is read
once, at the first :func:`get_config`, and again only when ``IVY_SESSION_ID``
changes. A bad file never stops the server: each problem logs one WARNING naming
the file and the key, and the loader continues with the defaults plus the
environment.

*Bootstrap keys* locate the file or are read before it (the workspace roots and
the log setup), so they are environment-only; a file that sets one is warned
about and the value ignored. So are the keys that name a place for the engine's own
files (logs, caches, runtime files, stored RFC texts): the file comes with the
workspace, and someone else may have written it. *Plumbing* (``IVY_PID_FILE``,
the session ids, ``Z3DIR``, ...) stays outside the loader, and so does the starting
workspace, read by :func:`starting_workspace` with its own rule.

Individual modules import and use the singleton :func:`get_config` (reading it
at use, not at import) rather than reading ``os.environ`` directly.
"""

from __future__ import annotations

import logging
import math
import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List

import yaml

from ivy_lsp.infra.utils.serialization import (
    UNREADABLE_YAML_ERRORS,
    unreadable_yaml_reason,
)
from ivy_lsp.mcp.tool_budgets import (
    DEFAULT_TIMEOUT,
    DELEGATION_MARGIN_SECS,
    TOOL_TIMEOUTS,
)

logger = logging.getLogger(__name__)

CONFIG_FILE_NAME = ".ivy-lsp.yaml"

_TOOL_TIMEOUT_ENV_PREFIX = "IVY_LSP_TOOL_TIMEOUT_"
_TOOL_TIMEOUT_SCALE_ENV = "IVY_LSP_TOOL_TIMEOUT_SCALE"
_DEFAULT_ROW = "default"

# The built-in rows whose default is derived, in ServerConfig.__post_init__,
# when no file row sets them: each tool waits for one compile, which runs up to
# compile_timeout, so its budget is that plus this headroom.
_COMPILE_ROWS = ("ivy_assumptions", "ivy_compile")
_COMPILE_HEADROOM_S = 60.0


def _builtin_tool_rows() -> dict[str, float]:
    """Return the built-in rows and the ``default`` row, the derived rows left out."""
    rows = {**TOOL_TIMEOUTS, _DEFAULT_ROW: DEFAULT_TIMEOUT}
    for row in _COMPILE_ROWS:
        del rows[row]
    return rows


# Env-only keys, refused in the file. The last three have no ServerConfig field:
# the log bootstrap reads them straight from the environment. Those that name a place
# would let the author of a workspace choose where the engine writes on the user's disk.
_BOOTSTRAP_ENV = {
    "workspace_root": "IVY_WORKSPACE_ROOT",
    "workspace_hint": "IVY_LSP_WORKSPACE_HINT",
    "log_level": "IVY_LSP_LOG_LEVEL",
    "profile": "IVY_LSP_PROFILE",
    "cache_dir": "IVY_LSP_CACHE_DIR",
    "runtime_dir": "IVY_LSP_RUNTIME_DIR",
    "debug_log_path": "IVY_LSP_DEBUG_LOG_PATH",
    "observability_dir": "IVY_OBSERVABILITY_DIR",
    "rfc_cache_dir": "IVY_LSP_RFC_CACHE_DIR",
    "rfc_local_dir": "IVY_LSP_RFC_LOCAL_DIR",
    "log_file": "IVY_LSP_LOG_FILE",
    "log_max_bytes": "IVY_LSP_LOG_MAX_BYTES",
    "log_backup_count": "IVY_LSP_LOG_BACKUP_COUNT",
}

_UNKNOWN_KEY_HINTS = {
    "sse_read_timeout": (
        " (computed per call from that call's delegation deadline, not a key)"
    ),
}


@dataclass(frozen=True)
class _Key:
    """How one configuration key is typed, defaulted, floored and overridden."""

    name: str  # the ServerConfig field, or ``ivy_install.<sub>``
    kind: str  # bool | int | float | str | opt_str | csv | dict
    env: str
    default: Any = None
    floor: float | None = None
    upper: bool = False  # normalise a str to upper case (env and file alike)
    bootstrap: bool = False  # env-only: refused in the file
    # The plugin option's env name (``CLAUDE_PLUGIN_OPTION_<KEY>``), read beside
    # ``env`` (Statusline Repair ticket 16, ruling 3). It counts only when it
    # parses to a value off the key's default, and then wins over the other
    # name, the file and the default; at the default it is no opinion, so the
    # file stays reachable when the plugin always renders the option (ticket
    # 24, plan-time ruling P1). Only a ``bool`` key with a default carries one.
    option_env: str | None = None


_KEYS: tuple[_Key, ...] = (
    # Logging / activity
    _Key("log_level", "str", "IVY_LSP_LOG_LEVEL", "INFO", upper=True, bootstrap=True),
    _Key("activity_level", "str", "IVY_LSP_ACTIVITY_LEVEL", "phase"),
    # Workspace
    _Key("workspace_root", "opt_str", "IVY_WORKSPACE_ROOT", bootstrap=True),
    _Key("workspace_hint", "opt_str", "IVY_LSP_WORKSPACE_HINT", bootstrap=True),
    _Key("include_paths", "csv", "IVY_LSP_INCLUDE_PATHS"),
    _Key("exclude_paths", "csv", "IVY_LSP_EXCLUDE_PATHS"),
    # Bulk analysis flags
    _Key("bulk_analysis", "bool", "IVY_LSP_BULK_ANALYSIS", True),
    _Key("bulk_analysis_t2", "bool", "IVY_LSP_BULK_ANALYSIS_T2", True),
    _Key("bulk_compile", "bool", "IVY_LSP_BULK_COMPILE", True),
    # Worker / concurrency
    _Key("compile_workers", "int", "IVY_LSP_COMPILE_WORKERS", 2, floor=1),
    _Key("compile_timeout", "float", "IVY_LSP_COMPILE_TIMEOUT", 300.0, floor=0.0),
    _Key("compile_cache_ttl", "float", "IVY_LSP_COMPILE_CACHE_TTL", 600.0, floor=0.0),
    _Key("compile_queue_timeout", "float", "IVY_LSP_COMPILE_QUEUE_TIMEOUT", 60.0, 5.0),
    # Derived default (2 x compile_workers) when neither file nor env sets it.
    _Key("compile_bulk_window", "int", "IVY_LSP_COMPILE_BULK_WINDOW", None, 1),
    _Key("max_concurrent_tools", "int", "IVY_LSP_MAX_CONCURRENT_TOOLS", 4, floor=1),
    # Derived default (max_concurrent_tools) when neither file nor env sets it.
    _Key("tool_pool_size", "int", "IVY_LSP_TOOL_POOL_SIZE", None, 1),
    _Key("fast_index_workers", "int", "IVY_LSP_FAST_INDEX_WORKERS", 4),
    _Key("parse_workers", "int", "IVY_LSP_PARSE_WORKERS", 0),
    _Key("bulk_workers", "int", "IVY_LSP_BULK_WORKERS", 4),
    # Timeouts
    _Key("lock_timeout", "float", "IVY_LSP_LOCK_TIMEOUT", 30.0, floor=5.0),
    _Key("verify_timeout", "float", "IVY_LSP_VERIFY_TIMEOUT", 120.0, floor=5.0),
    _Key("tool_compile_timeout", "float", "IVY_LSP_TOOL_COMPILE_TIMEOUT", 300.0, 10.0),
    _Key("show_model_timeout", "float", "IVY_LSP_SHOW_MODEL_TIMEOUT", 30.0, 5.0),
    # Model build
    _Key("model_build_timeout", "float", "IVY_LSP_MODEL_BUILD_TIMEOUT", 600.0, 30.0),
    _Key("model_retry_cooldown", "float", "IVY_LSP_MODEL_RETRY_COOLDOWN", 30.0, 5.0),
    _Key("req_graph_cooldown", "float", "IVY_LSP_REQ_GRAPH_COOLDOWN", 30.0, 5.0),
    _Key("prewarm_model", "bool", "IVY_LSP_PREWARM_MODEL", False),
    _Key("prewarm_graph", "bool", "IVY_LSP_PREWARM_GRAPH", False),
    # The workspace index's file cache on disk; see the fields.
    _Key("persistent_cache", "bool", "IVY_LSP_PERSISTENT_CACHE", False),
    _Key("cache_dir", "opt_str", "IVY_LSP_CACHE_DIR", bootstrap=True),
    # Tool timeout scale (the per-tool rows are the ``tool_timeouts`` map)
    _Key("tool_timeout_scale", "float", _TOOL_TIMEOUT_SCALE_ENV, 1.0, floor=0.1),
    _Key("max_raw_output_length", "int", "IVY_LSP_MAX_RAW_OUTPUT_LENGTH", 2000),
    # The full output files' own bound in each Session folder; see the fields.
    _Key(
        "full_output_total_bytes",
        "int",
        "IVY_LSP_FULL_OUTPUT_TOTAL_BYTES",
        64 * 1024 * 1024,
        floor=1,
    ),
    _Key(
        "full_output_max_file_bytes",
        "int",
        "IVY_LSP_FULL_OUTPUT_MAX_FILE_BYTES",
        4 * 1024 * 1024,
        floor=1,
    ),
    _Key("max_result_chars", "int", "IVY_LSP_MAX_RESULT_CHARS", 8000),
    # The sidecar delegation's pre-send bound (seconds); see the field's comment.
    _Key(
        "sidecar_handshake_timeout",
        "float",
        "IVY_LSP_SIDECAR_HANDSHAKE_TIMEOUT",
        8.0,
        2.0,
    ),
    # Headroom added to a delegated call's runner deadline for the wait.
    _Key(
        "delegation_margin",
        "float",
        "IVY_LSP_DELEGATION_MARGIN",
        DELEGATION_MARGIN_SECS,
        floor=0.0,
    ),
    # Cancellation, progress and runtime files
    _Key("cancel_grace", "float", "IVY_LSP_CANCEL_GRACE", 5.0, floor=0.0),
    _Key("iut_cancel_grace", "float", "IVY_LSP_IUT_CANCEL_GRACE", 30.0, floor=0.0),
    _Key("progress_retention", "float", "IVY_LSP_PROGRESS_RETENTION", 900.0, 0.0),
    # Processes meet here, so the default is one fixed folder: the plugin's hooks
    # look for the port files in /tmp too, unless the same variable moves both.
    _Key(
        "runtime_dir",
        "str",
        "IVY_LSP_RUNTIME_DIR",
        "/tmp",  # nosec B108
        bootstrap=True,
    ),
    # Ivy install
    _Key("ivy_install.refuse_on_mismatch", "bool", "IVY_LSP_REFUSE_ON_MISMATCH", False),
    _Key("ivy_install.canonical_root", "opt_str", "IVY_CANONICAL_ROOT"),
    # Debug tracing
    _Key("debug_log", "bool", "IVY_LSP_DEBUG_LOG", False),
    _Key("debug_log_path", "opt_str", "IVY_LSP_DEBUG_LOG_PATH", bootstrap=True),
    _Key("trace_all_functions", "bool", "IVY_LSP_TRACE_ALL_FUNCTIONS", False),
    # A profiled run's tool; see ``ivy_lsp.infra.observability.profile``.
    _Key("profile", "opt_str", "IVY_LSP_PROFILE", bootstrap=True),
    # The tier the tiered extractor starts at; see the field.
    _Key("force_tier", "int", "IVY_LSP_FORCE_TIER", 0),
    # Session observability
    _Key(
        "observability_enabled",
        "bool",
        "IVY_OBSERVABILITY_ENABLED",
        True,
        option_env="CLAUDE_PLUGIN_OPTION_OBSERVABILITY_ENABLED",
    ),
    _Key("observability_dir", "opt_str", "IVY_OBSERVABILITY_DIR", bootstrap=True),
    _Key(
        "observability_log_level",
        "str",
        "IVY_OBSERVABILITY_LOG_LEVEL",
        "WARNING",
        upper=True,
    ),
    # Per-subsystem log level overrides (e.g. {"parsing": "DEBUG"})
    _Key("subsystem_levels", "dict", "IVY_LSP_SUBSYSTEM_LEVELS"),
    # RFC service
    _Key("rfc_cache_dir", "opt_str", "IVY_LSP_RFC_CACHE_DIR", bootstrap=True),
    _Key("rfc_cache_ttl", "int", "IVY_LSP_RFC_CACHE_TTL", 3600),
    _Key("rfc_local_dir", "opt_str", "IVY_LSP_RFC_LOCAL_DIR", bootstrap=True),
    _Key("rfc_offline", "bool", "IVY_LSP_RFC_OFFLINE", False),
    # Diagnostics and output formatting
    _Key("diagnostic_mode", "str", "IVY_LSP_DIAGNOSTIC_MODE", "strict"),
    _Key("debounce_delay", "float", "IVY_LSP_DEBOUNCE_DELAY", 0.3, floor=0.0),
    _Key("raw_json", "bool", "IVY_LSP_RAW_JSON", False),
    _Key("no_context_banner", "bool", "IVY_LSP_NO_CONTEXT_BANNER", False),
    # MCP server
    _Key("mcp_disable_upgrade", "bool", "IVY_MCP_DISABLE_UPGRADE", False),
)

_KEYS_BY_NAME = {k.name: k for k in _KEYS}
_FILE_KEYS = {k.name for k in _KEYS if not k.bootstrap and "." not in k.name}
_IVY_INSTALL_KEYS = {
    k.name.split(".", 1)[1] for k in _KEYS if k.name.startswith("ivy_install.")
}

_KIND_LABEL = {
    "bool": "a boolean",
    "int": "an integer",
    "float": "a number",
    "str": "a string",
    "opt_str": "a string or null",
    "csv": "a list of strings",
    "dict": "a mapping of strings to strings",
}


#: Keys naming a directory the engine writes runtime files into.
_ABSOLUTE_DIR_KEYS = frozenset({"runtime_dir", "cache_dir"})

#: The values ``force_tier`` takes; any other falls back to the default, 0.
_FORCE_TIERS = (0, 1, 2, 3)

#: The names ``diagnostic_mode`` takes, in any case; any other falls back to the
#: default, ``strict``. The modes are in ``ivy_lsp.core.diagnostics.modes``.
DIAGNOSTIC_MODE_NAMES = ("basic", "standard", "strict")

#: The boolean spelling set (Statusline Repair ticket 16, ruling 4), matched
#: case-insensitively after stripping blanks; any other text does not parse.
#: The plugin's hooks library and ``scripts/workspace-common.sh`` keep their own
#: copies -- ADR 0002 forbids a shared import -- and a cross-surface parity test
#: in the plugin repo pins all three.
_BOOL_ON = frozenset({"1", "true", "yes", "on"})
_BOOL_OFF = frozenset({"0", "false", "no", "off"})


def _parse_env(key: _Key, raw: str) -> Any:
    """Parse an env var's text for *key*; ``None`` when it does not parse.

    A ``bool`` key parses only the spelling set (``_BOOL_ON`` / ``_BOOL_OFF``):
    empty or unrecognised text does not parse. Until Statusline Repair ticket 24
    every text but ``"0"`` meant on, ``"false"`` and ``""`` included.

    Args:
        key: The key being read.
        raw: The env var's value.

    Returns:
        The parsed (and floored) value, or ``None`` when the text is not valid
        for the key's type, in which case the caller falls through to the file
        value or the default.
    """
    kind = key.kind
    if kind == "bool":
        text = raw.strip().lower()
        if text in _BOOL_ON:
            return True
        if text in _BOOL_OFF:
            return False
        return None
    if kind in ("int", "float"):
        try:
            value = int(raw) if kind == "int" else float(raw)
        except (ValueError, TypeError):
            return None
        return value if key.floor is None else max(key.floor, value)
    if kind in ("str", "opt_str"):
        return raw.upper() if key.upper else raw
    if kind == "csv":
        return [p.strip() for p in raw.split(",") if p.strip()]
    # dict: ``KEY=VAL,KEY=VAL``
    result: dict[str, str] = {}
    for pair in raw.split(","):
        if "=" in pair:
            k, v = (s.strip() for s in pair.split("=", 1))
            if k:
                result[k] = v
    return result


def _coerce_file_value(key: _Key, value: Any) -> tuple[bool, Any]:
    """Type-check a file value for *key* (bool needs a YAML bool, and so on).

    Args:
        key: The key being read.
        value: The value ``yaml.safe_load`` produced.

    Returns:
        ``(ok, value)``; *value* is normalised (a float key accepts an int).
    """
    kind = key.kind
    if kind == "bool":
        return isinstance(value, bool), value
    if kind == "int":
        return isinstance(value, int) and not isinstance(value, bool), value
    if kind == "float":
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            # YAML's .nan and .inf parse as floats; neither is a usable setting.
            return math.isfinite(value), float(value)
        return False, value
    if kind == "str" or (kind == "opt_str" and value is not None):
        if not isinstance(value, str):
            return False, value
        return True, value.upper() if key.upper else value
    if kind == "opt_str":
        return True, None
    if kind == "csv":
        ok = isinstance(value, list) and all(isinstance(v, str) for v in value)
        return ok, value
    ok = isinstance(value, dict) and all(
        isinstance(k, str) and isinstance(v, str) for k, v in value.items()
    )
    return ok, value


@dataclass(frozen=True)
class IvyInstallConfig:
    """The ``ivy_install`` map: how strictly the Ivy installation is checked.

    Attributes:
        refuse_on_mismatch: When True, the install-gated tools refuse with
            ``ivy_install_mismatch`` in a process whose imported Ivy is not
            under the canonical root; when False they run and warn.
        canonical_root: The ``ivy/`` package directory the imported Ivy must
            lie under, overriding the one
            :func:`~ivy_lsp.core.environment.canonical_ivy_root` computes
            (inside a PANTHER checkout, ``<panther_ivy>/ivy``).
    """

    refuse_on_mismatch: bool = False
    canonical_root: str | None = None


@dataclass(frozen=True)
class ServerConfig:
    """Immutable server configuration: env over ``.ivy-lsp.yaml`` over defaults.

    Constructed via :meth:`load` at startup; consumers should call
    :func:`get_config` to obtain the singleton instance.
    """

    # Logging / activity
    log_level: str = "INFO"
    activity_level: str = "phase"

    # Workspace
    workspace_root: str | None = None
    workspace_hint: str | None = None
    include_paths: List[str] = field(default_factory=list)
    exclude_paths: List[str] = field(default_factory=list)

    # Bulk analysis flags
    bulk_analysis: bool = True
    bulk_analysis_t2: bool = True
    bulk_compile: bool = True

    # Worker / concurrency
    compile_workers: int = 2
    compile_timeout: float = 300.0
    compile_cache_ttl: float = 600.0
    compile_queue_timeout: float = 60.0
    # None derives 2 x compile_workers (resolved in __post_init__).
    compile_bulk_window: int | None = None
    max_concurrent_tools: int = 4
    # None derives max_concurrent_tools (resolved in __post_init__).
    tool_pool_size: int | None = None
    fast_index_workers: int = 4
    parse_workers: int = 0
    bulk_workers: int = 4

    # Timeouts
    lock_timeout: float = 30.0
    verify_timeout: float = 120.0
    tool_compile_timeout: float = 300.0
    show_model_timeout: float = 30.0

    # Model build
    model_build_timeout: float = 600.0
    model_retry_cooldown: float = 30.0
    req_graph_cooldown: float = 30.0
    prewarm_model: bool = False
    prewarm_graph: bool = False

    # The workspace index's file cache, kept on disk between two starts of a
    # Language Server. ``cache_dir`` names the folder, by its absolute path; None
    # is ``~/.cache/ivy-lsp``. Only what the workspace scan reads is stored: a
    # parsed file's rows also hold what its included files declare, so the next
    # start scans that file again. A stored file is used again only while its
    # content, the engine's commit and the content of the installed Ivy's lexer are
    # the ones it was stored under. A server that was not told its engine's commit,
    # that runs uncommitted engine files or that cannot read the lexer's files keeps
    # the cache in memory, as every server does while the setting is off.
    persistent_cache: bool = False
    cache_dir: str | None = None

    # Tool timeouts: the scale, the per-tool rows (built-in table overlaid by the
    # file's ``tool_timeouts`` map, plus a ``default`` row), and the explicit
    # ``IVY_LSP_TOOL_TIMEOUT_<TOOL>`` overrides (lower-cased tool name, or
    # ``default``). Use :meth:`effective_tool_timeout`, not these, to read a budget.
    # A map without an ``ivy_assumptions`` or ``ivy_compile`` row derives it as
    # compile_timeout + 60 (resolved in __post_init__).
    tool_timeout_scale: float = 1.0
    tool_timeouts: dict[str, float] = field(default_factory=_builtin_tool_rows)
    tool_timeout_overrides: dict[str, float] = field(default_factory=dict)
    max_raw_output_length: int = 2000
    # A verify result that leaves the checker's output out or cuts it keeps
    # the whole output in a file in the session's Session folder. Those files
    # keep a bound of their own there: a total, the oldest written removed
    # first, and a largest single file, beyond which a file keeps the output's
    # head and tail. A real bgp output measured 15 KB to 36 KB, the larger at
    # the default 900 s budget; the total stays well under the folder cap.
    full_output_total_bytes: int = 64 * 1024 * 1024
    full_output_max_file_bytes: int = 4 * 1024 * 1024
    max_result_chars: int = 8000

    # The handshake bound (seconds): how long the standalone MCP server gives
    # connect + ``initialize`` + ``list_tools`` together when it delegates a
    # call to the LSP sidecar. Expiry is a pre-send failure, so the call runs
    # locally. It never bounds the call itself, which waits the delegation
    # deadline (Engine Landing 61, R7).
    sidecar_handshake_timeout: float = 8.0

    # Headroom added to a delegated call's runner deadline: the delegation
    # deadline, which is also the call's ``sse_read_timeout`` (61, R1 and R6).
    delegation_margin: float = DELEGATION_MARGIN_SECS

    # Cancellation, progress and runtime files
    cancel_grace: float = 5.0
    iut_cancel_grace: float = 30.0
    progress_retention: float = 900.0
    # The same default as this field's key above, which gives the reason.
    runtime_dir: str = "/tmp"  # nosec B108

    # Ivy installation checks
    ivy_install: IvyInstallConfig = field(default_factory=IvyInstallConfig)

    # Debug tracing
    debug_log: bool = False
    debug_log_path: str | None = None
    trace_all_functions: bool = False
    # The tool a profiled run starts in every engine process (``yappi``,
    # ``yappi-cpu``, ``memray`` or ``memray-native``); None is off. Read only
    # from the environment, as the spawn children read it (ivy-lsp-performance
    # ticket 13, ruling P2); a server refuses to start on a value it cannot run.
    profile: str | None = None

    # The tier a ``TieredExtractor`` starts at when its caller names none: 0 is
    # the automatic cascade (parser, scanner, text patterns), 2 starts at the
    # scanner and 3 reads text patterns only. 1 names the parser, where the
    # cascade starts anyway; any other number warns and counts as 0. It reaches
    # the files a full index build reads and those a model build with an include
    # resolver reads itself. It does not reach an extractor built without the
    # parser (a fast index build, a model build without a resolver, the unsaved
    # overlay, the include lists), nor code that calls the parser directly (for
    # example the MCP server's requirement graph, the workspace indexers,
    # document symbols, diagnostics).
    force_tier: int = 0

    # Session observability
    observability_enabled: bool = False
    observability_dir: str | None = None
    # The level the python-log mirror into events.jsonl writes at (journal map
    # ticket 09, ruling 1): DEBUG and INFO stay in ivy-lsp.log, which already
    # holds them. The structured channels (mcp, analysis) are not affected.
    observability_log_level: str = "WARNING"

    # Per-subsystem log level overrides (e.g. {"parsing": "DEBUG", "mcp": "WARNING"})
    subsystem_levels: dict[str, str] = field(default_factory=dict)

    # RFC service
    rfc_cache_dir: str | None = None
    rfc_cache_ttl: int = 3600
    rfc_local_dir: str | None = None
    rfc_offline: bool = False

    # Diagnostics and output formatting
    # Which severities the Language Server shows its client, pushed or pulled:
    # ``strict`` every one, ``standard`` all but hints, ``basic`` errors only.
    # It does not filter an ``ivy_diagnostics`` answer.
    diagnostic_mode: str = "strict"
    debounce_delay: float = 0.3
    raw_json: bool = False
    no_context_banner: bool = False

    # MCP server
    mcp_disable_upgrade: bool = False

    def __post_init__(self) -> None:
        """Resolve the derived defaults from the effective worker counts and timeout."""
        if self.compile_bulk_window is None:
            object.__setattr__(self, "compile_bulk_window", 2 * self.compile_workers)
        if self.tool_pool_size is None:
            object.__setattr__(self, "tool_pool_size", self.max_concurrent_tools)
        derived = {
            row: self.compile_timeout + _COMPILE_HEADROOM_S
            for row in _COMPILE_ROWS
            if row not in self.tool_timeouts
        }
        if derived:
            object.__setattr__(self, "tool_timeouts", {**self.tool_timeouts, **derived})

    def effective_tool_timeout(self, tool_name: str) -> float:
        """Return the effective timeout for *tool_name*, in seconds.

        Precedence: the explicit env override ``IVY_LSP_TOOL_TIMEOUT_<TOOL>``
        (unscaled), then the file's row scaled by ``tool_timeout_scale``, then
        the built-in row scaled. A tool absent from the table follows the same
        order through ``IVY_LSP_TOOL_TIMEOUT_DEFAULT`` and the ``default`` row.

        Args:
            tool_name: Bare MCP tool name, e.g. ``ivy_verify``.

        Returns:
            The budget in seconds, never below 1.0.
        """
        name = tool_name.lower()
        explicit = self.tool_timeout_overrides.get(name)
        row = name
        if name not in self.tool_timeouts:
            row = _DEFAULT_ROW
            if explicit is None:
                explicit = self.tool_timeout_overrides.get(_DEFAULT_ROW)
        if explicit is not None:
            return max(1.0, explicit)
        return max(1.0, self.tool_timeouts[row] * self.tool_timeout_scale)

    def effective_tool_timeouts(self) -> dict[str, float]:
        """Return every configured budget at its effective value.

        Covers every row of ``tool_timeouts`` (``default`` included) and every
        tool with an explicit ``IVY_LSP_TOOL_TIMEOUT_<TOOL>`` budget, each
        through :meth:`effective_tool_timeout`.

        Returns:
            Tool name (or ``default``) to its effective budget in seconds,
            sorted by name.
        """
        rows = {*self.tool_timeouts, *self.tool_timeout_overrides}
        return {row: self.effective_tool_timeout(row) for row in sorted(rows)}

    @classmethod
    def load(cls) -> ServerConfig:
        """Read ``<root>/.ivy-lsp.yaml`` and the environment; return a config.

        The loader's log lines (one INFO line naming the source, plus one
        WARNING per file problem) are emitted here, after the config is built.

        Returns:
            The merged configuration (env over file over default).
        """
        config, lines = cls._load()
        _emit(lines)
        return config

    @classmethod
    def _load(cls) -> tuple[ServerConfig, list[tuple[int, str]]]:
        """Build the config and collect, without emitting, its log lines.

        Collecting first lets :func:`get_config` log them once: of two loads made
        at the same time, only the one whose configuration is kept logs its lines.

        Returns:
            ``(config, lines)``, where each line is ``(logging level, message)``.
        """
        lines: list[tuple[int, str]] = []
        root = _config_root()
        path = root / CONFIG_FILE_NAME if root is not None else None
        file_values, tool_rows, file_note = _read_file(path, lines)

        values: dict[str, Any] = {}
        env_sourced: list[str] = []
        for key in _KEYS:
            raw = os.environ.get(key.env)
            # An unparsable env value falls through to the file value, then
            # the default.
            parsed = _parse_env(key, raw) if raw is not None else None
            # The plugin option decides only off the key's default (see
            # ``_Key.option_env``).
            option_raw = os.environ.get(key.option_env) if key.option_env else None
            if option_raw is not None:
                option = _parse_env(key, option_raw)
                if option is not None and option != key.default:
                    parsed = option
            source_name = "the environment"
            if parsed is not None:
                values[key.name] = parsed
                env_sourced.append(key.name)
            elif key.name in file_values:
                values[key.name] = file_values[key.name]
                source_name = "the config file"
            elif key.default is not None:
                values[key.name] = key.default
                continue
            else:
                continue
            # A runtime file directory that is empty or relative would put the
            # port file in the process's working directory.
            if key.name in _ABSOLUTE_DIR_KEYS and not os.path.isabs(values[key.name]):
                lines.append(
                    (
                        logging.WARNING,
                        f"ivy-lsp configuration: {key.name} from {source_name} "
                        f"is {values[key.name]!r}, not an absolute path; using "
                        "the default",
                    )
                )
                env_sourced = [n for n in env_sourced if n != key.name]
                if key.default is not None:
                    values[key.name] = key.default
                else:
                    del values[key.name]
            # Another number would match no tier and read every file by text
            # patterns, without a word.
            if key.name == "force_tier" and values[key.name] not in _FORCE_TIERS:
                lines.append(
                    (
                        logging.WARNING,
                        f"ivy-lsp configuration: {key.name} from {source_name} "
                        f"is {values[key.name]!r}, not 0, 1, 2 or 3; using "
                        f"{key.default}, the automatic cascade",
                    )
                )
                env_sourced = [n for n in env_sourced if n != key.name]
                values[key.name] = key.default
            # A mistyped mode hides nothing.
            if (
                key.name == "diagnostic_mode"
                and values[key.name].lower() not in DIAGNOSTIC_MODE_NAMES
            ):
                lines.append(
                    (
                        logging.WARNING,
                        f"ivy-lsp configuration: {key.name} from {source_name} "
                        f"is {values[key.name]!r}, not basic, standard or strict; "
                        f"using {key.default}, which shows every diagnostic",
                    )
                )
                env_sourced = [n for n in env_sourced if n != key.name]
                values[key.name] = key.default

        overrides = _tool_timeout_overrides()
        env_sourced += [f"tool_timeouts.{tool}" for tool in overrides]

        # The derived rows stay out unless the file sets them, so __post_init__
        # derives them from the effective compile_timeout.
        tool_timeouts = {**_builtin_tool_rows(), **tool_rows}
        install = IvyInstallConfig(
            refuse_on_mismatch=values.pop("ivy_install.refuse_on_mismatch"),
            canonical_root=values.pop("ivy_install.canonical_root", None),
        )
        config = cls(
            tool_timeouts=tool_timeouts,
            tool_timeout_overrides=overrides,
            ivy_install=install,
            **values,
        )

        source = file_note if path is not None else "no working directory"
        overridden = ", ".join(env_sourced) if env_sourced else "none"
        lines.append(
            (
                logging.INFO,
                f"ivy-lsp configuration: {source}; from the environment: {overridden}",
            )
        )
        return config, lines


def _emit(lines: list[tuple[int, str]]) -> None:
    """Log the loader's collected lines (call without the config's lock)."""
    for level, message in lines:
        logger.log(level, "%s", message)


def _config_root() -> Path | None:
    """The directory that may hold ``.ivy-lsp.yaml``.

    Returns:
        ``IVY_WORKSPACE_ROOT``, else the current directory (``None`` when even
        that is gone).
    """
    explicit = os.environ.get("IVY_WORKSPACE_ROOT")
    if explicit:
        return Path(explicit)
    try:
        return Path(os.getcwd())
    except OSError:
        return None


def _tool_timeout_overrides() -> dict[str, float]:
    """Scan the environment once for ``IVY_LSP_TOOL_TIMEOUT_<TOOL>`` overrides.

    ``IVY_LSP_TOOL_TIMEOUT_SCALE`` is the scale, not a tool. ``DEFAULT`` names
    the ``default`` row. An unparsable value is ignored.

    Returns:
        Lower-cased tool name (or ``default``) to explicit, unscaled seconds.
    """
    found: dict[str, float] = {}
    for name, raw in os.environ.items():
        if not name.startswith(_TOOL_TIMEOUT_ENV_PREFIX) or name == (
            _TOOL_TIMEOUT_SCALE_ENV
        ):
            continue
        tool = name[len(_TOOL_TIMEOUT_ENV_PREFIX) :].lower()
        if not tool:
            continue
        try:
            found[tool] = float(raw)
        except (ValueError, TypeError):
            continue
    return found


def _read_file(
    path: Path | None, lines: list[tuple[int, str]]
) -> tuple[dict[str, Any], dict[str, float], str]:
    """Read and validate the configuration file.

    Every problem appends one WARNING to *lines* naming the file and the key,
    and the offending value is dropped (so the default, or the env, applies).

    Args:
        path: The file's path, or ``None`` when there is no root.
        lines: Collector for the loader's log lines.

    Returns:
        ``(values, tool_rows, note)``: validated flat values by dotted key name,
        validated ``tool_timeouts`` rows, and the INFO line's description of the
        source.
    """
    if path is None:
        return {}, {}, ""
    try:
        text = path.read_text(encoding="utf-8")
    except (FileNotFoundError, NotADirectoryError):
        return {}, {}, f"no {CONFIG_FILE_NAME} at {path.parent}"
    except (OSError, UnicodeDecodeError) as exc:
        lines.append(
            (
                logging.WARNING,
                f"{path}: cannot read the file ({unreadable_yaml_reason(exc)}); "
                "using defaults and environment",
            )
        )
        return {}, {}, f"{path} (unreadable)"
    try:
        data = yaml.safe_load(text)
    except UNREADABLE_YAML_ERRORS as exc:
        lines.append(
            (
                logging.WARNING,
                f"{path}: not valid YAML ({unreadable_yaml_reason(exc)}); "
                "using defaults and environment",
            )
        )
        return {}, {}, f"{path} (ignored)"
    if data is None:
        data = {}
    if not isinstance(data, dict):
        lines.append(
            (
                logging.WARNING,
                f"{path}: the top level must be a mapping, not "
                f"{type(data).__name__}; using defaults and environment",
            )
        )
        return {}, {}, f"{path} (ignored)"

    values: dict[str, Any] = {}
    tool_rows: dict[str, float] = {}
    for raw_key, value in data.items():
        name = str(raw_key)
        if name in _BOOTSTRAP_ENV:
            lines.append(
                (
                    logging.WARNING,
                    f"{path}: key '{name}' is read only from the environment; "
                    f"set {_BOOTSTRAP_ENV[name]} instead (the file value is ignored)",
                )
            )
        elif name == "tool_timeouts":
            tool_rows = _read_tool_rows(path, value, lines)
        elif name == "ivy_install":
            _read_ivy_install(path, value, values, lines)
        elif name in _FILE_KEYS:
            _accept(path, _KEYS_BY_NAME[name], value, values, lines)
        else:
            hint = _UNKNOWN_KEY_HINTS.get(name, "")
            lines.append(
                (logging.WARNING, f"{path}: unknown key '{name}' ignored{hint}")
            )
    return values, tool_rows, f"{path} applied"


def _accept(
    path: Path,
    key: _Key,
    value: Any,
    values: dict[str, Any],
    lines: list[tuple[int, str]],
) -> None:
    """Validate one file value, keep it in *values*, or warn and drop it."""
    ok, coerced = _coerce_file_value(key, value)
    if not ok:
        lines.append(
            (
                logging.WARNING,
                f"{path}: key '{key.name}' must be {_KIND_LABEL[key.kind]}, got "
                f"{value!r}; using the default",
            )
        )
        return
    if key.floor is not None and coerced is not None and coerced < key.floor:
        lines.append(
            (
                logging.WARNING,
                f"{path}: key '{key.name}' value {coerced!r} is below the floor "
                f"{key.floor:g}; using {key.floor:g}",
            )
        )
        coerced = type(coerced)(key.floor)
    values[key.name] = coerced


def _read_tool_rows(
    path: Path, value: Any, lines: list[tuple[int, str]]
) -> dict[str, float]:
    """Validate the ``tool_timeouts`` map: known tools (or ``default``), numbers."""
    if not isinstance(value, dict):
        lines.append(
            (
                logging.WARNING,
                f"{path}: key 'tool_timeouts' must be a mapping of tool names to "
                f"seconds, got {value!r}; using the built-in table",
            )
        )
        return {}
    rows: dict[str, float] = {}
    for raw_tool, seconds in value.items():
        tool = str(raw_tool)
        if tool != _DEFAULT_ROW and tool not in TOOL_TIMEOUTS:
            lines.append(
                (logging.WARNING, f"{path}: unknown key 'tool_timeouts.{tool}' ignored")
            )
        elif isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
            lines.append(
                (
                    logging.WARNING,
                    f"{path}: key 'tool_timeouts.{tool}' must be a number of "
                    f"seconds, got {seconds!r}; using the built-in row",
                )
            )
        else:
            rows[tool] = float(seconds)
    return rows


def _read_ivy_install(
    path: Path, value: Any, values: dict[str, Any], lines: list[tuple[int, str]]
) -> None:
    """Validate the ``ivy_install`` map into dotted keys in *values*."""
    if not isinstance(value, dict):
        lines.append(
            (
                logging.WARNING,
                f"{path}: key 'ivy_install' must be a mapping, got {value!r}; "
                f"using the defaults",
            )
        )
        return
    for raw_sub, sub_value in value.items():
        sub = str(raw_sub)
        if sub in _IVY_INSTALL_KEYS:
            _accept(path, _KEYS_BY_NAME[f"ivy_install.{sub}"], sub_value, values, lines)
        else:
            lines.append(
                (logging.WARNING, f"{path}: unknown key 'ivy_install.{sub}' ignored")
            )


# Module-level singleton, lazily initialised.
_config: ServerConfig | None = None
# Held only to compare and to store, never while anything is read, built or logged.
# Python can collect garbage wherever something is built, and a lost asyncio task then
# logs. That waits for a log handler, whose lock can be held by a thread that waits for
# the configuration.
_config_lock = threading.RLock()
_config_session_id: str | None = None


def get_config() -> ServerConfig:
    """Return the global :class:`ServerConfig` singleton.

    On first call, loads the file and the environment via
    :meth:`ServerConfig._load`. If ``IVY_SESSION_ID`` changes (e.g. a new Claude
    session starts), the config is rebuilt so a fresh file and fresh environment
    variables are picked up.

    The sources are read before the lock is taken. When two threads load at the
    same time, or a load asks for the configuration again (a log handler can), the
    first one stored is everybody's, and it alone logs its lines. They are logged
    after the lock is released, since a log record can reach
    ``SessionJsonLogHandler.emit``, which calls this function.

    Returns:
        The current configuration.
    """
    global _config, _config_session_id
    current_session = os.environ.get("IVY_SESSION_ID")
    # Fast path: config exists and session unchanged
    if _config is not None and current_session == _config_session_id:
        return _config
    config, lines = ServerConfig._load()
    with _config_lock:
        # Another load may have been first
        if _config is not None and current_session == _config_session_id:
            return _config
        _config = config
        _config_session_id = current_session
    _emit(lines)
    return config


def reset_config() -> None:
    """Reset the singleton so the next :func:`get_config` re-reads the sources.

    Intended for testing only.
    """
    global _config, _config_session_id
    with _config_lock:
        _config = None
        _config_session_id = None


# --- The starting workspace -------------------------------------------------
#
# A string plugin option with a variable beside it is not a key: the loader
# lets an option name beat the variable, and leaves a string unstripped. The
# starting workspace takes the variable first, and both names strip exactly
# the six characters below, as the plugin's own readers do (its
# ``tests/test_plugin_options.py`` holds the three to one table).

STARTING_WORKSPACE_ENV = "IVY_STARTING_WORKSPACE"
STARTING_WORKSPACE_OPTION_ENV = "CLAUDE_PLUGIN_OPTION_STARTING_WORKSPACE"

#: The characters stripped from each end of a value. Spelt out, and not
#: ``str.strip()``'s own set, which also takes a no-break space and an em space.
OUTER_WHITESPACE = " \t\n\r\f\v"


def environment_include_paths() -> List[str]:
    """Return the include paths that the environment names, and no file's.

    Returns:
        The paths of ``IVY_LSP_INCLUDE_PATHS`` as written, read at each call; none when
        it is not set, whatever ``.ivy-lsp.yaml`` says.
    """
    key = _KEYS_BY_NAME["include_paths"]
    return _parse_env(key, os.environ.get(key.env, ""))


def starting_workspace(environ: Mapping[str, str] | None = None) -> tuple[str, str]:
    """The starting workspace a session takes when it has chosen none, and its source.

    Read at each use, from the environment only: ``IVY_STARTING_WORKSPACE``
    decides for one launch, else the plugin option ``starting_workspace``.
    Each value is stripped of :data:`OUTER_WHITESPACE`, and one that is then
    empty is no value; case and inner whitespace are kept. Whether the value
    names a group of the workspace root is the caller's to decide.

    Args:
        environ: The environment to read; the process environment if omitted.

    Returns:
        The value and the name that supplied it (``IVY_STARTING_WORKSPACE`` or
        ``the plugin option starting_workspace``), or ``("", "")`` when
        neither holds a value.
    """
    source = os.environ if environ is None else environ
    for name, label in (
        (STARTING_WORKSPACE_ENV, STARTING_WORKSPACE_ENV),
        (STARTING_WORKSPACE_OPTION_ENV, "the plugin option starting_workspace"),
    ):
        value = source.get(name, "").strip(OUTER_WHITESPACE)
        if value:
            return value, label
    return "", ""
