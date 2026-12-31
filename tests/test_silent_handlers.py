"""No engine source file holds a silent broad handler that is not listed by name here.

A *silent broad handler* is an ``except Exception``, ``except BaseException`` or
bare ``except`` that neither logs at WARNING or above nor raises. This file reads
every Python file that git lists under ``ivy_lsp/`` and ``scripts/`` (see
``tests/helpers/listed_files.py``), and the test files in ``_ALSO_READ``. Each
silent broad handler it finds is in one of two sets:

- ``PINNED``: the handler is exempt by purpose, and the reason is beside it;
- ``WAITING``: a repair is owed. The handler is to warn, narrow or go, and it
  leaves the set in the change that does so. It is no exception to the rule.

Both sets are held to equality with what is found: a new silent handler fails, and
so does an entry whose handler reports, moved or is gone. ``WAITING`` is therefore
only to shrink.

A handler is named ``<file>::<function>#<ordinal>``, never by line. The function is
the dotted chain of the enclosing ``def`` and ``class`` names, or ``<module>``. The
ordinal counts every broad handler of that function, silent or not, in source order.

A handler that only logs at DEBUG is not silent, except in the files of ``STRICT``.
There it must be in ``DEBUG_ONLY`` with the message it logs, and that set is held to
equality too.

The other test files are held to less. A test may catch everything and hand the
exception to an assertion, so there only a broad handler that does nothing at all is
refused, and none is listed as exempt.

``contextlib.suppress(Exception)`` swallows as silently as an empty handler. It is
refused in every file read here, with no list: name what is expected, or write the
handler and report.

The detector is ``tests/_silent_handlers.py``.

Limits. A ``suppress`` that is called by another name is not seen, and neither is a
broad type that reaches a handler or a ``suppress`` through a variable. A handler
counts as reporting if its body holds a WARNING log or a raise anywhere outside a
nested ``def`` or ``class``, even on a branch that never runs. Two handlers of one
function that trade places or bodies keep their names. A new silent handler before a
listed one takes its name, and the message then shows the listed one. What an entry says
beside a handler is prose that nothing checks, the message of a ``DEBUG_ONLY`` entry
apart.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from tests._silent_handlers import (
    broad_handler_sites_in_source,
    broad_handlers_that_do_nothing_in_source,
    broad_suppressions_in_source,
    find_silent_broad_handlers_in_source,
)
from tests.helpers.listed_files import python_files

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parent.parent
_FOLDERS = ("ivy_lsp", "scripts")

#: Test files held to the same rule. The others are held to less.
_ALSO_READ = ("tests/test_index_build_lock.py",)

_SESSION = "ivy_lsp/infra/observability/session.py"
_CORE = "ivy_lsp/infra/observability/core.py"
_EXTRACTOR = "ivy_lsp/core/compilation/extractor.py"
_LOG_HANDLER = "ivy_lsp/lsp/lsp_log_handler.py"
_MONITORING = "ivy_lsp/lsp/ui/monitoring.py"
_PRIVATE_FILES = "ivy_lsp/infra/utils/private_files.py"

#: Silent broad handlers that stay, each mapped to why it is exempt. All are the
#: last resort of the logging subsystem, which has no channel but stderr.
PINNED: dict[str, str] = {
    f"{_SESSION}::SessionJsonLogHandler.emit#1": (
        "reports through the rate-limited, counted line on stderr"
    ),
    f"{_SESSION}::_report_logging_error#1": (
        "stderr itself failed, and no channel is left to report to"
    ),
    f"{_PRIVATE_FILES}::_tell_refusal#1": (
        "stderr itself failed, and the exit path that writes here must not log"
    ),
    "ivy_lsp/core/public_action_probe.py::main#1": (
        "a child with no log: the result line carries the error's last line"
    ),
}

#: Silent broad handlers whose repair is owed, each mapped to what it does today.
WAITING: dict[str, str] = {
    "ivy_lsp/core/analysis/requirement_extractor.py::_text_of#1": (
        "stores the formula's repr"
    ),
    f"{_EXTRACTOR}::_stringify_params#1": "stores the whole parameter as text",
    f"{_EXTRACTOR}::_safe_str#1": "returns '<unprintable>'",
    f"{_CORE}::_log_session_event#1": "drops the session event",
    f"{_CORE}::_mark_wrapped#1": "leaves the object unmarked",
    "ivy_lsp/infra/observability/footprint.py::FootprintSampler.write#1": (
        "drops the footprint row"
    ),
    "ivy_lsp/infra/observability/profile.py::save_active#1": (
        "writes the failure straight to fd 2"
    ),
    f"{_LOG_HANDLER}::LspLogHandler.emit#1": "hands the record to handleError",
    f"{_LOG_HANDLER}::LspLogHandler._show#1": "writes the failure to stderr",
    "ivy_lsp/lsp/navigation/definition.py::register.definition#1": (
        "drops the trace of the request"
    ),
    "ivy_lsp/lsp/navigation/hover.py::register.hover#1": (
        "drops the trace of the request"
    ),
    f"{_MONITORING}::handle_reindex#1": "answers with the failure and stores it",
    f"{_MONITORING}::handle_clear_cache#1": "answers with the failure",
    "ivy_lsp/lsp/viz_suggestions.py::handle_smart_suggestions#1": (
        "drops the pattern hints"
    ),
    "ivy_lsp/mcp/tools/record.py::_row#1": "puts the failure in the act's warnings",
}

_PIPELINE = "ivy_lsp/core/semantic/analysis_pipeline.py"
_MCP_MODEL_BUILDER = "ivy_lsp/mcp/model_builder.py"
_ANALYSIS = "ivy_lsp/mcp/tools/analysis.py"

#: The files where a broad handler that only logs at DEBUG counts as silent.
STRICT = (
    "ivy_lsp/core/adapters/compiler_adapter.py",
    "ivy_lsp/core/adapters/protocols.py",
    "ivy_lsp/core/compilation/compiler_manager.py",
    "ivy_lsp/core/compilation/ir.py",
    "ivy_lsp/core/indexer/deep_indexer.py",
    "ivy_lsp/core/parsing/tiered_extractor.py",
    _PIPELINE,
    "ivy_lsp/infra/observability/handlers.py",
    "ivy_lsp/lsp/bulk_orchestrator.py",
    "ivy_lsp/lsp/index_builder.py",
    "ivy_lsp/lsp/server_setup.py",
    _MCP_MODEL_BUILDER,
    _ANALYSIS,
    "ivy_lsp/mcp/tools/quality.py",
)

#: The broad handlers of the ``STRICT`` files that log at DEBUG only and stay,
#: each mapped to the message it logs.
DEBUG_ONLY: dict[str, str] = {
    # One line per file of the bulk T1/T2 run. The run's summary gives the
    # breakdown by cause, as a WARNING.
    f"{_PIPELINE}::AnalysisPipeline._run_bulk_sequential#1": (
        "Bulk T1/T2 failed for %s: parse_error (T1: %s)"
    ),
    f"{_PIPELINE}::AnalysisPipeline._run_bulk_parallel_t1._t1_task#1": (
        "Bulk T1/T2 failed for %s: parse_error (T1: %s)"
    ),
    f"{_PIPELINE}::AnalysisPipeline._run_bulk_t2#1": (
        "Bulk T1/T2 failed for %s: parse_error (T2-parse: %s)"
    ),
    f"{_PIPELINE}::AnalysisPipeline._run_bulk_t2#2": (
        "Bulk T1/T2 failed for %s: parse_error (T2: %s)"
    ),
    # The model builder's line for one file whose parse raised.
    f"{_MCP_MODEL_BUILDER}::build_requirement_graph#3": "Parse raised for %s",
    f"{_ANALYSIS}::refresh_workspace_files_after_build#1": "Staging refresh failed",
}

_SETS = {"PINNED": PINNED, "WAITING": WAITING, "DEBUG_ONLY": DEBUG_ONLY}


@dataclass
class _Reading:
    """What one pass over the source files found."""

    #: Each file read, relative to the root, mapped to its text.
    sources: dict[str, str] = field(default_factory=dict)
    #: Each silent broad handler's name, mapped to its line for messages.
    silent: dict[str, int] = field(default_factory=dict)
    #: The same for the handlers of the ``STRICT`` files that log at DEBUG only.
    debug_only: dict[str, int] = field(default_factory=dict)


def _silent_in(relative: str, source: str, **options) -> dict[str, int]:
    return {
        f"{relative}::{site.function}#{site.ordinal}": site.line
        for site in broad_handler_sites_in_source(source, filename=relative, **options)
        if site.silent
    }


@pytest.fixture(scope="module")
def reading() -> _Reading:
    """Read every listed source file once for the module."""
    read = _Reading()
    also_read = [path for path in map(Path, _ALSO_READ) if (_ROOT / path).is_file()]
    for path in [*python_files(_ROOT, _FOLDERS), *also_read]:
        relative = path.as_posix()
        source = (_ROOT / path).read_text(encoding="utf-8")
        read.sources[relative] = source
        silent = _silent_in(relative, source)
        read.silent.update(silent)
        if relative in STRICT:
            strict = _silent_in(relative, source, strict_debug=True)
            read.debug_only.update(
                {name: line for name, line in strict.items() if name not in silent}
            )
    return read


# --- the rule -----------------------------------------------------------------


def _unlisted(found: dict[str, int], *listed: dict[str, str]) -> list[str]:
    return [
        f"{name.split('::')[0]}:{line}, in {name.split('::')[1]}"
        for name, line in sorted(found.items())
        if not any(name in entries for entries in listed)
    ]


def test_every_silent_broad_handler_is_listed(reading: _Reading) -> None:
    unlisted = _unlisted(reading.silent, PINNED, WAITING)
    assert not unlisted, (
        "these broad handlers hide the failure they catch; make each one log at "
        "WARNING or above, raise, or catch only the errors it expects:\n"
        + "\n".join(unlisted)
    )


def test_a_debug_only_handler_of_a_strict_file_is_listed(reading: _Reading) -> None:
    unlisted = _unlisted(reading.debug_only, DEBUG_ONLY)
    assert not unlisted, (
        "these broad handlers log at DEBUG only, in a file where that counts as "
        "silent; make each one log at WARNING or above, or raise:\n"
        + "\n".join(unlisted)
    )


def test_no_entry_is_stale(reading: _Reading) -> None:
    stale = [
        f"{name}: listed in {title}"
        for title, found in (
            ("PINNED", reading.silent),
            ("WAITING", reading.silent),
            ("DEBUG_ONLY", reading.debug_only),
        )
        for name in _SETS[title]
        if name not in found
    ]
    assert not stale, (
        "no such handler is there now: it reports, it is gone, or it moved to "
        "another function or place. Remove the entry, or rename it to where the "
        "handler now is:\n" + "\n".join(stale)
    )


def test_a_debug_only_handler_logs_the_message_of_its_entry(reading: _Reading) -> None:
    other = [
        name
        for name, message in DEBUG_ONLY.items()
        if name
        in _silent_in(
            name.split("::")[0],
            reading.sources[name.split("::")[0]],
            strict_debug=True,
            exempt_debug_messages=(message,),
        )
    ]
    assert not other, "these handlers log another message:\n" + "\n".join(other)


def test_a_handler_is_in_one_set_and_its_entry_says_something() -> None:
    assert not set(PINNED) & set(WAITING)
    for title, entries in _SETS.items():
        blank = [name for name, text in entries.items() if not text.strip()]
        assert not blank, f"{title}: nothing is written beside {blank}"


def test_both_folders_and_every_named_file_are_read(reading: _Reading) -> None:
    assert {name.split("/")[0] for name in reading.sources} >= set(_FOLDERS)
    missing = [name for name in STRICT + _ALSO_READ if name not in reading.sources]
    assert not missing, (
        "STRICT or _ALSO_READ names files that are not read; correct the path, or "
        "remove it if the file is gone:\n" + "\n".join(missing)
    )


def test_no_test_file_has_a_broad_handler_that_does_nothing() -> None:
    """The test would go on, and could pass, after the failure it is there to show."""
    found = [
        f"{path}:{line}"
        for path in python_files(_ROOT, ("tests",))
        for line in broad_handlers_that_do_nothing_in_source(
            (_ROOT / path).read_text(encoding="utf-8"), str(path)
        )
    ]
    assert not found, (
        "these handlers of a test drop whatever they catch; let it raise, or keep it "
        "and assert on it:\n" + "\n".join(found)
    )


def test_no_file_suppresses_every_exception(reading: _Reading) -> None:
    tests = {
        path.as_posix(): (_ROOT / path).read_text(encoding="utf-8")
        for path in python_files(_ROOT, ("tests",))
    }
    found = [
        f"{name}:{line}"
        for name, source in sorted({**reading.sources, **tests}.items())
        for line in broad_suppressions_in_source(source, name)
    ]
    assert not found, (
        "these calls swallow every exception; name the ones that are expected, or "
        "catch and report:\n" + "\n".join(found)
    )


def test_a_suppression_is_broad_when_it_names_a_type_that_holds_every_error() -> None:
    source = (
        "with contextlib.suppress(Exception): pass\n"
        "with suppress(OSError, BaseException): pass\n"
        "with suppress(OSError, ValueError): pass\n"
        "log.info(Exception)\n"
    )
    assert sorted(broad_suppressions_in_source(source)) == [1, 2]


@pytest.mark.parametrize("body", ["pass", "...", "return", "break", "'expected'"])
def test_a_handler_of_a_function_does_nothing_with_such_a_body(body: str) -> None:
    source = (
        "def f():\n"
        "    for path in paths:\n"
        "        try:\n"
        "            read(path)\n"
        "        except Exception:\n"
        f"            {body}\n"
    )
    assert broad_handlers_that_do_nothing_in_source(source) == [5]


def test_a_broad_handler_does_nothing_when_it_only_passes_or_goes_on() -> None:
    """One that does something with it, or that expects a named one, is left alone."""
    source = (
        "for path in paths:\n"
        "    try:\n"
        "        read(path)\n"
        "    except Exception:\n"
        "        continue\n"
        "    try:\n"
        "        read(path)\n"
        "    except:\n"
        "        pass\n"
        "    try:\n"
        "        read(path)\n"
        "    except OSError:\n"
        "        pass\n"
        "    try:\n"
        "        read(path)\n"
        "    except Exception as exc:\n"
        "        errors.append(exc)\n"
        "    try:\n"
        "        read(path)\n"
        "    except Exception:\n"
        "        failed += 1\n"
        "        continue\n"
    )
    assert broad_handlers_that_do_nothing_in_source(source) == [4, 8]


# --- how a handler is named ---------------------------------------------------


def test_a_handler_is_named_by_its_innermost_function_and_its_place_in_it() -> None:
    """A method carries its class, a nested def its parent; order is source order."""
    source = (
        "try:\n"
        "    setup()\n"
        "except Exception:\n"
        "    pass\n"
        "class Recorder:\n"
        "    def end(self):\n"
        "        try:\n"
        "            write()\n"
        "        except Exception:\n"
        "            pass\n"
        "        try:\n"
        "            flush()\n"
        "        except BaseException:\n"
        "            pass\n"
        "def outer():\n"
        "    async def inner():\n"
        "        try:\n"
        "            work()\n"
        "        except:\n"
        "            pass\n"
    )
    sites = broad_handler_sites_in_source(source)
    assert [(site.function, site.ordinal, site.line) for site in sites] == [
        ("<module>", 1, 3),
        ("Recorder.end", 1, 9),
        ("Recorder.end", 2, 13),
        ("outer.inner", 1, 19),
    ]


_TWO_HANDLERS = """
def f():
    try:
        a()
    except Exception:
        logger.debug("a failed")
    try:
        b()
    except Exception:
        pass
"""


@pytest.mark.parametrize(
    ("options", "silent"),
    [
        ({}, [False, True]),
        ({"strict_debug": True}, [True, True]),
        (
            {"strict_debug": True, "exempt_debug_messages": ("a failed",)},
            [False, True],
        ),
    ],
)
def test_a_handler_that_reports_is_counted_and_both_readings_agree(
    options: dict, silent: list[bool]
) -> None:
    """The second handler stays second, and the finder names the same silent lines."""
    sites = broad_handler_sites_in_source(_TWO_HANDLERS, **options)
    assert [(site.ordinal, site.silent) for site in sites] == [
        (1, silent[0]),
        (2, silent[1]),
    ]
    found = find_silent_broad_handlers_in_source(_TWO_HANDLERS, **options)
    assert [line for line, _reason in found] == [s.line for s in sites if s.silent]


# --- which files are read -----------------------------------------------------


def test_git_lists_a_new_file_and_leaves_out_an_ignored_or_deleted_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new module counts before it is staged, whatever ``GIT_DIR`` a hook sets."""
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name)
    (tmp_path / "src").mkdir()
    (tmp_path / ".gitignore").write_text("ignored.py\n")
    for name in ("new.py", "ignored.py", "deleted.py"):
        (tmp_path / "src" / name).write_text("")
    for command in (["init", "-q"], ["add", "src/deleted.py"]):
        subprocess.run(["git", *command], cwd=tmp_path, check=True)
    (tmp_path / "src" / "deleted.py").unlink()
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "no-such-repository"))

    assert python_files(tmp_path, ("src",)) == [Path("src/new.py")]


def test_a_folder_that_git_lists_nothing_of_is_walked(tmp_path: Path) -> None:
    """An export of the sources, outside any checkout, is read too."""
    (tmp_path / "src" / "deep").mkdir(parents=True)
    (tmp_path / "src" / ".hidden").mkdir()
    for name in ("a.py", "deep/b.py", ".hidden/c.py", "notes.md"):
        (tmp_path / "src" / name).write_text("")
    assert python_files(tmp_path, ("src",)) == [
        Path("src/a.py"),
        Path("src/deep/b.py"),
    ]


def test_a_folder_without_a_python_file_is_refused(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    with pytest.raises(AssertionError, match="no Python file to read under src"):
        python_files(tmp_path, ("src",))
