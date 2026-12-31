"""Shared parsers for Ivy tool output, error formatting, and file discovery.

Handles output from ivy_check, ivyc, and ivy_show, including IvyError
tracebacks and C++ compiler errors.  Also provides error formatting for
Ivy parser error objects and tuples, plus workspace file discovery.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, Iterable, List

from ivy_lsp.infra.utils.folder_exclusion import searched_folders

# How a traceback is read lives with the outcome contract, which needs it too and,
# as the plugin holds a copy of that file, may import nothing of the engine.
from ivy_lsp.mcp.outcome import last_exception, traceback_ends

# Standard ivy_check format: file.ivy:42: error: message
_IVY_CHECK_LINE = re.compile(r"(.*?):(\d+):\s*(error|warning):\s*(.*)")

# IvyError traceback format: ivy.ivy_utils.IvyError: file.ivy: line 42: error: msg
# Also handles the variant without explicit severity keyword.
_IVY_ERROR_LINE = re.compile(
    r"ivy\.ivy_utils\.IvyError:\s*(.*?):\s*line\s+(\d+):\s*(?:(error|warning):\s*)?(.*)"
)

# Verbose ivy_check format: file.ivy: line 42: error: message
# Produced by ivy_check when run with absolute paths in MCP staging mode.
_IVY_CHECK_LINE_VERBOSE = re.compile(
    r"(.*?):\s*line\s+(\d+):\s*(error|warning):\s*(.*)"
)

# Syntax errors and repeated declarations: file.ivy(42): error: message
_IVY_BRACKETED_LINE = re.compile(r"(.*?)\((\d+)\):\s*(error|warning):\s*(.*)")

# Errors with no line, such as an unclosed block: file.ivy: error: message
# The line must start with a model's name: a linker and a compiler driver print
# "clang: error: message", which is no error of the model.
_IVY_LINELESS_ERROR = re.compile(r"((?:[^:]+\.ivy: )*[^:]+\.ivy):\s*error:\s*(.*)")

# C++ compiler format: file.cpp:42:10: error: undeclared identifier
# Requires the column number (line:col:) to distinguish from ivy_check format.
# Handles gcc/clang output and "fatal error" severity.
_CPP_ERROR_LINE = re.compile(
    r"(.*?\.\w+):(\d+):\d+:\s*(error|warning|fatal error):\s*(.*)"
)

# Python traceback final exception line: FileNotFoundError: [Errno 2] No such file
# Matches the last line of a Python traceback (the actual exception), and the same
# line with no traceback before it. A class defined inside a function has
# ``<locals>`` in its name.
_PYTHON_EXCEPTION_LINE = re.compile(
    r"^(\w+(?:\.(?:<locals>|\w+))*(?:Error|Exception|Warning|Exit))\s*:\s*(.*)"
)

# ivy_check structured output: isolate headers, section types, action contexts,
# check results
_ISOLATE_HEADER = re.compile(r"^Isolate\s+(.+?)\s*:$")
# ivy-pattern-exempt: out of charter (ticket 02 D12) — this parses `ivy_check`'s
# *stdout prose*, not Ivy source. "in action X when called from Y:" is a sentence
# the tool prints; no canonical declaration pattern could match it, and the two
# families are structurally incompatible (this one is unanchored English, the
# canonical ones are line-anchored declarations).
_ACTION_CONTEXT = re.compile(r"^in action\s+(.+?)\s+when called from\s+(.+?)\s*:$")
_CHECK_RESULT = re.compile(
    r"^([\w./-]+\.ivy):\s*line\s+(\d+):\s*(.+?)\s+\.\.\.\s*(PASS|FAIL)$"
)
_SECTION_TYPES: Dict[str, str] = {
    "The following properties are to be checked:": "property",
    "The following program assertions are treated as guarantees:": "guarantee",
    # Inductive-invariant checks. The init header has no trailing colon.
    "Initialization must establish the invariant": "invariant_init",
    "The following set of external actions must preserve the invariant:": (
        "invariant_preservation"
    ),
}
# Ivy prints this obligation's verdict on the header line itself, with no
# file/line location.
_INITIALIZER_ASSERTION = re.compile(
    r"^Any assertions in initializers must be checked\s+\.\.\.\s*(PASS|FAIL)$"
)
# Under the preservation header, each exported action is printed as
# ``pretty_lineno(action) + name``: "(internal) " for a synthesised action,
# "<file>: line N: " when it carries a location. Its checks follow it.
_PRESERVATION_ACTION = re.compile(
    r"^(?:\(internal\)\s*|[\w./-]+\.ivy:\s*line\s+\d+:\s*)(\S+)$"
)


def _last_file_named(printed: str) -> str:
    """The file an Ivy error is in, when more than one name stands before it.

    Ivy puts the checked file before an error that names its own file already:
    ``outer.ivy: inner.ivy: line 3: error: message``, or the same name twice.
    """
    return printed.rsplit(".ivy: ", 1)[-1].strip()


def parse_ivy_output(output: str) -> List[Dict[str, Any]]:
    """Parse any Ivy tool output into structured diagnostics.

    Handles these formats:
    1. Standard ivy_check: ``file.ivy:42: error: message``
    2. Verbose ivy_check: ``file.ivy: line 42: error: message``
    3. Syntax errors and repeated declarations: ``file.ivy(42): error: message``
    4. Ivy errors with no line: ``file.ivy: error: message``, with line 0
    5. IvyError traceback: ``ivy.ivy_utils.IvyError: file.ivy: line 42: error: message``
    6. C++ compiler: ``file.cpp:42:10: error: message``
    7. Python exception: ``FileNotFoundError: message``, with no file and line 0.
       After a traceback the class may have any name; one with no message gives no
       diagnostic

    Ivy may put the checked file before the file of the error (``outer.ivy:
    inner.ivy: line 3: error: message``): the last one named is the file.

    Each result dict has keys: file, line, severity, message, source.
    The ``source`` field indicates the error origin (``"ivy_check"``,
    ``"ivy_error"``, ``"cpp_compiler"``, or ``"python_exception"``).

    Deduplicates entries that share the same file, line, and message.
    """
    results: List[Dict[str, Any]] = []
    seen: set[tuple[str, int, str]] = set()
    lines = output.splitlines()
    ends = traceback_ends(lines)

    for index, raw_line in enumerate(lines):
        diag: Dict[str, Any] | None = None

        # Try IvyError traceback format first (most specific prefix)
        m = _IVY_ERROR_LINE.search(raw_line)
        if m:
            severity = m.group(3) or "error"
            diag = {
                "file": _last_file_named(m.group(1)),
                "line": int(m.group(2)),
                "severity": severity,
                "message": m.group(4).strip(),
                "source": "ivy_error",
            }
        else:
            # Try C++ compiler format (requires line:col:, more specific)
            m = _CPP_ERROR_LINE.match(raw_line)
            if m:
                severity = "error" if m.group(3) == "fatal error" else m.group(3)
                diag = {
                    "file": m.group(1),
                    "line": int(m.group(2)),
                    "severity": severity,
                    "message": m.group(4),
                    "source": "cpp_compiler",
                }
            else:
                # Try verbose ivy_check format: "file: line N: error: msg"
                m = _IVY_CHECK_LINE_VERBOSE.match(raw_line)
                if m:
                    diag = {
                        "file": _last_file_named(m.group(1)),
                        "line": int(m.group(2)),
                        "severity": m.group(3),
                        "message": m.group(4).strip(),
                        "source": "ivy_check",
                    }
                else:
                    # Fall back to standard ivy_check format (file:line: severity:),
                    # then to the bracketed one (file(line): severity:)
                    m = _IVY_CHECK_LINE.match(raw_line) or _IVY_BRACKETED_LINE.match(
                        raw_line
                    )
                    if m:
                        diag = {
                            "file": _last_file_named(m.group(1)),
                            "line": int(m.group(2)),
                            "severity": m.group(3),
                            "message": m.group(4),
                            "source": "ivy_check",
                        }
                    elif m := _IVY_LINELESS_ERROR.match(raw_line):
                        diag = {
                            "file": _last_file_named(m.group(1)),
                            "line": 0,
                            "severity": "error",
                            "message": m.group(2).strip(),
                            "source": "ivy_check",
                        }

        # Try Python exception line (e.g. FileNotFoundError: ...)
        if diag is None:
            m = _PYTHON_EXCEPTION_LINE.match(raw_line.strip()) or ends.get(index)
            if m and m.group(2):
                diag = {
                    "file": "",
                    "line": 0,
                    "severity": "error",
                    "message": f"{m.group(1)}: {m.group(2)}",
                    "source": "python_exception",
                }

        if diag is not None:
            key = (diag["file"], diag["line"], diag["message"])
            if key not in seen:
                seen.add(key)
                results.append(diag)

    return results


def parse_check_results(output: str) -> Dict[str, Any]:
    """Parse ivy_check PASS/FAIL verification results into structured data.

    Scans output line by line, tracking the current isolate, section type,
    and action context. Emits a check entry for each line ending in
    ``... PASS`` or ``... FAIL`` inside a tracked section. Skips
    ``[assumed]`` lines. Tracked sections and their check types:

    - ``property``: "The following properties are to be checked:"
    - ``guarantee``: "The following program assertions are treated as
      guarantees:" (action context from "in action X when called from Y:")
    - ``invariant_init``: "Initialization must establish the invariant"
    - ``invariant_preservation``: "The following set of external actions
      must preserve the invariant:" (action context is the action name
      line printed above each group of checks, e.g. ``ext:flip``)
    - ``initializer_assertion``: "Any assertions in initializers must be
      checked ... PASS|FAIL", a single check with no location (recorded
      with ``file`` "" and ``line`` 0)

    Any other "The following ..." header ends tracking until the next
    tracked header.

    Args:
        output: Raw ivy_check stdout.

    Returns:
        Dict with keys: total, passed, failed, isolate_summary, failed_checks.
    """
    current_isolate: str | None = None
    current_type: str | None = None
    current_action: str | None = None

    isolate_data: Dict[str, Dict[str, Any]] = {}
    fail_groups: Dict[tuple[str, str | None], List[Dict[str, Any]]] = {}

    total = 0
    passed = 0
    failed = 0

    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        # Isolate header resets section and action context
        m = _ISOLATE_HEADER.match(line)
        if m:
            current_isolate = m.group(1)
            current_type = None
            current_action = None
            if current_isolate not in isolate_data:
                isolate_data[current_isolate] = {
                    "passed": 0,
                    "failed": 0,
                    "by_type": {},
                }
            continue

        # Tracked section header (properties / guarantees)
        matched_section = False
        for header, check_type in _SECTION_TYPES.items():
            if line == header:
                current_type = check_type
                current_action = None
                matched_section = True
                break
        if matched_section:
            continue

        # Non-tracked section header (implementations, monitors, etc.)
        if line.startswith("The following"):
            current_type = None
            current_action = None
            continue

        # Action context within a section
        m = _ACTION_CONTEXT.match(line)
        if m:
            current_action = f"{m.group(1)} when called from {m.group(2)}"
            continue

        if current_isolate is None:
            continue

        # Initializer assertions: header and verdict on one line, no location
        m = _INITIALIZER_ASSERTION.match(line)
        if m:
            current_type = "initializer_assertion"
            current_action = None
            file_name, line_no, result_str = "", 0, m.group(1)
        elif current_type is None:
            continue
        else:
            # PASS/FAIL check result (only inside a tracked section)
            m = _CHECK_RESULT.match(line)
            if not m:
                # Action name line heading a group of preservation checks
                if current_type == "invariant_preservation":
                    m = _PRESERVATION_ACTION.match(line)
                    if m:
                        current_action = m.group(1)
                continue
            file_name, line_no, result_str = m.group(1), int(m.group(2)), m.group(4)

        total += 1

        iso = isolate_data[current_isolate]
        if current_type not in iso["by_type"]:
            iso["by_type"][current_type] = {"passed": 0, "failed": 0}

        if result_str == "PASS":
            passed += 1
            iso["passed"] += 1
            iso["by_type"][current_type]["passed"] += 1
        else:
            failed += 1
            iso["failed"] += 1
            iso["by_type"][current_type]["failed"] += 1

            key = (current_isolate, current_action)
            if key not in fail_groups:
                fail_groups[key] = []
            fail_groups[key].append(
                {
                    "file": file_name,
                    "line": line_no,
                    "type": current_type,
                    "result": "FAIL",
                }
            )

    isolate_summary = [{"name": name, **data} for name, data in isolate_data.items()]
    failed_checks = [
        {
            "isolate": iso,
            "action_context": action,
            "checks": checks,
        }
        for (iso, action), checks in fail_groups.items()
    ]

    return {
        "total": total,
        "passed": passed,
        "failed": failed,
        "isolate_summary": isolate_summary,
        "failed_checks": failed_checks,
    }


def extract_error_summary(
    raw_output: str,
    diagnostics: List[Dict[str, Any]] | None = None,
    check_results: Dict[str, Any] | None = None,
) -> str:
    """Extract a human-readable one-liner error summary.

    Priority:
    1. Check result failures (structured verification outcome)
    2. First error diagnostic formatted as ``file:line: message``, as
       ``file: message`` when the error has a file and no line, or as its
       message alone when it has no file
    3. First non-error diagnostic (e.g. warning) if no errors exist
    4. All checks passed (positive confirmation when checks ran)
    5. Last non-empty line of raw output (fallback when no diagnostics)
    6. Empty string if no output at all
    """
    # Priority 1: check failures
    if check_results and check_results.get("failed", 0) > 0:
        total = check_results["total"]
        failed_count = check_results["failed"]

        failed_isolates = [
            iso for iso in check_results["isolate_summary"] if iso["failed"] > 0
        ]

        # Collect failure counts per check type
        type_counts: Dict[str, int] = {}
        for iso in failed_isolates:
            for ctype, counts in iso["by_type"].items():
                if counts["failed"] > 0:
                    type_counts[ctype] = type_counts.get(ctype, 0) + counts["failed"]

        # Format type description
        if len(type_counts) == 1:
            ctype = next(iter(type_counts))
            plural = "properties" if ctype == "property" else f"{ctype}s"
            type_desc = f"all {plural}"
        else:
            parts = [
                f"{count} {'properties' if ctype == 'property' else ctype + 's'}"
                for ctype, count in sorted(type_counts.items())
            ]
            type_desc = ", ".join(parts)

        # Format isolate description
        if len(failed_isolates) == 1:
            iso_desc = f"in Isolate {failed_isolates[0]['name']}"
        else:
            iso_parts = [
                f"{iso['name']}: {iso['failed']}"
                for iso in sorted(failed_isolates, key=lambda x: -x["failed"])
            ]
            iso_desc = (
                f"across {len(failed_isolates)} isolates " f"({', '.join(iso_parts)})"
            )

        return f"{failed_count}/{total} checks failed ({type_desc}) {iso_desc}"

    # Priority 2-3: error/warning diagnostics
    if diagnostics:
        errors = [d for d in diagnostics if d.get("severity") == "error"]
        d = errors[0] if errors else diagnostics[0]
        if not d["file"]:
            return str(d["message"])
        if not d["line"]:
            return f"{d['file']}: {d['message']}"
        return f"{d['file']}:{d['line']}: {d['message']}"

    # Priority 4: all checks passed
    if (
        check_results
        and check_results.get("total", 0) > 0
        and check_results.get("failed", 0) == 0
    ):
        total = check_results["total"]
        n_isolates = len(check_results["isolate_summary"])
        return f"{total}/{total} checks passed across {n_isolates} isolates"

    # The exception of a Python traceback, or as a fallback the last non-empty line
    return last_exception(raw_output) or last_nonempty_line(raw_output)


def last_nonempty_line(text: str) -> str:
    """The last line of *text* with anything on it, stripped, or the empty string.

    Args:
        text: A run's output.

    Returns:
        The line.
    """
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


def _format_location_chain(loc: Any) -> str:
    """Flatten a nested location tuple into a readable chain.

    Ivy's parser stores include-chain locations as nested tuples:
    ``(file, line, (included_file, included_line, (...)))``

    Returns a string like ``"quic_shim.ivy:47 -> quic_protection.ivy:13"``.
    """
    parts: List[str] = []
    current = loc
    while isinstance(current, tuple) and len(current) >= 2:
        fname = current[0]
        lineno = current[1]
        if isinstance(fname, str) and isinstance(lineno, int):
            parts.append(f"{os.path.basename(fname)}:{lineno}")
        current = current[2] if len(current) > 2 else None
    return " -> ".join(parts) if parts else str(loc)


def format_ivy_error(error: Any, with_location: bool = True) -> str:
    """Format a single Ivy parse error for human consumption.

    Handles four cases:

    1. **Error objects** with ``.msg`` attribute (IvyError instances):
       returns the message directly.
    2. **PLY parser tuples** shaped as ``(line, token, message)`` where
       line is an int — typically LALR syntax errors — or Ivy's
       ``ParseError`` carrying those as its ``.args``. A ``ParseError``
       with no line (``(None, None, 'unexpected end of input')``) gives
       its message.
    3. **Raw tuples** from Ivy's parser error_list, shaped as
       ``(symbol_name, location1, location2, ...)``, where each
       location is either ``None`` or a nested ``(file, line, ...)``
       tuple representing an include chain.
    4. **Anything else** (strings, generic exceptions): ``str(error)``.

    Args:
        error: The parse error, in any of the shapes above.
        with_location: For case 2, prefix the file (or ``line N``) and
            line. A caller that already places the message at that line,
            such as an LSP diagnostic, passes ``False``.

    Returns:
        The formatted message.
    """
    # Case 1: Ivy error objects with structured attributes
    if hasattr(error, "msg"):
        return str(error.msg)

    # Case 2: PLY parser error tuples or ParseError objects with .args
    args = error if isinstance(error, tuple) else getattr(error, "args", None)
    if (
        not isinstance(error, tuple)
        and isinstance(args, tuple)
        and len(args) == 3
        and args[0] is None
        and isinstance(args[2], str)
    ):
        return args[2]
    if isinstance(args, tuple) and len(args) >= 2 and isinstance(args[0], int):
        line = args[0]
        token = args[1] if len(args) > 1 else "?"
        msg = args[2] if len(args) > 2 else "parse error"
        if not with_location:
            return f"{msg} (unexpected token '{token}')"
        # A syntax error inside an `include` is reported against every file
        # that includes it, so the line number alone is ambiguous -- name the
        # file the error actually came from when the object carries it.
        filename = getattr(error, "filename", None)
        if filename:
            return (
                f"{os.path.basename(str(filename))}:{line}: "
                f"{msg} (unexpected token '{token}')"
            )
        return f"line {line}: {msg} (unexpected token '{token}')"

    # Case 3: Raw parser tuples — (symbol_name, loc1, loc2, ...)
    if isinstance(error, tuple) and len(error) >= 1 and isinstance(error[0], str):
        symbol = error[0]
        locations = error[1:]
        non_none = [loc for loc in locations if loc is not None]

        if not non_none:
            return f"Unresolved '{symbol}'"

        formatted = [_format_location_chain(loc) for loc in non_none]
        if len(non_none) >= 2:
            return f"Duplicate '{symbol}': {', '.join(formatted)}"
        return f"Conflict '{symbol}': {formatted[0]}"

    # Case 4: fallback
    return str(error)


def format_ivy_errors(errors: List[Any]) -> str:
    """Format a list of parse errors into a compact summary.

    For small lists (<=10), returns each error formatted individually.
    For large lists, groups by category (duplicates vs unresolved) with
    counts and sample symbol names.
    """
    if not errors:
        return "(none)"

    if len(errors) <= 10:
        return "; ".join(format_ivy_error(e) for e in errors)

    # Group large error lists by category
    duplicates: List[str] = []
    unresolved: List[str] = []
    other: List[str] = []

    for err in errors:
        if isinstance(err, tuple) and len(err) >= 1 and isinstance(err[0], str):
            locs = err[1:]
            non_none = [loc for loc in locs if loc is not None]
            if not non_none:
                unresolved.append(err[0])
            elif len(non_none) >= 2:
                duplicates.append(err[0])
            else:
                other.append(err[0])
        else:
            other.append(format_ivy_error(err))

    parts: List[str] = []
    _MAX_SAMPLES = 5

    if duplicates:
        samples = ", ".join(duplicates[:_MAX_SAMPLES])
        suffix = ", ..." if len(duplicates) > _MAX_SAMPLES else ""
        parts.append(f"{len(duplicates)} duplicate symbols ({samples}{suffix})")
    if unresolved:
        samples = ", ".join(unresolved[:_MAX_SAMPLES])
        suffix = ", ..." if len(unresolved) > _MAX_SAMPLES else ""
        parts.append(f"{len(unresolved)} unresolved ({samples}{suffix})")
    if other:
        samples = ", ".join(other[:_MAX_SAMPLES])
        suffix = ", ..." if len(other) > _MAX_SAMPLES else ""
        parts.append(f"{len(other)} other ({samples}{suffix})")

    return f"{len(errors)} errors — " + "; ".join(parts)


def find_ivy_files(root: str, exclude_paths: Iterable[str] = ()) -> list[str]:
    """Walk *root* and return relative paths to all .ivy files, sorted.

    Args:
        root: Directory to walk.
        exclude_paths: Folders the project excludes, relative to *root* or absolute.
            The folder names every search skips are left out as well.
    """
    excluded = [os.path.join(root, path) for path in exclude_paths if path]
    return sorted(
        os.path.relpath(os.path.join(folder, name), root)
        for folder, names in searched_folders(root, excluded)
        for name in names
        if name.endswith(".ivy")
    )
