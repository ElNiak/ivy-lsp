"""Tests for shared ivy_check output parser and unified error extraction."""

import pytest

from ivy_lsp.infra.utils.ivy_output import (
    extract_error_summary,
    find_ivy_files,
    format_ivy_error,
    format_ivy_errors,
    parse_check_results,
    parse_ivy_output,
)


def test_parse_warning_line():
    output = "model.ivy:42: warning: unused variable"
    result = parse_ivy_output(output)
    assert result[0]["severity"] == "warning"
    assert result[0]["line"] == 42


def test_parse_multiline_output():
    output = (
        "Checking test.ivy...\n"
        "test.ivy:5: error: undeclared\n"
        "test.ivy:12: warning: shadowed\n"
        "OK\n"
    )
    result = parse_ivy_output(output)
    assert len(result) == 2


def test_parse_file_with_colons_in_path():
    output = "C:\\Users\\dev\\test.ivy:5: error: bad type"
    result = parse_ivy_output(output)
    assert len(result) == 1
    assert result[0]["file"] == "C:\\Users\\dev\\test.ivy"
    assert result[0]["line"] == 5


def test_find_ivy_files(tmp_path):
    (tmp_path / "a.ivy").touch()
    (tmp_path / "subdir").mkdir()
    (tmp_path / "subdir" / "b.ivy").touch()
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "c.ivy").touch()

    found = find_ivy_files(str(tmp_path))
    assert "a.ivy" in found
    assert any("b.ivy" in f for f in found)
    assert not any(".git" in f for f in found)
    assert found == sorted(found)


# --- parse_ivy_output tests ---


def test_parse_ivy_output_standard_format():
    """Standard ivy_check format is parsed with source='ivy_check'."""
    output = "test.ivy:10: error: type mismatch"
    result = parse_ivy_output(output)
    assert len(result) == 1
    assert result[0] == {
        "file": "test.ivy",
        "line": 10,
        "severity": "error",
        "message": "type mismatch",
        "source": "ivy_check",
    }


def test_parse_ivy_output_ivy_error_traceback():
    """IvyError traceback format is extracted with source='ivy_error'."""
    output = (
        "ivy.ivy_utils.IvyError: "
        "/tmp/quic_client_test_tp_error.ivy: line 51: "
        "error: cannot convert argument of type milliseconds to microseconds"
    )
    result = parse_ivy_output(output)
    assert len(result) == 1
    assert result[0]["file"] == "/tmp/quic_client_test_tp_error.ivy"
    assert result[0]["line"] == 51
    assert result[0]["severity"] == "error"
    assert "milliseconds to microseconds" in result[0]["message"]
    assert result[0]["source"] == "ivy_error"


def test_parse_ivy_output_ivy_error_without_severity():
    """IvyError without explicit severity keyword defaults to 'error'."""
    output = "ivy.ivy_utils.IvyError: model.ivy: line 10: " "undeclared: variable x"
    result = parse_ivy_output(output)
    assert len(result) == 1
    assert result[0]["severity"] == "error"
    assert result[0]["message"] == "undeclared: variable x"


def test_parse_ivy_output_cpp_compiler_error():
    """C++ compiler error format is parsed with source='cpp_compiler'."""
    output = "/tmp/ivy_gen/test.cpp:42:10: error: undeclared identifier 'conn'"
    result = parse_ivy_output(output)
    assert len(result) == 1
    assert result[0]["file"] == "/tmp/ivy_gen/test.cpp"
    assert result[0]["line"] == 42
    assert result[0]["severity"] == "error"
    assert "undeclared identifier" in result[0]["message"]
    assert result[0]["source"] == "cpp_compiler"


def test_parse_ivy_output_cpp_fatal_error():
    """C++ 'fatal error' is normalized to 'error'."""
    output = "/usr/include/missing.h:1:10: fatal error: file not found"
    result = parse_ivy_output(output)
    assert len(result) == 1
    assert result[0]["severity"] == "error"


def test_parse_ivy_output_mixed_formats():
    """Multiple error formats in one output are all captured."""
    output = (
        "Traceback (most recent call last):\n"
        "  File ivy_compiler.py line 52\n"
        "ivy.ivy_utils.IvyError: model.ivy: line 10: error: type mismatch\n"
        "  some other traceback line\n"
        "/tmp/gen.cpp:99:5: warning: unused variable 'x'\n"
    )
    result = parse_ivy_output(output)
    assert len(result) == 2
    sources = {d["source"] for d in result}
    assert "ivy_error" in sources
    assert "cpp_compiler" in sources


def test_parse_ivy_output_deduplicates():
    """Same file+line+message from different formats is reported once."""
    output = (
        "model.ivy:10: error: type mismatch\n"
        "ivy.ivy_utils.IvyError: model.ivy: line 10: error: type mismatch\n"
    )
    result = parse_ivy_output(output)
    # Should not have duplicates
    assert len(result) == 1


def test_parse_ivy_output_empty():
    """Empty output returns empty list."""
    assert parse_ivy_output("") == []


def test_parse_ivy_output_no_errors():
    """Output with no error lines returns empty list."""
    output = "Checking model.ivy...\nOK\n"
    assert parse_ivy_output(output) == []


def test_parse_ivy_output_full_traceback():
    """Real-world full traceback extracts the IvyError at the bottom."""
    output = (
        "Traceback (most recent call last):\n"
        '  File "ivy_compiler.py", line 66, in other_thing\n'
        "    return self.clone([a.compile() for a in self.args])\n"
        '  File "ivy_compiler.py", line 52, in thing\n'
        "    return self.cmpl()\n"
        '  File "ivy_compiler.py", line 220, in sort_infer_covariant\n'
        '    raise IvyError(None,"cannot convert...")\n'
        "ivy.ivy_utils.IvyError: "
        "/var/folders/tmp/quic_client_test_tp_error.ivy: line 51: "
        "error: cannot convert argument of type milliseconds to microseconds"
    )
    result = parse_ivy_output(output)
    assert len(result) == 1
    assert result[0]["source"] == "ivy_error"
    assert result[0]["line"] == 51
    assert "milliseconds to microseconds" in result[0]["message"]


# --- FM-D: absolute path / MCP staging mode tests ---


def test_parse_ivy_output_absolute_path_standard():
    """Standard format with absolute staging path is parsed correctly."""
    output = (
        "/var/folders/T5/xyz/ivy-lsp-stage-abc/quic_types.ivy:42: error: type mismatch"
    )
    result = parse_ivy_output(output)
    assert len(result) == 1
    assert result[0]["file"] == "/var/folders/T5/xyz/ivy-lsp-stage-abc/quic_types.ivy"
    assert result[0]["line"] == 42
    assert result[0]["severity"] == "error"
    assert result[0]["source"] == "ivy_check"


def test_parse_ivy_output_absolute_path_verbose():
    """Verbose format with absolute staging path (FM-D scenario)."""
    output = (
        "/var/folders/T5/xyz/ivy-lsp-stage-abc/quic_types.ivy: "
        "line 42: error: type mismatch"
    )
    result = parse_ivy_output(output)
    assert len(result) == 1
    assert result[0]["file"] == "/var/folders/T5/xyz/ivy-lsp-stage-abc/quic_types.ivy"
    assert result[0]["line"] == 42
    assert result[0]["severity"] == "error"
    assert result[0]["source"] == "ivy_check"


def test_parse_ivy_output_staging_mixed_formats():
    """Multiple errors from staging dir in different formats."""
    output = (
        "Checking quic_client_test.ivy...\n"
        "/tmp/ivy-lsp-stage-x1/quic_types.ivy:10: error: undeclared\n"
        "/tmp/ivy-lsp-stage-x1/quic_frame.ivy: line 25: warning: shadowed\n"
        "ivy.ivy_utils.IvyError: "
        "/tmp/ivy-lsp-stage-x1/quic_packet.ivy: line 33: "
        "error: cannot convert\n"
        "OK\n"
    )
    result = parse_ivy_output(output)
    assert len(result) == 3
    sources = [d["source"] for d in result]
    assert "ivy_check" in sources
    assert "ivy_error" in sources
    files = [d["file"] for d in result]
    assert any("quic_types.ivy" in f for f in files)
    assert any("quic_frame.ivy" in f for f in files)
    assert any("quic_packet.ivy" in f for f in files)


# --- errors printed with the line in brackets ---


@pytest.mark.parametrize(
    "recorded, expected",
    [
        (
            "starting ivy_check...\n"
            "dup2.ivy(4): error: redefining r (from dup2.ivy: line 3)\n"
            "dup2.ivy(6): error: redefining q (from dup2.ivy: line 5)",
            [
                ("dup2.ivy", 4, "redefining r (from dup2.ivy: line 3)"),
                ("dup2.ivy", 6, "redefining q (from dup2.ivy: line 5)"),
            ],
        ),
        (
            "starting ivy_check...\nsyntax.ivy(4): error: token '=': syntax error",
            [("syntax.ivy", 4, "token '=': syntax error")],
        ),
        (
            "starting ivy_check...\n"
            "rel20.ivy(14): error: redefining v (from rel20.ivy: line 13)",
            [("rel20.ivy", 14, "redefining v (from rel20.ivy: line 13)")],
        ),
        (
            "starting ivy_check...\na (2).ivy(5): error: token ':=': syntax error",
            [("a (2).ivy", 5, "token ':=': syntax error")],
        ),
    ],
    ids=[
        "two-redefinitions",
        "syntax-error",
        "two-digit-line",
        "brackets-in-the-file-name",
    ],
)
def test_an_error_with_its_line_in_brackets_gives_a_diagnostic(recorded, expected):
    """Each output is what Ivy 1.7's checker printed for a model with that fault."""
    assert parse_ivy_output(recorded) == [
        {
            "file": file,
            "line": line,
            "severity": "error",
            "message": message,
            "source": "ivy_check",
        }
        for file, line, message in expected
    ]


@pytest.mark.parametrize("place", [": line 5", ":5"], ids=["verbose", "standard"])
def test_brackets_in_a_message_leave_the_errors_own_place(place):
    """The bracketed form is read only when no other form fits the line."""
    (found,) = parse_ivy_output(f"a.ivy{place}: error: expected b(3): error: c")

    assert (found["file"], found["line"], found["message"]) == (
        "a.ivy",
        5,
        "expected b(3): error: c",
    )


# --- extract_error_summary tests ---


def test_extract_error_summary_from_diagnostics():
    """Summary is formatted from first error diagnostic."""
    diagnostics = [
        {
            "file": "model.ivy",
            "line": 42,
            "severity": "error",
            "message": "type mismatch",
        },
    ]
    summary = extract_error_summary("", diagnostics)
    assert summary == "model.ivy:42: type mismatch"


def test_extract_error_summary_prefers_errors_over_warnings():
    """First error is used even if warnings come first."""
    diagnostics = [
        {"file": "a.ivy", "line": 1, "severity": "warning", "message": "unused"},
        {"file": "b.ivy", "line": 5, "severity": "error", "message": "bad type"},
    ]
    summary = extract_error_summary("", diagnostics)
    assert summary == "b.ivy:5: bad type"


def test_extract_error_summary_warning_fallback():
    """If only warnings, uses first warning."""
    diagnostics = [
        {"file": "a.ivy", "line": 1, "severity": "warning", "message": "unused"},
    ]
    summary = extract_error_summary("", diagnostics)
    assert summary == "a.ivy:1: unused"


def test_extract_error_summary_fallback_to_last_line():
    """Without diagnostics, uses last non-empty line of raw output."""
    raw = "some info\nTimed out after 120s\n\n"
    summary = extract_error_summary(raw, [])
    assert summary == "Timed out after 120s"


def test_extract_error_summary_empty():
    """Empty output and no diagnostics returns empty string."""
    assert extract_error_summary("", []) == ""
    assert extract_error_summary("", None) == ""


# --- format_ivy_error tests ---


def test_format_ivy_error_duplicate_tuple():
    """Two-location tuple formats as duplicate."""
    err = ("prot", ("/path/to/quic_shim.ivy", 47), ("/path/to/quic_shim_ext.ivy", 47))
    result = format_ivy_error(err)
    assert "prot" in result
    assert "quic_shim.ivy:47" in result
    assert "quic_shim_ext.ivy:47" in result
    assert "Duplicate" in result


def test_format_ivy_error_nested_include():
    """Nested include chain is flattened to readable format."""
    err = (
        "prot.idx",
        ("/path/shim.ivy", 47, ("/path/protection.ivy", 13)),
        ("/path/shim_ext.ivy", 47, ("/path/protection.ivy", 13)),
    )
    result = format_ivy_error(err)
    assert "prot.idx" in result
    assert "shim.ivy:47" in result
    assert "protection.ivy:13" in result
    assert "->" in result  # include chain arrow


def test_format_ivy_error_deeply_nested():
    """Deeply nested include chain is fully flattened."""
    err = (
        "prot.idx.spec.transitivity",
        (
            "/path/shim.ivy",
            47,
            (
                "/path/protection.ivy",
                13,
                (
                    "/path/order.ivy",
                    30,
                    ("/path/order.ivy", 10, ("/path/order.ivy", 4)),
                ),
            ),
        ),
        None,
    )
    result = format_ivy_error(err)
    assert "prot.idx.spec.transitivity" in result
    assert "order.ivy:4" in result
    assert "order.ivy:30" in result


def test_format_ivy_error_unresolved():
    """All-None locations format as unresolved."""
    err = ("prot.idx.t", None, None)
    result = format_ivy_error(err)
    assert "prot.idx.t" in result
    assert "Unresolved" in result


def test_format_ivy_error_single_location():
    """Single non-None location formats as conflict."""
    err = ("sym", ("/path/file.ivy", 10))
    result = format_ivy_error(err)
    assert "sym" in result
    assert "file.ivy:10" in result
    assert "Conflict" in result


def test_format_ivy_error_with_msg_attribute():
    """Error objects with .msg attribute use the message directly."""

    class FakeError:
        msg = "type mismatch"

    result = format_ivy_error(FakeError())
    assert result == "type mismatch"


def test_format_ivy_error_plain_string():
    """Plain strings pass through unchanged."""
    assert format_ivy_error("some error text") == "some error text"


@pytest.mark.parametrize(
    "name",
    [
        "ValueError",
        "ivy.ivy_utils.IvyError",
        "mod.make.<locals>.BadError",
        "mod.make.<locals>.Inner.BadError",
        "KeyboardInterrupt",
        "subprocess.TimeoutExpired",
        "mod.make.<locals>.Bad",
    ],
)
def test_an_exceptions_line_is_read_by_the_whole_name_of_its_class(name):
    """A class that a function defines has ``<locals>`` in its name."""
    (found,) = parse_ivy_output(f"Traceback (most recent call last):\n{name}: boom\n")

    assert found["message"] == f"{name}: boom"
    assert (found["severity"], found["source"]) == ("error", "python_exception")


_FRAMES = """\
Traceback (most recent call last):
  File "/ivy/ivy_compiler.py", line 2272, in read_module
    header: str = f.readline()
"""


def test_each_exception_of_a_chain_is_read():
    between = "\nDuring handling of the above exception, another one occurred:\n\n"
    output = f"{_FRAMES}queue.Empty: one\n{between}{_FRAMES}queue.Full: two\n"

    found = [d["message"] for d in parse_ivy_output(output)]

    assert found == ["queue.Empty: one", "queue.Full: two"]


_LAST_FRAME = """\
  File "/ivy/ivy_utils.py", line 9, in read
    raise queue.Empty(name)
"""


@pytest.mark.parametrize("printed", ["OK", "warning: odd", "error: odd", "queue.Full"])
def test_a_line_printed_between_two_frames_does_not_end_a_traceback(printed):
    output = f"{_FRAMES}{printed}\n{_LAST_FRAME}queue.Empty: one\nwarning: odd\n"

    assert [d["message"] for d in parse_ivy_output(output)] == ["queue.Empty: one"]
    assert extract_error_summary(output, []) == "queue.Empty: one"


@pytest.mark.parametrize(
    "quoted, after",
    [
        ('  File "child.py", line 3, in read\n    zz\n', ""),
        ('  File "child.py", line 3\n    zz\n', ""),
        ('  File "child.py", line 3\n    zz\n', "OK\n"),
        ('  File "child.py", line 3\n    zz\n', "warning: odd\n"),
    ],
    ids=["a-frame", "a-place", "a-place-then-ok", "a-place-then-a-warning"],
)
def test_a_message_that_quotes_a_frame_is_still_the_end(quoted, after):
    """A line printed between two frames before that is still no end."""
    output = f"{_FRAMES}OK\n{_LAST_FRAME}queue.Empty: child said\n{quoted}{after}"

    assert [d["message"] for d in parse_ivy_output(output)] == [
        "queue.Empty: child said"
    ]
    assert extract_error_summary(output, []) == "queue.Empty: child said"


def test_a_syntax_error_with_no_traceback_hides_no_exception_before_it():
    place = '  File "x.py", line 3\n    zz zz\n       ^^\n'
    output = f"{_FRAMES}queue.Empty: one\n{place}SyntaxError: invalid syntax\n"

    assert [d["message"] for d in parse_ivy_output(output)] == [
        "queue.Empty: one",
        "SyntaxError: invalid syntax",
    ]


@pytest.mark.parametrize("prefix", ["    ", "[worker 1] ", "error: "])
def test_a_traceback_behind_a_prefix_is_read_without_it(prefix):
    """A line without the prefix is no part of it, wherever it is printed."""
    frames = [prefix + line for line in f"{_FRAMES}{_LAST_FRAME}".splitlines()]
    output = "\n".join([*frames, "OK", f"{prefix}queue.Empty: one", "queue.Full: two"])

    assert [d["message"] for d in parse_ivy_output(output)] == ["queue.Empty: one"]
    assert extract_error_summary(output, []) == "queue.Empty: one"


def test_a_frame_behind_another_prefix_is_no_part_of_a_traceback():
    one = [f"[1] {line}" for line in f"{_FRAMES}queue.Empty: one".splitlines()]
    two = [f"[2] {line}" for line in _LAST_FRAME.splitlines()]
    output = "\n".join([*one, *two, "[1] odd: line"])

    assert [d["message"] for d in parse_ivy_output(output)] == ["queue.Empty: one"]


@pytest.mark.parametrize(
    "shown, end",
    [
        ("    if 'Traceback (most recent call last):' in said:\n", "one"),
        ("", "'Traceback (most recent call last):'"),
    ],
    ids=["in-the-source", "in-the-message"],
)
def test_a_mention_of_a_traceback_hides_no_exception(shown, end):
    frame = _LAST_FRAME.splitlines(keepends=True)[0]
    output = f"{_FRAMES}{frame}{shown}queue.Empty: {end}\n"

    assert [d["message"] for d in parse_ivy_output(output)] == [f"queue.Empty: {end}"]


def test_a_prefix_on_the_first_line_alone_hides_no_exception():
    output = f"error: {_FRAMES}queue.Empty: one\n"

    assert [d["message"] for d in parse_ivy_output(output)] == ["queue.Empty: one"]


def test_the_summary_of_an_error_with_no_file_is_its_message():
    output = f"{_FRAMES}KeyboardInterrupt: stopped\n"

    summary = extract_error_summary(output, parse_ivy_output(output))

    assert summary == "KeyboardInterrupt: stopped"


def test_the_summary_of_an_exception_with_an_empty_message_ends_with_no_space():
    output = f"{_FRAMES}queue.Empty: \n"

    assert extract_error_summary(output, parse_ivy_output(output)) == "queue.Empty:"


@pytest.mark.parametrize(
    "output",
    [
        "error: undefined isolate: nosuch\n",
        f"{_FRAMES}AssertionError\nerror: undefined isolate: nosuch\n",
        f"{_FRAMES}ivy.ivy_utils.IvyUndefined\n",
        f"{_FRAMES}queue.Empty: \n",
        "ValueError: \n",
        f"[ivy] {_FRAMES.splitlines()[0]} elided\nerror: undefined isolate: nosuch\n",
    ],
    ids=[
        "no-traceback",
        "after-a-tracebacks-end",
        "an-exception-with-no-message",
        "an-empty-message",
        "an-empty-message-with-no-traceback",
        "after-a-mention-of-a-traceback",
    ],
)
def test_a_line_that_is_no_exceptions_message_gives_no_diagnostic(output):
    assert parse_ivy_output(output) == []


@pytest.mark.parametrize(
    "ends, summary",
    [
        (["AssertionError"], "AssertionError"),
        (["queue.Empty", "KeyboardInterrupt"], "KeyboardInterrupt"),
        (["ValueError: bad"], "ValueError: bad"),
    ],
    ids=["one", "the-last-of-a-chain", "with-a-message"],
)
def test_a_summary_with_no_diagnostic_names_the_last_exception(ends, summary):
    output = "\n".join(_FRAMES + end for end in ends) + "\nstarting ivy_check..."

    assert extract_error_summary(output, []) == summary


def test_format_ivy_error_exception():
    """Generic exceptions use str() representation."""
    err = ValueError("bad value")
    result = format_ivy_error(err)
    assert "bad value" in result


# --- format_ivy_errors tests ---


def test_format_ivy_errors_empty():
    """Empty error list returns '(none)'."""
    assert format_ivy_errors([]) == "(none)"


def test_format_ivy_errors_small_list():
    """Small list (<= 10) formats each error individually."""
    errors = [
        ("a", ("/f1.ivy", 1), ("/f2.ivy", 2)),
        ("b", None, None),
    ]
    result = format_ivy_errors(errors)
    assert "Duplicate" in result
    assert "Unresolved" in result
    assert "a" in result
    assert "b" in result


def test_format_ivy_errors_large_list_groups_by_category():
    """Large list (> 10) groups errors by category with counts."""
    errors = []
    for i in range(8):
        errors.append((f"dup_{i}", ("/f1.ivy", i), ("/f2.ivy", i)))
    for i in range(5):
        errors.append((f"unresolved_{i}", None, None))
    result = format_ivy_errors(errors)
    assert "13 errors" in result
    assert "8 duplicate symbols" in result
    assert "5 unresolved" in result
    assert "dup_0" in result
    assert "unresolved_0" in result


def test_format_ivy_errors_large_list_truncates_samples():
    """Sample names are truncated to 5 entries."""
    errors = []
    for i in range(20):
        errors.append((f"sym_{i}", ("/f1.ivy", i), ("/f2.ivy", i)))
    result = format_ivy_errors(errors)
    assert "20 errors" in result
    assert "..." in result
    assert "sym_0" in result
    assert "sym_4" in result
    # sym_5 and beyond should not appear in samples
    assert "sym_5" not in result


# --- Test fixtures for check result parsing ---

_SAMPLE_IVY_CHECK_OUTPUT = """\
starting ivy_check...

Isolate foo.idx.iso:

    The following definitions are used:
        order.ivy: line 49: foo.idx.impl.def12

    The following properties are to be checked:
        order.ivy: line 28: foo.idx.spec.prop2 ... PASS
        order.ivy: line 4: foo.idx.spec.transitivity ... PASS

Isolate bar.iso:

Isolate this:

    The following properties are to be checked:
        order.ivy: line 28: idx.spec.prop2  [assumed]
        order.ivy: line 4: idx.spec.transitivity  [assumed]

    The following action implementations are present:
        model.ivy: line 50: implementation of _finalize

    The following program assertions are treated as assumptions:
        in action msg_event when called from the environment:
            behavior.ivy: line 72: assumption

    The following program assertions are treated as guarantees:
        in action msg_event when called from behavior:
            behavior.ivy: line 72: guarantee ... FAIL
            behavior.ivy: line 73: guarantee ... FAIL
            behavior.ivy: line 74: guarantee ... PASS
        in action timer_expired when called from the environment:
            timer.ivy: line 45: guarantee ... PASS

error: failed checks: 2
"""


# --- parse_check_results tests ---


def test_parse_check_results_counts():
    """Total, passed, and failed counts are correct."""
    result = parse_check_results(_SAMPLE_IVY_CHECK_OUTPUT)
    assert result["total"] == 6
    assert result["passed"] == 4
    assert result["failed"] == 2


def test_parse_check_results_isolate_summary():
    """Each isolate has correct per-type pass/fail breakdown."""
    result = parse_check_results(_SAMPLE_IVY_CHECK_OUTPUT)
    summary = {iso["name"]: iso for iso in result["isolate_summary"]}

    foo = summary["foo.idx.iso"]
    assert foo["passed"] == 2
    assert foo["failed"] == 0
    assert foo["by_type"] == {"property": {"passed": 2, "failed": 0}}

    assert "bar.iso" in summary
    assert summary["bar.iso"]["passed"] == 0
    assert summary["bar.iso"]["failed"] == 0

    this = summary["this"]
    assert this["passed"] == 2
    assert this["failed"] == 2
    assert this["by_type"] == {"guarantee": {"passed": 2, "failed": 2}}


def test_parse_check_results_failed_checks_grouping():
    """Failed checks are grouped by isolate and action context."""
    result = parse_check_results(_SAMPLE_IVY_CHECK_OUTPUT)
    assert len(result["failed_checks"]) == 1

    group = result["failed_checks"][0]
    assert group["isolate"] == "this"
    assert group["action_context"] == "msg_event when called from behavior"
    assert len(group["checks"]) == 2
    assert group["checks"][0] == {
        "file": "behavior.ivy",
        "line": 72,
        "type": "guarantee",
        "result": "FAIL",
    }
    assert group["checks"][1] == {
        "file": "behavior.ivy",
        "line": 73,
        "type": "guarantee",
        "result": "FAIL",
    }


def test_parse_check_results_skips_assumed():
    """[assumed] lines are not counted as checks."""
    result = parse_check_results(_SAMPLE_IVY_CHECK_OUTPUT)
    assert result["total"] == 6


def test_parse_check_results_empty_output():
    """Empty output returns zeroed structure."""
    result = parse_check_results("")
    assert result["total"] == 0
    assert result["passed"] == 0
    assert result["failed"] == 0
    assert result["isolate_summary"] == []
    assert result["failed_checks"] == []


def test_parse_check_results_all_pass():
    """Output with only passing checks has no failed_checks."""
    output = """\
Isolate foo.iso:

    The following properties are to be checked:
        order.ivy: line 4: foo.spec.prop ... PASS
"""
    result = parse_check_results(output)
    assert result["total"] == 1
    assert result["passed"] == 1
    assert result["failed"] == 0
    assert result["failed_checks"] == []


def test_parse_check_results_property_no_action_context():
    """Property checks without action context have null action_context when failed."""
    output = """\
Isolate this:

    The following properties are to be checked:
        order.ivy: line 4: spec.prop ... FAIL
"""
    result = parse_check_results(output)
    assert result["failed"] == 1
    group = result["failed_checks"][0]
    assert group["action_context"] is None
    assert group["checks"][0]["type"] == "property"


# --- parse_check_results: inductive-invariant sections ---
#
# A harness whose only obligations are inductive invariants printed a final
# "OK" while ivy_verify reported total 0 and outcome VACUOUS/empty_scope:
# Ivy prints invariant results under "Initialization must establish the
# invariant" and "The following set of external actions must preserve the
# invariant:", neither of which was tracked. The fixtures below are verbatim
# ivy_check stdout captured from toy Ivy 1.7 models (ivy_check 1.8, ivy-lsp
# venv), not hand-written. Each ends with Ivy's own verdict, which is the
# oracle: "OK" means zero failures, "error: failed checks: N" means N.

# Invariant holds at init and is preserved by the one exported action.
_INVARIANT_PASS_OUTPUT = """\
starting ivy_check...

Isolate this:

    The inductive invariant consists of the following conjectures:
        inv_pass.ivy: line 17: r_never

    The following action implementations are present:
        inv_pass.ivy: line 12: implementation of flip

    The following initializers are present:
        inv_pass.ivy: line 8: init[after1]

    Initialization must establish the invariant
        inv_pass.ivy: line 17: r_never ... PASS

    The following set of external actions must preserve the invariant:
        (internal) ext:flip
            inv_pass.ivy: line 17: r_never ... PASS

OK
"""

# Same model, but the action sets r(x) := true, breaking preservation.
_INVARIANT_FAIL_OUTPUT = """\
starting ivy_check...

Isolate this:

    The inductive invariant consists of the following conjectures:
        inv_fail.ivy: line 17: r_never

    The following action implementations are present:
        inv_fail.ivy: line 12: implementation of flip

    The following initializers are present:
        inv_fail.ivy: line 8: init[after1]

    Initialization must establish the invariant
        inv_fail.ivy: line 17: r_never ... PASS

    The following set of external actions must preserve the invariant:
        (internal) ext:flip
            inv_fail.ivy: line 17: r_never ... FAIL

error: failed checks: 1
"""

# Init violates the invariant and its own assert; two exported actions (the
# second carries a guarantee), two invariants.
_INVARIANT_INIT_FAIL_OUTPUT = """\
starting ivy_check...

Isolate this:

    The inductive invariant consists of the following conjectures:
        init_fail.ivy: line 25: r_never
        init_fail.ivy: line 26: s_any

    The following action implementations are present:
        init_fail.ivy: line 14: implementation of flip
        init_fail.ivy: line 17: implementation of other

    The following initializers are present:
        init_fail.ivy: line 8: init[after2]

    Initialization must establish the invariant
        init_fail.ivy: line 25: r_never ... FAIL
        init_fail.ivy: line 26: s_any ... PASS

    Any assertions in initializers must be checked ... FAIL

    The following set of external actions must preserve the invariant:
        (internal) ext:flip
            init_fail.ivy: line 25: r_never ... PASS
            init_fail.ivy: line 26: s_any ... PASS
        (internal) ext:other
            init_fail.ivy: line 25: r_never ... PASS
            init_fail.ivy: line 26: s_any ... PASS

    The following program assertions are treated as guarantees:
        in action other when called from the environment:
            init_fail.ivy: line 19: guarantee ... PASS

error: failed checks: 2
"""


def test_parse_check_results_counts_invariant_only_harness():
    """An invariant-only harness Ivy reports OK is not an empty run."""
    result = parse_check_results(_INVARIANT_PASS_OUTPUT)
    assert result["total"] == 2
    assert result["passed"] == 2
    assert result["failed"] == 0
    assert result["failed_checks"] == []
    (this,) = result["isolate_summary"]
    assert this["name"] == "this"
    assert this["by_type"] == {
        "invariant_init": {"passed": 1, "failed": 0},
        "invariant_preservation": {"passed": 1, "failed": 0},
    }


def test_parse_check_results_preservation_fail_names_its_action():
    """A failed preservation check lands in failed_checks under its action."""
    result = parse_check_results(_INVARIANT_FAIL_OUTPUT)
    assert result["total"] == 2
    assert result["passed"] == 1
    assert result["failed"] == 1
    assert result["failed_checks"] == [
        {
            "isolate": "this",
            "action_context": "ext:flip",
            "checks": [
                {
                    "file": "inv_fail.ivy",
                    "line": 17,
                    "type": "invariant_preservation",
                    "result": "FAIL",
                }
            ],
        }
    ]


def test_parse_check_results_init_failures_and_per_action_context():
    """Init-invariant and initializer-assertion FAILs are counted.

    Each preservation check is attributed to the action printed above it.
    """
    result = parse_check_results(_INVARIANT_INIT_FAIL_OUTPUT)
    # 2 init invariants + 1 initializer assertion + 2x2 preservation
    # + 1 guarantee.
    assert result["total"] == 8
    assert result["failed"] == 2
    assert result["passed"] == 6
    (this,) = result["isolate_summary"]
    assert this["by_type"] == {
        "invariant_init": {"passed": 1, "failed": 1},
        "initializer_assertion": {"passed": 0, "failed": 1},
        "invariant_preservation": {"passed": 4, "failed": 0},
        "guarantee": {"passed": 1, "failed": 0},
    }
    assert result["failed_checks"] == [
        {
            "isolate": "this",
            "action_context": None,
            "checks": [
                {
                    "file": "init_fail.ivy",
                    "line": 25,
                    "type": "invariant_init",
                    "result": "FAIL",
                },
                # Ivy prints no location for this obligation.
                {
                    "file": "",
                    "line": 0,
                    "type": "initializer_assertion",
                    "result": "FAIL",
                },
            ],
        }
    ]


def test_parse_check_results_failed_count_matches_ivy_verdict():
    """The parser's failure count agrees with the count Ivy itself prints."""
    for output, ivy_failed in (
        (_INVARIANT_PASS_OUTPUT, 0),
        (_INVARIANT_FAIL_OUTPUT, 1),
        (_INVARIANT_INIT_FAIL_OUTPUT, 2),
        (_SAMPLE_IVY_CHECK_OUTPUT, 2),
    ):
        assert parse_check_results(output)["failed"] == ivy_failed


def test_parse_check_results_preservation_action_with_source_location():
    """An action name printed with a source location, not "(internal)".

    ivy_check.py prints each action as ``pretty_lineno(action) + actname``,
    which is ``"(internal) "`` for a synthesised action and
    ``"<file>: line N: "`` when the action carries a lineno. The toy models
    only produced the first shape; this covers the second.
    """
    output = """\
Isolate this:

    The following set of external actions must preserve the invariant:
        bgp_shim.ivy: line 12: ext:bgp.recv
            bgp_spec.ivy: line 40: hold_ok ... FAIL
"""
    result = parse_check_results(output)
    assert result["failed"] == 1
    group = result["failed_checks"][0]
    assert group["action_context"] == "ext:bgp.recv"
    assert group["checks"][0]["file"] == "bgp_spec.ivy"
    assert group["checks"][0]["line"] == 40


# --- extract_error_summary with check_results tests ---


def test_extract_error_summary_check_failures_single_isolate():
    """Check failures produce descriptive summary with isolate name."""
    check_results = {
        "total": 100,
        "passed": 68,
        "failed": 32,
        "isolate_summary": [
            {
                "name": "foo.iso",
                "passed": 5,
                "failed": 0,
                "by_type": {"property": {"passed": 5, "failed": 0}},
            },
            {
                "name": "this",
                "passed": 36,
                "failed": 32,
                "by_type": {"guarantee": {"passed": 36, "failed": 32}},
            },
        ],
        "failed_checks": [],
    }
    summary = extract_error_summary("", [], check_results)
    assert summary == "32/100 checks failed (all guarantees) in Isolate this"


def test_extract_error_summary_check_failures_multiple_isolates():
    """Multiple failing isolates listed with counts."""
    check_results = {
        "total": 50,
        "passed": 40,
        "failed": 10,
        "isolate_summary": [
            {
                "name": "a.iso",
                "passed": 5,
                "failed": 7,
                "by_type": {"guarantee": {"passed": 5, "failed": 7}},
            },
            {
                "name": "b.iso",
                "passed": 5,
                "failed": 3,
                "by_type": {"property": {"passed": 5, "failed": 3}},
            },
        ],
        "failed_checks": [],
    }
    summary = extract_error_summary("", [], check_results)
    assert "10/50 checks failed" in summary
    assert "across 2 isolates" in summary
    assert "a.iso: 7" in summary
    assert "b.iso: 3" in summary


def test_extract_error_summary_check_failures_mixed_types():
    """Mixed check types are listed individually."""
    check_results = {
        "total": 40,
        "passed": 15,
        "failed": 25,
        "isolate_summary": [
            {
                "name": "this",
                "passed": 15,
                "failed": 25,
                "by_type": {
                    "guarantee": {"passed": 10, "failed": 18},
                    "property": {"passed": 5, "failed": 7},
                },
            },
        ],
        "failed_checks": [],
    }
    summary = extract_error_summary("", [], check_results)
    assert "25/40 checks failed" in summary
    assert "18 guarantees" in summary
    assert "7 properties" in summary


def test_extract_error_summary_all_checks_pass():
    """All checks passing produces positive summary."""
    check_results = {
        "total": 50,
        "passed": 50,
        "failed": 0,
        "isolate_summary": [
            {
                "name": "a.iso",
                "passed": 25,
                "failed": 0,
                "by_type": {"property": {"passed": 25, "failed": 0}},
            },
            {
                "name": "b.iso",
                "passed": 25,
                "failed": 0,
                "by_type": {"property": {"passed": 25, "failed": 0}},
            },
        ],
        "failed_checks": [],
    }
    summary = extract_error_summary("", [], check_results)
    assert summary == "50/50 checks passed across 2 isolates"


def test_extract_error_summary_diagnostics_override_all_pass():
    """Error diagnostics take priority over all-checks-pass."""
    check_results = {
        "total": 5,
        "passed": 5,
        "failed": 0,
        "isolate_summary": [],
        "failed_checks": [],
    }
    diagnostics = [
        {
            "file": "model.ivy",
            "line": 42,
            "severity": "error",
            "message": "type mismatch",
        },
    ]
    summary = extract_error_summary("", diagnostics, check_results)
    assert summary == "model.ivy:42: type mismatch"


def test_extract_error_summary_no_check_results_unchanged():
    """Without check_results, existing behavior is preserved."""
    summary = extract_error_summary("last line\n", [])
    assert summary == "last line"


# --- syntax errors must name their own file ---
#
# A syntax error raised inside an `include` is reported against every file
# that includes it. Nine coap files all surfaced "line 124: syntax error"
# while the defect was in one shared file, and the formatted message gave no
# way to tell them apart -- although the error object carries .filename.


class _ParseErrorStub:
    """Mimics Ivy's ParseError: PLY args plus its own source location."""

    def __init__(self, args, filename=None):
        self.args = args
        if filename is not None:
            self.filename = filename


def test_format_ivy_error_syntax_error_names_its_file():
    err = _ParseErrorStub(
        (124, "}", "syntax error"),
        filename="/ws/protocol-testing/coap/coap_stack/coap_message_method.ivy",
    )
    result = format_ivy_error(err)
    assert "coap_message_method.ivy:124" in result, result
    assert "syntax error" in result


def test_format_ivy_error_syntax_error_without_filename_is_unchanged():
    """Errors carrying no location keep the original wording."""
    result = format_ivy_error(_ParseErrorStub((124, "}", "syntax error")))
    assert result == "line 124: syntax error (unexpected token '}')"


def test_format_ivy_error_without_location():
    err = _ParseErrorStub((124, "}", "syntax error"), filename="/ws/x.ivy")
    assert (
        format_ivy_error(err, with_location=False)
        == "syntax error (unexpected token '}')"
    )


# --- a parser error is placed at its own line (TACAS artifact ticket 18) ---
#
# Ivy's parser raises ParseError(lineno, token, message): .lineno is a plain
# int, the text is in .message (not .msg), and str() prints the args tuple.
# The diagnostic used to sit at line 1 with "(169, ';', 'syntax error')" as
# its message.

from types import SimpleNamespace  # noqa: E402

from ivy_lsp.lsp.diagnostics.compute import compute_diagnostics  # noqa: E402

_DOC = "/ws/bgp/bgp_speaker_test_update_malformed.ivy"


def _published(error, source="", filepath=_DOC):
    """The parser diagnostic published for a failed parse holding *error*."""
    result = SimpleNamespace(success=False, errors=[error], lexer_errors=None)
    diags = compute_diagnostics(None, source, filepath, parse_result=result)
    (diag,) = [d for d in diags if d.source == "ivy"]
    return diag


class _IvyParseError(Exception):
    """Mimics Ivy's ParseError, including its str() of the three args."""

    def __init__(self, lineno, token, message, filename=None):
        super().__init__(lineno, token, message)
        self.lineno, self.token, self.message = lineno, token, message
        if filename is not None:
            self.filename = filename


def test_parse_error_in_the_document_sits_at_its_line():
    err = _IvyParseError(169, ";", "syntax error", filename=_DOC)
    diag = _published(err)
    assert diag.range.start.line == 168
    assert diag.message == "syntax error (unexpected token ';')"


def test_parse_error_without_a_filename_sits_at_its_line():
    diag = _published(_IvyParseError(169, ";", "syntax error"))
    assert diag.range.start.line == 168
    assert diag.message == "syntax error (unexpected token ';')"


def test_parse_error_in_an_included_file_names_that_file():
    """Its line belongs to the included file; the document shows its include's."""
    err = _IvyParseError(169, ";", "syntax error", filename="/ws/bgp/other.ivy")
    diag = _published(err, "#lang ivy1.7\n\ninclude other\n")
    assert diag.range.start.line == 2
    assert diag.message == "The included file other.ivy has an error on line 169."
    (place,) = diag.related_information
    assert place.location.uri == "file:///ws/bgp/other.ivy"
    assert place.location.range.start.line == 168
    assert place.message == "syntax error (unexpected token ';')"


def test_unexpected_end_of_input_sits_at_the_last_line():
    err = _IvyParseError(None, None, "unexpected end of input", filename=_DOC)
    diag = _published(err, "a\nb\nc\n")
    assert diag.range.start.line == 2
    assert diag.message == "unexpected end of input"


def test_ivy_error_with_a_location_keeps_its_line_and_message():
    class _Loc(tuple):
        line = 7

    class _IvyError(Exception):
        lineno = _Loc(("/ws/bgp/x.ivy", 7))
        msg = "undefined: foo"

    diag = _published(_IvyError())
    assert diag.range.start.line == 6
    assert diag.message == "undefined: foo"


def test_symbol_tuple_keeps_its_first_location_and_message():
    err = ("foo", ("/ws/a.ivy", 12), ("/ws/b.ivy", 30))
    diag = _published(err)
    assert diag.range.start.line == 11
    assert diag.message == format_ivy_error(err)


# --- errors with no line, and a file named twice ---


def _errors(recorded: str) -> list[tuple[str, int, str]]:
    """The file, line and message of each diagnostic, every one an Ivy error."""
    found = parse_ivy_output(recorded)
    assert {(d["severity"], d["source"]) for d in found} <= {("error", "ivy_check")}
    return [(d["file"], d["line"], d["message"]) for d in found]


@pytest.mark.parametrize(
    "recorded, expected",
    [
        (
            "eof.ivy: error: unexpected end of input",
            ("eof.ivy", 0, "unexpected end of input"),
        ),
        ("k_macro.ivy: error: redefining z", ("k_macro.ivy", 0, "redefining z")),
        ("k_schema.ivy: error: redefining z", ("k_schema.ivy", 0, "redefining z")),
        (
            "/ws/e (2).ivy: error: unexpected end of input",
            ("/ws/e (2).ivy", 0, "unexpected end of input"),
        ),
    ],
    ids=["unclosed-block", "macro", "schema", "path-with-a-space"],
)
def test_an_error_with_no_line_gives_a_diagnostic(recorded, expected):
    """Each output is what Ivy 1.7's checker prints for a model with that fault."""
    assert _errors(f"starting ivy_check...\n{recorded}") == [expected]


@pytest.mark.parametrize(
    "line",
    [
        "clang: error: linker command failed with exit code 1",
        "ld: error: undefined symbol: z3::solver",
        "ivy_check: error: unrecognized arguments",
        "error: foo.ivy: error: not at the start",
        "note: see eof.ivy: error: quoted in another line",
        "eof.ivy.cpp: error: no such file",
        "eof.ivy: warning: no line given",
        "error: ping is not an exported action of any isolate",
    ],
)
def test_a_line_that_no_model_starts_gives_no_diagnostic(line):
    assert parse_ivy_output(line) == []


@pytest.mark.parametrize(
    "recorded, expected",
    [
        (
            "bq.ivy: bq.ivy: line 3: error: unterminated back-quote",
            [("bq.ivy", 3, "unterminated back-quote")],
        ),
        (
            "temporal.ivy: temporal.ivy: line 4: error: non-temporal formula expected\n"
            "temporal.ivy: temporal.ivy: line 5: error: non-temporal formula expected",
            [
                ("temporal.ivy", 4, "non-temporal formula expected"),
                ("temporal.ivy", 5, "non-temporal formula expected"),
            ],
        ),
        (
            "outerbq.ivy: bq.ivy: line 3: error: unterminated back-quote",
            [("bq.ivy", 3, "unterminated back-quote")],
        ),
    ],
    ids=["one-error", "two-errors", "an-included-file"],
)
def test_the_file_of_an_error_is_the_last_one_named(recorded, expected):
    """Each output is what Ivy 1.7's checker prints for a model with that fault.

    Ivy puts the checked file before an error that names its own file already.
    """
    assert _errors(f"starting ivy_check...\n{recorded}") == expected


@pytest.mark.parametrize(
    "printed, line",
    [
        ("outer.ivy: a.ivy:5: error: m", 5),
        ("outer.ivy: a.ivy(5): error: m", 5),
        ("outer.ivy: a.ivy: error: m", 0),
        ("ivy.ivy_utils.IvyError: outer.ivy: a.ivy: line 5: error: m", 5),
    ],
    ids=["standard", "brackets", "no-line", "traceback"],
)
def test_the_file_is_the_last_one_named_in_every_form(printed, line):
    """Not recorded: the checked file's name put before each form that is read."""
    (found,) = parse_ivy_output(printed)
    assert (found["file"], found["line"], found["message"]) == ("a.ivy", line, "m")


def test_the_summary_of_an_error_with_no_line_names_the_file_alone():
    printed = "eof.ivy: error: unexpected end of input"
    assert extract_error_summary(printed, parse_ivy_output(printed)) == (
        "eof.ivy: unexpected end of input"
    )
