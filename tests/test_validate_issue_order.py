"""`ivy_patterns` validate's issues come in one order, whatever the hash seed.

The monitor and module checks loop over sets, so their issues used to follow
Python's string hash seed. `PatternCrossReferencer.validate_all` now sorts them:
by severity (error, warning, info, then any other, grouped by name), then by the
check that raised the issue in the order `validate_all` runs them (serdes,
monitors, shim, module), then by subject (`related`, a null one last), then by
message, then by file and then line (a null one last). No test here reads a real
check's message text.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ivy_lsp.core.analysis.pattern_library import (
    PatternCrossReferencer,
    PatternKind,
    PatternValidationIssue,
    PatternValidationResult,
)
from ivy_lsp.core.analysis.patterns import handle_pattern_analysis
from ivy_lsp.infra.utils.ivy_output import find_ivy_files
from tests.helpers.pattern_fixtures import write_protocol_file

pytestmark = pytest.mark.unit

_IVY_LSP_ROOT = Path(__file__).resolve().parents[1]

# An entity whose roles have no shim recv handler (a warning with no subject),
# and three role modules no instance names (info, module).
_ENTITY_SOURCE = """#lang ivy1.7
object peer = {
    variant this of peer = struct {
        id : u8
    }
}
module role_zeta(x) = {
    action go
}
module role_alpha(x) = {
    action go
}
module role_mike(x) = {
    action go
}
"""

# A serdes instance naming a serializer and a deserializer no file defines (info,
# serdes; its subjects sort after the role modules', so only the check's rank
# puts them first), and five exports, listed out of alphabetical order, of which
# only send_bravo has a monitor (warning, monitors).
_EXPORTS_SOURCE = """#lang ivy1.7
object msg = {
    instance codec : serdes(this, bytes, zz_ser, zz_deser)
}
action send_zulu
action send_alpha
action send_mike
action send_bravo
action send_kilo
export action send_zulu
export action send_alpha
export action send_mike
export action send_bravo
export action send_kilo
after send_bravo {
}
"""

_EXPECTED_ORDER = [
    ("warning", "monitors", "send_alpha"),
    ("warning", "monitors", "send_kilo"),
    ("warning", "monitors", "send_mike"),
    ("warning", "monitors", "send_zulu"),
    ("warning", "shim", None),
    ("info", "serdes", "zz_deser"),
    ("info", "serdes", "zz_ser"),
    ("info", "module", "role_alpha"),
    ("info", "module", "role_mike"),
    ("info", "module", "role_zeta"),
]

# Two seeds under which the unsorted issues came in different orders: measured
# on this fixture before the sort, every seed from 0 to 9 gave its own order.
_SEEDS = ("0", "1")


def _write_order_fixture(root: Path) -> None:
    """Write the ``ordp`` protocol, whose real checks raise every issue above."""
    write_protocol_file(root, "ordp", "ordp_entity.ivy", _ENTITY_SOURCE)
    write_protocol_file(root, "ordp", "ordp_exports.ivy", _EXPORTS_SOURCE)


def _files_of(folder: str) -> tuple[list[str], None]:
    """The folder's files as the tool gives them: absolute, found by a search."""
    return [os.path.join(folder, name) for name in find_ivy_files(folder)], None


def _issue_order(reply: dict) -> list:
    """`(severity, pattern, related)` for each issue of a validate reply."""
    return [(i["severity"], i["pattern"], i["related"]) for i in reply["issues"]]


def test_validate_orders_real_issues_by_severity_check_and_subject(tmp_path):
    _write_order_fixture(tmp_path)
    reply = handle_pattern_analysis(
        str(tmp_path), {"protocol": "ordp", "mode": "validate"}, _files_of
    )
    assert reply["success"] is True
    assert _issue_order(reply) == _EXPECTED_ORDER


def _issue(severity, pattern, related, message):
    return PatternValidationIssue(
        severity=severity, pattern=pattern, message=message, related=related
    )


def test_validate_all_orders_every_branch_of_the_key(monkeypatch):
    """Each check returns built issues; ``validate_all`` returns them sorted.

    The monitors check returns issues whose pattern is MODULE and the shim check
    ones whose pattern is SERDES, so a check ranked by its pattern instead of its
    place in ``validate_all`` puts the shim's warnings first.
    """
    xref = PatternCrossReferencer(PatternValidationResult(protocol="synthetic"))
    by_check = {
        "validate_serdes_coverage": [
            _issue("info", PatternKind.SERDES, "r", "info-serdes"),
            _issue("hint", PatternKind.SERDES, "r", "hint-serdes"),
        ],
        "validate_monitor_coverage": [
            _issue("warning", PatternKind.MODULE, None, "warning-monitors-null"),
            _issue("warning", PatternKind.MODULE, "r", "warning-monitors-r"),
            _issue("note", PatternKind.MONITORS, "r", "note-monitors"),
        ],
        "validate_shim_completeness": [
            _issue("warning", PatternKind.SERDES, "r", "warning-shim-2"),
            _issue("warning", PatternKind.SERDES, "r", "warning-shim-1"),
            _issue("hint", PatternKind.SHIM, "r", "hint-shim"),
        ],
        "validate_module_instances": [
            _issue("error", PatternKind.MODULE, "z", "error-module"),
        ],
    }
    for name, issues in by_check.items():
        monkeypatch.setattr(xref, name, lambda issues=issues: list(issues))

    assert [i.message for i in xref.validate_all()] == [
        "error-module",
        "warning-monitors-r",
        "warning-monitors-null",
        "warning-shim-1",
        "warning-shim-2",
        "info-serdes",
        "hint-serdes",
        "hint-shim",
        "note-monitors",
    ]


def test_validate_all_breaks_a_tie_by_file_then_line(monkeypatch):
    """Issues equal up to their message come by file, then by line, nulls last.

    The serdes check returns them in the reverse of that order, which a stable
    sort on the rest of the key would keep.
    """
    xref = PatternCrossReferencer(PatternValidationResult(protocol="synthetic"))
    places = [
        (None, None),
        (None, 3),
        ("b.ivy", None),
        ("b.ivy", 7),
        ("b.ivy", 0),
        ("a.ivy", 12),
    ]
    issues = [
        PatternValidationIssue(
            severity="info",
            pattern=PatternKind.SERDES,
            message="same",
            file=file,
            line=line,
            related="r",
        )
        for file, line in places
    ]
    monkeypatch.setattr(xref, "validate_serdes_coverage", lambda: list(issues))
    for name in (
        "validate_monitor_coverage",
        "validate_shim_completeness",
        "validate_module_instances",
    ):
        monkeypatch.setattr(xref, name, lambda: [])

    assert [(i.file, i.line) for i in xref.validate_all()] == [
        ("a.ivy", 12),
        ("b.ivy", 0),
        ("b.ivy", 7),
        ("b.ivy", None),
        (None, 3),
        (None, None),
    ]


_CHILD_CODE = """
import json, sys
sys.path.insert(0, {ivy_lsp_root!r})
from ivy_lsp.core.analysis.patterns import handle_pattern_analysis
from tests.test_validate_issue_order import _files_of
call = {{"protocol": "ordp", "mode": "validate"}}
reply = handle_pattern_analysis({root!r}, call, _files_of)
order = [[i["severity"], i["pattern"], i["related"]] for i in reply["issues"]]
print(json.dumps(order))
"""


def _order_under_seed(root: Path, seed: str) -> list:
    """Run validate on the fixture in a child process with one hash seed."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "IVY_SESSION_ID")
    }
    env["PYTHONHASHSEED"] = seed
    code = _CHILD_CODE.format(ivy_lsp_root=str(_IVY_LSP_ROOT), root=str(root))
    child = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert child.returncode == 0, child.stderr
    return json.loads(child.stdout)


def test_validate_order_does_not_follow_the_hash_seed(tmp_path):
    _write_order_fixture(tmp_path)
    first, second = (_order_under_seed(tmp_path, seed) for seed in _SEEDS)
    assert first == second
