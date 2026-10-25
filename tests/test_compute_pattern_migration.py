"""Inline pattern checks (_finalize, exported-action monitor) in compute_diagnostics.

The pattern checks now emit IvyDiagnostic with registered codes.
The function returns List[lsp.Diagnostic]; the check is that the
returned lsp.Diagnostic objects carry the canonical code (set by
IvyDiagnostic.to_lsp()) and the registry-specified source string.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ivy_lsp.core.diagnostics.codes import DIAGNOSTIC_REGISTRY
from ivy_lsp.lsp.diagnostics.compute import compute_diagnostics

pytestmark = pytest.mark.unit


# Source that:
#  - triggers _finalize check  (file named "test_*", has export action, no _finalize)
#  - triggers noMonitor check  (action foo defined AND exported, no before,
#    after or around monitor)
SOURCE_EXPORT_NO_MONITOR_NO_FINALIZE = (
    "#lang ivy1.7\n" "action foo = { }\n" "export action foo\n"
)


def _make_parse_result_success() -> MagicMock:
    """Return a parse_result stub that signals successful parse with no errors."""
    pr = MagicMock()
    pr.success = True
    pr.errors = []
    pr.lexer_errors = []
    return pr


def test_missing_finalize_emits_registered_code(tmp_path: Path):
    """The _finalize check must produce an ivy.action.missingFinalize diagnostic."""
    f = tmp_path / "test_foo.ivy"
    f.write_text(SOURCE_EXPORT_NO_MONITOR_NO_FINALIZE)

    diags = compute_diagnostics(
        parser=None,
        source=SOURCE_EXPORT_NO_MONITOR_NO_FINALIZE,
        filepath=str(f),
        parse_result=_make_parse_result_success(),
    )

    codes = [getattr(d, "code", None) for d in diags]
    assert (
        "ivy.action.missingFinalize" in codes
    ), f"Expected ivy.action.missingFinalize in diagnostic codes, got: {codes}"


def test_exported_action_without_monitor_emits_registered_code(tmp_path: Path):
    """ivy.action.noMonitor code must appear when exported action has no monitor."""
    f = tmp_path / "test_bar.ivy"
    f.write_text(SOURCE_EXPORT_NO_MONITOR_NO_FINALIZE)

    diags = compute_diagnostics(
        parser=None,
        source=SOURCE_EXPORT_NO_MONITOR_NO_FINALIZE,
        filepath=str(f),
        parse_result=_make_parse_result_success(),
    )

    codes = [getattr(d, "code", None) for d in diags]
    assert (
        "ivy.action.noMonitor" in codes
    ), f"Expected ivy.action.noMonitor in diagnostic codes, got: {codes}"
    messages = [
        d.message for d in diags if getattr(d, "code", None) == "ivy.action.noMonitor"
    ]
    assert messages == [
        "Exported action 'foo' has no before, after or around monitor in this file."
    ]


def test_pattern_diagnostics_use_canonical_source(tmp_path: Path):
    """Source string on returned lsp.Diagnostic must match the registry descriptor.

    Specifically must be 'ivy-semantic', NOT 'ivy-pattern' (the old coined value).
    """
    f = tmp_path / "test_qux.ivy"
    f.write_text(SOURCE_EXPORT_NO_MONITOR_NO_FINALIZE)

    diags = compute_diagnostics(
        parser=None,
        source=SOURCE_EXPORT_NO_MONITOR_NO_FINALIZE,
        filepath=str(f),
        parse_result=_make_parse_result_success(),
    )

    pattern_codes = {"ivy.action.missingFinalize", "ivy.action.noMonitor"}
    pattern_diags = [d for d in diags if getattr(d, "code", None) in pattern_codes]

    assert pattern_diags, "Expected at least one pattern diagnostic to be emitted"

    for d in pattern_diags:
        # `lsp.Diagnostic.code` is typed as `int | str | None`; narrow to
        # the str case since registry lookups require it.
        assert isinstance(d.code, str), f"non-string code on diagnostic: {d.code!r}"
        descriptor = DIAGNOSTIC_REGISTRY[d.code]
        assert d.source == descriptor.source, (
            f"emit-site source {d.source!r} != descriptor source "
            f"{descriptor.source!r} for code {d.code}"
        )


def test_validation_error_propagates_through_pattern_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """ValueError from IvyDiagnostic.__post_init__ inside pattern checks must propagate.

    The pattern-checks block previously wrapped its emit sites in
    `except Exception: pass`, silently swallowing the validation errors
    raised by the Phase 1 IR migration. Regression for Phase 1 review
    issue 1 (compute.py:588).
    """
    monkeypatch.delitem(
        DIAGNOSTIC_REGISTRY, "ivy.action.missingFinalize", raising=False
    )

    f = tmp_path / "test_validation.ivy"
    f.write_text(SOURCE_EXPORT_NO_MONITOR_NO_FINALIZE)

    with pytest.raises(ValueError, match="not registered in DIAGNOSTIC_REGISTRY"):
        compute_diagnostics(
            parser=None,
            source=SOURCE_EXPORT_NO_MONITOR_NO_FINALIZE,
            filepath=str(f),
            parse_result=_make_parse_result_success(),
        )


# ---------------------------------------------------------------------------
# The emission path, not the enumeration
# ---------------------------------------------------------------------------
#
# Migrating the *enumeration* of exports to canonical `EXPORT_RE` recovered the
# 89.5% of the corpus that spells an export `export foo` rather than
# `export action foo`. That is only half of the check: the block that turns an
# enumerated export into a diagnostic kept two strict `export\s+action` literals
# of its own, so a recovered export reached the emission path and could not be
# anchored -- it fell to the `line=0` fallback, putting every recovered hint on
# the file's first line. A third literal gated the `_finalize` check the same
# way.
#
# These tests assert on the *diagnostic* -- its presence and its span -- rather
# than on the size of the export set. Measuring the set is what let the
# half-migration look complete: the set grew by 1,869 and not one of those
# entries could produce a usable diagnostic.

SOURCE_BARE_EXPORT = "#lang ivy1.7\naction foo = { }\nexport foo\n"
SOURCE_INLINE_EXPORT_ACTION = "#lang ivy1.7\nexport action foo = {\n    x := 1;\n}\n"
SOURCE_BARE_EXPORT_MONITORED = (
    "#lang ivy1.7\naction foo = { }\nexport foo\nafter foo { }\n"
)


def _no_monitor_diags(source: str, filepath: Path):
    diags = compute_diagnostics(
        parser=None,
        source=source,
        filepath=str(filepath),
        parse_result=_make_parse_result_success(),
    )
    return [d for d in diags if getattr(d, "code", None) == "ivy.action.noMonitor"]


class TestNoMonitorAnchorsOnTheExportToken:
    """The diagnostic must span the exported name, whichever spelling declared it."""

    def test_bare_export_anchors_on_the_name_not_line_zero(self, tmp_path: Path):
        """`export foo` is the common spelling and must not fall to `line=0`.

        Before the emission path was migrated this produced a hint spanning
        (0, 0)-(0, 80) -- the whole `#lang ivy1.7` line -- because the anchor
        search still required the literal `export action`.
        """
        f = tmp_path / "model_bare.ivy"
        f.write_text(SOURCE_BARE_EXPORT)

        diags = _no_monitor_diags(SOURCE_BARE_EXPORT, f)

        assert len(diags) == 1, f"expected one noMonitor hint, got {diags}"
        rng = diags[0].range
        assert rng.start.line == 2, (
            f"anchored at line {rng.start.line}, expected the `export foo` line (2). "
            "Line 0 means the anchor search failed and fell back."
        )
        assert (
            SOURCE_BARE_EXPORT.splitlines()[2][rng.start.character : rng.end.character]
            == "foo"
        ), "span does not cover the exported name"

    def test_inline_export_action_is_reported(self, tmp_path: Path):
        """`export action foo = { ... }` declares and exports on one line.

        Ticket 02's F2: the definition check looked for a separate
        `action foo` line, so the single-line form was silently exempt from the
        monitor check entirely -- no diagnostic at all, not a mis-anchored one.
        """
        f = tmp_path / "model_inline.ivy"
        f.write_text(SOURCE_INLINE_EXPORT_ACTION)

        diags = _no_monitor_diags(SOURCE_INLINE_EXPORT_ACTION, f)

        assert (
            len(diags) == 1
        ), f"an inline `export action` with no monitor must be reported; got {diags}"
        assert diags[0].range.start.line == 1

    def test_strict_spelling_keeps_its_token_span(self, tmp_path: Path):
        """The spelling that already worked must keep working."""
        f = tmp_path / "model_strict.ivy"
        f.write_text(SOURCE_EXPORT_NO_MONITOR_NO_FINALIZE)

        diags = _no_monitor_diags(SOURCE_EXPORT_NO_MONITOR_NO_FINALIZE, f)

        assert len(diags) == 1
        rng = diags[0].range
        assert rng.start.line == 2
        line = SOURCE_EXPORT_NO_MONITOR_NO_FINALIZE.splitlines()[2]
        assert line[rng.start.character : rng.end.character] == "foo"

    def test_a_monitored_bare_export_stays_silent(self, tmp_path: Path):
        """The permissive enumeration must not start reporting monitored actions.

        Without this, widening the patterns could be "confirmed" by a rise in
        findings that is really a rise in false positives.
        """
        f = tmp_path / "model_monitored.ivy"
        f.write_text(SOURCE_BARE_EXPORT_MONITORED)

        assert _no_monitor_diags(SOURCE_BARE_EXPORT_MONITORED, f) == []

    def test_an_export_of_an_action_declared_elsewhere_is_not_reported(
        self, tmp_path: Path
    ):
        """The same-file scope is the whole family's, not this block's quirk.

        Ruled 2026-09-10: keep it. Read this before deleting the test, because
        the check emits zero on the entire corpus and that looks like a defect
        twice over -- two passes concluded it was one, the second after writing
        the claim into a ticket.

        `ivy.action.noMonitor` has FOUR producers. Three are graph-driven
        (`compute_requirement_diagnostics`, `core/coverage_hints.py`, and the
        MCP mirror), this block is the coarse regex FALLBACK for when no graph
        is loaded, and `compute_diagnostics` dedupes them **per action rather
        than by code** so the fallback still fires on an unpopulated graph.
        **Every one of them scopes to actions declared in the file being
        checked.** This guard is how that reading is expressed here.

        Within that scope the check is correctly quiet: of 2,089 corpus
        exports only **2** are declared in the file that exports them, and both
        are monitored. No finding is missed.

        The 1,543 exports it drops are RE-EXPORTS of included actions. Covering
        them is a real design question, decided as "no" -- it would emit 1,543
        Hints across 229 files and would have to change all four producers
        together, or the LSP/MCP divergence ticket 02 F1 closed re-opens. Both
        narrower variants were measured and collapse: test-file scoping catches
        all 1,543 anyway, and "only where the file already monitors" saves 56.
        """
        source = "#lang ivy1.7\ninclude other_stack\nexport frame.ack.handle\n"
        f = tmp_path / "model_included.ivy"
        f.write_text(source)

        assert _no_monitor_diags(source, f) == []


def test_missing_finalize_sees_a_bare_export(tmp_path: Path):
    """The `_finalize` gate carried the same strict literal.

    A test file whose exports are all spelled `export foo` was exempt from the
    missing-`_finalize` warning, for the same reason and with the same blind
    spot.
    """
    f = tmp_path / "test_bare_export.ivy"
    f.write_text(SOURCE_BARE_EXPORT)

    diags = compute_diagnostics(
        parser=None,
        source=SOURCE_BARE_EXPORT,
        filepath=str(f),
        parse_result=_make_parse_result_success(),
    )

    codes = [getattr(d, "code", None) for d in diags]
    assert "ivy.action.missingFinalize" in codes, codes
