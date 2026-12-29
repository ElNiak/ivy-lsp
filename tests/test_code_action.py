"""Tests for textDocument/codeAction feature."""

from unittest.mock import MagicMock

from lsprotocol.types import (
    CodeActionKind,
    Diagnostic,
    DiagnosticSeverity,
    Position,
    Range,
)


class TestCodeActionImport:
    def test_import(self):
        from ivy_lsp.lsp.code_action import compute_code_actions

        assert compute_code_actions is not None


class TestMissingLangHeader:
    def test_quickfix_inserts_lang_header(self):
        """An 'ivy.syntax.missingLangHeader' diagnostic produces an insert action."""
        from ivy_lsp.lsp.code_action import compute_code_actions

        diag = Diagnostic(
            range=Range(start=Position(0, 0), end=Position(0, 0)),
            message="Missing #lang header",
            severity=DiagnosticSeverity.Warning,
            source="ivy-lsp",
            code="ivy.syntax.missingLangHeader",
        )
        source = "type cid\n"
        actions = compute_code_actions("file:///test.ivy", source, [diag])
        assert len(actions) >= 1
        fix = [a for a in actions if a.kind == CodeActionKind.QuickFix]
        assert len(fix) == 1
        assert "lang" in fix[0].title.lower()
        # Should have a workspace edit that inserts "#lang ivy1.7\n" at line 0
        edit = fix[0].edit
        assert edit is not None
        changes = edit.changes
        assert changes is not None
        assert "file:///test.ivy" in changes
        text_edit = changes["file:///test.ivy"][0]
        assert "#lang ivy1.7" in text_edit.new_text


class TestUnresolvedInclude:
    def test_quickfix_removes_include_line(self):
        """An 'ivy.module.unresolvedInclude' diagnostic produces a remove action."""
        from ivy_lsp.lsp.code_action import compute_code_actions

        diag = Diagnostic(
            range=Range(start=Position(2, 0), end=Position(2, 20)),
            message="Unresolved include: missing_file",
            severity=DiagnosticSeverity.Warning,
            source="ivy-lsp",
            code="ivy.module.unresolvedInclude",
        )
        source = "#lang ivy1.7\n\ninclude missing_file\ntype cid\n"
        actions = compute_code_actions("file:///test.ivy", source, [diag])
        fix = [a for a in actions if a.kind == CodeActionKind.QuickFix]
        assert len(fix) == 1
        assert "remove" in fix[0].title.lower() or "include" in fix[0].title.lower()

    def test_quickfix_last_line_include_no_trailing_newline(self):
        """Include on last line without trailing newline produces valid range."""
        from ivy_lsp.lsp.code_action import compute_code_actions

        diag = Diagnostic(
            range=Range(start=Position(1, 0), end=Position(1, 20)),
            message="Unresolved include: missing",
            severity=DiagnosticSeverity.Warning,
            source="ivy-lsp",
            code="ivy.module.unresolvedInclude",
        )
        source = "#lang ivy1.7\ninclude missing"  # No trailing newline
        actions = compute_code_actions("file:///test.ivy", source, [diag])
        fix = [a for a in actions if a.kind == CodeActionKind.QuickFix]
        assert len(fix) == 1
        assert fix[0].edit is not None
        _changes = fix[0].edit.changes
        assert _changes is not None
        edit = _changes["file:///test.ivy"][0]
        # end_line should not exceed the last line index (1)
        assert edit.range.end.line <= 1

    def test_a_misspelt_include_can_be_removed_too(self):
        """The error that suggests a name offers that name, then the removal."""
        from ivy_lsp.lsp.code_action import compute_code_actions
        from ivy_lsp.lsp.diagnostics.compute import check_structural_issues

        indexer = MagicMock()
        indexer.resolver.resolve.return_value = None
        indexer.resolver.workspace_modules.return_value = {"cid_types"}
        source = "#lang ivy1.7\ninclude cid_typs\ntype cid\n"
        [diag] = check_structural_issues(source, "/ws/m.ivy", indexer=indexer)
        assert "Did you mean 'cid_types'?" in diag.message

        replace, remove = compute_code_actions("file:///ws/m.ivy", source, [diag])

        assert replace.title == "Replace with 'cid_types'"
        assert replace.kind == CodeActionKind.QuickFix
        assert replace.diagnostics == [diag]
        [edit] = replace.edit.changes["file:///ws/m.ivy"]
        assert edit.new_text == "cid_types"
        assert edit.range == Range(start=Position(1, 8), end=Position(1, 16))
        assert remove.title == "Remove unresolved include"
        [edit] = remove.edit.changes["file:///ws/m.ivy"]
        assert edit.new_text == ""
        assert edit.range == Range(start=Position(1, 0), end=Position(2, 0))

    def test_a_suggestion_without_its_data_is_only_removed(self):
        """A client may leave the data out, and the message is not read for it."""
        from ivy_lsp.lsp.code_action import compute_code_actions

        diag = Diagnostic(
            range=Range(start=Position(1, 8), end=Position(1, 16)),
            message="Cannot resolve include 'cid_typs'. Did you mean 'cid_types'?",
            code="ivy.include.nearMiss",
        )
        source = "#lang ivy1.7\ninclude cid_typs\n"
        [fix] = compute_code_actions("file:///ws/m.ivy", source, [diag])
        assert fix.title == "Remove unresolved include"


class TestNoMatchingDiagnostic:
    def test_no_actionable_diagnostics(self):
        """Diagnostics without known codes produce no actions."""
        from ivy_lsp.lsp.code_action import compute_code_actions

        diag = Diagnostic(
            range=Range(start=Position(0, 0), end=Position(0, 5)),
            message="Some other error",
            severity=DiagnosticSeverity.Error,
            source="ivy",
        )
        actions = compute_code_actions("file:///test.ivy", "", [diag])
        assert actions == []

    def test_empty_diagnostics(self):
        """No diagnostics produce no actions."""
        from ivy_lsp.lsp.code_action import compute_code_actions

        assert compute_code_actions("file:///test.ivy", "", []) == []

    def test_out_of_bounds_diagnostic_line(self):
        """Diagnostic with line beyond source produces no action."""
        from ivy_lsp.lsp.code_action import compute_code_actions

        diag = Diagnostic(
            range=Range(start=Position(99, 0), end=Position(99, 20)),
            message="Unresolved include",
            severity=DiagnosticSeverity.Warning,
            source="ivy-lsp",
            code="ivy.module.unresolvedInclude",
        )
        source = "#lang ivy1.7\ntype cid\n"
        actions = compute_code_actions("file:///test.ivy", source, [diag])
        assert actions == []


class TestDiagnosticCodeField:
    def test_missing_lang_header_has_code(self):
        """check_structural_issues sets code='ivy.syntax.missingLangHeader'."""
        from ivy_lsp.lsp.diagnostics.compute import check_structural_issues

        source = "type cid\n"
        diags = check_structural_issues(source, "/tmp/test.ivy")
        lang_diags = [d for d in diags if d.code == "ivy.syntax.missingLangHeader"]
        assert len(lang_diags) == 1

    def test_unresolved_include_has_code(self):
        """check_structural_issues sets code='ivy.module.unresolvedInclude'."""
        from ivy_lsp.lsp.diagnostics.compute import check_structural_issues

        # check_structural_issues requires an indexer whose
        # _resolver.resolve() returns None for unresolved includes.
        mock_indexer = MagicMock()
        mock_indexer.resolver.resolve.return_value = None

        source = "#lang ivy1.7\ninclude nonexistent\n"
        diags = check_structural_issues(source, "/tmp/test.ivy", indexer=mock_indexer)
        include_diags = [d for d in diags if d.code == "ivy.module.unresolvedInclude"]
        assert len(include_diags) == 1


class TestUnmatchedBraceQuickFix:
    def test_closing_brace_removes_offending_token(self):
        """Quickfix for "Unmatched closing brace" deletes the offending `}`."""
        from ivy_lsp.lsp.code_action import compute_code_actions

        # Line 1 = "}"; the `}` at col 0 is unmatched.
        source = "#lang ivy1.7\n}\n"
        diag = Diagnostic(
            range=Range(start=Position(1, 0), end=Position(1, 1)),
            message="Unmatched closing brace",
            severity=DiagnosticSeverity.Error,
            source="ivy-lint",
            code="ivy.syntax.unmatchedBrace",
            data={"offending_col": 0},
        )
        actions = compute_code_actions("file:///test.ivy", source, [diag])
        fix = [a for a in actions if a.kind == CodeActionKind.QuickFix]
        assert len(fix) == 1
        assert "remove" in fix[0].title.lower()
        edits = fix[0].edit.changes["file:///test.ivy"]
        assert len(edits) == 1
        edit = edits[0]
        # Edit deletes 1 character at the offending `}` position.
        assert edit.range.start.line == 1
        assert edit.range.start.character == 0
        assert edit.range.end.character == 1
        assert edit.new_text == ""

    def test_opening_brace_appends_closers_at_eof(self):
        """Quickfix for "Unmatched opening brace (N unclosed)" appends N `}` at EOF."""
        from ivy_lsp.lsp.code_action import compute_code_actions

        source = "#lang ivy1.7\nobject foo = {\nobject bar = {\n"
        diag = Diagnostic(
            range=Range(start=Position(2, 0), end=Position(2, 0)),
            message="Unmatched opening brace (2 unclosed)",
            severity=DiagnosticSeverity.Error,
            source="ivy-lint",
            code="ivy.syntax.unmatchedBrace",
            data={"unclosed_count": 2},
        )
        actions = compute_code_actions("file:///test.ivy", source, [diag])
        fix = [a for a in actions if a.kind == CodeActionKind.QuickFix]
        assert len(fix) == 1
        assert "closing brace" in fix[0].title.lower()
        edits = fix[0].edit.changes["file:///test.ivy"]
        assert len(edits) == 1
        edit = edits[0]
        # Insert at end of file.
        lines = source.split("\n")
        last_line = max(0, len(lines) - 1)
        assert edit.range.start.line == last_line
        # Snippet contains exactly 2 closing braces.
        assert edit.new_text.count("}") == 2


class TestMissingFinalizeQuickFix:
    def test_appends_finalize_skeleton_at_eof(self):
        """Quickfix appends an `export action _finalize` skeleton at end of file."""
        from ivy_lsp.lsp.code_action import compute_code_actions

        source = "#lang ivy1.7\nexport action send(x:t)\n"
        diag = Diagnostic(
            range=Range(start=Position(0, 0), end=Position(0, 0)),
            message="Test file has exports but no _finalize action.",
            severity=DiagnosticSeverity.Warning,
            source="ivy-semantic",
            code="ivy.action.missingFinalize",
        )
        actions = compute_code_actions("file:///x_test.ivy", source, [diag])
        fix = [a for a in actions if a.kind == CodeActionKind.QuickFix]
        assert len(fix) == 1
        assert "_finalize" in fix[0].title.lower() or "finalize" in fix[0].title.lower()
        edits = fix[0].edit.changes["file:///x_test.ivy"]
        assert len(edits) == 1
        edit = edits[0]
        # Insert at end of file (zero-width).
        lines = source.split("\n")
        last_line = max(0, len(lines) - 1)
        assert edit.range.start.line == last_line
        assert edit.range.end == edit.range.start
        # Skeleton content
        assert "export action _finalize" in edit.new_text


class TestNoQuickFixForAnUntaggedAssertion:
    def test_an_untagged_assertion_code_gets_no_action(self):
        """No diagnostic asks for an RFC tag, so no quick fix appends one.

        The missing-header diagnostic beside it still gets its fix, so the
        handler ran on both.
        """
        from ivy_lsp.lsp.code_action import compute_code_actions

        source = "\n  require x > 0;\n"
        untagged = Diagnostic(
            range=Range(start=Position(1, 2), end=Position(1, 16)),
            message="Assertion without an RFC tag",
            severity=DiagnosticSeverity.Hint,
            source="ivy-lsp-semantic",
            code="ivy.rfc.missingBracketTag",
        )
        header = Diagnostic(
            range=Range(start=Position(0, 0), end=Position(0, 0)),
            message="Missing #lang header",
            severity=DiagnosticSeverity.Warning,
            source="ivy-lsp",
            code="ivy.syntax.missingLangHeader",
        )
        actions = compute_code_actions("file:///test.ivy", source, [untagged, header])
        assert [a.title for a in actions] == ["Insert #lang ivy1.7 header"]


class TestNoMonitorQuickFix:
    """The fix inserts the action the hint names in its data."""

    SOURCE = "#lang ivy1.7\n\nobject frame = {}\naction frame.ack.handle = {}\n"

    @staticmethod
    def _hint(data):
        return Diagnostic(
            range=Range(start=Position(3, 7), end=Position(3, 23)),
            message="Action 'frame.ack.handle' has no requirement constraining it",
            severity=DiagnosticSeverity.Hint,
            source="ivy-semantic",
            code="ivy.action.noMonitor",
            data=data,
        )

    def test_inserts_a_monitor_for_the_dotted_action_its_data_names(self):
        from ivy_lsp.lsp.code_action import compute_code_actions

        hint = self._hint({"action": "frame.ack.handle"})
        actions = compute_code_actions("file:///f.ivy", self.SOURCE, [hint])
        (fix,) = [a for a in actions if a.kind == CodeActionKind.QuickFix]
        assert fix.title == "Add after monitor for 'frame.ack.handle'"
        (edit,) = fix.edit.changes["file:///f.ivy"]
        assert edit.range.start.line == 4
        assert edit.new_text.startswith("\nafter frame.ack.handle {\n")

    def test_offers_no_fix_when_its_data_names_no_action(self):
        """The missing-header diagnostic beside it still gets its fix."""
        from ivy_lsp.lsp.code_action import compute_code_actions

        header = Diagnostic(
            range=Range(start=Position(0, 0), end=Position(0, 0)),
            message="Missing #lang header",
            severity=DiagnosticSeverity.Warning,
            source="ivy-lsp",
            code="ivy.syntax.missingLangHeader",
        )
        actions = compute_code_actions(
            "file:///f.ivy", self.SOURCE, [self._hint(None), header]
        )
        assert [a.title for a in actions] == ["Insert #lang ivy1.7 header"]


class TestNoMonitorQuickFixPlacement:
    """The monitor goes where the declaration ends, spelled as its own scope writes it.

    The hint's range spans the declaration's name; its data names the action,
    qualified or by its leaf. Lines and columns are 0-based, as on the wire.
    """

    NESTED = (
        "#lang ivy1.7\n\n"
        "object frame = {\n"
        "    object ping = {\n"
        "        action handle(f:frame.ping)\n"
        "\n"
        "        around handle {\n"
        "        }\n"
        "    }\n"
        "}\n"
    )
    NESTED_MONITOR = "\n        after handle {\n            ensure ...\n        }\n"

    @staticmethod
    def _hint(line, start, end, action):
        return Diagnostic(
            range=Range(start=Position(line, start), end=Position(line, end)),
            message=f"Action '{action}' has no requirement constraining it",
            severity=DiagnosticSeverity.Hint,
            source="ivy-semantic",
            code="ivy.action.noMonitor",
            data={"action": action},
        )

    @staticmethod
    def _only_edit(source, hint):
        from ivy_lsp.lsp.code_action import compute_code_actions

        (fix,) = compute_code_actions("file:///f.ivy", source, [hint])
        (edit,) = fix.edit.changes["file:///f.ivy"]
        return fix, edit

    def test_a_multi_line_body_gets_its_monitor_after_its_closing_brace(self):
        source = (
            "#lang ivy1.7\n\n" "action enqueue_frame(f:bool) = {\n" "    x := f\n" "}\n"
        )
        fix, edit = self._only_edit(source, self._hint(2, 7, 20, "enqueue_frame"))
        assert fix.title == "Add after monitor for 'enqueue_frame'"
        assert edit.range == Range(start=Position(5, 0), end=Position(5, 0))
        assert edit.new_text == "\nafter enqueue_frame {\n    ensure ...\n}\n"

    def test_a_nested_action_named_by_its_qualified_name_is_written_in_its_scope(
        self,
    ):
        fix, edit = self._only_edit(
            self.NESTED, self._hint(4, 15, 21, "frame.ping.handle")
        )
        assert fix.title == "Add after monitor for 'frame.ping.handle'"
        assert edit.range == Range(start=Position(5, 0), end=Position(5, 0))
        assert edit.new_text == self.NESTED_MONITOR

    def test_a_nested_action_named_by_its_leaf_is_written_in_its_scope(self):
        fix, edit = self._only_edit(self.NESTED, self._hint(4, 15, 21, "handle"))
        assert fix.title == "Add after monitor for 'handle'"
        assert edit.range == Range(start=Position(5, 0), end=Position(5, 0))
        assert edit.new_text == self.NESTED_MONITOR

    def test_a_nested_multi_line_body_gets_its_monitor_inside_the_object(self):
        source = (
            "#lang ivy1.7\n\n"
            "object frame = {\n"
            "    action handle(f:this) = {\n"
            "        x := 1\n"
            "    }\n"
            "}\n"
        )
        fix, edit = self._only_edit(source, self._hint(3, 11, 17, "frame.handle"))
        assert edit.range == Range(start=Position(6, 0), end=Position(6, 0))
        assert edit.new_text == "\n    after handle {\n        ensure ...\n    }\n"

    def test_a_module_body_action_is_written_in_the_module(self):
        source = (
            "#lang ivy1.7\n\n"
            "module counter(t) = {\n"
            "    action bump = {\n"
            "        x := x + 1\n"
            "    }\n"
            "}\n"
        )
        fix, edit = self._only_edit(source, self._hint(3, 11, 15, "counter.bump"))
        assert fix.title == "Add after monitor for 'counter.bump'"
        assert edit.range == Range(start=Position(6, 0), end=Position(6, 0))
        assert edit.new_text == "\n    after bump {\n        ensure ...\n    }\n"

    def test_a_declaration_spanning_lines_gets_its_monitor_after_its_returns(self):
        source = (
            "#lang ivy1.7\n\n"
            "action send(a:t,\n"
            "            b:t)\n"
            "    returns (r:t)\n"
            "\n"
            "export send\n"
        )
        fix, edit = self._only_edit(source, self._hint(2, 7, 11, "send"))
        assert edit.range == Range(start=Position(5, 0), end=Position(5, 0))
        assert edit.new_text == "\nafter send {\n    ensure ...\n}\n"

    def test_a_hint_on_no_declaration_keeps_the_line_after_it(self):
        """The regex fallback's hint sits on its export line."""
        source = (
            "#lang ivy1.7\n\n"
            "export ping\n"
            "\n"
            "action ping = {\n"
            "    x := 1\n"
            "}\n"
        )
        fix, edit = self._only_edit(source, self._hint(2, 7, 11, "ping"))
        assert edit.range == Range(start=Position(3, 0), end=Position(3, 0))
        assert edit.new_text == "\nafter ping {\n    ensure ...\n}\n"

    def test_without_the_ivy_lexer_the_fix_keeps_the_line_after_the_hint(
        self, monkeypatch, caplog
    ):
        """One warning for the request; the fix beside the hints is still offered."""
        import logging
        import sys

        from ivy_lsp.lsp.code_action import compute_code_actions

        monkeypatch.setitem(sys.modules, "ivy.ivy_lexer", None)
        source = (
            "#lang ivy1.7\n\n"
            "action enqueue_frame(f:bool) = {\n"
            "    x := f\n"
            "}\n"
            "action other = {\n"
            "}\n"
        )
        header = Diagnostic(
            range=Range(start=Position(0, 0), end=Position(0, 0)),
            message="Missing #lang header",
            severity=DiagnosticSeverity.Warning,
            source="ivy-lsp",
            code="ivy.syntax.missingLangHeader",
        )
        hints = [
            self._hint(2, 7, 20, "enqueue_frame"),
            self._hint(5, 7, 12, "other"),
        ]
        with caplog.at_level(logging.WARNING, logger="ivy_lsp.lsp.code_action"):
            actions = compute_code_actions("file:///f.ivy", source, [*hints, header])
        assert [a.title for a in actions] == [
            "Add after monitor for 'enqueue_frame'",
            "Add after monitor for 'other'",
            "Insert #lang ivy1.7 header",
        ]
        edits = [a.edit.changes["file:///f.ivy"][0] for a in actions[:2]]
        assert [e.range for e in edits] == [
            Range(start=Position(3, 0), end=Position(3, 0)),
            Range(start=Position(6, 0), end=Position(6, 0)),
        ]
        assert edits[0].new_text == "\nafter enqueue_frame {\n    ensure ...\n}\n"
        warnings = [
            r
            for r in caplog.records
            if r.name == "ivy_lsp.lsp.code_action" and r.levelno == logging.WARNING
        ]
        assert len(warnings) == 1
