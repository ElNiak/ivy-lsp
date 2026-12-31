"""Tests for textDocument/signatureHelp feature."""

from types import SimpleNamespace

from lsprotocol.types import Position


class TestSignatureHelpImport:
    def test_import(self):
        from ivy_lsp.lsp.signature_help import compute_signature_help

        assert compute_signature_help is not None


def _help_for(line, character, detail="(a:t, b:t, c:t)"):
    """Ask for help on one line, with an index that knows every name.

    Returns:
        ``(the names looked up, the help)``. Each name's row has *detail*.
    """
    from ivy_lsp.lsp.signature_help import compute_signature_help

    asked = []

    def _lookup(name):
        asked.append(name)
        return [SimpleNamespace(symbol=SimpleNamespace(detail=detail))]

    indexer = SimpleNamespace(lookup_symbol=_lookup)
    return asked, compute_signature_help(indexer, [line], Position(0, character))


class TestParseParams:
    def _parameters(self, detail):
        """The labels of the parameters shown for a row with *detail*, or None."""
        _, shown = _help_for("send(", 5, detail)
        parameters = shown.signatures[0].parameters
        return None if parameters is None else [p.label for p in parameters]

    def test_parse_simple_params(self):
        """Parse '(x:t, y:t)' into parameter list."""
        assert self._parameters("(src:cid, dst:cid)") == ["src:cid", "dst:cid"]

    def test_parse_action_detail(self):
        """Parse 'action send(src:cid, dst:cid)' detail."""
        shown = self._parameters("action send(src:cid, dst:cid)")
        assert shown == ["src:cid", "dst:cid"]

    def test_parse_no_params(self):
        """Detail without parentheses yields no parameters."""
        assert self._parameters("relation") is None
        assert self._parameters("enum: a, b") is None
        assert self._parameters(None) is None

    def test_parse_empty_parens(self):
        """Empty parentheses yield no parameters."""
        assert self._parameters("()") is None

    def test_parse_three_params(self):
        """Three parameter signature."""
        shown = self._parameters("(a:nat, b:nat, c:nat)")
        assert shown == ["a:nat", "b:nat", "c:nat"]


class TestComputeSignatureHelp:
    def test_trigger_on_open_paren(self, tmp_path):
        """Cursor right after '(' triggers signature help."""
        from ivy_lsp.core.indexer.include_resolver import IncludeResolver
        from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
        from ivy_lsp.lsp.signature_help import compute_signature_help

        source = "#lang ivy1.7\naction send(dst:cid)\nafter init { send( }\n"
        (tmp_path / "a.ivy").write_text(source)
        parser = IvyParserWrapper()
        resolver = IncludeResolver(str(tmp_path))
        indexer = WorkspaceIndexer(str(tmp_path), parser, resolver)
        indexer.index_workspace()

        lines = source.split("\n")
        # Cursor right after "send(" on line 2
        result = compute_signature_help(indexer, lines, Position(line=2, character=18))
        assert result is not None
        assert len(result.signatures) >= 1
        assert "send" in result.signatures[0].label

    def test_no_symbol_returns_none(self):
        """Cursor not in a call context returns None."""
        from ivy_lsp.lsp.signature_help import compute_signature_help

        lines = ["#lang ivy1.7", "type cid"]
        result = compute_signature_help(None, lines, Position(line=1, character=5))
        assert result is None

    def test_active_parameter_index(self, tmp_path):
        """After comma, active parameter should advance."""
        from ivy_lsp.core.indexer.include_resolver import IncludeResolver
        from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
        from ivy_lsp.lsp.signature_help import compute_signature_help

        # Write a valid file so the parser indexes foo with full detail
        indexed_source = (
            "#lang ivy1.7\n"
            "type cid\n"
            "type pkt_num\n"
            "action foo(a:cid, b:cid, c:pkt_num)\n"
        )
        (tmp_path / "a.ivy").write_text(indexed_source)
        parser = IvyParserWrapper()
        resolver = IncludeResolver(str(tmp_path))
        indexer = WorkspaceIndexer(str(tmp_path), parser, resolver)
        indexer.index_workspace()

        # Simulate the user typing a call with 2 commas (3rd param active)
        editing_lines = [
            "#lang ivy1.7",
            "type cid",
            "type pkt_num",
            "action foo(a:cid, b:cid, c:pkt_num)",
            "after init { foo(x, y, }",
        ]
        # Line 4: "after init { foo(x, y, }" -- cursor after last comma+space
        result = compute_signature_help(
            indexer, editing_lines, Position(line=4, character=23)
        )
        assert result is not None
        assert result.signatures[0].active_parameter == 2

    def test_active_parameter_clamped_when_excess_commas(self, tmp_path):
        """Extra commas beyond parameter count clamp active_parameter."""
        from ivy_lsp.core.indexer.include_resolver import IncludeResolver
        from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
        from ivy_lsp.lsp.signature_help import compute_signature_help

        source = "#lang ivy1.7\ntype cid\naction send(dst:cid)\n"
        (tmp_path / "a.ivy").write_text(source)
        parser = IvyParserWrapper()
        resolver = IncludeResolver(str(tmp_path))
        indexer = WorkspaceIndexer(str(tmp_path), parser, resolver)
        indexer.index_workspace()

        # send has 1 param, but cursor is after 3 commas
        editing_lines = [
            "#lang ivy1.7",
            "type cid",
            "action send(dst:cid)",
            "after init { send(a, b, c, }",
        ]
        result = compute_signature_help(
            indexer, editing_lines, Position(line=3, character=27)
        )
        assert result is not None
        # active_parameter on SignatureHelp must be clamped to max valid index (0)
        assert result.active_parameter <= 0


class TestSignatureHelpHandler:
    async def test_the_registered_handler_answers_a_request(self, tmp_path):
        """A wrong argument would give no help: the handler catches every error."""
        from lsprotocol import types as lsp

        from ivy_lsp.core.indexer.include_resolver import IncludeResolver
        from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
        from ivy_lsp.lsp.signature_help import register

        source = "#lang ivy1.7\ntype cid\naction send(src:cid, dst:cid)\n"
        edited = source + "after init { send(a, }\n"
        path = tmp_path / "a.ivy"
        path.write_text(source)
        indexer = WorkspaceIndexer(
            str(tmp_path), IvyParserWrapper(), IncludeResolver(str(tmp_path))
        )
        indexer.index_workspace()
        handlers = {}
        server = SimpleNamespace(
            indexer=indexer,
            workspace=SimpleNamespace(
                get_text_document=lambda uri: SimpleNamespace(source=edited)
            ),
            feature=lambda name, *_options: (
                lambda handler: handlers.setdefault(name, handler)
            ),
        )
        register(server)

        result = await handlers[lsp.TEXT_DOCUMENT_SIGNATURE_HELP](
            lsp.SignatureHelpParams(
                text_document=lsp.TextDocumentIdentifier(uri=path.as_uri()),
                position=Position(line=3, character=21),
            )
        )
        assert result is not None
        assert result.signatures[0].label == "send(src:cid, dst:cid)"
        assert result.active_parameter == 1


class TestFindCallContext:
    def _call(self, line, character):
        """The called name that is looked up, and the index of its active parameter."""
        (name,), shown = _help_for(line, character)
        return name, shown.active_parameter

    def test_simple_call(self):
        assert self._call("send(x", 6) == ("send", 0)

    def test_second_param(self):
        assert self._call("send(x, y", 9) == ("send", 1)

    def test_nested_parens(self):
        assert self._call("foo(bar(x), ", 12) == ("foo", 1)

    def test_no_open_paren(self):
        assert _help_for("type cid", 5) == ([], None)

    def test_no_function_name(self):
        assert _help_for("(x + y)", 4) == ([], None)
