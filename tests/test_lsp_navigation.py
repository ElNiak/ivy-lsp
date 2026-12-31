"""Tests for go-to-definition on include lines and on declaration lines."""

from unittest.mock import MagicMock

from lsprotocol import types as lsp

from ivy_lsp.lsp.navigation.definition import goto_definition


def _go(line, word, resolved=None):
    """Go to the definition of *word* on *line*, with an index that holds no row.

    Returns:
        ``(the definition, the resolver)``. The resolver finds *resolved*.
    """
    indexer = MagicMock()
    indexer.lookup_symbol.return_value = []
    indexer.resolver.resolve.return_value = resolved
    position = lsp.Position(0, line.index(word))
    return goto_definition(indexer, "/ws/a.ivy", position, [line]), indexer.resolver


class TestDefinitionInclude:
    """H5: Include lines should be detected."""

    def test_include_line_detected(self):
        found, resolver = _go(
            "include collections", "collections", "/lib/collections.ivy"
        )
        assert found.uri == "file:///lib/collections.ivy"
        resolver.resolve.assert_called_once_with("collections", "/ws/a.ivy")

    def test_include_with_indent(self):
        found, resolver = _go("    include order", "order", "/lib/order.ivy")
        assert found.uri == "file:///lib/order.ivy"
        resolver.resolve.assert_called_once_with("order", "/ws/a.ivy")

    def test_non_include_not_matched(self):
        found, resolver = _go("action send_pkt", "send_pkt", "/lib/send_pkt.ivy")
        assert found.uri == "file:///ws/a.ivy"
        resolver.resolve.assert_not_called()


class TestDefinitionSelfDeclaration:
    """H6: Declaration lines should be detected."""

    def test_declaration_keyword_detected(self):
        lines = [
            ("relation stream_seen(C:cid, S:stream_id)", "stream_seen"),
            ("action send_pkt(dst:ip.endpoint)", "send_pkt"),
            ("type cid", "cid"),
            ("function get_val(x:t) : t", "get_val"),
            ("individual my_var : nat", "my_var"),
            ("module quic_frame", "quic_frame"),
            ("object quic_stack", "quic_stack"),
            ("isolate quic_server_test", "quic_server_test"),
        ]
        for line, name in lines:
            found, _ = _go(line, name)
            assert found is not None, f"Failed to match: {line}"
            assert found.uri == "file:///ws/a.ivy"
            start = line.index(name)
            assert found.range == lsp.Range(
                lsp.Position(0, start), lsp.Position(0, start + len(name))
            )

    def test_non_declaration_not_matched(self):
        for line, name in [("require x > 0", "x"), ("ensure y", "y")]:
            found, _ = _go(line, name)
            assert found is None, line
