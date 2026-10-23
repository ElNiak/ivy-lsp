"""Tests for ExportImportInfo data structure and light-mode extraction."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from ivy_lsp.core.analysis.light_mode_extractor import extract_exports_imports_light
from ivy_lsp.core.analysis.requirement_extractor import extract_exports_imports_full
from ivy_lsp.core.analysis.test_scope import ExportImportInfo


class TestExportImportInfoCreation:
    def test_create_empty(self):
        info = ExportImportInfo(file="/test/file.ivy")
        assert info.file == "/test/file.ivy"
        assert info.exports == []
        assert info.imports == []
        assert info.export_lines == {}
        assert info.import_lines == {}

    def test_create_with_exports(self):
        info = ExportImportInfo(
            file="/test/file.ivy",
            exports=["quic.send", "quic.recv"],
            export_lines={"quic.send": 10, "quic.recv": 15},
        )
        assert info.exports == ["quic.send", "quic.recv"]
        assert info.export_lines["quic.send"] == 10

    def test_create_with_imports(self):
        info = ExportImportInfo(
            file="/test/file.ivy",
            imports=["tls.handshake"],
            import_lines={"tls.handshake": 20},
        )
        assert info.imports == ["tls.handshake"]
        assert info.import_lines["tls.handshake"] == 20

    def test_has_exports_true(self):
        info = ExportImportInfo(
            file="/test/file.ivy",
            exports=["quic.send"],
        )
        assert info.has_exports is True

    def test_has_exports_false(self):
        info = ExportImportInfo(file="/test/file.ivy")
        assert info.has_exports is False


class TestLightModeExportExtraction:
    """Tests for regex-based export/import extraction."""

    def test_single_export(self):
        source = "export quic.send\n"
        info = extract_exports_imports_light(source, "/test.ivy")
        assert info.exports == ["quic.send"]
        assert info.export_lines == {"quic.send": 0}
        assert info.imports == []

    def test_single_import(self):
        source = "import tls.handshake\n"
        info = extract_exports_imports_light(source, "/test.ivy")
        assert info.imports == ["tls.handshake"]
        assert info.import_lines == {"tls.handshake": 0}
        assert info.exports == []

    def test_multiple_exports(self):
        source = "export quic.send\nexport quic.recv\nexport quic.close\n"
        info = extract_exports_imports_light(source, "/test.ivy")
        assert info.exports == ["quic.send", "quic.recv", "quic.close"]
        assert info.export_lines == {"quic.send": 0, "quic.recv": 1, "quic.close": 2}

    def test_multiple_imports(self):
        source = "import tls.handshake\nimport quic.connection\n"
        info = extract_exports_imports_light(source, "/test.ivy")
        assert info.imports == ["tls.handshake", "quic.connection"]
        assert info.import_lines == {"tls.handshake": 0, "quic.connection": 1}

    def test_exports_imports_with_surrounding_code(self):
        source = (
            "type packet\n"
            "export quic.send\n"
            "action handle(p: packet) = {\n"
            "    require p.valid;\n"
            "}\n"
            "import tls.handshake\n"
        )
        info = extract_exports_imports_light(source, "/test.ivy")
        assert info.exports == ["quic.send"]
        assert info.export_lines == {"quic.send": 1}
        assert info.imports == ["tls.handshake"]
        assert info.import_lines == {"tls.handshake": 5}

    def test_empty_source(self):
        info = extract_exports_imports_light("", "/test.ivy")
        assert info.exports == []
        assert info.imports == []
        assert info.export_lines == {}
        assert info.import_lines == {}
        assert info.file == "/test.ivy"

    def test_indented_export_import(self):
        source = "    export quic.send\n    import tls.recv\n"
        info = extract_exports_imports_light(source, "/test.ivy")
        assert info.exports == ["quic.send"]
        assert info.imports == ["tls.recv"]

    def test_commented_lines_not_matched(self):
        source = (
            "# export quic.send\n"
            "export quic.recv\n"
            "# import tls.fake\n"
            "import tls.real\n"
        )
        info = extract_exports_imports_light(source, "/test.ivy")
        assert info.exports == ["quic.recv"]
        assert info.imports == ["tls.real"]

    def test_action_export_form(self):
        source = "action export quic.send\naction import tls.handshake\n"
        info = extract_exports_imports_light(source, "/test.ivy")
        assert info.exports == ["quic.send"]
        assert info.export_lines == {"quic.send": 0}
        assert info.imports == ["tls.handshake"]
        assert info.import_lines == {"tls.handshake": 1}

    def test_mixed_forms(self):
        source = (
            "export quic.send\n"
            "action export quic.recv\n"
            "import tls.handshake\n"
            "action import quic.connection\n"
        )
        info = extract_exports_imports_light(source, "/test.ivy")
        assert info.exports == ["quic.send", "quic.recv"]
        assert info.imports == ["tls.handshake", "quic.connection"]
        assert info.file == "/test.ivy"

    def test_keyword_after_export_form(self):
        source = (
            "#lang ivy1.7\n"
            "type t\n"
            "export action quic.send(x:t)\n"
            "import action tls.handshake(x:t)\n"
            "export action _finalize = {\n"
            "}\n"
        )
        info = extract_exports_imports_light(source, "/test.ivy")
        assert info.exports == ["quic.send", "_finalize"]
        assert info.export_lines == {"quic.send": 2, "_finalize": 4}
        assert info.imports == ["tls.handshake"]
        assert info.import_lines == {"tls.handshake": 3}


# ---------------------------------------------------------------------------
# Fake ivy.ivy_ast types for isinstance dispatch (full-mode tests)
# Pattern from tests/test_ast_enrichment.py:288-327
# ---------------------------------------------------------------------------


class _FakeExportDecl:
    """Stand-in for ivy.ivy_ast.ExportDecl."""

    pass


class _FakeExportDef:
    """Stand-in for ExportDef (child of ExportDecl.args)."""

    pass


class _FakeImportDecl:
    """Stand-in for ivy.ivy_ast.ImportDecl."""

    pass


class _FakeImportDef:
    """Stand-in for ImportDef (child of ImportDecl.args)."""

    pass


def _make_lineno(line: int, filename=None) -> SimpleNamespace:
    """Create a fake lineno with 1-based .line and an optional .filename."""
    if filename is None:
        return SimpleNamespace(line=line)
    return SimpleNamespace(line=line, filename=filename)


def _make_fake_ia_module() -> SimpleNamespace:
    """Fake ivy.ivy_ast with ExportDecl and ImportDecl."""
    return SimpleNamespace(
        ExportDecl=_FakeExportDecl,
        ImportDecl=_FakeImportDecl,
    )


def _patch_ivy_ast_for_exports():
    """Context manager patching sys.modules for import ivy.ivy_ast."""
    ia_module = _make_fake_ia_module()
    ivy_mock = SimpleNamespace(ivy_ast=ia_module)
    return patch.dict("sys.modules", {"ivy": ivy_mock, "ivy.ivy_ast": ia_module})


def _make_export_decl(names_and_lines):
    """Build _FakeExportDecl with ExportDef children.

    Args:
        names_and_lines: list of (name, 1_based_line) tuples.
            All defs in one decl share the decl's line number (last tuple's line).
    """
    decl = _FakeExportDecl()
    defs = []
    last_line = 1
    for name, line_1based in names_and_lines:
        defn = _FakeExportDef()
        defn.args = [SimpleNamespace(relname=name)]
        defs.append(defn)
        last_line = line_1based
    decl.args = defs
    decl.lineno = _make_lineno(last_line)
    return decl


def _make_import_decl(names_and_lines):
    """Build _FakeImportDecl with ImportDef children."""
    decl = _FakeImportDecl()
    defs = []
    last_line = 1
    for name, line_1based in names_and_lines:
        defn = _FakeImportDef()
        defn.args = [SimpleNamespace(relname=name)]
        defs.append(defn)
        last_line = line_1based
    decl.args = defs
    decl.lineno = _make_lineno(last_line)
    return decl


# ---------------------------------------------------------------------------
# Full-mode AST-based export/import extraction tests
# ---------------------------------------------------------------------------


FILEPATH = "/test/file.ivy"


class TestFullModeExportExtraction:
    """Tests for AST-based export/import extraction."""

    def test_returns_empty_for_none_ast(self):
        info = extract_exports_imports_full(None, FILEPATH, "")
        assert info.file == FILEPATH
        assert info.exports == []
        assert info.imports == []
        assert info.export_lines == {}
        assert info.import_lines == {}

    def test_returns_empty_for_ast_without_decls(self):
        class _NoDecls:
            pass

        info = extract_exports_imports_full(_NoDecls(), FILEPATH, "")
        assert info.exports == []
        assert info.imports == []

    def test_returns_empty_for_empty_decls(self):
        from unittest.mock import MagicMock

        ast_obj = MagicMock()
        ast_obj.decls = []
        info = extract_exports_imports_full(ast_obj, FILEPATH, "")
        assert info.exports == []
        assert info.imports == []

    def test_filepath_preserved(self):
        info = extract_exports_imports_full(None, "/custom/path.ivy", "")
        assert info.file == "/custom/path.ivy"

    def test_falls_back_to_light_mode_when_ivy_unavailable(self):
        source = "export quic.send\nimport tls.handshake\n"
        ast_obj = MagicMock()
        ast_obj.decls = [MagicMock()]

        with patch.dict("sys.modules", {"ivy": None, "ivy.ivy_ast": None}):
            info = extract_exports_imports_full(ast_obj, FILEPATH, source)

        assert info.exports == ["quic.send"]
        assert info.imports == ["tls.handshake"]
        assert info.file == FILEPATH

    def test_single_export_from_ast(self):
        export_decl = _make_export_decl([("quic.send", 5)])
        ast_obj = SimpleNamespace(decls=[export_decl])

        with _patch_ivy_ast_for_exports():
            info = extract_exports_imports_full(ast_obj, FILEPATH, "")

        assert info.exports == ["quic.send"]
        assert info.export_lines == {"quic.send": 4}  # 0-based
        assert info.imports == []

    def test_single_import_from_ast(self):
        import_decl = _make_import_decl([("tls.handshake", 10)])
        ast_obj = SimpleNamespace(decls=[import_decl])

        with _patch_ivy_ast_for_exports():
            info = extract_exports_imports_full(ast_obj, FILEPATH, "")

        assert info.imports == ["tls.handshake"]
        assert info.import_lines == {"tls.handshake": 9}  # 0-based
        assert info.exports == []

    def test_multiple_exports_same_decl(self):
        export_decl = _make_export_decl(
            [
                ("quic.send", 3),
                ("quic.recv", 3),  # same decl -> same line
            ]
        )
        ast_obj = SimpleNamespace(decls=[export_decl])

        with _patch_ivy_ast_for_exports():
            info = extract_exports_imports_full(ast_obj, FILEPATH, "")

        assert info.exports == ["quic.send", "quic.recv"]
        assert len(info.export_lines) == 2

    def test_mixed_exports_and_imports(self):
        export_decl = _make_export_decl([("quic.send", 5)])
        import_decl = _make_import_decl([("tls.handshake", 10)])
        ast_obj = SimpleNamespace(decls=[export_decl, import_decl])

        with _patch_ivy_ast_for_exports():
            info = extract_exports_imports_full(ast_obj, FILEPATH, "")

        assert info.exports == ["quic.send"]
        assert info.imports == ["tls.handshake"]
        assert info.file == FILEPATH

    def test_non_export_import_decls_ignored(self):
        other_decl = MagicMock()  # not a _FakeExportDecl or _FakeImportDecl
        ast_obj = SimpleNamespace(decls=[other_decl])

        with _patch_ivy_ast_for_exports():
            info = extract_exports_imports_full(ast_obj, FILEPATH, "")

        assert info.exports == []
        assert info.imports == []

    def test_decl_exception_logged_and_skipped(self):
        good_decl = _make_export_decl([("quic.send", 5)])

        class _BadExportDecl(_FakeExportDecl):
            @property
            def args(self):
                raise RuntimeError("boom")

        bad = _BadExportDecl()
        bad.lineno = _make_lineno(1)

        ast_obj = SimpleNamespace(decls=[good_decl, bad])

        with _patch_ivy_ast_for_exports():
            info = extract_exports_imports_full(ast_obj, FILEPATH, "")

        assert info.exports == ["quic.send"]

    def test_export_def_with_no_args_skipped(self):
        decl = _FakeExportDecl()
        defn = _FakeExportDef()
        defn.args = []
        decl.args = [defn]
        decl.lineno = _make_lineno(1)

        ast_obj = SimpleNamespace(decls=[decl])

        with _patch_ivy_ast_for_exports():
            info = extract_exports_imports_full(ast_obj, FILEPATH, "")

        assert info.exports == []

    def test_atom_with_rep_fallback(self):
        decl = _FakeExportDecl()
        defn = _FakeExportDef()
        defn.args = [SimpleNamespace(rep="quic.alt_send")]  # no .relname
        decl.args = [defn]
        decl.lineno = _make_lineno(3)

        ast_obj = SimpleNamespace(decls=[decl])

        with _patch_ivy_ast_for_exports():
            info = extract_exports_imports_full(ast_obj, FILEPATH, "")

        assert info.exports == ["quic.alt_send"]

    def test_decl_without_lineno_defaults_to_zero(self):
        decl = _FakeExportDecl()
        defn = _FakeExportDef()
        defn.args = [SimpleNamespace(relname="quic.send")]
        decl.args = [defn]
        # No lineno attribute

        ast_obj = SimpleNamespace(decls=[decl])

        with _patch_ivy_ast_for_exports():
            info = extract_exports_imports_full(ast_obj, FILEPATH, "")

        assert info.exports == ["quic.send"]
        assert info.export_lines["quic.send"] == 0


class TestFullModeRowsHoldTheFilesOwnDeclarations:
    """A row lists only the declarations located in its own file."""

    def test_an_export_located_in_another_file_is_dropped(self):
        own = _make_export_decl([("quic.send", 5)])
        own.lineno = _make_lineno(5, filename=FILEPATH)
        foreign = _make_export_decl([("base.recv", 9)])
        foreign.lineno = _make_lineno(9, filename="/test/base.ivy")
        ast_obj = SimpleNamespace(decls=[foreign, own])

        with _patch_ivy_ast_for_exports():
            info = extract_exports_imports_full(ast_obj, FILEPATH, "")

        assert info.exports == ["quic.send"]
        assert info.export_lines == {"quic.send": 4}

    def test_an_import_located_in_another_file_is_dropped(self):
        own = _make_import_decl([("tls.handshake", 3)])
        own.lineno = _make_lineno(3, filename=FILEPATH)
        foreign = _make_import_decl([("base.show", 7)])
        foreign.lineno = _make_lineno(7, filename="/test/base.ivy")
        ast_obj = SimpleNamespace(decls=[own, foreign])

        with _patch_ivy_ast_for_exports():
            info = extract_exports_imports_full(ast_obj, FILEPATH, "")

        assert info.imports == ["tls.handshake"]
        assert info.import_lines == {"tls.handshake": 2}

    def test_a_declaration_without_a_filename_is_kept(self):
        decl = _make_export_decl([("quic.send", 5)])
        assert not hasattr(decl.lineno, "filename")
        ast_obj = SimpleNamespace(decls=[decl])

        with _patch_ivy_ast_for_exports():
            info = extract_exports_imports_full(ast_obj, FILEPATH, "")

        assert info.exports == ["quic.send"]


_BASE_WITH_MODULE = (
    "#lang ivy1.7\n"
    "\n"
    "type t\n"
    "\n"
    "module m = {\n"
    "    import action show(x:t)\n"
    "}\n"
    "\n"
    "export action foo(x:t) = {\n"
    "}\n"
)

_MAIN_INSTANTIATING = (
    "#lang ivy1.7\n"
    "\n"
    "include base\n"
    "\n"
    "instance c : m\n"
    "\n"
    "export action bar(x:t) = {\n"
    "}\n"
)


class TestFullModeRowsFromTheRealParser:
    """The rule on real parses: included exports go, instance expansions stay."""

    def _row(self, root):
        from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

        (root / "base.ivy").write_text(_BASE_WITH_MODULE)
        main = root / "main.ivy"
        main.write_text(_MAIN_INSTANTIATING)
        parsed = IvyParserWrapper().parse(_MAIN_INSTANTIATING, filename=str(main))
        assert parsed.success and parsed.ast is not None
        return extract_exports_imports_full(parsed.ast, str(main), _MAIN_INSTANTIATING)

    def test_an_included_files_export_is_not_in_the_row(self, tmp_path):
        pytest.importorskip("ivy")
        info = self._row(tmp_path)

        assert info.exports == ["bar"]
        assert info.export_lines == {"bar": 6}

    def test_an_instance_expansion_stays_at_the_instance_line(self, tmp_path):
        pytest.importorskip("ivy")
        info = self._row(tmp_path)

        assert info.imports == ["c.show"]
        assert info.import_lines == {"c.show": 4}

    def test_the_row_is_the_same_under_a_symlinked_root(self, tmp_path):
        pytest.importorskip("ivy")
        real = tmp_path / "real"
        real.mkdir()
        link = tmp_path / "link"
        link.symlink_to(real, target_is_directory=True)

        info = self._row(link)

        assert info.exports == ["bar"]
        assert info.imports == ["c.show"]
