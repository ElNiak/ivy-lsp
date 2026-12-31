"""Test that light_mode_extractor dispatches to lexer when available."""

import importlib.util
import sys

import pytest

from ivy_lsp.core.analysis import light_mode_extractor
from ivy_lsp.core.analysis.light_mode_extractor import extract_requirements_light

FILEPATH = "test.ivy"


def _block_ivy(monkeypatch) -> None:
    """Make every import of Ivy fail, whatever another test has imported."""
    for name in {"ivy", "ivy.ivy_lexer", *sys.modules}:
        if name == "ivy" or name.startswith("ivy."):
            monkeypatch.setitem(sys.modules, name, None)


def _fresh_extractor():
    """A second copy of the extractor, which has not looked for Ivy yet.

    The shared module, which has found it, is left as it is.
    """
    spec = importlib.util.spec_from_file_location(
        "light_mode_extractor_without_ivy", light_mode_extractor.__file__
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def without_ivy(monkeypatch):
    """A copy of the extractor used where Ivy cannot be imported."""
    _block_ivy(monkeypatch)
    return _fresh_extractor()


class TestDispatch:
    def test_light_returns_correct_results(self):
        """Basic smoke: dispatch produces correct results regardless of path."""
        source = "before foo.step {\n    require x > 0;\n}\n"
        reqs, writes = extract_requirements_light(source, FILEPATH)
        assert len(reqs) == 1
        assert reqs[0].kind == "require"
        assert reqs[0].monitor_action == "foo.step"

    def test_regex_fallback_works(self, without_ivy):
        """Without Ivy the regexes extract the requirement."""
        source = "before foo.step {\n    require x > 0;\n}\n"
        reqs, writes = without_ivy.extract_requirements_light(source, FILEPATH)
        assert len(reqs) == 1
        assert reqs[0].kind == "require"
        assert reqs[0].extraction_tier == "regex"

    def test_ivy_is_looked_for_again_after_a_miss(self, monkeypatch):
        """A server that finds Ivy later does not stay on the regexes."""
        source = "before foo.step {\n    require x > 0;\n}\n"
        with monkeypatch.context() as blocked:
            _block_ivy(blocked)
            extractor = _fresh_extractor()
            before, _ = extractor.extract_requirements_light(source, FILEPATH)
        after, _ = extractor.extract_requirements_light(source, FILEPATH)
        assert [r.extraction_tier for r in before] == ["regex"]
        assert [r.extraction_tier for r in after] == ["lexer"]

    def test_lexer_path_used_when_available(self):
        """Verify lexer path is active (PLY lexer is available in test env)."""
        source = "before foo.step {\n    require x > 0;\n}\n"
        reqs, _ = extract_requirements_light(source, FILEPATH)
        assert [r.extraction_tier for r in reqs] == ["lexer"]

    def test_exports_dispatch(self):
        """Export extraction works through dispatch."""
        from ivy_lsp.core.analysis.light_mode_extractor import (
            extract_exports_imports_light,
        )

        source = "export foo\nimport bar\n"
        info = extract_exports_imports_light(source, FILEPATH)
        assert "foo" in info.exports
        assert "bar" in info.imports

    def test_exports_regex_fallback(self, without_ivy):
        """Export extraction regex fallback works.

        The regex takes the name as the ``export`` line writes it, without the
        object's prefix that the lexer path gives it.
        """
        source = "object o = {\n    action foo\n    export foo\n}\nimport bar\n"
        info = without_ivy.extract_exports_imports_light(source, FILEPATH)
        assert "foo" in info.exports
        assert "bar" in info.imports
