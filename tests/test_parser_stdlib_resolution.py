"""The parser's stdlib fallback must read the workspace's copy, not any copy.

`iu.get_std_include_dir()` answers from the *installed* ivy package. Under a
wheel install that is site-packages, which can hold an older standard library
than the workspace -- a different definition of the same module, differing in
arity, reached only when include resolution falls through. The wrapper now
takes `IncludeResolver.resolve_stdlib`, which resolves against the same stdlib
the workspace stages from.
"""

from __future__ import annotations

import pytest

from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor

pytestmark = pytest.mark.unit


def test_include_resolver_still_exposes_resolve_stdlib():
    """The wiring below is by attribute name; a rename must fail loudly here."""
    assert callable(getattr(IncludeResolver, "resolve_stdlib", None))


@pytest.fixture
def installed(tmp_path, monkeypatch):
    """An installed standard library holding ``order``, and each read of its path."""
    folder = tmp_path / "installed"
    folder.mkdir()
    (folder / "order.ivy").write_text("#lang ivy1.7\n\ntype installed_copy\n")
    # Record rather than raise: the engine turns an exception raised here into
    # an unresolved include, so an assertion could never fail the test.
    consulted: list[bool] = []
    monkeypatch.setattr(
        "ivy.ivy_utils.get_std_include_dir",
        lambda: consulted.append(True) or str(folder),
    )
    return consulted


def _parse_include(tmp_path, name, **callbacks):
    """Parse a file that includes *name* and has no such file beside it."""
    folder = tmp_path / "src"
    folder.mkdir()
    source = f"#lang ivy1.7\n\ninclude {name}\n"
    wrapper = IvyParserWrapper(**callbacks)
    return wrapper.parse(source, str(folder / "main.ivy"))


def _declared(result):
    """Return the names *result*'s declarations define."""
    assert result.success, result.errors
    return [entry[0] for decl in result.ast.decls for entry in decl.defines()]


def test_stdlib_path_prefers_the_injected_resolver(tmp_path, installed):
    copy = tmp_path / "order.ivy"
    copy.write_text("#lang ivy1.7\n\ntype workspace_copy\n")
    result = _parse_include(
        tmp_path,
        "order",
        stdlib_resolve_callback=lambda name: str(tmp_path / f"{name}.ivy"),
    )

    assert _declared(result) == ["workspace_copy"]
    assert installed == [], "the installed package must not be consulted"


def test_a_resolver_miss_is_final(tmp_path, installed):
    """A resolver that says "not here" must not be second-guessed.

    Falling back to the installed package on a miss would reintroduce exactly
    the two-copies mismatch the resolver exists to prevent.
    """
    result = _parse_include(
        tmp_path, "order", stdlib_resolve_callback=lambda name: None
    )

    assert result.success is False
    assert "module order.ivy not found" in str(result.errors[0])
    assert installed == [], "a resolver miss must not reopen the installed copy"


def test_without_a_resolver_the_installed_package_is_still_used(tmp_path, installed):
    """Callers that supply nothing keep the previous behaviour."""
    assert _declared(_parse_include(tmp_path, "order")) == ["installed_copy"]
    assert installed == [True]


def test_a_module_absent_from_the_installed_package_resolves_to_none(
    tmp_path, installed
):
    result = _parse_include(tmp_path, "nope")

    assert result.success is False
    assert "module nope.ivy not found" in str(result.errors[0])
    assert installed == [True]


def test_tiered_extractor_passes_the_stdlib_callback_to_the_parser(monkeypatch):
    """Tier 1 is where the fallback runs, so the wiring has to reach it."""
    captured: dict[str, object] = {}

    class _SpyWrapper:
        def __init__(self, resolve_callback=None, stdlib_resolve_callback=None):
            captured["stdlib"] = stdlib_resolve_callback

        def parse(self, *args, **kwargs):
            raise RuntimeError("stop after construction")

    monkeypatch.setattr(
        "ivy_lsp.core.parsing.parser_session.IvyParserWrapper", _SpyWrapper
    )
    sentinel = lambda name: None  # noqa: E731
    extractor = TieredExtractor(stdlib_resolve_callback=sentinel)

    with pytest.raises(RuntimeError):
        extractor._try_parser("#lang ivy1.7\n", "x.ivy")

    assert captured["stdlib"] is sentinel
