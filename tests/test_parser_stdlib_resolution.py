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


def test_stdlib_path_prefers_the_injected_resolver(monkeypatch):
    # Record rather than raise: _stdlib_path catches broad Exception, so an
    # assertion thrown in here would be swallowed and the guard could never
    # fire.
    consulted: list[bool] = []
    monkeypatch.setattr(
        "ivy.ivy_utils.get_std_include_dir",
        lambda: consulted.append(True) or "/installed",
    )
    wrapper = IvyParserWrapper(stdlib_resolve_callback=lambda name: f"/ws/{name}.ivy")

    assert wrapper._stdlib_path("order") == "/ws/order.ivy"
    assert consulted == [], "the installed package must not be consulted"


def test_a_resolver_miss_is_final(monkeypatch):
    """A resolver that says "not here" must not be second-guessed.

    Falling back to the installed package on a miss would reintroduce exactly
    the two-copies mismatch the resolver exists to prevent.
    """
    consulted: list[bool] = []
    monkeypatch.setattr(
        "ivy.ivy_utils.get_std_include_dir",
        lambda: consulted.append(True) or "/installed",
    )
    wrapper = IvyParserWrapper(stdlib_resolve_callback=lambda name: None)

    assert wrapper._stdlib_path("order") is None
    assert consulted == [], "a resolver miss must not reopen the installed copy"


def test_without_a_resolver_the_installed_package_is_still_used(tmp_path, monkeypatch):
    """Callers that supply nothing keep the previous behaviour."""
    (tmp_path / "order.ivy").write_text("#lang ivy1.7\n")
    monkeypatch.setattr("ivy.ivy_utils.get_std_include_dir", lambda: str(tmp_path))
    wrapper = IvyParserWrapper()

    assert wrapper._stdlib_path("order") == str(tmp_path / "order.ivy")


def test_a_module_absent_from_the_installed_package_resolves_to_none(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("ivy.ivy_utils.get_std_include_dir", lambda: str(tmp_path))
    wrapper = IvyParserWrapper()

    assert wrapper._stdlib_path("nope") is None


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
