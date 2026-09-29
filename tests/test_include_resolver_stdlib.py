"""Tests for IncludeResolver standard-library directory resolution.

The stdlib has one implicit source: ``ivy.ivy_utils.get_std_include_dir()``,
reached through the shared ``ivy_stdlib_dir`` helper. The only other source is
the explicit ``ivy_include_path`` override, which the ``.ivyworkspace``
markers' ``standard_library`` key and the test fixtures set. There is no
workspace walk-up, no ``[ivy-stale-stdlib]`` drift warning and no hard-coded
fallback list (ticket 47 of the engine-landing map).

Covers:

  1. the explicit override is the stdlib;
  2. with no override, under a PEP 420 namespace ``ivy`` (``ivy.__file__`` is
     None, as in an editable install), the resolver still finds the stdlib
     through ``get_std_include_dir()``;
  3. ``discover_stdlib_modules()`` reports exactly the ``.ivy`` files in that
     directory, not a hard-coded list.

Regression for the audit's "wrong number of arguments to module
network_implementation" issue, which was caused by the resolver picking up a
stale 5-arg copy of network_implementation.ivy from a system install while
the worktree had a 6-arg version.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ivy_lsp.core.indexer.include_resolver import (
    IncludeResolver,
    discover_stdlib_modules,
)

pytestmark = pytest.mark.unit


def test_explicit_path_is_the_stdlib(tmp_path: Path) -> None:
    """An explicit ivy_include_path is returned as the stdlib directory."""
    other_inc = tmp_path / "alt-stdlib"
    other_inc.mkdir()
    resolver = IncludeResolver(str(tmp_path), ivy_include_path=str(other_inc))

    assert resolver._get_std_include_dir() == str(other_inc)


def test_no_workspace_walk_up_for_the_stdlib(tmp_path: Path) -> None:
    """A stdlib-shaped directory above the workspace is not the stdlib."""
    import ivy.ivy_utils as iu

    planted = tmp_path / "ivy" / "include" / "1.7"
    planted.mkdir(parents=True)
    (planted / "network_implementation.ivy").write_text("# planted\n")
    workspace = tmp_path / "ws"
    workspace.mkdir()

    resolver = IncludeResolver(str(workspace))

    assert resolver._get_std_include_dir() == iu.get_std_include_dir()
    assert resolver._get_std_include_dir() != str(planted)


def test_namespace_package_ivy_still_resolves_the_stdlib(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With ``ivy.__file__`` None, the stdlib comes from get_std_include_dir().

    An editable install makes ``ivy`` a PEP 420 namespace package, so any
    path derived from ``ivy.__file__`` fails. ``get_std_include_dir()`` does
    not depend on it.
    """
    import ivy
    import ivy.ivy_utils as iu

    monkeypatch.setattr(ivy, "__file__", None)

    resolver = IncludeResolver(str(tmp_path))
    std = resolver._get_std_include_dir()

    assert std is not None
    assert std == iu.get_std_include_dir()


def test_discover_stdlib_modules_reads_the_real_directory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no argument the module set is the real stdlib's ``.ivy`` basenames."""
    import ivy
    import ivy.ivy_utils as iu

    monkeypatch.setattr(ivy, "__file__", None)

    std_dir = Path(iu.get_std_include_dir())
    expected = frozenset(p.stem for p in std_dir.glob("*.ivy"))

    mods = discover_stdlib_modules()

    assert expected, "the stdlib directory must hold .ivy files"
    assert mods == expected
    # byte_stream came from the deleted hard-coded fallback; the stdlib has no
    # such file.
    assert "byte_stream" not in mods
