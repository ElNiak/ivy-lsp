"""The path a file is opened through when Ivy reads it, and Ivy's include folder."""

import logging
import os
from unittest.mock import patch

from ivy_lsp.core.verification import resolve_staging_path


def test_resolve_staging_path_with_staging_dir(tmp_path):
    """When staging dir exists with symlink, returns staged path."""
    staging = tmp_path / "staging"
    staging.mkdir()
    src = tmp_path / "model.ivy"
    src.write_text("#lang ivy1.7\n")
    link = staging / "model.ivy"
    link.symlink_to(src)

    result = resolve_staging_path(str(src), staging_dir=str(staging))
    assert result == str(link)


def test_resolve_staging_path_without_staging_dir():
    """When no staging dir, returns original path."""
    result = resolve_staging_path("/tmp/model.ivy", staging_dir=None)
    assert result == "/tmp/model.ivy"


def test_resolve_staging_path_file_not_in_staging(tmp_path):
    """When staging dir exists but file not present, returns original."""
    staging = tmp_path / "staging"
    staging.mkdir()
    result = resolve_staging_path("/tmp/other.ivy", staging_dir=str(staging))
    assert result == "/tmp/other.ivy"


def test_resolve_staging_path_prefers_layer_staging(tmp_path):
    """When resolver has layer staging, prefer layer-specific dir over flat."""
    flat = tmp_path / "staging"
    flat.mkdir()
    layer_dir = tmp_path / "staging" / "layer_apt"
    layer_dir.mkdir()

    src = tmp_path / "workspace" / "apt" / "model.ivy"
    src.parent.mkdir(parents=True)
    src.write_text("#lang ivy1.7\n")

    # Flat staging has the file
    (flat / "model.ivy").symlink_to(src)
    # Layer staging also has it
    (layer_dir / "model.ivy").symlink_to(src)

    class MockResolver:
        file_to_layer = {str(src.resolve()): "apt"}
        partition_staging = {"apt": str(layer_dir)}

    result = resolve_staging_path(
        str(src), staging_dir=str(flat), resolver=MockResolver()
    )
    assert result == str(layer_dir / "model.ivy")


def test_resolve_staging_path_falls_back_to_flat_when_no_layer(tmp_path):
    """When resolver exists but file not in any layer, use flat staging."""
    flat = tmp_path / "staging"
    flat.mkdir()

    src = tmp_path / "model.ivy"
    src.write_text("#lang ivy1.7\n")
    (flat / "model.ivy").symlink_to(src)

    class MockResolver:
        file_to_layer = {}
        partition_staging = {"apt": str(tmp_path / "nonexistent")}

    result = resolve_staging_path(
        str(src), staging_dir=str(flat), resolver=MockResolver()
    )
    assert result == str(flat / "model.ivy")


def test_resolve_staging_path_no_resolver_unchanged(tmp_path):
    """When no resolver passed, behaves exactly as before."""
    flat = tmp_path / "staging"
    flat.mkdir()
    src = tmp_path / "model.ivy"
    src.write_text("#lang ivy1.7\n")
    (flat / "model.ivy").symlink_to(src)

    result = resolve_staging_path(str(src), staging_dir=str(flat), resolver=None)
    assert result == str(flat / "model.ivy")


def test_ivy_stdlib_dir_resolves_real_stdlib():
    """The include dir must be a real directory holding Ivy's stdlib.

    Returning None here does not fail any compile test -- the compile just
    skips workspace staging -- so without this assertion the feature can switch
    off silently while the suite stays green.
    """
    from ivy_lsp.core.environment import ivy_stdlib_dir

    include_dir = ivy_stdlib_dir()

    assert include_dir is not None
    assert os.path.isdir(include_dir)
    assert os.path.isfile(os.path.join(include_dir, "network_implementation.ivy"))


def test_ivy_stdlib_dir_survives_non_import_errors(caplog):
    """A failure other than ImportError must yield None and a WARNING, not propagate.

    Deriving the path from `ivy.__file__` raised TypeError under an editable
    install, which the original `except ImportError` did not catch. The failure
    must also be visible: a bare None hides why the stdlib went missing.
    """
    import ivy.ivy_utils as iu

    from ivy_lsp.core.environment import ivy_stdlib_dir

    with patch.object(
        iu, "get_std_include_dir", side_effect=TypeError("namespace package")
    ):
        with caplog.at_level(logging.WARNING):
            assert ivy_stdlib_dir() is None

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any(
        "TypeError" in r.getMessage() and "namespace package" in r.getMessage()
        for r in warnings
    ), [r.getMessage() for r in caplog.records]
