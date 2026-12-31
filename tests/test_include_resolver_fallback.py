"""What a file outside every layer may include in a layered workspace."""

import os

import pytest

from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from tests.helpers.layered_workspace import staged_layers


@pytest.fixture
def outsider(tmp_path):
    """The resolver of two staged layers, and the path of a file in neither."""
    ws, resolver = staged_layers(
        tmp_path,
        {
            "apt": ([], ["random_value.ivy", "unique_file.ivy"]),
            "quic": ([], ["random_value.ivy"]),
        },
    )
    (ws / "random_value.ivy").write_text("#lang ivy1.7\ntype random_value\n")
    (ws / "at_the_root.ivy").write_text("#lang ivy1.7\n")
    requester = ws / "standalone" / "test.ivy"
    requester.parent.mkdir()
    requester.write_text("#lang ivy1.7\ninclude random_value\n")
    yield resolver, str(requester)
    resolver.cleanup_staging()


@pytest.mark.parametrize("name", ["random_value", "unique_file", "at_the_root"])
def test_it_gets_neither_a_layers_file_nor_the_roots(outsider, name):
    """The flat staging folder holds each layer's file, and is not asked."""
    resolver, requester = outsider
    if name != "at_the_root":
        assert os.path.exists(os.path.join(resolver.staging_dir, f"{name}.ivy"))

    assert resolver.resolve(name, requester) is None


def test_it_gets_the_file_beside_it(outsider):
    resolver, requester = outsider
    beside = os.path.join(os.path.dirname(requester), "unique_file.ivy")
    with open(beside, "w", encoding="utf-8") as file:
        file.write("#lang ivy1.7\n")

    assert resolver.resolve("unique_file", requester) == os.path.realpath(beside)


def test_without_layers_it_gets_the_roots(tmp_path):
    """The control: the workspace root is asked when no layer is staged."""
    root = tmp_path / "unique_file.ivy"
    root.write_text("#lang ivy1.7\n")
    requester = tmp_path / "standalone" / "test.ivy"

    resolver = IncludeResolver(str(tmp_path))

    assert resolver.resolve("unique_file", str(requester)) == os.path.realpath(root)
