"""A workspace of two protocols, one built on the other, and its stored indexes.

Protocol P's layer depends on Q's, and the standard library lies inside the
workspace. ``build_indexes`` writes the protocols' stored indexes with the offline
builder; ``server_resolver`` resolves includes as a Language Server does.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence

from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.workspace.context import WorkspaceContext
from ivy_lsp.core.workspace.detection import WorkspaceConfig, WorkspaceLayer
from ivy_lsp.lsp.index_builder import IndexBuilder

STDLIB = "ivy/include/1.7"

# P's layer depends on Q's, as apt's depends on quic's. P's only test reaches
# Q's export two includes away, and Q's exporting file reaches the standard
# library and a file whose name P also has, which resolves from Q's file's own
# folder. The standard library file includes another, which a full parse of
# P's test pulls in but which no scan reaches.
_LAYERS = [
    WorkspaceLayer(id="q", include_paths=["protocol-testing/q"], priority=1),
    WorkspaceLayer(
        id="p", include_paths=["protocol-testing/p"], priority=2, depends_on=["q"]
    ),
]

TWO_PROTOCOL_FILES = {
    "protocol-testing/q/q_lib.ivy": "include q_dep\ntype q_lib_type\n",
    "protocol-testing/q/q_dep.ivy": (
        "include std_lib\ninclude common\naction q_send\nexport q_send\n"
    ),
    "protocol-testing/q/common.ivy": "type q_common\n",
    "protocol-testing/p/p_stack/p_types.ivy": "type p_type\n",
    "protocol-testing/p/p_stack/common.ivy": "type p_common\n",
    "protocol-testing/p/p_tests/p_cross_test.ivy": "include q_lib\ninclude p_types\n",
    f"{STDLIB}/std_lib.ivy": "include std_dep\ntype std_type\n",
    f"{STDLIB}/std_dep.ivy": "type std_dep_type\n",
}


def write_ivy_files(root: Path, files: Dict[str, str]) -> None:
    """Write Ivy files under *root*, each with the language header.

    Args:
        root: The workspace root.
        files: Each file's text after the header, by its path from *root*.
    """
    for relative, body in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#lang ivy1.7\n" + body)


def two_protocol_config(
    root: Path, layers: Sequence[WorkspaceLayer] = _LAYERS
) -> WorkspaceConfig:
    """Return the configuration of the workspace at *root*.

    Args:
        root: The workspace root.
        layers: Its layers; P's over Q's by default.

    Returns:
        The configuration.
    """
    return WorkspaceConfig(
        workspace_root=str(root),
        detected_by="test",
        exclude_paths=["ivy"],
        workspace_layers=list(layers),
    )


def use_stdlib(monkeypatch, stdlib_dir: Path) -> None:
    """Make the builder's resolver find the standard library at *stdlib_dir*.

    Args:
        monkeypatch: The test's ``monkeypatch``.
        stdlib_dir: The library's folder.
    """
    monkeypatch.setattr(
        "ivy_lsp.core.indexer.include_resolver.ivy_stdlib_dir",
        lambda: str(stdlib_dir),
    )


def build_indexes(root: Path, *protocols: str) -> None:
    """Build the stored index of each of *protocols*, in the order given.

    Args:
        root: The workspace root.
        *protocols: The protocols' folder names under ``protocol-testing/``.

    Raises:
        AssertionError: A build does not end ``ok``.
    """
    builder = IndexBuilder(str(root), two_protocol_config(root))
    for protocol in protocols:
        summary = builder.build_protocol(str(root / "protocol-testing" / protocol))
        assert summary["status"] == "ok", summary


def loaded_context(
    root: Path, layers: Sequence[WorkspaceLayer] = _LAYERS
) -> WorkspaceContext:
    """Return the context of the workspace at *root*, its stored indexes loaded.

    Args:
        root: The workspace root.
        layers: Its layers; P's over Q's by default.

    Returns:
        The context.
    """
    context = WorkspaceContext(
        workspace_root=str(root),
        project_type="fallback",
        workspace_config=two_protocol_config(root, layers),
    )
    context.load_indexes()
    return context


def server_resolver(
    root: Path, layers: Sequence[WorkspaceLayer] = _LAYERS
) -> IncludeResolver:
    """Return a resolver staged and layered over *root*, as a server's is.

    Args:
        root: The workspace root.
        layers: Its layers; P's over Q's by default.

    Returns:
        The resolver.
    """
    resolver = IncludeResolver(
        str(root),
        ivy_include_path=str(root / STDLIB),
        exclude_paths=["ivy"],
        workspace_layers=list(layers),
    )
    resolver.create_staging_directory()
    resolver.build_layered_staging()
    return resolver
