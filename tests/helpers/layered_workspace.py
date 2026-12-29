"""Workspaces whose protocols are layers, staged by a real include resolver."""

from __future__ import annotations

import os

from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.workspace.detection import WorkspaceLayer

# Each layer's shared.ivy defines a different symbol, and each layer's test
# defines the symbol the OTHER layer's copy defines: a test compiles only
# against its own layer's copy.
APT_SHARED = "#lang ivy1.7\ntype byte\n"
QUIC_SHARED = "#lang ivy1.7\ntype quic_t\n"
APT_TEST = "#lang ivy1.7\ninclude shared\ntype quic_t\n"
QUIC_TEST = "#lang ivy1.7\ninclude shared\ntype byte\n"
# A file in no layer: a sibling include, plus a stdlib include that nothing
# stages into its directory (ruling 4's conditional). In a layered workspace
# the flat root stages only the layers' files, so the old flat fallback fired
# for a file in no layer only when a layered file shares its basename: this
# one shares the quic test's.
LONELY_NAME = "quic_test.ivy"
LONELY_SHARED = "#lang ivy1.7\ntype lonely_t\n"
LONELY_TEST = "#lang ivy1.7\ninclude order\ninclude shared\ntype byte\n"


def make_layer_workspace(tmp_path):
    """Create a workspace with quic, minip, and apt layers for testing.

    Args:
        tmp_path: The folder it is made in.

    Returns:
        The workspace. Nothing is staged.
    """
    ws = tmp_path / "workspace"
    ws.mkdir()

    # quic layer
    quic = ws / "protocol-testing" / "quic"
    quic.mkdir(parents=True)
    (quic / "quic_types.ivy").write_text("#lang ivy1.7\ntype quic_type\n")
    (quic / "quic_frame.ivy").write_text("#lang ivy1.7\ninclude quic_types\n")

    # minip layer
    minip = ws / "protocol-testing" / "minip"
    minip.mkdir(parents=True)
    (minip / "minip_types.ivy").write_text("#lang ivy1.7\ntype minip_type\n")

    # apt layer (depends on quic and minip)
    apt = ws / "protocol-testing" / "apt"
    apt.mkdir(parents=True)
    (apt / "apt_model.ivy").write_text(
        "#lang ivy1.7\ninclude quic_types\ninclude minip_types\n"
    )
    (apt / "apt_local.ivy").write_text("#lang ivy1.7\ntype apt_local\n")

    return ws


def staged_layers(tmp_path, spec):
    """Build a workspace from {layer_id: (depends_on, [files])} and stage it.

    Args:
        tmp_path: The folder it is made in.
        spec: The layers, in priority order.

    Returns:
        ``(workspace, resolver)``; the caller calls ``resolver.cleanup_staging()``.
    """
    ws = tmp_path / "workspace"
    ws.mkdir()
    layers = []
    for priority, (layer_id, (deps, files)) in enumerate(spec.items(), start=1):
        layer_dir = ws / "protocol-testing" / layer_id
        layer_dir.mkdir(parents=True)
        for fn in files:
            (layer_dir / fn).parent.mkdir(exist_ok=True)
            (layer_dir / fn).write_text(f"#lang ivy1.7\n# {layer_id} version\n")
        layers.append(
            WorkspaceLayer(
                id=layer_id,
                include_paths=[f"protocol-testing/{layer_id}"],
                priority=priority,
                depends_on=list(deps),
            )
        )
    resolver = IncludeResolver(str(ws), workspace_layers=layers)
    resolver.create_staging_directory()
    resolver.build_layered_staging()
    return ws, resolver


def lonely_test(ws):
    """Return the path of the clash workspace's file in no layer."""
    return ws / "protocol-testing" / "lonely" / LONELY_NAME


def clash_workspace(tmp_path):
    """Build two layers sharing ``shared.ivy`` with clashing definitions.

    ``staged_layers`` builds the apt and quic layers with a real
    ``IncludeResolver`` and layered staging; this then writes the clashing
    contents (the staged symlinks point at these files) and adds
    ``protocol-testing/lonely/``, under no layer's include paths.

    Args:
        tmp_path: The test's temporary directory.

    Returns:
        ``(ws, resolver)``; the caller calls ``resolver.cleanup_staging()``.
        On any failure here the staging is removed before the error
        propagates, since the caller never received the resolver.
    """
    ws, resolver = staged_layers(
        tmp_path,
        {
            "apt": ([], ["shared.ivy", "apt_test.ivy"]),
            "quic": ([], ["shared.ivy", "quic_test.ivy"]),
        },
    )
    try:
        proto = ws / "protocol-testing"
        (proto / "apt" / "shared.ivy").write_text(APT_SHARED)
        (proto / "apt" / "apt_test.ivy").write_text(APT_TEST)
        (proto / "quic" / "shared.ivy").write_text(QUIC_SHARED)
        (proto / "quic" / "quic_test.ivy").write_text(QUIC_TEST)
        lonely = lonely_test(ws)
        lonely.parent.mkdir()
        (lonely.parent / "shared.ivy").write_text(LONELY_SHARED)
        lonely.write_text(LONELY_TEST)

        # What these tests rely on: a layered workspace whose flat root stages
        # the lonely file's basename (so the old fallback would fire for it)
        # and hands out apt's shared.ivy (which defines byte).
        flat = resolver.staging_dir
        assert resolver.file_to_layer
        assert os.path.realpath(lonely) not in resolver.file_to_layer
        assert os.path.exists(os.path.join(flat, LONELY_NAME))
        assert os.path.realpath(os.path.join(flat, "shared.ivy")) == os.path.realpath(
            proto / "apt" / "shared.ivy"
        )
    except BaseException:
        resolver.cleanup_staging()
        raise
    return ws, resolver
