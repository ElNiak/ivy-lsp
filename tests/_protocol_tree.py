"""A ``protocol-testing/`` tree with every kind of protocol directory.

Engine Landing ticket 13 (rulings of ticket 49) tells four kinds of directory
apart, and its tests need all four side by side:

- ``bgp``: a real protocol -- one ``.ivy`` source and a manifest that describes
  it, so it reads ``fresh``;
- ``quic``: sources but no ``.ivy-index/`` at all, so it reads ``stale_major``;
- ``patterns``: no ``.ivy`` source but a leftover ``.ivy-index/`` (an empty
  manifest, an April JSON file, a pickle, a ``*`` ``.gitignore``), the shape the
  real repository's ``patterns/`` has;
- ``http``: only a ``.gitkeep``, no index.

A hidden directory and a stray file sit beside them; neither is a protocol.
"""

from __future__ import annotations

import gzip
import json
import os
import pickle
from pathlib import Path

from ivy_lsp.lsp.index_builder import INDEX_FORMAT_VERSION

IVY_SOURCE = "#lang ivy1.7\ntype t\n"


def write_gzip_pickle(path: Path, obj: object) -> None:
    """Write *obj* as a gzip pickle at *path* (test fixtures only)."""
    with gzip.open(str(path), "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def build_protocol_tree(tmp_path: Path) -> Path:
    """Create the four-protocol tree under *tmp_path* and return its root.

    Args:
        tmp_path: The workspace root to populate.

    Returns:
        *tmp_path*, for chaining.
    """
    pt = tmp_path / "protocol-testing"

    bgp = pt / "bgp"
    bgp.mkdir(parents=True)
    bgp_source = bgp / "bgp_types.ivy"
    bgp_source.write_text(IVY_SOURCE)
    bgp_index = bgp / ".ivy-index"
    bgp_index.mkdir()
    (bgp_index / "manifest.json").write_text(
        json.dumps(
            {
                "version": INDEX_FORMAT_VERSION,
                "protocol": "bgp",
                "files": {"bgp_types.ivy": {"mtime": os.path.getmtime(bgp_source)}},
            }
        )
    )

    quic = pt / "quic"
    (quic / "stack").mkdir(parents=True)
    (quic / "stack" / "quic_types.ivy").write_text(IVY_SOURCE)
    (quic / "quic_test.ivy").write_text(IVY_SOURCE)

    patterns = pt / "patterns"
    (patterns / "modules").mkdir(parents=True)
    (patterns / "modules" / "example.ivy.template").write_text("template\n")
    (patterns / "pattern_catalog.yaml").write_text("patterns: []\n")
    leftover = patterns / ".ivy-index"
    leftover.mkdir()
    (leftover / "manifest.json").write_text(
        json.dumps({"version": 1, "protocol": "patterns", "files": {}})
    )
    (leftover / "symbols.json").write_text(json.dumps({"old.ivy.template": []}))
    (leftover / ".gitignore").write_text("*\n")
    write_gzip_pickle(leftover / "semantic_model.pickle.gz", {"leftover": True})

    http = pt / "http"
    http.mkdir()
    (http / ".gitkeep").write_text("")

    (pt / ".hidden").mkdir()
    (pt / "README.md").write_text("not a protocol\n")
    return tmp_path
