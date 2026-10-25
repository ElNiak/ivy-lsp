"""The corpus pattern catalog against the template files its patterns folder holds.

``protocol-testing/patterns/pattern_catalog.yaml`` names each pattern's template
files, and scaffold loads a template only when the path the catalog gives is a file
in that folder; otherwise every pattern answers "No templates found". The files end
in ``.ivy.template`` so that the indexer skips them, and the catalog must spell them
so. These tests read the corpus co-located with this checkout and skip without it.
"""

import json

import pytest
import yaml

from tests.helpers.mcp_helpers import extract_text, get_mcp_app

# One scaffold call per template-bearing pattern and option, with the number of
# files the catalog names for it. Shim takes its transport from ``wire_format``.
_SCAFFOLD_CALLS = {
    "serdes-binary": ({"pattern": "serdes", "wire_format": "binary"}, 2),
    "serdes-json": ({"pattern": "serdes", "wire_format": "json"}, 2),
    "variants": ({"pattern": "variants"}, 1),
    "monitors": ({"pattern": "monitors"}, 3),
    "shim-udp": ({"pattern": "shim", "wire_format": "udp"}, 1),
    "shim-tcp": ({"pattern": "shim", "wire_format": "tcp"}, 1),
    "module": ({"pattern": "module"}, 1),
    "entity-asymmetric": ({"pattern": "entity", "role_type": "asymmetric"}, 1),
    "entity-symmetric": ({"pattern": "entity", "role_type": "symmetric"}, 1),
}


@pytest.fixture
def corpus_workspace(tmp_path, patterns_corpus_dir):
    """A workspace whose patterns folder is a link to the corpus's own.

    The test app loads its root's stored indexes before it answers, so a root
    holding only the linked patterns folder loads none and can rename no index
    file in the corpus.
    """
    (tmp_path / "protocol-testing").mkdir()
    (tmp_path / "protocol-testing" / "patterns").symlink_to(patterns_corpus_dir)
    return tmp_path


def test_every_template_path_in_the_catalog_is_a_file(patterns_corpus_dir):
    catalog = yaml.safe_load((patterns_corpus_dir / "pattern_catalog.yaml").read_text())
    named = [
        path
        for info in catalog["patterns"].values()
        for path in (info.get("templates") or {}).values()
    ]
    missing = sorted(
        path for path in named if not (patterns_corpus_dir / path).is_file()
    )
    assert named
    assert missing == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("options", "file_count"), list(_SCAFFOLD_CALLS.values()), ids=list(_SCAFFOLD_CALLS)
)
async def test_scaffold_answers_with_the_files_the_catalog_names(
    corpus_workspace, options, file_count
):
    mcp = get_mcp_app(workspace_root=str(corpus_workspace))
    result = await mcp.call_tool(
        "ivy_patterns", {"protocol": "demo", "mode": "scaffold", **options}
    )
    data = json.loads(extract_text(result))
    assert data["success"] is True, data
    assert len(data["files"]) == file_count
