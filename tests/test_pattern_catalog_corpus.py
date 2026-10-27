"""The corpus pattern catalog against the template files its patterns folder holds.

``protocol-testing/patterns/pattern_catalog.yaml`` names each pattern's template
files, and scaffold loads a template only when the path the catalog gives is a file
in that folder; otherwise the call is refused, naming that path. The files end
in ``.ivy.template`` so that the indexer skips them, and the catalog must spell them
so. Each template's header declares exactly the placeholders the template uses, and
scaffold names, per file, the ones its call leaves unfilled. The serdes pair each
wire format scaffolds declares, as its Ivy objects and as the C++ classes its native
code names, what both shims include and what the UDP shim passes to its serdes
instance. These tests read the corpus co-located with this checkout and skip without
it.
"""

import json
import re

import pytest
import yaml
from ivy import ivy_ast

from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from tests.helpers.mcp_helpers import extract_text, get_mcp_app

# One scaffold call per template-bearing pattern and option, with the catalog keys
# of the templates it loads, in order. Shim takes its transport from ``wire_format``.
_SCAFFOLD_CALLS = {
    "serdes-binary": (
        {"pattern": "serdes", "wire_format": "binary"},
        ["binary_ser", "binary_deser"],
    ),
    "serdes-json": (
        {"pattern": "serdes", "wire_format": "json"},
        ["json_ser", "json_deser"],
    ),
    "variants": ({"pattern": "variants"}, ["frame"]),
    "monitors": (
        {"pattern": "monitors"},
        ["before_after", "finalize", "export_weight"],
    ),
    "shim-udp": ({"pattern": "shim", "wire_format": "udp"}, ["udp"]),
    "shim-tcp": ({"pattern": "shim", "wire_format": "tcp"}, ["tcp"]),
    "module": ({"pattern": "module"}, ["parameterized"]),
    "entity-asymmetric": (
        {"pattern": "entity", "role_type": "asymmetric"},
        ["asymmetric"],
    ),
    "entity-symmetric": (
        {"pattern": "entity", "role_type": "symmetric"},
        ["symmetric"],
    ),
}

# A placeholder, and a header line declaring one, read from the template text here
# rather than by the engine. A use is a placeholder on any other line.
_PLACEHOLDER = re.compile(r"\{[A-Za-z_][A-Za-z0-9_]*\}")
_DECLARATION = re.compile(r"^#\s+(\{[A-Za-z_][A-Za-z0-9_]*\})\s+-\s+(.*)$")

# What a call with no roles and no variant_names fills.
_FILLED_BY_EVERY_CALL = {"{prot}", "{PROT}"}

# The serdes wire formats, and the shim transports whose files a serdes pair must fit.
_SERDES_FORMATS = ("binary", "json")
_SHIM_TRANSPORTS = ("udp", "tcp")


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


def _declarations_and_uses(text: str) -> tuple[dict[str, str], list[str]]:
    """Read a template's declared placeholders and its uses.

    Args:
        text: The template's text.

    Returns:
        Each declared name with its first declaration's text, and the names used
        outside declaration lines, once each, in first-use order.
    """
    declared: dict[str, str] = {}
    uses: list[str] = []
    for line in text.split("\n"):
        declaration = _DECLARATION.match(line)
        if declaration:
            declared.setdefault(declaration.group(1), declaration.group(2).strip())
            continue
        for name in _PLACEHOLDER.findall(line):
            if name not in uses:
                uses.append(name)
    return declared, uses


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


def test_every_template_declares_exactly_the_placeholders_it_uses(
    patterns_corpus_dir,
):
    catalog = yaml.safe_load((patterns_corpus_dir / "pattern_catalog.yaml").read_text())
    named = [
        path
        for info in catalog["patterns"].values()
        for path in (info.get("templates") or {}).values()
    ]
    mismatches = {}
    for path in named:
        declared, uses = _declarations_and_uses(
            (patterns_corpus_dir / path).read_text()
        )
        declared_only = sorted(set(declared) - set(uses))
        used_only = sorted(set(uses) - set(declared))
        if declared_only or used_only:
            mismatches[path] = {"declared_only": declared_only, "used_only": used_only}
    assert named
    assert mismatches == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("options", "keys"), list(_SCAFFOLD_CALLS.values()), ids=list(_SCAFFOLD_CALLS)
)
async def test_scaffold_answers_with_the_files_the_catalog_names(
    corpus_workspace, patterns_corpus_dir, options, keys
):
    catalog = yaml.safe_load((patterns_corpus_dir / "pattern_catalog.yaml").read_text())
    templates = catalog["patterns"][options["pattern"]]["templates"]
    mcp = get_mcp_app(workspace_root=str(corpus_workspace))
    result = await mcp.call_tool(
        "ivy_patterns", {"protocol": "demo", "mode": "scaffold", **options}
    )
    data = json.loads(extract_text(result))
    assert data["success"] is True, data
    assert [f["template"] for f in data["files"]] == [templates[key] for key in keys]
    for generated in data["files"]:
        declared, uses = _declarations_and_uses(
            (patterns_corpus_dir / generated["template"]).read_text()
        )
        listed = generated["unfilled_placeholders"]
        names = [p["name"] for p in listed]
        assert names == [
            name for name in uses if name not in _FILLED_BY_EVERY_CALL
        ], generated["template"]
        assert set(names) == set(declared) - _FILLED_BY_EVERY_CALL, generated[
            "template"
        ]
        assert [p["description"] for p in listed] == [
            declared.get(name) for name in names
        ], generated["template"]


async def _scaffolded_files(mcp, options: dict) -> list[dict]:
    """Scaffold one pattern for the protocol ``demo``.

    Args:
        mcp: The test MCP app.
        options: The scaffold call's options besides protocol and mode.

    Returns:
        The reply's ``files`` entries, in order.
    """
    result = await mcp.call_tool(
        "ivy_patterns", {"protocol": "demo", "mode": "scaffold", **options}
    )
    data = json.loads(extract_text(result))
    assert data["success"] is True, data
    return data["files"]


def _parsed(generated: dict, parser: IvyParserWrapper):
    """Parse a scaffolded file with Ivy's parser, a stand-in for each unfilled name.

    Args:
        generated: One ``files`` entry of a scaffold reply.
        parser: A parser whose include callback answers every include.

    Returns:
        The parsed module.
    """
    content = generated["content"]
    for placeholder in generated["unfilled_placeholders"]:
        name = placeholder["name"]
        content = content.replace(name, "x_" + name.strip("{}"))
    result = parser.parse(content, filename=generated["target"])
    assert result.success, (generated["target"], result.errors)
    return result.ast


def _pair_file_names(module) -> tuple[str, list[str]]:
    """Read the names a serdes pair file declares.

    Args:
        module: A parsed serializer or deserializer file.

    Returns:
        Its one Ivy object's name, and every name its native code backquotes.
    """
    objects = [
        decl.args[0].rep
        for decl in module.decls
        if isinstance(decl, ivy_ast.ObjectDecl)
    ]
    backquoted = [
        decl.args[0].args[2:]
        for decl in module.decls
        if isinstance(decl, ivy_ast.NativeDecl)
    ]
    assert len(objects) == 1, objects
    assert backquoted and all(backquoted), backquoted
    return objects[0], [atom.rep for names in backquoted for atom in names]


def _serdes_arguments(module) -> list[str]:
    """Read the serializer and deserializer a shim passes to its serdes instance.

    Args:
        module: A parsed shim.

    Returns:
        The one serdes instance's third and fourth arguments.
    """
    applications = [
        decl.args[0].args[1]
        for decl in module.decls
        if isinstance(decl, ivy_ast.InstantiateDecl)
        and decl.args[0].args[1].rep == "serdes"
    ]
    assert len(applications) == 1, applications
    return [atom.rep for atom in applications[0].args[2:4]]


@pytest.mark.asyncio
@pytest.mark.parametrize("wire_format", _SERDES_FORMATS)
async def test_each_serdes_pair_declares_what_the_shims_include_and_pass_to_serdes(
    corpus_workspace, tmp_path_factory, wire_format
):
    """Each serdes pair fits both shims, read with Ivy's parser from scaffold's replies.

    The serdes module writes its serializer and deserializer arguments into native
    code, so each must name both the pair's Ivy object and its C++ class. Ivy accepts
    a backquoted class name that no declaration backs, so the backquoted names are
    read as well as the objects. Every include is answered with an empty module.

    The pair's constructor and destructor are plain C++, which only a compile of a
    scaffolded protocol reads; this test compiles nothing.
    """
    empty = tmp_path_factory.mktemp("includes") / "empty.ivy"
    empty.write_text("")
    parser = IvyParserWrapper(resolve_callback=lambda name, from_file: str(empty))
    mcp = get_mcp_app(workspace_root=str(corpus_workspace))
    pair = [
        _pair_file_names(_parsed(generated, parser))
        for generated in await _scaffolded_files(
            mcp, {"pattern": "serdes", "wire_format": wire_format}
        )
    ]
    shims = {}
    for transport in _SHIM_TRANSPORTS:
        (generated,) = await _scaffolded_files(
            mcp, {"pattern": "shim", "wire_format": transport}
        )
        shims[transport] = _parsed(generated, parser)
    (ser_object, ser_classes), (deser_object, deser_classes) = pair
    arguments = _serdes_arguments(shims["udp"])

    assert [ser_object, deser_object] == arguments, "the pair's Ivy objects"
    assert [sorted(set(ser_classes)), sorted(set(deser_classes))] == [
        [arguments[0]],
        [arguments[1]],
    ], "the C++ classes the pair's native code names"
    for transport, shim in shims.items():
        assert (
            sorted({ser_object, deser_object} - shim.included) == []
        ), f"the {transport} shim's includes"
