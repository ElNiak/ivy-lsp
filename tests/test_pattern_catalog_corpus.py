"""The corpus pattern catalog against the template files its patterns folder holds.

``protocol-testing/patterns/pattern_catalog.yaml`` names each pattern's template
files, and scaffold loads a template only when the path the catalog gives is a file
in that folder; otherwise the call is refused, naming that path. The files end
in ``.ivy.template`` so that the indexer skips them, and the catalog must spell them
so. Each template's header declares exactly the placeholders the template uses, and
scaffold names, per file, the ones its call leaves unfilled. The serdes pair each
wire format scaffolds declares, as its Ivy objects and as the C++ classes its native
code names, what both shims include and what the UDP shim passes to its serdes
instance. Each template's ``# Author writes:`` section names the author files it
includes and the names it uses that no pattern declares. The UDP shim's serdes reads
the message the variants pattern declares; the symmetric entity reads a serdes
instance the TCP shim declares, and the TCP shim hands what arrives to the entity's
Ivy instance. Each shim depends on exactly the patterns whose files it includes. One
protocol scaffolded pattern by pattern on each path, UDP and TCP, compiles with Ivy's
own tool beside the author files those sections list. These tests read the corpus
co-located with this checkout and skip without it.
"""

import json
import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml
from ivy import ivy_ast

from ivy_lsp.core.environment import ivy_stdlib_dir
from ivy_lsp.core.parsing.parser_session import IvyParserWrapper
from ivy_lsp.core.verification import _ivy_entry_command
from tests.helpers.mcp_helpers import extract_text, get_mcp_app
from tests.test_public_action_probe import requires_ivy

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

# A template's section naming what its author writes: one entry per line, an entry
# being the first word of a line that reads "#   <entry>  - <what it is>".
_AUTHOR_WRITES = "# Author writes:"
_AUTHOR_ENTRY = re.compile(r"^#\s+(\S+)\s+-\s")

# The scaffold calls of the UDP path besides its serdes pair, the variant named
# "message" as the variants file's own name has it.
_UDP_PATTERNS = (
    {"pattern": "variants", "variant_names": ["message"]},
    {"pattern": "entity", "role_type": "asymmetric"},
    {"pattern": "shim", "wire_format": "udp", "variant_names": ["message"]},
)

# The scaffold calls of the TCP path besides its serdes pair. No call passes roles, so
# the shim and the entity leave {role} unfilled alike.
_TCP_PATTERNS = (
    {"pattern": "variants", "variant_names": ["message"]},
    {"pattern": "entity", "role_type": "symmetric", "variant_names": ["message"]},
    {"pattern": "shim", "wire_format": "tcp", "variant_names": ["message"]},
)

# The author files of a protocol scaffolded on the UDP path, at their least: what the
# UDP set's sections list, declaring what those sections name and what the template
# placeholders left unfilled stand for. The test entry is the author's too: it
# includes the author files first, then each scaffolded file, the entity after the
# shim, which includes Ivy's ip before it.
_UDP_AUTHOR_FILES = {
    "demo_types": "#lang ivy1.7\n\ntype x_id_type\ntype x_msg_type_enum = {msg_a, msg_b}\n",
    "demo_application": "#lang ivy1.7\n",
    "demo_packet": (
        "#lang ivy1.7\n\n"
        "include collections\n\n"
        "type byte\n"
        "interpret byte -> bv[8]\n"
        "instance stream_pos : unbounded_sequence\n"
        "instance stream_data : array(stream_pos, byte)\n"
    ),
}
_UDP_TEST_ENTRY = """#lang ivy1.7

include demo_types
include demo_application
include demo_packet
include demo_message
include demo_ser
include demo_deser
include demo_shim
include demo_endpoint

action socket_endpoint(host:endpoint_id, s:net.socket) returns (src:ip.endpoint) = {
    src := endpoint_id_addr(host);
}

export demo_message_event
"""

# The author files of a protocol scaffolded on the TCP path, at their least: what the
# TCP set's sections list. Its types file also declares the byte stream, which the
# UDP path's packet file declares. The entry includes them as the UDP entry does; the
# shim itself includes the entity after its network instance.
_TCP_AUTHOR_FILES = {
    "demo_types": (
        "#lang ivy1.7\n\n"
        "include collections\n\n"
        "type x_id_type\n"
        "type x_msg_type_enum = {msg_a, msg_b}\n"
        "type byte\n"
        "interpret byte -> bv[8]\n"
        "instance stream_pos : unbounded_sequence\n"
        "instance stream_data : array(stream_pos, byte)\n"
    ),
    "demo_application": "#lang ivy1.7\n",
}
_TCP_TEST_ENTRY = """#lang ivy1.7

include demo_types
include demo_application
include demo_message
include demo_ser
include demo_deser
include demo_shim
include demo_endpoint

action socket_endpoint(s:net.socket) returns (src:x_id_type) = {
    src := demo_impl_instance.demoid;
}

export demo_message_event
"""

# The names the author files and the test entry declare for the templates to use,
# besides what the placeholder stand-ins name; the same on both paths.
_AUTHOR_NAMES = ("socket_endpoint", "stream_data")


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


def _include_answering_parser(tmp_path_factory) -> IvyParserWrapper:
    """An Ivy parser whose include callback answers every include with an empty module.

    Args:
        tmp_path_factory: Pytest's factory, for the empty module's folder.

    Returns:
        The parser.
    """
    empty = tmp_path_factory.mktemp("includes") / "empty.ivy"
    empty.write_text("")
    return IvyParserWrapper(resolve_callback=lambda name, from_file: str(empty))


def _filled(generated: dict) -> str:
    """A scaffolded file's content with a stand-in name for each unfilled placeholder.

    Args:
        generated: One ``files`` entry of a scaffold reply.

    Returns:
        The content, each unfilled ``{name}`` replaced by ``x_name``.
    """
    content = generated["content"]
    for placeholder in generated["unfilled_placeholders"]:
        name = placeholder["name"]
        content = content.replace(name, "x_" + name.strip("{}"))
    return content


def _parsed(generated: dict, parser: IvyParserWrapper):
    """Parse a scaffolded file with Ivy's parser, a stand-in for each unfilled name.

    Args:
        generated: One ``files`` entry of a scaffold reply.
        parser: A parser whose include callback answers every include.

    Returns:
        The parsed module.
    """
    result = parser.parse(_filled(generated), filename=generated["target"])
    assert result.success, (generated["target"], result.errors)
    return result.ast


def _author_writes(content: str) -> list[str] | None:
    """Read the entries of a file's ``# Author writes:`` section.

    Args:
        content: A scaffolded file's content.

    Returns:
        The entries in order (empty for a section that lists none), or None when
        the file has no such section.
    """
    lines = content.split("\n")
    if _AUTHOR_WRITES not in lines:
        return None
    entries = []
    for line in lines[lines.index(_AUTHOR_WRITES) + 1 :]:
        if not line.startswith("#  "):
            break
        entry = _AUTHOR_ENTRY.match(line)
        if entry:
            entries.append(entry.group(1))
    return entries


def _used_names(module) -> set[str]:
    """Every name a parsed file's syntax tree holds: its symbols, sorts and names.

    Ivy keeps a parameter's or a field's type as a sort beside the syntax tree's
    arguments, so every attribute of each node is read, not only its arguments.

    Args:
        module: A parsed file.

    Returns:
        The names, dotted ones whole.
    """
    names: set[str] = set()
    seen: set[int] = set()
    pending = [module]
    while pending:
        node = pending.pop()
        if isinstance(node, (list, tuple, set, frozenset)):
            pending.extend(node)
        elif isinstance(node, dict):
            pending.extend(node.values())
        elif type(node).__module__.startswith("ivy.") and id(node) not in seen:
            seen.add(id(node))
            for key, value in vars(node).items():
                if key in ("rep", "sort", "name") and isinstance(value, str):
                    names.add(value)
                else:
                    pending.append(value)
    return names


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


def _serdes_instances(module) -> list:
    """Read the serdes instances a file declares on its live lines.

    Args:
        module: A parsed file.

    Returns:
        Each serdes instance's name and its module application, in order.
    """
    return [
        (decl.args[0].args[0].rep, decl.args[0].args[1])
        for decl in module.decls
        if isinstance(decl, ivy_ast.InstantiateDecl)
        and decl.args[0].args[1].rep == "serdes"
    ]


def _serdes_arguments(module) -> list[str]:
    """Read the serializer and deserializer a shim passes to its serdes instance.

    Args:
        module: A parsed shim.

    Returns:
        The one serdes instance's third and fourth arguments.
    """
    applications = [application for _, application in _serdes_instances(module)]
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
    parser = _include_answering_parser(tmp_path_factory)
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


@pytest.mark.asyncio
async def test_every_template_names_the_author_files_it_includes_and_the_names_it_uses(
    corpus_workspace, tmp_path_factory
):
    """Each template's ``# Author writes:`` section against its own lines.

    An author file is a file the template includes that no scaffold call writes and
    Ivy's library does not hold: every one is listed, and every file listed is one.
    Every other entry is a name the template uses, read with Ivy's parser from
    scaffold's replies. Whether a section names every name its author must declare
    only a compile shows; the UDP and TCP sets' compile tests show it for those sets.
    """
    parser = _include_answering_parser(tmp_path_factory)
    mcp = get_mcp_app(workspace_root=str(corpus_workspace))
    scaffolded = [
        generated
        for options, _ in _SCAFFOLD_CALLS.values()
        for generated in await _scaffolded_files(mcp, options)
    ]
    written = {Path(generated["target"]).stem for generated in scaffolded}
    library = {path.stem for path in Path(ivy_stdlib_dir() or "").glob("*.ivy")}
    mismatches = {}
    for generated in scaffolded:
        entries = _author_writes(generated["content"])
        if entries is None:
            mismatches[generated["template"]] = f"no {_AUTHOR_WRITES!r} section"
            continue
        module = _parsed(generated, parser)
        authored = module.included - written - library
        listed_files = {entry for entry in entries if entry in module.included}
        used = _used_names(module)
        unused = [
            entry
            for entry in entries
            if entry not in module.included
            and not any(name == entry or name.startswith(entry + ".") for name in used)
        ]
        if listed_files != authored or unused:
            mismatches[generated["template"]] = {
                "unlisted_author_files": sorted(authored - listed_files),
                "listed_files_not_author_files": sorted(listed_files - authored),
                "listed_names_not_used": unused,
            }
    assert library, "Ivy's library files"
    assert mismatches == {}


@pytest.mark.asyncio
async def test_the_udp_shim_reads_the_message_the_variants_pattern_declares(
    corpus_workspace, tmp_path_factory
):
    """The UDP shim's serdes reads the variants file's message, and includes the file.

    Read with Ivy's parser from scaffold's replies, names only; the UDP set's compile
    test reads the rest.
    """
    parser = _include_answering_parser(tmp_path_factory)
    mcp = get_mcp_app(workspace_root=str(corpus_workspace))
    variants, _, shim = [
        (await _scaffolded_files(mcp, options))[0] for options in _UDP_PATTERNS
    ]
    messages = [
        decl.args[0].rep
        for decl in _parsed(variants, parser).decls
        if isinstance(decl, ivy_ast.ObjectDecl)
    ]
    shim_module = _parsed(shim, parser)
    ((_, serdes),) = _serdes_instances(shim_module)

    assert len(messages) == 1, messages
    assert serdes.args[0].rep == messages[0], "the message the UDP shim's serdes reads"
    assert (
        Path(variants["target"]).stem in shim_module.included
    ), "the UDP shim's include of the variants file"


def _implementation(module, action: str) -> list:
    """Read the actions a parsed file declares to implement *action*.

    Ivy names an ``implement`` block's action after the implemented one with a
    bracketed suffix, and ties the two with a mixin declaration.

    Args:
        module: A parsed file.
        action: The implemented action's name, such as ``net.recv_tcp``.

    Returns:
        The implementing actions' declarations.
    """
    mixers = {
        decl.args[0].mixer()
        for decl in module.decls
        if isinstance(decl, ivy_ast.MixinDecl)
        and isinstance(decl.args[0], ivy_ast.MixinImplementDef)
        and decl.args[0].mixee() == action
    }
    return [
        decl
        for decl in module.decls
        if isinstance(decl, ivy_ast.ActionDecl) and decl.args[0].args[0].rep in mixers
    ]


def _behavior_owners(module) -> list[str]:
    """Read the instances a parsed entity file gives a ``behavior`` action.

    Ivy's parser expands each module instance into its own actions, named after the
    instance.

    Args:
        module: A parsed file.

    Returns:
        The instance names, sorted.
    """
    return sorted(
        decl.args[0].args[0].rep.rsplit(".", 1)[0]
        for decl in module.decls
        if isinstance(decl, ivy_ast.ActionDecl)
        and decl.args[0].args[0].rep.endswith(".behavior")
    )


@pytest.mark.asyncio
async def test_the_tcp_shim_and_the_symmetric_entity_read_each_others_names(
    corpus_workspace, tmp_path_factory
):
    """The TCP shim and the symmetric entity meet by name.

    The entity deserializes with a serdes instance the shim declares; the shim's
    ``net.recv_tcp`` hands what arrives to the ``behavior`` of the entity's Ivy
    instance; and the entity declares both instances, the Ivy tester's and the
    implementation's. Read with Ivy's parser from scaffold's replies, names only. The
    TCP set's compile test reads the rest, but not the receive handler's call, which
    Ivy compiles whether or not it is there.
    """
    parser = _include_answering_parser(tmp_path_factory)
    mcp = get_mcp_app(workspace_root=str(corpus_workspace))
    entity, shim = [
        (await _scaffolded_files(mcp, options))[0] for options in _TCP_PATTERNS[1:]
    ]
    entity_module = _parsed(entity, parser)
    shim_module = _parsed(shim, parser)
    entity_names = _used_names(entity_module)
    read = [
        name
        for name, _ in _serdes_instances(shim_module)
        if f"{name}.from_bytes" in entity_names
    ]
    received = _used_names(_implementation(shim_module, "net.recv_tcp"))

    assert read, "the TCP shim's serdes instance the symmetric entity reads"
    assert "demo_ivy_instance.behavior" in received, "the TCP receive handler's call"
    assert _behavior_owners(entity_module) == [
        "demo_impl_instance",
        "demo_ivy_instance",
    ], "the symmetric entity's instances"


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", _SHIM_TRANSPORTS)
async def test_each_shim_depends_on_exactly_the_patterns_whose_files_it_includes(
    corpus_workspace, tmp_path_factory, transport
):
    """Scaffold's ``dependencies`` for a shim name the patterns whose files it includes.

    Every other template-bearing pattern is scaffolded to learn the files it writes;
    the shim's includes, read with Ivy's parser, name the patterns it needs, and the
    reply names exactly those, by their catalog keys.
    """
    parser = _include_answering_parser(tmp_path_factory)
    mcp = get_mcp_app(workspace_root=str(corpus_workspace))
    writers = {}
    for options, _ in _SCAFFOLD_CALLS.values():
        if options["pattern"] != "shim":
            for generated in await _scaffolded_files(mcp, options):
                writers[Path(generated["target"]).stem] = options["pattern"]
    result = await mcp.call_tool(
        "ivy_patterns",
        {
            "protocol": "demo",
            "mode": "scaffold",
            "pattern": "shim",
            "wire_format": transport,
        },
    )
    data = json.loads(extract_text(result))
    assert data["success"] is True, data
    (shim,) = data["files"]
    needed = {
        writers[stem] for stem in _parsed(shim, parser).included if stem in writers
    }

    assert sorted(data["dependencies"]) == sorted(needed)


def _compiled_beside_author_files(
    folder: Path, scaffolded: list[dict], author_files: dict[str, str], entry: str
) -> subprocess.CompletedProcess:
    """Write a scaffolded set beside its author files and entry, and run Ivy on it.

    Ivy's ``ivy_to_cpp target=test build=false`` turns the entry into C++: Ivy's parse,
    type check and code emission, with no C++ compiler.

    Args:
        folder: An empty folder to write the files into and run Ivy in.
        scaffolded: The scaffold replies' ``files`` entries.
        author_files: Each author file's stem and text.
        entry: The test entry's text, written as ``demo_test.ivy``.

    Returns:
        Ivy's finished run.
    """
    for generated in scaffolded:
        (folder / Path(generated["target"]).name).write_text(_filled(generated))
    for stem, text in author_files.items():
        (folder / f"{stem}.ivy").write_text(text)
    (folder / "demo_test.ivy").write_text(entry)
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("PANTHER_", "IVY_", "PYTHON"))
    }
    return subprocess.run(
        [
            *_ivy_entry_command("ivy_to_cpp", "main"),
            "target=test",
            "build=false",
            "demo_test.ivy",
        ],
        cwd=folder,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


def _listed_author_files_and_names(
    scaffolded: list[dict], parser: IvyParserWrapper
) -> tuple[list[str], list[str]]:
    """Read the author files and names a scaffolded set's sections list.

    Args:
        scaffolded: The scaffold replies' ``files`` entries.
        parser: A parser whose include callback answers every include.

    Returns:
        The listed author files and the listed names, each sorted.
    """
    listed_files, listed_names = set(), set()
    for generated in scaffolded:
        module = _parsed(generated, parser)
        for entry in _author_writes(generated["content"]) or []:
            (listed_files if entry in module.included else listed_names).add(entry)
    return sorted(listed_files), sorted(listed_names)


@requires_ivy
@pytest.mark.asyncio
@pytest.mark.parametrize("wire_format", _SERDES_FORMATS)
async def test_a_udp_protocol_scaffolded_pattern_by_pattern_compiles_beside_its_author_files(
    corpus_workspace, tmp_path, tmp_path_factory, wire_format
):
    """The UDP set, scaffolded through the tool, compiles beside its author files.

    The variants file, the asymmetric entity, the serdes pair and the UDP shim are
    written at scaffold's file names beside the author files and the test entry, and
    Ivy's ``ivy_to_cpp target=test build=false`` turns the entry into C++: Ivy's parse,
    type check and code emission, with no C++ compiler. The author files, and the
    names they and the entry declare, are the ones the UDP set's ``# Author writes:``
    sections list, so the compile also shows those sections name enough.
    """
    mcp = get_mcp_app(workspace_root=str(corpus_workspace))
    scaffolded = []
    for options in (*_UDP_PATTERNS, {"pattern": "serdes", "wire_format": wire_format}):
        scaffolded += await _scaffolded_files(mcp, options)
    run = _compiled_beside_author_files(
        tmp_path, scaffolded, _UDP_AUTHOR_FILES, _UDP_TEST_ENTRY
    )

    assert run.returncode == 0, run.stdout + run.stderr
    assert (tmp_path / "demo_test.cpp").stat().st_size > 0, "the emitted C++"
    listed_files, listed_names = _listed_author_files_and_names(
        scaffolded, _include_answering_parser(tmp_path_factory)
    )
    assert listed_files == sorted(_UDP_AUTHOR_FILES), "the author files listed"
    assert listed_names == sorted(_AUTHOR_NAMES), "the author names listed"


@requires_ivy
@pytest.mark.asyncio
@pytest.mark.parametrize("wire_format", _SERDES_FORMATS)
async def test_a_tcp_protocol_scaffolded_pattern_by_pattern_compiles_beside_its_author_files(
    corpus_workspace, tmp_path, tmp_path_factory, wire_format
):
    """The TCP set, scaffolded through the tool, compiles beside its author files.

    The variants file, the symmetric entity, the serdes pair and the TCP shim are
    written at scaffold's file names beside the author files and the test entry, and
    Ivy's ``ivy_to_cpp target=test build=false`` turns the entry into C++, as for the
    UDP set. The author files, and the names they and the entry declare, are the ones
    the TCP set's ``# Author writes:`` sections list, so the compile also shows those
    sections name enough.
    """
    mcp = get_mcp_app(workspace_root=str(corpus_workspace))
    scaffolded = []
    for options in (*_TCP_PATTERNS, {"pattern": "serdes", "wire_format": wire_format}):
        scaffolded += await _scaffolded_files(mcp, options)
    run = _compiled_beside_author_files(
        tmp_path, scaffolded, _TCP_AUTHOR_FILES, _TCP_TEST_ENTRY
    )

    assert run.returncode == 0, run.stdout + run.stderr
    assert (tmp_path / "demo_test.cpp").stat().st_size > 0, "the emitted C++"
    listed_files, listed_names = _listed_author_files_and_names(
        scaffolded, _include_answering_parser(tmp_path_factory)
    )
    assert listed_files == sorted(_TCP_AUTHOR_FILES), "the author files listed"
    assert listed_names == sorted(_AUTHOR_NAMES), "the author names listed"
