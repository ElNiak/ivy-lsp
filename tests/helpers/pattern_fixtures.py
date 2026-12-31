"""Fixture protocols for the ``ivy_patterns`` tool, and its rendered reply.

Shared by ``tests/test_tools_patterns.py``, which reads the raw reply, and
``tests/test_formatters.py``, which reads the markdown a client receives, so
both drive the registered tool on the same workspaces.
"""

from __future__ import annotations

from pathlib import Path

from mcp.types import CallToolResult, TextContent

# 0-based: include@1, object pkt@2, instance ser@6, implement@8. No blank line
# precedes a declaration, so every detector's match starts on its own line.
PATTERN_LINES_SOURCE = """#lang ivy1.7
include linep_types
object pkt = {
    type this = struct {
        len : u16
    }
    instance ser : serdes(this, bytes, pkt_ser, pkt_deser)
}
implement send_raw {
    call _finalize;
}
"""

# An exported action no monitor names: validate's monitor check reports it as a
# warning with no file, so its line shows as 0.
UNMONITORED_EXPORT_SOURCE = "#lang ivy1.7\nexport action send\n"

# A module defined and never instantiated: the second protocol of a comparison.
UNUSED_MODULE_SOURCE = "#lang ivy1.7\nmodule thing(x) = {\n    action go\n}\n"

# A small catalog of its own, naming templates at paths it writes, so the scaffold
# fixture depends on no corpus; the corpus's catalog is pinned to its own files in
# test_pattern_catalog_corpus.py. Variants names no layer and no dependencies.
_CATALOG = """patterns:
  serdes:
    layer: 13
    depends_on: [variants]
    templates:
      binary_ser: serdes/binary_ser.ivy
      binary_deser: serdes/binary_deser.ivy
  variants:
    templates:
      frame: variants/frame.ivy
  entity:
    templates:
      symmetric: entities/symmetric.ivy
"""

# Its header declares five placeholders: {msg_type} is used nowhere, and the body
# uses {role_b}, {variant_1} and {net_module}, which no line declares.
# `{{role}}` is an enum of one element once {role} is filled.
_SYMMETRIC_ENTITY_TEMPLATE = """#lang ivy1.7
# Placeholders:
#   {prot}          - protocol name
#   {role}          - this endpoint's role
#   {variant_name}  - the frame's name
#   {id_type}       - identifier type for endpoints
#   {msg_type}      - declared, used nowhere
object {prot}_endpoint = {
    type this = {{role}}
    individual peer : {id_type}
    individual other : {role_b}
    action on_{variant_name}
    action on_{variant_1}
    action send(dst:{net_module})
}
"""

_TEMPLATES = {
    "serdes/binary_ser.ivy": (
        "#lang ivy1.7\nobject {prot}_ser = {\n    action write\n}\n"
    ),
    "serdes/binary_deser.ivy": (
        "#lang ivy1.7\nobject {prot}_deser = {\n    action read\n}\n"
    ),
    "variants/frame.ivy": "#lang ivy1.7\nobject {prot}_frame = {}\n",
    "entities/symmetric.ivy": _SYMMETRIC_ENTITY_TEMPLATE,
}


def write_protocol_file(root: Path, protocol: str, name: str, source: str) -> Path:
    """Write one ``.ivy`` file in a protocol's stack folder.

    Args:
        root: The workspace root.
        protocol: The protocol's folder under ``protocol-testing/``.
        name: The file's basename.
        source: The file's text.

    Returns:
        The path written.
    """
    stack = root / "protocol-testing" / protocol / f"{protocol}_stack"
    stack.mkdir(parents=True, exist_ok=True)
    path = stack / name
    path.write_text(source)
    return path


def write_linep(root: Path, *, unmonitored_export: bool = False) -> None:
    """Write the ``linep`` protocol: its frame file, and optionally an export.

    Args:
        root: The workspace root.
        unmonitored_export: Also write ``linep_send.ivy``, whose export gives
            validate an issue with no file.
    """
    write_protocol_file(root, "linep", "linep_frame.ivy", PATTERN_LINES_SOURCE)
    if unmonitored_export:
        write_protocol_file(root, "linep", "linep_send.ivy", UNMONITORED_EXPORT_SOURCE)


def write_pattern_catalog(
    root: Path, catalog: str, templates: dict[str, str | bytes]
) -> Path:
    """Write a patterns folder: a catalog's text and the template files given.

    Args:
        root: The workspace root.
        catalog: The text of ``pattern_catalog.yaml``.
        templates: Each template's path under the patterns folder, with its
            text, or its bytes for a file that is not UTF-8.

    Returns:
        The patterns folder.
    """
    patterns = root / "protocol-testing" / "patterns"
    patterns.mkdir(parents=True, exist_ok=True)
    for relative, content in templates.items():
        path = patterns / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content)
    (patterns / "pattern_catalog.yaml").write_text(catalog)
    return patterns


def write_pattern_templates(root: Path) -> None:
    """Write a pattern catalog and the templates it names.

    Args:
        root: The workspace root.
    """
    write_pattern_catalog(root, _CATALOG, dict(_TEMPLATES))


def pattern_call(root: Path, mode: str) -> dict:
    """Write the fixture for an analyze, validate, compare or scaffold call.

    Analyze, validate and compare read ``linep`` with its unmonitored export;
    compare reads ``otherp`` as the reference protocol, and scaffold reads the
    fixture catalog's serdes templates. Check reads a layered workspace of its own.

    Args:
        root: The workspace root.
        mode: The ``ivy_patterns`` mode.

    Returns:
        The tool's arguments for that call.
    """
    args = {"protocol": "linep", "mode": mode}
    if mode == "scaffold":
        write_pattern_templates(root)
        args["pattern"] = "serdes"
        return args
    write_linep(root, unmonitored_export=True)
    if mode == "compare":
        write_protocol_file(root, "otherp", "otherp_mod.ivy", UNUSED_MODULE_SOURCE)
        args["reference_protocol"] = "otherp"
    return args


def entity_scaffold_call(
    root: Path,
    *,
    roles: list[str] | None = None,
    variant_names: list[str] | None = None,
) -> dict:
    """Write the fixture catalog for a scaffold call on its symmetric entity.

    Args:
        root: The workspace root.
        roles: The call's ``roles``, left out when None; only the first fills
            the template's ``{role}``.
        variant_names: The call's ``variant_names``, left out when None; only
            the first fills the template's ``{variant_name}``.

    Returns:
        The tool's arguments for that call.
    """
    write_pattern_templates(root)
    args = {
        "protocol": "linep",
        "mode": "scaffold",
        "pattern": "entity",
        "role_type": "symmetric",
    }
    if roles is not None:
        args["roles"] = roles
    if variant_names is not None:
        args["variant_names"] = variant_names
    return args


def rendered_text(result: CallToolResult) -> str:
    """Return the markdown a client receives from a tool call.

    With raw JSON off, ``safe_tool`` returns a ``CallToolResult`` whose text
    content is the rendered reply (``tests.helpers.mcp_helpers.extract_text``
    reads raw-JSON replies, not this).

    Args:
        result: What ``call_tool`` returned.

    Returns:
        The text content, joined.
    """
    assert isinstance(result, CallToolResult), f"not a rendered reply: {result!r}"
    texts = []
    for block in result.content:
        assert isinstance(block, TextContent), f"not a text block: {block!r}"
        texts.append(block.text)
    return "\n".join(texts)
