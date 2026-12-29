"""Pattern analysis and scaffolding handlers for the Ivy LSP/MCP server.

Provides pure-function handlers for pattern detection, validation,
comparison, and template scaffolding.  Called by MCP tools registered
in ``mcp_server.py``.
"""

from __future__ import annotations

import difflib
import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import yaml

from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.utils.response_cap import cap_response
from ivy_lsp.infra.utils.serialization import (
    UNREADABLE_YAML_ERRORS,
    unreadable_yaml_reason,
)

logger = get_logger(__name__)

# A template placeholder, `{name}`, and a template header line declaring one,
# `#   {name}  - <description>`. Ivy comments are not told apart from code.
_PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
_DECLARATION_LINE = re.compile(r"^#\s+\{([A-Za-z_][A-Za-z0-9_]*)\}\s+-\s+(.*)$")

# The name of a role or a variant, which scaffold writes into Ivy source.
_IVY_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# The patterns folder and its catalog, under the workspace root, as a refusal
# names them.
_PATTERNS_DIR = "protocol-testing/patterns"
_CATALOG = f"{_PATTERNS_DIR}/pattern_catalog.yaml"

# The patterns scaffold has a reading for: _call_templates names the catalog keys
# a call reads for each. A catalog pattern outside these is never filled.
_READ_PATTERNS = ("serdes", "variants", "monitors", "shim", "module", "entity")

# The wire formats a shim is scaffolded for.
_SHIM_FORMATS = ("binary", "udp", "tcp")


class PatternArgumentError(ValueError):
    """The call names a value a pattern handler does not take, or leaves one out.

    A fault of the workspace's own pattern files is no such error: it is a
    reply whose ``success`` is False.

    Attributes:
        extra: More keys for the reply, such as the values that would do.
    """

    def __init__(self, message: str, **extra: Any) -> None:
        """Carry the refusal's text and its extra reply keys.

        Args:
            message: Names the argument and what it accepts.
            **extra: More keys for the reply.
        """
        super().__init__(message)
        self.extra = extra


def handle_pattern_analysis(
    root: str,
    params: dict,
    files_of: Callable[[str], Tuple[List[str], Optional[dict]]],
) -> dict:
    """Analyze patterns in a protocol model.

    Args:
        root: Workspace root directory.
        params: Dict with keys:
            - protocol (str): Protocol name (e.g., "quic", "bgp")
            - mode (str): "detect" | "validate" | "compare"
            - pattern (str, optional): Specific pattern to analyze
            - reference_protocol (str, optional): For compare mode
        files_of: Given a protocol's absolute folder, returns the absolute paths
            of the .ivy files to read there and None; or no path and the reply
            that says why there is none, which is then this call's reply.

    Returns:
        Dict with detected patterns, validation issues, or comparison.

    Raises:
        PatternArgumentError: A param is missing or holds a value not taken.
    """
    try:
        from ivy_lsp.core.analysis.pattern_library import (
            PatternCrossReferencer,
            PatternKind,
            analyze_protocol,
            compare_protocols,
        )
    except ImportError:
        return {"success": False, "message": "pattern_library not available"}

    protocol = params.get("protocol", "")
    mode = params.get("mode", "detect")
    pattern_filter = params.get("pattern")
    ref_protocol = params.get("reference_protocol")

    if not protocol:
        raise PatternArgumentError("protocol parameter required")

    # Resolve protocol directory
    protocol_dir = _find_protocol_dir(root, protocol)
    if not protocol_dir:
        raise PatternArgumentError(
            f"Protocol directory not found for '{protocol}'. 'protocol' takes the "
            "name of a folder under protocol-testing/."
        )

    kind: PatternKind | None = None
    if mode == "detect" and pattern_filter:
        try:
            kind = PatternKind(pattern_filter)
        except ValueError:
            raise PatternArgumentError(
                f"Unknown pattern: {pattern_filter}. Valid patterns: "
                f"{sorted(k.value for k in PatternKind)}"
            ) from None
    ref_dir: Optional[str] = None
    if mode == "compare":
        if not ref_protocol:
            raise PatternArgumentError("reference_protocol required for compare mode")
        ref_dir = _find_protocol_dir(root, ref_protocol)
        if not ref_dir:
            raise PatternArgumentError(
                f"Reference protocol directory not found: '{ref_protocol}'. "
                "'reference_protocol' takes the name of a folder under "
                "protocol-testing/."
            )
    if mode not in ("detect", "validate", "compare"):
        raise PatternArgumentError(f"Unknown mode: {mode}")

    ivy_files, refusal = files_of(protocol_dir)
    if refusal is not None:
        return refusal
    result = analyze_protocol(protocol_dir, ivy_files)

    if mode == "detect":
        detected = result.detected
        if kind is not None:
            detected = [p for p in detected if p.kind == kind]

        return cap_response(
            {
                "success": True,
                "protocol": protocol,
                "mode": "detect",
                "summary": result.summary,
                "patterns": [
                    {
                        "kind": p.kind.value,
                        "file": os.path.relpath(p.file, root),
                        "line": p.line,
                        "name": p.name,
                        "details": p.details,
                    }
                    for p in detected
                ],
            },
            "patterns",
        )

    elif mode == "validate":
        xref = PatternCrossReferencer(result)
        issues = xref.validate_all()
        result.issues = issues

        return {
            "success": True,
            "protocol": protocol,
            "mode": "validate",
            "summary": result.summary,
            "issues": [
                {
                    "severity": i.severity,
                    "pattern": i.pattern.value,
                    "message": i.message,
                    "file": os.path.relpath(i.file, root) if i.file else None,
                    "line": i.line,
                    "related": i.related,
                }
                for i in issues
            ],
            "issue_count": len(issues),
        }

    assert ref_dir is not None  # compare, whose reference is resolved above
    ref_files, refusal = files_of(ref_dir)
    if refusal is not None:
        return refusal
    ref_result = analyze_protocol(ref_dir, ref_files)
    comparison = compare_protocols(result, ref_result)

    return {
        "success": True,
        "mode": "compare",
        **comparison,
    }


def handle_pattern_scaffold(
    root: str,
    params: dict,
) -> dict:
    """Load and customize a pattern template.

    Every refusal names its cause: the argument and the values it accepts, a
    pattern scaffold cannot fill, or the corpus path and what is wrong with it.
    ``available`` and ``did_you_mean`` draw only from the patterns scaffold
    fills, read from the catalog. A pattern template the call reads that the
    catalog does not name, or that cannot be read, refuses the whole call.

    Args:
        root: Workspace root directory.
        params: Dict with keys:
            - protocol (str): Protocol name
            - pattern (str): Pattern kind (serdes, variants, etc.)
            - wire_format (str, optional): "binary" or "json" (for serdes)
            - role_type (str, optional): "asymmetric" or "symmetric" (for entity)
            - variant_names (list, optional): Only the first fills
              {variant_name}; omitted, it stays unfilled
            - roles (list, optional): Only the first fills {role}; omitted, it
              stays unfilled

    Returns:
        Dict with generated source code, target file paths, and the
        placeholders each file leaves unfilled; or, for a fault of the pattern
        files, ``success`` False with a ``message`` naming why nothing was
        generated.

    Raises:
        PatternArgumentError: A param is missing or holds a value not taken;
            for a pattern, ``extra`` holds ``available`` and ``did_you_mean``.
    """
    protocol = params.get("protocol", "")
    pattern = params.get("pattern", "")
    wire_format = params.get("wire_format", "binary")
    role_type = params.get("role_type", "asymmetric")
    variant_names = params.get("variant_names")
    roles = params.get("roles")

    if not protocol or not pattern:
        raise PatternArgumentError("protocol and pattern required")
    for argument, names in (("variant_names", variant_names), ("roles", roles)):
        for name in names or []:
            if not _IVY_NAME.fullmatch(name):
                raise PatternArgumentError(
                    f"Invalid '{argument}': {name!r} is not an Ivy name of letters, "
                    "digits and '_', which starts with a letter or '_'."
                )

    patterns_dir = os.path.join(root, _PATTERNS_DIR)
    if not os.path.exists(patterns_dir):
        return _refusal(
            f"No pattern templates: {_PATTERNS_DIR}/ does not exist under the "
            f"workspace root {root}."
        )
    if not os.path.isdir(patterns_dir):
        return _refusal(
            f"No pattern templates: {_PATTERNS_DIR}/ is not a directory under the "
            f"workspace root {root}."
        )

    catalog, problem = _load_catalog(patterns_dir)
    if problem is not None:
        return _refusal(f"No pattern catalog: {_CATALOG} {problem}.")

    fillable = [
        name
        for name, info in catalog.items()
        if name in _READ_PATTERNS and _templates_of(info)
    ]
    scaffold_fills = "Scaffold fills: " + ", ".join(fillable) + "."
    resolved = _resolve_pattern(pattern, catalog)
    if resolved is None:
        close = difflib.get_close_matches(pattern, fillable, n=3, cutoff=0.6)
        raise PatternArgumentError(
            f"Unknown pattern: {pattern}. {scaffold_fills}",
            available=fillable,
            did_you_mean=close or None,
        )
    pattern = resolved
    pattern_info = catalog[pattern]
    templates = _templates_of(pattern_info)
    if not templates:
        raise PatternArgumentError(
            f"{pattern} has no pattern template: analyze and validate detect it, "
            f"but scaffold has nothing to fill. {scaffold_fills}",
            available=fillable,
            did_you_mean=None,
        )
    if pattern not in _READ_PATTERNS:
        raise PatternArgumentError(
            f"scaffold has no reading for {pattern}'s pattern templates. "
            f"{scaffold_fills}",
            available=fillable,
            did_you_mean=None,
        )

    refusal = _option_refusal(pattern, templates, wire_format, role_type)
    if refusal is not None:
        raise PatternArgumentError(refusal)

    reads = _call_templates(pattern, protocol, wire_format, role_type)
    unnamed = [key for key, _ in reads if not isinstance(templates.get(key), str)]
    if unnamed:
        return _refusal(
            "\n".join(
                f"The pattern catalog {_CATALOG} names no {key} pattern template "
                f"for {pattern}."
                for key in unnamed
            )
        )

    # Each template the call reads, in the catalog's order, so that a refusal
    # lists the bad ones as the catalog does.
    read_keys = {key for key, _ in reads}
    texts: Dict[str, str] = {}
    problems: List[str] = []
    for key, tpl_path in templates.items():
        if key not in read_keys:
            continue
        text, problem = _read_template(os.path.join(patterns_dir, tpl_path))
        if problem is None:
            texts[key] = text
        else:
            problems.append(
                f"The pattern catalog names {tpl_path} for {pattern}, but "
                f"{_PATTERNS_DIR}/{tpl_path} {problem}."
            )
    if problems:
        return _refusal("\n".join(problems))

    # The placeholders this call fills; every other one stays as written.
    fills = {"prot": protocol, "PROT": protocol.upper()}
    if roles:
        fills["role"] = roles[0]
    if variant_names:
        fills["variant_name"] = variant_names[0]

    return {
        "success": True,
        "protocol": protocol,
        "pattern": pattern,
        "files": [
            _scaffold_file(templates[key], target, texts[key], fills)
            for key, target in reads
        ],
        "dependencies": pattern_info.get("depends_on", []),
        "layer": pattern_info.get("layer"),
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _find_protocol_dir(root: str, protocol: str) -> Optional[str]:
    """Find protocol directory under protocol-testing/."""
    candidates = [
        os.path.join(root, "protocol-testing", protocol),
        os.path.join(root, "protocol-testing", "apt", "apt_protocols", protocol),
    ]
    for c in candidates:
        if os.path.isdir(c):
            return c
    return None


def _refusal(message: str) -> Dict[str, Any]:
    """A scaffold reply for pattern files at fault, its ``message`` naming why."""
    return {"success": False, "message": message}


def _load_catalog(patterns_dir: str) -> Tuple[Dict[Any, Any], Optional[str]]:
    """Read the catalog's ``patterns`` mapping, or say what is wrong with it.

    The path is classified before it is opened, so that nothing but a regular
    file is read.

    Returns:
        The mapping and None; or an empty mapping and what is wrong with the
        catalog, worded to follow its path in a refusal.
    """
    path = os.path.join(patterns_dir, "pattern_catalog.yaml")
    if not os.path.exists(path):
        return {}, "does not exist"
    if not os.path.isfile(path):
        return {}, "is not a regular file"
    try:
        with open(path, encoding="utf-8") as fh:
            catalog = yaml.safe_load(fh)
    except UNREADABLE_YAML_ERRORS as exc:
        reason = unreadable_yaml_reason(exc)
        first_line = (reason.splitlines() or [type(exc).__name__])[0]
        return {}, f"cannot be read as YAML: {first_line}"
    patterns = catalog.get("patterns") if isinstance(catalog, dict) else None
    if not isinstance(patterns, dict) or not patterns:
        return {}, "names no pattern"
    return patterns, None


def _templates_of(info: Any) -> Dict[Any, Any]:
    """A catalog entry's ``templates`` mapping; empty when it names none."""
    templates = info.get("templates") if isinstance(info, dict) else None
    return templates if isinstance(templates, dict) else {}


def _resolve_pattern(pattern: str, catalog: Dict[Any, Any]) -> Optional[str]:
    """The catalog pattern *pattern* names, matching a singular or a plural."""
    if pattern in catalog:
        return pattern
    if pattern.endswith("s") and pattern[:-1] in catalog:
        return pattern[:-1]
    if not pattern.endswith("s") and pattern + "s" in catalog:
        return pattern + "s"
    return None


def _either(values: List[str]) -> str:
    """Quote *values* as a choice: ``'a'``, ``'a' or 'b'``, ``'a', 'b' or 'c'``."""
    quoted = [f"'{value}'" for value in values]
    if len(quoted) == 1:
        return quoted[0]
    return ", ".join(quoted[:-1]) + " or " + quoted[-1]


def _option_refusal(
    pattern: str, templates: Dict[Any, Any], wire_format: str, role_type: str
) -> Optional[str]:
    """Why the call's option names no pattern template, or None when it names one.

    The accepted values are read from the pattern's template keys: serdes takes
    the wire format each ``<format>_ser`` or ``<format>_deser`` key names, and
    entity each key as a role type, both in catalog order. shim takes the wire
    formats :func:`_call_templates` reads for it.
    """
    if pattern == "serdes":
        formats: List[str] = []
        for key in templates:
            for suffix in ("_ser", "_deser"):
                if isinstance(key, str) and key.endswith(suffix):
                    fmt = key[: -len(suffix)]
                    if fmt and fmt not in formats:
                        formats.append(fmt)
        if formats and wire_format not in formats:
            return (
                f"wire_format '{wire_format}' names no serdes pattern template: "
                f"serdes takes wire_format {_either(formats)}."
            )
    elif pattern == "entity":
        role_types = [str(key) for key in templates]
        if role_type not in role_types:
            return (
                f"role_type '{role_type}' names no entity pattern template: "
                f"entity takes role_type {_either(role_types)}."
            )
    elif pattern == "shim" and wire_format not in _SHIM_FORMATS:
        return (
            f"wire_format '{wire_format}' names no shim pattern template: "
            f"shim takes wire_format {_either(list(_SHIM_FORMATS))}."
        )
    return None


def _call_templates(
    pattern: str, protocol: str, wire_format: str, role_type: str
) -> List[Tuple[str, str]]:
    """The catalog keys a call reads for *pattern*, each with its target file.

    Raises:
        ValueError: *pattern* is not one of ``_READ_PATTERNS``.
    """
    stack = f"{protocol}/{protocol}_stack"
    if pattern == "serdes":
        return [
            (key, f"{stack}/{protocol}_{key.split('_', 1)[1]}.ivy")
            for key in (f"{wire_format}_ser", f"{wire_format}_deser")
        ]
    if pattern == "variants":
        return [("frame", f"{stack}/{protocol}_message.ivy")]
    if pattern == "monitors":
        return [
            (key, f"{protocol}/{protocol}_entities/{protocol}_{key}.ivy")
            for key in ("before_after", "finalize", "export_weight")
        ]
    if pattern == "shim":
        # "binary", the argument's default, reads as UDP.
        transport = "tcp" if wire_format == "tcp" else "udp"
        return [(transport, f"{protocol}/{protocol}_shims/{protocol}_shim.ivy")]
    if pattern == "module":
        return [("parameterized", f"{stack}/{protocol}_module.ivy")]
    if pattern == "entity":
        return [(role_type, f"{stack}/{protocol}_endpoint.ivy")]
    raise ValueError(f"scaffold has no reading for pattern {pattern!r}")


def _read_template(path: str) -> Tuple[str, Optional[str]]:
    """A pattern template's text, or what is wrong with it.

    The path is classified before it is opened, so that nothing but a regular
    file is read: a FIFO, opened, would wait for a writer.

    Returns:
        The text and None; or an empty text and what is wrong, worded to follow
        the template's path in a refusal.
    """
    if not os.path.exists(path):
        return "", "does not exist"
    if os.path.isdir(path):
        return "", "is a directory"
    if not os.path.isfile(path):
        return "", "is not a regular file"
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
    except (OSError, UnicodeDecodeError):
        return "", "is unreadable"
    if not text:
        return "", "is empty"
    return text, None


def _declared_placeholder(line: str) -> Optional[Tuple[str, str]]:
    """Return the placeholder a template header line declares, and its text.

    A declaration line reads ``#   {name}  - <description>``.
    """
    match = _DECLARATION_LINE.match(line)
    if not match:
        return None
    return "{" + match.group(1) + "}", match.group(2).strip()


def _substitute(text: str, fills: Dict[str, str]) -> str:
    """Fill each placeholder *fills* names, leaving declaration lines as written."""
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if _declared_placeholder(line) is None:
            lines[i] = _PLACEHOLDER.sub(
                lambda m: fills.get(m.group(1), m.group(0)), line
            )
    return "\n".join(lines)


def _unfilled_placeholders(text: str, fills: Dict[str, str]) -> List[Dict[str, Any]]:
    """List the placeholders a template uses that *fills* does not name.

    A use is a placeholder on any line but a declaration line. Each name comes
    once, in first-use order, with the text of the first line declaring it, or
    None when no line does.
    """
    declared: Dict[str, str] = {}
    used: List[str] = []
    for line in text.split("\n"):
        declaration = _declared_placeholder(line)
        if declaration is not None:
            declared.setdefault(*declaration)
            continue
        for match in _PLACEHOLDER.finditer(line):
            if match.group(1) not in fills and match.group(0) not in used:
                used.append(match.group(0))
    return [{"name": name, "description": declared.get(name)} for name in used]


def _scaffold_file(
    tpl_path: str,
    target: str,
    text: str,
    fills: Dict[str, str],
) -> Dict[str, Any]:
    """Fill one template's *text* for a ``files`` entry.

    The placeholders left unfilled are read from the template, not from the
    filled content, where a filled ``{{role}}`` reads as a placeholder.
    """
    return {
        "template": tpl_path,
        "target": target,
        "content": _substitute(text, fills),
        "unfilled_placeholders": _unfilled_placeholders(text, fills),
    }
