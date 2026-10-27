"""Pattern analysis and scaffolding handlers for the Ivy LSP/MCP server.

Provides pure-function handlers for pattern detection, validation,
comparison, and template scaffolding.  Called by MCP tools registered
in ``mcp_server.py``.
"""

from __future__ import annotations

import difflib
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import yaml

logger = logging.getLogger(__name__)

# Maximum response size (2 MB)
MAX_RESPONSE_BYTES = 2 * 1024 * 1024

# A template placeholder, `{name}`, and a template header line declaring one,
# `#   {name}  - <description>`. Ivy comments are not told apart from code.
_PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
_DECLARATION_LINE = re.compile(r"^#\s+\{([A-Za-z_][A-Za-z0-9_]*)\}\s+-\s+(.*)$")

# The patterns folder and its catalog, under the workspace root, as a refusal
# names them.
_PATTERNS_DIR = "protocol-testing/patterns"
_CATALOG = f"{_PATTERNS_DIR}/pattern_catalog.yaml"

# The patterns scaffold has a reading for: _call_templates names the catalog keys
# a call reads for each. A catalog pattern outside these is never filled.
_READ_PATTERNS = ("serdes", "variants", "monitors", "shim", "module", "entity")


def _cap_list(response: dict, list_key: str) -> dict:
    """Truncate the main list if serialized size exceeds MAX_RESPONSE_BYTES."""
    encoded = json.dumps(response)
    if len(encoded) <= MAX_RESPONSE_BYTES:
        return response
    items = response.get(list_key, [])
    lo, hi = 0, len(items)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        response[list_key] = items[:mid]
        if len(json.dumps(response)) <= MAX_RESPONSE_BYTES:
            lo = mid
        else:
            hi = mid - 1
    response[list_key] = items[:lo]
    if lo < len(items):
        response["truncated"] = True
        response["totalCount"] = len(items)
    return response


def handle_pattern_analysis(
    root: str,
    params: dict,
) -> dict:
    """Analyze patterns in a protocol model.

    Args:
        root: Workspace root directory.
        params: Dict with keys:
            - protocol (str): Protocol name (e.g., "quic", "bgp")
            - mode (str): "detect" | "validate" | "compare"
            - pattern (str, optional): Specific pattern to analyze
            - reference_protocol (str, optional): For compare mode

    Returns:
        Dict with detected patterns, validation issues, or comparison.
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
        return {"success": False, "message": "protocol parameter required"}

    # Resolve protocol directory
    protocol_dir = _find_protocol_dir(root, protocol)
    if not protocol_dir:
        return {
            "success": False,
            "message": f"Protocol directory not found for '{protocol}'",
        }

    result = analyze_protocol(protocol_dir)

    if mode == "detect":
        detected = result.detected
        if pattern_filter:
            try:
                kind = PatternKind(pattern_filter)
                detected = [p for p in detected if p.kind == kind]
            except ValueError:
                return {
                    "success": False,
                    "message": f"Unknown pattern: {pattern_filter}",
                }

        return _cap_list(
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

    elif mode == "compare":
        if not ref_protocol:
            return {
                "success": False,
                "message": "reference_protocol required for compare mode",
            }

        ref_dir = _find_protocol_dir(root, ref_protocol)
        if not ref_dir:
            return {
                "success": False,
                "message": f"Reference protocol directory not found: '{ref_protocol}'",
            }

        ref_result = analyze_protocol(ref_dir)
        comparison = compare_protocols(result, ref_result)

        return {
            "success": True,
            "mode": "compare",
            **comparison,
        }

    else:
        return {"success": False, "message": f"Unknown mode: {mode}"}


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
        placeholders each file leaves unfilled; or ``success`` False with a
        ``message`` naming why nothing was generated.
    """
    protocol = params.get("protocol", "")
    pattern = params.get("pattern", "")
    wire_format = params.get("wire_format", "binary")
    role_type = params.get("role_type", "asymmetric")
    variant_names = params.get("variant_names")
    roles = params.get("roles")

    if not protocol or not pattern:
        return {"success": False, "message": "protocol and pattern required"}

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
        return _refusal(
            f"Unknown pattern: {pattern}. {scaffold_fills}",
            available=fillable,
            did_you_mean=close or None,
        )
    pattern = resolved
    pattern_info = catalog[pattern]
    templates = _templates_of(pattern_info)
    if not templates:
        return _refusal(
            f"{pattern} has no pattern template: analyze and validate detect it, "
            f"but scaffold has nothing to fill. {scaffold_fills}",
            available=fillable,
            did_you_mean=None,
        )
    if pattern not in _READ_PATTERNS:
        return _refusal(
            f"scaffold has no reading for {pattern}'s pattern templates. "
            f"{scaffold_fills}",
            available=fillable,
            did_you_mean=None,
        )

    refusal = _option_refusal(pattern, templates, wire_format, role_type)
    if refusal is not None:
        return _refusal(refusal)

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


def _refusal(message: str, **extra: Any) -> Dict[str, Any]:
    """A scaffold reply that generated nothing, its ``message`` naming why."""
    return {"success": False, "message": message, **extra}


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
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        first_line = (str(exc).splitlines() or [type(exc).__name__])[0]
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
    entity each key as a role type, both in catalog order.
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
        # Any wire format but "tcp" reads as UDP.
        transport = wire_format if wire_format in ("udp", "tcp") else "udp"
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
