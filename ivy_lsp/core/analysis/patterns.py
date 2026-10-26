"""Pattern analysis and scaffolding handlers for the Ivy LSP/MCP server.

Provides pure-function handlers for pattern detection, validation,
comparison, and template scaffolding.  Called by MCP tools registered
in ``mcp_server.py``.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Maximum response size (2 MB)
MAX_RESPONSE_BYTES = 2 * 1024 * 1024

# A template placeholder, `{name}`, and a template header line declaring one,
# `#   {name}  - <description>`. Ivy comments are not told apart from code.
_PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
_DECLARATION_LINE = re.compile(r"^#\s+\{([A-Za-z_][A-Za-z0-9_]*)\}\s+-\s+(.*)$")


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
        placeholders each file leaves unfilled.
    """
    protocol = params.get("protocol", "")
    pattern = params.get("pattern", "")
    wire_format = params.get("wire_format", "binary")
    role_type = params.get("role_type", "asymmetric")
    variant_names = params.get("variant_names")
    roles = params.get("roles")

    if not protocol or not pattern:
        return {"success": False, "message": "protocol and pattern required"}

    # Find patterns directory
    patterns_dir = _find_patterns_dir(root)
    if not patterns_dir:
        return {"success": False, "message": "patterns directory not found"}

    # Load template catalog
    catalog = _load_catalog(patterns_dir)
    if not catalog:
        return {"success": False, "message": "pattern_catalog.yaml not found"}

    available_patterns = catalog.get("patterns", {})
    pattern_info = available_patterns.get(pattern)

    # Fuzzy match: try singular/plural normalization and close matches
    if not pattern_info:
        import difflib

        available_keys = list(available_patterns.keys())
        # Try singular/plural normalization
        normalized = pattern
        if pattern.endswith("s") and pattern[:-1] in available_patterns:
            normalized = pattern[:-1]
        elif not pattern.endswith("s") and (pattern + "s") in available_patterns:
            normalized = pattern + "s"

        if normalized != pattern:
            pattern_info = available_patterns.get(normalized)
            pattern = normalized  # Use the resolved name

        if not pattern_info:
            close = difflib.get_close_matches(pattern, available_keys, n=3, cutoff=0.6)
            return {
                "success": False,
                "message": f"Unknown pattern: {pattern}",
                "available": available_keys,
                "did_you_mean": close if close else None,
            }

    # Determine template files to load
    templates = pattern_info.get("templates", {})
    files_to_generate: List[Dict[str, Any]] = []

    # The placeholders this call fills; every other one stays as written.
    fills = {"prot": protocol, "PROT": protocol.upper()}
    if roles:
        fills["role"] = roles[0]
    if variant_names:
        fills["variant_name"] = variant_names[0]

    if pattern == "serdes":
        ser_key = f"{wire_format}_ser"
        deser_key = f"{wire_format}_deser"
        for key in [ser_key, deser_key]:
            tpl_path = templates.get(key)
            if tpl_path:
                target = (
                    f"{protocol}/{protocol}_stack/{protocol}_{key.split('_', 1)[1]}.ivy"
                )
                entry = _scaffold_file(patterns_dir, tpl_path, target, fills)
                if entry:
                    files_to_generate.append(entry)

    elif pattern == "variants":
        tpl_path = templates.get("frame")
        if tpl_path:
            target = f"{protocol}/{protocol}_stack/{protocol}_message.ivy"
            entry = _scaffold_file(patterns_dir, tpl_path, target, fills)
            if entry:
                files_to_generate.append(entry)

    elif pattern == "monitors":
        for key in ["before_after", "finalize", "export_weight"]:
            tpl_path = templates.get(key)
            if tpl_path:
                suffix = key.replace("_", "_")
                target = f"{protocol}/{protocol}_entities/{protocol}_{suffix}.ivy"
                entry = _scaffold_file(patterns_dir, tpl_path, target, fills)
                if entry:
                    files_to_generate.append(entry)

    elif pattern == "shim":
        transport = wire_format if wire_format in ("udp", "tcp") else "udp"
        tpl_path = templates.get(transport)
        if tpl_path:
            target = f"{protocol}/{protocol}_shims/{protocol}_shim.ivy"
            entry = _scaffold_file(patterns_dir, tpl_path, target, fills)
            if entry:
                files_to_generate.append(entry)

    elif pattern == "module":
        tpl_path = templates.get("parameterized")
        if tpl_path:
            target = f"{protocol}/{protocol}_stack/{protocol}_module.ivy"
            entry = _scaffold_file(patterns_dir, tpl_path, target, fills)
            if entry:
                files_to_generate.append(entry)

    elif pattern == "entity":
        key = role_type
        tpl_path = templates.get(key)
        if tpl_path:
            target = f"{protocol}/{protocol}_stack/{protocol}_endpoint.ivy"
            entry = _scaffold_file(patterns_dir, tpl_path, target, fills)
            if entry:
                files_to_generate.append(entry)

    if not files_to_generate:
        return {
            "success": False,
            "message": f"No templates found for pattern '{pattern}' with options",
        }

    return {
        "success": True,
        "protocol": protocol,
        "pattern": pattern,
        "files": files_to_generate,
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


def _find_patterns_dir(root: str) -> Optional[str]:
    """Find the patterns template directory."""
    d = os.path.join(root, "protocol-testing", "patterns")
    return d if os.path.isdir(d) else None


def _load_catalog(patterns_dir: str) -> Optional[dict]:
    """Load pattern_catalog.yaml."""
    catalog_path = os.path.join(patterns_dir, "pattern_catalog.yaml")
    if not os.path.isfile(catalog_path):
        return None
    try:
        # Use a simple YAML-like parser to avoid requiring pyyaml
        # For production, this should use yaml.safe_load
        import yaml

        with open(catalog_path, encoding="utf-8") as f:
            return yaml.safe_load(f)
    except ImportError:
        # Fallback: try to parse enough for our needs
        logger.warning("PyYAML not available; catalog loading limited")
        return None
    except Exception:
        logger.warning("Failed to load pattern catalog", exc_info=True)
        return None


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
    patterns_dir: str,
    tpl_path: str,
    target: str,
    fills: Dict[str, str],
) -> Optional[Dict[str, Any]]:
    """Fill one template for a ``files`` entry; None when it is unreadable or empty.

    The placeholders left unfilled are read from the template, not from the
    filled content, where a filled ``{{role}}`` reads as a placeholder.
    """
    template_path = os.path.join(patterns_dir, tpl_path)
    if not os.path.isfile(template_path):
        return None
    try:
        with open(template_path, encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return None

    content = _substitute(text, fills)
    if not content:
        return None
    return {
        "template": tpl_path,
        "target": target,
        "content": content,
        "unfilled_placeholders": _unfilled_placeholders(text, fills),
    }
