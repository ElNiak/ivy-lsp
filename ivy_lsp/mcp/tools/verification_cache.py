"""Verification result cache: entry storage, freshness checks, eviction."""

from __future__ import annotations

import asyncio
import logging
import os
import re
from dataclasses import dataclass
from typing import Any

from ivy_lsp.core.patterns import INCLUDE_RE
from ivy_lsp.mcp import outcome as _outcome

logger = logging.getLogger(__name__)

CACHE_MAX_SIZE = 100

ISOLATE_STATUS_RE = re.compile(
    r"^\s*isolate\s+([\w.]+)\s*:\s*(PASS|FAIL|OK)\s*$", re.MULTILINE
)


@dataclass
class CacheEntry:
    """One cached verification result keyed by (abs_path, isolate)."""

    result: dict
    file_mtime: float
    include_mtimes: dict[str, float]


def create_cache() -> tuple[dict, asyncio.Lock, set]:
    """Create a fresh verification cache triple.

    Returns (cache_dict, async_lock, in_flight_set).
    """
    return {}, asyncio.Lock(), set()


def get_file_mtime(abs_path: str) -> float:
    """Get file mtime, returning 0.0 if file doesn't exist."""
    try:
        return os.path.getmtime(abs_path)
    except OSError:
        return 0.0


def get_include_mtimes(
    abs_path: str, resolver: Any, *, max_files: int = 500
) -> dict[str, float]:
    """Get mtimes for the file's transitive include closure.

    Walks includes breadth-first through ``resolver.resolve``, which applies
    the real search order (same directory, staging, workspace root, stdlib).
    Resolving a basename against the including file's own directory instead --
    the previous approach -- yielded paths that frequently did not exist, and a
    non-existent path has mtime 0.0 both when cached and when re-checked, so an
    edited include could never invalidate the entry.

    Args:
        abs_path: Absolute path of the entry file.
        resolver: Object exposing ``resolve(include_name, from_file)`` and
            returning an absolute path or None.
        max_files: Upper bound on closure size, guarding a pathological graph.

    Returns:
        Mapping of absolute include path to its mtime.
    """
    mtimes: dict[str, float] = {}
    seen: set[str] = {abs_path}
    queue: list[str] = [abs_path]
    while queue and len(mtimes) < max_files:
        current = queue.pop(0)
        try:
            with open(current, encoding="utf-8", errors="replace") as f:
                source = f.read()
        except OSError:
            continue
        for m in INCLUDE_RE.finditer(source):
            try:
                inc_path = resolver.resolve(m.group(1), current)
            except Exception:  # a resolver miss must not fail the whole verify
                logger.debug("include resolution failed for %s", m.group(1))
                inc_path = None
            if not inc_path or inc_path in seen:
                continue
            seen.add(inc_path)
            mtimes[inc_path] = get_file_mtime(inc_path)
            queue.append(inc_path)
    return mtimes


def cache_is_fresh(entry: CacheEntry, abs_path: str) -> bool:
    """Check if cached result is still fresh (no files changed)."""
    if get_file_mtime(abs_path) != entry.file_mtime:
        return False
    for inc_path, cached_mtime in entry.include_mtimes.items():
        if get_file_mtime(inc_path) != cached_mtime:
            return False
    return True


def evict_oldest(cache: dict, max_size: int = CACHE_MAX_SIZE) -> None:
    """Evict oldest cache entries when cache exceeds max_size."""
    while len(cache) > max_size:
        oldest_key = next(iter(cache))
        cache.pop(oldest_key)


def _isolate_outcome(
    iso_name: str, iso_success: bool, full_result: dict[str, Any]
) -> dict:
    """The outcome for one parsed ``isolate X: PASS`` status line.

    ``evaluated=1`` counts **the isolate**, not its checks: a status line
    carries a verdict and no tally, and the ``Isolate X:`` headers the check
    parser counts from are a different line shape emitted elsewhere in the
    output, so joining the two would assert a number this function cannot
    demonstrate it has. ``witness.granularity`` says so on the wire, where a
    consumer reading ``kind: "checks", evaluated: 1`` would otherwise take it
    for a single check.

    Args:
        iso_name: The isolate the status line names.
        iso_success: Whether its verdict was PASS or OK.
        full_result: The whole run's result, for its ``error_summary``.

    Returns:
        A validated outcome envelope.
    """
    if iso_success:
        out = _outcome.make(
            "ivy_verify",
            _outcome.PASS,
            evidence_=_outcome.evidence(
                "checks",
                evaluated=1,
                discharged=1,
                subjects=[iso_name],
                witness={"granularity": "isolate"},
            ),
        )
    else:
        # The run-wide error_summary may describe a different isolate's
        # failure; the entry's own error_summary field already inherits that
        # imprecision, and narrowing it is not this function's job.
        out = _outcome.make(
            "ivy_verify",
            _outcome.FAIL,
            reason="check_failed",
            detail=full_result.get("error_summary", "") or f"isolate {iso_name} failed",
            evidence_=_outcome.evidence(
                "checks",
                evaluated=1,
                refuted=1,
                subjects=[iso_name],
                witness={"granularity": "isolate"},
            ),
        )
    _outcome.validate(out)
    return out


def cache_per_isolate_results(
    cache: dict,
    abs_path: str,
    raw_output: str,
    full_result: dict[str, Any],
    include_mtimes: dict[str, float] | None = None,
) -> None:
    """Extract per-isolate status from verification output and cache each.

    ``include_mtimes`` is the entry file's include closure, shared with the
    whole-file cache entry. Omitting it leaves per-isolate entries with an
    empty closure, which no include edit can ever invalidate.

    Each entry states its own verdict as an outcome. It carries no
    ``check_results``, so both later layers leave that verdict alone --
    ``_with_verify_outcome`` skips a result with no check evidence, and
    ``safe_tool`` fills in a default only when the key is absent. Without it a
    failing isolate reached ``default_outcome`` as ERROR / internal_error and
    advised ``fix_environment``: restart a server, when the model is wrong.
    """
    for m in ISOLATE_STATUS_RE.finditer(raw_output):
        iso_name = m.group(1)
        status = m.group(2)
        iso_key = (abs_path, iso_name)
        if iso_key not in cache:
            iso_success = status in ("PASS", "OK")
            iso_outcome = _isolate_outcome(iso_name, iso_success, full_result)
            iso_diags = [
                d
                for d in full_result.get("diagnostics", [])
                if iso_name in d.get("message", "") or iso_name in d.get("file", "")
            ]
            cache[iso_key] = CacheEntry(
                result={
                    "success": iso_success,
                    "diagnostics": iso_diags,
                    "diagnostic_count": len(iso_diags),
                    "error_summary": (
                        full_result.get("error_summary", "") if not iso_success else ""
                    ),
                    "duration_seconds": full_result.get("duration_seconds", 0),
                    "cached": False,
                    "isolate": iso_name,
                    "outcome": iso_outcome,
                },
                file_mtime=get_file_mtime(abs_path),
                include_mtimes=dict(include_mtimes or {}),
            )
            evict_oldest(cache)


def get_cache_summary(cache: dict, max_size: int = CACHE_MAX_SIZE) -> dict[str, Any]:
    """Return verification cache summary for dashboard."""
    verified: list[str] = []
    failed: list[str] = []
    seen: set[str] = set()
    for key, entry in cache.items():
        path = key[0] if isinstance(key, tuple) else str(key)
        if path in seen:
            continue
        seen.add(path)
        if entry.result.get("success"):
            verified.append(path)
        else:
            failed.append(path)
    return {
        "verified_files": verified,
        "failed_files": failed,
        "cache_size": len(cache),
        "cache_max": max_size,
    }
