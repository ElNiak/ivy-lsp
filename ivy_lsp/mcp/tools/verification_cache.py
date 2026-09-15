"""Verification result cache: entry storage, freshness checks, eviction."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from ivy_lsp.core.patterns import INCLUDE_RE
from ivy_lsp.infra.utils.hashing import file_sha256
from ivy_lsp.mcp import outcome as _outcome

logger = logging.getLogger(__name__)

CACHE_MAX_SIZE = 100

#: Per-protocol index directory, and the ledger's home. Spelled as a literal in
#: `ivy_lsp.core.workspace.context` too; named here because the fingerprint
#: ledger is written by a caller that has only a protocol directory in hand.
INDEX_DIR_NAME = ".ivy-index"

#: The durable half of the cache: fingerprints only, never results. See
#: `append_fingerprint` for why the two are kept apart.
RESULT_FINGERPRINTS_FILENAME = "result_fingerprints.jsonl"

#: Size past which `_compact_fingerprints` collapses the ledger to one record
#: per key. Each record carries a whole include closure, so the file grows by a
#: few KB per verification and is almost entirely superseded records.
FINGERPRINT_LEDGER_MAX_BYTES = 2 * 1024 * 1024

# JSON object keys are strings, so the ``(abs_path, isolate)`` tuple has to be
# flattened to survive a save. NUL is the one character a POSIX path cannot
# contain, and ``validate_ivy_param`` confines an isolate name to
# ``[a-zA-Z0-9_.]`` -- so neither half can smuggle the separator in and split
# a key at the wrong place.
_KEY_SEP = "\x00"

#: The isolate slot a fan-out's merged result is keyed under, so it can never be
#: served to a caller who asked for the whole file -- or the reverse. The two are
#: different verifications over different scopes: a fan-out runs each declared
#: isolate and never attempts the top-level scope (``detect_isolates_for_file``
#: cannot return ``this``, which is not a declared symbol), while a whole-file
#: run attempts everything. Sharing ``(abs_path, None)`` between them answered a
#: plain request with a fan-out's PASS for a scope nobody had checked.
#:
#: The leading ``*`` is what makes this safe rather than a convention:
#: ``validate_ivy_param`` confines an isolate name to ``[a-zA-Z0-9_.]``, so no
#: real isolate can ever produce this slot -- the same injectivity argument
#: `_encode_key` makes for the empty string.
FAN_OUT_CACHE_SLOT = "*fan_out"

# ivy-pattern-exempt: out of charter (ticket 02 D12) — a `PASS`/`FAIL` *result
# line* from ivy_check's output, not an isolate declaration. This file is the
# charter's working precedent: it imports INCLUDE_RE from canonical for the
# source-parsing half above and keeps this one local, because canonical
# ISOLATE_RE matches `isolate foo` in a `.ivy` file and would happily match a
# declaration here, silently turning a declaration into a fake verdict.
ISOLATE_STATUS_RE = re.compile(
    r"^\s*isolate\s+([\w.]+)\s*:\s*(PASS|FAIL|OK)\s*$", re.MULTILINE
)


@dataclass
class CacheEntry:
    """One cached verification result keyed by (abs_path, isolate).

    ``content_sha`` is the SHA-256 of the entry file's bytes at the moment the
    verification was launched. It defaults to ``""`` -- meaning "no hash was
    recorded" -- which `cache_is_fresh` reads as a reason to fall back to
    mtime, never as a reason to call the entry fresh.

    ``closure_complete`` says whether `resolve_include_closure` could name
    every file this verification depended on. False makes the entry
    permanently unfresh; see `cache_is_fresh` for why that is the only safe
    reading. It defaults to True because that is what every construction site
    predating the field meant -- a closure walk that reported no failure.
    """

    result: dict
    file_mtime: float
    include_mtimes: dict[str, float]
    content_sha: str = ""
    closure_complete: bool = True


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


@dataclass(frozen=True)
class IncludeClosure:
    """The set of files a verification depended on, and whether it is all of them.

    ``complete`` is the field that matters. A closure walk drops an include it
    cannot resolve and stops at ``max_files``; both leave files the entry
    depends on outside ``mtimes``, where no edit to them can ever invalidate
    the entry. Carrying that fact beside the mapping is what lets `CacheEntry`
    refuse to claim freshness it cannot demonstrate.
    """

    mtimes: dict[str, float]
    complete: bool = True
    unresolved: tuple[str, ...] = ()


def resolve_include_closure(
    abs_path: str, resolver: Any, *, max_files: int = 500
) -> IncludeClosure:
    """Walk a file's transitive include closure, reporting what it could not reach.

    Walks includes breadth-first through ``resolver.resolve``, which applies
    the real search order (same directory, staging, workspace root, stdlib).
    Resolving a basename against the including file's own directory instead --
    the previous approach -- yielded paths that frequently did not exist, and a
    non-existent path has mtime 0.0 both when cached and when re-checked, so an
    edited include could never invalidate the entry.

    An include that will not resolve is still reported, not merely logged. It
    used to be dropped silently, which left an entry watching a closure with a
    hole in it while `cache_is_fresh` called that entry fresh -- a stale PASS,
    which this project treats as a construction error rather than a cache miss.

    Args:
        abs_path: Absolute path of the entry file.
        resolver: Object exposing ``resolve(include_name, from_file)`` and
            returning an absolute path or None.
        max_files: Upper bound on closure size, guarding a pathological graph.

    Returns:
        An `IncludeClosure` whose ``mtimes`` maps each reached include to its
        mtime, whose ``complete`` is False when any include failed to resolve
        or the walk hit *max_files*, and whose ``unresolved`` names the
        include directives that could not be resolved, in encounter order.
    """
    mtimes: dict[str, float] = {}
    seen: set[str] = {abs_path}
    unresolved: list[str] = []
    queue: list[str] = [abs_path]
    truncated = False
    while queue:
        if len(mtimes) >= max_files:
            truncated = True
            break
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
            if not inc_path:
                if m.group(1) not in unresolved:
                    unresolved.append(m.group(1))
                continue
            if inc_path in seen:
                continue
            seen.add(inc_path)
            mtimes[inc_path] = get_file_mtime(inc_path)
            queue.append(inc_path)
    return IncludeClosure(
        mtimes=mtimes,
        complete=not unresolved and not truncated,
        unresolved=tuple(unresolved),
    )


def content_sha_for(abs_path: str) -> str:
    """SHA-256 of a file's current bytes, or ``""`` if it cannot be read.

    This recomputes from disk through ``infra.utils.hashing.file_sha256`` --
    the same function, and therefore the same scheme, the index builder uses
    for the ``sha256`` it stores per file in ``manifest.json``. It
    deliberately does not *read back* that stored value: the manifest records
    the bytes as of the last index build, so an edit made since would leave
    the stored digest unchanged and a freshness check reading it would call a
    changed file fresh. ``index_cache.py`` makes the same choice for the same
    reason -- it recomputes with `file_sha256` and compares against the
    manifest rather than trusting it.

    Args:
        abs_path: Absolute path of the file to hash.

    Returns:
        The hex digest, or ``""`` when the file is missing or unreadable.
    """
    try:
        return file_sha256(abs_path)
    except OSError:
        return ""


def _entry_file_unchanged(entry: CacheEntry, abs_path: str) -> bool:
    """Whether the entry file itself still holds what was verified.

    Hashing is skipped entirely when the entry recorded no digest, so an
    entry written before content hashing costs no extra file read.
    """
    if entry.content_sha:
        live_sha = content_sha_for(abs_path)
        if live_sha:
            return entry.content_sha == live_sha
    return get_file_mtime(abs_path) == entry.file_mtime


def cache_is_fresh(entry: CacheEntry, abs_path: str) -> bool:
    """Check whether a cached result still describes the files on disk.

    The entry file is judged by content whenever a digest exists on both
    sides. A rebuild, a checkout, or a copy into the staging directory
    rewrites identical bytes under a new mtime, and re-running a verification
    that can take ten minutes for that is the cost this cache exists to
    avoid. Where either side has no digest the mtime comparison stands: a
    missing hash is the absence of evidence, not evidence that nothing
    changed, and mtime is what this check used before hashing existed.

    ``content_sha`` certifies the entry file and nothing else, so the include
    closure is always re-checked by mtime whatever the hash says. Letting a
    matching digest skip that would serve the previous PASS for a model whose
    includes have since been edited -- the stale verdict this project treats
    as a construction error rather than a cache miss.

    An entry whose closure walk could not name every dependency is never
    fresh, whatever its own bytes say. Freshness is a claim that nothing the
    verification depended on has changed, and an entry missing part of its
    closure has no evidence for the part it cannot see -- an include that
    would not resolve is exactly the one likely to be created or renamed next.
    The rule is enforced here rather than only on load, because a restriction
    that applied only across a restart would today be unreachable: nothing
    calls `save_cache` yet, so the in-memory cache is the only cache there is.
    Enforcing it in the freshness check covers both, now and once the
    persisted cache is wired.

    Args:
        entry: The cached entry to judge.
        abs_path: Absolute path of the file the entry was recorded for.

    Returns:
        True when the closure was fully resolved and neither the entry file
        nor any of its includes has changed.
    """
    if not entry.closure_complete:
        return False
    if not _entry_file_unchanged(entry, abs_path):
        return False
    for inc_path, cached_mtime in entry.include_mtimes.items():
        if get_file_mtime(inc_path) != cached_mtime:
            return False
    return True


def _encode_key(key: tuple[str, str | None]) -> str:
    """Flatten an ``(abs_path, isolate)`` cache key into one JSON object key.

    ``isolate=None`` -- the whole-file entry ``ivy_verify`` writes by default
    -- is encoded as an empty string. That is injective on the legal domain
    because ``validate_ivy_param`` rejects an empty isolate name, so no real
    isolate can collide with the whole-file key.

    Args:
        key: The ``(abs_path, isolate)`` pair.

    Returns:
        The two halves joined by NUL.

    Raises:
        ValueError: If *key* is not a pair.
    """
    abs_path, isolate = key
    return f"{abs_path}{_KEY_SEP}{isolate or ''}"


def _decode_key(encoded: str) -> tuple[str, str | None] | None:
    """Split a stored key back into ``(abs_path, isolate)``.

    Args:
        encoded: One key as written by `_encode_key`.

    Returns:
        The pair, with an empty isolate restored to ``None``; or ``None`` when
        the separator is absent and the key cannot be trusted.
    """
    abs_path, sep, isolate = encoded.partition(_KEY_SEP)
    if not sep:
        return None
    return abs_path, isolate or None


def append_fingerprint(
    index_dir: str,
    key: tuple[str, str | None],
    entry: CacheEntry,
    *,
    tool: str,
    status: str,
    ts: str | None = None,
) -> None:
    """Append one result fingerprint to the ledger under *index_dir*.

    The in-memory cache dies with the process, so the freshness predicate
    `cache_is_fresh` computes -- the entry file's hash plus every include's
    mtime -- was recomputed by every caller and readable by none. The ledger
    is that fingerprint made durable, so a *hook* can answer "is this result
    stale?" without importing the engine and without a tool call. It is the
    STALENESS_RULE iron law's only mechanical anchor: the verify journal
    records ``{status, isolate, reason}`` and names no file at all.

    It is a ledger, not a cache: it carries no ``result``, so it can never
    serve a verdict, only date one. That is deliberate. A persisted verdict
    invites a caller to skip a verification on the strength of a file, and
    `cache_is_fresh` is the only thing standing between that and a stale PASS.

    **Append-only, one JSON object per line.** The predecessor wrote the whole
    mapping through a temp file and `os.replace` -- atomic per write, but a
    whole-file *replace*. Two of the up-to-4 concurrent tool calls, or the LSP
    sidecar (which runs delegated tools in a second process under its own
    ``safe_tool`` and holds an ``index_dir`` for the same protocol), would each
    write back only the records they knew about and the loser's would vanish.
    An ``"a"``-mode write cannot lose a record it did not write, and a torn
    tail costs the one record being appended.

    Args:
        index_dir: Directory to append into, created if needed. Conventionally
            a protocol's ``.ivy-index/``.
        key: The ``(abs_path, isolate)`` pair this result was keyed under.
        entry: The cache entry whose fingerprint fields are recorded. Its
            ``result`` is deliberately not stored.
        tool: The tool that produced the result (``ivy_verify``, ``ivy_compile``).
        status: The result's status as the caller reads it -- ``outcome.status``
            when the contract envelope is present, else derived from
            ``success``. Recorded verbatim: a timeout's ``INCOMPLETE`` is a
            fingerprint like any other, because freshness and verdict are two
            axes and only the reader may cross them.
        ts: ISO-8601 UTC timestamp; defaults to now.

    Raises:
        OSError: If *index_dir* cannot be created or the record cannot be
            appended. Callers on the verification path suppress this -- a
            ledger that cannot be written must never cost a verification --
            but it is raised rather than hidden, so a caller that cares can
            tell "recorded" from "silently dropped".
    """
    record = {
        "key": _encode_key(key),
        "tool": tool,
        "status": status,
        "ts": ts or datetime.now(timezone.utc).isoformat(),
        "file_mtime": entry.file_mtime,
        "content_sha": entry.content_sha,
        "include_mtimes": dict(entry.include_mtimes),
        "closure_complete": entry.closure_complete,
    }
    os.makedirs(index_dir, exist_ok=True)
    path = os.path.join(index_dir, RESULT_FINGERPRINTS_FILENAME)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    # The append is already durable; a compaction failure must not undo it.
    with contextlib.suppress(OSError):
        _compact_fingerprints(index_dir)


def _compact_fingerprints(index_dir: str) -> None:
    """Rewrite the ledger to the latest record per key, once it grows past the cap.

    Every append carries the whole include closure, so a protocol verified a
    few hundred times accumulates records no reader ever consults --
    `load_fingerprints` keeps only the last per key. Compaction is the one
    operation that rewrites the file, so it is also the only one that can lose
    a concurrent append. That is accepted for the same reason
    `load_fingerprints` is best-effort: a fingerprint is reproducible by
    re-running the tool, so losing one costs time, never correctness.

    Args:
        index_dir: Directory holding the ledger.

    Raises:
        OSError: If the rewrite fails. The existing ledger is left intact.
    """
    path = os.path.join(index_dir, RESULT_FINGERPRINTS_FILENAME)
    if os.path.getsize(path) <= FINGERPRINT_LEDGER_MAX_BYTES:
        return
    payload = "".join(
        json.dumps(record, sort_keys=True) + "\n"
        for record in load_fingerprints(index_dir).values()
    )
    fd, tmp_path = tempfile.mkstemp(
        dir=index_dir,
        prefix=f".{RESULT_FINGERPRINTS_FILENAME}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        # The rename lives in the directory entry; without this a crash can
        # leave it pointing at the unlinked temp inode.
        dir_fd = os.open(index_dir, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise


def load_fingerprints(index_dir: str) -> dict[tuple[str, str | None], dict]:
    """Read the result-fingerprint ledger, keeping the latest record per key.

    Best-effort by design, and asymmetric with `append_fingerprint` for the
    same reason `load_readbacks` is: an absent or damaged ledger legitimately
    means nothing has been recorded yet, and a verification is always
    reproducible by re-running it.

    ``.ivy-index/`` carries a ``.gitignore`` of ``*``, so a ``git clean -fdx``
    removes the ledger outright. A reader must therefore treat an empty result
    as "no fingerprint recorded" and never as "the result is fresh" -- absence
    of evidence is the one thing a staleness check must not read as freshness.

    Args:
        index_dir: Directory containing the ledger.

    Returns:
        Mapping of ``(abs_path, isolate)`` to the stored record; later lines
        win. Empty when the file is absent or unreadable. Malformed lines and
        keys that lost their separator are skipped rather than guessed at.
    """
    path = os.path.join(index_dir, RESULT_FINGERPRINTS_FILENAME)
    out: dict[tuple[str, str | None], dict] = {}
    try:
        with open(path, encoding="utf-8") as handle:
            for lineno, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    logger.warning(
                        "%s:%d: skipping malformed record",
                        RESULT_FINGERPRINTS_FILENAME,
                        lineno,
                    )
                    continue
                if not isinstance(record, dict):
                    continue
                key = _decode_key(record.get("key", ""))
                if key is None:
                    logger.warning(
                        "%s:%d: skipping key with no separator: %r",
                        RESULT_FINGERPRINTS_FILENAME,
                        lineno,
                        record.get("key"),
                    )
                    continue
                out[key] = record
    except OSError:
        return {}
    return out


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
    content_sha: str = "",
    closure_complete: bool = True,
) -> None:
    """Extract per-isolate status from verification output and cache each.

    ``include_mtimes`` is the entry file's include closure, shared with the
    whole-file cache entry. Omitting it leaves per-isolate entries with an
    empty closure, which no include edit can ever invalidate.
    ``closure_complete`` travels with it for the same reason: an entry that
    inherits a closure with a hole in it must inherit the fact that it has
    one, or `cache_is_fresh` would judge the derived entries by evidence the
    entry they came from was refused.

    ``content_sha`` is likewise the whole-file entry's digest, taken before
    the run rather than recomputed here: hashing now would capture any edit
    made *during* the verification and so certify the new bytes with the old
    verdict. Omitting it leaves these entries on mtime freshness, which is
    correct but coarser -- never wrong in the unsafe direction.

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
                content_sha=content_sha,
                closure_complete=closure_complete,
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
