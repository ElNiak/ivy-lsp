"""Verification result cache: entry storage, freshness checks, eviction."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import json
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, NamedTuple

from ivy_lsp.core.ivy_run import IvyRunner
from ivy_lsp.core.patterns import INCLUDE_RE
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.utils.hashing import file_sha256
from ivy_lsp.infra.utils.protocol_store import in_its_protocol, no_link_opener
from ivy_lsp.mcp import outcome as _outcome

logger = get_logger(__name__)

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

# JSON object keys are strings, so the ``(abs_path, isolate, action, seed)``
# tuple has to be flattened to survive a save. NUL is the one character a POSIX
# path cannot contain, ``validate_ivy_param`` confines an isolate or action name
# to ``[a-zA-Z0-9_.]``, and a seed is written in decimal digits -- so no part can
# smuggle the separator in and split a key at the wrong place.
_KEY_SEP = "\x00"

#: A decimal seed as `_encode_key` writes it: ASCII digits only, so a Unicode
#: digit ``str.isdigit`` would admit can never decode to a seed.
_SEED_DIGITS_RE = re.compile(r"[0-9]+")

#: The one key ``ivy_verify``'s cache, its in-flight set and the fingerprint
#: ledger share (Engine Landing 67 R5; map #9's 33 ruling 3):
#: ``(abs_path, isolate_slot, action, seed)``. ``isolate_slot`` is the isolate
#: name, None for a whole-file run, or `FAN_OUT_CACHE_SLOT`; ``action`` is the
#: bare action name (``ext:`` stripped), None for a whole-isolate run, or
#: `ACTION_FAN_OUT_SLOT`; ``seed`` is the solver seed, 0 for none. Build one with
#: `verify_cache_key`, which normalises the defaults so equal runs get equal keys.
VerifyKey = tuple[str, str | None, str | None, int]

#: The isolate slot a fan-out's merged result is keyed under, so it can never be
#: served to a caller who asked for the whole file -- or the reverse. The two are
#: different verifications over different scopes: a fan-out runs each isolate
#: Ivy's whole-file check would check and never attempts the top-level scope
#: (it drops ``this`` from the public-action probe's list), while a whole-file
#: run attempts everything. Sharing ``(abs_path, None)`` between them answered a
#: plain request with a fan-out's PASS for a scope nobody had checked.
#:
#: The leading ``*`` is what makes this safe rather than a convention:
#: ``validate_ivy_param`` confines an isolate name to ``[a-zA-Z0-9_.]``, so no
#: real isolate can ever produce this slot -- the same injectivity argument
#: `_encode_key` makes for the empty string. A fan-out's sub-runs are cached
#: under the names Ivy gives its isolates, which that check never sees (they can
#: hold brackets, as ``vector[tls.cipher_suite].domain.iso`` does), and Ivy's
#: names hold no ``*`` either.
FAN_OUT_CACHE_SLOT = "*fan_out"

#: The **action** slot a per-action fan-out's merged result is keyed under:
#: ``(abs_path, isolate, ACTION_FAN_OUT_SLOT, seed)``. Reserved by Engine Landing
#: 22's Slice B1 and written by its Slice B2: ``fan_out=True`` with ``isolate=``
#: runs every public action of that isolate (map #9's 33 ruling 5), and its
#: fold is stored here, never under the whole-isolate key ``(abs_path, isolate,
#: None, seed)``. Its sub-runs are ordinary single-action entries,
#: ``(abs_path, isolate, action, seed)``. Safe by the
#: argument `FAN_OUT_CACHE_SLOT` makes: an action name passes
#: ``validate_ivy_param`` after ``ext:`` is stripped, and that admits no ``*``.
ACTION_FAN_OUT_SLOT = "*action_fan_out"

# ivy-pattern-exempt: out of charter (ticket 02 D12) — a `PASS`/`FAIL` *result
# line* from ivy_check's output, not an isolate declaration. This file is the
# charter's working precedent: it imports INCLUDE_RE from canonical for the
# source-parsing half above and keeps this one local, because a declaration
# pattern for `isolate foo` in a `.ivy` file would happily match a declaration
# here, silently turning a declaration into a fake verdict.
ISOLATE_STATUS_RE = re.compile(
    r"^\s*isolate\s+([\w.]+)\s*:\s*(PASS|FAIL|OK)\s*$", re.MULTILINE
)


@dataclass
class CacheEntry:
    """One cached result with the closure fingerprint that dates it.

    ``ivy_verify``'s cache keys these by `VerifyKey`; the public-action probe
    cache keys them by the file's absolute path, with the probe's result as
    ``result`` (see `cached_probe`).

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


def verify_cache_key(
    abs_path: str,
    isolate_slot: str | None,
    action: str | None = None,
    seed: int | None = None,
) -> VerifyKey:
    """Build the `VerifyKey` one ``ivy_verify`` run is cached, claimed and dated under.

    The one constructor, so a cache write, an in-flight claim and a ledger
    record can never spell the same run two ways: an empty or missing isolate
    or action is None, and a missing seed is 0 (Ivy's default, so ``seed=0`` and
    no seed are the same run, map #9's 33 ruling 1).

    Args:
        abs_path: Absolute path of the verified file.
        isolate_slot: The isolate, None for a whole-file run, or
            `FAN_OUT_CACHE_SLOT`.
        action: The bare action name, None for a whole-isolate run, or
            `ACTION_FAN_OUT_SLOT`.
        seed: The solver seed; None means 0.

    Returns:
        ``(abs_path, isolate_slot or None, action or None, seed or 0)``.
    """
    return (abs_path, isolate_slot or None, action or None, seed or 0)


def _encode_key(key: VerifyKey) -> str:
    r"""Flatten a `VerifyKey` into the one JSON object key the ledger stores.

    **The on-disk encoding** (the plugin's ``freshness.py`` decodes it, Engine
    Landing 67 R6): the four parts joined by NUL (``"\x00"``), in key order:

        ``<abs_path> NUL <isolate> NUL <action> NUL <seed>``

    - ``isolate`` is the isolate name, ``*fan_out`` (`FAN_OUT_CACHE_SLOT`), or
      the empty string for a whole-file run (None);
    - ``action`` is the bare action name, ``*action_fan_out``
      (`ACTION_FAN_OUT_SLOT`), or the empty string for a whole-isolate run;
    - ``seed`` is the seed in ASCII decimal digits, ``0`` for none.

    So a whole-file run is ``/p/f.ivy\x00\x00\x000`` and action ``hit`` of
    isolate ``c`` with seed 5 is ``/p/f.ivy\x00c\x00hit\x005``. A record written
    before the widening has two parts, ``<abs_path> NUL <isolate>``, and reads
    as that isolate with no action and seed 0 (see `_decode_key`).

    Injective on the legal domain: a POSIX path holds no NUL, ``validate_ivy_param``
    rejects an empty name and admits no ``*`` or NUL, and a seed is digits.

    Args:
        key: The four-part key, as `verify_cache_key` builds it.

    Returns:
        The four parts joined by NUL.

    Raises:
        ValueError: If *key* does not have four parts or its seed is not a
            non-negative int (a bool is not one). A caller on the verification
            path suppresses this, as it does an ``OSError``.
    """
    if not isinstance(key, tuple) or len(key) != 4:
        raise ValueError(f"a ledger key has four parts, got {key!r}")
    abs_path, isolate, action, seed = key
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"a ledger key's seed is a non-negative int, got {seed!r}")
    return _KEY_SEP.join((abs_path, isolate or "", action or "", str(seed)))


def _decode_key(encoded: object) -> VerifyKey | None:
    """Split a stored key back into a `VerifyKey`.

    Reads both shapes `_encode_key` documents: four parts, and a two-part
    record from before the widening, which is that isolate with no action and
    seed 0 (Engine Landing 67 R6: old records stay readable).

    Args:
        encoded: One record's ``key`` as read from the ledger: a string written
            by `_encode_key`, now or before, or whatever a damaged record holds.

    Returns:
        The key, with an empty isolate or action restored to ``None``; or
        ``None`` when the key is not a string (a ``null`` or a number,
        controller Ruling 30), has any other number of parts, or has a seed
        that is not decimal digits, so it cannot be trusted.
    """
    if not isinstance(encoded, str):
        return None
    parts = encoded.split(_KEY_SEP)
    if len(parts) == 2:
        return parts[0], parts[1] or None, None, 0
    if len(parts) != 4 or not _SEED_DIGITS_RE.fullmatch(parts[3]):
        return None
    return parts[0], parts[1] or None, parts[2] or None, int(parts[3])


def append_fingerprint(
    index_dir: str,
    key: VerifyKey,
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
        key: The `VerifyKey` this result was keyed under, written as
            `_encode_key` documents.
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
        ValueError: If *key* is not a `VerifyKey` (see `_encode_key`). Raised
            before anything is written, and suppressed on the same path.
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
    os.makedirs(in_its_protocol(index_dir), exist_ok=True)
    path = os.path.join(index_dir, RESULT_FINGERPRINTS_FILENAME)
    # An append goes through a link, and one can have come with the workspace.
    with open(path, "a", encoding="utf-8", opener=no_link_opener) as handle:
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


def load_fingerprints(index_dir: str) -> dict[VerifyKey, dict]:
    """Read the result-fingerprint ledger, keeping the latest record per key.

    Best-effort by design, and asymmetric with `append_fingerprint` for the
    same reason `read_stored_readbacks` is: an absent or damaged ledger legitimately
    means nothing has been recorded yet, and a verification is always
    reproducible by re-running it.

    ``.ivy-index/`` carries a ``.gitignore`` of ``*``, so a ``git clean -fdx``
    removes the ledger outright. A reader must therefore treat an empty result
    as "no fingerprint recorded" and never as "the result is fresh" -- absence
    of evidence is the one thing a staleness check must not read as freshness.

    Args:
        index_dir: Directory containing the ledger.

    Returns:
        Mapping of `VerifyKey` to the stored record; later lines win, so a
        record from before the widening is superseded by a new one for the
        same run (its two-part key reads as no action, seed 0). Empty when the
        file is absent or unreadable. Malformed lines, and keys of any other
        shape (see `_decode_key`), are skipped rather than guessed at.
    """
    path = os.path.join(index_dir, RESULT_FINGERPRINTS_FILENAME)
    out: dict[VerifyKey, dict] = {}
    try:
        with open(in_its_protocol(path), encoding="utf-8") as handle:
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
                        "%s:%d: skipping key that is neither two nor four "
                        "NUL-separated parts with a decimal seed: %r",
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
    seed: int = 0,
) -> None:
    """Extract per-isolate status from verification output and cache each.

    Each entry is keyed ``(abs_path, isolate, None, seed)``: a whole-isolate
    verdict under the run's own seed, so it answers a later ``isolate=`` call
    with the same seed and never an action-scoped one or another seed's
    (map #9's 33 ruling 3; controller Ruling 16). ``seed`` is the run's seed,
    0 for none.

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
    failing isolate reached ``default_outcome`` as ERROR / internal_error,
    which says to restart a server when the model is wrong.
    """
    for m in ISOLATE_STATUS_RE.finditer(raw_output):
        iso_name = m.group(1)
        status = m.group(2)
        iso_key = verify_cache_key(abs_path, iso_name, None, seed)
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
    """Summarise the verification cache for ``ivy_diagnostics(mode="dashboard")``.

    A file is classified by its whole-scope entries alone: every key whose
    action part is None, which is a whole-file run, a whole-isolate run, or an
    isolate fan-out's merge (`FAN_OUT_CACHE_SLOT`). A per-action entry, and the
    per-action fan-out's fold (`ACTION_FAN_OUT_SLOT`), is skipped, because one
    action's PASS is not the file's (controller Ruling 29; map #9's 33 ruling 2:
    a consumer that folds outcomes treats ``mode: action`` as never a
    whole-isolate word). So a file the cache holds only per-action entries for
    is listed as neither verified nor failed, and the dashboard counts it as
    pending. Among a file's whole-scope entries the first one met decides.

    Args:
        cache: ``ivy_verify``'s cache, keyed by `VerifyKey`.
        max_size: The cache's bound, reported as ``cache_max``.

    Returns:
        ``verified_files`` and ``failed_files`` (absolute paths, in cache
        order), ``cache_size`` (every entry, per-action ones included) and
        ``cache_max``.
    """
    verified: list[str] = []
    failed: list[str] = []
    seen: set[str] = set()
    for key, entry in cache.items():
        if isinstance(key, tuple):
            if len(key) == 4 and key[2] is not None:
                continue
            path = key[0]
        else:
            path = str(key)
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


# ---------------------------------------------------------------------------
# The public-action probe's cache (Engine Landing 22, controller Ruling 1)
#
# The probe's runner is core's (`ivy_lsp.core.ivy_run.IvyRunner.probe`);
# its cache is this layer's, because freshness is the closure fingerprint above
# and core must not import mcp. Two helpers, and only two, touch it:
# `cached_probe` (no subprocess, ever) and `probe_and_cache` (runs the probe).
# ---------------------------------------------------------------------------


def create_probe_cache() -> dict[str, CacheEntry]:
    """Create an empty public-action probe cache.

    It maps a file's absolute path to a `CacheEntry` whose ``result`` is one
    ``ok`` result of `IvyRunner.probe`, dated by the same closure
    fingerprint ``ivy_verify``'s own cache records, so `cache_is_fresh` judges
    the two alike. ``register_verification_tools`` makes one, beside
    ``_verify_cache``. Read it with `cached_probe` and fill it with
    `probe_and_cache`, never directly.

    Returns:
        An empty dict.
    """
    return {}


class ProbeLookup(NamedTuple):
    """What `cached_probe` found for one file.

    Attributes:
        result: A copy of the cached probe result (an ``ok`` result of
            `IvyRunner.probe`), or None when nothing is cached.
        fresh: True when ``result`` still describes the files on disk. A
            stale ``result`` is handed back for its action names alone, the
            ``known_actions`` an ERROR ``unknown_action`` detail names
            (Engine Landing 67 R2), and never to refuse or admit anything.
    """

    result: dict[str, Any] | None
    fresh: bool


def cached_probe(cache: dict[str, CacheEntry], abs_path: str) -> ProbeLookup:
    """Return the cached public-action probe of *abs_path*, running nothing.

    This is the only lookup a single ``ivy_verify(action=)`` makes (Engine
    Landing 67 R2: "a cached probe result only"). A stale entry is kept, not
    evicted, so a later lookup can still name its actions; the next
    `probe_and_cache` of the file replaces it.

    Args:
        cache: The probe cache, from `create_probe_cache`.
        abs_path: Absolute path of the file.

    Returns:
        ``ProbeLookup(result, True)`` for a fresh entry, ``ProbeLookup(result,
        False)`` for a stale one, and ``ProbeLookup(None, False)`` when nothing
        is cached. ``result`` is a deep copy, so no caller can change the
        cache through it.
    """
    entry = cache.get(abs_path)
    if entry is None:
        return ProbeLookup(None, False)
    return ProbeLookup(copy.deepcopy(entry.result), cache_is_fresh(entry, abs_path))


async def probe_and_cache(
    cache: dict[str, CacheEntry],
    abs_path: str,
    *,
    runner: IvyRunner,
    closure: IncludeClosure,
    content_sha: str,
    timeout: float,
) -> dict[str, Any]:
    """Run the public-action probe of *abs_path*, and cache its result if ``ok``.

    Runs ``runner.probe(abs_path, timeout=)``. Only an ``ok`` result is
    stored: a ``timeout``, ``load_failed`` or ``unparseable`` probe is returned
    and never cached, and leaves any entry already cached for the file as it
    was. So is one in which Ivy died while it built an isolate, as no crash of a
    check is kept either. The stored entry replaces the file's previous one,
    moves to the young end of the cache, and is bounded like ``_verify_cache``
    (`evict_oldest`).

    Args:
        cache: The probe cache, from `create_probe_cache`.
        abs_path: Absolute path of the file to probe.
        runner: The runner the tool's checks go through, so the probe opens
            the file as a check does.
        closure: The file's include closure, sampled **before** the probe
            runs, for the reason ``ivy_verify`` samples its own then: an
            include edited mid-probe must read as a change, not be recorded as
            the state the probe saw.
        content_sha: The file's digest (`content_sha_for`), sampled before the
            probe for the same reason.
        timeout: Seconds the probe may take, out of the caller's own budget
            (Engine Landing 67 R3).

    Returns:
        The probe's result exactly as the runner returned it,
        whatever its status.
    """
    result = await runner.probe(abs_path, timeout=timeout)
    isolates = result.get("isolates") or {}
    crashed = any(entry.get("crashed") for entry in isolates.values())
    if result.get("status") != "ok" or crashed:
        logger.debug(
            "[probe-cache] %s not cached: the probe ended %s",
            abs_path,
            "in a crash" if crashed else result.get("status"),
        )
        return result
    cache.pop(abs_path, None)
    cache[abs_path] = CacheEntry(
        result=copy.deepcopy(result),
        file_mtime=get_file_mtime(abs_path),
        include_mtimes=dict(closure.mtimes),
        content_sha=content_sha,
        closure_complete=closure.complete,
    )
    evict_oldest(cache)
    return result
