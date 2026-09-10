"""Blind read-back records: what an Ivy predicate literally asserts.

A read-back is a *rendering*, never a verdict. It is produced by an auditor
that has not seen the RFC requirement the predicate is tagged with, so that
the human comparing the two is not reading a rationalisation.

Records are keyed by the content of the witness rather than by file and line,
so a read-back survives reindexing and unrelated edits, and is invalidated
exactly when the predicate it describes changes.

Reading and writing are deliberately asymmetric, and that asymmetry is not a
bug to "harmonize": an absent or corrupt ``readbacks.json`` legitimately
means no read-back has been recorded yet, so `load_readbacks` is
best-effort and never raises. A `ReadbackRecord.rendering` is an
LLM-generated audit artifact, not derived data, so `save_readbacks` must
never silently drop one — it raises on failure instead.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Set

logger = logging.getLogger(__name__)

READBACK_FILENAME = "readbacks.json"

_WS = re.compile(r"\s+")


def witness_hash(formula_text: str, kind: str) -> str:
    """A stable key for one asserted predicate.

    Whitespace is collapsed and a trailing semicolon dropped so that
    reformatting does not invalidate a read-back, while any change to the
    predicate's tokens does.

    Args:
        formula_text: The predicate alone, without the keyword.
        kind: The statement keyword, e.g. ``"require"``.

    Returns:
        A hex digest identifying this (kind, predicate) pair.
    """
    normalized = _WS.sub(" ", formula_text.strip().rstrip(";").strip())
    return hashlib.sha256(f"{kind}:{normalized}".encode("utf-8")).hexdigest()


@dataclass
class ReadbackRecord:
    """One auditor rendering of what a predicate literally asserts."""

    witness_hash: str
    rendering: str
    model: str
    created_at: str
    req_ids: List[str] = field(default_factory=list)


def load_readbacks(index_dir: str) -> Dict[str, ReadbackRecord]:
    """Read stored read-backs, or an empty mapping when there are none.

    Args:
        index_dir: Directory containing ``readbacks.json``.

    Returns:
        A mapping from witness hash to its `ReadbackRecord`. Empty when the
        file is absent, unreadable, or not valid JSON. Every returned record
        has a list ``req_ids``, so consumers may iterate it without guarding.
    """
    path = os.path.join(index_dir, READBACK_FILENAME)
    try:
        with open(path, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        logger.warning("readbacks.json: expected an object, got %s", type(raw).__name__)
        return {}
    out: Dict[str, ReadbackRecord] = {}
    for key, value in raw.items():
        try:
            record = ReadbackRecord(**value)
        except TypeError:
            logger.warning("readbacks.json: skipping malformed entry %s", key)
            continue
        # ``"req_ids": null`` survives construction: a ``default_factory``
        # does not fire for a key that is present and null, and the
        # ``TypeError`` guard above only catches a bad *signature*. It then
        # breaks every consumer that iterates it. Normalising here -- the one
        # boundary where untrusted JSON enters -- is what stops that reaching
        # `ivy_coverage`, where the exception would surface through
        # ``@safe_tool`` as an error response and cost the caller its whole
        # tag-coverage result. The check is by type rather than against None
        # so a string or a number lands here too, instead of being unioned
        # character by character.
        if not isinstance(record.req_ids, list):
            logger.warning(
                "readbacks.json: entry %s has req_ids of type %s, not a list; "
                "reading it as no requirement ids",
                key,
                type(record.req_ids).__name__,
            )
            record.req_ids = []
        out[key] = record
    return out


def judged_req_ids(records: Dict[str, ReadbackRecord]) -> Set[str]:
    """Requirement ids that carry at least one stored rendering.

    "Judged" is reported on two surfaces -- ``ivy_readback(report)`` over the
    manifests and ``ivy_coverage(stats)`` over the tag-covered ids. They
    differ in denominator on purpose, but a reviewer reads the two figures
    side by side, so the *predicate* behind them is derived here once rather
    than spelled out at each call site where the two could drift apart.

    A record with no ``req_ids`` contributes nothing: it pairs with no
    requirement, so it can judge none. `report_readbacks` surfaces such a
    record under ``unpaired`` instead of losing it.

    Args:
        records: Mapping from witness hash to its `ReadbackRecord`, as
            returned by `load_readbacks` -- which normalises ``req_ids`` to a
            list, so this iterates it unguarded. A record built by hand with
            ``req_ids=None`` violates the declared type and will raise here.

    Returns:
        The union of every record's ``req_ids``.
    """
    return {req_id for record in records.values() for req_id in record.req_ids}


def save_readbacks(index_dir: str, records: Dict[str, ReadbackRecord]) -> None:
    """Write read-backs to *index_dir*, creating it if needed.

    Unlike `load_readbacks`, this never swallows a failure: a
    `ReadbackRecord.rendering` is an LLM-generated audit artifact, so a
    caller must be able to tell "recorded" from "silently dropped" rather
    than lose one to an unreported disk error.

    The write goes to a temp file in *index_dir* and is then `os.replace`-d
    into place, so a reader never observes a half-written file. A plain
    ``open(path, "w")`` truncates first, and `load_readbacks` answers a
    truncated file with ``{}`` -- so a crash mid-write, or two of the up-to-4
    concurrent tool calls (or the sidecar, a second process) racing, would
    silently discard every rendering recorded so far. That is the same loss
    this function's raise-on-failure contract exists to prevent, arriving by
    a different route.

    Args:
        index_dir: Directory to write ``readbacks.json`` into.
        records: Mapping from witness hash to its `ReadbackRecord`.

    Raises:
        OSError: If *index_dir* cannot be created, or ``readbacks.json``
            cannot be written. The existing file is left intact in that case.
    """
    os.makedirs(index_dir, exist_ok=True)
    path = os.path.join(index_dir, READBACK_FILENAME)
    # Serialize before opening anything: a serialization failure must not
    # cost the caller the file that is already on disk.
    payload = json.dumps({k: asdict(v) for k, v in records.items()}, indent=2)
    fd, tmp_path = tempfile.mkstemp(
        dir=index_dir, prefix=f".{READBACK_FILENAME}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise
