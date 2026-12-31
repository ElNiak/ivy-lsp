"""Shared vocabulary and helpers for honest summary records.

Every summary ivy-lsp reports is one structured record
``{attempted, succeeded, failed, by_cause, duration_s, cancelled}`` and its
human line is rendered from that record.  ``by_cause`` keys come from a closed
vocabulary; this module holds the degradation one and the helpers that render
a digest and pick a level for any closed vocabulary.
"""

from __future__ import annotations

import builtins
import logging
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, Sequence

from ivy_lsp.infra.observability import LogCategory, log_phase

# Why a file is reported as degraded.  Closed set: never widened.
DEGRADATION_CAUSES: tuple[str, ...] = (
    "unresolved_include",
    "parse_error",
    "lock_timeout",
    "unreadable",
    "not_attempted",
)


def format_by_cause(by_cause: Mapping[str, int], vocabulary: Iterable[str]) -> str:
    """Render a ``by_cause`` mapping as the digest used inside summary lines.

    Args:
        by_cause: Failure counts keyed by cause.
        vocabulary: The closed cause vocabulary, in rendering order.

    Returns:
        ``"queue_timeout 150, compile_error 50"``-style text in vocabulary
        order, with zero counts omitted (empty string when nothing failed).

    Raises:
        ValueError: If ``by_cause`` holds a cause outside ``vocabulary``.
    """
    vocabulary = tuple(vocabulary)
    unknown = sorted(set(by_cause) - set(vocabulary))
    if unknown:
        raise ValueError(
            f"cause(s) {', '.join(unknown)} not in vocabulary {vocabulary}"
        )
    return ", ".join(
        f"{cause} {by_cause[cause]}" for cause in vocabulary if by_cause.get(cause)
    )


def summary_level(failed: int) -> int:
    """Return the log level for a summary: INFO when clean, else WARNING."""
    return logging.INFO if failed == 0 else logging.WARNING


# -- per-file degradation records ---------------------------------------------

# Longest ``FileRecord.detail`` a classifier writes.
_DETAIL_CAP = 300

# The most files a builder summary names one by one, and the most unresolved
# include names it keeps.
_NAMED_FILES_MAX = 10
_UNRESOLVED_TOP = 10

# Pulls the module name out of the parser's "module <name>.ivy not found"
# error so a build can report which includes went unresolved, rather than
# only how many files degraded.
#
# ivy-pattern-exempt: out of charter (ticket 02 D12) — this matches the parser's
# *error string*, not a declaration. The word `module` here is the tool's prose,
# and the pattern would never match a real `module foo(...)` declaration line.
_MISSING_MODULE_RE = re.compile(r"module ([A-Za-z0-9_.-]+)\.ivy not found")


@dataclass(frozen=True)
class FileRecord:
    """What one build did with one file.

    Args:
        file: The file, as the builder names it (relative to its root).
        tier: The extraction tier the file was built at; ``0`` when no tier
            produced anything.
        cause: ``None`` for a file built at its full tier, otherwise one of
            :data:`DEGRADATION_CAUSES`.
        detail: Free text that says more about the cause.

    Raises:
        ValueError: If ``cause`` is outside :data:`DEGRADATION_CAUSES`.
    """

    file: str
    tier: int
    cause: Optional[str]
    detail: str

    def __post_init__(self) -> None:
        """Keep the cause inside the closed vocabulary."""
        if self.cause is not None and self.cause not in DEGRADATION_CAUSES:
            raise ValueError(
                f"cause {self.cause!r} not in vocabulary {DEGRADATION_CAUSES}"
            )


def _first_line(text: str) -> str:
    """Return the first non-blank line of ``text`` (empty when there is none)."""
    for line in text.splitlines():
        if line.strip():
            return line.strip()
    return ""


def _exception_class(error_type: str) -> type:
    """Map a recorded exception type name back to a builtin class.

    Anything that is not a builtin exception comes back as ``Exception``.
    """
    cls = getattr(builtins, error_type, None)
    if isinstance(cls, type) and issubclass(cls, BaseException):
        return cls
    return Exception


def classify_degradation(
    file: str,
    tier: int,
    *,
    exc: Optional[BaseException] = None,
    error_type: str = "",
    errors: Sequence[Any] = (),
    holder: Optional[str] = None,
    held_s: Optional[float] = None,
) -> FileRecord:
    """Classify why a file did not reach its full tier.

    Give either the exception the builder caught (``exc``), or the failure as
    a parser recorded it: an exception type name (``error_type``, empty for a
    parse that returned failure) and its messages (``errors``).

    Args:
        file: The file, as the builder names it.
        tier: The tier the file ended at (``0`` when none did).
        exc: The exception raised while reading or parsing the file.
        error_type: Name of the recorded exception type, when ``exc`` is
            not at hand.
        errors: The recorded error messages, when ``exc`` is not at hand.
        holder: The parser-lock holder a recorded timeout named, when
            ``exc`` is not at hand.
        held_s: How long that holder had held the lock.

    Returns:
        A degraded :class:`FileRecord`.  An ``OSError`` is ``unreadable``, a
        ``TimeoutError`` (the parser lock) is ``lock_timeout`` (detail
        ``holder=<name> held=<seconds>s`` when the exception names its
        holder, else the exception text), messages
        naming ``module X.ivy not found`` are ``unresolved_include`` (detail:
        the missing names), and anything else is ``parse_error``.
    """
    if exc is not None:
        error_type = type(exc).__name__
        cls: type = type(exc)
        texts = [str(exc)]
    else:
        cls = _exception_class(error_type)
        texts = [str(e) for e in errors]
    joined = "\n".join(texts)

    # TimeoutError is an OSError, so it is checked first.
    if issubclass(cls, TimeoutError):
        if exc is not None:
            holder = getattr(exc, "holder", None)
            held_s = getattr(exc, "held_s", None)
        if holder is not None and held_s is not None:
            detail = f"holder={holder} held={float(held_s):.1f}s"
            return FileRecord(file, tier, "lock_timeout", detail[:_DETAIL_CAP])
        return FileRecord(file, tier, "lock_timeout", joined[:_DETAIL_CAP])
    if issubclass(cls, OSError):
        return FileRecord(file, tier, "unreadable", joined[:_DETAIL_CAP])

    names = list(dict.fromkeys(_MISSING_MODULE_RE.findall(joined)))
    if names:
        return FileRecord(
            file, tier, "unresolved_include", ", ".join(names)[:_DETAIL_CAP]
        )

    first = _first_line(texts[0]) if texts else ""
    if error_type:
        detail = f"{error_type}: {first}" if first else error_type
    else:
        detail = first or "parse failed without an error message"
    return FileRecord(file, tier, "parse_error", detail[:_DETAIL_CAP])


def _unresolved_names(records: Sequence[FileRecord]) -> Counter:
    """Count how many degraded files name each unresolved include."""
    names: Counter = Counter()
    for rec in records:
        if rec.cause == "unresolved_include":
            names.update(n for n in rec.detail.split(", ") if n)
    return names


def build_summary_data(
    builder: str,
    records: Sequence[FileRecord],
    duration_s: float,
    cancelled: bool = False,
    extra: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Assemble the data of one builder summary record.

    Args:
        builder: The builder's name, as the human line opens with it.
        records: One record per file the build touched.
        duration_s: How long the build took.
        cancelled: Whether the build was cut short.
        extra: Further keys the builder's line needs, merged in last.

    Returns:
        ``{attempted, succeeded, failed, by_cause, duration_s, cancelled}``
        plus the builder name, the degraded file names (when ten or fewer)
        and the top unresolved include names.  ``succeeded`` counts the
        files built at their full tier, and ``failed`` the degraded ones,
        so ``failed == sum(by_cause.values())``.
    """
    degraded = [r for r in records if r.cause is not None]
    counts = Counter(r.cause for r in degraded)
    unresolved = _unresolved_names(records)
    data: dict[str, Any] = {
        "builder": builder,
        "attempted": len(records),
        "succeeded": len(records) - len(degraded),
        "failed": len(degraded),
        "by_cause": {c: counts[c] for c in DEGRADATION_CAUSES if counts[c]},
        "duration_s": round(duration_s, 1),
        "cancelled": cancelled,
        "degraded_files": (
            [r.file for r in degraded] if len(degraded) <= _NAMED_FILES_MAX else []
        ),
        "unresolved_distinct": len(unresolved),
        "unresolved_top": [
            [name, n] for name, n in unresolved.most_common(_UNRESOLVED_TOP)
        ],
    }
    data.update(extra or {})
    return data


def render_build_summary(data: Mapping[str, Any]) -> str:
    """Render the human line of a builder summary from its ``data``."""
    line = (
        f"{data['builder']}: {data['succeeded']} of {data['attempted']} files "
        f"built at full tier"
    )
    if data["failed"]:
        digest = format_by_cause(data["by_cause"], DEGRADATION_CAUSES)
        line += f", {data['failed']} degraded ({digest})"
    line += f" in {data['duration_s']} s"
    if data["cancelled"]:
        line += " (cancelled)"
    tiers = data.get("tiers")
    if tiers:
        line += "; tiers " + ", ".join(f"{t}: {n}" for t, n in tiers.items())
    if "symbols" in data:
        line += f", {data['symbols']} symbols"
    if data["degraded_files"]:
        line += "; degraded: " + ", ".join(data["degraded_files"])
    if data["unresolved_top"]:
        top = ", ".join(f"{name} ({n})" for name, n in data["unresolved_top"])
        line += f"; {data['unresolved_distinct']} distinct unresolved include(s): {top}"
    return line


def emit_build_summary(
    logger: logging.Logger,
    *,
    phase: str,
    builder: str,
    records: Sequence[FileRecord],
    duration_s: float,
    cancelled: bool = False,
    extra: Optional[Mapping[str, Any]] = None,
) -> None:
    """Log one DEBUG line per degraded file, then the build's one summary.

    The summary is one structured ``log_phase`` record, INFO when nothing
    degraded and WARNING otherwise, with its message rendered from its data.

    Args:
        logger: The builder's logger.
        phase: The ``log_phase`` phase name.
        builder: The builder's name, as the human line opens with it.
        records: One record per file the build touched.
        duration_s: How long the build took.
        cancelled: Whether the build was cut short.
        extra: Further keys the builder's line needs.
    """
    for rec in records:
        if rec.cause is not None:
            logger.debug(
                "%s: %s degraded to tier %d: %s (%s)",
                builder,
                rec.file,
                rec.tier,
                rec.cause,
                rec.detail,
            )
    data = build_summary_data(builder, records, duration_s, cancelled, extra)
    log_phase(
        logger,
        category=LogCategory.MILESTONE,
        phase=phase,
        message=render_build_summary(data),
        data=data,
        level=summary_level(data["failed"]),
    )
