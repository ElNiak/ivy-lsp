"""The record schemas: determinations, tickets and efforts.

Mirror of ``hooks/scripts/lib/workflow_state/record_schema.py`` in the
panther-ivy-plugin repo. Hooks never import the engine, and both write records,
so each side keeps its own copy; the plugin's
``tests/test_record_schema_parity.py`` holds every constant below equal across
the two. Change both in the same change.

Each record is one YAML file in its home's state directory,
``<state>/<directory>/<id>.yaml``, its id a kind prefix plus 12 random
lower-case hex characters, so two checkouts never mint the same id. Every write
of a record holds the home's record lock (``RECORD_LOCK_NAME``, taken through
``record_lock``), always before the journal's lock.

``RECORD_SCHEMA`` names each shape's fields: ``required`` keys are always
present, though a value may be ``null`` or an empty list where the record allows
it (a session id the stamping hook has not filled yet, a subject that names
nothing, no citation); ``optional`` keys may be absent. ``RECORD_VALUE_ENUMS``
holds the closed vocabularies, keyed ``<shape>.<field>``. A value the design
quotes keeps its spelling (``out of scope``); one it names only in prose is
snake_case.

Nothing derived is stored: a record's standing, a determination's contribution
and whether its decider took the recommendation, a citation's basis, whether a
ticket is unblocked, and an effort's index, frontier, out-of-scope list and
decisions so far are read from the stored fields every time.
"""

from __future__ import annotations

import re
import secrets

#: kind -> (id prefix, directory under the home's state directory).
RECORD_KINDS: dict[str, tuple[str, str]] = {
    "determination": ("d-", "determinations"),
    "ticket": ("t-", "tickets"),
    "effort": ("e-", "efforts"),
}

#: A record id: a kind prefix and 12 random lower-case hex characters.
RECORD_ID_RE = re.compile(r"^[dte]-[0-9a-f]{12}$")

#: The home's record lock: a sidecar in the state directory, one fixed name.
RECORD_LOCK_NAME = "records.lock"

#: The preserved-output store: ``<state>/preserved/<sub-kind>/<sha256 hex>``,
#: never rotated, each file written once and named by its content's digest.
PRESERVED_DIR = "preserved"

#: The closed sub-kinds of a preserved output, one directory each.
PRESERVED_SUB_KINDS: tuple[str, ...] = (
    "prompt",
    "ai_output",
    "agent_reply",
    "tool_output",
    "dossier",
)

RECORD_SCHEMA: dict[str, dict[str, tuple[str, ...]]] = {
    "determination": {
        "required": (
            "id",
            "timestamp",
            "session_id",
            "workflow",
            "phase",
            "subject",
            "question",
            "alternatives",
            "answer",
            "rationale",
            "decider",
            "ai_stamp",
            "source_stamp",
            "citations",
            "history",
        ),
        "optional": ("question_record_id", "own_answer", "open_discrepancy"),
    },
    "alternative": {
        "required": ("text",),
        "optional": ("argument", "recommended"),
    },
    "subject": {
        "required": ("kind", "value"),
        "optional": ("file",),
    },
    "ai_stamp": {
        "required": (
            "models",
            "claude_code_version",
            "plugin_version",
            "plugin_commit",
        ),
        "optional": ("plugin_dirty", "plugin_not_a_checkout"),
    },
    "source_stamp": {
        "required": ("commit", "path", "dirty"),
        "optional": (),
    },
    "citation": {
        "required": ("kind", "pointer", "attached_at", "attached_by", "at_settling"),
        "optional": ("note", "payload_copy", "unresolved"),
    },
    "certification_check": {
        "required": ("check", "result"),
        "optional": (
            "runner",
            "access",
            "method",
            "pointer",
            "missing",
            "anomaly",
            "diagnosis",
            "names",
        ),
    },
    "history_entry": {
        "required": ("kind", "at", "by", "reason"),
        "optional": (
            "displaced",
            "displaced_source_stamp",
            "superseded_by",
            "citations",
        ),
    },
    "ticket": {
        "required": (
            "id",
            "kind",
            "text",
            "opened_at",
            "opened_by",
            "blockers",
            "notes",
            "history",
        ),
        "optional": (
            "effort",
            "opener",
            "subject",
            "opened_citations",
            "claim",
            "close",
            "deferral",
        ),
    },
    "blocker": {
        "required": ("home", "id"),
        "optional": (),
    },
    "claim": {
        "required": ("session_id", "at"),
        "optional": (),
    },
    "close": {
        "required": ("by", "at", "word"),
        "optional": ("detail", "citations"),
    },
    "deferral": {
        "required": ("on", "citations"),
        "optional": (),
    },
    "note": {
        "required": ("by", "at", "text"),
        "optional": (),
    },
    "effort": {
        "required": (
            "id",
            "goal",
            "fog",
            "notes",
            "opened_at",
            "opened_by",
            "opened_citations",
            "history",
        ),
        "optional": ("closed_at", "closed_by", "closed_citations"),
    },
}

RECORD_VALUE_ENUMS: dict[str, tuple[str, ...]] = {
    "determination.decider": ("user", "gate", "model", "tool"),
    "subject.kind": ("requirement_tag", "file_symbol", "plugin_topic"),
    "citation.kind": (
        "journal_row",
        "question_record",
        "determination",
        "file",
        "preserved_output",
        "certification_check",
    ),
    "certification_check.check": ("b1", "b2", "b3", "b4", "b5"),
    "certification_check.runner": ("user", "gate", "model", "tool"),
    "certification_check.access": ("full", "partial"),
    "history_entry.kind": (
        "supersession",
        "withdrawal",
        "correction",
        "text",
        "blockers",
        "reopen",
        "release",
        "goal",
        "fog",
        "notes",
    ),
    "ticket.kind": ("question", "research", "work"),
    "close.word": ("done", "out of scope", "abandoned"),
}


#: Who may run each certification check. A check claimed by any other runner is
#: written as :data:`FORBIDDEN_RUNNER`, its claimed result dropped.
CERTIFICATION_RUNNERS: dict[str, tuple[str, ...]] = {
    "b1": ("tool",),
    "b2": ("user", "gate", "model", "tool"),
    "b3": ("user", "gate", "model", "tool"),
    "b4": ("user",),
    "b5": ("tool",),
}

#: The reading of a check that carries no outcome: the start of every
#: "not verified" result, its reason after the colon.
NOT_VERIFIED = "not verified: "

#: The reading of a check with no outcome at the settling moment.
NOT_RUN_AT_SETTLING = NOT_VERIFIED + "not run at settling"

#: The reading of a check claimed by a runner its check does not allow.
FORBIDDEN_RUNNER = NOT_VERIFIED + "{runner} may not run {check}"


def new_record_id(kind: str) -> str:
    """Mint a fresh id for a record of ``kind``.

    Args:
        kind: ``determination``, ``ticket`` or ``effort``.

    Returns:
        The kind's prefix and 12 random lower-case hex characters.

    Raises:
        ValueError: When ``kind`` is not one of the three.
    """
    if kind not in RECORD_KINDS:
        raise ValueError(
            f"unknown record kind {kind!r}; expected one of {sorted(RECORD_KINDS)}"
        )
    return RECORD_KINDS[kind][0] + secrets.token_hex(6)


def is_record_file_name(name: str) -> bool:
    """Say whether a directory entry is a record's file.

    A directory read takes only id-shaped ``<id>.yaml`` names, so an orphan
    temporary file left by an interrupted write is never read as a record.

    Args:
        name: A bare file name, without its directory.

    Returns:
        True for ``<id>.yaml`` with a well-formed id, False otherwise.
    """
    stem, dot, ext = name.rpartition(".")
    return bool(dot) and ext == "yaml" and RECORD_ID_RE.fullmatch(stem) is not None
