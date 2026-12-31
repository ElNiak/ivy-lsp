"""The preserved-output store: raw text kept whole, never rotated.

A **preserved output** lives at ``<state>/preserved/<sub-kind>/<digest>``
under its home's state directory, where the digest is the SHA-256 of its bytes
in full hex. A citation names it by ``{digest, size, sub_kind}``, so the text
it names cannot change underneath it, and identical bytes are stored once per
sub-kind and home. Nothing here deletes, moves or renames a file once written.

A file is written once, without a lock: through a temporary name ending in
``.tmp``, renamed to its digest name, and skipped when the name is there. Two
writers of one name hold the same bytes, so neither can spoil the other.

A home comes only from a protocol the caller names, never from the path of
the artifact the output is about. A run that names none has no home and
preserves nothing; the result says so instead.

The engine keeps the whole output of every ``ivy_verify``, ``ivy_compile``,
``ivy_iut_test`` and ``ivy_coverage`` run here, under ``tool_output``, and
the result's :data:`FIELD` carries the pointer or the reason.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

from ivy_lsp.infra.utils.private_files import close_to_owner, make_private_folder
from ivy_lsp.infra.utils.protocol_store import in_its_protocol
from ivy_lsp.mcp.tools.record_schema import PRESERVED_DIR, PRESERVED_SUB_KINDS

#: The result field carrying a preserved output's pointer, or why there is none.
FIELD = "preserved_output"

#: The sub-kind of a tool's whole output.
TOOL_OUTPUT = "tool_output"

#: The tools whose every run is preserved, and whose result carries :data:`FIELD`.
PRESERVING_TOOLS = frozenset(
    {"ivy_verify", "ivy_compile", "ivy_iut_test", "ivy_coverage"}
)

#: Every reason starts so; a pointer is a dict.
NOT_PRESERVED = "not preserved: "

REASON_NO_PROTOCOL = (
    f"{NOT_PRESERVED}no protocol named, so the run has no home to keep it in"
)

#: What a run says that ended, by itself or not, with nothing to keep.
REASON_NO_OUTPUT = (
    f"{NOT_PRESERVED}the run ended before any of its output reached the server"
)

#: What a call says that started and gave no result: it ran out of time, was
#: cancelled or failed.
REASON_CUT_SHORT = f"{NOT_PRESERVED}the call ended before it had a whole output to keep"

#: What a delegator says when the server that ran the tool sent no field.
REASON_NO_FIELD = (
    f"{NOT_PRESERVED}the server that ran it returned no preservation field "
    "(an older server, or no run)"
)


def write_once(folder: Path, name: str, content: bytes) -> Path:
    """Write *content* as *name* in *folder*, unless the name is there.

    A file already under the name is left as it is, its date included: the
    name says its bytes are these. A new file is written whole through a
    temporary name, so no reader ever finds a part of it under the name.

    Args:
        folder: The directory; made when missing.
        name: The file's name, derived from *content* by the caller.
        content: The file's bytes.

    Returns:
        The file's absolute path.

    Raises:
        OSError: The folder could not be made or the file not written, or a link takes
            it out of its protocol's folder.
    """
    path = folder / name
    in_its_protocol(str(path))
    if path.exists():
        return path.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f".{name}.{os.getpid()}.tmp"
    try:
        tmp.write_bytes(content)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path.resolve()


def write_once_private(folder: Path, name: str, content: bytes) -> Path:
    """:func:`write_once` for a Session folder, whose files only their owner reads.

    Args:
        folder: The Session folder; made with mode 0700 when missing.
        name: The file's name, derived from *content* by the caller.
        content: The file's bytes.

    Returns:
        The file's absolute path; the file's mode is 0600.

    Raises:
        OSError: The folder could not be made or the file not written.
    """
    make_private_folder(folder)
    path = write_once(folder, name, content)
    close_to_owner(path)
    return path


def preserve(
    ctx: Any, protocol: str | None, sub_kind: str, content: bytes
) -> dict[str, Any] | str:
    """Keep *content* in *protocol*'s home and return its pointer.

    Never raises on the filesystem: a write that fails is a reason, because
    keeping a copy must not cost the run it is a copy of.

    Args:
        ctx: The tool context, for its workspace ``root``.
        protocol: The home the caller named: a protocol under
            ``protocol-testing/``, or ``plugin``. ``None`` or empty names none.
        sub_kind: One of the closed sub-kinds.
        content: The bytes to keep, whole.

    Returns:
        ``{digest, size, sub_kind, protocol}``, or a sentence starting
        :data:`NOT_PRESERVED` saying why nothing was kept.

    Raises:
        ValueError: *sub_kind* is not one of the closed sub-kinds.
    """
    return _preserve(ctx, protocol, sub_kind, content)[0]


def _preserve(
    ctx: Any, protocol: str | None, sub_kind: str, content: bytes
) -> tuple[dict[str, Any] | str, Path | None]:
    """:func:`preserve`, plus the kept file's path (None when nothing was kept)."""
    from ivy_lsp.mcp.tools.workflow_state import (
        _ensure_state_dir,
        _resolve_protocol_dir,
        _state_dir,
    )

    if sub_kind not in PRESERVED_SUB_KINDS:
        raise ValueError(
            f"unknown preserved sub-kind {sub_kind!r}; expected one of "
            f"{list(PRESERVED_SUB_KINDS)}"
        )
    if not protocol:
        return REASON_NO_PROTOCOL, None
    home = _resolve_protocol_dir(ctx, protocol, for_write=True)
    if home is None:
        return (
            f"{NOT_PRESERVED}protocol {protocol!r} names no home under "
            "protocol-testing/"
        ), None
    digest = hashlib.sha256(content).hexdigest()
    store = Path(_state_dir(home)) / PRESERVED_DIR / sub_kind
    try:
        _ensure_state_dir(home)
        path = write_once(store, digest, content)
    except OSError as exc:
        return f"{NOT_PRESERVED}writing it under {store} failed: {exc}", None
    return {
        "digest": digest,
        "size": len(content),
        "sub_kind": sub_kind,
        "protocol": protocol,
    }, path


def keep_tool_output(
    result: dict[str, Any], ctx: Any, protocol: str | None, content: bytes
) -> None:
    """Preserve a run's whole output and set the result's :data:`FIELD`.

    When the output was kept, the pointer carries its file's absolute
    ``path`` too, for the reply header's preserved-output line and for a
    delegator, which receives the pointer with the result. A citation names
    a preserved output by ``{digest, size, sub_kind}`` alone.

    Args:
        result: The tool's result, changed in place.
        ctx: The tool context.
        protocol: The protocol the call named, if any.
        content: The run's whole output.
    """
    kept, path = _preserve(ctx, protocol, TOOL_OUTPUT, content)
    if isinstance(kept, dict) and path is not None:
        kept = {**kept, "path": str(path)}
    result[FIELD] = kept


def iut_document(stdout: str, stderr: str, iut_logs: str | None) -> bytes:
    """The IUT tool's three texts as one document.

    Each section is one line naming it and its byte length, then its bytes,
    then a newline, in the fixed order stdout, stderr, IUT logs, so a reader
    can split the document back without guessing.

    Args:
        stdout: ``panther run``'s standard output, whole.
        stderr: Its standard error, whole.
        iut_logs: The IUT's logs, or ``None`` when none were found.

    Returns:
        The document's bytes, UTF-8.
    """
    parts = []
    for label, text in (
        ("stdout", stdout),
        ("stderr", stderr),
        ("iut_logs", iut_logs or ""),
    ):
        data = text.encode("utf-8")
        parts.append(f"{label} {len(data)} bytes\n".encode() + data + b"\n")
    return b"".join(parts)
