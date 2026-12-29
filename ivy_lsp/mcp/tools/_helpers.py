"""Shared helpers for MCP tool implementations."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from http.client import InvalidURL
from types import SimpleNamespace
from typing import Any, Callable, Iterable

from ivy_lsp.core.analysis.orphan_basis import (
    OrphanBasis,
    orphan_basis,
    pending_in_record,
)
from ivy_lsp.core.patterns import INCLUDE_RE
from ivy_lsp.core.rfc.fetcher import (
    FetchError,
    MissingSourceFileError,
    UnknownSourceError,
)
from ivy_lsp.core.semantic.rfc_annotations import (
    MANIFEST_NAME_END,
    ManifestLoadResult,
    ManifestShapeError,
    load_manifests,
)
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.utils.folder_exclusion import (
    is_excluded_path,
    paths_in_one_form,
    searched_folders,
    why_not_searched,
)
from ivy_lsp.infra.utils.linked_folders import (
    Links,
    files_at_their_place,
    linked_protocol_folders,
    place_in_workspace,
)
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.tools import (
    error_response,
    file_not_found,
    invalid_argument,
    queued_waiting_for,
)

logger = get_logger(__name__)


def validated_path_or_error(
    ctx: Any, path: str, tool: str, argument: str = "relative_path"
) -> tuple[str | None, dict | None]:
    """Validate a path against the workspace root.

    Args:
        ctx: A tool context with ``validate_path``.
        path: The path as the caller gave it.
        tool: The calling tool's bare name, for the refusal's outcome.
        argument: The tool argument's name, as the caller knows it.

    Returns:
        ``(abs_path, None)`` on success, or ``(None, error_dict)`` typed ERROR
        ``invalid_argument`` when the path is empty or leaves the workspace root.
    """
    if not path or not path.strip():
        return None, invalid_argument(
            tool,
            f"Invalid '{argument}': it takes a path in the workspace, and none was "
            "given.",
        )
    try:
        return ctx.validate_path(path), None
    except ValueError as exc:
        return None, invalid_argument(
            tool, f"Invalid '{argument}': it takes a path in the workspace. {exc}"
        )


def one_based_line(line: int | None) -> int:
    """Turn an engine line into the line an MCP result shows.

    MCP results show source lines 1-based, the way an editor and ``Read``
    count them. The Language Server's own requests and the engine's stored
    rows stay 0-based, so the conversion happens here, at the MCP boundary,
    and nowhere upstream.

    Args:
        line: A 0-based engine line, or ``None`` when the producer has no
            location for the item.

    Returns:
        ``line + 1``, or ``0`` for ``None``: 0 means "no line" in an MCP
        result, never the first line.
    """
    return 0 if line is None else line + 1


def show_entry_line_one_based(entry: Any) -> None:
    """Rewrite a located entry's engine line, in place, as the line MCP shows.

    For the dicts a Language Server handler returns: its own ``ivy/*``
    requests keep them 0-based, so the MCP wrapper rewrites the fresh dict
    each call returns. An entry with no file (a state variable with no
    symbol) has no location and shows 0. Ids are graph keys and stay as
    they are.

    Args:
        entry: One entry of a handler's result; anything that is not a dict
            with a ``line`` key is left alone.
    """
    if isinstance(entry, dict) and "line" in entry:
        entry["line"] = one_based_line(entry["line"]) if entry.get("file") else 0


_IDENTIFIER = re.compile(r"[A-Za-z0-9_-]+")


def identifier_problem(argument: str, value: str | None) -> str | None:
    """Say why *value* is not a protocol identifier, or ``None`` when it is.

    A protocol identifier (``protocol``, ``iut_name``, ``reference_protocol``)
    is joined into a filesystem path, so the whole value must match
    ``[A-Za-z0-9_-]+``: no separator, no dot, no whitespace, not empty. The
    text names the argument and never quotes the value.

    Args:
        argument: The tool argument's name, as the caller knows it.
        value: The value to check.

    Returns:
        The refusal text, or ``None`` for an identifier.
    """
    if isinstance(value, str) and _IDENTIFIER.fullmatch(value):
        return None
    return (
        f"Invalid '{argument}': it must be a bare identifier of letters, "
        "digits, '_' and '-' (no path separators, dots or spaces)."
    )


def validated_identifier_or_error(
    argument: str, value: str | None, tool: str
) -> dict | None:
    """Refuse a value that is not a protocol identifier.

    Args:
        argument: The tool argument's name.
        value: The value to check.
        tool: The calling tool's bare name, for the refusal's outcome.

    Returns:
        ``None`` for an identifier, else an error reply naming *argument*, typed
        ERROR ``invalid_argument``.
    """
    problem = identifier_problem(argument, value)
    return None if problem is None else invalid_argument(tool, problem)


def existing_protocol_dir_or_error(
    root: str, protocol: str, tool: str
) -> tuple[str | None, dict | None]:
    """Resolve an explicit ``protocol`` to its directory under ``protocol-testing/``.

    Args:
        root: The workspace root.
        protocol: An explicit protocol name.
        tool: The calling tool's bare name, for the refusal's outcome.

    Returns:
        ``(directory, None)``, the directory's name as :func:`listed_protocol` gives
        it, so that a tool takes its protocol from there; or ``(None, error reply)``
        naming ``protocol``, typed ERROR ``invalid_argument``, when it is not a bare
        identifier or names no directory.
    """
    err = validated_identifier_or_error("protocol", protocol, tool)
    if err is not None:
        return None, err
    proto_dir = os.path.join(root, "protocol-testing", protocol)
    if not os.path.isdir(proto_dir):
        return None, invalid_argument(
            tool,
            f"Invalid 'protocol': it names no directory under protocol-testing/ "
            f"({protocol!r}).",
        )
    return os.path.join(root, "protocol-testing", listed_protocol(root, protocol)), None


def listed_protocol(root: str, protocol: str) -> str:
    """Name a protocol as the listing of ``protocol-testing/`` spells its folder.

    On a disk that ignores letter case ``QUIC`` opens the folder ``quic``, while the
    files, the manifests and the excluded folders are known by the listed name.

    Args:
        root: The workspace root.
        protocol: A protocol name, as the caller gave it.

    Returns:
        The folder's name as listed, or *protocol* itself when it names no folder.
    """
    from ivy_lsp.lsp.index_builder import listed_protocol_dir

    folder = os.path.join(root, "protocol-testing", protocol)
    return os.path.basename(listed_protocol_dir(folder))


def listed_folder(root: str, folder: str) -> str:
    """Name a folder of the workspace as the listings on the way to it spell it.

    Args:
        root: The workspace root.
        folder: An absolute path, an existing folder's or file's.

    Returns:
        The absolute path, spelled as :func:`listed_protocol` spells a protocol's
        folder; *folder* itself when it is not beneath the root.
    """
    from ivy_lsp.lsp.index_builder import listed_protocol_dir

    top = os.path.realpath(root)
    parts = os.path.relpath(folder, top).split(os.sep)
    if parts[0] == os.pardir:
        return folder
    listed = top
    for part in parts:
        listed = listed_protocol_dir(os.path.join(listed, part))
    return listed


def least_or_error(
    argument: str, value: int | None, tool: str, least: int = 0
) -> dict | None:
    """Refuse a whole number below the least the argument takes.

    Args:
        argument: The tool argument's name.
        value: The value to check; None is an argument left out.
        tool: The calling tool's bare name, for the refusal's outcome.
        least: The smallest value the argument takes.

    Returns:
        ``None`` for a value it takes, else an error reply naming *argument*,
        typed ERROR ``invalid_argument``.
    """
    if value is None or value >= least:
        return None
    return invalid_argument(
        tool,
        f"Invalid '{argument}': it takes a whole number of {least} or more, "
        f"not {value}.",
    )


def root_relative(root: str, path: str, links: Links | None = None) -> str:
    """Return *path* relative to *root*; a path that is already relative is untouched.

    Standalone discovery returns workspace-relative paths and sidecar discovery
    returns absolute ones, so a caller that compares against a
    ``protocol-testing/...`` prefix normalises through this first. A file below a
    protocol folder that is a link is named by the link, as a walk names it.

    Args:
        root: The workspace root.
        path: A discovered ``.ivy`` path, absolute or root-relative.
        links: What :func:`linked_protocol_folders` lists for *root*, from a caller
            that asks for many files; None to read it here.

    Returns:
        The root-relative path.
    """
    return place_in_workspace(path, root, links) if os.path.isabs(path) else path


def name_files_from_root(entries: Iterable[dict], root: str) -> None:
    """Name the ``file`` of each entry of a reply as :func:`root_relative` does.

    A file outside the workspace keeps its full path, as does every file while *root*
    is empty, which it is before a Language Server's indexer is ready.

    Args:
        entries: The entries, changed in place. One without a file is left alone.
        root: The workspace root.
    """
    if not root:
        return
    links = linked_protocol_folders(root)
    roots = (root, os.path.realpath(root))  # A graph holds real paths.
    shown: dict[str, str] = {}  # Many entries share a file.
    for entry in entries:
        path = entry.get("file")
        if path:
            if path not in shown:
                shown[path] = path
                for base in roots:
                    try:
                        place = root_relative(base, path, links)
                    except ValueError:  # Another drive, on Windows.
                        continue
                    if place.split(os.sep, 1)[0] != os.pardir:
                        shown[path] = place
                        break
            entry["file"] = shown[path]


def files_honouring_exclude_paths(ctx: Any) -> list[str]:
    """List the discovered ``.ivy`` files, root-relative, minus ``exclude_paths``.

    The one basis behind ``ivy_status(health).workspace_files`` and every
    ``protocols[*].files`` count. Discovery leaves an excluded folder out already;
    this holds the counts to the same rule for a finder that does not. A file is
    counted at its place in the workspace: one that discovery reached through a link
    counts under the link, wherever the link leads.

    Args:
        ctx: A tool context with ``root``, ``find_ivy_files`` and, optionally,
            ``get_exclude_paths`` (a context without it excludes nothing).

    Returns:
        Root-relative paths of the discovered files outside every excluded path.
    """
    return [rel for rel, _ in _discovered_honouring_exclude_paths(ctx)]


def discovered_files(ctx: Any) -> list[str]:
    """List the discovered ``.ivy`` files outside ``exclude_paths``, absolute.

    Args:
        ctx: A tool context, as :func:`files_honouring_exclude_paths` takes.

    Returns:
        The absolute paths, in discovery order.
    """
    return [absolute for _rel, absolute in _discovered_honouring_exclude_paths(ctx)]


def orphan_basis_for(ctx: Any, model: Any) -> OrphanBasis:
    """What a tool judges orphan requirements against.

    The semantic model's action declarations, once every workspace file a pass
    reaches is analysed through Tier 2. The stdio process builds its model whole;
    a Language Server's sidecar reads its server's analysis record.

    Args:
        ctx: A tool context with ``read_analysis_record``.
        model: The semantic model, or None.

    Returns:
        The basis, or why orphans are not judged.
    """
    record = ctx.read_analysis_record(discovered_files(ctx), 2)
    return orphan_basis(model, pending_in_record(record))


def excluded_folders(ctx: Any) -> tuple[str, ...]:
    """Name the folders the project excludes, relative to the workspace root.

    Args:
        ctx: A tool context; one without ``get_exclude_paths`` excludes nothing.

    Returns:
        The configured ``exclude_paths``.
    """
    getter = getattr(ctx, "get_exclude_paths", None)
    return tuple(getter()) if callable(getter) else ()


def folder_not_searched(ctx: Any, folder: str) -> str | None:
    """Say that the searches leave *folder* out, and why.

    Args:
        ctx: A tool context, as :func:`excluded_folders` takes.
        folder: A folder, relative to the workspace root.

    Returns:
        A clause that names the folder and the excluded folder or the skipped name
        that keeps it out, or None when the searches read it.
    """
    why = why_not_searched(folder, ctx.root, excluded_folders(ctx))
    return None if why is None else f"{folder}/ is not searched: {why}"


def _discovered_honouring_exclude_paths(ctx: Any) -> list[tuple[str, str]]:
    """Pair each discovered file outside ``exclude_paths`` with its absolute path.

    Args:
        ctx: A tool context, as :func:`files_honouring_exclude_paths` takes.

    Returns:
        ``(root-relative, absolute)`` pairs in discovery order. The absolute
        path is discovery's own when it is absolute (sidecar discovery), else
        the root-relative one joined to the root (standalone discovery).
    """
    linked_files = getattr(
        getattr(ctx, "include_resolver", None), "places_of_links", {}
    )
    found = files_at_their_place(
        ctx.find_ivy_files(ctx.root), ctx.root, excluded_folders(ctx), linked_files
    )
    # Joining leaves an absolute path as it is.
    return [(place, os.path.join(ctx.root, path)) for place, path in found]


def workspace_members(ctx: Any, paths: Iterable[str]) -> tuple[str, ...]:
    """Keep the given paths that are workspace files.

    The workspace files are every ``.ivy`` file the include resolver finds,
    unnarrowed by an active workspace; a standard-library file is never one.
    A context with no resolver reads its own discovery instead. Both sides
    are compared by real path, so a path given through a symlink is kept.

    Args:
        ctx: A tool context with ``root``, ``include_resolver`` and
            ``find_ivy_files``.
        paths: Absolute paths, in any path form.

    Returns:
        The given paths that are workspace files, as given and in their order.
    """
    resolver = getattr(ctx, "include_resolver", None)
    if resolver is not None:
        discovered = resolver.find_all_ivy_files()
    else:
        discovered = ctx.find_ivy_files(ctx.root)
    # Standalone discovery is root-relative; joining leaves an absolute path as is.
    members = {os.path.realpath(os.path.join(ctx.root, p)) for p in discovered}
    return tuple(p for p in paths if os.path.realpath(p) in members)


def protocol_files_or_no_match(
    ctx: Any, tool: str, protocol: str
) -> tuple[list[str], dict | None]:
    """Discover *protocol*'s ``.ivy`` files, or refuse a set that is empty.

    A set with zero matching files is ERROR ``no_files_matched``, never a
    computed result: every check over zero files would pass vacuously. The files
    are those ``ivy_status`` counts, none in a folder the project excludes.

    Args:
        ctx: A tool context, as :func:`files_honouring_exclude_paths` takes, with,
            optionally, ``discovery_filtered_to_active`` (a context without it is
            taken as unfiltered).
        tool: The calling tool's bare name, for the outcome.
        protocol: A protocol identifier, already validated.

    Returns:
        ``(root_relative_files, None)``, or ``([], error_response)`` carrying an
        explicit ERROR outcome naming the root, the pattern, discovery's count,
        the active workspace when discovery was narrowed to it, and why the
        protocol's folder is not searched when it is not.
    """
    discovered = files_honouring_exclude_paths(ctx)
    pattern = f"protocol-testing/{protocol}/"
    files = [rel for rel in discovered if rel.startswith(pattern)]
    if files:
        return files, None
    filtered = getattr(ctx, "discovery_filtered_to_active", None)
    scope = (
        ", filtered to the active workspace"
        if callable(filtered) and filtered()
        else ""
    )
    detail = (
        f"no .ivy file under root {ctx.root} matches {pattern} "
        f"(discovery returned {len(discovered)} files{scope})"
    )
    unsearched = folder_not_searched(ctx, f"protocol-testing/{protocol}")
    if unsearched is not None:
        detail += f"; {unsearched}"
    response = error_response(detail)
    response["outcome"] = _outcome.make(
        tool, _outcome.ERROR, reason="no_files_matched", detail=detail
    )
    _outcome.validate(response["outcome"])
    return [], response


def unnarrowed(ctx: Any) -> Any:
    """Look at *ctx* as if no workspace were active.

    For the helpers that list a context's files: an excluded or skipped folder stays
    left out, and only the active workspace's narrowing goes.

    Args:
        ctx: The tool context.

    Returns:
        *ctx* itself when its discovery is not narrowed, else a stand-in that finds
        every workspace file and holds only what those helpers read.
    """
    if not ctx.discovery_filtered_to_active():
        return ctx
    resolver = ctx.include_resolver
    return SimpleNamespace(
        root=ctx.root,
        include_resolver=resolver,
        get_exclude_paths=ctx.get_exclude_paths,
        find_ivy_files=lambda _root: resolver.find_all_ivy_files(),
    )


def outside_the_active_workspace(ctx: Any, folder: str, read: list[str]) -> str | None:
    """Say how many of a folder's files the active workspace kept out of *read*.

    Args:
        ctx: The tool context.
        folder: The folder, relative to the workspace root; ``.`` is the root.
        read: The folder's files that were read.

    Returns:
        A warning, or None when the active workspace keeps none of the folder's files
        out. A file in none of a Language Server's layers is not counted.
    """
    if not ctx.discovery_filtered_to_active():
        return None
    beneath = "" if folder == os.curdir else folder + os.sep
    every = [
        f
        for f in files_honouring_exclude_paths(unnarrowed(ctx))
        if f.startswith(beneath)
    ]
    unread = len(every) - len(read)
    if unread < 1:
        return None
    return (
        f"Not read: {unread} .ivy file{'' if unread == 1 else 's'} of "
        f"{beneath or 'the workspace'}, outside the active workspace; "
        "ivy_workspace(action='clear') widens the answer."
    )


def build_viz_params(
    ctx: Any,
    *,
    file_path: str | None = None,
    test_file: str | None = None,
    protocol: str | None = None,
    tool: str,
    file_argument: str = "relative_path",
) -> tuple[dict[str, Any], dict | None]:
    """Build a params dict for visualization/quality handlers.

    Validates path arguments and adds protocol filter. A ``file_path`` or a
    ``test_file`` that names no file -- nothing at either place it is looked
    for, or a directory -- is refused ERROR ``file_not_found``: the handlers
    keep only the items of that file, or of its include closure, so such a call
    could only come back empty.

    Args:
        ctx: A tool context with ``root`` and ``validate_path``.
        file_path: A file whose own items the handler keeps, relative to the
            workspace root or to its ``protocol-testing/``.
        test_file: A test whose include closure scopes the view.
        protocol: A protocol name; the handler keeps the items under it.
        tool: The calling tool's bare name, for the refusal's outcome.
        file_argument: The tool argument that gives ``file_path``;
            ``test_file`` is always the tool's ``relative_path``.

    Returns:
        ``(params, None)`` on success, or ``(params, error_dict)`` on the
        first validation failure.
    """
    params: dict[str, Any] = {}
    if file_path:
        abs_path, err = validated_path_or_error(ctx, file_path, tool, file_argument)
        if err:
            return params, err
        if not os.path.isfile(abs_path):
            return params, _names_no_file(ctx.root, file_path, tool)
        params["filePath"] = abs_path
    if test_file:
        abs_path, err = validated_path_or_error(ctx, test_file, tool)
        if err:
            return params, err
        if not os.path.isfile(abs_path):
            return params, _names_no_file(ctx.root, test_file, tool)
        params["testFile"] = abs_path
    if protocol:
        params["protocolFilter"] = f"protocol-testing/{protocol}/"
        # The handlers look for the filter in a file's real path.
        own = os.path.join(os.path.realpath(ctx.root), "protocol-testing", protocol)
        real = os.path.realpath(own)
        if real != own:
            params["protocolFilter"] = real + os.sep
            params["protocol"] = protocol
    return params, None


def _names_no_file(root: str, file_path: str, tool: str) -> dict:
    """Refuse a ``file_path`` that names no file, naming each place looked at.

    The places are the ones path validation looks at, in its order: the path
    under the root (an absolute path where it points), then, for a relative
    path with nothing there, the path under the root's ``protocol-testing/``.
    The detail says what is at each place.

    Args:
        root: The workspace root.
        file_path: The path as the caller gave it.
        tool: The calling tool's bare name.

    Returns:
        An error reply typed ERROR ``file_not_found``, its detail the message.
    """
    places = [os.path.join(root, file_path)]
    if not os.path.exists(places[0]) and not os.path.isabs(file_path):
        places.append(os.path.join(root, "protocol-testing", file_path))
    found = [_what_is_at(place) for place in places]
    if found == ["does not exist", "does not exist"]:
        tried = f"tried {places[0]} and {places[1]}, and neither exists"
    else:
        tried = "tried " + ", and ".join(
            f"{place}, which {what}" for place, what in zip(places, found)
        )
    detail = f"{file_path} names no file: {tried}."
    return file_not_found(tool, detail)


def _what_is_at(path: str) -> str:
    """Say what is at *path*, for a refusal: nothing, a directory, another non-file."""
    if not os.path.exists(path):
        return "does not exist"
    if os.path.isdir(path):
        return "is a directory"
    return "is not a regular file"


def _typed(payload: dict, tool: str, status: str, reason: str) -> dict:
    """Attach the outcome its branch decided on, and validate it."""
    payload["outcome"] = _outcome.make(
        tool,
        status,
        reason=reason,
        detail=str(payload.get("note") or payload.get("message") or ""),
        partial=_outcome.is_partial(reason),
    )
    _outcome.validate(payload["outcome"])
    return payload


def rfc_offline_refusal(exc: Exception, tool: str) -> dict:
    """Build the typed refusal of RFC offline mode for *tool*.

    The message is the refusal sentence alone, so every tool that needs an
    RFC refuses in the same words.

    Args:
        exc: The ``RfcOfflineError`` the RFC service raised.
        tool: Bare tool name recorded on the outcome envelope.

    Returns:
        An error payload typed ``ERROR environment_missing``.
    """
    return _typed(error_response(str(exc)), tool, _outcome.ERROR, "environment_missing")


def rfc_fetch_refusal(
    exc: Exception, tool: str, message: str, argument: str, accepts: str
) -> dict:
    """Type a failed RFC fetch by who can put it right.

    A source that names no document is the caller's: ERROR ``file_not_found``
    when it is written as a path, else ERROR ``invalid_argument``. So is a source
    that the caller must replace: a malformed address, a folder, a file that is
    no text, or a document over the size limit. Any other failed fetch, such as
    one with no network, a server's error or a local file that may not be read,
    is a lack outside this server: ERROR ``environment_missing``, as in RFC
    offline mode. An error that is no failed fetch is this server's own and stays
    untyped.

    Args:
        exc: What the RFC service raised.
        tool: Bare tool name recorded on the outcome envelope.
        message: The reply's message, which names the cause.
        argument: The tool argument that gave the source.
        accepts: What *argument* takes, for the caller's refusal.

    Returns:
        The error reply.
    """
    if isinstance(exc, MissingSourceFileError):
        return file_not_found(tool, message)
    if isinstance(exc, UnknownSourceError) or isinstance(
        exc.__cause__, (InvalidURL, IsADirectoryError, UnicodeError)
    ):
        return invalid_argument(tool, f"{message}. '{argument}' takes {accepts}.")
    if isinstance(exc, FetchError):
        return _typed(
            error_response(message), tool, _outcome.ERROR, "environment_missing"
        )
    return error_response(message)


def mark_includes_unchecked(result: dict[str, Any], source: str, tool: str) -> None:
    """Type a result whose include resolution never ran as INCOMPLETE.

    ``resolver_unavailable`` means nothing could answer an include, so the
    result must not read as a clean pass: ``success`` is False, the other
    findings stay in place, and ``includes_unchecked`` says how many
    ``include`` lines nothing looked at. No resolution is invented for them.

    Args:
        result: The tool payload, mutated in place to carry the outcome.
        source: The file's source. The count is the ``include`` lines
            ``INCLUDE_RE`` matches on this raw, unmasked text -- exactly the
            set ``check_unresolved_includes_raw`` would have checked -- so an
            ``include`` line inside a ``<<< >>>`` native block counts, while a
            ``#``-commented one does not match and is not counted.
        tool: Bare tool name recorded on the outcome envelope.
    """
    unchecked = sum(1 for _ in INCLUDE_RE.finditer(source))
    result["success"] = False
    result["includes_unchecked"] = unchecked
    result["note"] = (
        f"no include resolver in this process; {unchecked} includes unchecked"
    )
    _typed(result, tool, _outcome.INCOMPLETE, "resolver_unavailable")


def model_unavailable_response(ctx: Any, tool: str = "unknown") -> dict:
    """Build a rich error response based on the model's build state.

    Each branch carries its own outcome, so the handlers that return this
    payload inherit it and ``default_outcome`` defers. The floor cannot make
    this distinction: every branch here is falsy, so it typed a model that is
    merely still building as ERROR/internal_error -- a fault in the tool, for a
    payload whose own advice is "Try again shortly".

    The verdict comes from ``get_model_status()["state"]``, never from the
    message text. Matching on the prose is the drift this contract replaces.
    A ``queued`` build -- waiting on the build lock behind another build --
    is INCOMPLETE like a building one and names the build it waits for; one
    queued behind the stored-index load names that load instead.

    Args:
        ctx: Workspace context exposing ``get_model_status()``.
        tool: Bare tool name, recorded on the outcome envelope. Nothing
            downstream fills it in, so an unnamed caller stays "unknown".

    Returns:
        The error payload, carrying an ``outcome`` block.
    """
    status = ctx.get_model_status()
    state = status.get("state")
    if state == "not_built":
        return _typed(
            {
                "success": False,
                "message": "Semantic model unavailable",
                "note": (
                    "LSP is still indexing. Results may be incomplete. "
                    "Try again shortly."
                ),
            },
            tool,
            _outcome.INCOMPLETE,
            "still_computing",
        )
    if state == "queued":
        from ivy_lsp.mcp.server import WAITING_FOR_STORED_INDEX_LOAD

        waiting_for = queued_waiting_for(status)
        if status.get("waiting_for") == WAITING_FOR_STORED_INDEX_LOAD:
            note = (
                "The build reads the stored indexes once they have loaded. "
                "Try again shortly."
            )
        else:
            note = (
                "Only one build runs at a time; this one starts after "
                f"{waiting_for}. Try again shortly."
            )
        return _typed(
            {
                "success": False,
                "message": f"Semantic model build is queued, waiting for {waiting_for}",
                "note": note,
            },
            tool,
            _outcome.INCOMPLETE,
            "still_computing",
        )
    if state == "building":
        return _typed(
            {
                "success": False,
                "message": "Semantic model is currently building",
                "note": (
                    "The model is being built. A protocol without a usable stored "
                    "index is rebuilt from its source files, which takes seconds for "
                    "a small protocol and can take more than ten minutes for the "
                    "largest. Try again shortly."
                ),
            },
            tool,
            _outcome.INCOMPLETE,
            "still_computing",
        )
    if state == "failed":
        return _typed(
            {
                "success": False,
                "message": "Semantic model unavailable",
                "note": (
                    f"Model build failed: {status.get('error', 'unknown')}. "
                    f"Retry in {status.get('retry_in_seconds', '?')}s."
                ),
            },
            tool,
            _outcome.ERROR,
            "model_not_ready",
        )
    # Reached when the state says ready but get_model() handed back nothing:
    # no build is in flight, so waiting cannot help.
    return _typed(
        error_response("Semantic model unavailable"),
        tool,
        _outcome.ERROR,
        "model_not_ready",
    )


async def get_model_or_error(
    ctx: Any, tool: str = "unknown"
) -> tuple[Any | None, dict | None]:
    """Get the semantic model, or return an error response.

    A model that is not built, whose build is queued behind the stored-index
    load, or whose transient failure is past its cooldown, is requested and
    waited for at most ``STORED_INDEX_LOAD_WAIT_SECONDS``, during the load or
    after it; the build runs on past the answer. Any other state that is not
    ``ready`` -- a build already running or queued behind another build, a
    failure inside its cooldown or a permanent one -- is refused at once,
    without waiting.

    Args:
        ctx: Workspace context exposing ``get_model_status()`` and
            ``get_model_or_none(timeout)``.
        tool: Bare tool name, forwarded onto the outcome envelope.

    Returns:
        ``(model, None)`` on success, or ``(None, error_dict)`` on failure.
    """
    from ivy_lsp.mcp.server import reads_within_build_wait

    if not reads_within_build_wait(ctx.get_model_status()):
        return None, model_unavailable_response(ctx, tool)
    model = await _read_within_build_wait(ctx.get_model_or_none)
    if model is None:
        return None, model_unavailable_response(ctx, tool)
    return model, None


async def wait_for_stored_index_load(ctx: Any) -> None:
    """Wait briefly, polling on the event loop, while the stored indexes load.

    A caller reads the stored indexes, so a load the start deferred to the first
    call that needs them starts here. Returns when
    ``ctx.get_stored_index_load()`` no longer reads loading, or after
    ``STORED_INDEX_LOAD_WAIT_SECONDS``, whichever comes first. A context with no
    such reader never waits. Never blocks the event loop.

    Args:
        ctx: Workspace context, normally exposing ``start_stored_index_load()``
            and ``get_stored_index_load()``.
    """
    import asyncio
    import time

    from ivy_lsp.mcp import server

    start_load = getattr(ctx, "start_stored_index_load", None)
    if start_load is not None:
        start_load()
    read_load = getattr(ctx, "get_stored_index_load", None)
    if read_load is None:
        return
    deadline = time.monotonic() + server.STORED_INDEX_LOAD_WAIT_SECONDS
    while read_load().get("state") == server.StoredIndexLoad.LOADING:
        if time.monotonic() >= deadline:
            return
        await asyncio.sleep(0.05)


async def _read_within_build_wait(read: Callable[[float], Any]) -> Any:
    # The first read requests a build if none is queued or running and returns at once;
    # the second waits on the build it started or found, up to the bound, and returns as
    # soon as that build ends, with its value or None. The bound is read at call time.
    from ivy_lsp.mcp import server

    value = await read(0)
    if value is not None:
        return value
    return await read(server.STORED_INDEX_LOAD_WAIT_SECONDS)


async def read_req_graph(
    ctx: Any, *, wait_for_deep_index: bool = False
) -> tuple[Any | None, dict]:
    """Read the requirement graph by its build's status.

    A graph that is ready or not built, whose build is queued behind the
    stored-index load, or whose transient failure is past its cooldown, is read
    through the two-step: the read requests a build when none is queued or
    running, and waits for it at most ``STORED_INDEX_LOAD_WAIT_SECONDS`` while
    the build runs on. A build already running or queued behind another build,
    and a failure inside its cooldown or a permanent one, are answered at once
    without reading the graph. A Language Server's sidecar reads ``building``
    while the server initialises or a Re-index scans, and answers at once with
    the server's own graph otherwise.

    A reader that waits for the deep index (a search, and the readings of the
    test scopes) is also answered at once, without the graph, while the
    server's deep index runs: its status then reads ``building`` and carries
    the run's counts under ``deep_index`` (:func:`deep_index_status`).

    Args:
        ctx: Workspace context exposing ``get_req_graph_status()``,
            ``get_req_graph_or_none(timeout)`` and ``get_deep_index_window()``.
        wait_for_deep_index: Whether an open deep-index window counts as a graph
            not ready.

    Returns:
        ``(graph, status)``: the graph, or ``None`` when it is not ready, and the
        graph's status read after the read, which a not-ready answer is typed
        from (:func:`req_graph_unavailable`).
    """
    from ivy_lsp.mcp.server import reads_within_build_wait

    status = ctx.get_req_graph_status()
    if not reads_within_build_wait(status):
        return None, status
    if wait_for_deep_index:
        window = ctx.get_deep_index_window()
        if window is not None and window.open:
            return None, deep_index_status(window)
    graph = await _read_within_build_wait(ctx.get_req_graph_or_none)
    return graph, ctx.get_req_graph_status()


def deep_index_status(window: Any) -> dict:
    """The graph status a reader that waits for the deep index reads while it runs.

    Args:
        window: The open ``DeepIndexWindow``.

    Returns:
        ``{"state": "building", "deep_index": {"reread": N, "of": M}}``, typed by
        :func:`req_graph_unavailable` as INCOMPLETE ``still_computing``.
    """
    return {
        "state": "building",
        "deep_index": {"reread": window.reread, "of": window.of},
    }


def deep_index_ended_early(ctx: Any) -> dict | None:
    """The early-end note for a reader that waits for the deep index.

    Args:
        ctx: Workspace context exposing ``get_deep_index_window()``.

    Returns:
        ``{"reread": N, "of": M}`` when the server's latest deep index ended with
        fewer test entry points and verification harnesses read than it set out
        to read (an exception or a stop); otherwise None.
    """
    window = ctx.get_deep_index_window()
    if window is None or not window.ended_early:
        return None
    return {"reread": window.reread, "of": window.of}


def _deep_index_rereads(ctx: Any, abs_path: str) -> bool:
    # Whether the server's open deep-index run is to read *abs_path*: a test
    # entry point or a verification harness of its run.
    window = ctx.get_deep_index_window()
    if window is None or not window.open:
        return False
    wanted = os.path.realpath(abs_path)
    return any(os.path.realpath(path) == wanted for path in window.files)


def _deep_index_count(status: dict) -> str | None:
    # "N of M", for a status the deep index stands behind (deep_index_status).
    counts = status.get("deep_index")
    if not counts:
        return None
    return f"{counts['reread']} of {counts['of']}"


async def get_req_graph_within_build_wait(ctx: Any) -> Any | None:
    """Return the requirement graph as :func:`read_req_graph` reads it.

    For a reader whose answer does not depend on why the graph is missing.

    Args:
        ctx: Workspace context exposing ``get_req_graph_status()`` and
            ``get_req_graph_or_none(timeout)``.

    Returns:
        The requirement graph, or ``None`` when it is not ready.
    """
    graph, _ = await read_req_graph(ctx)
    return graph


def graph_still_building(status: dict) -> bool:
    """Whether *status* says waiting can help: not built, queued or building."""
    return status.get("state") in ("not_built", "queued", "building")


def req_graph_state(status: dict) -> str:
    """Name a requirement graph's build state in a few words, for a not-ready answer.

    Args:
        status: The graph's status, as :func:`read_req_graph` returned it.

    Returns:
        ``still building``, ``waiting for the deep index, <N of M> re-read`` for
        a reader that waits for the deep index while it runs, ``queued, waiting
        for <what>``, ``not built yet``, ``build failed: <error>``, or
        ``unavailable`` for a status that reads ready with no graph handed back.
    """
    state = status.get("state")
    count = _deep_index_count(status)
    if state == "building" and count:
        return (
            f"waiting for the deep index, {count} test entry points and "
            "verification harnesses re-read"
        )
    if state == "building":
        return "still building"
    if state == "queued":
        return f"queued, waiting for {queued_waiting_for(status)}"
    if state == "not_built":
        return "not built yet"
    if state == "failed":
        return f"build failed: {status.get('error', 'unknown')}"
    return "unavailable"


def req_graph_unavailable(status: dict, tool: str, unread: str) -> dict:
    """Build a graph reader's not-ready answer, typed from the graph's build status.

    The model path's two reasons, as :func:`model_unavailable_response` gives
    them: a graph not built, queued or building is INCOMPLETE
    ``still_computing``; a failed build is ERROR ``model_not_ready``, with its
    error and the retry time or that the failure is permanent. A status that
    reads ready with no graph handed back is ERROR ``model_not_ready`` as well:
    no build is in flight, so waiting cannot help. No answer advises
    ``ivy_index``, which changes neither a running build nor a failed one.

    Args:
        status: The graph's status, as :func:`read_req_graph` returned it.
        tool: Bare tool name, recorded on the outcome envelope.
        unread: The reader's own sentence saying what it did not do.

    Returns:
        The error payload, carrying an ``outcome`` block.
    """
    state = status.get("state")
    if graph_still_building(status):
        count = _deep_index_count(status)
        if state == "building" and count:
            sentence = (
                "The deep index is still re-reading the test entry points and "
                f"verification harnesses ({count} re-read)."
            )
        elif state == "building":
            sentence = "The requirement graph is still building."
        elif state == "queued":
            sentence = (
                "The requirement graph's build is queued, waiting for "
                f"{queued_waiting_for(status)}."
            )
        else:
            sentence = (
                "The requirement graph is not built yet; its build was requested."
            )
        return _typed(
            error_response(f"{sentence} {unread} Try again shortly."),
            tool,
            _outcome.INCOMPLETE,
            "still_computing",
        )
    if state == "failed":
        if status.get("permanent"):
            advice = "The failure is permanent."
        else:
            advice = f"Retry in {status.get('retry_in_seconds', '?')}s."
        return _typed(
            error_response(
                "The requirement graph's build failed: "
                f"{status.get('error', 'unknown')}. {unread} {advice}"
            ),
            tool,
            _outcome.ERROR,
            "model_not_ready",
        )
    return _typed(
        error_response(f"The requirement graph is unavailable. {unread}"),
        tool,
        _outcome.ERROR,
        "model_not_ready",
    )


async def get_model_if_ready(ctx: Any) -> Any | None:
    """Get the semantic model if available, else ``None`` (no error response).

    A model that is not built, or whose transient failure is past its cooldown,
    is requested and waited for at most the bound, as in
    :func:`get_model_or_error`.
    """
    from ivy_lsp.mcp.server import failure_past_its_cooldown

    status = ctx.get_model_status()
    if status.get("state") not in (
        "ready",
        "not_built",
    ) and not failure_past_its_cooldown(status):
        return None
    return await _read_within_build_wait(ctx.get_model_or_none)


_KNOWN_PROTOCOLS = frozenset({"bgp", "quic", "tls", "http", "dns", "tcp"})


def infer_protocol_from_path(path: str) -> str | None:
    """Infer protocol name from a path under ``protocol-testing/``.

    For ``protocol-testing/bgp/bgp_stack/foo.ivy`` returns ``"bgp"``.
    For ``bgp/bgp_tests/speaker_tests/test.ivy`` returns ``"bgp"``
    (fallback: first component must be a known protocol name).
    Returns None if the protocol cannot be determined.
    """
    parts = path.replace("\\", "/").split("/")
    try:
        idx = parts.index("protocol-testing")
        # A file that stands directly in protocol-testing/ is in no protocol.
        if idx + 1 < len(parts) and not parts[idx + 1].endswith(".ivy"):
            return parts[idx + 1]
    except ValueError:
        pass
    # Fallback: first path component, but only if it's a known protocol
    # to avoid returning nonsense like "tests" or "src".
    if parts and parts[0] in _KNOWN_PROTOCOLS:
        return parts[0]
    return None


def _protocol_folder_of(ctx: Any, path: str) -> str | None:
    """Return the folder of ``protocol-testing/`` that holds a file, or None.

    Args:
        ctx: The tool context, whose ``validate_path`` finds the file.
        path: The file or folder, as a caller names it; a protocol's own folder too.

    Returns:
        The folder's name as listed, a linked folder's by the link. The place the
        name gives comes before the one a link in it leads to. None for a file in
        no such folder and for a path that leaves the workspace.
    """
    try:
        found = ctx.validate_path(path)
    except ValueError:
        return None
    root = os.path.realpath(ctx.root)
    named = os.path.normpath(os.path.join(root, path))
    if not os.path.exists(named):
        named = os.path.normpath(os.path.join(root, "protocol-testing", path))
    for place in (named, found):
        parts = place_in_workspace(place, root).split(os.sep)
        if parts[0] == "protocol-testing" and (
            len(parts) > 2 or (len(parts) == 2 and os.path.isdir(place))
        ):
            return listed_protocol(root, parts[1])
    return None


def resolve_effective_protocol(
    ctx: Any, protocol: str | None, test_file: str | None
) -> str | None:
    """Return the protocol a call is about, inferred when it names none.

    Args:
        ctx: The tool context: the workspace root and the stored indexes.
        protocol: The protocol the call names; it wins.
        test_file: The file the call names. Its protocol is the folder of
            ``protocol-testing/`` that holds it, however the caller names the
            file; for a file in none, what :func:`infer_protocol_from_path`
            reads from the name.

    Returns:
        The protocol. With neither, the one protocol that has a stored index,
        and None when there are several or none.
    """
    if protocol:
        return protocol
    if test_file:
        inferred = _protocol_folder_of(ctx, test_file) or infer_protocol_from_path(
            test_file
        )
        if inferred:
            return inferred
    workspace_ctx = getattr(ctx, "workspace_context", None)
    if workspace_ctx is not None:
        protos = list(getattr(workspace_ctx, "protocol_indexes", {}).keys())
        if len(protos) == 1:
            logger.debug(
                "[resolve_effective_protocol] Inferred protocol='%s' "
                "from workspace context",
                protos[0],
            )
            return protos[0]
    return None


def why_unread(exc: Exception) -> str:
    """Say why a file or a folder could not be read; a closed one with the remedy.

    Args:
        exc: What the read or the listing raised.

    Returns:
        The reason, with no text of a file's own.
    """
    from ivy_lsp.infra.utils.serialization import unreadable_yaml_reason

    # The record's reader imports this module, so it cannot be imported above.
    from ivy_lsp.mcp.tools.record_reader import closed_fault

    fault = closed_fault(exc)
    return f"{fault[0]}. {fault[1]}" if fault else unreadable_yaml_reason(exc)


def unread_folder_notes(unread: Iterable[OSError]) -> list[str]:
    """Say of each folder that the manifest search could not list why it did not.

    Args:
        unread: What ``find_manifests`` met, one error per folder.

    Returns:
        One sentence per cause: folders below one closed folder share theirs.
    """
    return list(
        dict.fromkeys(
            f"Folder not searched for manifests: {why_unread(exc)}" for exc in unread
        )
    )


def manifest_fault(loaded: ManifestLoadResult) -> str | None:
    """Say why a requirements manifest could not be read.

    Args:
        loaded: What the read of the manifest gave.

    Returns:
        The reason, which may span several lines, or None when it was read.
    """
    if loaded.cause is None:
        return None
    if isinstance(loaded.cause, ManifestShapeError):
        return str(loaded.cause)
    return f"Failed to load: {why_unread(loaded.cause)}"


_LISTS_NONE = "no requirement listed"
# How many of a manifest's entries that are no mapping one warning names.
_ENTRIES_NAMED = 5


@dataclass(frozen=True)
class FoundManifests:
    """The requirements manifests of one search, each read once.

    Attributes:
        loaded: Each manifest found, by its path relative to the workspace root,
            with what its read gave.
        not_searched: A warning for each folder that could not be searched.
    """

    loaded: list[tuple[str, ManifestLoadResult]]
    not_searched: list[str]

    @property
    def requirements(self) -> list:
        """The requirements, manifest by manifest."""
        return [req for _, m in self.loaded for req in m.requirements.values()]

    @property
    def not_read(self) -> list[str]:
        """A warning for each manifest that could not be read."""
        return [
            f"Requirements manifest not read: {name}: {_first_line(fault)}"
            for name, m in self.loaded
            if (fault := manifest_fault(m)) is not None
        ]

    @property
    def entries_not_read(self) -> list[str]:
        """A warning for each manifest with entries that are no mapping."""
        notes = []
        for name, m in self.loaded:
            entries = m.left_out[:_ENTRIES_NAMED]
            if len(m.left_out) == 1:
                notes.append(
                    f"Requirement entry not read: {name}: {entries[0]} is not a "
                    "mapping"
                )
            elif entries:
                named = ", ".join(entries)
                if len(m.left_out) > _ENTRIES_NAMED:
                    named += f" and {len(m.left_out) - _ENTRIES_NAMED} more"
                notes.append(
                    f"Requirement entries not read: {name}: {named} are not mappings"
                )
        return notes

    @property
    def warnings(self) -> list[str]:
        """Everything that keeps a requirement out of :attr:`requirements`."""
        return [*self.not_searched, *self.not_read, *self.entries_not_read]


def found_manifests(
    root: str, loaded: Iterable[ManifestLoadResult], unread: Iterable[OSError]
) -> FoundManifests:
    """Name the manifests of a search as every reply does.

    Args:
        root: The workspace root.
        loaded: What ``load_manifests`` returned.
        unread: The folders it could not list.

    Returns:
        The manifests and the warnings about them.
    """
    links = linked_protocol_folders(root)
    return FoundManifests(
        [(root_relative(root, m.path, links), m) for m in loaded],
        unread_folder_notes(unread),
    )


def read_manifests(
    root: str, protocol: str | None = None, *, exclude_paths: Iterable[str]
) -> FoundManifests:
    """Find the requirements manifests of a workspace and read each once.

    Args:
        root: The workspace root.
        protocol: The protocol whose manifests are read, or None for all. For a name
            with no folder it is every protocol's too.
        exclude_paths: The folders the project excludes, as
            :func:`excluded_folders` names them; no manifest there is read.

    Returns:
        The manifests and the warnings about them.
    """
    unread: list[OSError] = []
    loaded = load_manifests(root, protocol, exclude_paths=exclude_paths, unread=unread)
    return found_manifests(root, loaded, unread)


def protocol_folder(root: str, protocol: str | None) -> str | None:
    """Name a protocol's folder, ``protocol-testing/<protocol>``, when it exists.

    Args:
        root: The workspace root that holds ``protocol-testing/``.
        protocol: A protocol name, or None.

    Returns:
        The folder's root-relative path, or None for no protocol or for a name
        with no folder directly under ``protocol-testing/``.
    """
    if not protocol:
        return None
    folder = f"protocol-testing/{protocol}"
    return folder if os.path.isdir(os.path.join(root, folder)) else None


@dataclass(frozen=True)
class ManifestsRead:
    """What the requirements manifests of a protocol say, for the tools that ask.

    Attributes:
        lists_one: Whether any manifest lists a requirement.
        detail: Each manifest by its root-relative path with its requirement
            count, or why none counts, and each folder that could not be, or is not,
            searched.
        whole: Whether every folder was searched and every manifest read, each of its
            entries included, so that nothing listed there is missed. With no
            requirement read, an excluded folder that may hold a manifest makes it
            False.
    """

    lists_one: bool
    detail: str
    whole: bool = True


def requirements_manifest_reading(ctx: Any, protocol: str) -> ManifestsRead:
    """Say whether a protocol has a requirements manifest that lists a requirement.

    Every ``*_requirements.yaml`` under ``protocol-testing/<protocol>/``, outside
    the folders that ``find_manifests`` leaves out, is read, as coverage reads them.
    A manifest that lists a requirement counts even when it carries validation
    warnings; the first warning is named. A warning is quoted by its first line only.

    The caller must have refused a protocol with no directory first: for a
    missing directory, ``find_manifests`` searches every protocol's.

    Args:
        ctx: A tool context; its ``root`` holds ``protocol-testing/``.
        protocol: A directory directly under ``protocol-testing/``.

    Returns:
        What the manifests say.
    """
    left_out = _manifests_left_out(ctx, protocol)
    if left_out is not None:
        return left_out
    found = read_manifests(ctx.root, protocol, exclude_paths=excluded_folders(ctx))
    if not found.requirements:
        return no_requirement_reading(ctx, protocol, found)
    closed = _clauses(found.not_searched)
    loaded = found.loaded
    noun = "requirements manifest" if len(loaded) == 1 else "requirements manifests"
    listed = "; ".join(
        f"{path} ({len(m.requirements)} requirements)" for path, m in loaded
    )
    detail = f"{len(loaded)} {noun}: {listed}"
    warned = [(path, w) for path, m in loaded for w in m.warnings]
    if warned:
        path, first = warned[0]
        detail += (
            f" — {len(warned)} validation warnings, the first: "
            f"{path}: {_first_line(first)}"
        )
    return ManifestsRead(True, detail + closed, whole=not found.warnings)


def no_requirement_reading(
    ctx: Any, protocol: str | None, found: FoundManifests
) -> ManifestsRead:
    """Say why the manifests that were found give no requirement.

    Args:
        ctx: A tool context; its ``root`` holds ``protocol-testing/``.
        protocol: A directory directly under ``protocol-testing/``, or None for the
            workspace, every protocol's.
        found: What the search for its manifests gave: no requirement.

    Returns:
        What the manifests say.
    """
    left_out = _manifests_left_out(ctx, protocol)
    if left_out is not None:
        return left_out
    not_searched = [*found.not_searched, *_excluded_that_may_hold_one(ctx, protocol)]
    where = f"under protocol-testing/{protocol}/" if protocol else "in the workspace"
    detail = f"No requirements manifest {where}"
    if found.loaded or not protocol:
        detail += " lists a requirement"
    if found.loaded:
        detail += ": " + "; ".join(
            f"{path}: "
            + _first_line(manifest_fault(m) or next(iter(m.warnings), _LISTS_NONE))
            for path, m in found.loaded
        )
    return ManifestsRead(
        False,
        detail + _clauses(not_searched),
        whole=not (found.warnings or not_searched),
    )


def _excluded_that_may_hold_one(ctx: Any, protocol: str | None) -> list[str]:
    """Say of each excluded folder that may hold a manifest why it is not searched.

    A protocol's own folder may, whatever is there; one further down does when a
    manifest lies in it, or when it cannot be listed or looked at. Not so a link there,
    nor a folder below one: no search follows it.

    Args:
        ctx: The tool context.
        protocol: The protocol that is asked for, its own folder searched, or None for
            the workspace.

    Returns:
        :func:`folder_not_searched` of each.
    """
    from ivy_lsp.core.workspace.context import protocol_directories

    top = f"protocol-testing/{protocol}" if protocol else "protocol-testing"
    whole = folder_not_searched(ctx, top)
    if whole is not None:
        return [whole]
    folders = []
    if not protocol:
        folders = [
            f"{top}/{os.path.basename(path)}" for path in protocol_directories(ctx.root)
        ]
        if not os.path.isdir(os.path.join(ctx.root, top)):
            top = ""  # The search is then of the whole root.
    real_root = os.path.realpath(ctx.root)
    for place in paths_in_one_form(excluded_folders(ctx), ctx.root):
        path = os.path.normpath(os.path.join(real_root, place))
        parts = place.split(os.sep)
        further_down = range(3 if top else 1, len(parts) + 1)
        if (
            is_excluded_path(path, [os.path.join(real_root, top).rstrip(os.sep)])
            and folder_not_searched(ctx, os.path.dirname(place)) is None
            # In another letter case it excludes nothing.
            and listed_folder(real_root, path) == path
            and not any(
                os.path.islink(os.path.join(real_root, *parts[:n]))
                for n in further_down
            )
            and _may_hold_a_manifest(path)
        ):
            folders.append(place)
    clauses = (folder_not_searched(ctx, folder) for folder in dict.fromkeys(folders))
    return [clause for clause in clauses if clause is not None]


def _may_hold_a_manifest(path: str) -> bool:
    """Whether a manifest lies in *path*, or a folder there keeps that from view.

    find_manifests reads a folder as a workspace: of one that has a protocol-testing/
    it would search that alone.
    """
    unread: list[OSError] = []
    if any(
        name.endswith(MANIFEST_NAME_END)
        for _folder, names in searched_folders(path, (), unread.append)
        for name in names
    ):
        return True
    # A file holds none, nor does what is not there.
    none_there = (FileNotFoundError, NotADirectoryError)
    return any(not isinstance(error, none_there) for error in unread)


def _manifests_left_out(ctx: Any, protocol: str | None) -> ManifestsRead | None:
    """What is said when no search reads the protocol's own folder, else None."""
    if not protocol:
        return None
    left_out = folder_not_searched(ctx, f"protocol-testing/{protocol}")
    if left_out is None:
        return None
    detail = f"No requirements manifest is read: {left_out}"
    return ManifestsRead(False, detail, whole=False)


def _clauses(notes: Iterable[str]) -> str:
    """Append notes to a text that has no full stop of its own."""
    return "".join(f". {note.rstrip('.')}" for note in notes)


def _first_line(text: str) -> str:
    """Return *text* up to its first newline (a YAML parse error spans several)."""
    return text.partition("\n")[0]


@dataclass(frozen=True)
class ScopeRead:
    """How a coverage call's scope was read, and which files the reading holds.

    Attributes:
        reading: The reply's ``scope_reading``, ``{path, read_as, files}``.
        holds: Whether an item's own absolute file is among the files read, or
            None for the whole model. What a view shows; what a coverage
            reading credits is :meth:`keep`'s.
        workspace_files: The absolute workspace files the reading holds (see
            :func:`workspace_members`): the discovered files outside
            ``exclude_paths`` for the whole model, those beneath a directory or
            a protocol's folder, the workspace files of a test scope -- never
            its standard-library files, which ``reading["files"]`` still
            counts -- and the one file read, a workspace file (any other is
            refused).
    """

    reading: dict
    holds: Callable[[str], bool] | None
    workspace_files: tuple[str, ...] = ()

    @property
    def is_test_scope(self) -> bool:
        """Whether the path was read as a test's test scope."""
        return self.reading["read_as"] == "test_scope"

    @property
    def is_protocol(self) -> bool:
        """Whether the call named no path and a protocol's folder was read."""
        read_as: str = self.reading["read_as"]
        return read_as == "protocol"

    @property
    def is_whole_model(self) -> bool:
        """Whether the call named no path and no protocol with a folder."""
        read_as: str = self.reading["read_as"]
        return read_as == "whole_model"

    def keep(self, items: list) -> list:
        """Keep the items whose file is one of the workspace files the reading counts.

        Credit follows the count: an item from any other file -- a file
        outside every layer that an open analysed, a standard-library file, a
        file under an excluded path -- is never credited. Files are compared
        by real path.

        Args:
            items: The items to keep or drop, each naming its absolute file
                in ``file``.

        Returns:
            A new list of the kept items, in their order.
        """
        counted = {os.path.realpath(f) for f in self.workspace_files}
        real: dict[str, str] = {}
        kept = []
        for item in items:
            if not item.file:
                continue
            if item.file not in real:
                real[item.file] = os.path.realpath(item.file)
            if real[item.file] in counted:
                kept.append(item)
        return kept


def placed_scope_or_error(
    ctx: Any, relative_path: str, tool: str
) -> tuple[str | None, dict | None]:
    """Place the path of a scope reading, before anything reads the scope.

    Args:
        ctx: A tool context with ``root`` and ``validate_path``.
        relative_path: The path to read, relative to the workspace root.
        tool: The calling tool's bare name, for the refusal's outcome.

    Returns:
        ``(absolute path, None)`` for a file or a directory; else ``(None, error
        reply)`` for a path that fails validation or names nothing.
    """
    abs_path, err = validated_path_or_error(ctx, relative_path, tool)
    if err is not None:
        return None, err
    assert abs_path is not None
    if not (os.path.isdir(abs_path) or os.path.isfile(abs_path)):
        return None, _names_no_file(ctx.root, relative_path, tool)
    return abs_path, None


async def read_scope(
    relative_path: str | None,
    *,
    ctx: Any,
    tool: str,
    protocol: str | None = None,
) -> ScopeRead | dict:
    """Read ``relative_path`` as the scope a coverage reply answers for.

    One parameter, read one of three ways, tried in that order:

    * a **directory** -- everything beneath it;
    * a **file the requirement graph holds a test scope for** (a test entry
      point or a verification harness) -- the files of its test scope;
    * any other file -- that file alone.

    With no path, a call whose protocol (named or inferred) has a folder under
    ``protocol-testing/`` reads that folder as a directory is read, so its tags
    are the only ones checked against that protocol's manifests; with neither,
    the whole model is read. A path, when given, decides the files alone. A
    protocol's folder that leads out of the workspace is refused, ERROR
    ``invalid_argument``, as such a path is.

    A path placed and named as a test that holds no test scope is refused
    rather than read as one file: one file of a test answers a narrower
    question than the test does, and nothing in the counts would say so. The
    refusal is ERROR ``no_test_scope`` and names its cause -- a graph that holds
    no test scopes at all (the MCP process's fallback graph has no
    ``get_test_scope``), or a graph that does not hold this test. While there is
    no graph to read, the answer is the graph's own not-ready one
    (:func:`req_graph_unavailable`): INCOMPLETE ``still_computing`` while it
    builds, ERROR ``model_not_ready`` once its build failed.

    Two more refusals keep a reading from passing vacuously: a path that
    names no file (nothing there, and not a directory) is ERROR
    ``file_not_found``, naming each place looked at; a file that is no
    workspace file (not an ``.ivy``, under an excluded path, or outside every
    layer's include paths) is ERROR ``no_files_matched``, naming which.

    This used to be two parameters, ``test_file`` and ``relative_path``, with the
    former documented as winning when both were set. That precedence was real for
    only two of the four calling modes: one dropped ``relative_path`` and another
    dropped ``test_file``, both silently, so the documented rule was false half
    the time. Merging them removes the precedence question rather than answering
    it, and loses no behaviour -- each of the three cases above was reachable
    before, just under two different names.

    Args:
        relative_path: The path to read, relative to the workspace root, or
            None for a protocol's folder or the whole model.
        ctx: A tool context with ``root``, ``validate_path``,
            ``get_req_graph_status``, ``get_req_graph_or_none`` and
            ``find_ivy_files``.
        tool: The calling tool's bare name, for the refusal's outcome.
        protocol: The call's effective protocol, or None; read only when no
            path is given.

    Returns:
        A :class:`ScopeRead`, whose ``reading`` is ``{path, read_as, files}``:
        ``path`` as given (the folder's, ``protocol-testing/<protocol>``, for a
        protocol's folder; None for the whole model), ``read_as`` one of
        ``test_scope``, ``directory``, ``file``, ``protocol`` and
        ``whole_model``, and ``files`` the count of what was read -- the test
        scope's files, 1 for one file, the discovered ``.ivy`` files beneath a
        directory or a protocol's folder or in the whole model. Or an
        error reply carrying its outcome: a path that fails validation, the
        refusal, or the graph's not-ready answer.
    """
    if not relative_path:
        folder = protocol_folder(ctx.root, protocol)
        if folder is not None:
            try:
                abs_folder = ctx.validate_path(folder)
            except ValueError:
                real = os.path.realpath(os.path.join(ctx.root, folder))
                return invalid_argument(
                    tool,
                    f"{folder} leads out of the workspace, to {real}, and this "
                    "reading of one protocol takes no folder outside it.",
                )
            return _read_beneath(ctx, folder, abs_folder, "protocol")
        discovered = tuple(path for _, path in _discovered_honouring_exclude_paths(ctx))
        return ScopeRead(
            _scope_reading(None, "whole_model", len(discovered)), None, discovered
        )

    abs_path, err = placed_scope_or_error(ctx, relative_path, tool)
    if err is not None:
        return err
    assert abs_path is not None

    if os.path.isdir(abs_path):
        return _read_beneath(ctx, relative_path, abs_path, "directory")

    graph, graph_status = await read_req_graph(ctx, wait_for_deep_index=True)
    get_test_scope = getattr(graph, "get_test_scope", None)
    scope = get_test_scope(abs_path) if get_test_scope is not None else None
    if scope is not None:
        closure = scope.include_closure
        return ScopeRead(
            _scope_reading(relative_path, "test_scope", len(closure)),
            closure.__contains__,
            workspace_members(ctx, sorted(closure)),
        )

    from ivy_lsp.core.indexer.scope_manager import placed_as_test_in_workspace

    if placed_as_test_in_workspace(ctx.root, abs_path):
        if graph is None:
            return req_graph_unavailable(
                graph_status,
                tool,
                f"The test scope of {relative_path}, which is placed and named as "
                "a test, could not be read, and it is not read as one file.",
            )
        return _no_test_scope(tool, relative_path, _missing_test_scope_cause(graph))
    # A verification harness is not placed as a test, yet it has a test scope:
    # while the deep index re-reads it, it is refused as a test is.
    if graph is None and _deep_index_rereads(ctx, abs_path):
        return req_graph_unavailable(
            graph_status,
            tool,
            f"The test scope of {relative_path}, which the deep index is "
            "re-reading, could not be read, and it is not read as one file.",
        )

    members = workspace_members(ctx, [abs_path])
    if not members:
        return _no_workspace_file(ctx, relative_path, abs_path, tool)
    return ScopeRead(
        _scope_reading(relative_path, "file", 1),
        lambda f: f == abs_path,
        members,
    )


def no_workspace_file_cause(ctx: Any, abs_path: str) -> str:
    """Say why an existing ``.ivy`` file is no workspace file.

    Args:
        ctx: A tool context, its ``include_resolver`` optional.
        abs_path: The file, which no walk of the workspace's files lists.

    Returns:
        ``"it lies under the excluded path <path>"`` when an excluded folder
        keeps it out of the walk, else ``"it lies outside every layer's include
        paths"`` (``"the workspace's include paths"`` when the workspace has no
        layers).
    """
    resolver = getattr(ctx, "include_resolver", None)
    excluded_by = getattr(resolver, "excluded_by", None)
    excluded = excluded_by(abs_path) if excluded_by is not None else None
    if excluded:
        return f"it lies under the excluded path {excluded}"
    if getattr(resolver, "has_layers", False):
        return "it lies outside every layer's include paths"
    return "it lies outside the workspace's include paths"


def _no_workspace_file(ctx: Any, relative_path: str, abs_path: str, tool: str) -> dict:
    """Refuse a coverage reading of an existing file that is no workspace file.

    No pass analyses such a file and no reading counts it, so a reading of it
    would pass vacuously.

    Returns:
        An ``error_response`` typed ERROR ``no_files_matched``, its detail
        naming why the file is no workspace file.
    """
    if not abs_path.endswith(".ivy"):
        head = f"{relative_path} is not an .ivy file, so no workspace file"
    else:
        cause = no_workspace_file_cause(ctx, abs_path)
        head = f"{relative_path} is no workspace file: {cause}"
    detail = f"{head}, so a coverage reading of it would pass vacuously."
    return _typed(error_response(detail), tool, _outcome.ERROR, "no_files_matched")


def _scope_reading(path: str | None, read_as: str, files: int) -> dict:
    """A coverage reply's ``scope_reading``: what was read, as what, how many files."""
    return {"path": path, "read_as": read_as, "files": files}


def _read_beneath(ctx: Any, path: str, abs_dir: str, read_as: str) -> ScopeRead:
    """Read the discovered files beneath a folder, as a directory or a protocol's.

    Args:
        ctx: A tool context, as :func:`_discovered_beneath` takes.
        path: The folder as the reading names it, relative to the root.
        abs_dir: The folder's absolute path.
        read_as: ``directory`` or ``protocol``.

    Returns:
        The reading, holding every file beneath the folder.
    """
    prefix = abs_dir.rstrip(os.sep) + os.sep
    beneath = tuple(_discovered_beneath(ctx, abs_dir))
    return ScopeRead(
        _scope_reading(path, read_as, len(beneath)),
        lambda f: f.startswith(prefix),
        beneath,
    )


def _discovered_beneath(ctx: Any, abs_dir: str) -> list[str]:
    """List the discovered ``.ivy`` files beneath *abs_dir*, as absolute paths.

    Args:
        ctx: A tool context, as :func:`files_honouring_exclude_paths` takes.
        abs_dir: An absolute directory under the workspace root.

    Returns:
        The files :func:`files_honouring_exclude_paths` lists that lie beneath
        it, in discovery order.
    """
    rel = place_in_workspace(abs_dir, os.path.realpath(ctx.root))
    prefix = rel.rstrip(os.sep) + os.sep
    return [
        path
        for f, path in _discovered_honouring_exclude_paths(ctx)
        if f.startswith(prefix)
    ]


def _missing_test_scope_cause(graph: Any) -> str:
    """Name why a requirement graph holds no test scope for a placed test.

    Args:
        graph: The requirement graph the context's read returned.

    Returns:
        One of the two causes, in words.
    """
    list_test_files = getattr(graph, "list_test_files", None)
    if not hasattr(graph, "get_test_scope") or not (
        callable(list_test_files) and list_test_files()
    ):
        return "the requirement graph holds no test scopes at all"
    return (
        "the requirement graph does not hold this test (it is not indexed, or no "
        "such file exists, or no file its includes reach has exports)"
    )


def _no_test_scope(tool: str, relative_path: str, cause: str) -> dict:
    """Refuse a path placed and named as a test that holds no test scope.

    Args:
        tool: The calling tool's bare name.
        relative_path: The path as the caller gave it.
        cause: Why the graph holds no test scope for it.

    Returns:
        An ``error_response`` carrying an explicit ERROR ``no_test_scope``
        outcome whose detail is the message.
    """
    detail = (
        f"{relative_path} is placed and named as a test, but has no test scope: "
        f"{cause}. It is refused rather than read as one file."
    )
    response = error_response(detail)
    response["outcome"] = _outcome.make(
        tool, _outcome.ERROR, reason="no_test_scope", detail=detail
    )
    _outcome.validate(response["outcome"])
    return response
