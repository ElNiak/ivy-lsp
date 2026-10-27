"""Shared helpers for MCP tool implementations."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable

from ivy_lsp.core.indexer.include_resolver import is_excluded_path
from ivy_lsp.core.patterns import INCLUDE_RE
from ivy_lsp.mcp import outcome as _outcome
from ivy_lsp.mcp.tools import error_response, queued_waiting_for

logger = logging.getLogger(__name__)


def validated_path_or_error(ctx: Any, path: str) -> tuple[str | None, dict | None]:
    """Validate a path against the workspace root.

    Returns ``(abs_path, None)`` on success, or ``(None, error_dict)``
    when validation fails.
    """
    try:
        return ctx.validate_path(path), None
    except ValueError as exc:
        return None, error_response(str(exc))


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


def validated_identifier_or_error(argument: str, value: str | None) -> dict | None:
    """Refuse a value that is not a protocol identifier, as an ``error_response``.

    Args:
        argument: The tool argument's name.
        value: The value to check.

    Returns:
        ``None`` for an identifier, else an ``error_response`` naming *argument*.
    """
    problem = identifier_problem(argument, value)
    return None if problem is None else error_response(problem)


def existing_protocol_dir_or_error(
    root: str, protocol: str
) -> tuple[str | None, dict | None]:
    """Resolve an explicit ``protocol`` to its directory under ``protocol-testing/``.

    Args:
        root: The workspace root.
        protocol: An explicit protocol name.

    Returns:
        ``(directory, None)``, or ``(None, error_response)`` naming ``protocol``
        when it is not a bare identifier or names no directory.
    """
    err = validated_identifier_or_error("protocol", protocol)
    if err is not None:
        return None, err
    proto_dir = os.path.join(root, "protocol-testing", protocol)
    if not os.path.isdir(proto_dir):
        return None, error_response(
            f"Invalid 'protocol': it names no directory under protocol-testing/ "
            f"({protocol!r})."
        )
    return proto_dir, None


def root_relative(root: str, path: str) -> str:
    """Return *path* relative to *root*; a path that is already relative is untouched.

    Standalone discovery returns workspace-relative paths and sidecar discovery
    returns absolute ones, so a caller that compares against a
    ``protocol-testing/...`` prefix normalises through this first.

    Args:
        root: The workspace root.
        path: A discovered ``.ivy`` path, absolute or root-relative.

    Returns:
        The root-relative path.
    """
    return os.path.relpath(path, root) if os.path.isabs(path) else path


def files_honouring_exclude_paths(ctx: Any) -> list[str]:
    """List the discovered ``.ivy`` files, root-relative, minus ``exclude_paths``.

    The one basis behind ``ivy_status(health).workspace_files`` and every
    ``protocols[*].files`` count. Standalone discovery excludes by directory
    basename only, so a path-shaped exclude (``protocol-testing/apt/x``) never
    applies to it; this filters them with the resolver's own prefix rule.

    Args:
        ctx: A tool context with ``root``, ``find_ivy_files`` and, optionally,
            ``get_exclude_paths`` (a context without it excludes nothing).

    Returns:
        Root-relative paths of the discovered files outside every excluded path.
    """
    return [rel for rel, _ in _discovered_honouring_exclude_paths(ctx)]


def _discovered_honouring_exclude_paths(ctx: Any) -> list[tuple[str, str]]:
    """Pair each discovered file outside ``exclude_paths`` with its absolute path.

    Args:
        ctx: A tool context, as :func:`files_honouring_exclude_paths` takes.

    Returns:
        ``(root-relative, absolute)`` pairs in discovery order. The absolute
        path is discovery's own when it is absolute (sidecar discovery), else
        the root-relative one joined to the root (standalone discovery).
    """
    getter = getattr(ctx, "get_exclude_paths", None)
    excludes = tuple(getter()) if callable(getter) else ()
    pairs = []
    for path in ctx.find_ivy_files(ctx.root):
        rel = root_relative(ctx.root, path)
        if not is_excluded_path(rel, excludes):
            absolute = path if os.path.isabs(path) else os.path.join(ctx.root, path)
            pairs.append((rel, absolute))
    return pairs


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
    computed result: every check over zero files would pass vacuously.

    Args:
        ctx: A tool context with ``root``, ``find_ivy_files`` and, optionally,
            ``discovery_filtered_to_active`` (a context without it is taken as
            unfiltered).
        tool: The calling tool's bare name, for the outcome.
        protocol: A protocol identifier, already validated.

    Returns:
        ``(root_relative_files, None)``, or ``([], error_response)`` carrying an
        explicit ERROR outcome naming the root, the pattern, discovery's count
        and, when discovery was narrowed to the active workspace, that filter.
    """
    discovered = ctx.find_ivy_files(ctx.root)
    pattern = f"protocol-testing/{protocol}/"
    files = [
        rel
        for rel in (root_relative(ctx.root, f) for f in discovered)
        if rel.startswith(pattern)
    ]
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
    response = error_response(detail)
    response["outcome"] = _outcome.make(
        tool, _outcome.ERROR, reason="no_files_matched", detail=detail
    )
    _outcome.validate(response["outcome"])
    return [], response


def build_viz_params(
    ctx: Any,
    *,
    file_path: str | None = None,
    test_file: str | None = None,
    protocol: str | None = None,
    tool: str = "unknown",
) -> tuple[dict[str, Any], dict | None]:
    """Build a params dict for visualization/quality handlers.

    Validates path arguments and adds protocol filter. A ``file_path`` that
    names no file -- nothing at either place it is looked for, or a
    directory -- is refused ERROR ``file_not_found``: the handlers keep only
    the items whose own file is that file, so such a call could only come
    back empty.

    Args:
        ctx: A tool context with ``root`` and ``validate_path``.
        file_path: A file whose own items the handler keeps, relative to the
            workspace root or to its ``protocol-testing/``.
        test_file: A test whose include closure scopes the view.
        protocol: A protocol name; the handler keeps the items under it.
        tool: The calling tool's bare name, for the refusal's outcome.

    Returns:
        ``(params, None)`` on success, or ``(params, error_dict)`` on the
        first validation failure.
    """
    params: dict[str, Any] = {}
    if file_path:
        abs_path, err = validated_path_or_error(ctx, file_path)
        if err:
            return params, err
        if not os.path.isfile(abs_path):
            return params, _names_no_file(ctx.root, file_path, tool)
        params["filePath"] = abs_path
    if test_file:
        abs_path, err = validated_path_or_error(ctx, test_file)
        if err:
            return params, err
        params["testFile"] = abs_path
    if protocol:
        params["protocolFilter"] = f"protocol-testing/{protocol}/"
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
        An ``error_response`` typed ERROR ``file_not_found``, its detail the
        message.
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
    return _typed(error_response(detail), tool, _outcome.ERROR, "file_not_found")


def _what_is_at(path: str) -> str:
    """Say what is at *path*, for a refusal: nothing, a directory, or another non-file."""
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
    merely still building as ERROR/internal_error -- ``fix_environment`` for a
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
                    "The model is being built. A protocol without a usable stored index "
                    "is rebuilt from its source files, which takes seconds for a small "
                    "protocol and can take more than ten minutes for the largest. "
                    "Try again shortly."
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

    Returns when ``ctx.get_stored_index_load()`` no longer reads loading, or
    after ``STORED_INDEX_LOAD_WAIT_SECONDS``, whichever comes first. A context
    with no such reader never waits. Never blocks the event loop.

    Args:
        ctx: Workspace context, normally exposing ``get_stored_index_load()``.
    """
    import asyncio
    import time

    from ivy_lsp.mcp import server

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
        to read (an exception, a refused process pool or a stop); otherwise None.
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
    """Return the requirement graph by its build's status, as :func:`read_req_graph` reads it.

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
    """Whether a requirement graph's status says waiting can help: not built, queued or building."""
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
        if idx + 1 < len(parts):
            return parts[idx + 1]
    except ValueError:
        pass
    # Fallback: first path component, but only if it's a known protocol
    # to avoid returning nonsense like "tests" or "src".
    if parts and parts[0] in _KNOWN_PROTOCOLS:
        return parts[0]
    return None


def resolve_effective_protocol(
    protocol: str | None,
    test_file: str | None,
    workspace_ctx: Any | None = None,
) -> str | None:
    """Return the effective protocol, inferring from test_file or workspace.

    Resolution order:
    1. Explicit ``protocol`` parameter
    2. Inferred from ``test_file`` path
    3. Inferred from ``workspace_ctx`` when exactly one protocol is indexed
    """
    if protocol:
        return protocol
    if test_file:
        inferred = infer_protocol_from_path(test_file)
        if inferred:
            return inferred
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


def load_requirements_from_manifests(root: str, protocol: str | None = None) -> list:
    """Load requirements from all manifest files in a workspace root."""
    from ivy_lsp.core.semantic.rfc_annotations import (
        find_manifests,
        load_requirement_manifest,
    )

    reqs: list = []
    for path in find_manifests(root, protocol=protocol):
        reqs.extend(load_requirement_manifest(path).values())
    return reqs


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


def requirements_manifest_reading(root: str, protocol: str) -> tuple[bool, str]:
    """Say whether a protocol has a requirements manifest that lists a requirement.

    Every ``*_requirements.yaml`` under ``protocol-testing/<protocol>/`` is read
    with ``load_manifest_with_metadata``, the reader coverage credits
    requirements from. A manifest that lists a requirement counts even when it
    carries validation warnings; the first warning is named. A warning is
    quoted by its first line only.

    The caller must have refused a protocol with no directory first: for a
    missing directory, ``find_manifests`` searches every protocol's.

    Args:
        root: The workspace root that holds ``protocol-testing/``.
        protocol: A directory directly under ``protocol-testing/``.

    Returns:
        ``(found, detail)``: whether any manifest lists a requirement, and a
        detail naming each manifest by its root-relative path with its
        requirement count, or saying why none counts.
    """
    from ivy_lsp.core.semantic.rfc_annotations import (
        find_manifests,
        load_manifest_with_metadata,
    )

    loaded = [
        (root_relative(root, path), load_manifest_with_metadata(path))
        for path in find_manifests(root, protocol=protocol)
    ]
    folder = f"protocol-testing/{protocol}/"
    if not loaded:
        return False, f"No requirements manifest under {folder}"
    if not any(m.requirements for _, m in loaded):
        reasons = "; ".join(
            f"{path}: "
            + (_first_line(m.warnings[0]) if m.warnings else "no requirement listed")
            for path, m in loaded
        )
        return False, (
            f"No requirements manifest under {folder} lists a requirement: {reasons}"
        )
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
    return True, detail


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
    the whole model is read. A path, when given, decides the files alone.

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
        ``error_response`` dict: a path that fails validation, the refusal, or
        the graph's not-ready answer, the last two carrying their outcome.
    """
    if not relative_path:
        folder = protocol_folder(ctx.root, protocol)
        if folder is not None:
            return _read_beneath(ctx, folder, ctx.validate_path(folder), "protocol")
        discovered = tuple(path for _, path in _discovered_honouring_exclude_paths(ctx))
        return ScopeRead(
            _scope_reading(None, "whole_model", len(discovered)), None, discovered
        )

    try:
        abs_path = ctx.validate_path(relative_path)
    except ValueError as exc:
        return error_response(str(exc))

    if os.path.isdir(abs_path):
        return _read_beneath(ctx, relative_path, abs_path, "directory")

    if not os.path.isfile(abs_path):
        return _names_no_file(ctx.root, relative_path, tool)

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
    """The ``scope_reading`` a coverage reply names: what was read, as what, how many files."""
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
    rel = os.path.relpath(abs_dir, os.path.realpath(ctx.root))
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
