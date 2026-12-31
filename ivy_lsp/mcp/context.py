"""ToolContext dataclass and path/structural-lint helpers.

Extracted from ``ivy_lsp.mcp.server`` (Phase 5a) so that the context
object can be imported without pulling in the full MCP server machinery.
"""

from __future__ import annotations

import concurrent.futures
import functools
import os
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, NamedTuple, Sequence

from ivy_lsp.core.structural_lint import (
    check_commented_out_requires,
    check_duplicate_includes,
    check_duplicate_tags,
    check_lowercase_params,
)
from ivy_lsp.core.structural_lint import (
    check_structural_issues as _check_structural_issues_core,
)
from ivy_lsp.core.structural_lint import (
    check_totality_over_uninterpreted_sort,
    check_unresolved_includes_raw,
)
from ivy_lsp.core.workspace.detection import (
    detect_ivy_workspace,
    workspace_exclude_paths,
)
from ivy_lsp.infra.config import get_config
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.utils.basename_cache import BasenameCache
from ivy_lsp.infra.utils.folder_exclusion import paths_in_one_form
from ivy_lsp.infra.utils.linked_folders import named_by_place

logger = get_logger(__name__)

# Held while a sidecar looks for, or builds, its compile manager, so two first
# calls at once build one.
_SIDECAR_COMPILE_MANAGER_LOCK = threading.Lock()


class BuildGenerations(NamedTuple):
    """What a context's builds date a kept answer by.

    Attributes:
        counters: What a run must not see move between its start and its
            finish, or it keeps nothing: something other than the run itself
            replaced what it read.
        held: What dates the kept answer only: a run's own first build flips
            it, so it is left out of that comparison.
    """

    counters: tuple
    held: tuple = ()


def version_of(value: Any) -> Any:
    """Return a semantic model's or requirement graph's mutation counter.

    A part of a context's build generations (``ToolContext.build_generations``).

    Args:
        value: The model or the graph, or None when none is held.

    Returns:
        Its ``version``; None when none is held or the value keeps none, which
        a context cannot date by: no evidence is never evidence that nothing
        changed.
    """
    return getattr(value, "version", None)


class NoWorkspaceIndex(Exception):
    """The Language Server has no indexer yet: its sidecar builds no compile manager."""


def _validate_path(root: str, relative_path: str) -> str:
    """Resolve *relative_path* under *root*, rejecting traversal escapes.

    Falls back to protocol-testing/ prefix if direct path doesn't exist.
    """
    abs_path = os.path.realpath(os.path.join(root, relative_path))
    real_root = os.path.realpath(root)
    if not abs_path.startswith(real_root + os.sep) and abs_path != real_root:
        raise ValueError(f"Path escapes workspace root: {relative_path}")

    # C1: If file doesn't exist, try with protocol-testing/ prefix
    if not os.path.exists(abs_path):
        alt = os.path.realpath(os.path.join(root, "protocol-testing", relative_path))
        if alt.startswith(real_root + os.sep) and os.path.exists(alt):
            return alt

    return abs_path


def _check_structural_issues(
    source: str,
    filepath: str,
    resolve_callback: Callable[[str, str], str | None] | None,
    resolver: Any = None,
) -> list[dict[str, Any]]:
    """Fast structural checks without full parsing.

    Returns MCP-compatible dicts so callers using ``d.get("code")`` or
    ``d["severity"]`` continue to work at the MCP boundary.

    Args:
        source: The Ivy source text.
        filepath: Absolute path of the file being checked.
        resolve_callback: The include resolver's own ``resolve``, which the
            include check runs through. ``None`` means the caller skips the
            include check explicitly (no resolver exists); it is required so
            that skipping is never an accident of an omitted argument.
        resolver: The include resolver, asked for the names of the workspace's
            and the library's modules only to suggest a near-miss correction
            for an include that it could not answer. None suggests none.

    Returns:
        MCP diagnostic dicts; no unresolved-include diagnostic when
        ``resolve_callback`` is ``None``.
    """
    # Core checks return IvyDiagnostic; convert to MCP dict at this boundary.
    diags: list[dict[str, Any]] = [
        d.to_mcp_dict() for d in _check_structural_issues_core(source, filepath)
    ]
    if resolve_callback is not None:
        names = {}
        if resolver is not None:
            names["workspace_modules"] = resolver.workspace_modules
            names["library_modules"] = resolver.stdlib_modules
        diags.extend(
            d.to_mcp_dict()
            for d in check_unresolved_includes_raw(
                source, filepath, resolve_callback, **names
            )
        )
    diags.extend(d.to_mcp_dict() for d in check_duplicate_includes(source, filepath))
    diags.extend(d.to_mcp_dict() for d in check_duplicate_tags(source, filepath))
    diags.extend(
        d.to_mcp_dict() for d in check_commented_out_requires(source, filepath)
    )
    diags.extend(d.to_mcp_dict() for d in check_lowercase_params(source, filepath))
    diags.extend(
        d.to_mcp_dict()
        for d in check_totality_over_uninterpreted_sort(source, filepath)
    )
    return diags


class _StagingDirDescriptor:
    """Descriptor that reads staging_dir live from the include resolver.

    When accessed, checks (in order):
    1. The live ``staging_dir`` from the include resolver (via
       ``include_resolver`` descriptor or ``_lsp_server_ref``).
    2. A directly assigned snapshot (set via ``ctx.staging_dir = val``).
    3. None.

    This ensures the sidecar picks up rebuilt staging directories after
    workspace switches or ``ivy_index`` runs.
    """

    def __set_name__(self, owner: type, name: str) -> None:
        self._attr = f"_{name}_snapshot"

    def __get__(self, obj: Any, objtype: type | None = None) -> Any:
        if obj is None:
            return self
        resolver = None
        direct_resolver = getattr(obj, "_include_resolver_value", None)
        if direct_resolver is not None:
            resolver = direct_resolver
        else:
            server = getattr(obj, "_lsp_server_ref", None)
            if server is not None:
                indexer = getattr(server, "indexer", None)
                if indexer is not None:
                    resolver = getattr(indexer, "resolver", None)
        if resolver is not None:
            live = getattr(resolver, "staging_dir", None)
            if live is not None:
                return live
        return getattr(obj, self._attr, None)

    def __set__(self, obj: Any, value: Any) -> None:
        if isinstance(value, _StagingDirDescriptor):
            value = None
        setattr(obj, self._attr, value)


class _IncludeResolverDescriptor:
    """Descriptor that provides lazy resolution for include_resolver.

    When accessed, checks (in order):
    1. A directly assigned resolver (set via ``ctx.include_resolver = r``).
    2. The live resolver from an LSP server reference (``ctx._lsp_server_ref``).
    3. None.

    This allows the sidecar's ToolContext to pick up the LSP indexer's
    resolver even when the indexer initializes after the sidecar starts.
    """

    def __set_name__(self, owner: type, name: str) -> None:
        self._attr = f"_{name}_value"

    def __get__(self, obj: Any, objtype: type | None = None) -> Any:
        if obj is None:
            return self
        direct = getattr(obj, self._attr, None)
        if direct is not None:
            return direct
        server = getattr(obj, "_lsp_server_ref", None)
        if server is not None:
            indexer = getattr(server, "indexer", None)
            if indexer is not None:
                return getattr(indexer, "resolver", None)
        return None

    def __set__(self, obj: Any, value: Any) -> None:
        if isinstance(value, _IncludeResolverDescriptor):
            value = None
        setattr(obj, self._attr, value)


class _WorkspaceGroupsDescriptor:
    """Descriptor that provides lazy resolution for workspace_groups.

    When accessed, checks (in order):
    1. Directly assigned groups (set via ``ctx.workspace_groups = groups``).
    2. The groups of the workspace that the LSP server of the context found
       (``ctx._lsp_server_ref``).
    3. An empty dict.

    This allows the sidecar's ToolContext to give the server's groups although
    the server finds its workspace after the sidecar starts.
    """

    def __set_name__(self, owner: type, name: str) -> None:
        self._attr = f"_{name}_value"

    def __get__(self, obj: Any, objtype: type | None = None) -> Any:
        if obj is None:
            return self
        direct = getattr(obj, self._attr, None)
        if direct is not None:
            return direct
        server = getattr(obj, "_lsp_server_ref", None)
        found = getattr(server, "workspace_context", None)
        if found is None:
            return {}
        return dict(found.workspace_config.workspace_groups)

    def __set__(self, obj: Any, value: Any) -> None:
        if isinstance(value, _WorkspaceGroupsDescriptor):
            value = None
        setattr(obj, self._attr, value)


@dataclass
class ToolContext:
    """Shared context passed to every tool registration module.

    Holds workspace state, lazy builders, and helper methods that were
    previously closure-captured inside ``start_mcp()``.
    """

    root: str
    staging_dir: str | None = _StagingDirDescriptor()  # type: ignore[assignment]

    # Callable helpers — assigned after construction inside start_mcp()
    # Takes the root to walk, as every caller passes it; finds nothing.
    find_ivy_files: Callable[..., list[str]] = field(default=lambda _root=None: [])
    get_model: Callable[..., Any] = field(default=lambda: None)
    get_model_or_none: Callable[..., Any] = field(default=lambda: None)
    get_model_status: Callable[..., dict] = field(
        default=lambda: {"state": "not_built"}
    )
    get_req_graph_or_none: Callable[..., Any] = field(default=lambda timeout=0.0: None)
    # The requirement graph's build status, read as get_model_status is for the model.
    get_req_graph_status: Callable[..., dict] = field(
        default=lambda: {"state": "not_built"}
    )
    # The Language Server's current run of the deep index, a ``DeepIndexWindow``,
    # or None when it has none. Only a Language Server's sidecar has one
    # (from_lsp_server): the stdio MCP process builds its graph whole and never
    # runs a deep index, so the readers that wait for one never wait there.
    get_deep_index_window: Callable[[], Any] = field(default=lambda: None)
    make_viz_server_proxy: Callable[..., Any] = field(default=lambda: None)
    get_basename_cache: Callable[..., dict[str, list[str]]] = field(default=lambda: {})
    make_resolve_callback: Callable[..., Any] = field(default=lambda: None)
    include_resolver: Any = _IncludeResolverDescriptor()  # type: ignore[assignment]
    _basename_cache_invalidate: Callable[[], None] = field(default=lambda: None)
    invalidate_caches: Callable[[], None] = field(default=lambda: None)
    # Brings the workspace-file list to the disk before a tool body runs (the
    # tool-call wrapper calls it): a look at the folders the last walk read,
    # and a re-read of the list only when one moved. An MCP process looks at the
    # manifests of its stored indexes too, and loads the indexes again when one
    # is another (McpServerState.follow_workspace_files). Each route wires its own
    # (build_tool_context, from_lsp_server); a context with none checks nothing.
    follow_workspace_files: Callable[[], None] = field(default=lambda: None)
    # The build generations a kept tool answer is dated by: a BuildGenerations
    # whose counters change whenever the semantic model or the requirement graph
    # does (a run that sees them move keeps nothing), and whose held flags date a
    # kept answer only; or None when this context cannot tell, under which no
    # answer is recovered. Each route wires its own (build_tool_context,
    # from_lsp_server).
    build_generations: Callable[[], BuildGenerations | None] = field(
        default=lambda: None
    )
    # Workspace-relative ``exclude_paths`` behind the file counts (see
    # ``files_honouring_exclude_paths``); read live so a resolver swap is seen.
    get_exclude_paths: Callable[[], tuple[str, ...]] = field(default=lambda: ())
    # Whether ``find_ivy_files`` returns only the active workspace's files, so a
    # zero-file refusal can say its discovery was narrowed; read live.
    discovery_filtered_to_active: Callable[[], bool] = field(default=lambda: False)
    # The files this server counts from text the disk does not hold, as
    # ``inject_counted_text`` adds them to a result; {} when there are none, and
    # always in the stdio MCP process, which holds no open document. A Language
    # Server's sidecar reads its server live (from_lsp_server).
    counted_text_report: Callable[[], dict] = field(default=lambda: {})
    # Which of the given files the semantic model has analysed through the
    # given tier, and what the server is doing:
    # ``{of, unanalysed, phase, bulk_pass}``, where ``phase`` is ``indexing``,
    # ``analysing`` (``bulk_pass`` then holds the pass's ``completed`` and
    # ``total``) or ``idle``. A key naming why no analysis pass will reach some
    # unanalysed files is present only when it names something, so a reader
    # takes its absence as none: ``pass_off`` (the bulk pass is turned off, and
    # then no other cause is named), ``outside`` (the unanalysed files the
    # passes do not cover, named once the deep index has finished, with the
    # active workspace's group name, or None, in ``workspace``) and ``failed``
    # (the other unanalysed files whose Tier 1 the latest pass failed, each
    # with its cause). The stdio MCP process builds its model whole, so
    # every file is analysed there; a Language Server's sidecar reads its
    # server live (from_lsp_server).
    read_analysis_record: Callable[[Sequence[str], int], dict] = field(
        default=lambda files, tier: {
            "of": len(files),
            "unanalysed": [],
            "phase": "idle",
            "bulk_pass": None,
        }
    )

    # Dedicated thread pool for tool-originated blocking calls.
    # Isolates tool execution from the default pool used by model/graph builders,
    # preventing thread pool starvation during heavy background compilation.
    tool_executor: concurrent.futures.ThreadPoolExecutor | None = None

    # The MCP process's own subprocess compile manager (start_mcp builds it);
    # None in a sidecar context, and when it could not be built.
    compiler_manager: Any = None
    # A Language Server's sidecar only (from_lsp_server sets it): returns the
    # compile manager the sidecar builds for itself at its first call once the
    # server's indexer exists, and raises NoWorkspaceIndex before then.
    sidecar_compile_manager: Callable[[], Any] | None = None

    # RFC service (set by McpServerState.build_tool_context)
    rfc_service: Any = None

    # Active workspace management
    active_workspace: Any = None  # Optional[ActiveWorkspace]
    # Those of the workspace detection (WorkspaceConfig.workspace_groups)
    workspace_groups: dict = _WorkspaceGroupsDescriptor()  # type: ignore[assignment]

    # Workspace context (loaded from .ivy-index/, shared with LSP)
    workspace_context: Any = None
    # Set on a failed WorkspaceContext.load, cleared on success; health reads it only
    # when workspace_context is None.
    workspace_context_error: str | None = None
    # The MCP process's stored-index load as McpServerState.stored_index_load's
    # snapshot() reports it (build_tool_context wires it); a context with no such
    # load reads not started.
    get_stored_index_load: Callable[[], dict] = field(
        default=lambda: {"state": "not_started"}
    )
    # Starts that load when the start deferred it to the first call that needs the
    # stored indexes (McpServerState.start_load_if_deferred) and returns whether it
    # did; False in a context with no such load.
    start_stored_index_load: Callable[[], bool] = field(default=lambda: False)
    # Owes that load one more read of the stored indexes before it ends (an index
    # build finished during it) and returns whether it did; False when no load is
    # in progress, and always in a context with no such load.
    owe_stored_index_reload: Callable[[], bool] = field(default=lambda: False)

    # LSP server reference for lazy resolver lookup (sidecar path only).
    # When set, the include_resolver descriptor can read the live indexer's
    # resolver even if the indexer wasn't ready when this context was created.
    _lsp_server_ref: Any = field(default=None, init=False, repr=False)

    def build_context_metadata(self) -> dict:
        """Build workspace/scope context metadata for tool result injection.

        Returns empty dict when workspace is not set.
        """
        ctx: dict = {}
        ws = self.active_workspace
        if ws is None or not getattr(ws, "active_group", None):
            return ctx
        ctx["workspace"] = ws.active_group
        ctx["layers"] = sorted(ws.active_layers)
        ctx["set_by"] = getattr(ws, "set_by", "unknown")
        resolver = self.include_resolver
        if resolver is not None and hasattr(resolver, "file_to_layer"):
            ftl = resolver.file_to_layer
            active = getattr(resolver, "active_layers", set())
            if active:
                ctx["files_in_scope"] = sum(
                    1 for layer in ftl.values() if layer in active
                )
            else:
                ctx["files_in_scope"] = len(ftl)
            ctx["files_total"] = len(ftl)
            # Filtered collision count
            cmap = getattr(resolver, "collision_map", {})
            if cmap:
                if active:
                    in_scope_collisions = sum(
                        1
                        for variants in cmap.values()
                        if sum(
                            1
                            for v in variants
                            if ftl.get(v) in active
                            or ftl.get(os.path.realpath(v)) in active
                        )
                        > 1
                    )
                else:
                    in_scope_collisions = len(cmap)
                ctx["collisions_in_scope"] = in_scope_collisions
                ctx["collisions_total"] = len(cmap)
        return ctx

    @classmethod
    def from_lsp_server(cls, server: Any) -> "ToolContext":
        """Bridge an IvyLanguageServer instance into a ToolContext.

        Maps the LSP server's live state (indexer, semantic model,
        requirement graph, resolver) into the ToolContext interface
        so MCP tools can share the same data without re-indexing.

        Handles ``server.indexer is None`` gracefully — tools that
        need the model/graph already handle None returns.
        """
        from ivy_lsp.infra.utils.ivy_output import find_ivy_files as _find_ivy_raw

        # Sidecar starts ~28s before the indexer is ready, so we must
        # read server.indexer lazily rather than snapshotting at init.
        _last_indexer_id: list[int | None] = [id(server.indexer)]
        _last_resolver_id: list[int | None] = [None]

        def _get_live_indexer():
            return getattr(server, "indexer", None)

        def _get_live_resolver():
            idx = _get_live_indexer()
            return idx.resolver if idx is not None else None

        def _get_live_ws_root() -> str:
            idx = _get_live_indexer()
            if idx is not None:
                return getattr(idx, "workspace_root", "") or ""
            return ""

        # Kept, as a detection from a PANTHER checkout walks through it and a tool
        # asks many times until the server has its resolver. A marker edited in that
        # time counts only once the resolver is there.
        @functools.lru_cache(maxsize=1)
        def _detect(root: str) -> tuple[str, list[str]]:
            try:
                config = detect_ivy_workspace(root)
            except Exception:
                logger.warning(
                    "Cannot detect the workspace at %s; its own markers alone say "
                    "which folders are excluded",
                    root,
                    exc_info=True,
                )
                return root, list(workspace_exclude_paths(root))
            return config.workspace_root, config.exclude_paths

        def _get_exclude_paths() -> tuple[str, ...]:
            r = _get_live_resolver()
            if r is not None:
                return r.exclude_paths
            root = _get_live_ws_root() or ctx.root
            if not root:
                return ()
            # The server's set-up makes its resolver from the same detection. The
            # root that it finds can lie below this one, a PANTHER checkout.
            found_root, written = _detect(root)
            places = paths_in_one_form(
                written or get_config().exclude_paths, found_root
            )
            return paths_in_one_form(
                [os.path.join(found_root, place) for place in places], root
            )

        def _discovery_filtered_to_active() -> bool:
            # find_all_ivy_files narrows to the active layers only when the
            # resolver has a layer map as well; without one it ignores
            # filter_active and returns every file.
            r = _get_live_resolver()
            return (
                r is not None
                and bool(getattr(r, "file_to_layer", None))
                and bool(getattr(r, "active_layers", None))
            )

        def _find_files(search_root: str) -> list[str]:
            r = _get_live_resolver()
            if r is not None:
                has_active_ws = bool(getattr(r, "active_layers", None))
                return r.find_all_ivy_files(filter_active=has_active_ws)
            root = _get_live_ws_root() or search_root
            if not root:
                return []
            excluded = _get_exclude_paths()
            return named_by_place(_find_ivy_raw(root, excluded), root, excluded)

        _basename_cache_obj = BasenameCache(_find_files, "")

        def _get_basename_cache() -> dict[str, list[str]]:
            idx_id = id(_get_live_indexer())
            res_id = id(_get_live_resolver())
            if idx_id != _last_indexer_id[0] or res_id != _last_resolver_id[0]:
                _last_indexer_id[0] = idx_id
                _last_resolver_id[0] = res_id
                _basename_cache_obj._root = _get_live_ws_root()
                _basename_cache_obj.invalidate()
            return _basename_cache_obj.get()

        def _follow_workspace_files() -> None:
            # The server's own resolver, its own look at the folders: a file
            # added or removed since is analysed or forgotten by the server,
            # without waiting for this call, and the basename map is read again.
            # A folder that changed and holds the same files is followed too.
            r = _get_live_resolver()
            if r is None:
                return
            refresh = r.refresh_if_moved()
            if refresh is None:
                return
            if refresh.added or refresh.removed:
                _basename_cache_obj.invalidate()
            from ivy_lsp.lsp.ui.monitoring import follow_disk_refresh

            follow_disk_refresh(server, refresh)

        # Initial workspace root — may be empty if indexer not ready yet
        ws_root = _get_live_ws_root()

        # staging_dir=None: the _StagingDirDescriptor reads live from
        # include_resolver, which reads from _lsp_server_ref.
        ctx = cls(
            root=ws_root,
            staging_dir=None,
        )

        # Wire up callables backed by the LSP server's live state
        ctx.find_ivy_files = _find_files
        ctx.get_exclude_paths = _get_exclude_paths
        ctx.discovery_filtered_to_active = _discovery_filtered_to_active
        ctx.follow_workspace_files = _follow_workspace_files
        ctx._basename_cache_invalidate = _basename_cache_obj.invalidate
        ctx._lsp_server_ref = server

        def _build_generations() -> BuildGenerations | None:
            # The Language Server's model and graph are its own, changed in
            # place as it analyses an edit, saved or not: their mutation
            # counters date a kept answer, and a run that sees them move keeps
            # nothing. One that is not held yet, or keeps no counter, dates
            # nothing, so the context cannot tell and nothing is kept.
            idx = _get_live_indexer()
            graph = getattr(idx, "requirement_graph", None) if idx is not None else None
            model = getattr(server, "semantic_model", None)
            counters = (version_of(model), version_of(graph))
            if None in counters:
                return None
            return BuildGenerations(counters=counters)

        ctx.build_generations = _build_generations
        # Load workspace context from offline .ivy-index/ artifacts.
        # The standalone MCP path loads this via a background prewarm
        # thread (server.py:_prewarm_fn), but the sidecar runs inside the
        # LSP process and must load it directly.  WorkspaceContext.load()
        # reads manifest JSON from disk — fast enough for synchronous use.
        _ws_ctx = getattr(server, "workspace_context", None)
        if _ws_ctx is None and ws_root:
            try:
                from ivy_lsp.core.workspace.context import WorkspaceContext

                _ws_ctx = WorkspaceContext.load(ws_root)
            except Exception as exc:
                logger.warning(
                    "WorkspaceContext loading failed in the sidecar", exc_info=True
                )
                ctx.workspace_context_error = f"{type(exc).__name__}: {exc}"
        ctx.workspace_context = _ws_ctx

        async def _get_model():
            return server.semantic_model

        async def _get_req_graph():
            idx = _get_live_indexer()
            if idx is not None:
                return idx.requirement_graph
            return None

        # The bounded reads answer at once: the model and the graph are the
        # Language Server's own, and no build of them runs here to wait on.
        async def _get_model_or_none(timeout: float = 0.0):
            return server.semantic_model

        async def _get_req_graph_or_none(timeout: float = 0.0):
            return await _get_req_graph()

        def _get_model_status() -> dict:
            if server.semantic_model is not None:
                return {"state": "ready"}
            if server.initializing:
                return {"state": "building"}
            # _setup_analysis_pipeline completed (pipeline exists) but
            # semantic_model is still None — treat as ready with empty
            # model rather than "not_built", which blocks all tools.
            if getattr(server, "analysis_pipeline", None) is not None:
                return {"state": "ready"}
            return {"state": "not_built"}

        def _get_req_graph_status() -> dict:
            # As the server's initialisation reads. The flag comes first: the
            # indexer exists from the start of initialisation, holding an empty
            # graph that its first index fills. A Re-index empties the graph and
            # fills it again by the scan while the state tracker reads INDEXING,
            # so the graph is building then too.
            if server.initializing:
                return {"state": "building"}
            from ivy_lsp.lsp.ui.status import IndexingState

            tracker = getattr(server, "state_tracker", None)
            if getattr(tracker, "indexing_state", None) is IndexingState.INDEXING:
                return {"state": "building"}
            if _get_live_indexer() is not None:
                return {"state": "ready"}
            return {
                "state": "failed",
                "error": "the Language Server has no workspace indexer",
                "permanent": True,
            }

        def _counted_text_report() -> dict:
            # Read live: the pipeline and the open documents are the server's,
            # whatever workspace context this sidecar was built with. A report
            # that cannot be made never fails the tool that asked for it.
            from ivy_lsp.infra.utils import uri_to_path

            try:
                pipeline = getattr(server, "analysis_pipeline", None)
                differing = (
                    pipeline.counted_text_off_disk() if pipeline is not None else []
                )
                if not differing:
                    return {}
                versions = {
                    uri_to_path(document.uri): document.version
                    for document in list(server.workspace.text_documents.values())
                }
            except Exception:
                logger.warning(
                    "The files counted from text the disk does not hold could "
                    "not be listed",
                    exc_info=True,
                )
                return {}
            root = _get_live_ws_root()

            def _shown(path: str) -> str:
                relative = os.path.relpath(path, root) if root else path
                return path if relative.startswith("..") else relative

            report: dict = {}
            unsaved = [
                {"path": _shown(path), "version": versions[path]}
                for path in differing
                if path in versions
            ]
            changed = [
                {"path": _shown(path)} for path in differing if path not in versions
            ]
            if unsaved:
                report["unsaved_documents"] = unsaved
            if changed:
                report["changed_on_disk"] = changed
            return report

        def _get_deep_index_window() -> Any:
            # Read live, as the graph is: a start or a Re-index opens a new run.
            # Only a real window is one; an indexer that gives none has none.
            from ivy_lsp.core.indexer.workspace_indexer import DeepIndexWindow

            read = getattr(_get_live_indexer(), "deep_index_window", None)
            window = read() if callable(read) else None
            return window if isinstance(window, DeepIndexWindow) else None

        def _deep_index_open() -> bool:
            # Before the server has an indexer nothing is indexed yet; after,
            # the deep index runs while its window is open.
            if _get_live_indexer() is None:
                return True
            window = _get_deep_index_window()
            return window is not None and window.open

        def _active_group() -> str | None:
            # The server applies its workspace once, at its start, from its
            # own workspace context; the sidecar's active_workspace is unset.
            context = getattr(server, "workspace_context", None)
            if context is None:
                context = ctx.workspace_context
            selection = getattr(context, "active_workspace", None)
            return getattr(selection, "active_group", None)

        def _why_unanalysed(pipeline: Any, unanalysed: list, phase: str) -> dict:
            # What no analysis pass will reach, each key only when it names
            # something. A pass turned off reaches no file, so it stands alone.
            # The covered set is read only once the deep index has finished,
            # since before then the test scopes, and so the files a workspace's
            # tests include, are not computed; and only with a workspace
            # filter, since without one the passes cover every file. A failed
            # file outside the covered set is named outside: no next start
            # would try it at all.
            from ivy_lsp.infra.config import get_config

            if not get_config().bulk_analysis:
                return {"pass_off": True}
            why: dict = {}
            outside: list = []
            if phase != "indexing" and ctx.discovery_filtered_to_active():
                covered = {
                    os.path.realpath(path)
                    for path in _get_live_indexer().covered_files()
                }
                outside = [
                    path for path in unanalysed if os.path.realpath(path) not in covered
                ]
            if outside:
                why["outside"] = outside
                why["workspace"] = _active_group()
            if pipeline is not None:
                failed = pipeline.failed_files(
                    path for path in unanalysed if path not in outside
                )
                if failed:
                    why["failed"] = failed
            return why

        def _read_analysis_record(files: Sequence[str], tier: int) -> dict:
            # Read live: the sidecar starts before the server's indexer and
            # pipeline exist. A record that cannot be read never fails the
            # tool that asked: every file is then unanalysed while indexing,
            # so nothing claims a file analysed that nothing checked.
            files = list(files)
            why: dict = {}
            try:
                pipeline = getattr(server, "analysis_pipeline", None)
                if pipeline is None:
                    unanalysed, state = list(files), {}
                else:
                    unanalysed = pipeline.unanalysed_files(files, tier)
                    state = pipeline.get_pipeline_state()
                bulk_pass = None
                if state.get("bulkAnalysisRunning"):
                    phase = "analysing"
                    bulk_pass = {
                        "completed": int(state["bulkAnalysisCompleted"]),
                        "total": int(state["bulkAnalysisTotal"]),
                    }
                elif _deep_index_open():
                    phase = "indexing"
                else:
                    phase = "idle"
                if unanalysed:
                    why = _why_unanalysed(pipeline, unanalysed, phase)
            except Exception:
                logger.warning(
                    "The semantic model's analysis record could not be read; "
                    "every file is answered unanalysed",
                    exc_info=True,
                )
                unanalysed, phase, bulk_pass, why = list(files), "indexing", None, {}
            return {
                "of": len(files),
                "unanalysed": unanalysed,
                "phase": phase,
                "bulk_pass": bulk_pass,
                **why,
            }

        ctx.get_model = _get_model
        ctx.get_model_or_none = _get_model_or_none
        ctx.get_model_status = _get_model_status
        ctx.get_req_graph_or_none = _get_req_graph_or_none
        ctx.get_req_graph_status = _get_req_graph_status
        ctx.get_deep_index_window = _get_deep_index_window
        ctx.counted_text_report = _counted_text_report
        ctx.read_analysis_record = _read_analysis_record
        ctx.get_basename_cache = _get_basename_cache
        # Wire cache invalidation callback for workspace switching
        ctx._basename_cache_invalidate = _basename_cache_obj.invalidate

        def _make_resolve_callback():
            # Read at call time: ``include_resolver`` is the lazy descriptor,
            # so nothing is captured before the LSP indexer exists.
            resolver = ctx.include_resolver
            return resolver.resolve if resolver is not None else None

        ctx.make_resolve_callback = _make_resolve_callback

        def _sidecar_compile_manager():
            # The sidecar never borrows the Language Server's own manager: a
            # submission of a path withdraws any running or queued one of the
            # same path, so a tool's compile and the server's on-save or bulk
            # compile of one file would cancel each other. Built at the first
            # call once the indexer exists, whose resolver and staging folder
            # are set by then and never replaced, so it is never rebuilt. A
            # build that raises keeps nothing: the next call tries again.
            with _SIDECAR_COMPILE_MANAGER_LOCK:
                built = server.sidecar_compiler_manager
                if built is not None:
                    return built
                if _get_live_indexer() is None:
                    raise NoWorkspaceIndex()
                from ivy_lsp.core.compilation.compiler_manager import CompilerManager

                # The MCP process's keys; the server owns the manager and shuts
                # it down beside its own. No jobs: a compile inside a tool call
                # is that call's detail.
                compile_cfg = get_config()
                built = CompilerManager(
                    ctx.staging_dir,
                    timeout=compile_cfg.compile_timeout,
                    cache_ttl=compile_cfg.compile_cache_ttl,
                    max_concurrent=compile_cfg.compile_workers,
                    resolver=ctx.include_resolver,
                    queue_timeout=compile_cfg.compile_queue_timeout,
                    register_jobs=False,
                )
                server.sidecar_compiler_manager = built
                return built

        ctx.sidecar_compile_manager = _sidecar_compile_manager

        # Visualization server proxy (canonical definitions in server.py)
        from ivy_lsp.mcp.server import _IndexerProxy, _ServerProxy

        async def _make_viz_server_proxy():
            graph = await _get_req_graph()
            return _ServerProxy(
                indexer=_IndexerProxy(requirement_graph=graph),
                workspace_root=_get_live_ws_root() or ctx.root,
                exclude_paths=_get_exclude_paths(),
            )

        ctx.make_viz_server_proxy = _make_viz_server_proxy

        # Wire up RFC service (same pattern as build_tool_context in server.py)
        from ivy_lsp.core.rfc.service import RfcService

        cfg = get_config()
        import os

        cache_dir = cfg.rfc_cache_dir
        if cache_dir is None and ws_root:
            cache_dir = os.path.join(ws_root, ".ivy-cache", "rfc")
        ctx.rfc_service = RfcService(
            cache_dir=cache_dir,
            cache_ttl=cfg.rfc_cache_ttl,
            local_dir=cfg.rfc_local_dir,
            offline=cfg.rfc_offline,
        )

        return ctx

    def validate_path(self, relative_path: str) -> str:
        """Resolve *relative_path* under workspace root."""
        return _validate_path(self.root, relative_path)

    def check_structural_issues(
        self,
        source: str,
        filepath: str,
        resolve_callback: Callable[[str, str], str | None] | None,
    ) -> list[dict[str, Any]]:
        """Fast structural checks without full parsing.

        Args:
            source: The Ivy source text.
            filepath: Absolute path of the file being checked.
            resolve_callback: The include resolver's own ``resolve`` (from
                ``make_resolve_callback()``), or ``None`` to skip the include
                check explicitly.

        Returns:
            MCP diagnostic dicts.
        """
        return _check_structural_issues(
            source, filepath, resolve_callback, self.include_resolver
        )
