"""The private engine names that tests still reach, grouped by subject.

Read by ``tests/test_private_name_reach.py``. Each key is the subject of an open
rewrite or design that will take its tests through the public interface or, when
it starts with ``kept:``, of a design that would have done so and is not planned.
Each value is the (module, private name) pairs those tests reach today. The list
only shrinks: whoever removes a reach deletes its entry in the same commit, and
the guard fails on an entry no test reaches any more, as it does on a reach that
no entry holds.
"""

from __future__ import annotations

HELD: dict[str, frozenset[tuple[str, str]]] = {
    "kept: serving graph queries without a fake server is not planned": frozenset(
        {
            ("ivy_lsp.lsp.viz_graphs", "_view_sizes"),
        }
    ),
    "kept: the deepening of include resolution and staging is not planned": frozenset(
        {
            ("ivy_lsp.core.indexer.include_resolver", "_collision_map"),
            ("ivy_lsp.core.indexer.include_resolver", "_file_to_partition"),
            ("ivy_lsp.core.indexer.include_resolver", "_find_source_files"),
            ("ivy_lsp.core.indexer.include_resolver", "_get_std_include_dir"),
            ("ivy_lsp.core.indexer.include_resolver", "_prune_walk_dirs"),
            ("ivy_lsp.core.indexer.include_resolver", "_staging_dir"),
            ("ivy_lsp.core.indexer.include_resolver", "_staging_strategy"),
            ("ivy_lsp.core.indexer.include_resolver", "_workspace_layers"),
            ("ivy_lsp.core.indexer.include_resolver", "_workspace_root"),
            ("ivy_lsp.core.staging.flat", "_OWNER_FILENAME"),
            ("ivy_lsp.core.staging.flat", "_STALE_THRESHOLD_SECS"),
            ("ivy_lsp.core.staging.flat", "_cleanup_stale_dirs"),
            ("ivy_lsp.core.staging.flat", "_collision_map"),
            ("ivy_lsp.core.staging.flat", "_staging_dir"),
        }
    ),
    (
        "kept: the deepening of one assembly of the requirement graph is not planned"
    ): frozenset(
        {
            ("ivy_lsp.core.analysis.test_scope", "_scope_cache"),
            ("ivy_lsp.core.analysis.test_scope", "_test_scopes"),
            ("ivy_lsp.core.indexer._protocols", "_analysis_pipeline"),
            ("ivy_lsp.core.indexer._protocols", "_cache"),
            ("ivy_lsp.core.indexer._protocols", "_compute_test_scopes"),
            ("ivy_lsp.core.indexer._protocols", "_deep_index_progress"),
            ("ivy_lsp.core.indexer._protocols", "_exports_lock"),
            ("ivy_lsp.core.indexer._protocols", "_extract_file_exports_imports"),
            ("ivy_lsp.core.indexer._protocols", "_file_export_imports"),
            ("ivy_lsp.core.indexer._protocols", "_include_graph"),
            ("ivy_lsp.core.indexer._protocols", "_index_errors"),
            ("ivy_lsp.core.indexer._protocols", "_mirror_scope_cache"),
            ("ivy_lsp.core.indexer._protocols", "_parse_for_index"),
            ("ivy_lsp.core.indexer._protocols", "_parser"),
            ("ivy_lsp.core.indexer._protocols", "_read_source"),
            ("ivy_lsp.core.indexer._protocols", "_workspace_root"),
            ("ivy_lsp.core.indexer._protocols", "_write_parsed_file"),
            ("ivy_lsp.core.indexer.scope_manager", "_compute_test_scopes"),
            ("ivy_lsp.core.indexer.scope_manager", "_extract_file_exports_imports"),
            ("ivy_lsp.core.indexer.scope_manager", "_wire_coverage_edges"),
            ("ivy_lsp.lsp.index_builder", "_create_protocol_resolver"),
            ("ivy_lsp.lsp.index_builder", "_execution_mode"),
            ("ivy_lsp.lsp.index_builder", "_existing_default_tier"),
            ("ivy_lsp.lsp.index_builder", "_extract_one_file"),
            ("ivy_lsp.lsp.index_builder", "_extract_parallel"),
            ("ivy_lsp.lsp.index_builder", "_fallback_reason"),
            ("ivy_lsp.mcp.model_builder", "_offline_graph_is_acceptable"),
            ("ivy_lsp.mcp.model_builder", "_protocol_files"),
            ("ivy_lsp.mcp.model_builder", "_rebuild_protocol_model"),
        }
    ),
    "kept: the deepening of one per-file extraction is not planned": frozenset(
        {
            ("ivy_lsp.core.indexer.parallel_indexer", "_worker_init"),
            ("ivy_lsp.core.indexer.workspace_indexer", "_ScanProgress"),
            ("ivy_lsp.core.indexer.workspace_indexer", "_analysis_pipeline"),
            ("ivy_lsp.core.indexer.workspace_indexer", "_cache"),
            ("ivy_lsp.core.indexer.workspace_indexer", "_deep_index_progress"),
            ("ivy_lsp.core.indexer.workspace_indexer", "_exports_lock"),
            ("ivy_lsp.core.indexer.workspace_indexer", "_fast_index_all_files"),
            ("ivy_lsp.core.indexer.workspace_indexer", "_fast_index_parallel"),
            ("ivy_lsp.core.indexer.workspace_indexer", "_fast_index_sequential"),
            ("ivy_lsp.core.indexer.workspace_indexer", "_file_export_imports"),
            ("ivy_lsp.core.indexer.workspace_indexer", "_include_graph"),
            ("ivy_lsp.core.indexer.workspace_indexer", "_index_errors"),
            ("ivy_lsp.core.indexer.workspace_indexer", "_mirror_scope_cache"),
            ("ivy_lsp.core.indexer.workspace_indexer", "_parse_for_index"),
            ("ivy_lsp.core.indexer.workspace_indexer", "_parser"),
            ("ivy_lsp.core.indexer.workspace_indexer", "_read_source"),
            ("ivy_lsp.core.indexer.workspace_indexer", "_try_tokenize"),
            ("ivy_lsp.core.indexer.workspace_indexer", "_workspace_root"),
            ("ivy_lsp.core.indexer.workspace_indexer", "_write_parsed_file"),
            ("ivy_lsp.core.parsing.ast_to_symbols", "_anchor_unlocated_symbols"),
            ("ivy_lsp.core.parsing.ast_to_symbols", "_convert_decl"),
            ("ivy_lsp.core.parsing.ast_to_symbols", "_extract_constant_detail"),
            ("ivy_lsp.core.parsing.ast_to_symbols", "_get_line_number"),
            ("ivy_lsp.core.parsing.tiered_extractor", "_TIER1_PROBE_FAILURES_WARNED"),
            ("ivy_lsp.core.parsing.tiered_extractor", "_lexer_available"),
            ("ivy_lsp.core.parsing.tiered_extractor", "_parser_available"),
            ("ivy_lsp.core.parsing.tiered_extractor", "_try_lexer"),
            ("ivy_lsp.core.parsing.tiered_extractor", "_try_parser"),
        }
    ),
    "kept: the deepening of one verification run is not planned": frozenset(
        {
            ("ivy_lsp.mcp.tools.verification", "_STATUS_RANK"),
            ("ivy_lsp.mcp.tools.verification", "_fold_action_fan_out_outcome"),
            ("ivy_lsp.mcp.tools.verification", "_fold_fan_out_outcome"),
            ("ivy_lsp.mcp.tools.verification", "_record_fingerprint"),
            ("ivy_lsp.mcp.tools.verification", "_with_verify_outcome"),
            ("ivy_lsp.mcp.tools.verification_cache", "_encode_key"),
            ("ivy_lsp.mcp.tools.verify_journal", "_append_journal_entries"),
        }
    ),
    "kept: the deepening of protocol identity and home is not planned": frozenset(
        {
            ("ivy_lsp.lsp.visualization", "_get_requirement_graph"),
            ("ivy_lsp.lsp.visualization", "_resolve_scope"),
            ("ivy_lsp.lsp.visualization", "_serialize_requirement"),
        }
    ),
    (
        "kept: the deepening of the engine-state seam, `ToolContext`, is not planned"
    ): frozenset(
        {
            ("ivy_lsp.mcp.context", "_check_structural_issues"),
            ("ivy_lsp.mcp.context", "_lsp_server_ref"),
            ("ivy_lsp.mcp.context", "_validate_path"),
            ("ivy_lsp.mcp.server", "_build_model"),
            ("ivy_lsp.mcp.server", "_build_requirement_graph"),
            ("ivy_lsp.mcp.server", "_graph_builder"),
            ("ivy_lsp.mcp.server", "_model_builder"),
            ("ivy_lsp.mcp.server", "_next_poll_interval"),
            ("ivy_lsp.mcp.server", "_populate_semantic_model_from_graph"),
            ("ivy_lsp.mcp.server", "_qualifying_route"),
            ("ivy_lsp.mcp.server", "_sidecar_monitor"),
            ("ivy_lsp.mcp.server", "_tool_executor"),
            ("ivy_lsp.mcp.server", "_write_protocol_models"),
            ("ivy_lsp.mcp.sidecar", "_ClosedStreamFilter"),
            ("ivy_lsp.mcp.sidecar", "_confirmed_claude_parent"),
            ("ivy_lsp.mcp.sidecar", "_health_middleware_factory"),
            ("ivy_lsp.mcp.sidecar", "_install_closed_stream_filter"),
            ("ivy_lsp.mcp.sidecar", "_reap_session_slots"),
            ("ivy_lsp.mcp.sidecar", "_remove_port_file"),
            ("ivy_lsp.mcp.sidecar", "_serve_mcp_http"),
            ("ivy_lsp.mcp.sidecar", "_write_port_file"),
            ("ivy_lsp.mcp.sidecar", "_write_session_slot"),
            ("ivy_lsp.mcp.startup", "_restore_workspace_at_boot"),
        }
    ),
    "kept: the deepening of the protocol index store is not planned": frozenset(
        {
            ("ivy_lsp.core.workspace.context", "_check_staleness"),
            ("ivy_lsp.core.workspace.context", "_load_json"),
            ("ivy_lsp.core.workspace.context", "_load_pickle"),
            ("ivy_lsp.lsp.index_cache", "_load_json"),
        }
    ),
    (
        "kept: the deepening of the tool-runner helpers of `mcp/tools/__init__.py` "
        "is not planned"
    ): frozenset(
        {
            ("ivy_lsp.infra.progress", "_COMPLETED_TAIL_S"),
            ("ivy_lsp.mcp.tools", "_Heartbeat"),
            ("ivy_lsp.mcp.tools", "_LOCAL_ONLY_TOOLS"),
            ("ivy_lsp.mcp.tools", "_cancel_safe_wait_for"),
            ("ivy_lsp.mcp.tools", "_error_result"),
            ("ivy_lsp.mcp.tools", "_format_result"),
            ("ivy_lsp.mcp.tools", "_get_effective_timeout"),
            ("ivy_lsp.mcp.tools", "_helpers"),
            ("ivy_lsp.mcp.tools", "_runner_deadline"),
            ("ivy_lsp.mcp.tools", "_task"),
            ("ivy_lsp.mcp.tools", "_try_sidecar_delegation"),
        }
    ),
    (
        "kept: the deepening of the workflow journal across the engine and the hooks "
        "is not planned"
    ): frozenset(
        {
            ("ivy_lsp.mcp.tools.workflow_state", "_EVENT_PAYLOAD_SCHEMA"),
            ("ivy_lsp.mcp.tools.workflow_state", "_EVENT_VALUE_ENUMS"),
            ("ivy_lsp.mcp.tools.workflow_state", "_FIELD_SHAPES"),
            ("ivy_lsp.mcp.tools.workflow_state", "_FREE_TEXT_LIMITS"),
            ("ivy_lsp.mcp.tools.workflow_state", "_KNOWN_WORKFLOWS"),
            ("ivy_lsp.mcp.tools.workflow_state", "_OPEN_PAYLOAD_TYPES"),
            ("ivy_lsp.mcp.tools.workflow_state", "_TRUNCATION_MARKER"),
            ("ivy_lsp.mcp.tools.workflow_state", "_VALID_EVENT_TYPES"),
            ("ivy_lsp.mcp.tools.workflow_state", "_append_journal_entries"),
            ("ivy_lsp.mcp.tools.workflow_state", "_read_journal"),
            ("ivy_lsp.mcp.tools.workflow_state", "_rotate_journal"),
            ("ivy_lsp.mcp.tools.workflow_state", "_write_journal"),
        }
    ),
    "the rewrite of the tests of `ivy_lsp/core/parsing/`": frozenset(
        {
            ("ivy_lsp.core.parsing.parser_session", "_ivy_state_lock"),
            ("ivy_lsp.core.parsing.parser_session", "_parser_lock_holder"),
            ("ivy_lsp.core.parsing.symbols", "_includes"),
        }
    ),
    "the rewrite of the tests of `ivy_lsp/infra/`": frozenset(
        {
            ("ivy_lsp.infra.utils.basename_cache", "_cache"),
            ("ivy_lsp.infra.utils.lazy_builder", "_active"),
        }
    ),
    (
        "kept: a real start of the language server in the tests that set one up "
        "is not planned"
    ): frozenset(
        {
            ("ivy_lsp.lsp._protocols", "_analysis_pipeline"),
            ("ivy_lsp.lsp._protocols", "_bulk_analysis_cancel"),
            ("ivy_lsp.lsp._protocols", "_client_supports_work_done_progress"),
            ("ivy_lsp.lsp._protocols", "_compiler_manager"),
            ("ivy_lsp.lsp._protocols", "_full_mode"),
            ("ivy_lsp.lsp._protocols", "_indexer"),
            ("ivy_lsp.lsp._protocols", "_parser"),
            ("ivy_lsp.lsp._protocols", "_semantic_model"),
            ("ivy_lsp.lsp._protocols", "_send_compilation_progress"),
            ("ivy_lsp.lsp._protocols", "_send_model_ready_notification"),
            ("ivy_lsp.lsp._protocols", "_shutdown_event"),
            ("ivy_lsp.lsp._protocols", "_start_bulk_analysis"),
            ("ivy_lsp.lsp.bulk_orchestrator", "_send_compilation_progress"),
            ("ivy_lsp.lsp.bulk_orchestrator", "_send_model_ready_notification"),
            ("ivy_lsp.lsp.bulk_orchestrator", "_start_bulk_analysis"),
            ("ivy_lsp.lsp.bulk_orchestrator", "_start_bulk_compilation_via_pipeline"),
            ("ivy_lsp.lsp.bulk_orchestrator", "_t1t2_counts"),
            ("ivy_lsp.lsp.server", "_analysis_pipeline"),
            ("ivy_lsp.lsp.server", "_bulk_analysis_cancel"),
            ("ivy_lsp.lsp.server", "_client_supports_work_done_progress"),
            ("ivy_lsp.lsp.server", "_compiler_manager"),
            ("ivy_lsp.lsp.server", "_full_mode"),
            ("ivy_lsp.lsp.server", "_indexer"),
            ("ivy_lsp.lsp.server", "_mcp_sidecar_port"),
            ("ivy_lsp.lsp.server", "_mcp_sidecar_thread"),
            ("ivy_lsp.lsp.server", "_parser"),
            ("ivy_lsp.lsp.server", "_semantic_model"),
            ("ivy_lsp.lsp.server", "_send_compilation_progress"),
            ("ivy_lsp.lsp.server", "_shutdown_event"),
            ("ivy_lsp.lsp.server", "_start_bulk_compilation_via_pipeline"),
            ("ivy_lsp.lsp.server", "_stop_mcp_sidecar"),
        }
    ),
    "kept: a setting for the waits between two re-index tries is not planned": (
        frozenset({("ivy_lsp.lsp.diagnostics.publisher", "_REINDEX_RETRY_DELAYS_S")})
    ),
    # No test reads this one: they read the attribute of that name in other classes.
    "kept: another name for the attribute `_active` is not planned": frozenset(
        {
            ("ivy_lsp.lsp.ui.status", "_active"),
        }
    ),
    "the rewrite of the tests of the engine modules no other rewrite holds": frozenset(
        {
            ("ivy_lsp.core.indexer.file_cache", "_cache"),
            ("ivy_lsp.core.indexer.file_cache", "_workspace_root"),
            ("ivy_lsp.core.rfc.service", "_cache"),
        }
    ),
    (
        "kept: bringing tier-3 results to the model through the compiler seam "
        "is not planned"
    ): frozenset(
        {
            ("ivy_lsp.core.adapters.ast_enrichment_adapter", "_extract_action_decl"),
            ("ivy_lsp.core.adapters.ast_enrichment_adapter", "_extract_line"),
            ("ivy_lsp.core.adapters.ast_enrichment_adapter", "_extract_type_decl"),
            ("ivy_lsp.core.adapters.ast_enrichment_adapter", "_process_decl"),
            ("ivy_lsp.core.compilation.compiler_manager", "_OCCUPANT_GRACE_S"),
            ("ivy_lsp.core.compilation.compiler_manager", "_Submission"),
            ("ivy_lsp.core.compilation.compiler_manager", "_active"),
            ("ivy_lsp.core.compilation.compiler_manager", "_cache"),
            ("ivy_lsp.core.compilation.compiler_manager", "_max_concurrent"),
            ("ivy_lsp.core.compilation.compiler_manager", "_queue_timeout"),
            ("ivy_lsp.core.compilation.compiler_manager", "_scratch_dir"),
            ("ivy_lsp.core.compilation.compiler_manager", "_semaphore"),
            ("ivy_lsp.core.compilation.compiler_manager", "_staging_dir"),
            ("ivy_lsp.core.compilation.compiler_manager", "_worker_entry"),
            ("ivy_lsp.core.semantic.analysis_pipeline", "_bulk"),
            ("ivy_lsp.core.semantic.analysis_pipeline", "_bulk_compile"),
            ("ivy_lsp.core.semantic.analysis_pipeline", "_compile_mean_s"),
            ("ivy_lsp.core.semantic.analysis_pipeline", "_compiler_manager"),
            ("ivy_lsp.core.semantic.analysis_pipeline", "_parser"),
            ("ivy_lsp.core.semantic.analysis_pipeline", "_record_tier3_result"),
            ("ivy_lsp.core.semantic.analysis_pipeline", "_state_lock"),
            ("ivy_lsp.core.semantic.analysis_pipeline", "_tier1_files"),
            ("ivy_lsp.core.semantic.analysis_pipeline", "_tier2_files"),
            ("ivy_lsp.core.semantic.analysis_pipeline", "_tier3"),
            ("ivy_lsp.lsp.server_setup", "_analysis_pipeline"),
            ("ivy_lsp.lsp.server_setup", "_apply_restored_workspace"),
            ("ivy_lsp.lsp.server_setup", "_compiler_manager"),
            ("ivy_lsp.lsp.server_setup", "_configure_activity_logging"),
            ("ivy_lsp.lsp.server_setup", "_create_indexer"),
            ("ivy_lsp.lsp.server_setup", "_create_parser"),
            ("ivy_lsp.lsp.server_setup", "_create_resolver"),
            ("ivy_lsp.lsp.server_setup", "_full_mode"),
            ("ivy_lsp.lsp.server_setup", "_indexer"),
            ("ivy_lsp.lsp.server_setup", "_load_offline_indexes_background"),
            ("ivy_lsp.lsp.server_setup", "_parser"),
            ("ivy_lsp.lsp.server_setup", "_semantic_model"),
            ("ivy_lsp.lsp.server_setup", "_semantic_model_from_cache"),
            ("ivy_lsp.lsp.server_setup", "_setup_analysis_pipeline"),
            ("ivy_lsp.lsp.server_setup", "_setup_indexer"),
            ("ivy_lsp.lsp.server_setup", "_workspace_context"),
        }
    ),
}
