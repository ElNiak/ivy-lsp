"""The Language Server's commands, registered on a mock server, and their inputs."""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
from ivy_lsp.lsp.diagnostics.publisher import DiagnosticCache
from ivy_lsp.lsp.ui.status import ServerStateTracker
from tests.helpers import save_targets
from tests.helpers.scripted_interpreter import ScriptedInterpreter


def plain_resolver(staging_dir=None, file_to_layer=None, partition_staging=None):
    """An include resolver whose staging attributes are real values.

    An Ivy run stages from these four; every other attribute stays a mock,
    for the fast diagnostics the verify handler publishes.

    Args:
        staging_dir: The flat staging root.
        file_to_layer: Each file's layer, by its real path.
        partition_staging: Each layer's staging folder.

    Returns:
        The resolver, a ``MagicMock``.
    """
    resolver = MagicMock()
    resolver.staging_dir = staging_dir
    resolver.file_to_layer = file_to_layer or {}
    resolver.partition_staging = partition_staging or {}
    resolver.staging_lock = None
    return resolver


def layered_source(tmp_path, name="test.ivy"):
    """A source file in layer ``bgp`` whose staged copy is in the layer's dir.

    The flat root also holds a copy, which a layered workspace must never compile
    through.

    Args:
        tmp_path: The folder everything is made in.
        name: The source file's name.

    Returns:
        ``(source, layer_dir, resolver)``.
    """
    source_dir = tmp_path / "src"
    layer_dir = tmp_path / "layer-bgp"
    flat = tmp_path / "flat"
    for d in (source_dir, layer_dir, flat):
        d.mkdir()
    source = source_dir / name
    source.write_text("#lang ivy1.7\n")
    (layer_dir / name).write_text("#lang ivy1.7\n")
    (flat / name).write_text("#lang ivy1.7\n")
    resolver = plain_resolver(
        staging_dir=str(flat),
        file_to_layer={os.path.realpath(source): "bgp"},
        partition_staging={"bgp": str(layer_dir)},
    )
    return source, layer_dir, resolver


def as_entry_point(server, path) -> None:
    """Give *server*'s index a graph in which *path* is a test entry point.

    ``ivy/compile`` compiles only a test entry point; a test of what a compile
    does with its file makes the file one.

    Args:
        server: The mock server whose ``indexer`` gets the graph.
        path: The test's file.
    """
    graph = ScopedRequirementModel()
    graph.register_test_scope(save_targets.scope(str(path), (), "entry_point"))
    server.indexer.requirement_graph = graph


def registered_handlers(interpreter=None):
    """Register the handlers on a mock server, its runner on a scripted interpreter.

    Only the interpreter is scripted: the handlers, the server's Ivy runner and
    the workspace it reads at each run are the ones ``register`` builds.

    Args:
        interpreter: The scripted interpreter; None makes one that answers ``ok``.

    Returns:
        ``(server, handlers by method, interpreter)``.
    """
    from ivy_lsp.lsp.commands import register

    if interpreter is None:
        interpreter = ScriptedInterpreter("ok")
    server = MagicMock()
    # A server whose start-up and indexing are over, as a real one reports it.
    server.initializing = False
    server.state_tracker = ServerStateTracker()
    server.diagnostic_cache = DiagnosticCache()
    registered = {}

    def fake_feature(method, _options=None):
        def decorator(fn):
            registered[method] = fn
            return fn

        return decorator

    server.feature = fake_feature
    with patch("ivy_lsp.lsp.commands.ServerInterpreter", return_value=interpreter):
        register(server)
    return server, registered, interpreter


def namedtuple_params(fields: dict):
    """Build a nested namedtuple mimicking pygls _dict_to_object() output.

    Args:
        fields: The params as a dict, nested ones included.

    Returns:
        The namedtuple.
    """
    from collections import namedtuple

    def _convert(obj):
        if isinstance(obj, dict):
            converted = {k: _convert(v) for k, v in obj.items()}
            NT = namedtuple("Object", list(converted.keys()), rename=True)
            return NT(**converted)
        return obj

    return _convert(fields)
