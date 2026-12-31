"""Which classes a stored index's pickles may name.

A pickle names the classes it is made of, and it can call whatever it names. The
index loader accepts the engine's classes that an index stores and a few plain
containers. It also accepts ``getattr`` where that gives a member of one of the enums
among them, because early releases of Python 3.11 pickle a member so. A pickle that
names anything else is quarantined, as any pickle that cannot be read is, and the
thing it names is not called.

The pickles that must load come from a real build of a made-up workspace, and the
test says which classes they name, so a class a later build stores shows here. A
build of this workspace does not store every class that an index can store. So the
types declared for the two stored objects are followed as well: the loader must
accept each class they lead to, and no other class and no function of the engine.

Most of those that must not load make a folder or a file when they run, or read or
set an attribute: the plain ``pickle.loads`` shows that they do. The others only name
a class of the engine that no index stores, or hold a foreign class deep in a good
model. A class that an index may name can be changed by the file that names it: such
a file is refused, and the class is put back. Each file must hold its own object.
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import functools
import gzip
import importlib
import inspect
import io
import logging
import pickle
import re
import sys
import textwrap
import threading
import types
import typing
from collections import OrderedDict, defaultdict
from enum import Enum
from http import HTTPStatus
from pathlib import Path

import pytest
from _protocol_tree import write_gzip_pickle

import ivy_lsp
from ivy_lsp.core.analysis.requirement_graph import EdgeType
from ivy_lsp.core.analysis.test_scope import ScopedRequirementModel
from ivy_lsp.core.semantic import nodes
from ivy_lsp.core.semantic.edges import SemanticEdgeType
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.model_builder import build_semantic_model
from ivy_lsp.core.semantic.nodes import RfcRequirement, SymbolNode
from ivy_lsp.core.workspace.context import WorkspaceContext
from ivy_lsp.infra.utils.serialization import write_locked_pickle
from tests.helpers.module_table import packages_dropped
from tests.helpers.two_protocols import (
    build_indexes,
    loaded_context,
    server_resolver,
    write_ivy_files,
)

pytestmark = pytest.mark.unit

_FILES = {
    "protocol-testing/p/p_stack/p_types.ivy": (
        "type cid\ntype phase = {opened, closed}\n"
        "object frame = {\n    type this\n"
        "    object ack = {\n        variant this of frame = struct {\n"
        "            largest : cid\n        }\n    }\n}\n"
    ),
    "protocol-testing/p/p_stack/p_send.ivy": (
        "include p_types\nrelation sent(C:cid)\nindividual now : phase\n"
        "action helper(c:cid) = {}\n"
        "action send(c:cid) = {\n    call helper(c)\n}\n"
        "before send {\n    require ~sent(c)  # [rfc9999:4.1]\n}\n"
        "after send {\n    sent(c) := true;\n    ensure sent(c)\n}\n"
        "invariant [once] sent(C) | ~sent(C)\n"
    ),
    "protocol-testing/p/p_tests/p_send_test.ivy": "include p_send\nexport send\n",
    "protocol-testing/p/p_harness.ivy": "include p_send\nexport send\n",
}
_MANIFEST = """\
rfc: RFC9999
requirements:
  rfc9999:4.1:
    text: A sender MUST NOT send twice.
    section: 4.1
    level: MUST
    note: 2026-01-02
"""
_NODES = "ivy_lsp.core.semantic.nodes"
_SCOPES = "ivy_lsp.core.analysis.test_scope"
_MODEL_CLASSES = {
    "ivy_lsp.core.semantic.edges.SemanticEdgeType",
    "ivy_lsp.core.semantic.model.SemanticModel",
    f"{_NODES}.RfcAnnotation",
    f"{_NODES}.RfcRequirement",
    f"{_NODES}.SymbolNode",
    f"{_NODES}.TypeNode",
    "builtins.dict",
    "builtins.list",
    "builtins.set",
    "collections.defaultdict",
}
if SemanticEdgeType.CALLS.__reduce_ex__(pickle.HIGHEST_PROTOCOL)[0] is getattr:
    _MODEL_CLASSES.add("builtins.getattr")
_GRAPH = "ivy_lsp.core.analysis.requirement_graph"
_GRAPH_CLASSES = {
    f"{_GRAPH}.ActionNode",
    f"{_GRAPH}.EdgeType",
    f"{_GRAPH}.RequirementNode",
    f"{_GRAPH}.StateVarNode",
    f"{_GRAPH}.StateWrite",
    f"{_SCOPES}.ScopedRequirementModel",
    f"{_SCOPES}.TestScope",
    "builtins.list",
    "builtins.set",
    "collections.defaultdict",
}


class _NamesRead(pickle.Unpickler):
    """Load a pickle and keep every ``module.name`` it names."""

    def __init__(self, data: bytes) -> None:
        super().__init__(io.BytesIO(data))
        self.names: set[str] = set()

    def find_class(self, module: str, name: str):
        self.names.add(f"{module}.{name}")
        return super().find_class(module, name)


def _read(path: Path) -> tuple[object, set[str]]:
    """Return what the pickle at *path* holds and the names in it."""
    reader = _NamesRead(gzip.decompress(path.read_bytes()))
    return reader.load(), reader.names


@pytest.fixture
def built(tmp_path):
    """The made-up workspace's root, its stored index built."""
    root = tmp_path.resolve()
    write_ivy_files(root, _FILES)
    (root / "protocol-testing/p/p_requirements.yaml").write_text(_MANIFEST)
    build_indexes(root, "p")
    return root


def _index(root: Path) -> Path:
    return root / "protocol-testing" / "p" / ".ivy-index"


def _quarantined(index_dir: Path) -> list[str]:
    return sorted(p.name for p in index_dir.iterdir() if ".corrupt-" in p.name)


def test_every_class_a_built_index_names_is_accepted(built):
    index_dir = _index(built)
    model, model_names = _read(index_dir / "semantic_model.pickle.gz")
    graph, graph_names = _read(index_dir / "requirement_graph.pickle.gz")
    assert model_names == _MODEL_CLASSES
    assert graph_names == _GRAPH_CLASSES

    loaded = loaded_context(built).protocol_indexes["p"]

    assert _quarantined(index_dir) == []
    assert loaded.semantic_model.__getstate__() == model.__getstate__()
    assert loaded.requirement_graph.__getstate__() == graph.__getstate__()


def test_a_model_the_server_builds_and_stores_is_accepted(built):
    """The other writer of a stored model: the MCP process keeps the one it built."""
    index_dir = _index(built)
    folder = built / "protocol-testing" / "p"
    model = build_semantic_model(
        root=str(folder),
        find_files_fn=lambda _root: [
            str((built / name).relative_to(folder)) for name in _FILES
        ],
        include_resolver=server_resolver(built).resolve,
    )
    write_locked_pickle(
        str(index_dir), "semantic_model.pickle.gz", model, logging.getLogger(__name__)
    )
    _model, names = _read(index_dir / "semantic_model.pickle.gz")
    assert names == _MODEL_CLASSES

    loaded = loaded_context(built).protocol_indexes["p"]

    assert _quarantined(index_dir) == []
    assert loaded.semantic_model.__getstate__() == model.__getstate__()


# --- every class an index can store ---------------------------------------------

_PACKAGE_DIR = Path(ivy_lsp.__file__).parent
# Types whose values name no class, and types that do not say what they hold.
_ATOMS = {str, int, float, bool, type(None)}
_UNSAID = {typing.Any, type, dict, list, set, frozenset, tuple}


# Dataclasses with an ``id`` that no code adds to a model.
_NO_NODES = {"Mirror", "WorkspaceLayer"}


@functools.cache
def _package_trees() -> list[tuple[str, ast.Module]]:
    """Return the dotted name and the syntax tree of each module of the engine."""
    trees = []
    for path in sorted(_PACKAGE_DIR.rglob("*.py")):
        parts = path.relative_to(_PACKAGE_DIR.parent).with_suffix("").parts
        name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        trees.append((name, ast.parse(path.read_text(encoding="utf-8"))))
    return trees


def _stored_attributes(cls: type) -> list[str]:
    """Return the attributes of an instance of *cls* whose values are pickled."""
    instance = cls()
    for name, value in vars(instance).items():
        if value is None:
            setattr(instance, name, "a value")
    state = instance.__getstate__()
    # An attribute that is pickled as None whatever it holds stores nothing.
    return [name for name in vars(instance) if state.get(name) is not None]


def _declared_types(cls: type) -> dict[str, object]:
    """Return the type each stored attribute of *cls* is declared with.

    A dataclass declares its fields in its body, any other class its attributes
    where its methods first set them. One with no declared type counts as ``Any``.
    """
    if dataclasses.is_dataclass(cls):
        hints = typing.get_type_hints(cls)
        return {field.name: hints[field.name] for field in dataclasses.fields(cls)}
    declared: dict[str, object] = {}
    for base in cls.__mro__[:-1]:
        # ``nodes`` holds the names a module imports for its annotations only.
        names = {**vars(nodes), **vars(sys.modules[base.__module__])}
        found = {
            node.target.attr: ast.unparse(node.annotation)
            for node in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(base))))
            if isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Attribute)
        }
        holder = type("Holder", (), {"__annotations__": found})
        declared = {**typing.get_type_hints(holder, names), **declared}
    return {name: declared.get(name, typing.Any) for name in _stored_attributes(cls)}


def _types_in(declared: object) -> set[object]:
    """Return the types a declared type is made of, its containers left out."""
    if typing.get_origin(declared) is typing.Literal:
        return set()
    inner = [part for part in typing.get_args(declared) if part is not Ellipsis]
    return set().union(*map(_types_in, inner)) if inner else {declared}


def _node_classes() -> set[type]:
    """Return the classes with an ``id`` that some code of the engine creates.

    A model takes a node of any class, so each may be one; ``_NO_NODES`` names those
    that are not.
    """
    created = {
        node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
        for _name, tree in _package_trees()
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, (ast.Attribute, ast.Name))
    }
    found = {
        getattr(importlib.import_module(module), node.name)
        for module, tree in _package_trees()
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name in created
        # A model keeps a node by its ``id``.
        and any(
            isinstance(part, ast.AnnAssign) and ast.unparse(part.target) == "id"
            for part in node.body
        )
    }
    return {cls for cls in found if cls.__name__ not in _NO_NODES}


def _storable() -> tuple[set[type], set[tuple[str, str]]]:
    """Follow the declared types from what the two pickles hold.

    Returns:
        Every class they lead to, and the ``(class, attribute)`` of each stored
        attribute whose type does not say what it holds.
    """
    waiting = {SemanticModel, ScopedRequirementModel} | _node_classes()
    followed: set[type] = set()
    unsaid: set[tuple[str, str]] = set()
    while waiting:
        cls = waiting.pop()
        followed.add(cls)
        if issubclass(cls, Enum):
            continue
        for name, declared in _declared_types(cls).items():
            held = _types_in(declared)
            if held & _UNSAID:
                unsaid.add((cls.__name__, name))
            waiting |= held - _UNSAID - _ATOMS - followed
    return followed, unsaid


def _model_with(value: object) -> SemanticModel:
    """A model whose one node, ``x``, has *value* for its kind."""
    model = SemanticModel()
    model.add_node(
        SymbolNode(id="x", name="x", qualified_name="x", kind=value, file="", line=0)
    )
    return model


def test_every_class_an_index_can_store_is_accepted(built, caplog):
    """A class that a stored type gains, or a new node class, needs no list here."""
    storable, unsaid = _storable()
    # Nodes are declared ``Any``, and are the classes ``_node_classes`` finds; the
    # cached scopes hold the graph's own requirements. Declare what any other holds.
    assert unsaid == {
        ("SemanticModel", "_nodes"),
        ("SemanticModel", "_nodes_by_name"),
        ("SemanticModel", "_nodes_by_type"),
        ("ScopedRequirementModel", "_scope_cache"),
    }
    built_names = {name for name in _MODEL_CLASSES | _GRAPH_CLASSES if "ivy" in name}
    assert built_names <= {f"{cls.__module__}.{cls.__qualname__}" for cls in storable}
    index_dir = _index(built)
    stored = sorted(storable, key=lambda cls: cls.__qualname__)
    write_gzip_pickle(index_dir / "semantic_model.pickle.gz", _model_with(stored))

    with caplog.at_level(logging.WARNING):
        loaded = loaded_context(built).protocol_indexes["p"]

    assert _quarantined(index_dir) == [], caplog.text
    assert loaded.semantic_model.get_node("x").kind == stored


def test_no_other_class_and_no_function_of_the_engine_is_accepted(built):
    storable, _unsaid = _storable()
    others = {
        (module, node.name)
        for module, tree in _package_trees()
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    } - {(cls.__module__, cls.__qualname__) for cls in storable}
    assert len(others) > 1000
    path = _index(built) / "semantic_model.pickle.gz"
    accepted = []
    for module, name in sorted(others):
        path.write_bytes(gzip.compress(_named(module, name) + pickle.STOP))
        if loaded_context(built).protocol_indexes["p"].semantic_model is not None:
            accepted.append(f"{module}.{name}")
    assert accepted == []


def test_the_plain_containers_are_accepted(built):
    index_dir = _index(built)
    stored = {
        "defaultdict": defaultdict(list, {"a": [1]}),
        "of sets": defaultdict(set, {"a": {1}}),
        "of dicts": defaultdict(dict, {"a": {"b": 1}}),
        "of frozen sets": defaultdict(frozenset, {"a": frozenset({1})}),
        "ordered": OrderedDict([("b", 1), ("a", 2)]),
        "classes": [list, set, dict, frozenset],
    }
    write_gzip_pickle(index_dir / "semantic_model.pickle.gz", _model_with(stored))

    loaded = loaded_context(built).protocol_indexes["p"]

    assert loaded.semantic_model.get_node("x").kind == stored
    assert _quarantined(index_dir) == []


def test_a_model_with_edge_types_pickled_by_name_is_accepted(built, monkeypatch):
    """What an early release of Python 3.11 writes for a member of an enum."""
    index_dir = _index(built)
    path = index_dir / "semantic_model.pickle.gz"
    model, _names = _read(path)

    def _by_name(member, _protocol):
        return getattr, (type(member), member.name)

    monkeypatch.setattr(SemanticEdgeType, "__reduce_ex__", _by_name)
    write_gzip_pickle(path, model)
    _model, names = _read(path)
    assert names == _MODEL_CLASSES | {"builtins.getattr"}

    loaded = loaded_context(built).protocol_indexes["p"]

    assert _quarantined(index_dir) == []
    assert loaded.semantic_model.__getstate__() == model.__getstate__()


# --- payloads that run something -------------------------------------------------


def _text(value: str) -> bytes:
    raw = value.encode()
    return pickle.BINUNICODE + len(raw).to_bytes(4, "little") + raw


def _named(module: str, name: str) -> bytes:
    """The start of a pickle: what *name* of *module* stands for."""
    return b"".join(
        [pickle.PROTO + b"\x04", _text(module), _text(name), pickle.STACK_GLOBAL]
    )


def _call(module: str, name: str, *args: object) -> bytes:
    """A pickle that calls *name* of *module* with *args* when it is loaded."""
    arguments = pickle.dumps(args, protocol=3)[2:-1]
    return _named(module, name) + arguments + pickle.REDUCE + pickle.STOP


_SERIALIZATION = "ivy_lsp.infra.utils.serialization"
_LOOKALIKE = "ivy_lsp_lookalike"
# (id, module, name, arguments given the marker's path)
_ATTACKS = [
    ("os function", "posix", "mkdir", lambda m: (m,)),
    (
        "eval",
        "builtins",
        "eval",
        lambda m: (f"__import__('os').mkdir({m!r})",),
    ),
    ("other name of a listed module", "builtins", "open", lambda m: (m, "w")),
    ("foreign class", "logging", "FileHandler", lambda m: (m,)),
    ("module of the engine's module", _SERIALIZATION, "os.mkdir", lambda m: (m,)),
    ("engine function", _SERIALIZATION, "write_atomic", lambda m: (m, "text")),
    (
        "class the engine imports",
        "ivy_lsp.infra.utils.private_files",
        "RotatingFileHandler",
        lambda m: (m,),
    ),
    ("package named like the engine", _LOOKALIKE, "Maker", lambda m: (m,)),
    (
        "engine class that opens a file",
        "ivy_lsp.infra.observability.handlers",
        "DebugTracer",
        lambda m: (m,),
    ),
]


@pytest.fixture
def lookalike():
    """A loaded module whose name only starts as the engine's does."""
    module = types.ModuleType(_LOOKALIKE)

    class Maker:
        def __init__(self, path: str) -> None:
            Path(path).mkdir()

    Maker.__module__, Maker.__qualname__ = _LOOKALIKE, "Maker"
    module.Maker = Maker
    with packages_dropped(_LOOKALIKE):
        sys.modules[_LOOKALIKE] = module
        yield


@pytest.fixture
def tracer_undone():
    """Put back the trace logger, which the plain load of a ``DebugTracer`` sets up."""
    tracer_log = logging.getLogger("ivy_lsp.debug_trace")
    handlers = tracer_log.handlers[:]
    propagate, level = tracer_log.propagate, tracer_log.level
    yield
    for handler in tracer_log.handlers[:]:
        if handler not in handlers:
            handler.close()
    tracer_log.handlers[:] = handlers
    tracer_log.propagate = propagate
    tracer_log.setLevel(level)


@pytest.mark.usefixtures("lookalike", "tracer_undone")
@pytest.mark.parametrize("artifact", ["semantic_model", "requirement_graph"])
@pytest.mark.parametrize(
    "module,name,arguments",
    [row[1:] for row in _ATTACKS],
    ids=[row[0] for row in _ATTACKS],
)
def test_a_pickle_that_would_run_something_does_not(
    built, tmp_path, caplog, artifact, module, name, arguments
):
    control, marker = tmp_path / "control", tmp_path / "marker"
    pickle.loads(_call(module, name, *arguments(str(control))))
    assert control.exists(), "the payload runs nothing, so the test proves nothing"
    index_dir = _index(built)
    path = index_dir / f"{artifact}.pickle.gz"
    payload = gzip.compress(_call(module, name, *arguments(str(marker))))
    path.write_bytes(payload)

    with caplog.at_level(logging.WARNING):
        loaded = loaded_context(built).protocol_indexes["p"]

    assert not marker.exists(), "loading the index ran the payload"
    assert getattr(loaded, artifact) is None
    other = {"semantic_model", "requirement_graph"} - {artifact}
    assert getattr(loaded, other.pop()) is not None
    [moved] = _quarantined(index_dir)
    assert (index_dir / moved).read_bytes() == payload
    assert re.search(
        rf"Quarantined {artifact} pickle for protocol p "
        rf"\(unloadable \(UnpicklingError: .*{re.escape(f'{module}.{name}')}",
        caplog.text,
    ), caplog.text


def test_the_module_of_a_refused_name_is_not_imported(built, tmp_path, monkeypatch):
    marker = tmp_path / "marker"
    (tmp_path / "acts_when_imported.py").write_text(
        f"open({str(marker)!r}, 'w').close()\nclass Thing:\n    pass\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    payload = _named("acts_when_imported", "Thing") + pickle.STOP
    with packages_dropped("acts_when_imported"):
        assert pickle.loads(payload).__name__ == "Thing"
    marker.unlink()
    path = _index(built) / "semantic_model.pickle.gz"
    path.write_bytes(gzip.compress(payload))

    with packages_dropped("acts_when_imported"):
        loaded = loaded_context(built).protocol_indexes["p"]

    assert loaded.semantic_model is None
    assert not marker.exists(), "loading the index imported the module"


def test_a_pickle_cannot_change_an_engine_class_no_index_stores(
    built, monkeypatch, caplog
):
    """A pickle's state can set attributes on a class; it needs the class first."""
    has_index = WorkspaceContext.has_index
    # So that the class is mended after the test.
    monkeypatch.setattr(WorkspaceContext, "has_index", has_index)
    payload = b"".join(
        [
            _named("ivy_lsp.core.workspace.context", "WorkspaceContext"),
            pickle.MARK + pickle.NONE + pickle.EMPTY_DICT,
            _text("has_index") + pickle.NEWTRUE + pickle.SETITEM,
            pickle.TUPLE + pickle.BUILD + pickle.STOP,
        ]
    )
    assert pickle.loads(payload).has_index is True
    WorkspaceContext.has_index = has_index
    index_dir = _index(built)
    (index_dir / "semantic_model.pickle.gz").write_bytes(gzip.compress(payload))

    with caplog.at_level(logging.WARNING):
        loaded = loaded_context(built).protocol_indexes["p"]

    assert WorkspaceContext.has_index is has_index
    assert loaded.semantic_model is None
    assert len(_quarantined(index_dir)) == 1
    assert "it names ivy_lsp.core.workspace.context.WorkspaceContext," in caplog.text


def test_a_foreign_class_deep_in_a_good_model_refuses_the_whole_file(built):
    index_dir = _index(built)
    path = index_dir / "semantic_model.pickle.gz"
    model, _names = _read(path)
    model.add_node(
        SymbolNode(
            id="x",
            name="x",
            qualified_name="x",
            kind="action",
            file="x.ivy",
            line=Path("a path, which no build stores"),
        )
    )
    write_gzip_pickle(path, model)

    context = WorkspaceContext.load(str(built))

    assert context.protocol_indexes["p"].semantic_model is None
    assert len(_quarantined(index_dir)) == 1


@pytest.mark.parametrize(
    "holder,name",
    [
        (SemanticModel, "add_node"),
        (dict, "fromkeys"),
        (SemanticEdgeType, "mro"),
        (SemanticEdgeType, "__members__"),
        (SemanticEdgeType.CALLS, "value"),
    ],
    ids=[
        "another class of the engine",
        "class outside the engine",
        "method of an enum",
        "attribute of an enum",
        "attribute of a member",
    ],
)
def test_getattr_gives_nothing_but_a_member_of_an_engine_enum(
    built, caplog, holder, name
):
    payload = _call("builtins", "getattr", holder, name)
    assert pickle.loads(payload) == getattr(holder, name)
    index_dir = _index(built)
    (index_dir / "semantic_model.pickle.gz").write_bytes(gzip.compress(payload))

    with caplog.at_level(logging.WARNING):
        loaded = loaded_context(built).protocol_indexes["p"]

    assert loaded.semantic_model is None
    assert len(_quarantined(index_dir)) == 1
    assert (
        "unloadable (UnpicklingError: it asks builtins.getattr for something other "
        "than a member of an enum the engine defines)"
    ) in caplog.text


def test_an_enum_from_outside_the_engine_is_refused_by_its_name(built, caplog):
    payload = _call("builtins", "getattr", HTTPStatus, "OK")
    assert pickle.loads(payload) is HTTPStatus.OK
    index_dir = _index(built)
    (index_dir / "semantic_model.pickle.gz").write_bytes(gzip.compress(payload))

    with caplog.at_level(logging.WARNING):
        loaded = loaded_context(built).protocol_indexes["p"]

    assert loaded.semantic_model is None
    assert len(_quarantined(index_dir)) == 1
    assert "UnpicklingError: it names http.HTTPStatus, which" in caplog.text


# --- files that change a class they may name ------------------------------------

_CALLS = _call("builtins", "getattr", SemanticEdgeType, "CALLS")[:-1]


def _set(target: bytes, name: str, value: bytes) -> bytes:
    """The start of a pickle that sets one attribute of what *target* loads."""
    state = pickle.MARK + pickle.NONE + pickle.EMPTY_DICT + _text(name) + value
    return target + state + pickle.SETITEM + pickle.TUPLE + pickle.BUILD + pickle.POP


# (id, what is changed, its attribute, the pickle that says it, the new value)
_CHANGES = [
    ("method", SymbolNode, "__init__", None, pickle.NEWTRUE),
    ("equal value", RfcRequirement, "testable", None, pickle.BININT1 + b"\x01"),
    ("new attribute", SymbolNode, "extra", None, pickle.NEWTRUE),
    ("name", SymbolNode, "__name__", None, _text("Other")),
    ("qualified name", SymbolNode, "__qualname__", None, _text("Other")),
    ("members of an enum", EdgeType, "_member_map_", None, pickle.EMPTY_DICT),
    (
        "bases of an enum",
        SemanticEdgeType,
        "__bases__",
        None,
        _named(_NODES, "SymbolNode") + pickle.TUPLE1,
    ),
    ("value of a member", SemanticEdgeType.CALLS, "_value_", _CALLS, _text("Other")),
    ("new in a member", SemanticEdgeType.CALLS, "extra", _CALLS, pickle.NEWTRUE),
    (
        "class of a member",
        SemanticEdgeType.CALLS,
        "__class__",
        _CALLS,
        _named(_GRAPH, "EdgeType"),
    ),
    (
        "equal dict of a member",
        SemanticEdgeType.CALLS,
        "__dict__",
        _CALLS,
        pickle.dumps(dict(vars(SemanticEdgeType.CALLS)), protocol=2)[2:-1],
    ),
]


def _held(owner: object) -> tuple:
    """Which objects *owner* holds now, of all that a pickle can set on it."""
    names = ("__bases__", "__name__", "__qualname__", "__class__")
    held = {name: id(value) for name, value in vars(owner).items()}
    # What ``vars`` gives of a class is made anew at each call.
    own = None if isinstance(owner, type) else id(vars(owner))
    return held, own, [id(getattr(owner, name, None)) for name in names]


@contextlib.contextmanager
def _mended(owner: object, name: str):
    """Put the attribute *name* of *owner* back at the end, whatever was done."""
    had, value = hasattr(owner, name), getattr(owner, name, None)
    try:
        yield
    finally:
        if had:
            setattr(owner, name, value)
        elif hasattr(owner, name):
            delattr(owner, name)


@pytest.mark.parametrize(
    "owner,name,target,value",
    [row[1:] for row in _CHANGES],
    ids=[row[0] for row in _CHANGES],
)
@pytest.mark.parametrize("ending", ["good model", "refused name"])
def test_a_class_a_file_changes_is_put_back_and_the_file_refused(
    built, caplog, owner, name, target, value, ending
):
    """The file holds a good model beside, or a name that is refused already."""
    index_dir = _index(built)
    path = index_dir / "semantic_model.pickle.gz"
    if target is None:
        target = _named(owner.__module__, owner.__qualname__)
    changes = _set(target, name, value)
    if ending == "good model":
        payload = gzip.decompress(path.read_bytes())[:-1] + changes + pickle.STOP
        why = "it changed <"
    else:
        payload = changes + _named("logging", "FileHandler") + pickle.STOP
        why = "it names logging."
    before = _held(owner)
    with _mended(owner, name):
        pickle.loads(changes + pickle.NONE + pickle.STOP)
        assert _held(owner) != before, "the file changes nothing"
    assert _held(owner) == before
    path.write_bytes(gzip.compress(payload))

    with _mended(owner, name), caplog.at_level(logging.WARNING):
        loaded = loaded_context(built).protocol_indexes["p"]
        assert _held(owner) == before

    assert loaded.semantic_model is None
    assert loaded.requirement_graph is not None
    assert len(_quarantined(index_dir)) == 1
    assert f"UnpicklingError: {why}" in caplog.text


def test_every_class_is_put_back_when_one_makes_another_unreadable(built):
    """An enum's member is read through its class, and may be given another's."""
    index_dir = _index(built)
    other = _named(SemanticEdgeType.__module__, "SemanticEdgeType")
    reads = _call("builtins", "getattr", EdgeType, "READS")[:-1]
    payload = (
        _set(reads, "__class__", other)
        + _set(other, "__getattribute__", _named("builtins", "dict"))
        + _set(_named(_NODES, "SymbolNode"), "extra", pickle.NEWTRUE)
    )
    (index_dir / "semantic_model.pickle.gz").write_bytes(
        gzip.compress(payload + pickle.NONE + pickle.STOP)
    )
    member = EdgeType.READS

    loaded_context(built)

    try:
        assert "__getattribute__" not in vars(SemanticEdgeType)
        assert "extra" not in vars(SymbolNode)
        assert type(member) is EdgeType
    finally:
        for cls, name in (
            (SemanticEdgeType, "__getattribute__"),
            (SymbolNode, "extra"),
        ):
            if name in vars(cls):
                type.__delattr__(cls, name)
        object.__setattr__(member, "__class__", EdgeType)


def test_two_members_given_one_dict_get_their_own_back(built):
    index_dir = _index(built)
    owners = [EdgeType.READS, EdgeType.WRITES]
    held = [(vars(owner), dict(vars(owner))) for owner in owners]
    shared = pickle.BINGET + b"\x07"
    payload = pickle.EMPTY_DICT + pickle.BINPUT + b"\x07" + pickle.POP
    for owner in owners:
        member = _call("builtins", "getattr", EdgeType, owner.name)[:-1]
        payload += _set(member, "__dict__", shared)
    (index_dir / "semantic_model.pickle.gz").write_bytes(
        gzip.compress(payload + pickle.NONE + pickle.STOP)
    )

    loaded_context(built)

    try:
        assert [dict(vars(owner)) for owner in owners] == [was for _, was in held]
        assert vars(owners[0]) is not vars(owners[1])
    finally:
        for owner, (own, was) in zip(owners, held):
            owner.__dict__ = own
            own.update(was)


def test_what_a_file_sets_on_getattr_ends_with_its_load(built, caplog):
    index_dir = _index(built)
    path = index_dir / "semantic_model.pickle.gz"
    good = gzip.decompress(path.read_bytes())
    default = _text("CALLS") + pickle.TUPLE1
    path.write_bytes(
        gzip.compress(
            _set(_named("builtins", "getattr"), "__defaults__", default) + good
        )
    )
    assert loaded_context(built).protocol_indexes["p"].semantic_model is not None

    path.write_bytes(gzip.compress(_call("builtins", "getattr", SemanticEdgeType)))
    with caplog.at_level(logging.WARNING):
        loaded = loaded_context(built).protocol_indexes["p"]

    assert loaded.semantic_model is None
    assert "unloadable (TypeError: " in caplog.text


def test_what_python_adds_to_a_class_on_first_use_is_no_change(built, monkeypatch):
    """Another thread may write a pickle, or read a class's annotations, meanwhile."""
    for cls, name in (
        (SymbolNode, "__slotnames__"),
        (ScopedRequirementModel, "__annotations__"),
    ):
        if name in vars(cls):
            delattr(cls, name)
    set_state = SemanticModel.__setstate__

    def _meanwhile(model, state):
        pickle.dumps(SymbolNode("x", "x", "x", "x", "", 0))
        assert "__slotnames__" in vars(SymbolNode)
        getattr(ScopedRequirementModel, "__annotations__", None)
        set_state(model, state)

    monkeypatch.setattr(SemanticModel, "__setstate__", _meanwhile)

    assert loaded_context(built).protocol_indexes["p"].semantic_model is not None
    assert _quarantined(_index(built)) == []


def test_two_loads_do_not_overlap(built, monkeypatch):
    """One would note a class that the other's file has changed for a moment."""
    both_inside = threading.Barrier(2)
    met = []
    set_state = SemanticModel.__setstate__

    def _wait_for_the_other(model, state):
        with contextlib.suppress(threading.BrokenBarrierError):
            both_inside.wait(timeout=0.5)
            met.append(True)
        set_state(model, state)

    monkeypatch.setattr(SemanticModel, "__setstate__", _wait_for_the_other)
    loads = [threading.Thread(target=loaded_context, args=(built,)) for _ in range(2)]
    for load in loads:
        load.start()
    for load in loads:
        load.join()

    assert met == []
    assert _quarantined(_index(built)) == []


@pytest.mark.parametrize("artifact", ["semantic_model", "requirement_graph"])
def test_a_file_that_holds_another_object_is_refused(built, caplog, artifact):
    index_dir = _index(built)
    files = {
        name: index_dir / f"{name}.pickle.gz"
        for name in ("semantic_model", "requirement_graph")
    }
    path = files.pop(artifact)
    [other] = files.values()
    path.write_bytes(other.read_bytes())

    with caplog.at_level(logging.WARNING):
        loaded = loaded_context(built).protocol_indexes["p"]

    assert getattr(loaded, artifact) is None
    held, wanted = "ScopedRequirementModel", "SemanticModel"
    if artifact == "requirement_graph":
        held, wanted = wanted, held
    assert f"UnpicklingError: it holds a {held}, not a {wanted}" in caplog.text
    [moved] = _quarantined(index_dir)
    assert moved.startswith(path.name)
