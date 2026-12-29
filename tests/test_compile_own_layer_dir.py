"""The compile worker compiles in the file's own layer directory (Engine Landing 25).

Map #9 ticket 31, step B (rulings 1, 2 and 4) with the user's plan-time
rulings P1-P3. One staging lookup -- ``staging_target_for``, whose path
``resolve_staging_path`` returns -- keyed by ``realpath``, decides the CWD of
all three compilers (``ivy_check``, ``ivyc`` and the Tier-3 compile worker):

- a file in a layer compiles in that layer's staging directory
  (``layer:<id>``);
- in a layered workspace, a file in no layer, or a mapped file whose staged
  copy is missing (P2), compiles in its own source directory
  (``source_dir``), never the flat root;
- an unlayered workspace, or no resolver at all (P3), compiles in the flat
  root when the basename is staged there (``flat``), else in the file's own
  directory (``source_dir``).

``ivyc`` runs in a compile folder that mirrors that directory -- the same
entries, linked to the same real files -- and is removed when it ends.

``CompilerManager`` resolves the directory in the parent at submission and
hands the worker a plain ``cwd``; the resolver never crosses the spawn
boundary. The label rides the ``Compilation completed`` and ``Compilation
timed out`` records, in their data and their human line (P1).

The clash fixture models the live defect, ``redefining byte (from
apt_byte_stream.ivy: line 11)``: two layers hold a same-basename include
that defines different symbols, and the flat root (one symlink per basename,
first by sort order) hands one layer's test the other layer's copy.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import ivy_lsp
from ivy_lsp.core import verification
from ivy_lsp.core.compilation import compiler_manager as cm
from ivy_lsp.core.compilation.ir import CompiledModuleIR
from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.ivy_run import IvyRunner, RunWorkspace
from tests.helpers.fake_compile_process import FakeConn, FakeProcess
from tests.helpers.layered_workspace import (
    QUIC_TEST,
    clash_workspace,
    lonely_test,
    make_layer_workspace,
)
from tests.helpers.real_compiles import (
    assert_compile_succeeded,
    manager_over,
    only_record,
    run_worker,
    spied_records,
)
from tests.helpers.scripted_interpreter import ScriptedInterpreter

pytestmark = pytest.mark.unit


@pytest.fixture
def clash(tmp_path):
    """Yield ``(ws, resolver)`` over the clash workspace, then unstage it."""
    ws, resolver = clash_workspace(tmp_path)
    try:
        yield ws, resolver
    finally:
        resolver.cleanup_staging()


@pytest.fixture(params=["layer", "source_dir", "flat"])
def case(request, tmp_path):
    """Yield one file per staging label, with the CWD it must compile in."""
    if request.param == "flat":
        ws = make_layer_workspace(tmp_path)
        resolver = IncludeResolver(str(ws))  # unlayered
        resolver.create_staging_directory()
    else:
        ws, resolver = clash_workspace(tmp_path)
    try:
        if request.param == "flat":
            path = ws / "protocol-testing" / "apt" / "apt_model.ivy"
            label, cwd = "flat", resolver.staging_dir
        elif request.param == "layer":
            path = ws / "protocol-testing" / "quic" / "quic_test.ivy"
            label, cwd = "layer:quic", resolver.partition_staging["quic"]
        else:
            path = lonely_test(ws)
            label, cwd = "source_dir", os.path.dirname(os.path.realpath(path))
        yield SimpleNamespace(resolver=resolver, path=str(path), label=label, cwd=cwd)
    finally:
        resolver.cleanup_staging()


def _compile_real(resolver, path):
    """Compile *path* in a real spawned child; return ``(ir, records)``."""
    mgr = manager_over(resolver)
    try:
        with spied_records() as records:
            ir = mgr.compile_sync(Path(path).read_text(), path)
    finally:
        mgr.shutdown()
    return ir, records


@contextmanager
def _faked_spawn(case, *, payload=None, ready=True):
    """Yield ``(manager, records, spawn args)`` over *case*, the child faked."""
    mgr = manager_over(case.resolver, timeout=5.0)
    spawned = []

    class _Process(FakeProcess):
        def __init__(self, *args, **kwargs):
            super().__init__()
            spawned.append(kwargs["args"])

    try:
        with patch.object(cm, "multiprocessing") as mp, spied_records() as records:
            ctx = mp.get_context.return_value
            ctx.Pipe = lambda duplex=False: (FakeConn(ready, payload), FakeConn())
            ctx.Process = _Process
            yield mgr, records, spawned
    finally:
        mgr.shutdown()


def _compile_faked(mgr, path):
    """Submit one compile of *path* and wait for its callback."""
    done = threading.Event()
    mgr.compile_async("#lang ivy1.7\n", path, lambda ir: done.set())
    assert done.wait(10), "compile_async never called back"


# -- spec test 1: two layers holding the same include basename ---------------


class TestTwoLayersSameBasename:
    def test_flat_root_cwd_reproduces_the_redefining_collision(self, clash, tmp_path):
        """Witness: in the flat root, the quic test is handed apt's shared.ivy."""
        ws, resolver = clash
        path = ws / "protocol-testing" / "quic" / "quic_test.ivy"
        scratch = tmp_path / "scratch"
        scratch.mkdir()

        ir = run_worker(QUIC_TEST, str(path), resolver.staging_dir, str(scratch))

        assert ir.success is False
        assert "redefining byte (from shared.ivy" in "\n".join(ir.errors)

    @pytest.mark.parametrize(
        "layer, name", [("quic", "quic_test.ivy"), ("apt", "apt_test.ivy")]
    )
    def test_each_layer_test_compiles_against_its_own_copy(self, clash, layer, name):
        ws, resolver = clash
        path = str(ws / "protocol-testing" / layer / name)

        ir, records = _compile_real(resolver, path)

        assert_compile_succeeded(ir)
        assert not any("redefining" in e for e in ir.errors)
        prepared = only_record(records, "Compilation process prepared")["data"]
        assert prepared["cwd"] == resolver.partition_staging[layer]
        assert prepared["staging"] == f"layer:{layer}"


# -- spec test 2: a file in no layer, in a layered workspace -----------------


def test_file_in_no_layer_compiles_in_its_own_directory(clash):
    """Ruling 4 and its conditional: own directory, stdlib with no symlink."""
    ws, resolver = clash
    lonely = lonely_test(ws).parent
    before = sorted(os.listdir(lonely))
    assert "order.ivy" not in before  # nothing staged the stdlib here

    ir, records = _compile_real(resolver, str(lonely_test(ws)))

    # Its include of `order` resolved through Ivy's own stdlib fallback, and
    # its `shared` was its sibling (the flat root's is apt's, defining byte).
    assert_compile_succeeded(ir)
    prepared = only_record(records, "Compilation process prepared")["data"]
    assert prepared["cwd"] == os.path.realpath(lonely)
    assert prepared["staging"] == "source_dir"
    assert sorted(os.listdir(lonely)) == before


def test_symlink_to_a_file_in_no_layer_compiles_in_the_real_directory(clash):
    """Ruling 4: the real file's directory, as the parser's same-dir step reads it.

    The link's own directory holds no ``shared.ivy``; only the real file's
    directory has the sibling the test includes.
    """
    ws, resolver = clash
    real = os.path.realpath(lonely_test(ws))
    links = ws / "links"
    links.mkdir()
    link = links / "via_link.ivy"
    link.symlink_to(real)
    assert os.path.dirname(real) != os.path.realpath(links)

    assert verification.staging_target_for(
        str(link), resolver.staging_dir, resolver
    ) == (real, "source_dir")

    ir, records = _compile_real(resolver, str(link))

    assert_compile_succeeded(ir)
    prepared = only_record(records, "Compilation process prepared")["data"]
    assert prepared["cwd"] == os.path.dirname(real)
    assert prepared["staging"] == "source_dir"


# -- spec test 3: an unlayered workspace -------------------------------------


def test_unlayered_workspace_compiles_in_the_flat_root(tmp_path):
    """apt_model includes files from two other directories: only flat has both."""
    ws = make_layer_workspace(tmp_path)
    resolver = IncludeResolver(str(ws))
    flat = resolver.create_staging_directory()
    try:
        path = str(ws / "protocol-testing" / "apt" / "apt_model.ivy")

        ir, records = _compile_real(resolver, path)
    finally:
        resolver.cleanup_staging()

    assert_compile_succeeded(ir)
    prepared = only_record(records, "Compilation process prepared")["data"]
    assert prepared["cwd"] == flat
    assert prepared["staging"] == "flat"


# -- spec test 4: the records name the staging (P1) --------------------------


def test_prepared_record_carries_cwd_and_staging(case):
    ok = CompiledModuleIR(success=True, source_file=case.path)
    with _faked_spawn(case, payload=ok) as (mgr, records, _):
        _compile_faked(mgr, case.path)

    prepared = only_record(records, "Compilation process prepared")
    assert prepared["data"] == {
        "filepath": case.path,
        "cwd": case.cwd,
        "staging": case.label,
    }


def test_completed_record_on_success_names_the_staging(case):
    ok = CompiledModuleIR(success=True, source_file=case.path)
    with _faked_spawn(case, payload=ok) as (mgr, records, _):
        _compile_faked(mgr, case.path)

    rec = only_record(records, "Compilation completed")
    assert rec["message"] == f"Compilation completed: staging={case.label}"
    assert rec["data"] == {
        "filepath": case.path,
        "success": True,
        "staging": case.label,
    }


def test_completed_record_on_compile_error_appends_the_staging(case):
    reason = "quic_test.ivy(3): error: redefining byte"
    child = CompiledModuleIR.empty(
        case.path, errors=[f"{reason}\n(from shared.ivy: line 2)"]
    )
    with _faked_spawn(case, payload=child) as (mgr, records, _):
        _compile_faked(mgr, case.path)

    rec = only_record(records, "Compilation completed")
    assert rec["message"] == (
        f"Compilation completed: cause=compile_error reason={reason} "
        f"staging={case.label}"
    )
    assert rec["data"] == {
        "filepath": case.path,
        "success": False,
        "cause": "compile_error",
        "reason": reason,
        "staging": case.label,
    }


def test_timed_out_record_names_the_staging(case):
    with _faked_spawn(case, ready=False) as (mgr, records, _):
        _compile_faked(mgr, case.path)

    rec = only_record(records, "Compilation timed out")
    assert rec["message"] == f"Compilation timed out: staging={case.label}"
    assert rec["data"] == {
        "filepath": case.path,
        "timeout_s": 5.0,
        "staging": case.label,
    }


# -- spec test 5: the three compilers' CWD for one file are equal ------------


async def test_the_three_compilers_share_one_folder(case):
    staging_dir = case.resolver.staging_dir
    started: list[tuple[str, dict[str, str]]] = []

    def read_the_folder(call):
        # Read while the run is in place: a compile folder is gone after it.
        entries = {
            e.name: os.path.realpath(e.path)
            for e in os.scandir(call.cwd)
            if e.name not in ("build", "compile")
        }
        started.append((call.cwd, entries))

    interpreter = ScriptedInterpreter(during_run=read_the_folder)
    runner = IvyRunner(interpreter, lambda: RunWorkspace(case.resolver, staging_dir))
    await runner.check(case.path)
    await runner.compile(case.path, target="test")
    (check_cwd, _), (ivyc_cwd, ivyc_entries) = started

    ok = CompiledModuleIR(success=True, source_file=case.path)
    with _faked_spawn(case, payload=ok) as (mgr, _, spawned):
        _compile_faked(mgr, case.path)
    (args,) = spawned

    assert check_cwd == args[3] == case.cwd
    # ivyc's folder mirrors it: the same entries, to the same files.
    assert ivyc_cwd != case.cwd
    assert ivyc_entries == {
        e.name: os.path.realpath(e.path)
        for e in os.scandir(case.cwd)
        if e.name not in ("build", "compile")
    }
    # Ruling 2: the child gets a plain directory, never the resolver.
    assert len(args) == 6
    assert all(arg is not case.resolver for arg in args)


# -- the lookup's own rulings ------------------------------------------------


def test_layer_lookup_keys_by_realpath(clash, tmp_path):
    """Ruling 1: a file reached through a symlinked path still finds its layer."""
    ws, resolver = clash
    alias = tmp_path / "alias"
    alias.symlink_to(ws, target_is_directory=True)
    via_alias = str(alias / "protocol-testing" / "quic" / "quic_test.ivy")
    assert os.path.abspath(via_alias) != os.path.realpath(via_alias)

    assert verification.staging_target_for(
        via_alias, resolver.staging_dir, resolver
    ) == (
        os.path.join(resolver.partition_staging["quic"], "quic_test.ivy"),
        "layer:quic",
    )


def _flat_with(tmp_path, src):
    """Return a flat root that stages *src*'s basename."""
    flat = tmp_path / "staging"
    flat.mkdir()
    (flat / src.name).symlink_to(src)
    return str(flat)


def _source(tmp_path, rel="workspace/quic/model.ivy"):
    """Write a minimal source file at *rel* under *tmp_path*."""
    src = tmp_path / rel
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_text("#lang ivy1.7\n")
    return src


@pytest.mark.parametrize(
    "has_layer_dir", [True, False], ids=["layer-dir-lacks-the-file", "no-layer-dir"]
)
def test_mapped_file_without_a_staged_copy_uses_its_own_directory(
    tmp_path, has_layer_dir
):
    """P2: mapped to a layer, no staged copy -- own directory, never flat."""
    src = _source(tmp_path)
    flat = _flat_with(tmp_path, src)
    empty = tmp_path / "staging" / "layer_quic"
    empty.mkdir()
    resolver = SimpleNamespace(
        file_to_layer={str(src.resolve()): "quic"},
        partition_staging={"quic": str(empty)} if has_layer_dir else {},
    )
    real = os.path.realpath(src)

    assert verification.resolve_staging_path(str(src), flat, resolver) == real
    assert verification.staging_target_for(str(src), flat, resolver) == (
        real,
        "source_dir",
    )


def test_layered_workspace_file_in_no_layer_skips_the_flat_root(tmp_path):
    """Ruling 4: the flat fallback is for unlayered workspaces only."""
    src = _source(tmp_path)
    flat = _flat_with(tmp_path, src)
    other = str(tmp_path / "workspace" / "apt" / "other.ivy")
    resolver = SimpleNamespace(
        file_to_layer={other: "apt"},
        partition_staging={"apt": str(tmp_path / "staging")},
    )
    real = os.path.realpath(src)

    assert verification.resolve_staging_path(str(src), flat, resolver) == real
    assert verification.staging_target_for(str(src), flat, resolver) == (
        real,
        "source_dir",
    )


@pytest.mark.parametrize(
    "resolver",
    [None, SimpleNamespace(file_to_layer={}, partition_staging={})],
    ids=["no-resolver", "unlayered-resolver"],
)
def test_unlayered_or_no_resolver_labels_flat_then_source_dir(tmp_path, resolver):
    """P3 and the unlayered case: flat when staged, else the file itself."""
    src = _source(tmp_path)
    flat = _flat_with(tmp_path, src)
    unstaged = _source(tmp_path, "workspace/quic/unstaged.ivy")

    assert verification.staging_target_for(str(src), flat, resolver) == (
        os.path.join(flat, "model.ivy"),
        "flat",
    )
    assert verification.staging_target_for(str(unstaged), flat, resolver) == (
        str(unstaged),
        "source_dir",
    )


class _RecordingLock:
    """A ``staging_lock`` stand-in that records when it is held."""

    def __init__(self):
        self.held = False
        self.acquisitions = 0

    def __enter__(self):
        self.held = True
        self.acquisitions += 1
        return self

    def __exit__(self, *exc):
        self.held = False
        return False


class _LockCheckedMap(dict):
    """A resolver map that counts its reads made without *lock* held."""

    def __init__(self, lock, items):
        super().__init__(items)
        self._lock = lock
        self.reads = 0
        self.unlocked_reads = 0

    def _read(self):
        self.reads += 1
        self.unlocked_reads += not self._lock.held

    def __len__(self):
        self._read()
        return super().__len__()

    def __contains__(self, key):
        self._read()
        return super().__contains__(key)

    def __getitem__(self, key):
        self._read()
        return super().__getitem__(key)

    def get(self, key, default=None):
        self._read()
        return super().get(key, default)


def test_lookup_reads_the_maps_under_the_staging_lock(tmp_path):
    src = _source(tmp_path)
    layer_dir = tmp_path / "layer_quic"
    layer_dir.mkdir()
    (layer_dir / "model.ivy").symlink_to(src)
    lock = _RecordingLock()
    file_to_layer = _LockCheckedMap(lock, {str(src.resolve()): "quic"})
    partition = _LockCheckedMap(lock, {"quic": str(layer_dir)})
    resolver = SimpleNamespace(
        staging_lock=lock, file_to_layer=file_to_layer, partition_staging=partition
    )

    assert verification.staging_target_for(str(src), None, resolver) == (
        str(layer_dir / "model.ivy"),
        "layer:quic",
    )
    assert lock.acquisitions == 1
    assert file_to_layer.reads and partition.reads
    assert file_to_layer.unlocked_reads == partition.unlocked_reads == 0


def test_lookup_works_without_a_staging_lock(tmp_path):
    src = _source(tmp_path)
    layer_dir = tmp_path / "layer_quic"
    layer_dir.mkdir()
    (layer_dir / "model.ivy").symlink_to(src)
    resolver = SimpleNamespace(
        file_to_layer={str(src.resolve()): "quic"},
        partition_staging={"quic": str(layer_dir)},
    )

    assert verification.staging_target_for(str(src), None, resolver) == (
        str(layer_dir / "model.ivy"),
        "layer:quic",
    )


# -- hazards -----------------------------------------------------------------

# Spawned compile children import compiler_manager from the working tree, and
# that import must not load the environment module, which imports the config (the
# worker imports it itself, once it runs). The verification module imports
# neither: it is kept out because only the parent does the staging lookup.
_PARENT_ONLY_MODULES = ("ivy_lsp.core.environment", "ivy_lsp.core.verification")

_IMPORT_PROBE = f"""
import sys

import ivy_lsp
import ivy_lsp.core.compilation.compiler_manager

print(ivy_lsp.__file__)
print(sorted(n for n in {_PARENT_ONLY_MODULES!r} if n in sys.modules))
"""


def test_importing_compiler_manager_loads_neither_parent_only_module():
    """Import it as a spawned child does, in a fresh interpreter, then look.

    A ``sys.modules`` probe sees every way in -- a module-level import,
    a relative one, or one pulled in transitively -- where reading the
    source would see only the first.
    """
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    proc = subprocess.run(
        [sys.executable, "-c", _IMPORT_PROBE],
        cwd=os.getcwd(),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert proc.returncode == 0, proc.stderr
    origin, loaded = proc.stdout.splitlines()[-2:]
    assert origin == ivy_lsp.__file__  # the child imported this working tree
    assert loaded == "[]"
