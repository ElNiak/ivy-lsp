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
from _silent_handlers import find_silent_broad_handlers
from test_bulk_t3_summary import _FakeConn, _FakeProcess
from test_compile_worker_scratch import _assert_compile_succeeded, _run_worker
from test_cross_layer_deps import _build_chain, _make_layer_workspace

import ivy_lsp
from ivy_lsp.core import verification
from ivy_lsp.core.compilation import compiler_manager as cm
from ivy_lsp.core.compilation.compiler_manager import CompilerManager
from ivy_lsp.core.compilation.ir import CompiledModuleIR
from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.infra.utils.async_subprocess import SubprocessResult

pytestmark = pytest.mark.unit

_PKG = os.path.join(os.path.dirname(__file__), "..", "ivy_lsp")
_REAL_COMPILE_TIMEOUT_S = 60.0

# Each layer's shared.ivy defines a different symbol, and each layer's test
# defines the symbol the OTHER layer's copy defines: a test compiles only
# against its own layer's copy.
_APT_SHARED = "#lang ivy1.7\ntype byte\n"
_QUIC_SHARED = "#lang ivy1.7\ntype quic_t\n"
_APT_TEST = "#lang ivy1.7\ninclude shared\ntype quic_t\n"
_QUIC_TEST = "#lang ivy1.7\ninclude shared\ntype byte\n"
# A file in no layer: a sibling include, plus a stdlib include that nothing
# stages into its directory (ruling 4's conditional). In a layered workspace
# the flat root stages only the layers' files, so the old flat fallback fired
# for a file in no layer only when a layered file shares its basename: this
# one shares the quic test's.
_LONELY_NAME = "quic_test.ivy"
_LONELY_SHARED = "#lang ivy1.7\ntype lonely_t\n"
_LONELY_TEST = "#lang ivy1.7\ninclude order\ninclude shared\ntype byte\n"


def _lonely_test(ws):
    """Return the path of the clash workspace's file in no layer."""
    return ws / "protocol-testing" / "lonely" / _LONELY_NAME


def _clash_workspace(tmp_path):
    """Build two layers sharing ``shared.ivy`` with clashing definitions.

    ``_build_chain`` builds the apt and quic layers with a real
    ``IncludeResolver`` and layered staging; this then writes the clashing
    contents (the staged symlinks point at these files) and adds
    ``protocol-testing/lonely/``, under no layer's include paths.

    Args:
        tmp_path: The test's temporary directory.

    Returns:
        ``(ws, resolver)``; the caller calls ``resolver.cleanup_staging()``.
        On any failure here the staging is removed before the error
        propagates, since the caller never received the resolver.
    """
    ws, resolver = _build_chain(
        tmp_path,
        {
            "apt": ([], ["shared.ivy", "apt_test.ivy"]),
            "quic": ([], ["shared.ivy", "quic_test.ivy"]),
        },
    )
    try:
        proto = ws / "protocol-testing"
        (proto / "apt" / "shared.ivy").write_text(_APT_SHARED)
        (proto / "apt" / "apt_test.ivy").write_text(_APT_TEST)
        (proto / "quic" / "shared.ivy").write_text(_QUIC_SHARED)
        (proto / "quic" / "quic_test.ivy").write_text(_QUIC_TEST)
        lonely = _lonely_test(ws)
        lonely.parent.mkdir()
        (lonely.parent / "shared.ivy").write_text(_LONELY_SHARED)
        lonely.write_text(_LONELY_TEST)

        # What these tests rely on: a layered workspace whose flat root stages
        # the lonely file's basename (so the old fallback would fire for it)
        # and hands out apt's shared.ivy (which defines byte).
        flat = resolver._staging_dir
        assert resolver._file_to_layer
        assert os.path.realpath(lonely) not in resolver._file_to_layer
        assert os.path.exists(os.path.join(flat, _LONELY_NAME))
        assert os.path.realpath(os.path.join(flat, "shared.ivy")) == os.path.realpath(
            proto / "apt" / "shared.ivy"
        )
    except BaseException:
        resolver.cleanup_staging()
        raise
    return ws, resolver


@pytest.fixture
def clash(tmp_path):
    """Yield ``(ws, resolver)`` over the clash workspace, then unstage it."""
    ws, resolver = _clash_workspace(tmp_path)
    try:
        yield ws, resolver
    finally:
        resolver.cleanup_staging()


@pytest.fixture(params=["layer", "source_dir", "flat"])
def case(request, tmp_path):
    """Yield one file per staging label, with the CWD it must compile in."""
    if request.param == "flat":
        ws = _make_layer_workspace(tmp_path)
        resolver = IncludeResolver(str(ws))  # unlayered
        resolver.create_staging_directory()
    else:
        ws, resolver = _clash_workspace(tmp_path)
    try:
        if request.param == "flat":
            path = ws / "protocol-testing" / "apt" / "apt_model.ivy"
            label, cwd = "flat", resolver._staging_dir
        elif request.param == "layer":
            path = ws / "protocol-testing" / "quic" / "quic_test.ivy"
            label, cwd = "layer:quic", resolver._partition_staging["quic"]
        else:
            path = _lonely_test(ws)
            label, cwd = "source_dir", os.path.dirname(os.path.realpath(path))
        yield SimpleNamespace(resolver=resolver, path=str(path), label=label, cwd=cwd)
    finally:
        resolver.cleanup_staging()


def _manager(resolver, timeout=_REAL_COMPILE_TIMEOUT_S):
    """Return a ``CompilerManager`` over *resolver*'s flat root and layers."""
    return CompilerManager(
        staging_dir=resolver._staging_dir, resolver=resolver, timeout=timeout
    )


@contextmanager
def _spied_records():
    """Collect every ``log_phase`` call ``compiler_manager`` makes."""
    records = []
    real = cm.log_phase

    def spy(logger, **kwargs):
        records.append(kwargs)
        return real(logger, **kwargs)

    with patch.object(cm, "log_phase", side_effect=spy):
        yield records


def _only(records, message):
    """Return the one record whose message is or starts with *message*."""
    (rec,) = [r for r in records if r["message"].startswith(message)]
    return rec


def _compile_real(resolver, path):
    """Compile *path* in a real spawned child; return ``(ir, records)``."""
    mgr = _manager(resolver)
    try:
        with _spied_records() as records:
            ir = mgr.compile_sync(Path(path).read_text(), path)
    finally:
        mgr.shutdown()
    return ir, records


@contextmanager
def _faked_spawn(case, *, payload=None, ready=True):
    """Yield ``(manager, records, spawn args)`` over *case*, the child faked."""
    mgr = _manager(case.resolver, timeout=5.0)
    spawned = []

    class _Process(_FakeProcess):
        def __init__(self, *args, **kwargs):
            super().__init__()
            spawned.append(kwargs["args"])

    try:
        with patch.object(cm, "multiprocessing") as mp, _spied_records() as records:
            ctx = mp.get_context.return_value
            ctx.Pipe = lambda duplex=False: (_FakeConn(ready, payload), _FakeConn())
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

        ir = _run_worker(_QUIC_TEST, str(path), resolver._staging_dir, str(scratch))

        assert ir.success is False
        assert "redefining byte (from shared.ivy" in "\n".join(ir.errors)

    @pytest.mark.parametrize(
        "layer, name", [("quic", "quic_test.ivy"), ("apt", "apt_test.ivy")]
    )
    def test_each_layer_test_compiles_against_its_own_copy(self, clash, layer, name):
        ws, resolver = clash
        path = str(ws / "protocol-testing" / layer / name)

        ir, records = _compile_real(resolver, path)

        _assert_compile_succeeded(ir)
        assert not any("redefining" in e for e in ir.errors)
        prepared = _only(records, "Compilation process prepared")["data"]
        assert prepared["cwd"] == resolver._partition_staging[layer]
        assert prepared["staging"] == f"layer:{layer}"


# -- spec test 2: a file in no layer, in a layered workspace -----------------


def test_file_in_no_layer_compiles_in_its_own_directory(clash):
    """Ruling 4 and its conditional: own directory, stdlib with no symlink."""
    ws, resolver = clash
    lonely = _lonely_test(ws).parent
    before = sorted(os.listdir(lonely))
    assert "order.ivy" not in before  # nothing staged the stdlib here

    ir, records = _compile_real(resolver, str(_lonely_test(ws)))

    # Its include of `order` resolved through Ivy's own stdlib fallback, and
    # its `shared` was its sibling (the flat root's is apt's, defining byte).
    _assert_compile_succeeded(ir)
    prepared = _only(records, "Compilation process prepared")["data"]
    assert prepared["cwd"] == os.path.realpath(lonely)
    assert prepared["staging"] == "source_dir"
    assert sorted(os.listdir(lonely)) == before


def test_symlink_to_a_file_in_no_layer_compiles_in_the_real_directory(clash):
    """Ruling 4: the real file's directory, as the parser's same-dir step reads it.

    The link's own directory holds no ``shared.ivy``; only the real file's
    directory has the sibling the test includes.
    """
    ws, resolver = clash
    real = os.path.realpath(_lonely_test(ws))
    links = ws / "links"
    links.mkdir()
    link = links / "via_link.ivy"
    link.symlink_to(real)
    assert os.path.dirname(real) != os.path.realpath(links)

    assert verification.staging_target_for(
        str(link), resolver._staging_dir, resolver
    ) == (real, "source_dir")

    ir, records = _compile_real(resolver, str(link))

    _assert_compile_succeeded(ir)
    prepared = _only(records, "Compilation process prepared")["data"]
    assert prepared["cwd"] == os.path.dirname(real)
    assert prepared["staging"] == "source_dir"


# -- spec test 3: an unlayered workspace -------------------------------------


def test_unlayered_workspace_compiles_in_the_flat_root(tmp_path):
    """apt_model includes files from two other directories: only flat has both."""
    ws = _make_layer_workspace(tmp_path)
    resolver = IncludeResolver(str(ws))
    flat = resolver.create_staging_directory()
    try:
        path = str(ws / "protocol-testing" / "apt" / "apt_model.ivy")

        ir, records = _compile_real(resolver, path)
    finally:
        resolver.cleanup_staging()

    _assert_compile_succeeded(ir)
    prepared = _only(records, "Compilation process prepared")["data"]
    assert prepared["cwd"] == flat
    assert prepared["staging"] == "flat"


# -- spec test 4: the records name the staging (P1) --------------------------


def test_prepared_record_carries_cwd_and_staging(case):
    ok = CompiledModuleIR(success=True, source_file=case.path)
    with _faked_spawn(case, payload=ok) as (mgr, records, _):
        _compile_faked(mgr, case.path)

    prepared = _only(records, "Compilation process prepared")
    assert prepared["data"] == {
        "filepath": case.path,
        "cwd": case.cwd,
        "staging": case.label,
    }


def test_completed_record_on_success_names_the_staging(case):
    ok = CompiledModuleIR(success=True, source_file=case.path)
    with _faked_spawn(case, payload=ok) as (mgr, records, _):
        _compile_faked(mgr, case.path)

    rec = _only(records, "Compilation completed")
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

    rec = _only(records, "Compilation completed")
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

    rec = _only(records, "Compilation timed out")
    assert rec["message"] == f"Compilation timed out: staging={case.label}"
    assert rec["data"] == {
        "filepath": case.path,
        "timeout_s": 5.0,
        "staging": case.label,
    }


# -- spec test 5: the three compilers' CWD for one file are equal ------------


async def test_the_three_compilers_share_one_folder(case):
    staging_dir = case.resolver._staging_dir
    started: list[tuple[str, dict[str, str]]] = []

    async def run(cmd, *, cwd, **_kwargs):
        # Read while the run is in place: a compile folder is gone after it.
        entries = {
            e.name: os.path.realpath(e.path)
            for e in os.scandir(cwd)
            if e.name not in ("build", "compile")
        }
        started.append((cwd, entries))
        return SubprocessResult(success=True, message="OK", output_lines=[])

    with patch.object(verification, "run_ivy_subprocess", run):
        await verification.run_ivy_check(
            case.path, staging_dir=staging_dir, resolver=case.resolver
        )
        await verification.run_ivy_compile(
            case.path,
            target="test",
            staging_dir=staging_dir,
            resolver=case.resolver,
        )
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
        via_alias, resolver._staging_dir, resolver
    ) == (
        os.path.join(resolver._partition_staging["quic"], "quic_test.ivy"),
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
        _file_to_layer={str(src.resolve()): "quic"},
        _partition_staging={"quic": str(empty)} if has_layer_dir else {},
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
        _file_to_layer={other: "apt"},
        _partition_staging={"apt": str(tmp_path / "staging")},
    )
    real = os.path.realpath(src)

    assert verification.resolve_staging_path(str(src), flat, resolver) == real
    assert verification.staging_target_for(str(src), flat, resolver) == (
        real,
        "source_dir",
    )


@pytest.mark.parametrize(
    "resolver",
    [None, SimpleNamespace(_file_to_layer={}, _partition_staging={})],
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
    """A ``_staging_lock`` stand-in that records when it is held."""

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
        _staging_lock=lock, _file_to_layer=file_to_layer, _partition_staging=partition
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
        _file_to_layer={str(src.resolve()): "quic"},
        _partition_staging={"quic": str(layer_dir)},
    )

    assert verification.staging_target_for(str(src), None, resolver) == (
        str(layer_dir / "model.ivy"),
        "layer:quic",
    )


# -- hazards -----------------------------------------------------------------

# Spawned compile children import compiler_manager from the working tree;
# both of these import the environment module, so only compile_async (the
# parent side) may import them.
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


@pytest.mark.parametrize(
    "relative",
    [
        "core/verification.py",
        "core/compilation/compiler_manager.py",
        "core/compilation/worker.py",
        "lsp/server_setup.py",
    ],
)
def test_no_silent_broad_handler(relative):
    """Ticket 16 ruling 1, for every file this task touches."""
    assert find_silent_broad_handlers(os.path.join(_PKG, relative)) == []
