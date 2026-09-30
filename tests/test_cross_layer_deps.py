"""Tests for cross-layer dependency injection in layered staging (P1)."""

import importlib
import logging
import os
import re
from pathlib import Path

import pytest

from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.workspace.detection import WorkspaceLayer


def _make_layer_workspace(tmp_path):
    """Create a workspace with quic, minip, and apt layers for testing."""
    ws = tmp_path / "workspace"
    ws.mkdir()

    # quic layer
    quic = ws / "protocol-testing" / "quic"
    quic.mkdir(parents=True)
    (quic / "quic_types.ivy").write_text("#lang ivy1.7\ntype quic_type\n")
    (quic / "quic_frame.ivy").write_text("#lang ivy1.7\ninclude quic_types\n")

    # minip layer
    minip = ws / "protocol-testing" / "minip"
    minip.mkdir(parents=True)
    (minip / "minip_types.ivy").write_text("#lang ivy1.7\ntype minip_type\n")

    # apt layer (depends on quic and minip)
    apt = ws / "protocol-testing" / "apt"
    apt.mkdir(parents=True)
    (apt / "apt_model.ivy").write_text(
        "#lang ivy1.7\ninclude quic_types\ninclude minip_types\n"
    )
    (apt / "apt_local.ivy").write_text("#lang ivy1.7\ntype apt_local\n")

    return ws


class TestBuildLayeredStagingWithDependsOn:
    """Test that APT staging contains quic/minip files via depends_on."""

    def test_apt_staging_contains_quic_files(self, tmp_path):
        ws = _make_layer_workspace(tmp_path)
        layers = [
            WorkspaceLayer(
                id="quic", include_paths=["protocol-testing/quic"], priority=1
            ),
            WorkspaceLayer(
                id="minip", include_paths=["protocol-testing/minip"], priority=2
            ),
            WorkspaceLayer(
                id="apt",
                include_paths=["protocol-testing/apt"],
                priority=3,
                depends_on=["quic", "minip"],
            ),
        ]
        resolver = IncludeResolver(str(ws), workspace_layers=layers)
        resolver.create_staging_directory()
        resolver.build_layered_staging()

        apt_dir = resolver._partition_staging["apt"]
        # APT should have its own files plus quic + minip files
        staged_names = set(os.listdir(apt_dir))
        assert "apt_model.ivy" in staged_names
        assert "apt_local.ivy" in staged_names
        assert "quic_types.ivy" in staged_names
        assert "quic_frame.ivy" in staged_names
        assert "minip_types.ivy" in staged_names


class TestResolveCrossLayerViaDependencyInjection:
    """Test that APT files can resolve quic includes via dependency injection."""

    def test_apt_file_resolves_quic_include(self, tmp_path):
        ws = _make_layer_workspace(tmp_path)
        layers = [
            WorkspaceLayer(
                id="quic", include_paths=["protocol-testing/quic"], priority=1
            ),
            WorkspaceLayer(
                id="minip", include_paths=["protocol-testing/minip"], priority=2
            ),
            WorkspaceLayer(
                id="apt",
                include_paths=["protocol-testing/apt"],
                priority=3,
                depends_on=["quic", "minip"],
            ),
        ]
        resolver = IncludeResolver(str(ws), workspace_layers=layers)
        resolver.create_staging_directory()
        resolver.build_layered_staging()

        apt_model = str(ws / "protocol-testing" / "apt" / "apt_model.ivy")
        result = resolver.resolve("quic_types", apt_model)
        assert result is not None
        assert result.endswith("quic_types.ivy")


class TestOwnFileTakesPrecedence:
    """Test that a layer's own file wins over an injected dependency file."""

    def test_own_file_wins(self, tmp_path):
        ws = tmp_path / "workspace"
        ws.mkdir()

        # quic layer has shared.ivy
        quic = ws / "protocol-testing" / "quic"
        quic.mkdir(parents=True)
        (quic / "shared.ivy").write_text("#lang ivy1.7\n# quic version\n")

        # apt layer also has shared.ivy
        apt = ws / "protocol-testing" / "apt"
        apt.mkdir(parents=True)
        (apt / "shared.ivy").write_text("#lang ivy1.7\n# apt version\n")
        (apt / "user.ivy").write_text("#lang ivy1.7\ninclude shared\n")

        layers = [
            WorkspaceLayer(
                id="quic", include_paths=["protocol-testing/quic"], priority=1
            ),
            WorkspaceLayer(
                id="apt",
                include_paths=["protocol-testing/apt"],
                priority=3,
                depends_on=["quic"],
            ),
        ]
        resolver = IncludeResolver(str(ws), workspace_layers=layers)
        resolver.create_staging_directory()
        resolver.build_layered_staging()

        apt_dir = resolver._partition_staging["apt"]
        # shared.ivy symlink in apt staging should point to apt's own version
        link_target = os.path.realpath(os.path.join(apt_dir, "shared.ivy"))
        assert "apt" in link_target
        assert "quic" not in link_target


class TestCircularDependencyDetected:
    """Test that cycles in depends_on are detected and handled gracefully."""

    def test_cycle_detected_no_crash(self, tmp_path):
        ws = tmp_path / "workspace"
        ws.mkdir()

        a = ws / "protocol-testing" / "a"
        a.mkdir(parents=True)
        (a / "a.ivy").write_text("#lang ivy1.7\ntype a\n")

        b = ws / "protocol-testing" / "b"
        b.mkdir(parents=True)
        (b / "b.ivy").write_text("#lang ivy1.7\ntype b\n")

        layers = [
            WorkspaceLayer(
                id="a",
                include_paths=["protocol-testing/a"],
                priority=1,
                depends_on=["b"],
            ),
            WorkspaceLayer(
                id="b",
                include_paths=["protocol-testing/b"],
                priority=2,
                depends_on=["a"],
            ),
        ]
        resolver = IncludeResolver(str(ws), workspace_layers=layers)
        resolver.create_staging_directory()
        # Should not raise — cycles are logged and injection is skipped
        resolver.build_layered_staging()

        # Both layers should still have their own files staged
        a_dir = resolver._partition_staging["a"]
        b_dir = resolver._partition_staging["b"]
        assert "a.ivy" in os.listdir(a_dir)
        assert "b.ivy" in os.listdir(b_dir)
        # But no cross-injection (due to cycle)
        assert "b.ivy" not in os.listdir(a_dir)
        assert "a.ivy" not in os.listdir(b_dir)


class TestDependencyOrderMatters:
    """Test that first dependency listed wins on basename collision."""

    def test_first_dep_wins_on_collision(self, tmp_path):
        ws = tmp_path / "workspace"
        ws.mkdir()

        dep1 = ws / "protocol-testing" / "dep1"
        dep1.mkdir(parents=True)
        (dep1 / "common.ivy").write_text("#lang ivy1.7\n# dep1 version\n")

        dep2 = ws / "protocol-testing" / "dep2"
        dep2.mkdir(parents=True)
        (dep2 / "common.ivy").write_text("#lang ivy1.7\n# dep2 version\n")

        main = ws / "protocol-testing" / "main"
        main.mkdir(parents=True)
        (main / "entry.ivy").write_text("#lang ivy1.7\ninclude common\n")

        layers = [
            WorkspaceLayer(
                id="dep1", include_paths=["protocol-testing/dep1"], priority=1
            ),
            WorkspaceLayer(
                id="dep2", include_paths=["protocol-testing/dep2"], priority=2
            ),
            WorkspaceLayer(
                id="main",
                include_paths=["protocol-testing/main"],
                priority=3,
                depends_on=["dep1", "dep2"],
            ),
        ]
        resolver = IncludeResolver(str(ws), workspace_layers=layers)
        resolver.create_staging_directory()
        resolver.build_layered_staging()

        main_dir = resolver._partition_staging["main"]
        link_target = os.path.realpath(os.path.join(main_dir, "common.ivy"))
        # First dep listed (dep1) should win
        assert "dep1" in link_target


class TestSerializationRoundtripWithDependsOn:
    """Test that config dict preserves depends_on field."""

    def test_roundtrip(self, tmp_path):
        layers = [
            WorkspaceLayer(id="quic", include_paths=["quic"], priority=1),
            WorkspaceLayer(
                id="apt",
                include_paths=["apt"],
                priority=3,
                depends_on=["quic", "minip"],
            ),
        ]
        resolver = IncludeResolver(str(tmp_path), workspace_layers=layers)
        d = resolver.to_config_dict()

        # Check serialized form
        apt_layer = next(l for l in d["workspace_layers"] if l["id"] == "apt")
        assert apt_layer["depends_on"] == ["quic", "minip"]

        quic_layer = next(l for l in d["workspace_layers"] if l["id"] == "quic")
        assert quic_layer["depends_on"] == []

        # Restore and verify
        restored = IncludeResolver.from_config(d)
        restored_apt = next(l for l in restored._workspace_layers if l.id == "apt")
        assert restored_apt.depends_on == ["quic", "minip"]

        restored_quic = next(l for l in restored._workspace_layers if l.id == "quic")
        assert restored_quic.depends_on == []


_RESOLVER_LOGGER = "ivy_lsp.core.indexer.include_resolver"


def _build_chain(tmp_path, spec):
    """Build a workspace from {layer_id: (depends_on, [files])} and stage it."""
    ws = tmp_path / "workspace"
    ws.mkdir()
    layers = []
    for priority, (layer_id, (deps, files)) in enumerate(spec.items(), start=1):
        layer_dir = ws / "protocol-testing" / layer_id
        layer_dir.mkdir(parents=True)
        for fn in files:
            (layer_dir / fn).write_text(f"#lang ivy1.7\n# {layer_id} version\n")
        layers.append(
            WorkspaceLayer(
                id=layer_id,
                include_paths=[f"protocol-testing/{layer_id}"],
                priority=priority,
                depends_on=list(deps),
            )
        )
    resolver = IncludeResolver(str(ws), workspace_layers=layers)
    resolver.create_staging_directory()
    resolver.build_layered_staging()
    return ws, resolver


def _staged_realpath(resolver, layer_id, basename):
    """Return the realpath of a staged basename in a layer's staging dir."""
    return os.path.realpath(
        os.path.join(resolver._partition_staging[layer_id], basename)
    )


def _real_file(ws, layer_id, basename):
    """Return the realpath of a layer's own source file."""
    return os.path.realpath(str(ws / "protocol-testing" / layer_id / basename))


class TestTransitiveInjectionTwoHop:
    """Test that a layer receives files of dependencies-of-dependencies."""

    _SPEC = {
        "quic": ([], ["random_value.ivy"]),
        "apt": (["quic"], ["apt_model.ivy"]),
        "apt_tests": (["apt"], ["apt_test.ivy"]),
    }

    def test_transitive_file_is_linked_to_real_file(self, tmp_path):
        """Test quic's file is symlinked into apt_tests pointing at the real file."""
        ws, resolver = _build_chain(tmp_path, self._SPEC)
        link = os.path.join(
            resolver._partition_staging["apt_tests"], "random_value.ivy"
        )
        assert os.path.islink(link)
        assert os.path.realpath(link) == _real_file(ws, "quic", "random_value.ivy")

    def test_transitive_include_resolves(self, tmp_path):
        """Test an apt_tests file resolves an include owned only by quic."""
        ws, resolver = _build_chain(tmp_path, self._SPEC)
        apt_test = str(ws / "protocol-testing" / "apt_tests" / "apt_test.ivy")
        result = resolver.resolve("random_value", apt_test)
        assert result is not None
        assert os.path.realpath(result) == _real_file(ws, "quic", "random_value.ivy")


class TestTransitivePrecedence:
    """Test precedence own > direct dependency > transitive dependency."""

    def test_direct_dependency_beats_transitive(self, tmp_path):
        """Test mid's shared.ivy wins over base's in top."""
        ws, resolver = _build_chain(
            tmp_path,
            {
                "base": ([], ["shared.ivy"]),
                "mid": (["base"], ["shared.ivy"]),
                "top": (["mid"], ["top.ivy"]),
            },
        )
        assert _staged_realpath(resolver, "top", "shared.ivy") == _real_file(
            ws, "mid", "shared.ivy"
        )

    def test_own_file_beats_transitive(self, tmp_path):
        """Test top's own own.ivy wins over base's transitive one."""
        ws, resolver = _build_chain(
            tmp_path,
            {
                "base": ([], ["own.ivy", "base_only.ivy"]),
                "mid": (["base"], ["mid.ivy"]),
                "top": (["mid"], ["own.ivy"]),
            },
        )
        assert _staged_realpath(resolver, "top", "own.ivy") == _real_file(
            ws, "top", "own.ivy"
        )
        assert _staged_realpath(resolver, "top", "base_only.ivy") == _real_file(
            ws, "base", "base_only.ivy"
        )

    def test_direct_dependency_beats_transitive_from_an_earlier_branch(self, tmp_path):
        """Test m2's y.ivy beats t1's, which is reached only through m1."""
        ws, resolver = _build_chain(
            tmp_path,
            {
                "t1": ([], ["y.ivy"]),
                "m1": (["t1"], ["m1.ivy"]),
                "m2": ([], ["y.ivy"]),
                "top": (["m1", "m2"], ["top.ivy"]),
            },
        )
        assert _staged_realpath(resolver, "top", "y.ivy") == _real_file(
            ws, "m2", "y.ivy"
        )
        assert os.path.lexists(
            os.path.join(resolver._partition_staging["top"], "m1.ivy")
        )


class TestTransitiveDiamond:
    """Test a diamond a -> [b, c], b -> d, c -> d injects d once, quietly."""

    def test_diamond_injects_shared_base_without_warning(self, tmp_path, caplog):
        """Test d's file reaches a and no symlink-failure warning is logged."""
        with caplog.at_level(logging.WARNING, logger=_RESOLVER_LOGGER):
            ws, resolver = _build_chain(
                tmp_path,
                {
                    "d": ([], ["d_only.ivy"]),
                    "b": (["d"], ["b.ivy"]),
                    "c": (["d"], ["c.ivy"]),
                    "a": (["b", "c"], ["a.ivy"]),
                },
            )
        assert _staged_realpath(resolver, "a", "d_only.ivy") == _real_file(
            ws, "d", "d_only.ivy"
        )
        failed = [
            r
            for r in caplog.records
            if "dep injection symlink failed" in r.getMessage()
        ]
        assert failed == []


class TestTransitiveWalkOrder:
    """Test transitive layers are walked breadth-first in declared order."""

    def test_first_declared_branch_wins_among_transitive(self, tmp_path):
        """Test t1 (via m1) beats t2 (via m2) on a shared basename."""
        ws, resolver = _build_chain(
            tmp_path,
            {
                "t1": ([], ["x.ivy"]),
                "t2": ([], ["x.ivy"]),
                "m1": (["t1"], ["m1.ivy"]),
                "m2": (["t2"], ["m2.ivy"]),
                "top": (["m1", "m2"], ["top.ivy"]),
            },
        )
        assert _staged_realpath(resolver, "top", "x.ivy") == _real_file(
            ws, "t1", "x.ivy"
        )


class TestTransitiveInjectionLogLine:
    """Test the injection INFO line names transitive layers when there are any."""

    _SPEC = {
        "quic": ([], ["random_value.ivy"]),
        "apt": (["quic"], ["apt_model.ivy"]),
        "apt_tests": (["apt"], ["apt_test.ivy"]),
    }

    def _injection_records(self, caplog, layer_id):
        prefix = f"Layer '{layer_id}' dependency injection"
        return [
            r.getMessage() for r in caplog.records if r.getMessage().startswith(prefix)
        ]

    def test_transitive_layers_named(self, tmp_path, caplog):
        """Test apt_tests' line ends with the transitive suffix naming quic."""
        with caplog.at_level(logging.INFO, logger=_RESOLVER_LOGGER):
            _build_chain(tmp_path, self._SPEC)
        records = self._injection_records(caplog, "apt_tests")
        assert len(records) == 1
        assert "from ['apt'] (transitive: ['quic'])" in records[0]

    def test_direct_only_has_no_transitive_suffix(self, tmp_path, caplog):
        """Test apt's line ends with its direct deps and no transitive text."""
        with caplog.at_level(logging.INFO, logger=_RESOLVER_LOGGER):
            _build_chain(tmp_path, self._SPEC)
        records = self._injection_records(caplog, "apt")
        assert len(records) == 1
        assert records[0].endswith("from ['quic']")
        assert "transitive" not in records[0]


@pytest.mark.parametrize(
    "relative",
    ["core/indexer/include_resolver.py", "core/staging/strategy.py"],
)
def test_no_silent_broad_handler(relative):
    """Test a file this landing touches has no silent broad except handler."""
    from _silent_handlers import find_silent_broad_handlers

    import ivy_lsp

    path = Path(ivy_lsp.__file__).resolve().parent / relative
    assert find_silent_broad_handlers(str(path)) == []


def test_strategy_docstring_names_only_existing_classes():
    """Test every *StagingStrategy in strategy.py's docstring is importable."""
    strategy = importlib.import_module("ivy_lsp.core.staging.strategy")
    names = set(re.findall(r"\b[A-Z]\w*StagingStrategy\b", strategy.__doc__ or ""))
    assert names, "docstring should still name the concrete strategies"
    modules = [
        importlib.import_module(m)
        for m in (
            "ivy_lsp.core.staging",
            "ivy_lsp.core.staging.strategy",
            "ivy_lsp.core.staging.flat",
        )
    ]
    missing = sorted(n for n in names if not any(hasattr(m, n) for m in modules))
    assert missing == []
