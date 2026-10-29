"""Library staging's scope and its cross-check, read through ``stage_library``.

Engine Landing 380 moved staging out of ``core/verification.py`` into
``core/library_staging.py``; these are the cases harness-consolidation ticket
12 pinned on ``_find_staging_root``, ``_stage_workspace_files`` and
``_containment_warning``, read through the one shared step. One answer changed
by 372's R2: a multi-directory layer stages the union of its include paths, no
longer their common ancestor.
"""

import json
import os

from ivy_lsp.core.library_staging import _containment_warning, stage_library


def _marker(layers: list[list[str]] | None, offset: str | None = None) -> str:
    """A marker declaring one workspace layer per element of *layers*.

    One layer per protocol is how the real root marker is written: paths inside
    a single layer are one unit (quic's layer spans eleven directories), while
    separate layers are separate protocols and are never staged together.
    """
    data: dict = {"version": 3, "scope_detection": "auto"}
    if offset is not None:
        data["workspace_root_offset"] = offset
    if layers is not None:
        data["workspace_layers"] = [
            {"id": f"p{i}", "include_paths": paths, "priority": 9}
            for i, paths in enumerate(layers)
        ]
    return json.dumps(data)


def _include(tmp_path):
    include = tmp_path / "include" / "1.7"
    include.mkdir(parents=True)
    return include


def _staged_names(staging) -> list[str]:
    return sorted(os.path.basename(p) for p in staging.copied)


class TestNoWorkspace:
    def test_nothing_is_staged_without_a_marker(self, tmp_path):
        test_file = tmp_path / "test.ivy"
        test_file.write_text("#lang ivy1.7")
        include = _include(tmp_path)

        staging = stage_library(str(test_file), str(include), str(tmp_path))

        assert staging.copied == [] and staging.failure is None
        (warning,) = staging.warnings
        assert warning.startswith(f"no .ivyworkspace found above {test_file}")

    def test_nothing_is_staged_without_an_include_folder(self, tmp_path):
        root = tmp_path / "ws"
        root.mkdir()
        (root / ".ivyworkspace").write_text(_marker(None))
        src = root / "a" / "b.ivy"
        src.parent.mkdir(parents=True)
        src.write_text("#lang ivy1.7")

        staging = stage_library(str(src), None, str(root))

        assert staging.copied == []
        assert staging.warnings == [
            "Ivy's include directory could not be located; "
            "no workspace files were staged"
        ]


class TestTheStagedScope:
    """The scope resolves through `detect_ivy_workspace` (ticket 12).

    The two resolvers used to answer different questions: the nearest
    `.ivyworkspace`, against a workspace **root** plus the `include_paths` that
    scope it. Only the second understands git worktrees, and a real marker can
    carry a `workspace_root_offset` that re-roots it.
    """

    def test_offset_marker_stages_its_scope_not_the_repo_root(self, tmp_path):
        """Every real protocol marker re-roots itself with `"../.."`."""
        repo = tmp_path / "panther_ivy"
        proto = repo / "protocol-testing" / "bgp"
        proto.mkdir(parents=True)
        (proto / ".ivyworkspace").write_text(
            _marker([["protocol-testing/bgp"]], offset="../..")
        )
        src = proto / "bgp_stack" / "fsm.ivy"
        src.parent.mkdir(parents=True)
        src.write_text("#lang ivy1.7")
        (repo / "stray.ivy").write_text("#lang ivy1.7")
        include = _include(tmp_path)

        staging = stage_library(str(src), str(include), str(repo))

        assert _staged_names(staging) == ["fsm.ivy"]
        staging.remove()

    def test_picks_the_layer_that_contains_the_file(self, tmp_path):
        """A root marker scoping several protocols never stages all of them."""
        root = tmp_path / "panther_ivy"
        root.mkdir()
        (root / ".ivyworkspace").write_text(
            _marker([["protocol-testing/bgp"], ["protocol-testing/quic"]])
        )
        src = root / "protocol-testing" / "quic" / "quic_stack" / "frame.ivy"
        src.parent.mkdir(parents=True)
        src.write_text("#lang ivy1.7")
        bgp = root / "protocol-testing" / "bgp" / "bgp_fsm.ivy"
        bgp.parent.mkdir(parents=True)
        bgp.write_text("#lang ivy1.7")
        include = _include(tmp_path)

        staging = stage_library(str(src), str(include), str(root))

        assert _staged_names(staging) == ["frame.ivy"]
        staging.remove()

    def test_a_multi_directory_layer_stages_the_union_of_its_paths(self, tmp_path):
        """Paths within ONE layer are one unit, and only those paths (372's R2).

        Selecting only the directory holding the file stages a partial protocol
        (quic 91 → 16 files). Their common ancestor, staged until 380, reached
        siblings outside the layer: panther_ivy's `scaffolds` layer
        (`new_prot` + `http`) staged all of `protocol-testing/`, 416 files.
        """
        root = tmp_path / "panther_ivy"
        root.mkdir()
        (root / ".ivyworkspace").write_text(
            _marker(
                [
                    [
                        "protocol-testing/quic/quic_stack",
                        "protocol-testing/quic/tls_stack",
                    ]
                ]
            )
        )
        quic = root / "protocol-testing" / "quic"
        src = quic / "quic_stack" / "frame.ivy"
        src.parent.mkdir(parents=True)
        src.write_text("#lang ivy1.7")
        (quic / "tls_stack").mkdir()
        (quic / "tls_stack" / "tls.ivy").write_text("#lang ivy1.7")
        (quic / "quic_other").mkdir()
        (quic / "quic_other" / "outside.ivy").write_text("#lang ivy1.7")
        include = _include(tmp_path)

        staging = stage_library(str(src), str(include), str(root))

        assert _staged_names(staging) == ["frame.ivy", "tls.ivy"]
        staging.remove()

    def test_a_corrupt_marker_stages_anyway_and_reports_to_the_caller(self, tmp_path):
        """Warn-and-stage beats reject-and-stage-nothing, and it must be visible.

        Ticket 12 R4/R6. A marker that exists but does not parse must not
        silently disable staging: the compile would fail later with missing
        includes that read like a model defect. And the report has to reach
        the *caller*: a `log.warning` reaches neither the caller nor the model.
        """
        ws = tmp_path / "protocol-testing" / "bgp"
        ws.mkdir(parents=True)
        (ws / ".ivyworkspace").write_text("this is not json")
        src = ws / "stack" / "fsm.ivy"
        src.parent.mkdir(parents=True)
        src.write_text("#lang ivy1.7")
        include = _include(tmp_path)

        staging = stage_library(str(src), str(include), str(tmp_path))

        assert _staged_names(staging) == ["fsm.ivy"], "a corrupt marker stages its dir"
        assert staging.warnings, "the corrupt marker was not reported to the caller"
        assert ".ivyworkspace" in staging.warnings[0]
        assert str(ws) in staging.warnings[0]
        staging.remove()

    def test_stages_the_root_when_the_marker_scopes_nothing(self, tmp_path):
        """No layers and no `include_paths`: the root is the only declared scope."""
        root = tmp_path / "ws"
        root.mkdir()
        (root / ".ivyworkspace").write_text(_marker(None))
        src = root / "a" / "b.ivy"
        src.parent.mkdir(parents=True)
        src.write_text("#lang ivy1.7")
        include = _include(tmp_path)

        staging = stage_library(str(src), str(include), str(root))

        assert _staged_names(staging) == ["b.ivy"]
        staging.remove()


class TestRemove:
    def test_remove_takes_only_the_copies(self, tmp_path):
        root = tmp_path / "ws"
        (root / "stack").mkdir(parents=True)
        (root / ".ivyworkspace").write_text(_marker(None))
        src = root / "stack" / "a.ivy"
        src.write_text("#lang ivy1.7")
        include = _include(tmp_path)
        (include / "existing.ivy").write_text("# keep me")

        staging = stage_library(str(src), str(include), str(root))
        assert (include / "a.ivy").exists()
        staging.remove()

        assert not (include / "a.ivy").exists()
        assert (include / "existing.ivy").exists()


class TestAFailedCopy:
    def test_a_copy_that_fails_part_way_leaves_no_partial_file(
        self, tmp_path, monkeypatch
    ):
        """A file half-written when the copy failed is removed with the others."""
        from ivy_lsp.core import library_staging

        root = tmp_path / "ws"
        (root / "stack").mkdir(parents=True)
        (root / ".ivyworkspace").write_text(_marker(None))
        for name in ("a", "b", "c"):
            (root / "stack" / f"{name}.ivy").write_text("#lang ivy1.7")
        include = _include(tmp_path)
        real_copy = library_staging.shutil.copyfileobj
        calls = []

        def copy_then_fail(src, dst, *args):
            calls.append(dst.name)
            if len(calls) == 2:
                dst.write(b"half")
                raise OSError(28, "No space left on device")
            return real_copy(src, dst, *args)

        monkeypatch.setattr(library_staging.shutil, "copyfileobj", copy_then_fail)

        staging = stage_library(str(root / "stack" / "a.ivy"), str(include), str(root))

        assert staging.failure is not None
        assert "No space left on device" in staging.failure
        assert os.listdir(include) == []


class TestStagingRootContainment:
    """`run_ivy_compile`'s `workspace_root` is a cross-check (ticket 12 R5).

    The two roots come from **two independent `detect_ivy_workspace` calls with
    different start points**: the caller's is detected once at startup, the
    staged directories per compile from the file's own directory. They agree
    today only because every protocol marker's ``"../.."`` offset happens to
    land on the root the startup heuristic finds -- agreement by coincidence.

    Warn, never block: refusing to compile on a divergence would be a new
    failure mode, and a silent divergence is the one being closed.
    """

    def test_a_directory_outside_the_workspace_is_reported(self, tmp_path):
        ws = tmp_path / "workspace"
        ws.mkdir()
        inside = ws / "protocol-testing" / "bgp"
        outside = tmp_path / "elsewhere" / "bgp"

        warning = _containment_warning([str(inside), str(outside)], str(ws))

        assert warning is not None
        assert str(outside) in warning and str(ws) in warning
        assert str(inside) not in warning

    def test_directories_inside_the_workspace_are_silent(self, tmp_path):
        """Without this the check could 'pass' by warning on everything."""
        ws = tmp_path / "workspace"
        inside = ws / "protocol-testing" / "bgp"

        assert _containment_warning([str(inside), str(ws)], str(ws)) is None

    def test_an_unusable_root_never_raises(self, tmp_path):
        """The cross-check must never be the thing that breaks a compile.

        `os.path.commonpath` raises `ValueError` on an empty element and across
        drives. Both inputs are `abspath`-ed first, so a *relative* root
        resolves against the cwd and legitimately diverges, which is a warning
        rather than a crash. Empty strings are the real hazard and are guarded.
        """
        inside = tmp_path / "bgp"

        assert _containment_warning([str(inside)], "") is None
        assert _containment_warning([""], str(tmp_path)) is None
        assert _containment_warning([str(inside)], "relative/path") is not None
