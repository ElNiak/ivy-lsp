"""Tests for Z3DIR injection and workspace file staging in run_ivy_compile."""

import os
from pathlib import Path

from ivy_lsp.core.verification import (
    _containment_warning,
    _find_staging_root,
    _stage_workspace_files,
)


class TestFindWorkspaceRoot:
    def test_finds_ivyworkspace_in_parent(self, tmp_path):
        ws_root = tmp_path / "protocol-testing" / "bgp"
        ws_root.mkdir(parents=True)
        (ws_root / ".ivyworkspace").write_text("version: 3")
        test_file = ws_root / "bgp_tests" / "speaker_tests" / "test.ivy"
        test_file.parent.mkdir(parents=True)
        test_file.write_text("#lang ivy1.7")
        assert _find_staging_root(str(test_file)) == str(ws_root)

    def test_returns_none_when_no_workspace(self, tmp_path):
        test_file = tmp_path / "test.ivy"
        test_file.write_text("#lang ivy1.7")
        assert _find_staging_root(str(test_file)) is None


class TestStageWorkspaceFiles:
    def test_copies_ivy_files_from_workspace(self, tmp_path):
        ws_root = tmp_path / "bgp"
        (ws_root / "bgp_stack").mkdir(parents=True)
        (ws_root / "bgp_stack" / "bgp_fsm.ivy").write_text("#lang ivy1.7\n# fsm")
        (ws_root / "bgp_utils").mkdir(parents=True)
        (ws_root / "bgp_utils" / "bgp_type.ivy").write_text("#lang ivy1.7\n# type")
        include_dir = tmp_path / "include" / "1.7"
        include_dir.mkdir(parents=True)
        staged = _stage_workspace_files(str(ws_root), str(include_dir))
        assert (include_dir / "bgp_fsm.ivy").exists()
        assert (include_dir / "bgp_type.ivy").exists()
        assert len(staged) == 2

    def test_cleanup_removes_staged_files(self, tmp_path):
        ws_root = tmp_path / "bgp"
        (ws_root / "stack").mkdir(parents=True)
        (ws_root / "stack" / "a.ivy").write_text("#lang ivy1.7")
        include_dir = tmp_path / "include" / "1.7"
        include_dir.mkdir(parents=True)
        (include_dir / "existing.ivy").write_text("# keep me")
        staged = _stage_workspace_files(str(ws_root), str(include_dir))
        for f in staged:
            os.remove(f)
        assert not (include_dir / "a.ivy").exists()
        assert (include_dir / "existing.ivy").exists()


class TestFindWorkspaceRootDelegatesToCanonicalDetection:
    """`_find_staging_root` resolves through `detect_ivy_workspace`.

    Ruled 2026-09-10 (harness-consolidation ticket 12). The two resolvers used to
    answer different questions -- this one returned the *nearest* `.ivyworkspace`,
    while `detect_ivy_workspace` returns a workspace **root** plus the
    `include_paths` that scope it. Only the second understands git worktrees, and
    a real marker can carry a `workspace_root_offset` that re-roots it, so on the
    live corpus they disagreed: `.../protocol-testing/bgp` versus
    `.../panther_ivy` + `include_paths=['protocol-testing/bgp']`.

    **The answer is the join, never the root alone**, and that distinction is not
    cosmetic: `_stage_workspace_files` globs `**/*.ivy` and flattens by basename
    into Ivy's *shared* include dir. Measured on the corpus, staging from the
    scoped path copies 40 files for bgp; staging from the bare workspace root
    copies 417, of which 127 are silently overwritten by same-named files from
    other protocols.
    """

    @staticmethod
    def _marker(layers: list[list[str]] | None, offset: str | None = None) -> str:
        """A marker declaring one workspace layer per element of *layers*.

        One layer per protocol is how the real root marker is written, and the
        distinction matters: paths inside a single layer are one unit (quic's
        layer spans six directories), while separate layers are separate
        protocols and must never be staged together.
        """
        import json

        data: dict = {"version": 3, "scope_detection": "auto"}
        if offset is not None:
            data["workspace_root_offset"] = offset
        if layers is not None:
            data["workspace_layers"] = [
                {"id": f"p{i}", "include_paths": paths, "priority": 9}
                for i, paths in enumerate(layers)
            ]
        return json.dumps(data)

    def test_offset_marker_resolves_to_the_scoped_path_not_the_repo_root(
        self, tmp_path
    ):
        """A marker that re-roots itself must still stage only its own scope.

        This is the shape every real protocol marker has: it sits in
        `protocol-testing/<p>/` and carries `workspace_root_offset: "../.."`, so
        the detected root is the repo while the scope is the protocol directory.
        """
        proto = tmp_path / "panther_ivy" / "protocol-testing" / "bgp"
        proto.mkdir(parents=True)
        (proto / ".ivyworkspace").write_text(
            self._marker([["protocol-testing/bgp"]], offset="../..")
        )
        src = proto / "bgp_stack" / "fsm.ivy"
        src.parent.mkdir(parents=True)
        src.write_text("#lang ivy1.7")

        resolved = _find_staging_root(str(src))

        assert resolved == str(proto)
        assert resolved != str(tmp_path / "panther_ivy"), (
            "staged from the bare workspace root -- on the real corpus that is "
            "417 files instead of 40, with 127 silently overwritten"
        )

    def test_picks_the_layer_that_contains_the_file(self, tmp_path):
        """A root marker scoping several protocols must not stage all of them."""
        root = tmp_path / "panther_ivy"
        root.mkdir()
        (root / ".ivyworkspace").write_text(
            self._marker([["protocol-testing/bgp"], ["protocol-testing/quic"]])
        )
        src = root / "protocol-testing" / "quic" / "quic_stack" / "frame.ivy"
        src.parent.mkdir(parents=True)
        src.write_text("#lang ivy1.7")
        (root / "protocol-testing" / "bgp").mkdir(parents=True)

        assert _find_staging_root(str(src)) == str(root / "protocol-testing" / "quic")

    def test_a_multi_directory_layer_stages_the_whole_layer(self, tmp_path):
        """Paths within ONE layer are one unit -- stage their common ancestor.

        quic's layer spans six directories (`quic_stack`, `quic_utils`,
        `tls_stack`, `quic_shims`, `quic_config`, `quic_entities`). Selecting
        only the directory containing the edited file stages a *partial*
        protocol and the compile fails on the siblings: measured, that drops
        quic from 91 staged files to 16 and apt from 222 to 23.
        """
        root = tmp_path / "panther_ivy"
        root.mkdir()
        (root / ".ivyworkspace").write_text(
            self._marker(
                [
                    [
                        "protocol-testing/quic/quic_stack",
                        "protocol-testing/quic/tls_stack",
                    ]
                ]
            )
        )
        src = root / "protocol-testing" / "quic" / "quic_stack" / "frame.ivy"
        src.parent.mkdir(parents=True)
        src.write_text("#lang ivy1.7")
        (root / "protocol-testing" / "quic" / "tls_stack").mkdir(parents=True)

        assert _find_staging_root(str(src)) == str(root / "protocol-testing" / "quic")

    def test_a_corrupt_marker_stages_anyway_and_reports_to_the_caller(self, tmp_path):
        """Warn-and-stage beats reject-and-stage-nothing, and it must be visible.

        Ticket 12 R4/R6. A marker that exists but does not parse must not
        silently disable staging -- the caller's `if ws_root` guard makes that
        invisible and the compile fails later with missing includes that read
        like a model defect. And the report has to reach the *caller*: a
        `log.warning` reaches neither the caller nor the model.
        """
        ws = tmp_path / "protocol-testing" / "bgp"
        ws.mkdir(parents=True)
        (ws / ".ivyworkspace").write_text("this is not json")
        src = ws / "stack" / "fsm.ivy"
        src.parent.mkdir(parents=True)
        src.write_text("#lang ivy1.7")

        warnings: list[str] = []
        resolved = _find_staging_root(str(src), warnings=warnings)

        assert resolved == str(ws), "a corrupt marker must still stage its own dir"
        assert warnings, "the corrupt marker was not reported to the caller"
        assert ".ivyworkspace" in warnings[0] and str(ws) in warnings[0]

    def test_falls_back_to_the_root_when_the_marker_scopes_nothing(self, tmp_path):
        """No `include_paths` is legitimate -- do not index blindly."""
        root = tmp_path / "ws"
        root.mkdir()
        (root / ".ivyworkspace").write_text(self._marker(None))
        src = root / "a" / "b.ivy"
        src.parent.mkdir(parents=True)
        src.write_text("#lang ivy1.7")

        assert _find_staging_root(str(src)) == str(root)


class TestStagingRootContainment:
    """`run_ivy_compile`'s `workspace_root` is a cross-check (ticket 12 R5).

    The parameter was dead on all three `run_ivy_*` functions. It is deleted from
    `run_ivy_check` and `run_ivy_show` and given a job here, because the two roots
    come from **two independent `detect_ivy_workspace` calls with different start
    points**: `ctx.root` is detected once at startup, the staging root per compile
    from the file's own directory. They agree today only because every protocol
    marker's ``"../.."`` offset happens to land on the root the startup heuristic
    finds -- agreement by coincidence. A marker added without an offset, or a
    compile of a file outside a marked tree, splits them, and staging would then
    copy from outside the workspace the caller believes it is in.

    Warn, never block: refusing to compile on a divergence would be a new failure
    mode, and a silent divergence is the one being closed.
    """

    def test_a_staging_root_outside_the_workspace_is_reported(self, tmp_path):
        ws = tmp_path / "workspace"
        ws.mkdir()
        outside = tmp_path / "elsewhere" / "bgp"
        outside.mkdir(parents=True)

        warning = _containment_warning(str(outside), str(ws))

        assert warning is not None
        assert str(outside) in warning and str(ws) in warning

    def test_a_staging_root_inside_the_workspace_is_silent(self, tmp_path):
        """Without this the check could 'pass' by warning on everything."""
        ws = tmp_path / "workspace"
        inside = ws / "protocol-testing" / "bgp"
        inside.mkdir(parents=True)

        assert _containment_warning(str(inside), str(ws)) is None

    def test_the_workspace_root_itself_is_contained(self, tmp_path):
        ws = tmp_path / "workspace"
        ws.mkdir()

        assert _containment_warning(str(ws), str(ws)) is None

    def test_an_unusable_root_never_raises(self, tmp_path):
        """The cross-check must never be the thing that breaks a compile.

        `os.path.commonpath` raises `ValueError` on an empty sequence element and
        across drives. Both inputs are `abspath`-ed first, so a *relative* root is
        not an error case -- it resolves against the cwd and then legitimately
        diverges, which is a warning rather than a crash. Empty strings are the
        real hazard and are guarded.
        """
        inside = tmp_path / "bgp"
        inside.mkdir()

        assert _containment_warning(str(inside), "") is None
        assert _containment_warning("", str(tmp_path)) is None
        # Relative: resolves against cwd, so it reports rather than raises.
        assert _containment_warning(str(inside), "relative/path") is not None
