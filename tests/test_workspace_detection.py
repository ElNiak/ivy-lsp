"""Tests for ivy_lsp.core.workspace.detection module."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ivy_lsp.core.workspace import detection
from ivy_lsp.core.workspace.detection import (
    WorkspaceConfig,
    detect_ivy_workspace,
    faulty_markers,
    workspace_exclude_paths,
)
from ivy_lsp.infra.config import reset_config
from tests.helpers.entry_point import framed, read_or_unreadable, replies_of
from tests.helpers.mcp_child import ivy_lsp_root, run_mcp_child

# Where a PANTHER checkout holds its panther_ivy folder.
_PANTHER_IVY = ("panther", "plugins", "services", "testers", "panther_ivy")


@pytest.fixture
def tmp_workspace(tmp_path, monkeypatch):
    """A folder from which detection sees only what the test puts there.

    Detection reads the start folder and the nine folders above it, once for a
    marker, once for a PANTHER checkout and once for a git worktree. This folder
    has nine folders of its own above it, so none of the three walks reads what
    is around the temporary folder. A test named ``..._ten_levels_up_...`` pins
    the bound of each walk: raise a bound and this folder's depth together.
    No setting names a workspace.
    """
    monkeypatch.delenv("IVY_WORKSPACE_ROOT", raising=False)
    monkeypatch.delenv("IVY_LSP_WORKSPACE_HINT", raising=False)
    reset_config()
    root = tmp_path.joinpath(*"abcdefghij")
    root.mkdir(parents=True)
    return root


def _mark_protocol(protocol_testing, name):
    """Give the protocol *name* a marker with one layer of the same name."""
    folder = protocol_testing / name
    folder.mkdir(parents=True)
    marker = {
        "version": 3,
        "workspace_root_offset": "../..",
        "workspace_layers": [
            {"id": name, "include_paths": [f"protocol-testing/{name}"]}
        ],
    }
    (folder / ".ivyworkspace").write_text(json.dumps(marker))


@pytest.fixture
def ivyworkspace_marker(tmp_workspace):
    """Create a v3 .ivyworkspace marker file in the tmp workspace."""
    marker = {
        "version": 3,
        "workspace_layers": [{"id": "default", "include_paths": ["protocol-testing"]}],
        "exclude_paths": ["test", "doc"],
    }
    marker_path = tmp_workspace / ".ivyworkspace"
    marker_path.write_text(json.dumps(marker))
    return marker_path


class TestReadMarker:
    def test_a_marker_that_cannot_be_opened_is_passed_over(self, tmp_workspace):
        pt = tmp_workspace.joinpath(*_PANTHER_IVY, "protocol-testing")
        # It sorts first, so the protocol after it must still be merged.
        (pt / "apt" / ".ivyworkspace").mkdir(parents=True)
        _mark_protocol(pt, "minip")
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert [layer.id for layer in config.workspace_layers] == ["minip"]

    def test_invalid_json(self, tmp_workspace):
        bad = tmp_workspace / ".ivyworkspace"
        bad.write_text("not json {{{")
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert config.detected_by == "fallback"

    def test_non_object_json(self, tmp_workspace):
        bad = tmp_workspace / ".ivyworkspace"
        bad.write_text('"just a string"')
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert config.detected_by == "fallback"


class TestWalkUpForMarker:
    def test_marker_in_current_dir(self, tmp_workspace, ivyworkspace_marker):
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert config.detected_by == "marker"
        assert config.workspace_root == str(tmp_workspace)
        assert config.include_paths == ["protocol-testing"]

    def test_marker_ten_levels_up_is_not_read(
        self, tmp_path, tmp_workspace, ivyworkspace_marker
    ):
        ivyworkspace_marker.rename(tmp_path / ".ivyworkspace")
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert config.detected_by == "fallback"
        nine_below = detect_ivy_workspace(start_dir=str(tmp_workspace.parent))
        assert nine_below.detected_by == "marker"


class TestWalkDownForMarker:
    def test_marker_in_subdirectory(self, tmp_workspace):
        sub = tmp_workspace / "project" / "ivy"
        sub.mkdir(parents=True)
        marker = {
            "version": 3,
            "workspace_layers": [{"id": "default", "include_paths": ["src"]}],
        }
        (sub / ".ivyworkspace").write_text(json.dumps(marker))
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert config.detected_by == "marker"
        assert config.workspace_root == str(sub)
        assert config.include_paths == ["src"]

    def test_marker_too_deep(self, tmp_workspace):
        deep = tmp_workspace.joinpath(*"1234567")
        deep.mkdir(parents=True)
        (deep / ".ivyworkspace").write_text(
            json.dumps({"version": 3, "workspace_layers": []})
        )
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert config.detected_by == "fallback"

    def test_skips_sub_workspace_marker(self, tmp_workspace):
        """Walk-down skips markers whose resolved root differs from start_dir."""
        project = tmp_workspace / "project"
        sub = project / "protocol-testing" / "quic"
        sub.mkdir(parents=True)
        marker = {
            "version": 3,
            "workspace_root_offset": "../..",
            "workspace_layers": [
                {"id": "quic", "include_paths": ["protocol-testing/quic"]}
            ],
        }
        (sub / ".ivyworkspace").write_text(json.dumps(marker))
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert config.detected_by == "fallback"

    @pytest.mark.parametrize("backwards", [False, True])
    def test_the_first_folder_by_name_wins(self, tmp_workspace, monkeypatch, backwards):
        """Two projects below the start: the disk's order does not choose."""
        for name in ("alpha", "beta"):
            (tmp_workspace / name).mkdir()
            (tmp_workspace / name / ".ivyworkspace").write_text(
                json.dumps({"version": 3, "workspace_layers": []})
            )
        walk = os.walk

        def in_disk_order(top):
            for dirpath, dirnames, filenames in walk(top):
                dirnames.sort(reverse=backwards)
                yield dirpath, dirnames, filenames

        monkeypatch.setattr(os, "walk", in_disk_order)
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert config.workspace_root == str(tmp_workspace / "alpha")


class TestAtTheRootOfACheckout:
    """The start folder is itself a panther_ivy checkout."""

    @pytest.fixture
    def checkout(self, tmp_workspace):
        """A checkout of two protocols, with no root marker."""
        for name in ("minip", "quic"):
            _mark_protocol(tmp_workspace / "protocol-testing", name)
        (tmp_workspace / "panther_ivy.py").write_text("# marker")
        return tmp_workspace

    def test_the_root_answers_as_a_folder_below_it(self, checkout):
        (checkout / "docs").mkdir()
        config = detect_ivy_workspace(start_dir=str(checkout))
        assert config.workspace_root == str(checkout)
        assert [layer.id for layer in config.workspace_layers] == ["minip", "quic"]
        assert config == detect_ivy_workspace(start_dir=str(checkout / "docs"))

    def test_a_root_marker_comes_first(self, checkout):
        marker = {
            "version": 3,
            "workspace_layers": [{"id": "all", "include_paths": ["protocol-testing"]}],
        }
        (checkout / ".ivyworkspace").write_text(json.dumps(marker))
        config = detect_ivy_workspace(start_dir=str(checkout))
        assert config.detected_by == "marker"
        assert [layer.id for layer in config.workspace_layers] == ["all"]

    def test_a_start_inside_a_protocol_answers_with_that_protocol(self, checkout):
        start = checkout / "protocol-testing" / "quic"
        config = detect_ivy_workspace(start_dir=str(start))
        assert [layer.id for layer in config.workspace_layers] == ["quic"]
        assert config.workspace_groups == {"quic": ["quic"]}

    def test_below_a_checkout_a_marker_further_down_still_comes_first(self, checkout):
        """Only the checkout's own root is merged before the walk down."""
        project = checkout / "docs" / "project"
        project.mkdir(parents=True)
        (project / ".ivyworkspace").write_text(
            json.dumps({"version": 3, "workspace_layers": []})
        )
        config = detect_ivy_workspace(start_dir=str(checkout / "docs"))
        assert config.workspace_root == str(project)

    def test_a_checkout_with_no_protocol_marker_is_walked_down(self, tmp_workspace):
        (tmp_workspace / "protocol-testing").mkdir()
        (tmp_workspace / "panther_ivy.py").write_text("# marker")
        project = tmp_workspace / "project"
        project.mkdir()
        (project / ".ivyworkspace").write_text(
            json.dumps({"version": 3, "workspace_layers": []})
        )
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert config.workspace_root == str(project)

    @pytest.mark.parametrize("holds_a_checkout", [False, True])
    def test_a_protocol_testing_folder_alone_is_no_checkout(
        self, checkout, holds_a_checkout
    ):
        """Without ``panther_ivy.py`` the walk down's first marker answers."""
        (checkout / "panther_ivy.py").unlink()
        if holds_a_checkout:
            nested = checkout.joinpath(*_PANTHER_IVY)
            (nested / "protocol-testing").mkdir(parents=True)
            (nested / "panther_ivy.py").write_text("# marker")
        config = detect_ivy_workspace(start_dir=str(checkout))
        assert config.detected_by == "marker"
        assert [layer.id for layer in config.workspace_layers] == ["minip"]
        assert config.workspace_groups == {"minip": ["minip"]}

    def test_a_folder_that_holds_a_checkout_is_walked_down(self, tmp_workspace):
        """The start itself must be the checkout, not a PANTHER folder around it."""
        project = tmp_workspace / "project"
        project.mkdir()
        (project / ".ivyworkspace").write_text(
            json.dumps({"version": 3, "workspace_layers": []})
        )
        nested = tmp_workspace.joinpath(*_PANTHER_IVY)
        _mark_protocol(nested / "protocol-testing", "quic")
        (nested / "panther_ivy.py").write_text("# marker")
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert config.workspace_root == str(project)


class TestPantherHeuristic:
    def test_inside_panther_ivy(self, tmp_workspace):
        """A start below the checkout's root finds the checkout around it."""
        _mark_protocol(tmp_workspace / "protocol-testing", "quic")
        (tmp_workspace / "panther_ivy.py").write_text("# marker")
        start = tmp_workspace / "docs"
        start.mkdir()
        config = detect_ivy_workspace(start_dir=str(start))
        assert config.detected_by == "heuristic+marker"
        assert config.project_type == "panther"
        assert config.workspace_root == str(tmp_workspace)

    def test_checkout_ten_levels_up_is_not_found(self, tmp_path, tmp_workspace):
        _mark_protocol(tmp_path / "protocol-testing", "quic")
        (tmp_path / "panther_ivy.py").write_text("# marker")
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert config.detected_by == "fallback"
        nine_below = detect_ivy_workspace(start_dir=str(tmp_workspace.parent))
        assert nine_below.detected_by == "heuristic+marker"

    @pytest.mark.parametrize("name", ["build", ".quic"])
    def test_a_folder_that_is_no_protocols_is_not_merged(self, tmp_workspace, name):
        """By its name: every search skips the one, and the other is hidden."""
        root = tmp_workspace / "panther_ivy"
        protocols = root / "protocol-testing"
        protocols.mkdir(parents=True)
        (root / "panther_ivy.py").touch()
        _mark_protocol(protocols, "bgp")
        _mark_protocol(protocols, name)

        cfg = detect_ivy_workspace(str(root))

        assert sorted(cfg.workspace_groups) == ["bgp"]

    def test_no_protocol_markers_is_no_workspace(self, tmp_workspace):
        """PANTHER structure without per-protocol markers is not a workspace."""
        tmp_workspace.joinpath(*_PANTHER_IVY, "protocol-testing").mkdir(parents=True)
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert config.detected_by == "fallback"


class TestDetectIvyWorkspace:
    def test_explicit_workspace_overrides_all(self, tmp_workspace):
        config = detect_ivy_workspace(
            start_dir=str(tmp_workspace),
            explicit_workspace=str(tmp_workspace / "my_ws"),
        )
        assert config.detected_by == "explicit"
        assert config.workspace_root == str(tmp_workspace / "my_ws")

    def test_env_workspace_overrides(self, tmp_workspace, monkeypatch):
        monkeypatch.setenv("IVY_WORKSPACE_ROOT", str(tmp_workspace / "env_ws"))
        reset_config()
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert config.detected_by == "explicit"
        assert config.workspace_root == str(tmp_workspace / "env_ws")

    def test_the_retired_root_name_is_not_explicit(self, tmp_workspace, monkeypatch):
        monkeypatch.setenv("IVY_LSP_WORKSPACE", str(tmp_workspace / "env_ws"))
        reset_config()
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert config.detected_by != "explicit"

    def test_env_workspace_hint(self, tmp_workspace, monkeypatch):
        sub = tmp_workspace / "ivy-project"
        sub.mkdir()
        marker = {
            "version": 3,
            "workspace_layers": [{"id": "default", "include_paths": ["models"]}],
        }
        (sub / ".ivyworkspace").write_text(json.dumps(marker))
        monkeypatch.setenv("IVY_LSP_WORKSPACE_HINT", "ivy-project")
        reset_config()
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert config.detected_by == "hint"
        assert config.workspace_root == str(sub)

    def test_marker_walk_up(self, tmp_workspace, ivyworkspace_marker):
        child = tmp_workspace / "sub" / "deep"
        child.mkdir(parents=True)
        config = detect_ivy_workspace(start_dir=str(child))
        assert config.detected_by == "marker"
        assert config.workspace_root == str(tmp_workspace)

    def test_fallback_to_start_dir(self, tmp_workspace):
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert config.detected_by == "fallback"
        assert config.workspace_root == str(tmp_workspace)

    def test_explicit_include_exclude_paths(self, tmp_workspace):
        config = detect_ivy_workspace(
            start_dir=str(tmp_workspace),
            explicit_workspace=str(tmp_workspace),
            explicit_include_paths=["src"],
            explicit_exclude_paths=["vendor"],
        )
        assert config.include_paths == ["src"]
        assert config.exclude_paths == ["vendor"]

    def test_panther_heuristic_detected(self, tmp_workspace):
        panther_ivy = tmp_workspace.joinpath(*_PANTHER_IVY)
        _mark_protocol(panther_ivy / "protocol-testing", "quic")
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert config.detected_by == "heuristic+marker"
        assert config.project_type == "panther"
        assert config.workspace_root == str(panther_ivy)
        assert config.include_paths == ["protocol-testing/quic"]


def _link_worktree(worktree, main_repo, prefix="gitdir: "):
    """Make *worktree* a git worktree of *main_repo*, as its ``.git`` file says."""
    gitdir = main_repo / ".git" / "worktrees" / worktree.name
    gitdir.mkdir(parents=True)
    (gitdir / "commondir").write_text("../..")
    (worktree / ".git").write_text(f"{prefix}{gitdir}")


class TestResolveGitWorktree:
    @pytest.fixture
    def main_repo(self, tmp_workspace):
        """A main working tree with a marker one folder down."""
        main_repo = tmp_workspace / "main-repo"
        (main_repo / "ivy").mkdir(parents=True)
        (main_repo / "ivy" / ".ivyworkspace").write_text(
            json.dumps({"version": 3, "workspace_layers": []})
        )
        return main_repo

    @pytest.fixture
    def worktree(self, tmp_workspace):
        worktree = tmp_workspace / "worktree"
        worktree.mkdir()
        return worktree

    def test_worktree_resolves_to_main_tree(self, main_repo, worktree):
        """A worktree with no marker of its own uses its main tree's."""
        _link_worktree(worktree, main_repo)
        config = detect_ivy_workspace(start_dir=str(worktree))
        assert config.detected_by == "worktree+marker"
        assert config.workspace_root == str(main_repo / "ivy")

    def test_worktree_ten_levels_up_is_not_followed(self, main_repo, worktree):
        _link_worktree(worktree, main_repo)
        start = worktree.joinpath(*"abcdefghij")
        start.mkdir(parents=True)
        config = detect_ivy_workspace(start_dir=str(start))
        assert config.detected_by == "fallback"
        nine_below = detect_ivy_workspace(start_dir=str(start.parent))
        assert nine_below.detected_by == "worktree+marker"

    def test_regular_repo_in_a_worktree_is_not_followed(self, main_repo, worktree):
        """A repository of its own, cloned inside a worktree, is not the worktree."""
        _link_worktree(worktree, main_repo)
        clone = worktree / "clone"
        (clone / ".git").mkdir(parents=True)
        config = detect_ivy_workspace(start_dir=str(clone))
        assert config.detected_by == "fallback"

    def test_git_file_that_names_no_gitdir_is_not_followed(self, main_repo, worktree):
        _link_worktree(worktree, main_repo, prefix="target: ")
        config = detect_ivy_workspace(start_dir=str(worktree))
        assert config.detected_by == "fallback"


class TestWorktreeWorkspaceDetection:
    def test_worktree_detects_panther_via_main_tree(self, tmp_workspace):
        """Detection follows the worktree's link to the PANTHER checkout."""
        # Main repo with panther_ivy
        main_repo = tmp_workspace / "main"
        panther_ivy = main_repo.joinpath(*_PANTHER_IVY)
        _mark_protocol(panther_ivy / "protocol-testing", "quic")

        # Worktree with empty panther_ivy (simulates uninitialized submodule)
        worktree = tmp_workspace / "worktree"
        worktree.joinpath(*_PANTHER_IVY).mkdir(parents=True)
        _link_worktree(worktree, main_repo)

        config = detect_ivy_workspace(start_dir=str(worktree))
        assert "worktree" in config.detected_by
        assert config.project_type == "panther"
        assert config.workspace_root == str(panther_ivy)

    @pytest.fixture
    def worktree_of_a_checkout(self, tmp_workspace):
        """A worktree with no protocol; its main tree is a checkout of two."""
        main_repo = tmp_workspace / "outer" / "main"
        for name in ("minip", "quic"):
            _mark_protocol(main_repo / "protocol-testing", name)
        (main_repo / "panther_ivy.py").write_text("# marker")
        worktree = tmp_workspace / "worktree"
        worktree.mkdir()
        _link_worktree(worktree, main_repo)
        return main_repo, worktree

    def test_a_main_tree_that_is_a_checkout_merges_its_protocols(
        self, worktree_of_a_checkout
    ):
        main_repo, worktree = worktree_of_a_checkout
        config = detect_ivy_workspace(start_dir=str(worktree))
        assert config.detected_by == "worktree+heuristic+marker"
        assert config.workspace_root == str(main_repo)
        assert [layer.id for layer in config.workspace_layers] == ["minip", "quic"]

    def test_the_main_trees_root_marker_comes_first(self, worktree_of_a_checkout):
        main_repo, worktree = worktree_of_a_checkout
        marker = {
            "version": 3,
            "workspace_layers": [{"id": "all", "include_paths": ["protocol-testing"]}],
        }
        (main_repo / ".ivyworkspace").write_text(json.dumps(marker))
        config = detect_ivy_workspace(start_dir=str(worktree))
        assert config.detected_by == "worktree+marker"
        assert [layer.id for layer in config.workspace_layers] == ["all"]

    def test_a_main_tree_whose_markers_are_all_refused(self, worktree_of_a_checkout):
        """No marker of it is taken up; the start stays the workspace."""
        main_repo, worktree = worktree_of_a_checkout
        for name in ("minip", "quic"):
            _exclude(
                main_repo / "protocol-testing" / name,
                workspace_layers=[{"priority": 1}],
            )
        config = detect_ivy_workspace(start_dir=str(worktree))
        assert config.detected_by == "fallback"
        assert config.workspace_root == str(worktree)

    @pytest.mark.parametrize(
        "fields",
        [
            {"workspace_layers": [{"priority": 1}]},
            {"workspace_root_offset": None},
        ],
        ids=["faulty-layer", "no-offset"],
    )
    def test_a_worktree_whose_only_marker_is_refused_is_not_left(
        self, worktree_of_a_checkout, caplog, fields
    ):
        """The main tree is sound, but its files are another checkout's."""
        _, worktree = worktree_of_a_checkout
        (worktree / "panther_ivy.py").write_text("")
        _exclude(worktree / "protocol-testing" / "quic", **fields)
        config = detect_ivy_workspace(start_dir=str(worktree))
        assert config.workspace_root == str(worktree)
        assert config.detected_by == "fallback"
        [told] = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        assert told.startswith("Skipping protocol quic: ")

    def test_a_worktree_with_no_marker_uses_its_main_tree(self, worktree_of_a_checkout):
        """A checkout as well, when nothing of it was refused."""
        main_repo, worktree = worktree_of_a_checkout
        (worktree / "panther_ivy.py").write_text("")
        (worktree / "protocol-testing" / "quic").mkdir(parents=True)
        config = detect_ivy_workspace(start_dir=str(worktree))
        assert config.workspace_root == str(main_repo)
        assert config.detected_by == "worktree+heuristic+marker"

    MARKERS = {
        "wrong-root": {"workspace_root_offset": "../../../.."},
        "version-1": {"version": 1},
        "faulty-layer": {"workspace_layers": [{"priority": 1}]},
    }

    @pytest.mark.parametrize("marker", MARKERS)
    @pytest.mark.parametrize("start", ["", "panther", "ivy", "ivy/docs", "ivy/pt"])
    def test_a_panther_worktree_whose_markers_are_refused_is_not_left(
        self, worktree_of_a_checkout, caplog, marker, start
    ):
        """Its own files are the ones meant, wherever in it the start is."""
        _, worktree = worktree_of_a_checkout
        panther_ivy = worktree.joinpath(*_PANTHER_IVY)
        _exclude(panther_ivy / "protocol-testing" / "quic", **self.MARKERS[marker])
        (panther_ivy / "panther_ivy.py").write_text("")
        (panther_ivy / "docs").mkdir()
        places = {"ivy": panther_ivy, "ivy/docs": panther_ivy / "docs"}
        places["ivy/pt"] = panther_ivy / "protocol-testing"
        folder = places.get(start, worktree / start)
        caplog.set_level("INFO")
        config = detect_ivy_workspace(start_dir=str(folder))
        assert (config.workspace_root, config.detected_by) == (str(folder), "fallback")
        assert "refused" in caplog.text

    @pytest.mark.parametrize("marker", MARKERS)
    @pytest.mark.parametrize("start", ["", "co", "co/docs", "co/protocol-testing"])
    def test_nor_is_a_folder_with_protocols_and_no_panther_ivy_file(
        self, worktree_of_a_checkout, marker, start
    ):
        _, worktree = worktree_of_a_checkout
        quic = worktree / "co" / "protocol-testing" / "quic"
        _exclude(quic, **self.MARKERS[marker])
        (worktree / "co" / "docs").mkdir()
        config = detect_ivy_workspace(start_dir=str(worktree / start))
        assert config.workspace_root == str(worktree / start)
        assert config.detected_by == "fallback"

    @pytest.mark.parametrize("protocols", ["none", "one-is-sound"])
    def test_a_worktree_that_refuses_nothing_whole_still_uses_its_main_tree(
        self, worktree_of_a_checkout, protocols
    ):
        """No marker, or a sound one that gives a folder below the start."""
        main_repo, worktree = worktree_of_a_checkout
        pt = worktree / "co" / "protocol-testing"
        (pt / "apt").mkdir(parents=True)
        if protocols == "one-is-sound":
            _exclude(pt / "apt", workspace_layers=[{"priority": 1}])
            _exclude(pt / "quic")
        config = detect_ivy_workspace(start_dir=str(worktree))
        assert config.workspace_root == str(main_repo)

    def test_refused_markers_of_a_main_tree_around_it_do_not_keep_a_start(
        self, tmp_workspace
    ):
        """The main tree's own root marker answers, as from anywhere else."""
        main_repo = tmp_workspace / "main"
        _exclude(main_repo / "protocol-testing" / "quic", version=1)
        (main_repo / "panther_ivy.py").write_text("")
        _exclude(main_repo / "tools", workspace_root_offset="..")
        worktree = main_repo / ".worktrees" / "one"
        worktree.mkdir(parents=True)
        _link_worktree(worktree, main_repo)
        config = detect_ivy_workspace(start_dir=str(worktree))
        assert config.workspace_root == str(main_repo)
        assert config.detected_by == "worktree+marker"

    @pytest.mark.parametrize("start", ["", "panther"])
    def test_a_refused_marker_elsewhere_in_a_panther_worktree_keeps_no_start(
        self, tmp_workspace, start
    ):
        """Its panther_ivy, which is absent, is the main tree's; a test's is another."""
        main_repo = tmp_workspace / "main"
        panther_ivy = main_repo.joinpath(*_PANTHER_IVY)
        _mark_protocol(panther_ivy / "protocol-testing", "quic")
        worktree = tmp_workspace / "worktree"
        _exclude(worktree / "tests" / "data" / "protocol-testing" / "foo", version=1)
        (worktree / "panther").mkdir()
        _link_worktree(worktree, main_repo)
        config = detect_ivy_workspace(start_dir=str(worktree / start))
        assert config.workspace_root == str(panther_ivy)

        inside = worktree / "tests" / "data"
        config = detect_ivy_workspace(start_dir=str(inside))
        assert config.workspace_root == str(inside)

    def test_a_worktree_whose_protocols_cannot_be_listed_is_not_left(
        self, worktree_of_a_checkout, caplog
    ):
        _, worktree = worktree_of_a_checkout
        (worktree / "panther_ivy.py").write_text("")
        pt = worktree / "protocol-testing"
        _mark_protocol(pt, "quic")
        pt.chmod(0)
        try:
            config = detect_ivy_workspace(start_dir=str(worktree))
        finally:
            pt.chmod(0o755)
        assert (config.workspace_root, config.detected_by) == (
            str(worktree),
            "fallback",
        )
        [told] = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        assert told.startswith(f"Could not look for protocol markers in {pt}: ")

    @pytest.mark.parametrize("fields", [{"version": "3"}, "{no"], ids=["field", "json"])
    def test_a_faulty_marker_at_the_top_of_any_main_tree_keeps_it(
        self, tmp_workspace, caplog, fields
    ):
        """A sound marker below it would make another folder the root."""
        main_repo, worktree = tmp_workspace / "main", tmp_workspace / "worktree"
        _exclude(main_repo, **(fields if isinstance(fields, dict) else {}))
        if isinstance(fields, str):
            (main_repo / ".ivyworkspace").write_text(fields)
        _exclude(main_repo / "sub", workspace_layers=[{"id": "sub"}])
        worktree.mkdir()
        _link_worktree(worktree, main_repo)
        config = detect_ivy_workspace(start_dir=str(worktree))
        assert config.workspace_root == str(main_repo)
        assert config.detected_by == "worktree+fallback"
        assert config.workspace_layers == []
        [told] = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        assert told.startswith(f"The marker {main_repo / '.ivyworkspace'} is faulty: ")

    @pytest.mark.parametrize("shape", ["", "panther_ivy.py"])
    def test_an_unsupported_marker_at_the_top_of_a_main_tree_is_named_once(
        self, tmp_workspace, caplog, shape
    ):
        """It counts as absent, so a marker below it gives the root."""
        main_repo, worktree = tmp_workspace / "main", tmp_workspace / "worktree"
        _exclude(main_repo, version=1)
        _exclude(main_repo / "sub", workspace_layers=[{"id": "sub"}])
        if shape:
            (main_repo / "protocol-testing").mkdir()
            (main_repo / shape).write_text("")
        worktree.mkdir()
        _link_worktree(worktree, main_repo)
        config = detect_ivy_workspace(start_dir=str(worktree))
        assert config.workspace_root == str(main_repo / "sub")
        [told] = [m for m in caplog.messages if "no longer supported" in m]
        assert str(main_repo / ".ivyworkspace") in told

    def test_a_marker_above_the_main_tree_is_not_read(self, worktree_of_a_checkout):
        main_repo, worktree = worktree_of_a_checkout
        marker = {
            "version": 3,
            "workspace_layers": [{"id": "outer", "include_paths": ["main"]}],
        }
        (main_repo.parent / ".ivyworkspace").write_text(json.dumps(marker))
        config = detect_ivy_workspace(start_dir=str(worktree))
        assert config.workspace_root == str(main_repo)
        assert [layer.id for layer in config.workspace_layers] == ["minip", "quic"]


class TestHintWithHeuristic:
    def test_hint_with_panther_structure_and_markers(self, tmp_workspace, monkeypatch):
        """A hint at a folder with PANTHER structure and protocol markers works."""
        panther_ivy = tmp_workspace / "panther_ivy"
        pt = panther_ivy / "protocol-testing"
        pt.mkdir(parents=True)
        (panther_ivy / "panther_ivy.py").write_text("# marker")

        (pt / "quic").mkdir()
        (pt / "quic" / ".ivyworkspace").write_text(
            json.dumps({"version": 3, "workspace_root_offset": "../.."})
        )
        monkeypatch.setenv("IVY_LSP_WORKSPACE_HINT", str(panther_ivy))
        reset_config()
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert config.detected_by == "hint"
        assert config.project_type == "panther"


class TestExplicitWorkspaceWithMarker:
    def test_explicit_workspace_reads_marker(self, tmp_workspace):
        """Explicit workspace with .ivyworkspace should read marker (MCP mode fix)."""
        marker = {
            "version": 3,
            "workspace_layers": [
                {
                    "id": "standard",
                    "include_paths": [
                        "protocol-testing/quic",
                        "protocol-testing/minip",
                    ],
                },
                {"id": "apt", "include_paths": ["protocol-testing/apt"], "priority": 2},
            ],
            "exclude_paths": ["test", "doc"],
        }
        (tmp_workspace / ".ivyworkspace").write_text(json.dumps(marker))
        config = detect_ivy_workspace(
            start_dir="/tmp",
            explicit_workspace=str(tmp_workspace),
        )
        assert config.detected_by == "explicit+marker"
        assert "protocol-testing/quic" in config.include_paths
        assert "protocol-testing/minip" in config.include_paths
        assert "protocol-testing/apt" in config.include_paths
        assert config.exclude_paths == ["test", "doc"]
        assert len(config.workspace_layers) == 2
        assert config.workspace_layers[0].id == "standard"

    def test_explicit_workspace_no_marker_falls_back(self, tmp_workspace):
        """An explicit workspace without .ivyworkspace returns empty paths."""
        config = detect_ivy_workspace(
            start_dir="/tmp",
            explicit_workspace=str(tmp_workspace),
        )
        assert config.detected_by == "explicit"
        assert config.include_paths == []
        assert config.exclude_paths == []

    def test_explicit_cli_paths_override_marker(self, tmp_workspace):
        """Explicit CLI include/exclude paths should override marker-derived ones."""
        marker = {
            "version": 3,
            "workspace_layers": [{"id": "default", "include_paths": ["from-marker"]}],
            "exclude_paths": ["marker-exclude"],
        }
        (tmp_workspace / ".ivyworkspace").write_text(json.dumps(marker))
        config = detect_ivy_workspace(
            start_dir="/tmp",
            explicit_workspace=str(tmp_workspace),
            explicit_include_paths=["cli-include"],
            explicit_exclude_paths=["cli-exclude"],
        )
        assert config.detected_by == "explicit+marker"
        assert config.include_paths == ["cli-include"]
        assert config.exclude_paths == ["cli-exclude"]
        # Layers should still be populated from marker
        assert len(config.workspace_layers) == 1


def _exclude(folder, *names, **fields):
    """Give *folder* a marker that excludes *names*; a protocol's has an offset."""
    folder.mkdir(parents=True, exist_ok=True)
    marker = {"version": 3, "exclude_paths": list(names), **fields}
    if folder.parent.name == "protocol-testing":
        marker.setdefault("workspace_root_offset", "../..")
    (folder / ".ivyworkspace").write_text(json.dumps(marker))


class TestTheWorkspacesExcludedFolders:
    """A folder that any marker excludes is left out for the whole workspace."""

    @pytest.fixture
    def checkout(self, tmp_workspace):
        """A checkout whose root and two protocols each exclude folders."""
        (tmp_workspace / "panther_ivy.py").write_text("")
        pt = tmp_workspace / "protocol-testing"
        _exclude(tmp_workspace, "doc", "./vendor/")
        _exclude(pt / "quic", "doc", "protocol-testing/quic/old")
        _exclude(pt / "apt", f"{tmp_workspace}/protocol-testing/apt/dns")
        return tmp_workspace

    ALL = ["doc", "vendor", "protocol-testing/apt/dns", "protocol-testing/quic/old"]

    def test_the_union_names_each_folder_once_in_one_form(self, checkout):
        assert workspace_exclude_paths(str(checkout)) == tuple(self.ALL)

    @pytest.mark.parametrize("start", ["", "protocol-testing/quic", "protocol-testing"])
    def test_detection_gives_it_wherever_it_starts(self, checkout, start):
        """From a protocol's folder it finds that protocol's marker first."""
        config = detect_ivy_workspace(start_dir=str(checkout / start))
        assert config.workspace_root == str(checkout)
        assert config.exclude_paths == self.ALL

    def test_detection_of_a_root_given_by_name(self, checkout):
        """Without a marker of its own as well."""
        given = {"start_dir": "/tmp", "explicit_workspace": str(checkout)}
        assert detect_ivy_workspace(**given).exclude_paths == self.ALL
        (checkout / ".ivyworkspace").unlink()
        without = detect_ivy_workspace(**given)
        assert without.detected_by == "explicit"
        assert without.exclude_paths == [
            "protocol-testing/apt/dns",
            "doc",
            "protocol-testing/quic/old",
        ]

    @pytest.mark.parametrize("explicit", [True, False])
    def test_a_list_handed_over_stands_in_its_place(self, checkout, explicit):
        config = detect_ivy_workspace(
            start_dir=str(checkout),
            explicit_workspace=str(checkout) if explicit else None,
            explicit_exclude_paths=["mine"],
        )
        assert config.exclude_paths == ["mine"]

    def test_a_marker_without_an_offset_names_folders_from_its_own(self, checkout):
        """Its root is the protocol's folder, and "." there excludes nothing."""
        udp = checkout / "protocol-testing" / "udp"
        _exclude(udp, "old", ".", "", workspace_root_offset=None)
        found = set(workspace_exclude_paths(str(checkout)))
        assert found - set(self.ALL) == {"protocol-testing/udp/old"}

    def test_a_marker_elsewhere_keeps_what_it_excludes(self, tmp_workspace, caplog):
        """One warning says that an index build does not read it."""
        _exclude(tmp_workspace / "tools", "old", workspace_root_offset="..")
        for _ in range(2):
            config = detect_ivy_workspace(start_dir=str(tmp_workspace / "tools"))
            assert config.workspace_root == str(tmp_workspace)
            assert config.exclude_paths == ["old"]
        assert workspace_exclude_paths(str(tmp_workspace)) == ()
        [told] = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        assert str(tmp_workspace / "tools" / ".ivyworkspace") in told
        assert "no index build reads" in told

    @pytest.mark.parametrize("start", ["", "protocol-testing/quic", "above"])
    def test_a_marker_that_builds_read_is_not_warned_of(self, checkout, caplog, start):
        if start == "above":
            (checkout / ".ivyworkspace").unlink()
            _exclude(checkout.parent, "up", workspace_root_offset=checkout.name)
            start = ".."
        try:
            config = detect_ivy_workspace(start_dir=str(checkout / start))
        finally:
            (checkout.parent / ".ivyworkspace").unlink(missing_ok=True)
        assert config.workspace_root == str(checkout)
        assert config.marker_path is not None
        assert "no index build reads" not in caplog.text

    def test_a_protocol_whose_layers_are_skipped_still_excludes(self, checkout):
        """An earlier protocol took its layer's id; the exclusion is no layer's."""
        (checkout / ".ivyworkspace").unlink()
        for name in ("apt", "quic"):
            layer = {"id": "same", "include_paths": [name]}
            _exclude(
                checkout / "protocol-testing" / name,
                f"protocol-testing/{name}/old",
                workspace_layers=[layer],
            )
        config = detect_ivy_workspace(start_dir=str(checkout))
        assert config.detected_by == "heuristic+marker"
        assert config.include_paths == ["apt"]
        assert config.exclude_paths == [
            "protocol-testing/apt/old",
            "protocol-testing/quic/old",
        ]

    @pytest.mark.parametrize(
        ("written", "fault"),
        [
            ("{not json", "it is not a readable JSON object"),
            ("[3]", "it is not a readable JSON object"),
            (b"\xff\xfe", "it is not a readable JSON object"),
            ('{"version": 2, "exclude_paths": ["a"]}', "its version is not supported"),
            ('{"version": "3", "exclude_paths": ["a"]}', "version is not a number"),
            ('{"version": 3, "exclude_paths": 7}', "exclude_paths is not a list"),
            ('{"version": 3, "exclude_paths": "a"}', "exclude_paths is not a list"),
            ('{"version": 3, "exclude_paths": ["a", 7]}', "exclude_paths is not a"),
            ('{"version": 3, "exclude_paths": ["a", "/b\\u0000"]}', "exclude_paths is"),
            ('{"version": 3, "exclude_paths": ["a", "\\ud800"]}', "exclude_paths is"),
            (
                '{"version": 3, "exclude_paths": ["a"], "workspace_root_offset": 7}',
                "workspace_root_offset, 7, is not a path",
            ),
            (
                '{"version": 3, "exclude_paths": ["a"],'
                ' "workspace_root_offset": "../gone"}',
                "workspace_root_offset, '../gone', leads to no folder",
            ),
        ],
    )
    @pytest.mark.parametrize("place", ["", "protocol-testing/udp"])
    def test_a_faulty_marker_leaves_the_rest_standing(
        self, checkout, caplog, place, written, fault
    ):
        """It is named once, however many readers ask."""
        marker = checkout / place / ".ivyworkspace"
        marker.parent.mkdir(exist_ok=True)
        marker.write_bytes(written if isinstance(written, bytes) else written.encode())

        found = [set(workspace_exclude_paths(str(checkout))) for _ in range(2)]

        rest = set(self.ALL) - (set() if place else {"vendor"})
        assert found == [rest] * 2
        assert faulty_markers(str(checkout)) == (os.path.join(place, ".ivyworkspace"),)
        told = [r.getMessage() for r in caplog.records if fault in r.getMessage()]
        assert len(told) == 1 and str(marker) in told[0]

    def test_a_fault_in_a_markers_layers_takes_no_exclusion_away(
        self, checkout, caplog
    ):
        """Nor does it end the detection of a checkout with no marker at its root."""
        (checkout / ".ivyworkspace").unlink()
        apt = checkout / "protocol-testing" / "apt"
        _exclude(apt, "protocol-testing/apt/dns", workspace_layers=[{"priority": 1}])
        config = detect_ivy_workspace(start_dir=str(checkout))
        assert config.detected_by == "heuristic+marker"
        assert "protocol-testing/apt/dns" in config.exclude_paths
        [told] = [r.getMessage() for r in caplog.records if "faulty" in r.getMessage()]
        assert str(apt / ".ivyworkspace") in told

    @pytest.mark.parametrize(
        "fields",
        [
            {"workspace_groups": ["x"]},
            {"workspace_groups": "ab"},
            {"workspace_layers": [{"id": "l", "include_paths": [5]}]},
            {"workspace_layers": [{"id": ["l"], "include_paths": ["x"]}]},
            {"workspace_layers": [{"id": "l", "include_paths": 5}]},
            {"workspace_root_offset": "../..\0"},
        ],
        ids=["groups-list", "groups-text", "path", "id", "paths", "offset"],
    )
    @pytest.mark.parametrize("alone", [False, True])
    def test_a_field_that_cannot_be_merged_skips_its_protocol_alone(
        self, checkout, caplog, fields, alone
    ):
        """And nothing of it is merged, nor taken up when it is the only marker."""
        (checkout / ".ivyworkspace").unlink()
        pt = checkout / "protocol-testing"
        good = [{"id": "good", "include_paths": ["protocol-testing/quic"]}]
        _exclude(pt / "quic", "protocol-testing/quic/old", workspace_layers=good)
        _exclude(pt / "apt", **fields)
        if alone:
            (pt / "quic" / ".ivyworkspace").unlink()
        config = detect_ivy_workspace(start_dir=str(checkout))
        if alone:
            assert (config.workspace_root, config.detected_by, config.marker_path) == (
                str(checkout),
                "fallback",
                None,
            )
            assert config.workspace_layers == config.include_paths == []
            assert config.workspace_groups == {}
            assert f"Skipping protocol apt: {pt / 'apt' / '.ivyworkspace'}" in (
                caplog.text
            )
            return
        assert [layer.id for layer in config.workspace_layers] == ["good"]
        assert config.include_paths == ["protocol-testing/quic"]
        assert config.workspace_groups == {"quic": ["good"]}
        [told] = [r.getMessage() for r in caplog.records if "faulty" in r.getMessage()]
        assert str(pt / "apt" / ".ivyworkspace") in told

    def test_the_walk_down_goes_past_a_marker_that_was_refused(self, checkout):
        """Another marker below a checkout still counts."""
        (checkout / ".ivyworkspace").unlink()
        pt = checkout / "protocol-testing"
        (pt / "quic" / ".ivyworkspace").unlink()
        _exclude(pt / "apt", workspace_layers=[{"priority": 1}])
        _exclude(checkout / "tools", "old", workspace_root_offset="..")
        config = detect_ivy_workspace(start_dir=str(checkout))
        assert config.marker_path == str(checkout / "tools" / ".ivyworkspace")

    @pytest.mark.parametrize(
        "fields",
        [
            {"version": "3"},
            {"workspace_layers": [{"priority": 1}]},
            {"workspace_root_offset": 7},
            "[1]",
            "{no",
        ],
        ids=["version", "layer", "offset", "no-object", "json"],
    )
    @pytest.mark.parametrize("alone", [False, True])
    def test_the_walk_down_goes_past_a_faulty_marker(
        self, tmp_workspace, caplog, fields, alone
    ):
        """One protocol's fault takes the workspace from no other protocol."""
        pt = tmp_workspace / "protocol-testing"
        _exclude(pt / "apt", **(fields if isinstance(fields, dict) else {}))
        if isinstance(fields, str):
            (pt / "apt" / ".ivyworkspace").write_text(fields)
        if not alone:
            _mark_protocol(pt, "quic")

        config = detect_ivy_workspace(start_dir=str(tmp_workspace))

        assert config.workspace_root == str(tmp_workspace)
        if alone:
            assert (config.detected_by, config.marker_path) == ("fallback", None)
        else:
            assert config.marker_path == str(pt / "quic" / ".ivyworkspace")
        told = [m for m in caplog.messages if m.startswith("Looking past the marker")]
        assert len(told) == 1 and str(pt / "apt" / ".ivyworkspace") in told[0]

    FAULTS = {
        "version": ({"version": "3"}, "version is not a number"),
        "version-true": ({"version": True}, "version is not a number"),
        "layer": ({"workspace_layers": [{"priority": 1}]}, "a layer has no 'id'"),
        "groups": ({"workspace_groups": ["quic"]}, "workspace_groups is not a"),
        "group": ({"workspace_groups": {"q": "ab"}}, "the group q is not a list"),
        "library": ({"standard_library": 7}, "standard_library is not a path"),
        "offset": ({"workspace_root_offset": 7}, "workspace_root_offset, 7, is not a"),
        "offset-name": ({"workspace_root_offset": "\0"}, "leads to no folder"),
        "offset-half": ({"workspace_root_offset": "\ud800"}, "leads to no folder"),
        "offset-gone": ({"workspace_root_offset": "../gone"}, "'../gone', leads to no"),
        "group-half": ({"workspace_groups": {"\ud800": []}}, "the name of a group"),
        "include": ({"include_paths": "quic"}, "include_paths is not a list"),
        "layer-id": ({"workspace_layers": [{"id": ["l"]}]}, "is not a name"),
        "layer-id-half": ({"workspace_layers": [{"id": "\ud800"}]}, "is not a name"),
        "layer-paths": (
            {"workspace_layers": [{"id": "l", "include_paths": "quic"}]},
            "include_paths of the layer l is not a list",
        ),
        "layer-depends": (
            {"workspace_layers": [{"id": "l", "depends_on": 7}]},
            "depends_on of the layer l is not a list",
        ),
        "json": ("{not json", "it is not a readable JSON object"),
        "no-object": ("[3]", "it is not a readable JSON object"),
    }

    @pytest.mark.parametrize("fault", FAULTS)
    @pytest.mark.parametrize("way", ["start", "below", "protocol", "named", "hint"])
    def test_a_faulty_marker_that_gives_the_root_keeps_it_without_its_layers(
        self, tmp_workspace, monkeypatch, caplog, fault, way
    ):
        """Passing over it would make another folder the root, here a sound one."""
        _exclude(tmp_workspace, "never", workspace_layers=[{"id": "outer"}])
        root = tmp_workspace / "project"
        folder = root / "protocol-testing" / "apt" if way == "protocol" else root
        fields, said = self.FAULTS[fault]
        _exclude(folder, **(fields if isinstance(fields, dict) else {}))
        marker = folder / ".ivyworkspace"
        if isinstance(fields, str):
            marker.write_text(fields)
        start = root / "below" if way == "below" else folder
        start.mkdir(exist_ok=True)
        if way == "hint":
            start = tmp_workspace
            monkeypatch.setenv("IVY_LSP_WORKSPACE_HINT", "project")
            reset_config()
        named = str(root) if way == "named" else None

        found = [
            detect_ivy_workspace(start_dir=str(start), explicit_workspace=named)
            for _ in range(2)
        ]
        workspace_exclude_paths(str(found[0].workspace_root))

        for config in found:
            assert config.workspace_root == str(root)
            assert said in config.marker_fault
            assert config.workspace_layers == config.include_paths == []
            assert config.workspace_groups == {}
            assert config.standard_library is None
        assert found[0].detected_by == {"named": "explicit", "hint": "hint"}.get(
            way, "fallback"
        )
        [told] = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        assert told.startswith(f"The marker {marker} is faulty: ") and said in told
        assert f"{root} stays the workspace root" in told

    @pytest.mark.parametrize("holder", ["root-file", "protocols"])
    @pytest.mark.parametrize(
        "written",
        ["", "{bad", "[3]", '{"version": "3", "workspace_root_offset": "../.."}'],
        ids=["empty", "json", "no-object", "version"],
    )
    def test_a_start_at_a_protocols_faulty_marker_keeps_the_checkout(
        self, tmp_workspace, caplog, written, holder
    ):
        """What the folder with protocol-testing/ says of itself still holds."""
        pt = tmp_workspace / "protocol-testing"
        _mark_protocol(pt, "apt")
        (tmp_workspace / "panther_ivy.py").write_text("")
        if holder == "root-file":
            layers = [
                {"id": name, "include_paths": [f"protocol-testing/{name}"]}
                for name in ("quic", "apt")
            ]
            _exclude(tmp_workspace, "old", workspace_layers=layers)
        (pt / "quic" / "below").mkdir(parents=True)
        marker = pt / "quic" / ".ivyworkspace"
        marker.write_text(written)

        config = detect_ivy_workspace(start_dir=str(pt / "quic" / "below"))

        assert config.workspace_root == str(tmp_workspace)
        found = {layer.id for layer in config.workspace_layers}
        assert found == ({"quic", "apt"} if holder == "root-file" else {"apt"})
        assert config.exclude_paths == (["old"] if holder == "root-file" else [])
        assert config.marker_fault is None
        [told] = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        assert told.startswith(f"The marker {marker} is faulty: ")

    def test_an_exclusion_that_is_faulty_later_is_named_then(
        self, tmp_workspace, caplog
    ):
        """In a server that runs on, after another fault of the file was repaired."""
        _exclude(tmp_workspace, "old", workspace_layers=[{"priority": 1}])
        assert detect_ivy_workspace(str(tmp_workspace)).exclude_paths == ["old"]
        caplog.clear()
        marker = {"version": 3, "exclude_paths": "old"}
        (tmp_workspace / ".ivyworkspace").write_text(json.dumps(marker))
        assert workspace_exclude_paths(str(tmp_workspace)) == ()
        [told] = caplog.messages
        assert "excludes no folder: exclude_paths is not a list of names" in told

    def test_a_faulty_root_marker_still_excludes_its_folders(
        self, tmp_workspace, caplog
    ):
        """When the fault is not in them; the one warning says it otherwise."""
        faulty_layer = {"workspace_layers": [{"priority": 1}]}
        _exclude(
            tmp_workspace / "tools", "old", workspace_root_offset="..", **faulty_layer
        )
        config = detect_ivy_workspace(start_dir=str(tmp_workspace / "tools"))
        assert config.workspace_root == str(tmp_workspace)
        assert config.exclude_paths == ["old"]
        assert "excludes no folder either" not in caplog.text

        for fault in ({"version": "3"}, {"workspace_root_offset": "../gone"}):
            caplog.clear()
            _exclude(tmp_workspace, "old", **fault)
            config = detect_ivy_workspace(start_dir=str(tmp_workspace))
            assert config.exclude_paths == []
            assert "excludes no folder either" in caplog.text

    def test_markers_above_the_root_count_when_they_give_it(self, checkout, tmp_path):
        """One that gives another root, or none, says nothing about this one."""
        above = checkout.parent / ".ivyworkspace"
        for offset, extra in ((checkout.name, {"up"}), (None, set()), (7, set())):
            marker = {"version": 3, "exclude_paths": ["up"]}
            if offset is not None:
                marker["workspace_root_offset"] = offset
            above.write_text(json.dumps(marker))
            found = set(workspace_exclude_paths(str(checkout)))
            assert found - set(self.ALL) == extra
        above.unlink()

    def test_one_letter_case_warning_for_a_linked_protocol(self, checkout, caplog):
        """Its marker names a folder from where the link leads."""
        elsewhere = checkout / "elsewhere"
        (elsewhere / "old").mkdir(parents=True)
        _exclude(elsewhere, "Old")
        link = checkout / "protocol-testing" / "udp"
        link.symlink_to(elsewhere)
        assert "protocol-testing/udp/Old" in workspace_exclude_paths(str(checkout))
        [told] = [r.getMessage() for r in caplog.records if "letter case" in r.message]
        assert f"the folder {link / 'old'}," in told

    def test_a_protocols_folder_that_cannot_be_entered_is_named(
        self, checkout, caplog, monkeypatch
    ):
        marker = checkout / "protocol-testing" / "apt" / ".ivyworkspace"
        stat = os.stat

        def closed(path, *args, **kwargs):
            if str(path) == str(marker):
                raise PermissionError(13, "Permission denied", str(path))
            return stat(path, *args, **kwargs)

        def refused(path, *args, **kwargs):
            if str(path) == str(marker):
                raise PermissionError(13, "Permission denied", str(path))
            return open(path, *args, **kwargs)

        monkeypatch.setattr(detection.os, "stat", closed)
        monkeypatch.setattr(detection, "open", refused, raising=False)
        found = workspace_exclude_paths(str(checkout))
        assert found == ("doc", "vendor", "protocol-testing/quic/old")
        assert f"{marker} excludes no folder" in caplog.text

    def test_a_closed_protocols_folder_leaves_the_roots(
        self, checkout, caplog, monkeypatch
    ):
        listdir = os.listdir

        def closed(path="."):
            if str(path).endswith("protocol-testing"):
                raise PermissionError(13, "Permission denied", str(path))
            return listdir(path)

        monkeypatch.setattr(detection.os, "listdir", closed)
        assert workspace_exclude_paths(str(checkout)) == ("doc", "vendor")
        assert "Could not look for protocol markers in" in caplog.text

    def test_a_marker_in_a_skipped_folder_is_no_protocols(self, checkout):
        _exclude(checkout / "protocol-testing" / "build", "never")
        assert "never" not in workspace_exclude_paths(str(checkout))


class TestTheMarkersPassedOver:
    """An index build asks for them, as the layers they name are missing."""

    @pytest.fixture
    def checkout(self, tmp_workspace):
        """A checkout where PANTHER has it; ``minip`` alone has a sound marker."""
        checkout = tmp_workspace.joinpath(*_PANTHER_IVY)
        _mark_protocol(checkout / "protocol-testing", "minip")
        (checkout / "panther_ivy.py").write_text("")
        return checkout

    @pytest.mark.parametrize(
        "place, version, starts_above",
        [
            ("", "3", True),  # from inside, the root's faulty marker is the one in use
            ("", 2, True),
            ("", 2, False),
            ("protocol-testing/apt", "3", True),
            ("protocol-testing/apt", "3", False),
            ("protocol-testing/apt", 2, True),
            ("protocol-testing/apt", 2, False),
        ],
    )
    def test_one_in_a_checkout_is_named_wherever_detection_starts(
        self, tmp_workspace, checkout, place, version, starts_above
    ):
        """The layers are those that the merge took from the other protocols."""
        _exclude(checkout / place, version=version)
        start = tmp_workspace if starts_above else checkout / "protocol-testing"

        config = detect_ivy_workspace(str(start))

        assert config.workspace_root == str(checkout)
        assert [layer.id for layer in config.workspace_layers] == ["minip"]
        marker = str(checkout / place / ".ivyworkspace")
        assert list(config.markers_passed_over) == [marker]

    @pytest.mark.parametrize("start", ["", "protocol-testing/apt"])
    def test_none_counts_beside_a_marker_at_the_root(self, checkout, start):
        """That one alone says which layers there are."""
        _exclude(checkout, workspace_layers=[{"id": "all"}])
        _exclude(checkout / "protocol-testing/apt", version="3")
        config = detect_ivy_workspace(str(checkout / start))
        assert [layer.id for layer in config.workspace_layers] == ["all"]
        assert config.markers_passed_over == {}

    def test_a_workspace_that_is_itself_a_folder_of_protocol_testing(
        self, tmp_workspace
    ):
        """Its marker is not one of a protocol then, and gives its own folder."""
        root = tmp_workspace / "protocol-testing/project"
        _exclude(root, version=2, workspace_root_offset=None)
        (root / "protocol-testing/a").mkdir(parents=True)
        config = detect_ivy_workspace(str(root))
        assert config.workspace_root == str(root)
        assert list(config.markers_passed_over) == [str(root / ".ivyworkspace")]


class TestAServerStartsOnAFaultyRootMarker:
    """The real processes: a mistake in the file takes the layers and nothing else."""

    @pytest.fixture(
        params=["layer", "groups", "library", "offset-half", "layer-id-half"]
    )
    def workspace(self, tmp_path, request):
        fields, _ = TestTheWorkspacesExcludedFolders.FAULTS[request.param]
        root = tmp_path / "ws"
        _exclude(root, **fields)
        (root / "panther_ivy.py").write_text("")
        quic = root / "protocol-testing" / "quic"
        quic.mkdir(parents=True)
        (quic / "a.ivy").write_text("#lang ivy1.7\ntype marked_t\n")
        return root

    def test_the_mcp_server(self, workspace, tmp_path):
        run = run_mcp_child(
            workspace,
            tmp_path / "run",
            calls=[("ivy_workspace", {"action": "list"})],
            settle_s=0,
        )
        assert "#### quic\n**files**: 1" in run.replies[0]
        told = f" WARNING: The marker {workspace / '.ivyworkspace'} is faulty: "
        assert run.log.count(told) == 1

    def test_the_language_server(self, workspace, tmp_path):
        """It finds the symbols of the workspace's files."""
        log, out = tmp_path / "log", tmp_path / "out"
        env = {
            name: value
            for name, value in os.environ.items()
            if not name.startswith(("IVY", "CLAUDE", "COV_CORE_", "COVERAGE_"))
        }
        env.update(
            PYTHONPATH=ivy_lsp_root(),
            IVY_LSP_LOG_FILE=str(log),
            IVY_LSP_RUNTIME_DIR=str(tmp_path / "rt"),
            IVY_OBSERVABILITY_DIR=str(tmp_path / "obs"),
        )
        uri = workspace.as_uri()
        folders = [{"uri": uri, "name": "ws"}]
        start = {"processId": None, "rootUri": uri, "capabilities": {}}
        messages = [
            {"id": 0, "method": "initialize"}
            | {"params": {**start, "workspaceFolders": folders}},
            {"method": "initialized", "params": {}},
        ]
        with open(out, "wb") as stdout, open(tmp_path / "err", "wb") as stderr:
            server = subprocess.Popen(
                [sys.executable, "-m", "ivy_lsp", "--lsp-only"],
                cwd=tmp_path,
                env=env,
                stdin=subprocess.PIPE,
                stdout=stdout,
                stderr=stderr,
            )
        try:
            deadline = time.monotonic() + 60
            found: list = []
            while "marked_t" not in [symbol["name"] for symbol in found]:
                assert time.monotonic() < deadline, read_or_unreadable(log)
                query = {"method": "workspace/symbol", "params": {"query": "marked_t"}}
                messages.append({"id": len(messages), **query})
                for message in messages[-3:] if len(messages) == 3 else messages[-1:]:
                    server.stdin.write(framed({"jsonrpc": "2.0", **message}))
                server.stdin.flush()
                time.sleep(0.3)
                answers = replies_of({"stdout": out})
                found = (answers[max(answers)].get("result") if answers else None) or []
                found = found if isinstance(found, list) else []
        finally:
            server.kill()
            server.wait()
            server.stdin.close()
        told = f" WARNING: The marker {workspace / '.ivyworkspace'} is faulty: "
        assert log.read_text().count(told) == 1


class TestWorkspaceConfig:
    def test_defaults(self):
        config = WorkspaceConfig(workspace_root="/tmp/test")
        assert config.include_paths == []
        assert config.exclude_paths == []
        assert config.detected_by == "fallback"
        assert config.project_type is None


class TestV2Rejection:
    def test_v2_marker_is_ignored(self, tmp_workspace):
        """v2 .ivyworkspace should be gracefully ignored."""
        marker = {"version": 2, "include_paths": ["protocol-testing"]}
        marker_path = tmp_workspace / ".ivyworkspace"
        marker_path.write_text(json.dumps(marker))
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert config.detected_by == "fallback"

    def test_v1_marker_is_ignored(self, tmp_workspace):
        """v1 .ivyworkspace should be gracefully ignored."""
        marker = {"version": 1}
        marker_path = tmp_workspace / ".ivyworkspace"
        marker_path.write_text(json.dumps(marker))
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert config.detected_by == "fallback"


class TestV3LayerParsing:
    def test_v3_layers_parsed(self, tmp_workspace):
        """v3 .ivyworkspace should parse workspace_layers correctly."""
        marker = {
            "version": 3,
            "workspace_layers": [
                {"id": "standard", "include_paths": ["quic", "minip"], "priority": 1},
                {"id": "apt", "include_paths": ["apt"], "priority": 2},
            ],
            "exclude_paths": ["test"],
        }
        marker_path = tmp_workspace / ".ivyworkspace"
        marker_path.write_text(json.dumps(marker))
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert config.detected_by == "marker"
        assert len(config.workspace_layers) == 2
        assert config.workspace_layers[0].id == "standard"
        assert config.workspace_layers[0].include_paths == ["quic", "minip"]
        assert config.workspace_layers[1].id == "apt"
        assert config.workspace_layers[1].priority == 2
        # Flattened include_paths from all layers
        assert "quic" in config.include_paths
        assert "minip" in config.include_paths
        assert "apt" in config.include_paths

    def test_v3_empty_layers(self, tmp_workspace):
        """v3 with empty workspace_layers should still work."""
        marker = {"version": 3, "workspace_layers": []}
        marker_path = tmp_workspace / ".ivyworkspace"
        marker_path.write_text(json.dumps(marker))
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert config.detected_by == "marker"
        assert config.workspace_layers == []


class TestPantherHeuristicV3:
    pass


# ---------------------------------------------------------------------------
# Task 2: workspace_groups, protocol_id, workspace_root_offset
# ---------------------------------------------------------------------------


class TestWorkspaceConfigNewFields:
    def test_workspace_config_has_workspace_groups(self):
        """WorkspaceConfig must have workspace_groups defaulting to empty dict."""
        config = WorkspaceConfig(workspace_root="/tmp/test")
        assert hasattr(config, "workspace_groups")
        assert config.workspace_groups == {}

    def test_workspace_config_has_protocol_id(self):
        """WorkspaceConfig must have protocol_id defaulting to None."""
        config = WorkspaceConfig(workspace_root="/tmp/test")
        assert hasattr(config, "protocol_id")
        assert config.protocol_id is None

    def test_workspace_config_has_workspace_root_offset(self):
        """WorkspaceConfig must have workspace_root_offset defaulting to None."""
        config = WorkspaceConfig(workspace_root="/tmp/test")
        assert hasattr(config, "workspace_root_offset")
        assert config.workspace_root_offset is None


class TestApplyMarkerNewFields:
    def test_apply_marker_parses_workspace_groups(self, tmp_workspace):
        """A marker's workspace_groups must reach the config."""
        marker_data = {
            "version": 3,
            "workspace_layers": [{"id": "default", "include_paths": ["src"]}],
            "workspace_groups": {
                "quic": ["protocol-testing/quic"],
                "minip": ["protocol-testing/minip"],
            },
        }
        marker_path = tmp_workspace / ".ivyworkspace"
        marker_path.write_text(json.dumps(marker_data))

        config = detect_ivy_workspace(start_dir=str(tmp_workspace))

        assert config.detected_by == "marker"
        assert config.workspace_groups == {
            "quic": ["protocol-testing/quic"],
            "minip": ["protocol-testing/minip"],
        }

    def test_apply_marker_parses_protocol_id(self, tmp_workspace):
        """A marker's protocol_id must reach the config."""
        marker_data = {
            "version": 3,
            "workspace_layers": [{"id": "default", "include_paths": ["src"]}],
            "protocol_id": "quic",
            "workspace_root_offset": "../..",
        }
        marker_path = tmp_workspace / ".ivyworkspace"
        marker_path.write_text(json.dumps(marker_data))

        config = detect_ivy_workspace(start_dir=str(tmp_workspace))

        assert config.detected_by == "marker"
        assert config.protocol_id == "quic"

    def test_workspace_root_offset_resolves_correctly(self, tmp_workspace):
        """workspace_root_offset must shift workspace_root relative to marker dir."""
        # Simulate: marker lives at tmp/protocol-testing/quic/.ivyworkspace
        # offset "../.." should resolve to tmp/ (the panther_ivy root)
        protocol_dir = tmp_workspace / "protocol-testing" / "quic"
        protocol_dir.mkdir(parents=True)
        offset = "../.."
        expected_root = os.path.normpath(str(protocol_dir) + "/" + offset)

        marker_data = {
            "version": 3,
            "workspace_layers": [{"id": "quic", "include_paths": ["."]}],
            "protocol_id": "quic",
            "workspace_root_offset": offset,
        }
        marker_path = protocol_dir / ".ivyworkspace"
        marker_path.write_text(json.dumps(marker_data))

        config = detect_ivy_workspace(start_dir=str(protocol_dir))

        assert config.detected_by == "marker"
        assert config.workspace_root == expected_root
        assert config.workspace_root_offset == offset

    def test_apply_marker_optional_fields(self, tmp_workspace):
        """Markers without the optional fields parse with their defaults."""
        marker_data = {
            "version": 3,
            "workspace_layers": [
                {"id": "standard", "include_paths": ["protocol-testing/quic"]}
            ],
            "exclude_paths": ["test"],
        }
        marker_path = tmp_workspace / ".ivyworkspace"
        marker_path.write_text(json.dumps(marker_data))

        config = detect_ivy_workspace(start_dir=str(tmp_workspace))

        assert config.detected_by == "marker"
        assert config.workspace_groups == {}
        assert config.protocol_id is None
        assert config.workspace_root_offset is None
        # Existing fields unaffected
        assert config.workspace_root == str(tmp_workspace)
        assert "protocol-testing/quic" in config.include_paths
        assert config.exclude_paths == ["test"]


# ---------------------------------------------------------------------------
# Which protocol folders of a PANTHER checkout count
# ---------------------------------------------------------------------------


class TestDiscoverProtocols:
    def test_discover_protocols_from_markers(self, tmp_workspace, caplog):
        """Only a folder with an .ivyworkspace marker counts as a protocol."""
        pt = tmp_workspace.joinpath(*_PANTHER_IVY, "protocol-testing")
        _mark_protocol(pt, "quic")
        _mark_protocol(pt, "apt")
        (pt / "no_marker").mkdir()
        (pt / "README.md").write_text("not a protocol dir")

        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert {layer.id for layer in config.workspace_layers} == {"quic", "apt"}
        # It is no protocol, so nothing warns that its marker is missing.
        assert "no_marker" not in caplog.text

    def test_discover_protocols_sorted(self, tmp_workspace):
        """The protocols are merged in alphabetical order."""
        pt = tmp_workspace.joinpath(*_PANTHER_IVY, "protocol-testing")
        for name in ["zzz", "aaa", "mmm"]:
            _mark_protocol(pt, name)

        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        ids = [layer.id for layer in config.workspace_layers]
        assert ids == ["aaa", "mmm", "zzz"]


# ---------------------------------------------------------------------------
# Task 4: marker-merge for _build_panther_workspace
# ---------------------------------------------------------------------------


class TestPantherHeuristicMarkerMerge:
    def _make_panther_workspace(self, tmp_workspace):
        """Helper: create a PANTHER workspace with quic and minip markers."""
        panther_ivy = tmp_workspace.joinpath(*_PANTHER_IVY)
        pt = panther_ivy / "protocol-testing"
        quic_dir = pt / "quic"
        (quic_dir / "quic_stack").mkdir(parents=True)
        (quic_dir / "quic_utils").mkdir(parents=True)
        (quic_dir / "quic_tests").mkdir(parents=True)
        (quic_dir / "quic_stack" / "quic_connection.ivy").write_text("# quic conn")
        (quic_dir / "quic_utils" / "byte_stream.ivy").write_text("# quic byte_stream")
        quic_marker = {
            "version": 3,
            "standard_library": "ivy/include/1.7",
            "protocol_id": "quic",
            "workspace_root_offset": "../..",
            "workspace_layers": [
                {
                    "id": "quic",
                    "include_paths": [
                        "protocol-testing/quic/quic_stack",
                        "protocol-testing/quic/quic_utils",
                    ],
                    "priority": 1,
                },
                {
                    "id": "quic_tests",
                    "include_paths": ["protocol-testing/quic/quic_tests"],
                    "priority": 2,
                    "depends_on": ["quic"],
                },
            ],
            "exclude_paths": ["doc", "test", "submodules"],
        }
        (quic_dir / ".ivyworkspace").write_text(json.dumps(quic_marker))

        minip_dir = pt / "minip"
        minip_dir.mkdir(parents=True)
        (minip_dir / "ping_types.ivy").write_text("# minip types")
        minip_marker = {
            "version": 3,
            "standard_library": "ivy/include/1.7",
            "protocol_id": "minip",
            "workspace_root_offset": "../..",
            "workspace_layers": [
                {
                    "id": "minip",
                    "include_paths": ["protocol-testing/minip"],
                    "priority": 3,
                },
            ],
            "exclude_paths": ["doc", "test", "submodules"],
        }
        (minip_dir / ".ivyworkspace").write_text(json.dumps(minip_marker))
        return panther_ivy, pt

    def test_merges_layers_from_all_markers(self, tmp_workspace):
        """Heuristic merges layers from per-protocol markers, not coarse dirs."""
        panther_ivy, _pt = self._make_panther_workspace(tmp_workspace)
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert config.detected_by == "heuristic+marker"
        assert config.project_type == "panther"
        layer_ids = {layer.id for layer in config.workspace_layers}
        assert layer_ids == {"quic", "quic_tests", "minip"}
        quic_layer = next(
            layer for layer in config.workspace_layers if layer.id == "quic"
        )
        assert "protocol-testing/quic/quic_stack" in quic_layer.include_paths
        assert "protocol-testing/quic/quic_utils" in quic_layer.include_paths
        assert "protocol-testing/quic" not in quic_layer.include_paths
        quic_tests = next(
            layer for layer in config.workspace_layers if layer.id == "quic_tests"
        )
        assert quic_tests.depends_on == ["quic"]

    def test_standard_library_from_first_marker(self, tmp_workspace):
        _panther_ivy, _pt = self._make_panther_workspace(tmp_workspace)
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert config.detected_by == "heuristic+marker"
        assert config.standard_library == "ivy/include/1.7"

    def test_exclude_paths_union(self, tmp_workspace):
        _panther_ivy, _pt = self._make_panther_workspace(tmp_workspace)
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert config.detected_by == "heuristic+marker"
        assert "doc" in config.exclude_paths
        assert "test" in config.exclude_paths
        assert "submodules" in config.exclude_paths

    def test_include_paths_from_layers(self, tmp_workspace):
        _panther_ivy, _pt = self._make_panther_workspace(tmp_workspace)
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert config.detected_by == "heuristic+marker"
        assert "protocol-testing/quic/quic_stack" in config.include_paths
        assert "protocol-testing/quic/quic_utils" in config.include_paths
        assert "protocol-testing/quic/quic_tests" in config.include_paths
        assert "protocol-testing/minip" in config.include_paths

    def test_skips_non_v3_marker(self, tmp_workspace):
        panther_ivy, pt = self._make_panther_workspace(tmp_workspace)
        bgp_dir = pt / "bgp"
        bgp_dir.mkdir(parents=True)
        (bgp_dir / ".ivyworkspace").write_text('{"version": 1}')
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert config.detected_by == "heuristic+marker"
        layer_ids = {layer.id for layer in config.workspace_layers}
        assert "bgp" not in layer_ids

    def test_skips_conflicting_workspace_root(self, tmp_workspace):
        panther_ivy, pt = self._make_panther_workspace(tmp_workspace)
        bad_dir = pt / "bad"
        bad_dir.mkdir(parents=True)
        bad_marker = {
            "version": 3,
            "workspace_root_offset": "../../..",
            "workspace_layers": [{"id": "bad", "include_paths": ["something"]}],
        }
        (bad_dir / ".ivyworkspace").write_text(json.dumps(bad_marker))
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert config.detected_by == "heuristic+marker"
        layer_ids = {layer.id for layer in config.workspace_layers}
        assert "bad" not in layer_ids

    def test_layer_id_collision_raises(self, tmp_workspace):
        panther_ivy, pt = self._make_panther_workspace(tmp_workspace)
        dup_dir = pt / "dup"
        dup_dir.mkdir(parents=True)
        dup_marker = {
            "version": 3,
            "workspace_root_offset": "../..",
            "workspace_layers": [
                {"id": "quic", "include_paths": ["protocol-testing/dup"]}
            ],
        }
        (dup_dir / ".ivyworkspace").write_text(json.dumps(dup_marker))
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert config.detected_by == "heuristic+marker"
        layer_ids = [layer.id for layer in config.workspace_layers]
        assert layer_ids.count("quic") == 1

    @staticmethod
    def _add_a_protocol_before_quic(pt, quic_layer):
        """Add the protocol ``apt``, read before quic, which declares *quic_layer*."""
        marker = {
            "version": 3,
            "workspace_root_offset": "../..",
            "workspace_layers": [
                {"id": "apt", "include_paths": ["protocol-testing/apt"]},
                quic_layer,
            ],
        }
        (pt / "apt").mkdir()
        (pt / "apt" / ".ivyworkspace").write_text(json.dumps(marker))

    def test_a_layer_two_protocols_declare_in_the_same_words_is_merged_once(
        self, tmp_workspace, caplog
    ):
        _panther_ivy, pt = self._make_panther_workspace(tmp_workspace)
        quic_marker = json.loads((pt / "quic" / ".ivyworkspace").read_text())
        self._add_a_protocol_before_quic(pt, quic_marker["workspace_layers"][0])
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        ids = [layer.id for layer in config.workspace_layers]
        assert ids == ["apt", "quic", "minip", "quic_tests"]
        assert config.include_paths == [
            "protocol-testing/apt",
            "protocol-testing/quic/quic_stack",
            "protocol-testing/quic/quic_utils",
            "protocol-testing/minip",
            "protocol-testing/quic/quic_tests",
        ]
        assert not [r for r in caplog.records if r.levelname == "WARNING"]

    @pytest.mark.parametrize(
        "field,value",
        [
            ("include_paths", ["protocol-testing/quic"]),
            ("priority", 2),
            ("depends_on", ["apt"]),
        ],
    )
    def test_a_layer_name_with_other_content_skips_the_later_protocol(
        self, tmp_workspace, field, value
    ):
        """All of the later protocol is skipped, its other layers too."""
        _panther_ivy, pt = self._make_panther_workspace(tmp_workspace)
        quic_marker = json.loads((pt / "quic" / ".ivyworkspace").read_text())
        other = {**quic_marker["workspace_layers"][0], field: value}
        self._add_a_protocol_before_quic(pt, other)
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        ids = [layer.id for layer in config.workspace_layers]
        assert ids == ["apt", "quic", "minip"]
        assert "protocol-testing/quic/quic_tests" not in config.include_paths

    def test_empty_v3_marker_harmless(self, tmp_workspace):
        panther_ivy, pt = self._make_panther_workspace(tmp_workspace)
        empty_dir = pt / "empty"
        empty_dir.mkdir(parents=True)
        (empty_dir / ".ivyworkspace").write_text(
            json.dumps({"version": 3, "workspace_root_offset": "../.."})
        )
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert config.detected_by == "heuristic+marker"
        layer_ids = {layer.id for layer in config.workspace_layers}
        assert layer_ids == {"quic", "quic_tests", "minip"}
        assert "empty" not in config.workspace_groups

    def test_a_protocol_that_declares_no_group_is_one(self, tmp_workspace):
        """The first group that holds a test file's layer is that file's workspace.

        So apt, which lists quic's layer beside its own, comes after quic.
        """
        _panther_ivy, pt = self._make_panther_workspace(tmp_workspace)
        quic_marker = json.loads((pt / "quic" / ".ivyworkspace").read_text())
        self._add_a_protocol_before_quic(pt, quic_marker["workspace_layers"][0])
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert list(config.workspace_groups.items()) == [
            ("minip", ["minip"]),
            ("quic", ["quic", "quic_tests"]),
            ("apt", ["apt", "quic"]),
        ]

    def test_a_folder_whose_name_only_begins_alike_is_another_one(self, tmp_workspace):
        _panther_ivy, pt = self._make_panther_workspace(tmp_workspace)
        layers = [
            {"id": "qui", "include_paths": ["protocol-testing/qui"]},
            json.loads((pt / "quic" / ".ivyworkspace").read_text())["workspace_layers"][
                0
            ],
        ]
        (pt / "qui").mkdir()
        (pt / "qui" / ".ivyworkspace").write_text(
            json.dumps(
                {
                    "version": 3,
                    "workspace_root_offset": "../..",
                    "workspace_layers": layers,
                }
            )
        )
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert list(config.workspace_groups) == ["minip", "quic", "qui"]

    def test_a_second_name_of_a_protocols_folder_is_no_group(self, tmp_workspace):
        _panther_ivy, pt = self._make_panther_workspace(tmp_workspace)
        expected = detect_ivy_workspace(start_dir=str(tmp_workspace))
        (pt / "a_first").symlink_to(pt / "quic")
        (pt / "zz").symlink_to(pt / "minip")

        config = detect_ivy_workspace(start_dir=str(tmp_workspace))

        assert list(config.workspace_groups) == ["minip", "quic"]
        assert config == expected

    def test_a_declared_group_keeps_its_name_and_comes_first(self, tmp_workspace):
        _panther_ivy, pt = self._make_panther_workspace(tmp_workspace)
        marker_path = pt / "quic" / ".ivyworkspace"
        marker = json.loads(marker_path.read_text())
        declared = {"tests": ["quic_tests"], "minip": ["minip", "quic"]}
        marker_path.write_text(json.dumps({**marker, "workspace_groups": declared}))
        config = detect_ivy_workspace(start_dir=str(tmp_workspace))
        assert list(config.workspace_groups.items()) == list(declared.items())


# ---------------------------------------------------------------------------
# Task 3: symlink canonicalization via os.path.realpath
# ---------------------------------------------------------------------------


class TestSymlinkCanonicalization:
    def test_detect_ivy_workspace_resolves_symlinks(self, tmp_workspace):
        """Verify detect_ivy_workspace returns canonical path when given a symlink."""
        real_dir = tmp_workspace / "real_workspace"
        real_dir.mkdir()
        (real_dir / ".ivyworkspace").write_text(
            json.dumps(
                {
                    "version": 3,
                    "workspace_layers": [
                        {"id": "main", "include_paths": ["."], "priority": 1}
                    ],
                }
            )
        )
        link = tmp_workspace / "symlink_workspace"
        link.symlink_to(real_dir)

        config = detect_ivy_workspace(str(link))
        assert config.workspace_root == str(
            real_dir.resolve()
        ), f"Expected canonical path {real_dir.resolve()}, got {config.workspace_root}"


class TestAMarkersRootStaysInItsRepository:
    """Someone else may have written the marker, and a root says whose files count."""

    @pytest.fixture
    def checkout(self, tmp_workspace):
        checkout = tmp_workspace / "checkout"
        (checkout / ".git").mkdir(parents=True)
        return checkout

    @pytest.mark.parametrize("offset", ["..", "../../beside"])
    def test_a_root_outside_the_repository_is_a_fault(
        self, tmp_workspace, checkout, caplog, offset
    ):
        folder = checkout / "models"
        (tmp_workspace / "beside").mkdir()
        offset = offset if offset != ".." else "../.."
        _exclude(folder, workspace_root_offset=offset)

        config = detect_ivy_workspace(start_dir=str(folder))

        assert config.workspace_root == str(folder)
        assert "leads out of the repository of the marker" in caplog.text

    @pytest.mark.parametrize("offset", ["..", "."])
    def test_a_root_inside_it_is_used(self, checkout, offset):
        folder = checkout / "models"
        _exclude(folder, workspace_root_offset=offset)

        config = detect_ivy_workspace(start_dir=str(folder))

        root = checkout if offset == ".." else folder
        assert (config.workspace_root, config.marker_fault) == (str(root), None)

    @pytest.mark.parametrize("linked", [False, True])
    def test_a_protocol_that_is_a_repository_of_its_own_gives_the_folder_above(
        self, tmp_workspace, checkout, caplog, linked
    ):
        """Its models may stand elsewhere, with a link to them."""
        (checkout / "panther_ivy.py").write_text("")
        quic = checkout / "protocol-testing" / "quic"
        models = tmp_workspace / "models" / "quic" if linked else quic
        (models / ".git").mkdir(parents=True)
        layer = {"id": "quic", "include_paths": ["protocol-testing/quic"]}
        _exclude(models, workspace_root_offset="../..", workspace_layers=[layer])
        if linked:
            quic.parent.mkdir()
            quic.symlink_to(models)

        config = detect_ivy_workspace(start_dir=str(checkout))

        assert config.workspace_root == str(checkout)
        assert [layer.id for layer in config.workspace_layers] == ["quic"]
        assert "leads out" not in caplog.text

    def test_a_submodule_may_name_the_repository_that_holds_it(self, checkout):
        """Its ``.git`` is a file, which no repository can bring along."""
        module = checkout / "models"
        module.mkdir()
        (module / ".git").write_text("gitdir: ../.git/modules/models\n")
        _exclude(module, workspace_root_offset="..")

        config = detect_ivy_workspace(start_dir=str(module))

        assert (config.workspace_root, config.marker_fault) == (str(checkout), None)

    def test_so_may_a_submodule_of_a_worktree(self, checkout, tmp_workspace):
        tree = tmp_workspace / "tree"
        module = tree / "models"
        module.mkdir(parents=True)
        _link_worktree(tree, checkout)
        gitdir = checkout / ".git" / "worktrees" / "tree" / "modules" / "models"
        (module / ".git").write_text(f"gitdir: {gitdir}\n")
        _exclude(module, workspace_root_offset="..")

        config = detect_ivy_workspace(start_dir=str(module))

        assert (config.workspace_root, config.marker_fault) == (str(tree), None)

    @pytest.mark.parametrize(
        "kind", ["a worktree", "a worktree of a submodule", "--separate-git-dir"]
    )
    def test_nothing_above_another_checkout_is_its_own(
        self, checkout, tmp_workspace, caplog, kind
    ):
        """Its ``.git`` is a file too, and it may lie inside another repository."""
        folder = checkout / "held"
        folder.mkdir()
        if kind == "--separate-git-dir":
            (folder / ".git").write_text(f"gitdir: {tmp_workspace}/data/held\n")
        else:
            holder = checkout / ".git" / ("" if kind == "a worktree" else "modules/m")
            gitdir = holder / "worktrees" / "held"
            gitdir.mkdir(parents=True)
            (gitdir / "commondir").write_text("../..")
            (folder / ".git").write_text(f"gitdir: {gitdir}\n")
        _exclude(folder, workspace_root_offset="..")

        config = detect_ivy_workspace(start_dir=str(folder))

        assert config.workspace_root == str(folder)
        assert f"leads out of the repository of the marker, {folder}" in caplog.text

    def test_a_clone_named_protocol_testing_gives_no_folder_above_it(
        self, tmp_workspace, caplog
    ):
        """``git clone`` takes the name from the address, so its author chose it."""
        clone = tmp_workspace / "protocol-testing"
        (clone / ".git").mkdir(parents=True)
        _exclude(clone / "bgp", workspace_root_offset="../..")

        config = detect_ivy_workspace(start_dir=str(clone / "bgp"))

        assert config.workspace_root == str(clone / "bgp")
        assert "leads out of the repository of the marker" in caplog.text

    @pytest.mark.parametrize("folder", ["", "bgp"])
    def test_nor_does_one_that_the_user_opens_at_another_folder(
        self, tmp_workspace, folder
    ):
        clone = tmp_workspace / "protocol-testing"
        (clone / ".git").mkdir(parents=True)
        (tmp_workspace / "private.ivy").write_text("#lang ivy1.7\n")
        _exclude(clone / "bgp", workspace_root_offset="../..")

        config = detect_ivy_workspace(start_dir=str(clone / folder))

        assert Path(config.workspace_root).is_relative_to(clone)

    def test_protocols_that_the_user_linked_to_a_repository_keep_their_root(
        self, tmp_workspace, checkout
    ):
        models = tmp_workspace / "models"
        (models / ".git").mkdir(parents=True)
        layer = {"id": "bgp", "include_paths": ["protocol-testing/bgp"]}
        _exclude(
            models / "bgp", workspace_root_offset="../..", workspace_layers=[layer]
        )
        (checkout / "protocol-testing").symlink_to(models)
        (checkout / "panther_ivy.py").write_text("")

        config = detect_ivy_workspace(start_dir=str(checkout))

        assert config.workspace_root == str(checkout)
        assert [layer.id for layer in config.workspace_layers] == ["bgp"]


class TestAPantherThatTheRepositoryLeadsTo:
    """PANTHER's folder of its plugin is a root wherever it stands."""

    @pytest.mark.parametrize("tracked", [False, True])
    def test_one_behind_a_link_of_the_users_alone(self, tmp_workspace, tracked, caplog):
        panther, plugin = tmp_workspace / "panther", tmp_workspace / "elsewhere"
        _mark_protocol(plugin / "protocol-testing", "bgp")
        (plugin / "panther_ivy.py").write_text("")
        place = panther / Path(*_PANTHER_IVY)
        place.parent.mkdir(parents=True)
        place.symlink_to(plugin)
        subprocess.run(["git", "init", "-q", str(panther)], check=True)
        if tracked:
            subprocess.run(["git", "add", "-A"], cwd=panther, check=True)

        config = detect_ivy_workspace(start_dir=str(panther))

        assert config.workspace_root == str(panther if tracked else place)
        assert ("gives no workspace" in caplog.text) is tracked
