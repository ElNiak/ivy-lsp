"""Engine Landing 19, part 1: Ivy install detection and the per-process records.

Two copies of the Ivy toolchain are importable from a PANTHER workspace; the
source tree is canonical. Every process (the MCP server, the LSP, the index
pool's workers and the compile worker) records which Ivy it imported
(``find_spec("ivy.ivy_check").origin``, never importing it), Ivy's stdlib
directory and the canonical root, and logs a WARNING when the origin is not
under that root. Ticket 16 ruling 1 pins that no silent broad handler remains
in the files this landing touches.
"""

from __future__ import annotations

import importlib.util
import io
import json
import logging
import os
import sys
from types import SimpleNamespace

import pytest
from _silent_handlers import find_silent_broad_handlers

from ivy_lsp.core import environment as env
from ivy_lsp.core.workspace import detection
from ivy_lsp.core.workspace.detection import WorkspaceConfig
from ivy_lsp.infra.config import reset_config

pytestmark = pytest.mark.unit

_ENV_LOGGER = "ivy_lsp.core.environment"

# Environment variables that would steer the canonical root (ruling 2a), the
# config file's location, or workspace detection away from the tmp dirs here.
_STEERING_ENV = (
    "IVY_CANONICAL_ROOT",
    "IVY_LSP_WORKSPACE",
    "IVY_WORKSPACE_ROOT",
    "IVY_LSP_WORKSPACE_HINT",
)


@pytest.fixture(autouse=True)
def _isolated_install_state(monkeypatch, tmp_path):
    """No steering env or config file, and a fresh config.

    The process record itself is reset around every test by the autouse
    ``_reset_ivy_install_record`` fixture in ``tests/conftest.py``.
    """
    for name in _STEERING_ENV:
        monkeypatch.delenv(name, raising=False)
    # The config file is read from the working directory (``_config_root``).
    monkeypatch.chdir(tmp_path)
    reset_config()
    yield
    reset_config()


def _panther_shaped(path):
    """Make *path* a panther_ivy-shaped directory (both markers) and return it."""
    (path / "protocol-testing").mkdir(parents=True)
    (path / "panther_ivy.py").write_text("# marker\n")
    return path


def _fake_origin(root):
    """Create ``<root>/ivy/ivy_check.py`` and return its path as a string."""
    ivy_dir = root / "ivy"
    ivy_dir.mkdir(parents=True)
    origin = ivy_dir / "ivy_check.py"
    origin.write_text("# fake entry point\n")
    return str(origin)


def _pin_origin(monkeypatch, origin, stdlib="/fake/ivy/include/1.7"):
    """Make detection see *origin* and *stdlib* instead of this venv's Ivy."""
    monkeypatch.setattr(env, "ivy_entry_origin", lambda module: origin)
    monkeypatch.setattr(env, "ivy_stdlib_dir", lambda: stdlib)


def _child_env() -> dict:
    """Environment for a child interpreter: this ivy_lsp first, no coverage hooks."""
    import ivy_lsp

    child = {
        k: v
        for k, v in os.environ.items()
        # A plugin option inherited from a live session would steer the
        # child engine (Statusline Repair ticket 24).
        if not k.startswith(("COV_CORE_", "COVERAGE_", "CLAUDE_PLUGIN_OPTION_"))
    }
    package_root = os.path.dirname(os.path.dirname(os.path.abspath(ivy_lsp.__file__)))
    child["PYTHONPATH"] = os.pathsep.join(
        p for p in (package_root, child.get("PYTHONPATH")) if p
    )
    return child


def _mismatch_warnings(caplog):
    return [
        r
        for r in caplog.records
        if r.name == _ENV_LOGGER
        and r.levelno == logging.WARNING
        and "mismatch" in r.getMessage()
    ]


# ---------------------------------------------------------------------------
# ivy_entry_origin (ruling 1)
# ---------------------------------------------------------------------------


class TestIvyEntryOrigin:
    def test_returns_the_spec_origin(self, monkeypatch):
        asked = []

        def fake_find_spec(name):
            asked.append(name)
            return SimpleNamespace(origin="/src/ivy/ivy_check.py")

        monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)

        assert env.ivy_entry_origin("ivy_check") == "/src/ivy/ivy_check.py"
        assert asked == ["ivy.ivy_check"]

    @pytest.mark.parametrize("missing", ["ivy", "ivy.ivy_check"])
    def test_none_without_a_warning_when_ivy_is_absent(
        self, monkeypatch, caplog, missing
    ):
        def no_ivy(name):
            raise ModuleNotFoundError(f"No module named {missing!r}", name=missing)

        monkeypatch.setattr(importlib.util, "find_spec", no_ivy)

        with caplog.at_level(logging.DEBUG, logger=_ENV_LOGGER):
            assert env.ivy_entry_origin("ivy_check") is None

        assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []

    def test_none_with_a_warning_naming_a_missing_dependency(self, monkeypatch, caplog):
        # ivy exists, but its package imports a module that does not.
        def broken_dependency(name):
            raise ModuleNotFoundError("No module named 'ply'", name="ply")

        monkeypatch.setattr(importlib.util, "find_spec", broken_dependency)

        with caplog.at_level(logging.WARNING, logger=_ENV_LOGGER):
            assert env.ivy_entry_origin("ivy_check") is None

        warnings = [
            r.getMessage()
            for r in caplog.records
            if r.name == _ENV_LOGGER and r.levelno == logging.WARNING
        ]
        assert len(warnings) == 1
        assert "ply" in warnings[0] and "ivy.ivy_check" in warnings[0]

    def test_none_when_the_entry_module_is_absent(self, monkeypatch):
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)

        assert env.ivy_entry_origin("ivy_check") is None

    def test_locates_without_importing_the_entry_module(self, monkeypatch):
        if importlib.util.find_spec("ivy") is None:
            pytest.skip("ivy is not importable in this environment")
        # Importing ivy.ivy_check registers Ivy parameters; ruling 1 forbids it.
        monkeypatch.delitem(sys.modules, "ivy.ivy_check", raising=False)

        origin = env.ivy_entry_origin("ivy_check")

        assert origin is not None and origin.endswith("ivy_check.py")
        assert "ivy.ivy_check" not in sys.modules


class TestIvyEntryImportable:
    def test_true_when_the_module_is_found(self, monkeypatch):
        monkeypatch.setattr(env, "ivy_entry_origin", lambda module: "/src/ivy/x.py")

        assert env.ivy_entry_importable("ivy_check") is True

    def test_false_when_it_is_not(self, monkeypatch):
        monkeypatch.setattr(env, "ivy_entry_origin", lambda module: None)

        assert env.ivy_entry_importable("ivy_check") is False

    @pytest.mark.parametrize(
        "exc",
        [ImportError("cannot import name 'x'"), SyntaxError("bad"), ValueError("bad")],
        ids=["ImportError", "SyntaxError", "ValueError"],
    )
    def test_a_broken_ivy_package_reads_false_with_a_warning(
        self, monkeypatch, caplog, exc
    ):
        def broken(module):
            raise exc

        monkeypatch.setattr(env, "ivy_entry_origin", broken)

        with caplog.at_level(logging.WARNING, logger=_ENV_LOGGER):
            assert env.ivy_entry_importable("ivy_show") is False

        assert any(
            r.levelno == logging.WARNING
            and "ivy.ivy_show" in r.getMessage()
            and type(exc).__name__ in r.getMessage()
            for r in caplog.records
        ), [r.getMessage() for r in caplog.records]


# ---------------------------------------------------------------------------
# is_panther_workspace (ruling 3)
# ---------------------------------------------------------------------------


class TestIsPantherWorkspace:
    @pytest.mark.parametrize(
        "make_dir, make_file, expected",
        [(True, True, True), (True, False, False), (False, True, False)],
        ids=["both-markers", "protocol-testing-only", "panther_ivy.py-only"],
    )
    def test_true_only_with_both_markers(self, tmp_path, make_dir, make_file, expected):
        if make_dir:
            (tmp_path / "protocol-testing").mkdir()
        if make_file:
            (tmp_path / "panther_ivy.py").write_text("# marker\n")

        assert detection.is_panther_workspace(str(tmp_path)) is expected

    def test_protocol_testing_must_be_a_directory(self, tmp_path):
        (tmp_path / "protocol-testing").write_text("not a directory\n")
        (tmp_path / "panther_ivy.py").write_text("# marker\n")

        assert detection.is_panther_workspace(str(tmp_path)) is False


class TestPantherIvyDir:
    def test_a_panther_ivy_checkout_is_its_own(self, tmp_path):
        panther = _panther_shaped(tmp_path / "panther_ivy")

        assert detection.panther_ivy_dir(str(panther)) == str(panther)

    def test_a_panther_checkout_yields_its_nested_one(self, tmp_path):
        nested = _panther_shaped(
            tmp_path.joinpath(
                "panther", "plugins", "services", "testers", "panther_ivy"
            )
        )

        assert detection.panther_ivy_dir(str(tmp_path)) == str(nested)

    def test_the_nested_dir_must_have_both_markers(self, tmp_path):
        # protocol-testing/ alone satisfies _panther_heuristic's first branch,
        # but not the canonical-root rule.
        tmp_path.joinpath(
            "panther",
            "plugins",
            "services",
            "testers",
            "panther_ivy",
            "protocol-testing",
        ).mkdir(parents=True)

        assert detection.panther_ivy_dir(str(tmp_path)) is None

    def test_none_for_anything_else(self, tmp_path):
        assert detection.panther_ivy_dir(str(tmp_path)) is None


# ---------------------------------------------------------------------------
# canonical_ivy_root (ruling 2)
# ---------------------------------------------------------------------------


class TestCanonicalIvyRoot:
    def test_config_override_wins(self, tmp_path, monkeypatch):
        panther = _panther_shaped(tmp_path / "panther_ivy")
        monkeypatch.setenv("IVY_CANONICAL_ROOT", "/configured/root")
        reset_config()

        root = env.canonical_ivy_root(str(panther), "/elsewhere/ivy/ivy_check.py")

        assert root == "/configured/root"

    def test_a_home_relative_override_is_expanded(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        monkeypatch.setenv("IVY_CANONICAL_ROOT", "~/src/panther_ivy/ivy")
        reset_config()

        root = env.canonical_ivy_root(None, "/elsewhere/ivy/ivy_check.py")

        assert root == str(tmp_path / "home" / "src" / "panther_ivy" / "ivy")

    def test_a_relative_override_is_made_absolute(self, tmp_path, monkeypatch):
        # The autouse fixture made tmp_path the working directory.
        monkeypatch.setenv("IVY_CANONICAL_ROOT", "src/panther_ivy/ivy")
        reset_config()

        root = env.canonical_ivy_root(None, "/elsewhere/ivy/ivy_check.py")

        assert os.path.isabs(root)
        assert root == os.path.join(os.getcwd(), "src", "panther_ivy", "ivy")

    def test_panther_shaped_workspace_yields_its_ivy_package_directory(self, tmp_path):
        panther = _panther_shaped(tmp_path / "panther_ivy")

        root = env.canonical_ivy_root(str(panther), "/elsewhere/ivy/ivy_check.py")

        assert root == str(panther / "ivy")

    def test_a_panther_checkout_yields_its_nested_ivy_package_directory(self, tmp_path):
        # The PANTHER root itself (an explicit --workspace), not the plugin dir.
        nested = _panther_shaped(
            tmp_path.joinpath(
                "panther", "plugins", "services", "testers", "panther_ivy"
            )
        )

        root = env.canonical_ivy_root(str(tmp_path), "/elsewhere/ivy/ivy_check.py")

        assert root == str(nested / "ivy")

    def test_otherwise_the_ivy_package_directory_holding_the_origin(self, tmp_path):
        root = env.canonical_ivy_root(str(tmp_path), "/opt/copy/ivy/ivy_check.py")

        assert root == "/opt/copy/ivy"

    def test_no_workspace_root_falls_back_to_the_origin(self):
        assert env.canonical_ivy_root(None, "/opt/copy/ivy/ivy_check.py") == (
            "/opt/copy/ivy"
        )

    def test_none_when_nothing_is_known(self, tmp_path):
        assert env.canonical_ivy_root(str(tmp_path), None) is None


# ---------------------------------------------------------------------------
# detect_ivy_install (ruling 4) and the IvyInstall record
# ---------------------------------------------------------------------------


class TestDetectIvyInstall:
    def test_match_true_for_an_origin_under_the_root(
        self, tmp_path, monkeypatch, caplog
    ):
        root = tmp_path / "canonical"
        _pin_origin(monkeypatch, _fake_origin(root))

        with caplog.at_level(logging.WARNING, logger=_ENV_LOGGER):
            install = env.detect_ivy_install("mcp", canonical_root=str(root))

        assert install.match is True
        assert install.canonical_root == str(root)
        assert install.stdlib == "/fake/ivy/include/1.7"
        assert install.process == "mcp"
        assert _mismatch_warnings(caplog) == []

    def test_match_false_warns_naming_both_paths(self, tmp_path, monkeypatch, caplog):
        root = tmp_path / "canonical"
        root.mkdir()
        origin = _fake_origin(tmp_path / "frozen-wheel")
        _pin_origin(monkeypatch, origin)

        with caplog.at_level(logging.WARNING, logger=_ENV_LOGGER):
            install = env.detect_ivy_install("lsp", canonical_root=str(root))

        assert install.match is False
        warnings = _mismatch_warnings(caplog)
        assert len(warnings) == 1
        assert origin in warnings[0].getMessage()
        assert str(root) in warnings[0].getMessage()

    def test_match_none_when_origin_is_unknown(self, tmp_path, monkeypatch, caplog):
        _pin_origin(monkeypatch, None)

        with caplog.at_level(logging.WARNING, logger=_ENV_LOGGER):
            install = env.detect_ivy_install("mcp", canonical_root=str(tmp_path))

        assert install.origin is None
        assert install.match is None
        assert _mismatch_warnings(caplog) == []

    def test_match_none_when_the_root_is_unknown(self, monkeypatch):
        _pin_origin(monkeypatch, None)

        install = env.detect_ivy_install("mcp")

        assert install.canonical_root is None
        assert install.match is None

    def test_a_sibling_directory_sharing_the_prefix_is_not_under_the_root(
        self, tmp_path, monkeypatch
    ):
        root = tmp_path / "panther_ivy"
        root.mkdir()
        _pin_origin(monkeypatch, _fake_origin(tmp_path / "panther_ivy_old"))

        install = env.detect_ivy_install("mcp", canonical_root=str(root))

        assert install.match is False

    def test_symlinks_are_resolved_before_comparing(self, tmp_path, monkeypatch):
        root = tmp_path / "canonical"
        _fake_origin(root)
        link = tmp_path / "link-to-canonical"
        link.symlink_to(root, target_is_directory=True)
        _pin_origin(monkeypatch, str(link / "ivy" / "ivy_check.py"))

        install = env.detect_ivy_install("mcp", canonical_root=str(root))

        assert install.match is True

    def test_computes_the_root_from_the_workspace_when_none_is_given(
        self, tmp_path, monkeypatch
    ):
        panther = _panther_shaped(tmp_path / "panther_ivy")
        _pin_origin(monkeypatch, _fake_origin(tmp_path / "frozen-wheel"))

        install = env.detect_ivy_install("mcp", workspace_root=str(panther))

        assert install.canonical_root == str(panther / "ivy")
        assert install.match is False

    def test_a_copy_installed_under_the_panther_ivy_dir_is_a_mismatch(
        self, tmp_path, monkeypatch, caplog
    ):
        # A non-editable install inside a nested environment of the checkout,
        # as a submodule's own virtual environment holds one.
        panther = _panther_shaped(tmp_path / "panther_ivy")
        _fake_origin(panther)
        site_packages = panther.joinpath(
            "submodules", "tool", ".venv", "lib", "python3.11", "site-packages"
        )
        copy = _fake_origin(site_packages)
        _pin_origin(monkeypatch, copy)

        with caplog.at_level(logging.WARNING, logger=_ENV_LOGGER):
            install = env.detect_ivy_install("lsp", workspace_root=str(panther))

        assert install.canonical_root == str(panther / "ivy")
        assert install.match is False
        warnings = _mismatch_warnings(caplog)
        assert len(warnings) == 1
        assert copy in warnings[0].getMessage()

    def test_the_checkouts_own_ivy_package_matches(self, tmp_path, monkeypatch, caplog):
        panther = _panther_shaped(tmp_path / "panther_ivy")
        _pin_origin(monkeypatch, _fake_origin(panther))

        with caplog.at_level(logging.WARNING, logger=_ENV_LOGGER):
            install = env.detect_ivy_install("lsp", workspace_root=str(panther))

        assert install.canonical_root == str(panther / "ivy")
        assert install.match is True
        assert _mismatch_warnings(caplog) == []

    def test_a_given_root_is_used_as_is(self, tmp_path, monkeypatch):
        panther = _panther_shaped(tmp_path / "panther_ivy")
        other = tmp_path / "given"
        _pin_origin(monkeypatch, _fake_origin(other))

        install = env.detect_ivy_install(
            "index_worker", workspace_root=str(panther), canonical_root=str(other)
        )

        assert install.canonical_root == str(other)
        assert install.match is True

    def test_never_raises_and_warns_with_context(self, tmp_path, monkeypatch, caplog):
        origin = _fake_origin(tmp_path / "canonical")
        monkeypatch.setattr(env, "ivy_entry_origin", lambda module: origin)

        def broken_stdlib():
            raise RuntimeError("stdlib probe exploded")

        monkeypatch.setattr(env, "ivy_stdlib_dir", broken_stdlib)

        with caplog.at_level(logging.WARNING, logger=_ENV_LOGGER):
            install = env.detect_ivy_install("compile_worker", canonical_root="/root")

        assert install.process == "compile_worker"
        assert install.origin == origin
        assert install.stdlib is None
        assert install.match is None
        messages = [r.getMessage() for r in caplog.records if r.name == _ENV_LOGGER]
        assert any(
            "compile_worker" in m
            and "RuntimeError" in m
            and "stdlib probe exploded" in m
            for m in messages
        ), messages


class TestIvyInstallRecord:
    def _install(self, match=False):
        return env.IvyInstall(
            origin="/wheel/ivy/ivy_check.py",
            stdlib="/wheel/ivy/include/1.7",
            canonical_root="/src/panther_ivy",
            match=match,
            process="mcp",
        )

    def test_as_dict_has_exactly_the_five_fields_and_is_json_safe(self):
        data = self._install().as_dict()

        assert data == {
            "origin": "/wheel/ivy/ivy_check.py",
            "stdlib": "/wheel/ivy/include/1.7",
            "canonical_root": "/src/panther_ivy",
            "match": False,
            "process": "mcp",
        }
        assert json.loads(json.dumps(data)) == data

    def test_mismatch_message_is_one_line_naming_origin_and_root(self):
        message = self._install().mismatch_message()

        assert "\n" not in message
        assert "/wheel/ivy/ivy_check.py" in message
        assert "/src/panther_ivy" in message

    def test_is_frozen(self):
        install = self._install()

        with pytest.raises(AttributeError):
            install.match = True  # type: ignore[misc]


# ---------------------------------------------------------------------------
# record_ivy_install / recorded_ivy_install / canonical_root_for_workers
# ---------------------------------------------------------------------------


class TestProcessRecord:
    def test_no_record_before_recording(self):
        assert env.recorded_ivy_install() is None

    def test_round_trip(self, tmp_path, monkeypatch):
        root = tmp_path / "canonical"
        _pin_origin(monkeypatch, _fake_origin(root))

        install = env.record_ivy_install("mcp", canonical_root=str(root))

        assert env.recorded_ivy_install() is install
        assert install.process == "mcp"
        assert install.match is True

    def test_recording_survives_a_failing_detection(self, monkeypatch, caplog):
        monkeypatch.setattr(env, "ivy_entry_origin", lambda module: None)

        def broken_stdlib():
            raise RuntimeError("boom")

        monkeypatch.setattr(env, "ivy_stdlib_dir", broken_stdlib)

        with caplog.at_level(logging.WARNING, logger=_ENV_LOGGER):
            install = env.record_ivy_install("lsp", workspace_root="/nowhere")

        assert env.recorded_ivy_install() is install
        assert install.match is None


class TestCanonicalRootForWorkers:
    def test_uses_the_recorded_root(self, tmp_path, monkeypatch):
        recorded_root = tmp_path / "recorded"
        _pin_origin(monkeypatch, _fake_origin(recorded_root))
        env.record_ivy_install("lsp", canonical_root=str(recorded_root))
        panther = _panther_shaped(tmp_path / "panther_ivy")

        assert env.canonical_root_for_workers(str(panther)) == str(recorded_root)

    def test_computes_for_the_workspace_without_a_record(self, tmp_path, monkeypatch):
        panther = _panther_shaped(tmp_path / "panther_ivy")
        _pin_origin(monkeypatch, _fake_origin(tmp_path / "frozen-wheel"))

        assert env.canonical_root_for_workers(str(panther)) == str(panther / "ivy")

    def test_never_raises(self, monkeypatch, caplog):
        def broken(workspace_root, origin):
            raise RuntimeError("config exploded")

        monkeypatch.setattr(env, "canonical_ivy_root", broken)

        with caplog.at_level(logging.WARNING, logger=_ENV_LOGGER):
            assert env.canonical_root_for_workers("/ws") is None

        assert any("config exploded" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------
# Recording sites (ruling 5)
# ---------------------------------------------------------------------------


class TestMcpStartRecords:
    def test_records_mcp_with_the_detected_workspace_root(self, tmp_path):
        from ivy_lsp.mcp.startup import start_mcp

        panther = _panther_shaped(tmp_path / "panther_ivy")
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()

        start_mcp(
            workspace_root=str(elsewhere),
            _return_app=True,
            ws_config=WorkspaceConfig(workspace_root=str(panther)),
        )

        install = env.recorded_ivy_install()
        assert install is not None
        assert install.process == "mcp"
        assert install.canonical_root == str(panther / "ivy")
        assert install.origin == env.ivy_entry_origin("ivy_check")
        assert install.stdlib == env.ivy_stdlib_dir()

    def test_records_from_its_own_detection_without_a_ws_config(self, tmp_path):
        from ivy_lsp.mcp.startup import start_mcp

        start_mcp(workspace_root=str(tmp_path), _return_app=True)

        install = env.recorded_ivy_install()
        origin = env.ivy_entry_origin("ivy_check")
        assert install is not None
        assert install.process == "mcp"
        assert install.origin == origin
        expected_root = os.path.dirname(origin) if origin else None
        assert install.canonical_root == expected_root


class TestLspSetupRecords:
    def test_setup_indexer_records_lsp_once_the_root_is_known(self, tmp_path):
        from ivy_lsp.lsp.server_setup import ServerSetupMixin

        panther = _panther_shaped(tmp_path / "panther_ivy")
        folder = tmp_path / "opened-folder"
        folder.mkdir()

        class _Host(ServerSetupMixin):
            workspace = SimpleNamespace(
                folders={"f": SimpleNamespace(uri=folder.as_uri())}
            )

            def _configure_activity_logging(self):
                """Leave the global ``ivy_lsp`` logger level alone."""

            def _create_resolver(self, ws_root):
                # Detection refines the opened folder to the panther_ivy root;
                # a None resolver makes _setup_indexer return right after.
                return None, str(panther)

        _Host()._setup_indexer()

        install = env.recorded_ivy_install()
        assert install is not None
        assert install.process == "lsp"
        assert install.canonical_root == str(panther / "ivy")
        assert install.origin == env.ivy_entry_origin("ivy_check")


class TestSidecarStartRecords:
    """The LSP records before its sidecar's port file makes delegation possible."""

    @pytest.mark.parametrize("root_from", ["env", "cwd"])
    def test_start_mcp_sidecar_records_lsp_before_the_port_file_exists(
        self, tmp_path, monkeypatch, root_from
    ):
        from ivy_lsp.lsp.server import IvyLanguageServer

        panther = _panther_shaped(tmp_path / "panther_ivy")
        if root_from == "env":
            monkeypatch.setenv("IVY_WORKSPACE_ROOT", str(panther))
        else:
            monkeypatch.chdir(panther)
        reset_config()
        port_file = tmp_path / "mcp-sidecar.port"
        seen = {}

        def fake_start(lsp_server, port=0):
            # The real start_mcp_http_thread writes the port file in here.
            seen["port_file_existed"] = port_file.exists()
            seen["record"] = env.recorded_ivy_install()
            port_file.write_text("19999")
            return SimpleNamespace(), 19999, str(port_file), None

        monkeypatch.setattr("ivy_lsp.mcp.sidecar.start_mcp_http_thread", fake_start)
        server = IvyLanguageServer()

        server.start_mcp_sidecar()

        assert seen["port_file_existed"] is False
        record = seen["record"]
        assert record is not None
        assert record.process == "lsp"
        assert os.path.realpath(record.canonical_root) == os.path.realpath(
            panther / "ivy"
        )
        assert server.mcp_sidecar_port_file == (str(port_file), 19999)


class TestIndexPoolRecords:
    def test_worker_init_records_the_given_root(self, tmp_path, monkeypatch):
        from ivy_lsp.infra.utils.process import worker_init

        monkeypatch.setattr(sys, "path", list(sys.path))
        root = tmp_path / "canonical"
        root.mkdir()

        worker_init(list(sys.path), canonical_root=str(root))

        install = env.recorded_ivy_install()
        assert install is not None
        assert install.process == "index_worker"
        assert install.canonical_root == str(root)

    def test_worker_init_never_raises_when_the_environment_import_fails(
        self, monkeypatch, caplog
    ):
        from ivy_lsp.infra.utils.process import worker_init

        monkeypatch.setattr(sys, "path", list(sys.path))
        # The initializer's lazy `from ivy_lsp.core.environment import ...` fails.
        monkeypatch.setitem(sys.modules, "ivy_lsp.core.environment", None)

        with caplog.at_level(logging.WARNING, logger="ivy_lsp.infra.utils.process"):
            worker_init(list(sys.path), canonical_root="/canonical")

        assert env.recorded_ivy_install() is None
        assert any(
            r.levelno == logging.WARNING
            and "could not record its Ivy install" in r.getMessage()
            and "ivy_lsp.core.environment" in r.getMessage()
            for r in caplog.records
        ), [r.getMessage() for r in caplog.records]

    def test_worker_init_old_call_shape_still_records(self, monkeypatch):
        from ivy_lsp.infra.utils.process import worker_init

        monkeypatch.setattr(sys, "path", list(sys.path))

        worker_init(list(sys.path))

        install = env.recorded_ivy_install()
        origin = env.ivy_entry_origin("ivy_check")
        assert install is not None
        assert install.process == "index_worker"
        assert install.canonical_root == env.canonical_ivy_root(None, origin)

    @pytest.mark.parametrize("with_record", [True, False], ids=["recorded", "computed"])
    def test_index_builder_hands_the_parent_root_to_its_pool(
        self, tmp_path, monkeypatch, with_record
    ):
        import concurrent.futures

        from ivy_lsp.infra.utils.process import worker_init
        from ivy_lsp.lsp.index_builder import IndexBuilder

        panther = _panther_shaped(tmp_path / "panther_ivy")
        recorded_root = tmp_path / "recorded"
        _pin_origin(monkeypatch, _fake_origin(recorded_root))
        if with_record:
            env.record_ivy_install("lsp", canonical_root=str(recorded_root))
        captured = {}

        def refusing_pool(**kwargs):
            captured.update(kwargs)
            raise PermissionError("no process pool in a unit test")

        monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", refusing_pool)
        builder = IndexBuilder(str(panther), workspace_config=None, workers=2)

        assert builder._extract_parallel([], str(panther), {}, False, 1.0) == []

        assert captured["initializer"] is worker_init
        parent_path, canonical_root = captured["initargs"]
        assert parent_path == list(sys.path)
        expected = str(recorded_root) if with_record else str(panther / "ivy")
        assert canonical_root == expected

    @pytest.mark.parametrize("case", ["recorded", "computed", "no-resolver-config"])
    def test_parallel_indexer_hands_the_parent_root_to_its_pool(
        self, tmp_path, monkeypatch, case
    ):
        from ivy_lsp.core.indexer import parallel_indexer
        from ivy_lsp.infra.utils.process import worker_init

        panther = _panther_shaped(tmp_path / "panther_ivy")
        recorded_root = tmp_path / "recorded"
        origin = _fake_origin(recorded_root)
        _pin_origin(monkeypatch, origin)
        if case == "recorded":
            env.record_ivy_install("lsp", canonical_root=str(recorded_root))
        captured = {}

        class _PoolRefused(Exception):
            pass

        def refusing_pool(**kwargs):
            captured.update(kwargs)
            raise _PoolRefused("no process pool in a unit test")

        monkeypatch.setattr(parallel_indexer, "ProcessPoolExecutor", refusing_pool)
        resolver_config = (
            None if case == "no-resolver-config" else {"workspace_root": str(panther)}
        )
        indexer = parallel_indexer.ParallelDeepIndexer(
            num_workers=2, resolver_config=resolver_config
        )
        # More files than SERIAL_THRESHOLD, so the pool path is taken.
        files = [str(tmp_path / f"f{i}.ivy") for i in range(4)]

        with pytest.raises(_PoolRefused):
            indexer.parse_files(files)

        assert captured["initializer"] is worker_init
        parent_path, canonical_root = captured["initargs"]
        assert parent_path == list(sys.path)
        expected = {
            "recorded": str(recorded_root),
            # The resolver config carries the indexer's workspace root (2b).
            "computed": str(panther / "ivy"),
            # No workspace root: the ivy/ package directory (2c).
            "no-resolver-config": os.path.dirname(origin),
        }[case]
        assert canonical_root == expected

    def test_a_broken_pool_is_logged_once_and_other_failures_per_file(
        self, tmp_path, monkeypatch, caplog
    ):
        from concurrent.futures import Future
        from concurrent.futures.process import BrokenProcessPool

        from ivy_lsp.core.indexer import parallel_indexer

        _pin_origin(monkeypatch, _fake_origin(tmp_path / "copy"))
        outcomes = iter(
            [
                BrokenProcessPool("pool died"),
                ValueError("bad file"),
                BrokenProcessPool("pool died"),
                BrokenProcessPool("pool died"),
            ]
        )

        class _FailingPool:
            def __init__(self, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc_info):
                return False

            def submit(self, fn, *args):
                future = Future()
                future.set_exception(next(outcomes))
                return future

        monkeypatch.setattr(parallel_indexer, "ProcessPoolExecutor", _FailingPool)
        files = [str(tmp_path / f"f{i}.ivy") for i in range(4)]
        logger_name = "ivy_lsp.core.indexer.parallel_indexer"

        with caplog.at_level(logging.WARNING, logger=logger_name):
            results = parallel_indexer.ParallelDeepIndexer(num_workers=2).parse_files(
                files
            )

        warnings = [
            r.getMessage()
            for r in caplog.records
            if r.name == logger_name and r.levelno == logging.WARNING
        ]
        assert len(warnings) == 2, warnings
        assert sum("pool broke" in w for w in warnings) == 1
        assert sum("bad file" in w and files[1] in w for w in warnings) == 1
        assert sorted(results) == sorted(files)
        assert all(not r.success and r.errors for r in results.values())


class _FakeConn:
    """Stands in for a pipe end: records what is sent, accepts close()."""

    def __init__(self):
        self.sent = []

    def send(self, obj):
        self.sent.append(obj)

    def close(self):
        pass


class _StopCompile(Exception):
    """Ends an in-process compile before Ivy's globals change."""


class TestCompileWorkerRecords:
    @pytest.fixture
    def stop_at_diag(self, monkeypatch):
        """Stop the compile at the DIAG line, just after the record.

        ``get_string_version`` is evaluated only as a DIAG argument, which
        follows the record and its stderr write and precedes every change to
        Ivy's globals. (The record itself never raises, so it cannot be the
        stop.) compiler_worker swaps sys.stdout/sys.stderr and never restores
        them; monkeypatch puts them back.
        """
        import ivy.ivy_utils as iu

        monkeypatch.setattr(sys, "stdout", sys.stdout)
        monkeypatch.setattr(sys, "stderr", sys.stderr)

        def stop(*args, **kwargs):
            raise _StopCompile("stopped at the DIAG line")

        monkeypatch.setattr(iu, "get_string_version", stop)

    def _call_args(self, tmp_path):
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        return (
            "#lang ivy1.7\n",
            str(tmp_path / "m.ivy"),
            _FakeConn(),
            None,
            str(scratch),
        )

    def test_records_compile_worker_with_the_given_root(self, tmp_path, stop_at_diag):
        from ivy_lsp.core.compilation.worker import compiler_worker

        root = tmp_path / "canonical"
        root.mkdir()
        args = self._call_args(tmp_path)

        compiler_worker(*args, canonical_root=str(root))

        install = env.recorded_ivy_install()
        assert install is not None
        assert install.process == "compile_worker"
        assert install.canonical_root == str(root)
        # The stop is reported down the pipe like any failed compile.
        assert len(args[2].sent) == 1 and args[2].sent[0].success is False

    def test_old_five_argument_call_shape_still_records(self, tmp_path, stop_at_diag):
        from ivy_lsp.core.compilation.worker import compiler_worker

        compiler_worker(*self._call_args(tmp_path))

        install = env.recorded_ivy_install()
        origin = env.ivy_entry_origin("ivy_check")
        assert install is not None
        assert install.process == "compile_worker"
        assert install.canonical_root == env.canonical_ivy_root(None, origin)

    @pytest.mark.parametrize("with_root", [True, False], ids=["six-args", "five-args"])
    def test_spawn_trampoline_accepts_both_call_shapes(
        self, tmp_path, stop_at_diag, with_root
    ):
        from ivy_lsp.core.compilation.compiler_manager import _worker_entry

        root = tmp_path / "canonical"
        root.mkdir()
        args = self._call_args(tmp_path)

        if with_root:
            _worker_entry(*args, str(root))
        else:
            _worker_entry(*args)

        install = env.recorded_ivy_install()
        assert install is not None
        assert install.process == "compile_worker"
        if with_root:
            assert install.canonical_root == str(root)

    @pytest.mark.parametrize("matched", [False, True], ids=["mismatch", "match"])
    def test_mismatch_line_reaches_the_real_stderr(
        self, tmp_path, monkeypatch, stop_at_diag, matched
    ):
        from ivy_lsp.core.compilation.worker import compiler_worker

        root = tmp_path / "canonical"
        root.mkdir()
        origin_parent = root if matched else tmp_path / "frozen-wheel"
        _pin_origin(monkeypatch, _fake_origin(origin_parent / "copy"))
        # The stream in place when the worker starts is the one it keeps as the
        # real stderr before swapping in its capture.
        real_stderr = io.StringIO()
        monkeypatch.setattr(sys, "stderr", real_stderr)
        args = self._call_args(tmp_path)

        compiler_worker(*args, canonical_root=str(root))

        install = env.recorded_ivy_install()
        assert install is not None and install.match is matched
        # The compile went on past the record and stopped at the DIAG line.
        assert len(args[2].sent) == 1 and args[2].sent[0].success is False
        if matched:
            assert real_stderr.getvalue() == ""
        else:
            assert real_stderr.getvalue() == install.mismatch_message() + "\n"

    def test_a_failing_environment_import_costs_only_the_record(
        self, tmp_path, monkeypatch, caplog, stop_at_diag
    ):
        from ivy_lsp.core.compilation.worker import compiler_worker

        # The worker's lazy `from ivy_lsp.core.environment import ...` fails.
        monkeypatch.setitem(sys.modules, "ivy_lsp.core.environment", None)
        args = self._call_args(tmp_path)

        with caplog.at_level(logging.WARNING, logger="ivy_lsp.core.compilation.worker"):
            compiler_worker(*args, canonical_root="/canonical")

        assert env.recorded_ivy_install() is None
        assert any(
            "could not record its Ivy install" in r.getMessage()
            and "ivy_lsp.core.environment" in r.getMessage()
            for r in caplog.records
        ), [r.getMessage() for r in caplog.records]
        # The compile went on past the failed record, to the DIAG line.
        (ir,) = args[2].sent
        assert any("stopped at the DIAG line" in e for e in ir.errors), ir.errors

    def test_a_real_compile_still_succeeds_without_the_environment_module(
        self, tmp_path
    ):
        """A child process where the environment import fails still compiles."""
        import subprocess
        import textwrap

        if importlib.util.find_spec("ivy") is None:
            pytest.skip("ivy is not importable in this environment")
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        script = textwrap.dedent(
            f"""
            import json, logging, sys
            logging.basicConfig(stream=sys.__stderr__, level=logging.WARNING)
            sys.modules["ivy_lsp.core.environment"] = None

            from ivy_lsp.core.compilation.worker import compiler_worker

            class Conn:
                sent = []
                def send(self, obj):
                    self.sent.append(obj)
                def close(self):
                    pass

            conn = Conn()
            compiler_worker(
                "#lang ivy1.7\\n\\ntype t\\n", {str(tmp_path / "m.ivy")!r}, conn,
                None, {str(scratch)!r},
            )
            (ir,) = conn.sent
            sys.__stdout__.write(json.dumps(
                {{"success": ir.success, "errors": ir.errors}}
            ))
            """
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=120,
            env=_child_env(),
            cwd=str(tmp_path),
        )

        assert proc.returncode == 0, proc.stderr
        result = json.loads(proc.stdout)
        assert result["success"] is True, result["errors"]
        assert "could not record its Ivy install" in proc.stderr

    @pytest.mark.parametrize(
        "module",
        [
            "ivy_lsp.core.compilation.worker",
            "ivy_lsp.core.compilation.compiler_manager",
            "ivy_lsp.infra.utils.process",
        ],
    )
    def test_a_spawned_child_imports_no_environment_module_through(
        self, tmp_path, module
    ):
        """Importing a spawn-imported module does not import the environment module.

        Spawned children import these from the working tree to find their
        entry points; importing them must not reach core/environment.py (and
        its config), which only the record step imports, guarded.
        """
        import subprocess

        script = (
            f"import sys; import {module}; "
            "print('ivy_lsp.core.environment' in sys.modules)"
        )

        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=60,
            env=_child_env(),
            cwd=str(tmp_path),
        )

        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == "False"

    def test_compiler_manager_hands_the_parent_root_to_the_worker(
        self, tmp_path, monkeypatch
    ):
        import multiprocessing

        from ivy_lsp.core.compilation.compiler_manager import (
            CompilerManager,
            _worker_entry,
        )

        recorded_root = tmp_path / "recorded"
        _pin_origin(monkeypatch, _fake_origin(recorded_root))
        env.record_ivy_install("lsp", canonical_root=str(recorded_root))
        captured = {}

        class _UnstartableProcess:
            pid = None

            def start(self):
                raise RuntimeError("no subprocess in a unit test")

            def is_alive(self):
                return False

        class _FakeContext:
            def Pipe(self, duplex=True):
                return _FakeConn(), _FakeConn()

            def Process(self, target, args, daemon):
                captured["target"] = target
                captured["args"] = args
                return _UnstartableProcess()

        monkeypatch.setattr(
            multiprocessing, "get_context", lambda method: _FakeContext()
        )
        mgr = CompilerManager(staging_dir=str(tmp_path), timeout=5.0)
        try:
            ir = mgr.compile_sync("#lang ivy1.7\n", str(tmp_path / "m.ivy"))
        finally:
            mgr.shutdown()

        assert ir.success is False
        assert captured["target"] is _worker_entry
        assert len(captured["args"]) == 6
        assert captured["args"][5] == str(recorded_root)


# ---------------------------------------------------------------------------
# Ticket 16 ruling 1: no silent broad handler in any touched source file
# ---------------------------------------------------------------------------

_TOUCHED = [
    ("core", "environment.py"),
    ("core", "workspace", "detection.py"),
    ("mcp", "startup.py"),
    ("lsp", "server_setup.py"),
    ("infra", "utils", "process.py"),
    ("lsp", "index_builder.py"),
    ("core", "compilation", "worker.py"),
    ("core", "compilation", "compiler_manager.py"),
    ("core", "indexer", "parallel_indexer.py"),
    ("lsp", "server.py"),
]


@pytest.mark.parametrize(
    "relpath", _TOUCHED, ids=["/".join(parts) for parts in _TOUCHED]
)
def test_touched_file_has_no_silent_broad_handlers(relpath):
    path = os.path.join(os.path.dirname(__file__), "..", "ivy_lsp", *relpath)

    assert find_silent_broad_handlers(path) == []
