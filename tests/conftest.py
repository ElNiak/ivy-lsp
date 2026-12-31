"""Shared fixtures for Ivy LSP tests."""

import logging
import os
import shutil
from pathlib import Path

import pytest

from ivy_lsp.core.environment import reset_ivy_install_record
from ivy_lsp.infra.config import reset_config
from ivy_lsp.infra.observability import profile
from ivy_lsp.infra.progress import progress
from tests._stated_absence import require_corpus, require_plugin

# A helper's failing assert shows the values it compared, as a test's does.
pytest.register_assert_rewrite("tests.helpers")


@pytest.fixture(autouse=True)
def _empty_progress_registry():
    """Start and end every test with an empty progress registry.

    The registry is process-global, and a finished call's record keeps its
    answer for ``progress_retention`` seconds, which a repeat call of the same
    call is answered from. Without this, a later test's
    call could be answered from an earlier test's run.
    """
    progress.clear()
    yield
    progress.clear()


@pytest.fixture(autouse=True)
def _reset_server_config():
    """Ensure the ServerConfig singleton is fresh for every test.

    Tests that set ``IVY_LSP_*`` env vars via ``monkeypatch`` or
    ``patch.dict`` would otherwise leak cached values to subsequent tests.
    """
    reset_config()
    yield
    reset_config()


@pytest.fixture(autouse=True)
def _reset_ivy_install_record():
    """Start and end every test with no Ivy install record.

    ``start_mcp``, ``_setup_indexer`` and the worker initialisers write a
    process-global record, read through ``recorded_ivy_install``; without
    this, one test's in-process start would leak its record into the next.
    """
    reset_ivy_install_record()
    yield
    reset_ivy_install_record()


@pytest.fixture(autouse=True)
def _no_profile_switch():
    """Start every test with no running profile and no profile variables.

    A server start exports ``IVY_LSP_PROFILE_STEM`` into ``os.environ`` and
    keeps its profile in a process-global (ivy-lsp-performance ticket 13).
    ``monkeypatch.delenv`` records nothing for an absent variable, so it would
    not undo a later write: the variables are removed here before and after
    the test, and a value the shell had is put back.
    """
    names = (profile.PROFILE_ENV, profile.STEM_ENV)
    inherited = {name: os.environ.pop(name, None) for name in names}
    profile.reset_active()
    yield
    profile.reset_active()
    for name in names:
        os.environ.pop(name, None)
        value = inherited[name]
        if value is not None:
            os.environ[name] = value


@pytest.fixture(autouse=True)
def _restore_ivy_lsp_logger_level():
    """Leave the ``ivy_lsp`` logger at the level each test found it.

    ``_setup_indexer`` sets that level from the activity-level setting, as a
    server start should. Without this, a test that runs it in-process would
    leave every later test on the same worker with its DEBUG records dropped
    below the ``ivy_lsp`` logger.
    """
    package_logger = logging.getLogger("ivy_lsp")
    level = package_logger.level
    yield
    package_logger.setLevel(level)


@pytest.fixture(autouse=True)
def _raw_json_for_legacy_tests(request):
    """Enable raw JSON output for tests that parse tool results as JSON.

    The markdown formatter layer (ivy_lsp.mcp.tools.formatters) converts tool
    output from JSON to markdown.  Legacy tests that call ``json.loads``
    on tool results need the raw JSON.  Set ``IVY_LSP_RAW_JSON=1`` for
    every test **except** those in ``test_formatters.py`` (which test the
    formatter layer itself).
    """
    module_name = request.module.__name__
    if "test_formatters" in module_name:
        # Formatter tests want markdown output — do NOT set the bypass flag
        os.environ.pop("IVY_LSP_RAW_JSON", None)
        yield
    else:
        os.environ["IVY_LSP_RAW_JSON"] = "1"
        yield
        os.environ.pop("IVY_LSP_RAW_JSON", None)


# Try to resolve PROTOCOL_TESTING_DIR from the ivy package (if installed),
# otherwise fall back to a sibling layout (panther_ivy checkout).
try:
    import ivy

    # Guard against namespace-package `ivy` whose ``__file__`` is None
    # (the import succeeds but the package has no concrete file path).
    # Treat that as the no-installed-package case so the sibling-layout
    # fallback below kicks in.
    _ivy_file = getattr(ivy, "__file__", None)
    _IVY_PKG_DIR = Path(_ivy_file).resolve().parent if _ivy_file else None
except ImportError:
    _IVY_PKG_DIR = None

if _IVY_PKG_DIR is not None:
    PROTOCOL_TESTING_DIR: Path | None = _IVY_PKG_DIR.parent / "protocol-testing"
else:
    # Fallback: when running from a panther_ivy checkout
    PROTOCOL_TESTING_DIR = Path(__file__).resolve().parent.parent / "protocol-testing"

if not PROTOCOL_TESTING_DIR.exists():
    PROTOCOL_TESTING_DIR = None

QUIC_STACK_DIR = (
    PROTOCOL_TESTING_DIR / "quic" / "quic_stack"
    if PROTOCOL_TESTING_DIR is not None
    else Path(__file__).resolve().parent.parent
    / "protocol-testing"
    / "quic"
    / "quic_stack"
)


# ---------------------------------------------------------------------------
# Minimal Ivy source fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def ivy_source_mixin():
    """Ivy source with before/after mixin declarations."""
    return """\
#lang ivy1.7

type t

object foo = {
    action step(x:t)
}

before foo.step {
    require x ~= x;
}

after foo.step {
    ensure true;
}
"""


# ---------------------------------------------------------------------------
# Real file path fixtures
# ---------------------------------------------------------------------------


# The corpus folder beside the installed ``ivy``, there or not. PROTOCOL_TESTING_DIR
# is None when the folder is missing, so it cannot name the folder in a message.
_REAL_PROTOCOL_TESTING = (
    _IVY_PKG_DIR.parent
    if _IVY_PKG_DIR is not None
    else Path(__file__).resolve().parent.parent
) / "protocol-testing"


@pytest.fixture(scope="session")
def quic_stack_dir():
    """The QUIC stack folder of the protocol corpus."""
    return require_corpus(_REAL_PROTOCOL_TESTING / "quic" / "quic_stack")


@pytest.fixture(scope="session")
def plugin_dir():
    """The plugin of the panther-ivy-plugin checkout beside this repository.

    Its hook scripts, which the tests run, must be there too.
    """
    repository = Path(__file__).resolve().parents[2] / "panther-ivy-plugin"
    plugin = require_plugin(repository / "plugins" / "panther-ivy-plugin")
    require_plugin(plugin / "hooks" / "scripts")
    return plugin


@pytest.fixture
def quic_types_path(quic_stack_dir):
    """Path to the real quic_types.ivy file."""
    return require_corpus(quic_stack_dir / "quic_types.ivy")


@pytest.fixture
def quic_types_source(quic_types_path):
    """Source content of quic_types.ivy."""
    return quic_types_path.read_text()


@pytest.fixture
def quic_stack_ivy_files(quic_stack_dir):
    """List of all .ivy files in the QUIC stack directory."""
    return sorted(quic_stack_dir.glob("*.ivy"))


# ---------------------------------------------------------------------------
# MiniP workspace fixtures (self-contained test repo)
# ---------------------------------------------------------------------------

MINIP_REPO_ROOT = Path(__file__).resolve().parent / "resources" / "repos" / "minip"
MINIP_DIR = MINIP_REPO_ROOT / "protocol-testing" / "minip"
MINIP_STACK_DIR = MINIP_DIR / "minip_stack"
MINIP_TESTS_DIR = MINIP_DIR / "minip_tests"


@pytest.fixture
def minip_workspace_dir():
    """Path to the minip workspace root (protocol-testing/minip/)."""
    if not MINIP_DIR.exists():
        pytest.fail(f"minip workspace not found at {MINIP_DIR}")
    return MINIP_DIR


@pytest.fixture
def minip_stack_dir():
    """Path to the minip_stack/ directory."""
    if not MINIP_STACK_DIR.exists():
        pytest.fail(f"minip stack not found at {MINIP_STACK_DIR}")
    return MINIP_STACK_DIR


@pytest.fixture
def minip_stack_ivy_files():
    """List of all .ivy files in the minip stack directory."""
    if not MINIP_STACK_DIR.exists():
        pytest.fail(f"minip stack not found at {MINIP_STACK_DIR}")
    return sorted(MINIP_STACK_DIR.glob("*.ivy"))


@pytest.fixture
def minip_all_ivy_files():
    """List of ALL .ivy files across all minip subdirectories."""
    if not MINIP_DIR.exists():
        pytest.fail(f"minip workspace not found at {MINIP_DIR}")
    return sorted(MINIP_DIR.rglob("*.ivy"))


@pytest.fixture
def minip_test_ivy_files():
    """List of all .ivy test spec files across minip_tests/."""
    if not MINIP_TESTS_DIR.exists():
        pytest.fail(f"minip tests not found at {MINIP_TESTS_DIR}")
    return sorted(MINIP_TESTS_DIR.rglob("*.ivy"))


@pytest.fixture
def minip_types_path():
    """Path to ping_types.ivy (richest type file in minip)."""
    path = MINIP_STACK_DIR / "ping_types.ivy"
    if not path.exists():
        pytest.fail(f"ping_types.ivy not found at {path}")
    return path


@pytest.fixture
def minip_types_source(minip_types_path):
    """Source content of ping_types.ivy."""
    return minip_types_path.read_text()


@pytest.fixture(scope="module")
def minip_indexer():
    """Pre-built WorkspaceIndexer for the full minip workspace (module-scoped).

    Uses MINIP_DIR as workspace root with staging so cross-directory
    includes resolve via flat symlinks.

    Requires the ``ivy`` package for tokenization.
    """
    if not MINIP_DIR.exists():
        pytest.fail(f"minip workspace not found at {MINIP_DIR}")
    import ivy  # noqa: F401

    from ivy_lsp.core.indexer.include_resolver import IncludeResolver
    from ivy_lsp.core.indexer.workspace_indexer import WorkspaceIndexer
    from ivy_lsp.core.parsing.parser_session import IvyParserWrapper

    parser = IvyParserWrapper()
    resolver = IncludeResolver(str(MINIP_DIR))
    resolver.create_staging_directory()
    indexer = WorkspaceIndexer(str(MINIP_DIR), parser, resolver)
    indexer.index_workspace()
    yield indexer
    resolver.cleanup_staging()


# ---------------------------------------------------------------------------
# Multi-file workspace fixtures (tmp_path-based)
# ---------------------------------------------------------------------------


@pytest.fixture
def annotated_workspace(tmp_path):
    """Workspace with RFC tags and a requirements manifest.

    Creates:
      test_requirements.yaml  — rfc9000:4.1 (MUST) and rfc9000:8.1 (SHOULD)
      types.ivy               — type cid
      monitor.ivy             — annotated require/ensure with RFC tags
    """
    manifest = tmp_path / "test_requirements.yaml"
    manifest.write_text(
        "rfc: RFC9000\n"
        "requirements:\n"
        "  rfc9000:4.1:\n"
        "    text: Sender MUST open connection before sending.\n"
        "    section: '4.1'\n"
        "    level: MUST\n"
        "    layer: transport\n"
        "    testable: true\n"
        "  rfc9000:8.1:\n"
        "    text: Receiver SHOULD validate address.\n"
        "    section: '8.1'\n"
        "    level: SHOULD\n"
        "    layer: transport\n"
        "    testable: true\n"
    )
    types_file = tmp_path / "types.ivy"
    types_file.write_text("#lang ivy1.7\n\ntype cid\n")
    monitor_file = tmp_path / "monitor.ivy"
    monitor_file.write_text(
        "#lang ivy1.7\n"
        "\n"
        "include types\n"
        "\n"
        "action send(src:cid, dst:cid)\n"
        "\n"
        "before send {\n"
        "    require src ~= dst; # [rfc9000:4.1]\n"
        "}\n"
        "\n"
        "after send {\n"
        "    ensure true;\n"
        "}\n"
    )
    return tmp_path


# ---------------------------------------------------------------------------
# Real protocol-testing dir fixtures (propagation integration tests)
# ---------------------------------------------------------------------------

# Path to the REAL MiniP protocol files (not the test-resources copy).
# The propagation tools need actual ser/deser files with C++ impl blocks.
_REAL_MINIP_DIR = _REAL_PROTOCOL_TESTING / "minip"

# Deliberately NOT derived from _REAL_PROTOCOL_TESTING: that helper prefers
# an *installed* `ivy` package's location over the sibling checkout, and in
# a dev environment where some other panther_ivy checkout is importable as
# `ivy`, it silently resolves to that OTHER checkout -- a different repo
# with different line numbers for the same content. The RFC-annotation
# parity guard (test_rfc_annotations.py::TestRfcAnnotationParserParity)
# asserts an exact, line-numbered exclusion list, so it must always read
# the BGP corpus co-located with *this* ivy-lsp checkout, never a
# same-named directory living elsewhere on the machine.
_REAL_BGP_DIR = Path(__file__).resolve().parents[3] / "protocol-testing" / "bgp"

# Reached as _REAL_BGP_DIR is, for the same reason: the corpus test pins the
# pattern catalog co-located with *this* checkout to the template files its
# patterns folder holds.
_REAL_PATTERNS_DIR = (
    Path(__file__).resolve().parents[3] / "protocol-testing" / "patterns"
)


@pytest.fixture(scope="session")
def minip_protocol_dir():
    """Path to the REAL MiniP protocol files for propagation tool tests."""
    env_dir = os.environ.get("PANTHER_IVY_PROTOCOL_DIR")
    if env_dir and os.path.isdir(env_dir):
        return env_dir
    return str(require_corpus(_REAL_MINIP_DIR))


@pytest.fixture(scope="session")
def bgp_protocol_dir():
    """Path to the REAL BGP protocol files, for the RFC-annotation parity guard.

    The parity guard needs actual annotated .ivy source (comments,
    embedded C++ blocks) that no synthetic fixture reproduces faithfully
    -- see TestRfcAnnotationParserParity in test_rfc_annotations.py.
    """
    env_dir = os.environ.get("PANTHER_IVY_PROTOCOL_DIR")
    if env_dir and os.path.isdir(env_dir):
        return env_dir
    return str(require_corpus(_REAL_BGP_DIR))


@pytest.fixture(scope="session")
def patterns_corpus_dir():
    """Path to the REAL corpus patterns folder: the catalog and its templates.

    Only the corpus can show that the catalog names the files its folder
    holds; the scaffold fixtures in tests/helpers/pattern_fixtures.py carry a
    catalog of their own.
    """
    return require_corpus(_REAL_PATTERNS_DIR)


@pytest.fixture
def minip_worktree(tmp_path, minip_protocol_dir):
    """Return an isolated copy of the real MiniP corpus for destructive tests.

    The copy leaves out what tools write beside the sources: the stored index,
    the build folder and the workflow state.
    """
    copy = tmp_path / "minip"
    shutil.copytree(
        minip_protocol_dir,
        copy,
        ignore=shutil.ignore_patterns(".ivy-index", ".panther-ivy", "build"),
    )
    return str(copy)


# Shared fixtures kept beside the helpers they belong with. Every test file sees
# them, so each has a name that no test file defines. Such a module imports nothing
# of tests/ but tests/helpers/: tests/test_stated_absence.py runs this file beside a
# copy of that folder, where most of the rest of tests/ is missing.
pytest_plugins = (
    "tests.helpers.bgp_section_tree",
    "tests.helpers.call_edges",
    "tests.helpers.child_env",
    "tests.helpers.coarse_tag",
    "tests.helpers.full_output_calls",
    "tests.helpers.gated_builds",
    "tests.helpers.iut_tool",
    "tests.helpers.lazy_builds",
    "tests.helpers.parse_workers",
    "tests.helpers.prewarm_runs",
    "tests.helpers.quic_coverage",
    "tests.helpers.stand_in_runs",
    "tests.helpers.stored_index_load",
    "tests.helpers.workflow_state_tool",
)
