"""A misspelt include names the file or the library module that it is close to.

It is an error, as is every include that nothing answers. Both surfaces are asked:
the editor's structural check and ``ivy_diagnostics``. Each takes its suggestions from
its include resolver. A real MCP server's context and a sidecar's are asked too.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from ivy_lsp.core.indexer.include_resolver import IncludeResolver
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.lsp.diagnostics.compute import check_structural_issues
from ivy_lsp.mcp.context import ToolContext
from tests.helpers.diagnostics_tool import (
    diagnostics_reply,
    language_server_stand_in,
    standalone_context,
)
from tests.helpers.layered_workspace import staged_layers
from tests.helpers.two_protocols import use_stdlib

pytestmark = pytest.mark.unit

_LIBRARY = (
    "collections",
    "io",
    "ip",
    "order",
    "serdes",
    "tcp",
    "tcp_impl",
    "tls",
    "udp_impl",
)


@pytest.fixture
def library(tmp_path):
    """A library folder with the modules of ``_LIBRARY``."""
    folder = tmp_path / "library"
    folder.mkdir()
    for name in _LIBRARY:
        (folder / f"{name}.ivy").write_text("#lang ivy1.7\n")
    return folder


def _editor(workspace, library, source):
    """The editor's findings on *source*, as ``(code, message, severity)``."""
    resolver = IncludeResolver(str(workspace), ivy_include_path=str(library))
    return _in_the_editor(resolver, workspace / "m.ivy", source)


def _in_the_editor(resolver, path, source):
    found = check_structural_issues(
        source, str(path), SimpleNamespace(resolver=resolver)
    )
    return [(d.code, d.message, d.severity.name.lower()) for d in found]


def _tool(workspace, library, source):
    """The MCP tools' findings on *source*, as ``(code, message, severity)``."""
    resolver = IncludeResolver(str(workspace), ivy_include_path=str(library))
    return _by_a_tool(resolver, workspace / "m.ivy", source)


def _by_a_tool(resolver, path, source):
    ctx = ToolContext(root=str(path.parent), staging_dir=None)
    ctx.include_resolver = resolver
    found = ctx.check_structural_issues(source, str(path), resolver.resolve)
    return [(d["code"], d["message"], d["severity"]) for d in found]


SURFACES = pytest.mark.parametrize("surface", [_editor, _tool], ids=["editor", "tool"])


def _workspace(tmp_path, *names):
    """A workspace folder that holds the files *names*."""
    folder = tmp_path / "workspace"
    folder.mkdir()
    for name in names:
        (folder / f"{name}.ivy").write_text("#lang ivy1.7\n")
    return folder


@SURFACES
@pytest.mark.parametrize(
    ("written", "meant"),
    [
        ("ordr", "order"),
        ("ordre", "order"),
        ("colections", "collections"),
        # Two edits from ``order`` as well, which comes first in the alphabet.
        ("srdes", "serdes"),
    ],
)
def test_the_closest_library_module_is_named(
    tmp_path, library, surface, written, meant
):
    workspace = _workspace(tmp_path)

    found = surface(workspace, library, f"#lang ivy1.7\ninclude {written}\n")

    assert found == [
        (
            "ivy.include.nearMiss",
            f"Cannot resolve include '{written}'. Did you mean '{meant}'?",
            "error",
        )
    ]


@SURFACES
def test_a_workspace_file_is_named_before_a_library_module(tmp_path, library, surface):
    """``colections`` is one letter from the library's module and two from the file."""
    workspace = _workspace(tmp_path, "collectionss")

    found = surface(workspace, library, "#lang ivy1.7\ninclude colections\n")

    assert found == [
        (
            "ivy.include.nearMiss",
            "Cannot resolve include 'colections'. Did you mean 'collectionss'?",
            "error",
        )
    ]


@SURFACES
@pytest.mark.parametrize(
    ("files", "written", "meant"),
    [
        # ``quic_tape`` is first in the alphabet, two letters away.
        (("quic_tape", "quic_type"), "quic_typo", "quic_type"),
        (("quic_typa", "quic_type"), "quic_typo", "quic_typa"),
        # The same words in another order come before any nearer spelling.
        (
            ("shim_client_quic", "client_shim_quic", "quic_client_shi"),
            "quic_client_shim",
            "client_shim_quic",
        ),
    ],
    ids=["the-nearest", "first-by-name-among-equals", "the-same-words"],
)
def test_the_closest_workspace_file_is_named(
    tmp_path, library, surface, files, written, meant
):
    workspace = _workspace(tmp_path, *files)

    found = surface(workspace, library, f"#lang ivy1.7\ninclude {written}\n")

    assert found == [
        (
            "ivy.include.nearMiss",
            f"Cannot resolve include '{written}'. Did you mean '{meant}'?",
            "error",
        )
    ]


@SURFACES
@pytest.mark.parametrize(
    "written",
    [
        pytest.param("bgp", id="two-letters-of-three"),
        pytest.param("ble", id="two-letters-of-three-again"),
        pytest.param("http", id="two-letters-of-four"),
        pytest.param("colectns", id="three-letters-of-eight"),
    ],
)
def test_a_name_too_far_from_every_other_gets_no_suggestion(
    tmp_path, library, surface, written
):
    """Half of the letters changed, or three of them, make another word.

    The files are as far from the names as the library's modules are: ``bx`` is two
    letters from ``bgp`` and from ``ble``.
    """
    workspace = _workspace(tmp_path, "bx", "htdp_", "colections_")

    found = surface(workspace, library, f"#lang ivy1.7\ninclude {written}\n")

    assert found == [
        ("ivy.module.unresolvedInclude", f"Unresolved include: {written}", "error")
    ]


@pytest.mark.parametrize("surface", [_in_the_editor, _by_a_tool])
@pytest.mark.parametrize(
    "name", ["packet_types", "ordr"], ids=["beside-a-file", "beside-a-library-module"]
)
def test_a_right_name_out_of_reach_is_not_taken_for_its_neighbour(
    tmp_path, library, monkeypatch, surface, name
):
    """The file is there, in a layer that this one does not depend on."""
    use_stdlib(monkeypatch, library)
    workspace, resolver = staged_layers(
        tmp_path,
        {
            "quic": ([], ["frame_types.ivy"]),
            "minip": ([], [f"{name}.ivy", "packet_type.ivy"]),
        },
    )
    path = workspace / "protocol-testing" / "quic" / "m.ivy"
    path.write_text(f"#lang ivy1.7\ninclude {name}\n")
    resolver.refresh_from_disk()
    try:
        found = surface(resolver, path, path.read_text())
    finally:
        resolver.cleanup_staging()

    assert found == [
        ("ivy.module.unresolvedInclude", f"Unresolved include: {name}", "error")
    ]


def _standalone(workspace, resolver):
    """The context of a standalone MCP server."""
    _state, ctx = standalone_context(workspace, resolver)
    return ctx


def _sidecar(workspace, resolver):
    """The context of a language server's own MCP server."""
    ctx, _pipeline, server = language_server_stand_in(workspace, SemanticModel())
    server.indexer.resolver = resolver
    return ctx


@pytest.mark.parametrize(
    "asked",
    [{"mode": "structural"}, {"mode": "full", "min_severity": "error"}],
    ids=["structural", "full-errors-only"],
)
@pytest.mark.parametrize(
    ("written", "meant"),
    [("ordr", "order"), ("helper_typs", "helper_types")],
    ids=["library-module", "project-file"],
)
@pytest.mark.parametrize("server", [_standalone, _sidecar])
async def test_a_real_servers_diagnostics_fail_on_a_misspelt_include(
    tmp_path, library, monkeypatch, server, written, meant, asked
):
    """Ivy refuses the file, so the reply does too, and names the module."""
    use_stdlib(monkeypatch, library)
    workspace = _workspace(tmp_path, "helper_types")
    (workspace / "m.ivy").write_text(f"#lang ivy1.7\ninclude {written}\n")

    ctx = server(workspace, IncludeResolver(str(workspace)))
    reply = await diagnostics_reply(ctx, relative_path="m.ivy", **asked)

    [found] = reply["diagnostics"]
    assert found["severity"] == "error"
    assert found["message"] == (
        f"Cannot resolve include '{written}'. Did you mean '{meant}'?"
    )
    assert found["has_quick_fix"] is True
    outcome = reply["outcome"]
    assert (outcome["status"], outcome["reason"]) == ("FAIL", "diagnostic_error")


@pytest.mark.parametrize("server", [_standalone, _sidecar])
async def test_a_real_server_suggests_from_the_library_its_includes_come_from(
    tmp_path, library, monkeypatch, server
):
    """The workspace names its own library folder, and Ivy's holds other modules."""
    use_stdlib(monkeypatch, library)
    own = tmp_path / "own_library"
    own.mkdir()
    (own / "deque.ivy").write_text("#lang ivy1.7\n")
    workspace = _workspace(tmp_path)
    (workspace / "m.ivy").write_text("#lang ivy1.7\ninclude dequ\ninclude ordr\n")
    resolver = IncludeResolver(str(workspace), ivy_include_path=str(own))

    reply = await diagnostics_reply(
        server(workspace, resolver), relative_path="m.ivy", mode="structural"
    )

    assert [d["message"] for d in reply["diagnostics"]] == [
        "Cannot resolve include 'dequ'. Did you mean 'deque'?",
        "Unresolved include: ordr",
    ]


@pytest.mark.parametrize("surface", [_in_the_editor, _by_a_tool])
def test_only_the_active_workspaces_files_are_suggested(tmp_path, surface):
    """An include cannot reach another workspace's file, so its name is no help."""
    workspace, resolver = staged_layers(
        tmp_path,
        {"quic": ([], ["frame_types.ivy"]), "minip": ([], ["packet_types.ivy"])},
    )
    path = workspace / "protocol-testing" / "quic" / "m.ivy"
    source = "#lang ivy1.7\ninclude frame_typs\ninclude packet_typs\n"
    try:
        everywhere = [
            message for _code, message, _sev in surface(resolver, path, source)
        ]
        resolver.set_active_workspace({"quic"})
        in_quic = [message for _code, message, _sev in surface(resolver, path, source)]
    finally:
        resolver.cleanup_staging()

    assert everywhere == [
        "Cannot resolve include 'frame_typs'. Did you mean 'frame_types'?",
        "Cannot resolve include 'packet_typs'. Did you mean 'packet_types'?",
    ]
    assert in_quic == [everywhere[0], "Unresolved include: packet_typs"]


def test_another_library_folder_is_listed_again(tmp_path, library, monkeypatch):
    """The resolver holds one folder's list, and never serves it for another's."""
    other = tmp_path / "other_library"
    other.mkdir()
    (other / "deque.ivy").write_text("#lang ivy1.7\n")
    resolver = IncludeResolver(str(_workspace(tmp_path)))

    use_stdlib(monkeypatch, library)
    assert resolver.stdlib_modules() == frozenset(_LIBRARY)

    use_stdlib(monkeypatch, other)
    assert resolver.stdlib_modules() == {"deque"}


def test_a_missing_library_folder_is_said_once(tmp_path, caplog):
    """The editor checks at every edit; the same warning must not come each time."""
    workspace = _workspace(tmp_path)
    resolver = IncludeResolver(
        str(workspace), ivy_include_path=str(tmp_path / "nowhere")
    )
    source = "#lang ivy1.7\ninclude order\n"

    with caplog.at_level(logging.WARNING, "ivy_lsp.core.indexer.include_resolver"):
        for _ in range(3):
            check_structural_issues(
                source, str(workspace / "m.ivy"), SimpleNamespace(resolver=resolver)
            )

    said = [r for r in caplog.records if "No stdlib modules" in r.getMessage()]
    assert len(said) == 1


def test_a_source_whose_includes_all_resolve_reads_no_list_of_names(tmp_path, library):
    """The lists serve a failed include only, so an ordinary edit costs no reading."""
    asked = []

    class _Asked(IncludeResolver):
        def stdlib_modules(self):
            asked.append("library")
            return super().stdlib_modules()

        def workspace_modules(self):
            asked.append("workspace")
            return super().workspace_modules()

    workspace = _workspace(tmp_path)
    indexer = SimpleNamespace(
        resolver=_Asked(str(workspace), ivy_include_path=str(library))
    )

    check_structural_issues(
        "#lang ivy1.7\ninclude order\n", str(workspace / "m.ivy"), indexer
    )
    assert asked == []

    check_structural_issues(
        "#lang ivy1.7\ninclude ordr\ninclude tpc\n", str(workspace / "m.ivy"), indexer
    )
    assert asked == ["workspace", "library", "library"], "the workspace's files once"
