"""Tests for ivy-lsp index and detect CLI subcommands in __main__.py."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from ivy_lsp.lsp.index_builder import IndexBuilder, cli_index
from tests.helpers.mcp_helpers import get_mcp_app
from tests.helpers.reply import app_payload


class TestIndexSubcommand:
    """Verify that `ivy-lsp index` dispatches to cli_index."""

    @patch("ivy_lsp.__main__.sys")
    def test_index_dispatches(self, mock_sys):
        """argv=['ivy-lsp', 'index', '--all'] should call cli_index(['--all'])."""
        mock_sys.argv = ["ivy-lsp", "index", "--all"]
        mock_sys.stderr = sys.stderr
        mock_sys.exit = sys.exit

        with patch("ivy_lsp.lsp.index_builder.cli_index", return_value=0) as mock_cli:
            with pytest.raises(SystemExit) as exc_info:
                from ivy_lsp.__main__ import main

                main()
            assert exc_info.value.code == 0
            mock_cli.assert_called_once_with(["--all"])

    @patch("ivy_lsp.__main__.sys")
    def test_index_propagates_exit_code(self, mock_sys):
        mock_sys.argv = ["ivy-lsp", "index", "protocol-testing/quic/"]
        mock_sys.stderr = sys.stderr
        mock_sys.exit = sys.exit

        # 3 is a code the real cli_index never returns (only 0 or 1), so the
        # exit code can only have come from the patched call
        with patch("ivy_lsp.lsp.index_builder.cli_index", return_value=3) as mock_cli:
            with pytest.raises(SystemExit) as exc_info:
                from ivy_lsp.__main__ import main

                main()
            assert exc_info.value.code == 3
            mock_cli.assert_called_once_with(["protocol-testing/quic/"])


class TestDetectSubcommand:
    """Verify that `ivy-lsp detect` dispatches to WorkspaceContext.detect."""

    @patch("ivy_lsp.__main__.sys")
    def test_detect_outputs_json(self, mock_sys, capsys):
        mock_sys.argv = ["ivy-lsp", "detect", "/some/dir"]
        mock_sys.stderr = sys.stderr
        mock_sys.exit = sys.exit

        detect_result = {
            "workspace_root": "/test",
            "project_type": "panther",
            "detected_by": "marker",
            "protocols": [],
            "has_index": False,
            "staleness": {},
        }
        with patch(
            "ivy_lsp.core.workspace.context.WorkspaceContext.detect",
            return_value=detect_result,
        ) as mock_detect:
            with pytest.raises(SystemExit) as exc_info:
                from ivy_lsp.__main__ import main

                main()
            assert exc_info.value.code == 0
            mock_detect.assert_called_once_with("/some/dir")
            output = json.loads(capsys.readouterr().out)
            assert output["project_type"] == "panther"


class TestTheIndexCommandRefusesWhatTheToolRefuses:
    """`ivy_lsp index` builds no folder that `ivy_index` refuses, in the same words."""

    @pytest.fixture
    def root(self, tmp_path) -> Path:
        root = tmp_path.resolve() / "ws"
        for name in ("quic", "old", "build"):
            folder = root / "protocol-testing" / name
            folder.mkdir(parents=True)
            (folder / f"{name}.ivy").write_text("#lang ivy1.7\ntype t\n")
        marker = {"version": 3, "exclude_paths": ["protocol-testing/old"]}
        (root / ".ivyworkspace").write_text(json.dumps(marker))
        return root

    async def _refused_by_the_tool(self, root: Path, name: str) -> str:
        call = {"protocol": name}
        reply = app_payload(await get_mcp_app(str(root)).call_tool("ivy_index", call))
        assert reply["outcome"]["reason"] == "invalid_argument"
        return reply["message"].removeprefix("Invalid 'protocol': ")

    @pytest.mark.parametrize("name", ["build", "old"])
    async def test_a_folder_that_is_not_searched(self, root, capsys, name):
        said = await self._refused_by_the_tool(root, name)
        assert said.startswith(f"protocol-testing/{name}/ is not searched: ")
        folder = root / "protocol-testing" / name
        capsys.readouterr()

        assert cli_index([str(folder)]) == 1

        printed = capsys.readouterr()
        assert (printed.out, printed.err) == ("", f"Error: {said}\n")
        assert not (folder / ".ivy-index").exists()

    @pytest.mark.parametrize("checkout", [True, False])
    async def test_a_skipped_name_where_no_marker_gives_the_root(
        self, root, capsys, checkout
    ):
        (root / ".ivyworkspace").unlink()
        if checkout:
            (root / "panther_ivy.py").touch()
        said = await self._refused_by_the_tool(root, "build")
        folder = root / "protocol-testing" / "build"
        capsys.readouterr()

        assert cli_index([str(folder)]) == 1

        printed = capsys.readouterr()
        assert (printed.out, printed.err) == ("", f"Error: {said}\n")
        assert not (folder / ".ivy-index").exists()
        assert cli_index(["--status", str(folder)]) == 0
        assert "protocol-testing/build/ is not searched" in capsys.readouterr().err
        # Where a disk ignores letter case, another spelling is no way round it.
        spelled = root / "PROTOCOL-TESTING" / "build"
        assert cli_index([str(spelled)]) == 1
        if not spelled.is_dir():
            said = f"{spelled} is not a folder"
        assert capsys.readouterr().err == f"Error: {said}\n"
        assert not (folder / ".ivy-index").exists()
        assert cli_index([str(root / "protocol-testing" / "quic")]) == 0

    @pytest.mark.parametrize("name", ["build", "old"])
    def test_its_status_is_printed_with_the_warning(self, root, capsys, name):
        folder = root / "protocol-testing" / name
        (folder / ".ivy-index").mkdir()
        (folder / ".ivy-index" / "manifest.json").write_text("{}")

        assert cli_index(["--status", str(folder)]) == 0

        printed = capsys.readouterr()
        status = json.loads(printed.out)
        assert (status["protocol"], status["status"]) == (name, "stale_major")
        assert "rebuild_with" not in status
        assert printed.err.startswith(
            f"Warning: protocol-testing/{name}/ is not searched: "
        )
        assert printed.err.endswith(" A build of this protocol is refused.\n")

    def test_the_status_of_every_protocol_warns_of_the_excluded_one_alone(
        self, root, capsys, monkeypatch
    ):
        monkeypatch.chdir(root)

        assert cli_index(["--status", "--all"]) == 0

        printed = capsys.readouterr()
        assert (
            '"protocol": "old"' in printed.out and '"protocol": "quic"' in printed.out
        )
        [warning] = printed.err.splitlines()
        assert warning.startswith("Warning: protocol-testing/old/ is not searched: ")

    @pytest.mark.parametrize("flags", [[], ["--status"]])
    @pytest.mark.parametrize("name", ["quik", "quic/quic.ivy"])
    def test_a_path_that_is_no_folder(self, root, capsys, flags, name):
        path = root / "protocol-testing" / name

        assert cli_index([*flags, str(path)]) == 1

        printed = capsys.readouterr()
        assert (printed.out, printed.err) == ("", f"Error: {path} is not a folder\n")

    def test_a_skipped_name_above_the_workspace_refuses_nothing(self, root, capsys):
        """The workspace itself may lie in a folder named build."""
        above = root.parent / "build"
        above.mkdir()
        moved = root.rename(above / "ws")
        (root.parent / "named").symlink_to(moved)

        for top in (moved, root.parent / "named"):
            assert cli_index([str(top / "protocol-testing" / "quic")]) == 0
            assert json.loads(capsys.readouterr().out)["status"] == "ok"


class TestTheIndexCommandBuildsWhatTheToolBuilds:
    """The same index, whatever says where the workspace of the protocol is."""

    @pytest.mark.parametrize(
        "marker",
        [
            None,
            {"exclude_paths": ["old"]},
            {
                "exclude_paths": ["protocol-testing/p/old"],
                "workspace_root_offset": "../..",
            },
        ],
        ids=["no marker", "its folder", "an offset"],
    )
    @pytest.mark.parametrize("checkout", [True, False])
    @pytest.mark.parametrize("leads_to", [None, "specs/p_src", "../far/p_src"])
    async def test_for_a_protocol_whose_own_marker_excludes_a_folder(
        self, tmp_path, capsys, marker, checkout, leads_to
    ):
        root = tmp_path.resolve() / "ws"
        place = root / "protocol-testing" / "p"
        folder = Path(os.path.normpath(root / (leads_to or "protocol-testing/p")))
        for path in (
            folder / "p.ivy",
            folder / "old/dead.ivy",
            place.parent / "q/q.ivy",
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("#lang ivy1.7\ntype t\n")
        if leads_to is not None:
            place.symlink_to(folder)
        if marker is not None:
            written = json.dumps({"version": 3, **marker})
            (folder / ".ivyworkspace").write_text(written)
        if checkout:
            (root / "panther_ivy.py").touch()

        def stored() -> dict:
            index = folder / ".ivy-index"
            read = {path.name: path.read_text() for path in index.glob("*.json")}
            manifest = json.loads(read.pop("manifest.json"))
            del manifest["created_at"]
            return {**read, "manifest": manifest}

        call = {"protocol": "p", "force": True}
        reply = app_payload(await get_mcp_app(str(root)).call_tool("ivy_index", call))
        assert reply["outcome"]["status"] == "PASS"
        by_the_tool = stored()
        capsys.readouterr()

        assert cli_index(["--force", str(place)]) == 0

        assert stored() == by_the_tool
        excluded = [] if marker is None else ["protocol-testing/p/old"]
        manifest = by_the_tool["manifest"]
        assert manifest["exclude_paths"] == excluded
        assert sorted(manifest["files"]) == ["old/dead.ivy"] * (not excluded) + [
            "p.ivy"
        ]
        capsys.readouterr()
        assert cli_index(["--status", str(place)]) == 0
        assert json.loads(capsys.readouterr().out)["status"] == "fresh"


class TestOneProtocolsFaultStopsNoOther:
    """A command for every protocol tells the fault and goes on with the next one."""

    @pytest.fixture
    def failing_on_quic(self, tmp_path, monkeypatch):
        """Three protocols, and a way to make a step of the builder fail on ``quic``."""
        for name in ("bgp", "quic", "tls"):
            folder = tmp_path / "protocol-testing" / name
            folder.mkdir(parents=True)
            (folder / f"{name}.ivy").write_text("#lang ivy1.7\ntype t\n")
        monkeypatch.chdir(tmp_path)

        def fail(step: str) -> None:
            real = getattr(IndexBuilder, step)

            def _step(self, protocol_dir):
                if os.path.basename(protocol_dir) == "quic":
                    raise RuntimeError("no such reader")
                return real(self, protocol_dir)

            monkeypatch.setattr(IndexBuilder, step, _step)

        return fail

    @staticmethod
    def _printed(capsys) -> dict[str, dict]:
        """What the command printed, by protocol."""
        text, found = capsys.readouterr().out, {}
        while text := text.lstrip():
            told, end = json.JSONDecoder().raw_decode(text)
            found[told["protocol"]] = told
            text = text[end:]
        return found

    def test_a_build(self, failing_on_quic, capsys):
        failing_on_quic("_build_protocol_unlocked")

        assert cli_index(["--all"]) == 1

        built = self._printed(capsys)
        assert {name: told["status"] for name, told in built.items()} == {
            "bgp": "ok",
            "quic": "failed",
            "tls": "ok",
        }
        assert built["quic"]["errors"] == [
            "The build failed. RuntimeError: no such reader"
        ]

    def test_a_status(self, failing_on_quic, capsys):
        failing_on_quic("check_status")

        assert cli_index(["--status", "--all"]) == 1

        printed = capsys.readouterr()
        assert '"bgp"' in printed.out and '"tls"' in printed.out
        assert "protocol-testing/quic: no such reader" in printed.err
