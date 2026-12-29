"""Make an Ivy install of the test's choice this process's recorded one."""

from __future__ import annotations

import pytest

from ivy_lsp.core import environment
from ivy_lsp.core.environment import IvyInstall


def record_install(monkeypatch: pytest.MonkeyPatch, install: IvyInstall | None) -> None:
    """Record *install*, as a process start that detected it would.

    The autouse fixture in ``tests/conftest.py`` forgets it after the test.

    Args:
        monkeypatch: The test's ``monkeypatch``.
        install: What the detection answers; None leaves the process with no
            record.
    """
    environment.reset_ivy_install_record()
    if install is None:
        return
    with monkeypatch.context() as patched:
        patched.setattr(environment, "detect_ivy_install", lambda *_a, **_k: install)
        environment.record_ivy_install(install.process)
