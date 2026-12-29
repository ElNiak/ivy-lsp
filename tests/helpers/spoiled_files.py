"""The two ways a file stops being readable as text after it was listed."""

from __future__ import annotations

import os
from pathlib import Path

import pytest


def _write_in_another_encoding(path: str | Path) -> None:
    Path(path).write_bytes(b"#lang ivy1.7\n# caf\xe9\n")


#: Runs a test once per way, passed as ``spoil``: a function of the file's path.
EACH_WAY_TO_SPOIL_A_FILE = pytest.mark.parametrize(
    "spoil", [os.remove, _write_in_another_encoding], ids=["gone", "not-utf-8"]
)
