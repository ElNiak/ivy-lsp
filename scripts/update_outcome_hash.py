#!/usr/bin/env python3
"""Rewrite OUTCOME_CONTRACT_SHA256 in outcome.py, then report the copy target."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ivy_lsp.mcp.outcome import _HASH_STATEMENT, _hash_source  # noqa: E402

TARGET = Path(__file__).resolve().parents[1] / "ivy_lsp" / "mcp" / "outcome.py"

VENDORED = "panther-ivy-plugin: hooks/scripts/lib/outcome_contract.py"

# black's own rendering of the assignment. Emitting anything else means
# pre-commit reformats the file after the hash is recorded, invalidating it.
STATEMENT = 'OUTCOME_CONTRACT_SHA256 = (\n    "{digest}"\n)'


def main() -> int:
    """Recompute the self-hash and write it back into the module.

    Returns:
        A process exit code; always 0.
    """
    source = TARGET.read_text(encoding="utf-8")
    digest = _hash_source(source)
    updated, count = _HASH_STATEMENT.subn(
        STATEMENT.format(digest=digest), source, count=1
    )
    if count != 1:
        print(
            "OUTCOME_CONTRACT_SHA256 assignment not found in outcome.py",
            file=sys.stderr,
        )
        return 1
    TARGET.write_text(updated, encoding="utf-8")
    print(f"OUTCOME_CONTRACT_SHA256 = {digest}")
    print(f"Now copy this file to {VENDORED}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
