"""The log records of a test, without the notice a process gives once."""

from __future__ import annotations

import logging
from collections.abc import Iterable

from ivy_lsp.infra.observability import session


def without_session_notice(
    records: Iterable[logging.LogRecord],
) -> list[logging.LogRecord]:
    """Leave out the records of the observability session.

    A process without a session id says so once, in the first test that asks
    for the session's logger. Which test that is depends on the order in which
    the workers take the tests, so a test that counts the warnings of every
    module counts one more when it comes first or runs alone.

    Args:
        records: The captured records, such as ``caplog.records``.

    Returns:
        The other records, in their order.
    """
    return [r for r in records if r.name != session.__name__]
