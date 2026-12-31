"""The parser sessions a test enters: each one takes the parser lock."""

from __future__ import annotations

import threading

from ivy_lsp.core.parsing.parser_session import ParserSession


def count_parser_sessions(monkeypatch) -> list[str]:
    """Record the thread that enters each ``ParserSession``, which takes the lock.

    Each entry asks for the parser lock once. The real entry still runs, so the
    lock is taken.

    Args:
        monkeypatch: The test's ``monkeypatch``.

    Returns:
        The threads' names, filled as they enter.
    """
    entries: list[str] = []
    real_enter = ParserSession.__enter__

    def _enter(self):
        entries.append(threading.current_thread().name)
        return real_enter(self)

    monkeypatch.setattr(ParserSession, "__enter__", _enter)
    return entries
