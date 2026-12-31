"""Diagnostics feature for Ivy LSP.

Cache layer, ``_convert_error_to_diagnostic``, and ``register()`` live
here.  Pure compute functions are in ``diagnostic_compute.py`` and
re-exported below so existing imports continue to work.  ``register()``
returns the entry the server calls when set-up ends, which publishes again
the documents whose diagnostics were made while set-up ran.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import enum
import functools
import hashlib
import itertools
import json
import logging
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Set, Tuple

from lsprotocol import types as lsp
from lsprotocol.converters import get_converter

from ivy_lsp.core.diagnostics.modes import STRICT_MODE, DiagnosticMode, get_active_mode
from ivy_lsp.core.diagnostics.rich_diagnostic import IvyDiagnostic, RelatedLocation
from ivy_lsp.core.indexer.scope_manager import OpenCheck
from ivy_lsp.core.ivy_run import document_diagnostics
from ivy_lsp.core.patterns import INCLUDE_RE
from ivy_lsp.core.structural_lint import check_unresolved_includes_raw
from ivy_lsp.infra.config import get_config
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.observability.core import (
    LogCategory,
    LogEvent,
    StructuredLogAdapter,
    log_phase,
)
from ivy_lsp.infra.utils import path_as_written, uri_to_path
from ivy_lsp.infra.utils.position_utils import offset_to_position
from ivy_lsp.infra.utils.source_masking import mask_non_code
from ivy_lsp.lsp.diagnostics.compute import (
    _IVY_MISSING_INCLUDE,
    check_structural_issues,
    compute_diagnostics,
    diagnostics_from_run,
    without_found_includes,
    without_repeats,
)
from ivy_lsp.lsp.diagnostics.included_files import (
    IncludedFileErrors,
    is_open,
    publish_included_errors,
    show_opened_or_closed_file,
    spelled_like,
)

logger = get_logger(__name__)

#: Gives diagnostics their wire form, from which an entry's result id is made.
_CONVERTER = get_converter()

#: Delays before each background retry of a re-index, a pass or a list that lost the
#: parser lock. Each attempt waits ``lock_timeout`` for the lock again. Measured
#: 2026-10-05: a burst of opens queued Tier 2 analyses of about 12 s each, and the
#: save's re-index gave up after 30 s.
_REINDEX_RETRY_DELAYS_S: Tuple[float, ...] = (5.0, 15.0, 30.0)


class _OwnFile(enum.Enum):
    """What became of the re-index of an event's own file."""

    LANDED = "landed"
    #: Landed, from the content the index had last read from the file, with no
    #: includer pass of an earlier change still owed.
    LANDED_UNCHANGED = "landed unchanged"
    #: The re-index raised; publishing goes on from the index as it was.
    FAILED = "failed"
    #: A newer event of the same file exists; this event stops.
    SUPERSEDED = "superseded"


def _cancel_task(tasks: dict[str, asyncio.Task], key: str) -> None:
    """Remove an existing task, and cancel it if it runs and serves no other key."""
    old = tasks.pop(key, None)
    if old and not old.done() and old not in tasks.values():
        old.cancel()


def _register_task(tasks: dict[str, asyncio.Task], key: str, coro) -> asyncio.Task:
    """Cancel any existing task for key, create new one with auto-cleanup."""
    return _register_shared_task(tasks, [key], coro)


def _register_shared_task(
    tasks: dict[str, asyncio.Task], keys: List[str], coro
) -> asyncio.Task:
    """Register one task for all *keys*, as ``_register_task`` does for one."""
    for key in keys:
        _cancel_task(tasks, key)
    task = asyncio.get_running_loop().create_task(coro)

    def forget(ended: asyncio.Task) -> None:
        for key in keys:
            if tasks.get(key) is ended:
                del tasks[key]

    task.add_done_callback(forget)
    tasks.update(dict.fromkeys(keys, task))
    return task


def _disk_text(filepath: str) -> Optional[str]:
    """Return *filepath*'s text as the index reads it from disk.

    Args:
        filepath: The file to read.

    Returns:
        The text, or None when the file cannot be read as text.
    """
    try:
        with open(filepath) as f:
            return f.read()
    except (OSError, UnicodeDecodeError):
        return None


def is_on_disk(filepath: str, text: str) -> bool:
    """Return whether *filepath* holds *text*, whatever ends its lines.

    An editor may leave the file's byte order mark out of the document, so the
    mark does not count.

    Args:
        filepath: The file to read.
        text: The text a document holds.

    Returns:
        True when the two are the same text. False when they differ, or when
        the file cannot be read as text.
    """
    disk = _disk_text(filepath)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return disk is not None and (
        disk.removeprefix("\ufeff") == text.removeprefix("\ufeff")
    )


@dataclass
class _CachedDiagnosticEntry:
    """Per-URI cached diagnostic result.

    ``deep_of_text`` is False when the Ivy run behind ``deep_diagnostics`` may
    have read another text than the entry's: Ivy reads the disk.
    ``deep_before_index`` is True when they were stored while the server had no
    index: no list of its own has told yet which includes are missing.
    """

    result_id: str
    source_hash: str
    diagnostics: List[lsp.Diagnostic]
    deep_diagnostics: Optional[List[lsp.Diagnostic]] = None
    deep_of_text: bool = True
    deep_before_index: bool = False


class DiagnosticCache:
    """Thread-safe per-URI cache of the diagnostics last made for each document.

    Stores fast diagnostics and deep diagnostics (ivy_check) separately. LSP
    3.17 pull requests and pushes both read it. An entry's ``result_id`` is a
    key over the text's hash, the fast list and the deep list: it changes
    whenever any of them changes, and the same text with the same diagnostics
    gets the same id on every store and in every server. An id names what is
    stored, so a pull client is answered "unchanged" when nothing stored for
    the document changed since its last pull in the same diagnostic mode; a file
    that changed on disk with nothing stored anew still reads as unchanged. No
    deep check stored and a deep check that found nothing give different ids.

    The diagnostic mode filters a pull's answer and a push, never an entry. An
    entry keeps what the deep list repeats of the fast one; the merged list
    leaves it out (``without_repeats``).

    ``included_errors`` holds what the documents' lists report in the files they
    include. It is no entry: an included file that is not open has none.
    """

    def __init__(self) -> None:
        """Initialize an empty diagnostic cache."""
        self._lock = Lock()
        self._entries: Dict[str, _CachedDiagnosticEntry] = {}
        self.included_errors = IncludedFileErrors()
        # Each running watch of a document's saves: its URI, and the texts so far.
        # No lock guards them, and each comes and goes in one step: Python can
        # collect a verify that nothing waits for any more on a thread that holds
        # the lock, and its watch ends there.
        self._save_watches: Dict[int, Tuple[str, Set[str]]] = {}
        # The full lists are numbered as they are begun; for each document, the
        # latest number that a list shown for it was parsed after.
        self._list_numbers = itertools.count(1)
        self._shown_lists: Dict[str, int] = {}
        # For each document, the latest number of a shown list that was made from
        # the index's own parse. The index's parses only get newer, so of two such
        # lists the one begun later has the same parse or a later one.
        self._shown_index_lists: Dict[str, int] = {}
        # Each document's list whose parse lost the parser lock, being retried, and
        # the highest number of such a list.
        self.list_retries: Dict[str, asyncio.Task] = {}
        self._lost_lists: Dict[str, int] = {}
        # The number of the last look at the folders that found one changed.
        self._looked = 0
        # The check of each document's list that was parsed before that look.
        self.include_checks: Dict[str, asyncio.Task] = {}

    def begin_list(self) -> int:
        """Return the number of a full list that is begun now.

        A list that parses the text takes its number before that parse. So of two
        such lists of one text, the one with the higher number has seen every change
        that came before the other was begun. A list made from the index's own
        parse takes its number after that parse.
        """
        return next(self._list_numbers)

    def note_look(self) -> None:
        """Record that a look at the workspace's folders found one changed.

        A list whose parse is begun later reads the includes as that look found them,
        or a later look finds that they moved again.
        """
        self._looked = self.begin_list()

    def is_parsed_before_look(self, parsed_after: Optional[int]) -> bool:
        """Return whether a list's parse can be older than the last look.

        Such a list can have read an include that was gone, or there, for a moment
        only, and no later look tells of it. A list's own number does not tell this
        of one made from the index's parse, which can be older than the number.

        Args:
            parsed_after: A number taken before the parse was made; None when it is
                not known when that was.

        Returns:
            True when a look found a folder changed since that number, or since the
            server's start for None.
        """
        return (parsed_after or 0) < self._looked

    def later_list_is_shown(
        self, uri: str, begun: int, of_the_index: bool = False
    ) -> bool:
        """Return whether a list of *uri* known to be parsed later was shown.

        Args:
            uri: The document's URI.
            begun: The number of the list that asks.
            of_the_index: Whether it was made from the index's own parse.

        Returns:
            True when a shown list was parsed after a number higher than *begun*.
            True also when the asking list and a shown one are both of the index's
            own parses, and the shown one was begun later.
        """
        if of_the_index and begun < self._shown_index_lists.get(uri, 0):
            return True
        return begun < self._shown_lists.get(uri, 0)

    def note_shown_list(self, uri: str, parsed_after: int) -> None:
        """Record that a list of *uri* parsed after the number *parsed_after* is shown.

        Args:
            uri: The document's URI.
            parsed_after: A number taken before the list's parse was made.
        """
        self._shown_lists[uri] = max(parsed_after, self._shown_lists.get(uri, 0))

    def note_shown_index_list(self, uri: str, begun: int) -> None:
        """Record that list *begun* of *uri*, of the index's own parse, is shown.

        Args:
            uri: The document's URI.
            begun: The list's number.
        """
        self._shown_index_lists[uri] = begun

    def note_lost_list(self, uri: str, begun: int) -> int:
        """Record that the parse of list *begun* of *uri* lost the parser lock.

        Of two such lists the older one can lose the lock last, and a list parsed
        after it alone can lack the change that the newer one was begun for.

        Args:
            uri: The document's URI.
            begun: The list's number.

        Returns:
            The highest number of a list of *uri* that lost the lock.
        """
        self._lost_lists[uri] = max(begun, self._lost_lists.get(uri, 0))
        return self._lost_lists[uri]

    @staticmethod
    def _hash(source: str) -> str:
        return hashlib.sha256(source.encode()).hexdigest()[:16]

    @classmethod
    def _content_key(
        cls,
        source_hash: str,
        diags: List[lsp.Diagnostic],
        deep: Optional[List[lsp.Diagnostic]],
    ) -> str:
        # The wire form, with sorted keys, so equal diagnostics give equal text
        # whatever order a ``data`` dict was built in. A ``data`` value JSON
        # cannot write is keyed by its repr: every push stores first, and a
        # store that raised would cost the push.
        content = {
            "source": source_hash,
            "fast": _CONVERTER.unstructure(diags),
            "deep": None if deep is None else _CONVERTER.unstructure(deep),
        }
        return cls._hash(json.dumps(content, sort_keys=True, default=repr))

    def result_id_for(self, source: str, diags: List[lsp.Diagnostic]) -> str:
        """Return the id an entry for *source* holding only *diags* would have.

        Lets a caller answer with diagnostics it does not store, under the id
        the cache would give them.

        Args:
            source: The text the diagnostics were made from.
            diags: The fast diagnostics, with no deep check stored.

        Returns:
            The result id.
        """
        return self._content_key(self._hash(source), diags, None)

    def update_fast(self, uri: str, source: str, diags: List[lsp.Diagnostic]) -> str:
        """Update fast diagnostics for *uri*.  Returns the new ``result_id``.

        The deep diagnostics of the same text stay, but for a missing include
        that the new fast list no longer reports.
        """
        h = self._hash(source)
        with self._lock:
            existing = self._entries.get(uri)
            # Preserve deep diagnostics if source hasn't changed
            deep, of_text, before_index = None, True, False
            if existing and existing.source_hash == h:
                deep, of_text = existing.deep_diagnostics, existing.deep_of_text
                before_index = existing.deep_before_index
            if existing and deep:
                deep = without_found_includes(existing.diagnostics, diags, deep)
            rid = self._content_key(h, diags, deep)
            self._entries[uri] = _CachedDiagnosticEntry(
                rid, h, diags, deep, of_text, before_index
            )
            return rid

    def update_deep(
        self,
        uri: str,
        deep: List[lsp.Diagnostic],
        of_text: bool = True,
        before_index: bool = False,
    ) -> Optional[str]:
        """Update deep diagnostics overlay.  Returns new ``result_id`` or ``None``.

        *of_text* is False when the Ivy run may have read another text than the
        entry's. Such a list goes when the document is saved
        (``drop_deep_of_another_text``). *before_index* is True while the server has
        no index.
        """
        with self._lock:
            e = self._entries.get(uri)
            if e is None:
                return None
            e.deep_diagnostics = deep
            e.deep_of_text = of_text
            e.deep_before_index = before_index
            e.result_id = self._content_key(e.source_hash, e.diagnostics, deep)
            return e.result_id

    def drop_deep_of_another_text(self, uri: str) -> bool:
        """Drop the deep diagnostics whose run may have read another text.

        Called when the document is saved: the text Ivy read is then gone from
        the disk too. A run that read the entry's own text keeps its list.

        Args:
            uri: The document's URI.

        Returns:
            Whether there was such a list; the entry's ``result_id`` then
            changed.
        """
        with self._lock:
            e = self._entries.get(uri)
            if e is None or e.deep_of_text:
                return False
            e.deep_diagnostics, e.deep_of_text = None, True
            e.result_id = self._content_key(e.source_hash, e.diagnostics, None)
            return True

    @contextlib.contextmanager
    def watch_saves(self, uri: str) -> Iterator[Set[str]]:
        """Collect the texts a document is saved with while the block runs.

        Ivy reads the disk, so a run beside a save of another text may have read
        either one.

        Args:
            uri: The document's URI.

        Yields:
            The texts, empty at first and filled by ``note_save``.
        """
        texts: Set[str] = set()
        self._save_watches[id(texts)] = (uri, texts)
        try:
            yield texts
        finally:
            del self._save_watches[id(texts)]

    def note_save(self, uri: str, text: str) -> None:
        """Tell each running watch of *uri* that it was saved with *text*.

        Args:
            uri: The document's URI.
            text: The text the document held at the save.
        """
        for watched, texts in list(self._save_watches.values()):
            if watched == uri:
                texts.add(text)

    def get(self, uri: str) -> Optional[_CachedDiagnosticEntry]:
        """Return the cached entry for *uri*, or ``None``."""
        with self._lock:
            return self._entries.get(uri)

    @staticmethod
    def _merged(e: _CachedDiagnosticEntry) -> Tuple[str, List[lsp.Diagnostic]]:
        merged = list(e.diagnostics)
        if e.deep_diagnostics:
            merged.extend(without_repeats(e.diagnostics, e.deep_diagnostics))
        return (e.result_id, merged)

    def get_merged(self, uri: str) -> Optional[Tuple[str, List[lsp.Diagnostic]]]:
        """Return ``(result_id, fast + deep diagnostics)`` or ``None``.

        A deep diagnostic that repeats a fast one is left out.
        """
        with self._lock:
            e = self._entries.get(uri)
            return None if e is None else self._merged(e)

    def get_merged_for_text(
        self, uri: str, source: str
    ) -> Optional[Tuple[str, List[lsp.Diagnostic]]]:
        """Return what is stored for *uri* when it was made from *source*.

        Args:
            uri: The document's URI.
            source: The text the caller holds for it.

        Returns:
            What ``get_merged`` returns when the entry's text is *source*;
            None when there is no entry or it holds another text.
        """
        h = self._hash(source)
        with self._lock:
            e = self._entries.get(uri)
            if e is None or e.source_hash != h:
                return None
            return self._merged(e)

    def invalidate(self, uri: str) -> None:
        """Remove cached entry for *uri*."""
        with self._lock:
            self._entries.pop(uri, None)


def _sent_id(stored_id: str, mode: DiagnosticMode) -> str:
    """Return the result id a pull's answer carries.

    The answer holds what *mode* shows of the diagnostics stored under
    *stored_id*, so its id names both, and a client that holds an answer given in
    another mode is sent the list anew, not told "unchanged". Strict shows the
    whole list and answers under the stored id itself.

    Args:
        stored_id: The cache's id for the unfiltered diagnostics.
        mode: The mode the answer is filtered by.

    Returns:
        The id to send, and to compare a client's previous id with.
    """
    return stored_id if mode is STRICT_MODE else f"{stored_id}-{mode.name}"


def without_includes_found_now(
    server: Any, uri: str, source: str, ivys: List[lsp.Diagnostic]
) -> List[lsp.Diagnostic]:
    """Return Ivy's diagnostics but the missing includes that the index finds.

    For an Ivy run that may have missed a file which was there. It does not matter
    whether the server reported the include missing before.

    Args:
        server: The language server.
        uri: The document's URI.
        source: The document's text.
        ivys: The diagnostics the Ivy run gave the document.

    Returns:
        A new list, in the order of *ivys*; *ivys* itself while there is no index,
        as nothing then tells what is found.
    """
    indexer = server.indexer
    if indexer is None:
        return ivys
    every, missing = (
        [
            diagnostic.to_lsp()
            for diagnostic in check_unresolved_includes_raw(
                source, uri_to_path(uri), resolve_callback=resolve
            )
        ]
        for resolve in (lambda *_: None, indexer.resolver.resolve)
    )
    return without_found_includes(every, missing, ivys)


def store_and_ask_for_pull(
    server: Any,
    uri: str,
    source: str,
    fast: Optional[List[lsp.Diagnostic]] = None,
    deep: Optional[List[lsp.Diagnostic]] = None,
    deep_of_text: bool = True,
) -> bool:
    """Store a document's diagnostics, and ask for a new pull when they changed.

    A client that pulls diagnostics reads what is stored, but asks for a
    document again only on its own events: when a store changes the entry's
    result id, the server is asked once to have the client pull again.

    A missing include that Ivy reported before there was an index stays until the
    first fast list stored with one: it then goes when the index finds the file.

    Args:
        server: The language server.
        uri: The document's URI.
        source: The text the fast diagnostics were made from.
        fast: The fast diagnostics to store, or None to keep the stored ones.
        deep: The deep diagnostics to store over the entry, or None to keep
            the stored ones. With no entry for *uri* nothing is stored.
        deep_of_text: Whether the Ivy run behind *deep* read the document's
            text. A list of a run that may have read another text goes when
            the document is saved.

    Returns:
        Whether the entry's result id changed.
    """
    cache = server.diagnostic_cache
    entry = cache.get(uri)
    before = None if entry is None else entry.result_id
    after = before
    if fast is not None:
        after = cache.update_fast(uri, source, fast)
        entry = cache.get(uri)
        if deep is None and entry is not None and entry.deep_before_index:
            deep, deep_of_text = entry.deep_diagnostics, entry.deep_of_text
            if deep is not None:
                deep = without_includes_found_now(server, uri, source, deep)
    if deep is not None:
        after = cache.update_deep(uri, deep, deep_of_text, server.indexer is None)
    if after == before:
        return False
    server.ask_for_new_pull()
    return True


def _publish_cached(
    server: Any, uri: str, version: Any, fallback: List[lsp.Diagnostic]
) -> None:
    """Publish what the diagnostic cache holds for *uri*: fast and deep together.

    After a save two things land in either order, the save's deep
    diagnostics and the republish that follows its includer pass. Each
    updates its own half of the cache entry and publishes through here, so
    whichever lands last leaves the document with the refreshed fast list
    and the deep diagnostics, never with a list one of them captured
    earlier. Every full list is published through here too
    (``publish_list``): what Ivy said of the same text stays shown, as a pull
    shows it. The list sent at once at an edit holds the structural checks
    alone.

    Args:
        server: The language server.
        uri: The document's URI.
        version: The document version the diagnostics belong to.
        fallback: What to publish when the cache holds no entry for *uri*.
    """
    merged = server.diagnostic_cache.get_merged(uri)
    server.text_document_publish_diagnostics(
        lsp.PublishDiagnosticsParams(
            uri=uri,
            version=version,
            diagnostics=fallback if merged is None else merged[1],
        )
    )


def publish_list(
    server: Any,
    uri: str,
    source: str,
    version: Any,
    diags: List[lsp.Diagnostic],
    begun: int,
    parsed_after: Optional[int] = None,
    deep: Optional[List[lsp.Diagnostic]] = None,
    deep_of_text: bool = True,
) -> bool:
    """Store and show a document's full list, unless one known to be newer is shown.

    Every full list of an open document goes through here: an open's, a save's, a
    settled edit's, a verify's, a refresh's, and one made again because another file
    changed. Two of them can be made at once, and the older one can be ready last.
    The caller has made sure that *source* is still the document's text.

    A shown list whose parse can be older than the last look at the folders is then
    compared with the disk in the background, and made again when the includes that it
    reports missing are not those missing now (``_check_after_look``).

    Args:
        server: The language server.
        uri: The document's URI.
        source: The text the list was made from.
        version: The document version it belongs to.
        diags: The list, without what Ivy said.
        begun: The number ``DiagnosticCache.begin_list`` gave the list.
        parsed_after: A number taken before the list's parse was made: *begun* for
            a list that parsed the text itself. Any other value says that the list
            is made from the index's own parse. None says so too, and that it is not
            known when the index made the parse: such a list keeps no list away but
            an older one of the index's own parses.
        deep: What Ivy said of the text, or None to keep what is stored. It is
            stored and shown also when *diags* is not.
        deep_of_text: Whether that Ivy run read the document's text.

    Returns:
        Whether *diags* is shown.
    """
    cache = server.diagnostic_cache
    of_the_index = parsed_after != begun
    shown = not cache.later_list_is_shown(uri, begun, of_the_index)
    if shown:
        if of_the_index:
            cache.note_shown_index_list(uri, begun)
        if parsed_after is not None:
            cache.note_shown_list(uri, parsed_after)
    elif deep is None:
        return False
    else:
        # The shown list may have found an include that this one still lacks.
        entry = cache.get(uri)
        if entry is not None:
            deep = without_found_includes(diags, entry.diagnostics, deep)
    fast = diags if shown else None
    store_and_ask_for_pull(server, uri, source, fast, deep, deep_of_text)
    _publish_cached(server, uri, version, diags)
    if shown:
        publish_included_errors(server, uri, diags)
        _check_after_look(server, uri, parsed_after)
    return shown


def _check_after_look(server: Any, uri: str, parsed_after: Optional[int]) -> None:
    """Start the check of an open document's list that the last look can have missed.

    Args:
        server: The language server.
        uri: The document's URI. Its list is stored.
        parsed_after: As ``DiagnosticCache.is_parsed_before_look`` takes it.
    """
    cache = server.diagnostic_cache
    if cache.is_parsed_before_look(parsed_after) and is_open(server, uri):
        _register_task(cache.include_checks, uri, _mend_missing_includes(server, [uri]))


async def _make_list(
    server: Any, doc: Any, parse_result: Any, parsed_after: Optional[int]
) -> None:
    """Make an open document's list, and publish it, as ``make_list_again`` says.

    Raises:
        TimeoutError: The parse of the text lost the parser lock.
    """
    uri, source, version = doc.uri, doc.source or "", doc.version
    begun = server.diagnostic_cache.begin_list()
    if parse_result is None:
        parsed_after = begun
    diags = await asyncio.get_running_loop().run_in_executor(
        None,
        compute_diagnostics,
        None if parse_result is not None else server.parser,
        source,
        path_as_written(uri),
        server.indexer,
        getattr(server, "semantic_model", None),
        parse_result,
    )
    if _is_still(server, doc, version):
        publish_list(server, uri, source, version, diags, begun, parsed_after)


def _misses_other_includes(
    server: Any, uri: str, source: str, listed: List[lsp.Diagnostic]
) -> bool:
    """Return whether a list reports other includes missing than are missing now.

    An include of an included file counts when the list reports it and it is found now;
    one that is missing there now and is not reported is not looked for.

    Args:
        server: The language server.
        uri: The document's URI.
        source: The text the list was made from.
        listed: The list, without what Ivy said.
    """
    resolve = server.indexer.resolver.resolve
    for diagnostic in listed:
        places = diagnostic.related_information or ()
        said = [(uri, diagnostic.message)]
        said.extend((place.location.uri, place.message) for place in places)
        for address, message in said:
            missing = _IVY_MISSING_INCLUDE.fullmatch(message)
            if missing is not None:
                file = os.path.realpath(uri_to_path(address))
                if resolve(missing[1], file) is not None:
                    return True
    codes = ("ivy.include.nearMiss", "ivy.module.unresolvedInclude")
    path = os.path.realpath(uri_to_path(uri))
    now = check_unresolved_includes_raw(source, path, resolve)
    return {
        (d.range.start.line, d.range.start.character) for d in listed if d.code in codes
    } != {(d.line, d.character) for d in now}


async def _mend_missing_includes(
    server: Any, uris: Optional[Iterable[str]] = None
) -> None:
    """Make the open documents' lists again that report the wrong includes missing.

    For a look at the folders. An include that went and returned, or came and went,
    while a list was made leaves the same files, so no pass reads the document again.
    Each stored list is compared with the disk, which parses nothing. A list that is
    still being made is not seen here: it is checked as it is stored
    (``_check_after_look``).

    Args:
        server: The language server.
        uris: The documents to look at; None for every open one.
    """
    cache, listed = server.diagnostic_cache, []
    for doc in server.workspace.text_documents.values():
        source, entry = doc.source or "", cache.get(doc.uri)
        if (uris is None or doc.uri in uris) and (
            entry is not None and cache.get_merged_for_text(doc.uri, source)
        ):
            listed.append((doc, doc.version, source, entry.diagnostics))
    if not listed or server.indexer is None:
        return

    def find_wrong() -> List[Tuple[Any, Any]]:
        return [
            (doc, version)
            for doc, version, source, diags in listed
            if _misses_other_includes(server, doc.uri, source, diags)
        ]

    try:
        wrong = await asyncio.get_running_loop().run_in_executor(None, find_wrong)
    except Exception:
        logger.warning("The check of the missing includes failed", exc_info=True)
        return
    for doc, version in wrong:
        # An edit or an open since brings its own list.
        if _is_still(server, doc, version):
            await make_list_again(server, doc)


def _is_still(server: Any, doc: Any, version: Any) -> bool:
    """Return whether the document *doc* is open, and at its version *version*."""
    documents = server.workspace.text_documents.values()
    return doc.version == version and any(each is doc for each in documents)


async def make_list_again(
    server: Any,
    doc: Any,
    parse_result: Any = None,
    parsed_after: Optional[int] = None,
) -> None:
    """Make an open document's list again, and publish it.

    The list is dropped when the document was edited or closed while it was
    made. It is dropped too when a list that was parsed later is shown. A failure
    is logged. A parse that loses the parser lock is tried again in the background.

    Args:
        server: The language server.
        doc: The document.
        parse_result: The index's parse of its text. None parses the text,
            which waits for the parser lock.
        parsed_after: A list number taken before the index made that parse;
            None when that is not known.
    """
    version, begun = doc.version, server.diagnostic_cache.begin_list()
    try:
        await _make_list(server, doc, parse_result, parsed_after)
    except TimeoutError as exc:
        _retry_list_later(server, doc, version, begun, exc)
    except Exception:
        logger.warning("Republishing diagnostics failed for %s", doc.uri, exc_info=True)


def _retry_list_later(
    server: Any, doc: Any, version: Any, begun: int, lost: TimeoutError
) -> None:
    """Start the retries of a list whose parse lost the parser lock.

    None starts when the document was edited or closed since: the retries of the
    newer text's list would be stopped by it. The retries that start take the place
    of those that run, and bring a list parsed after every one that was lost.

    Args:
        server: The language server.
        doc: The document.
        version: Its version, of which the list was to be made.
        begun: A list number taken before that parse.
        lost: What the parse raised.
    """
    if not _is_still(server, doc, version):
        return
    logger.warning(
        "The parse of %s for its diagnostics lost the parser lock (%s); "
        "retrying in the background",
        doc.uri,
        lost,
    )
    _register_task(
        server.diagnostic_cache.list_retries,
        doc.uri,
        _retry_list(
            server,
            doc,
            version,
            server.diagnostic_cache.note_lost_list(doc.uri, begun),
        ),
    )


async def _retry_list(server: Any, doc: Any, version: Any, begun: int) -> None:
    """Make a list whose parse lost the parser lock, after each of the retry delays.

    It stops once the document was edited or closed, and once a list that was parsed
    after the lost one is shown.
    """
    for delay in _REINDEX_RETRY_DELAYS_S:
        await asyncio.sleep(delay)
        if not _is_still(server, doc, version):
            return
        if server.diagnostic_cache.later_list_is_shown(doc.uri, begun):
            return
        try:
            await _make_list(server, doc, None, None)
            return
        except TimeoutError:
            continue
        except Exception:
            logger.warning(
                "Republishing diagnostics failed for %s", doc.uri, exc_info=True
            )
            return
    logger.warning(
        "The diagnostics of %s stay as they are after %d retries: "
        "the parser lock stayed busy",
        doc.uri,
        len(_REINDEX_RETRY_DELAYS_S),
    )


def _last_line(text: str) -> int:
    """Return the last line of *text*, from 0."""
    return max(0, len(text.splitlines()) - 1)


def _last_line_of_file(filepath: str) -> Optional[int]:
    """Return the last line of *filepath*, from 1; None when it cannot be read."""
    text = _disk_text(filepath)
    return None if text is None else _last_line(text) + 1


def _include_that_reaches(
    files: Set[str], source: str, filepath: Optional[str], indexer: Any
) -> Optional[int]:
    """Return the offset of *source*'s first include that reads one of *files*.

    An include reads a file when it names it, or when it reaches it by the index's
    include graph.
    """
    modules = {os.path.splitext(os.path.basename(path))[0] for path in files}
    resolver = getattr(indexer, "resolver", None)
    graph = getattr(indexer, "include_graph", None)
    for match in INCLUDE_RE.finditer(mask_non_code(source)):
        reaches = match.group(1) in modules
        if not reaches and resolver is not None and graph is not None:
            path = resolver.resolve(match.group(1), filepath)
            reaches = bool(path) and not files.isdisjoint(
                graph.get_transitive_includes(path)
            )
        if reaches:
            return match.start(1)
    return None


def _include_line(
    included: str, source: str, filepath: Optional[str], indexer: Any
) -> int:
    """Return the line of *source*'s include that reads the file *included*, from 0.

    The first line when there is none.
    """
    offset = _include_that_reaches({included}, source, filepath, indexer)
    return 0 if offset is None else offset_to_position(offset, source).line


def _convert_error_to_diagnostic(
    error: Any, source: str, filepath: Optional[str] = None, indexer: Any = None
) -> lsp.Diagnostic:
    """Convert a single Ivy parse error to an LSP Diagnostic.

    Handles four error representations:
    - Error objects with ``.msg`` and ``.lineno`` attributes (IvyError),
      whose location names a file
    - Ivy's ``ParseError`` (or a bare tuple) with ``.args`` shaped
      ``(line, token, message)``, where *line* is a plain int.
      ``(None, None, message)`` (end of input) is placed at the last line
      of *source*.
    - Raw parser tuples ``(symbol_name, loc1, loc2, ...)``, with the line
      taken from the first location
    - Generic fallback: ``str(error)``

    An error is placed at its line when it was raised in *filepath* (or names
    no file). One raised in an included file is placed at the include in
    *source* that reaches that file, or at the first line when none is known to.
    Its message names the file and the line there, and its related information
    points there with the error's own words.

    Args:
        error: One entry of the parse result's ``errors``.
        source: The document's text.
        filepath: The document's path, to tell its own errors from an
            included file's.
        indexer: The workspace's index, whose include graph tells which
            include of *source* reaches a file that *source* does not name.

    Returns:
        The diagnostic, with source ``ivy`` and severity Error.
    """
    from ivy_lsp.infra.utils.ivy_output import format_ivy_error

    line = 0
    message = str(error)
    related: List[RelatedLocation] = []

    # The error's line in its file, from 1; None when it gives none.
    location = getattr(error, "lineno", None)
    number = getattr(location, "line", None)
    err_file = getattr(error, "filename", None) or getattr(location, "filename", None)

    # Ivy's ParseError(lineno, token, message): .lineno is a plain int (or
    # None at end of input) and str() prints the args tuple.
    args = error if isinstance(error, tuple) else getattr(error, "args", None)
    is_parse_error = (
        not hasattr(error, "msg")
        and isinstance(args, tuple)
        and len(args) == 3
        and (args[0] is None or isinstance(args[0], int))
        and isinstance(args[2], str)
    )

    if hasattr(error, "msg"):
        message = error.msg
    elif is_parse_error:
        message = format_ivy_error(error, with_location=False)
        number = args[0]
        if number is None:
            line = _last_line(source)
    elif isinstance(error, tuple) and len(error) >= 1 and isinstance(error[0], str):
        # Raw parser tuples: (symbol_name, loc1, loc2, ...)
        message = format_ivy_error(error)
        # Use the first location with a valid line number
        for loc in error[1:]:
            if isinstance(loc, tuple) and len(loc) >= 2:
                if isinstance(loc[1], int) and loc[1] > 0:
                    line = loc[1] - 1
                    break

    if not isinstance(number, int) or number <= 0:
        number = None
    if err_file and (
        filepath is None
        or os.path.realpath(str(err_file)) != os.path.realpath(filepath)
    ):
        included = str(err_file)
        if number is None and is_parse_error:
            number = _last_line_of_file(included)
        known_as = included if filepath is None else spelled_like(included, filepath)
        related = [
            RelatedLocation(
                known_as, 0 if number is None else number - 1, None, message
            )
        ]
        place = "" if number is None else f" on line {number}"
        message = f"The included file {os.path.basename(included)} has an error{place}."
        line = _include_line(included, source, filepath, indexer)
    elif number is not None:
        line = number - 1

    return IvyDiagnostic(
        code="ivy.syntax.unexpectedToken",
        message=message,
        line=line,
        severity=lsp.DiagnosticSeverity.Error,
        source="ivy",
        related=related,
    ).to_lsp()


def convert_errors(
    errors: Iterable[Any],
    source: str,
    filepath: Optional[str] = None,
    indexer: Any = None,
) -> List[lsp.Diagnostic]:
    """Convert a parse's errors to LSP Diagnostics, one for each included file.

    Args:
        errors: The parse result's ``errors``.
        source: The document's text.
        filepath: The document's path.
        indexer: The workspace's index.

    Returns:
        A diagnostic for each error of the document's own, and one for all the
        errors of one included file. That one names the first and points at
        each.
    """
    diagnostics: List[lsp.Diagnostic] = []
    of_file: Dict[str, List[lsp.DiagnosticRelatedInformation]] = {}
    for error in errors:
        diagnostic = _convert_error_to_diagnostic(error, source, filepath, indexer)
        if diagnostic.related_information:
            included = diagnostic.related_information[0].location.uri
            if included in of_file:
                of_file[included].extend(diagnostic.related_information)
                continue
            of_file[included] = diagnostic.related_information = list(
                diagnostic.related_information
            )
        diagnostics.append(diagnostic)
    return diagnostics


def register(server) -> Callable[[], Optional["concurrent.futures.Future[None]"]]:
    """Register diagnostic handlers for didOpen, didChange, didSave, and didClose.

    Returns:
        The entry the server calls from its set-up thread once set-up has
        ended: it publishes again, in full, the documents whose diagnostics
        were made while set-up ran.
    """
    _debounce_tasks: Dict[str, asyncio.Task] = {}
    _deep_tasks: Dict[str, asyncio.Task] = {}
    _reindex_locks: Dict[str, asyncio.Lock] = {}
    _reindex_retries: Dict[str, asyncio.Task] = {}
    # Each background pass over includers until its task ends, however it ends.
    # The value is the file whose includers the task finds by name, None for a
    # task that does any other work.
    _includer_passes: Dict[asyncio.Task, Optional[str]] = {}
    # How many opens and saves of each file run, from before their re-index until
    # their publish: one whose re-index landed starts the includer pass as it ends.
    _events_running: Counter[str] = Counter()
    # The files whose includers are owed a pass: an event's re-index of the file
    # failed or did not find it unchanged, and no pass over its includers has
    # completed since. Such a re-index may have taken the direct includers'
    # parses out of the index, so a later event that re-indexes the file and
    # finds it unchanged does not skip the pass that puts them back. An open
    # that re-indexes nothing (``_publish_unchanged_open``) starts no pass.
    _includers_owed: Set[str] = set()
    # The files that have just appeared and whose includers are owed a pass by
    # name (``_arrival_includer_pass``). The include graph may know none of these
    # includers, so only a completed pass by name ends this. The mark is made
    # under the file's re-index lock, so an older pass that ends cannot take it.
    _includers_owed_by_name: Set[str] = set()
    # For each file, the index clock reading noted before its last analysis by
    # an open or a save whose buffer was the content the index holds.
    _analysed_at: Dict[str, int] = {}
    # The documents an open, change or save marked while set-up ran, in the
    # order they were marked, and the event loop those events came in on.
    _set_up_marks: Dict[str, None] = {}
    _set_up_loop: Optional[asyncio.AbstractEventLoop] = None
    # Each closed document's re-read of its disk text.
    _disk_rereads: Dict[str, asyncio.Task] = {}
    # What open documents reported in a file when it went and was cleared in the
    # editor, until it is shown there again or they report something else.
    _cleared_errors: Dict[str, List[lsp.Diagnostic]] = {}
    # Each document's change analyses while they run in workers. Cancelling a
    # change job cannot stop its worker, and a newer change's analysis can start
    # before an older one ends, so a close waits for every one of them.
    _change_analyses: Dict[str, Set[asyncio.Future[Any]]] = {}

    def _run_in_worker(
        loop: asyncio.AbstractEventLoop, fn: Callable[..., Any], *args: Any
    ) -> "asyncio.Future[Any]":
        """Run *fn* in the loop's default executor under a copy of the caller's context.

        The server gives its loop a context-copying default executor at
        ``initialize`` (``use_context_copying_default_executor``), so the
        event's call id reaches the worker thread and the records a job writes
        there can be joined to the notification that caused them.
        """
        return loop.run_in_executor(None, fn, *args)

    def _record_superseded(filepath: str, generation: Optional[int], step: str) -> None:
        """Record that an event or one of its passes stopped at *step*."""
        log_phase(
            logger,
            category=LogCategory.DIAGNOSTIC,
            phase="superseded",
            message="Document event superseded",
            data={"filepath": filepath, "generation": generation, "step": step},
        )

    def _get_semantic_model():
        return getattr(server, "semantic_model", None)

    def _run_pipeline(
        source: str, filepath: str, trigger: str, parse_result: Any = None
    ) -> Any:
        """Run the analysis pipeline. Returns the ParseResult (or None).

        A *parse_result* of *source* the caller holds is handed to Tier 2,
        which then does not parse.
        """
        pipeline = getattr(server, "analysis_pipeline", None)
        if pipeline:
            try:
                return pipeline.analyze(
                    source, filepath, trigger, parse_result=parse_result
                )
            except Exception:
                logger.warning(
                    "Pipeline analysis failed for %s", filepath, exc_info=True
                )
        return None

    async def _reindex_own_file(
        loop: asyncio.AbstractEventLoop,
        filepath: str,
        generation: int,
        arrived: bool = False,
    ) -> _OwnFile:
        """Re-register a .ivy file in the workspace index before diagnostics run.

        Ensures newly-created files the index has not yet walked are present
        in the symbol table, include graph, and requirement graph before
        ``compute_diagnostics`` queries them. Only the event's own file is
        re-indexed here; the files that include it follow after the publish
        (``_includer_pass``). The per-filepath lock serializes the re-index
        sequences of one file, and an event that reaches the lock after a
        newer one has arrived is dropped without having started. When the file
        has just become a workspace file (*arrived*), its includers are owed a
        pass by name from here on, even when the event is dropped.

        Note: the re-index reads source from disk. For LSP clients
        that publish didOpen / didSave while the buffer is dirty relative to
        disk, the indexer snapshots an older source than ``compute_diagnostics``
        sees; this is a pre-existing asymmetry tracked separately.
        """
        async with _reindex_lock(filepath):
            if arrived:
                _includers_owed_by_name.add(filepath)
            if not server.indexer.is_current_generation(filepath, generation):
                return _OwnFile.SUPERSEDED
            try:
                result = await _run_in_worker(
                    loop, server.indexer.reindex_own_file, filepath, generation
                )
            except TimeoutError as exc:
                # The parser lock stayed busy for ``lock_timeout``; publishing goes on,
                # and the re-index is retried in the background instead of being
                # dropped.
                logger.warning(
                    "re-index of %s lost the parser lock (%s); "
                    "retrying in the background",
                    filepath,
                    exc,
                )
                _includers_owed.add(filepath)
                _register_task(
                    _reindex_retries, filepath, _retry_reindex(filepath, generation)
                )
                return _OwnFile.FAILED
            except Exception:
                logger.warning("re-index failed for %s", filepath, exc_info=True)
                _includers_owed.add(filepath)
                return _OwnFile.FAILED
        if result.superseded:
            return _OwnFile.SUPERSEDED
        if not result.unchanged:
            _includers_owed.add(filepath)
        if filepath in _includers_owed or filepath in _includers_owed_by_name:
            return _OwnFile.LANDED
        return _OwnFile.LANDED_UNCHANGED

    def _reindex_lock(filepath: str) -> asyncio.Lock:
        """The per-file lock that serializes this file's re-index sequences."""
        lock = _reindex_locks.get(filepath)
        if lock is None:
            lock = asyncio.Lock()
            _reindex_locks[filepath] = lock
        return lock

    async def _republish(
        paths: Iterable[str], written: Iterable[str] = (), pass_begun: int = 0
    ) -> None:
        """Publish diagnostics again for the open documents among *paths*.

        A document is republished only when its buffer is the content its file was
        re-indexed from: the cached parse then serves and no parser lock is taken.
        One document that fails is logged and the others go on.

        Args:
            paths: The files.
            written: Those of them that a pass has just parsed.
            pass_begun: The list number taken before that pass parsed them.
        """
        wanted, parsed = set(paths), set(written)
        for doc in list(server.workspace.text_documents.values()):
            filepath = uri_to_path(doc.uri)
            if filepath in wanted:
                parse_result = server.indexer.indexed_parse(filepath, doc.source or "")
                if parse_result is not None:
                    parsed_after = pass_begun if filepath in parsed else None
                    await make_list_again(server, doc, parse_result, parsed_after)

    async def _show_or_make_again(
        uri: str, source: str, version: Any, diags: List[lsp.Diagnostic], begun: int
    ) -> None:
        """Show the list of an open, a save or a settled edit, which it parsed itself.

        When a list parsed later is shown, this one may still know more: that one
        can have been made before the event's analysis reached the semantic model.
        So the list is then made again, from the disk and the model as they are now.
        """
        if not publish_list(server, uri, source, version, diags, begun, begun):
            await make_list_again(server, server.workspace.get_text_document(uri))

    async def _make_lists_again(
        read: Set[str],
        reporting: Iterable[str] = (),
        overtaken: Callable[[], bool] = lambda: False,
    ) -> None:
        """Make the open documents' lists again that other files put out of date.

        A document whose text is not its file's gets no list from the index's own
        parses, so its text is parsed again when it includes one of the files. That
        is one parse for each such document, on a worker thread. The text of an edit
        does not start it; a file that the edit's look at the folders finds added or
        gone does.

        Args:
            read: The files that the index has read, or found gone.
            reporting: Documents, by URI, to parse again also when their text is their
                file's, if they include one of the files.
            overtaken: Asked before each document: whether newer work makes the
                lists that remain, so that this one stops.
        """
        indexer = server.indexer
        reporting = set(reporting)
        for doc in list(server.workspace.text_documents.values()):
            if overtaken():
                return
            filepath, source = uri_to_path(doc.uri), doc.source or ""
            if doc.uri not in reporting and indexer.matches_indexed_content(
                filepath, source
            ):
                continue
            reached = await _run_in_worker(
                asyncio.get_running_loop(),
                _include_that_reaches,
                read,
                source,
                filepath,
                indexer,
            )
            # One closed while another was parsed costs no parse.
            if reached is not None and is_open(server, doc.uri):
                await make_list_again(server, doc)

    async def _retry_reindex(filepath: str, generation: int) -> None:
        """Retry a re-index that lost the parser lock, after each of the retry delays.

        Each attempt runs the whole dirty set: the file and everything that
        includes it. Stops at the first attempt that lands or fails for another
        reason, and logs a WARNING when every attempt lost the lock again. An
        attempt that lands publishes diagnostics again for the open documents it
        wrote. It takes the includers from the include graph, so when a pass by
        name is still owed (``_includers_owed_by_name``) and the file is still on
        disk, that pass is started next. A newer event of the same file cancels
        this task (``_publish_for_event``), and its newer generation keeps a retry
        already running in its worker thread from writing.
        """
        loop = asyncio.get_running_loop()
        retries = len(_REINDEX_RETRY_DELAYS_S)
        for attempt, delay in enumerate(_REINDEX_RETRY_DELAYS_S, start=1):
            await asyncio.sleep(delay)
            begun = server.diagnostic_cache.begin_list()
            async with _reindex_lock(filepath):
                try:
                    result = await _run_in_worker(
                        loop,
                        server.indexer.reindex_file_with_dependents,
                        filepath,
                        generation,
                    )
                except TimeoutError:
                    continue
                except Exception:
                    logger.warning(
                        "re-index retry %d/%d failed for %s",
                        attempt,
                        retries,
                        filepath,
                        exc_info=True,
                    )
                    return
            if result.superseded:
                _record_superseded(filepath, generation, "retry")
                return
            _includers_owed.discard(filepath)
            logger.info(
                "re-index of %s landed on retry %d/%d",
                filepath,
                attempt,
                retries,
            )
            if result.written:
                await _republish({filepath, *result.written}, result.written, begun)
            await _make_lists_again({filepath, *result.written})
            if _pass_by_name_due(filepath, generation):
                _start_includer_pass(filepath, generation, unchanged=False)
            return
        logger.warning(
            "re-index of %s abandoned after %d retries: the parser lock stayed busy",
            filepath,
            retries,
        )

    async def _includer_pass(filepath: str, generation: int) -> None:
        """Re-index the files that include *filepath*, then publish again.

        Runs in the background once the event has published. A newer event of
        the same file stops the pass between two files or documents: the file is
        still owed its pass, so the newer one makes them all. A lost parser lock
        hands the whole dirty set to the retry.

        The pass can parse a hundred files and more. So the documents it does not
        serve, and those that report an error in *filepath*, are parsed before it.
        """
        loop = asyncio.get_running_loop()
        try:
            await _make_lists_again(
                {filepath},
                server.diagnostic_cache.included_errors.documents_reporting(filepath),
                lambda: not server.indexer.is_current_generation(filepath, generation),
            )
            async with _reindex_lock(filepath):
                if not server.indexer.is_current_generation(filepath, generation):
                    _record_superseded(filepath, generation, "includer pass")
                    return
                log_phase(
                    logger,
                    category=LogCategory.DIAGNOSTIC,
                    phase="includers",
                    message="Includer pass started",
                    data={"filepath": filepath, "generation": generation},
                )
                begun = server.diagnostic_cache.begin_list()
                try:
                    result = await _run_in_worker(
                        loop, server.indexer.reindex_includers, filepath, generation
                    )
                except TimeoutError as exc:
                    logger.warning(
                        "includer pass of %s lost the parser lock (%s); "
                        "retrying in the background",
                        filepath,
                        exc,
                    )
                    if server.indexer.is_current_generation(filepath, generation):
                        _register_task(
                            _reindex_retries,
                            filepath,
                            _retry_reindex(filepath, generation),
                        )
                    return
            if result.superseded:
                _record_superseded(filepath, generation, "includer pass")
                return
            _includers_owed.discard(filepath)
            log_phase(
                logger,
                category=LogCategory.DIAGNOSTIC,
                phase="includers",
                message="Includer pass completed",
                data={
                    "filepath": filepath,
                    "generation": generation,
                    "written": len(result.written),
                },
            )
            if result.written:
                await _republish({filepath, *result.written}, result.written, begun)
        except Exception:
            logger.warning("Includer pass failed for %s", filepath, exc_info=True)

    async def _skip_includer_pass(filepath: str, generation: int) -> None:
        """Publish the open documents that include *filepath* again, re-indexing none.

        Takes the place of the includer pass when the event's file holds the
        content the index had last read from it and no earlier pass is owed.
        The includers' cached parses serve, so nothing is parsed and the parser
        lock is not taken; an includer with no cached parse is not published.
        """
        try:
            log_phase(
                logger,
                category=LogCategory.DIAGNOSTIC,
                phase="includers",
                message="Includer pass skipped",
                data={
                    "filepath": filepath,
                    "generation": generation,
                    "reason": "the content is what the index last read",
                },
            )
            includers = server.indexer.include_graph.get_transitive_included_by(
                os.path.abspath(filepath)
            )
            if includers:
                await _republish(includers)
        except Exception:
            logger.warning(
                "Republishing the includers of %s failed", filepath, exc_info=True
            )

    def _start_includer_pass(
        filepath: str,
        generation: int,
        unchanged: bool,
        lists_owed: Optional[Set[str]] = None,
    ) -> asyncio.Task:
        """Start the background pass over the files that include *filepath*.

        When the event's file holds the content the index had last read from
        it, and no earlier pass is owed, the includers saw nothing new: only
        the open ones are published again. When it has just become a workspace
        file, and until such a pass has completed, the files that include it
        are found by name (``_arrival_includer_pass``).

        Args:
            filepath: The event's file.
            generation: The event's generation.
            unchanged: Whether the file held what the index had last read.
            lists_owed: What ``_arrival_includer_pass`` takes.

        Returns:
            The pass's task.
        """
        by_name = filepath in _includers_owed_by_name
        if by_name:
            run = _arrival_includer_pass(filepath, generation, lists_owed)
        elif unchanged:
            run = _skip_includer_pass(filepath, generation)
        else:
            run = _includer_pass(filepath, generation)
        task = asyncio.get_running_loop().create_task(run)
        _includer_passes[task] = filepath if by_name else None
        task.add_done_callback(_includer_passes.pop)
        return task

    def _note_analysis(
        filepath: str, source: str, reading: int, pipeline_result: Any
    ) -> None:
        """Put an event's analysis on record, or take the file's record away.

        The record is what lets a later open of the file skip its analysis. It
        stands only when the analysis completed and the text it analysed is the
        content the index holds: rows made from any other text say nothing
        about that content.
        """
        analysed = (
            getattr(server, "analysis_pipeline", None) is None
            or pipeline_result is not None
        )
        if analysed and server.indexer.matches_indexed_content(filepath, source):
            _analysed_at[filepath] = reading
        else:
            _analysed_at.pop(filepath, None)

    def _analysis_on_record(filepath: str) -> Optional[int]:
        """Return the reading *filepath*'s last analysis followed, if it still stands.

        None when no analysis is on record, and also when the pipeline no
        longer counts the file as analysed, because its next analysis is owed.
        """
        pipeline = getattr(server, "analysis_pipeline", None)
        if pipeline is not None and not pipeline.is_file_analyzed(filepath):
            return None
        return _analysed_at.get(filepath)

    async def _publish_unchanged_open(
        uri: str, filepath: str, source: str, version: Any
    ) -> bool:
        """Publish for an open the index recognises as unchanged, if it is one.

        Such an open re-indexes nothing and analyses nothing: its diagnostics
        come from the parse the index already holds, so the parser lock is not
        taken. It starts no generation either, so it never stops a pass in
        flight for the same file, nor a retry that waits.

        An open of a file whose pass by name waits for an event is never one:
        the full path starts that pass once the file's re-index has landed.

        Returns:
            True when the open was handled here; False when it must take the
            full path.
        """
        if _pass_by_name_waits_for_an_event(filepath):
            check = OpenCheck(None, "its includer pass by name is owed")
        else:
            check = server.indexer.check_unchanged_open(
                filepath, source, _analysis_on_record(filepath)
            )
        if check.parse is None:
            log_phase(
                logger,
                category=LogCategory.DIAGNOSTIC,
                phase="open_full",
                message="Open takes the full path",
                data={"filepath": filepath, "failed": check.failed},
                level=logging.DEBUG,
            )
            return False
        log_phase(
            logger,
            category=LogCategory.DIAGNOSTIC,
            phase="open_unchanged",
            message="Unchanged open: no re-index, no analysis",
            data={
                "filepath": filepath,
                "checked": ["indexed", "disk", "buffer", "re-indexed since analysis"],
            },
        )
        begun = server.diagnostic_cache.begin_list()
        diags = await _run_in_worker(
            asyncio.get_running_loop(),
            compute_diagnostics,
            None,
            source,
            path_as_written(uri),
            server.indexer,
            _get_semantic_model(),
            check.parse,
        )
        document = server.workspace.get_text_document(uri)
        if document.version != version or (document.source or "") != source:
            return True
        publish_list(server, uri, source, version, diags, begun)
        return True

    async def _publish_for_event(
        uri: str,
        filepath: str,
        source: str,
        trigger: str,
        version: Any,
        arrived: bool = False,
    ) -> Optional[List[lsp.Diagnostic]]:
        """Run one open or save through to its publish.

        The event re-indexes its own file, analyses it, computes diagnostics
        and publishes; the files that include it are re-indexed afterwards, in
        the background, unless the file holds the content the index had last
        read from it and the pass of an earlier change is not still owed: then
        the open ones are only published again. A newer open or save of the
        same file stops the event before its next step. So does a newer version
        of the document, but only for the steps that read the buffer (the
        analysis, the diagnostics and the publish): the re-index and the
        includer pass read the disk, which typing does not change. A document
        published while set-up ran comes through here again, as an open, when
        set-up ends.

        Args:
            uri: The document's URI.
            filepath: Its path on disk.
            source: The buffer text the event arrived with.
            version: The document's version then, read before anything is waited for.
            trigger: The analysis trigger, ``"change"`` for an open and
                ``"save"`` for a save.
            arrived: Whether the event's file has just become a workspace
                file (``_follow_the_disk``).

        Returns:
            The server's own diagnostics for the text, or None when the event
            stopped before its publish, or lost the parser lock.
        """
        loop = asyncio.get_running_loop()
        indexer = server.indexer if filepath.endswith(".ivy") else None
        # The event's generation when its own file's re-index landed, else None.
        landed: Optional[int] = None
        generation: Optional[int] = None
        # Whether the re-index read the content the index had last read, and no
        # includer pass is owed.
        unchanged = False

        begun = server.diagnostic_cache.begin_list()
        _events_running[filepath] += 1
        try:
            if indexer is not None:
                # This event supersedes a retry still pending from an earlier one.
                _cancel_task(_reindex_retries, filepath)
                started: int = indexer.next_reindex_generation(filepath)
                generation = started
                own_file = await _reindex_own_file(loop, filepath, started, arrived)
                if own_file is _OwnFile.SUPERSEDED:
                    _record_superseded(filepath, started, "re-index")
                    return None
                if own_file in (_OwnFile.LANDED, _OwnFile.LANDED_UNCHANGED):
                    landed = started
                    unchanged = own_file is _OwnFile.LANDED_UNCHANGED

            def _overtaken() -> bool:
                if indexer is not None and not indexer.is_current_generation(
                    filepath, generation
                ):
                    return True
                document = server.workspace.get_text_document(uri)
                return document.version != version or (document.source or "") != source

            if _overtaken():
                _record_superseded(filepath, generation, "analysis")
                return None
            reading = indexer.reindex_clock() if indexer is not None else None
            # The parse this event's re-index cached serves the analysis when
            # the buffer is the content it was made from; else Tier 2 parses.
            handed = (
                indexer.indexed_parse(filepath, source)
                if indexer is not None and landed is not None
                else None
            )
            pipeline_result = await _run_in_worker(
                loop, _run_pipeline, source, filepath, trigger, handed
            )
            if indexer is not None and reading is not None:
                _note_analysis(filepath, source, reading, pipeline_result)
            if _overtaken():
                _record_superseded(filepath, generation, "diagnostics")
                return None
            try:
                diags = await _run_in_worker(
                    loop,
                    compute_diagnostics,
                    server.parser,
                    source,
                    path_as_written(uri),
                    server.indexer,
                    _get_semantic_model(),
                    pipeline_result,
                )
            except TimeoutError as exc:
                document = server.workspace.get_text_document(uri)
                _retry_list_later(server, document, version, begun, exc)
                return None
            if _overtaken():
                _record_superseded(filepath, generation, "publish")
                return None
            await _show_or_make_again(uri, source, version, diags, begun)
            return diags
        finally:
            _events_running[filepath] -= 1
            # The includers follow whatever became of the analysis, unless a
            # newer event of the file has taken over.
            if (
                indexer is not None
                and landed is not None
                and indexer.is_current_generation(filepath, landed)
            ):
                _start_includer_pass(filepath, landed, unchanged)

    def _note_set_up(uri: str) -> None:
        """Mark *uri* when its event starts while set-up runs; clear the mark otherwise.

        Diagnostics made while set-up runs come from a server that has no
        index or no analysis pipeline yet. A marked document is published
        again through its open's full path when set-up ends.
        """
        nonlocal _set_up_loop
        if server.initializing:
            _set_up_marks[uri] = None
            _set_up_loop = asyncio.get_running_loop()
        else:
            _set_up_marks.pop(uri, None)

    async def _replay_set_up_opens() -> None:
        """Publish each marked document again, through its open's full path.

        Runs on the event loop once set-up has ended; a close has already
        taken its document's mark away. None of these documents
        holds a cached parse, so each is re-indexed, analysed and published as
        an open is, and its includer pass follows the open's rule. A newer
        event of the document overtakes the replay at its next step. When set-up
        ended without the analysis pipeline, nothing is replayed.

        First, each document whose text differs from disk is recorded in the
        unsaved overlay, as its open would have recorded it had set-up already
        had a workspace context; this holds when nothing is replayed too.
        """
        marked = list(_set_up_marks)
        _set_up_marks.clear()
        if not marked:
            return
        ws_ctx = getattr(server, "workspace_context", None)
        if ws_ctx is not None and hasattr(ws_ctx, "unsaved_overlay"):
            for uri in marked:
                try:
                    ws_ctx.unsaved_overlay.note_open(
                        uri_to_path(uri), server.workspace.get_text_document(uri)
                    )
                except Exception:
                    logger.debug("Overlay notification failed on replay", exc_info=True)
        if getattr(server, "analysis_pipeline", None) is None:
            log_phase(
                logger,
                category=LogCategory.DIAGNOSTIC,
                phase="setup_replay",
                message="No replay: set-up ended without the analysis pipeline",
                data={"marked": len(marked)},
                level=logging.WARNING,
            )
            return
        for uri in marked:
            if not is_open(server, uri):
                # Closed while another document was published, and cleared then.
                continue
            filepath = uri_to_path(uri)
            try:
                document = server.workspace.get_text_document(uri)
                source, version = document.source or "", document.version
                log_phase(
                    logger,
                    category=LogCategory.DIAGNOSTIC,
                    phase="setup_replay",
                    message="Open published again after set-up",
                    data={"filepath": filepath},
                )
                await _publish_for_event(uri, filepath, source, "change", version)
            except Exception:
                logger.warning(
                    "Publishing %s again after set-up failed", uri, exc_info=True
                )

    def _log_replay_failure(future: "concurrent.futures.Future[None]") -> None:
        """Log the exception a scheduled replay ended with, if any."""
        if future.cancelled():
            return
        exc = future.exception()
        if exc is not None:
            logger.warning(
                "The replay of the documents opened during set-up failed",
                exc_info=exc,
            )

    def replay_opens_from_set_up() -> Optional["concurrent.futures.Future[None]"]:
        """Schedule the replay of the documents marked while set-up ran.

        Called from the set-up thread once set-up has ended. The replay runs on
        the event loop the marking events came in on; when no event marked a
        document, no replay is owed and nothing is scheduled.

        Returns:
            The scheduled replay's future, or None when nothing was scheduled.
        """
        loop = _set_up_loop
        if loop is None:
            return None
        try:
            future = asyncio.run_coroutine_threadsafe(_replay_set_up_opens(), loop)
        except RuntimeError:
            logger.warning(
                "The replay of the documents opened during set-up was not scheduled",
                exc_info=True,
            )
            return None
        future.add_done_callback(_log_replay_failure)
        return future

    async def _named_pass(
        filepath: str,
        named: List[str],
        generation: int,
        arrived: bool = False,
        gone: Iterable[str] = (),
    ) -> Set[str]:
        """Re-index *named* and the files that include them, as *filepath*'s pass.

        The includer pass of a file the include graph holds no edge to: one
        that has just arrived (*arrived*), or one now gone. The open documents that
        hold their file's text are published again. *gone* names every file that
        went, so that a document is found whichever it includes.

        Returns:
            The files that were read, or found gone, for the caller to give
            ``_make_lists_again``; none when the pass did not end.

        Raises:
            TimeoutError: The pass lost the parser lock. The caller retries it.
        """
        loop = asyncio.get_running_loop()
        async with _reindex_lock(filepath):
            if not server.indexer.is_current_generation(filepath, generation):
                _record_superseded(filepath, generation, "includer pass")
                return set()
            begun = server.diagnostic_cache.begin_list()
            result = await _run_in_worker(
                loop, server.indexer.reindex_named, filepath, named, generation
            )
        if result.superseded:
            _record_superseded(filepath, generation, "includer pass")
            return set()
        _includers_owed.discard(filepath)
        if arrived:
            _includers_owed_by_name.discard(filepath)
        if result.written:
            await _republish(result.written, result.written, begun)
        return {filepath, *gone, *result.written}

    async def _show_own_lists_again(filepath: str, parsed_after: int) -> None:
        """Make the list of each open document of *filepath* again, whatever its text.

        For a file that is back: its list was cleared when it went. The index's parse
        serves a text that is the file's; another text is parsed.

        Args:
            filepath: The file, just re-indexed.
            parsed_after: A list number taken before that re-index parsed the file.
        """
        for doc in list(server.workspace.text_documents.values()):
            if uri_to_path(doc.uri) == filepath and is_open(server, doc.uri):
                parse_result = server.indexer.indexed_parse(filepath, doc.source or "")
                await make_list_again(server, doc, parse_result, parsed_after)

    async def _arrive(filepath: str, lists_owed: Set[str]) -> None:
        """Give a file that became a workspace file an open's Live re-index.

        Its own re-index, then its analysis from its disk text, as a closed
        document's re-read analyses it, then the includer pass over the files
        that include it by name. The file can be open when it went and is back:
        that document gets its list again before the includer pass, also when the
        re-index lost the parser lock. Its includers' open documents are published
        again. An open or a save of the file meanwhile takes over at the next step.

        Args:
            filepath: The file.
            lists_owed: What ``_arrival_includer_pass`` takes.
        """
        loop = asyncio.get_running_loop()
        indexer = server.indexer
        if not os.path.isfile(filepath):
            # Gone again while it was queued. A generation taken now would stop the
            # pass of its removal. The mark serves a file that is back before a look
            # at the folders finds that it went: no arrival follows then.
            async with _reindex_lock(filepath):
                _includers_owed_by_name.add(filepath)
            return
        # This arrival supersedes a retry still pending from an earlier event.
        _cancel_task(_reindex_retries, filepath)
        generation = indexer.next_reindex_generation(filepath)
        begun = server.diagnostic_cache.begin_list()
        own_file = await _reindex_own_file(loop, filepath, generation, arrived=True)
        if own_file is _OwnFile.FAILED:
            await _show_own_lists_again(filepath, begun)
        if own_file not in (_OwnFile.LANDED, _OwnFile.LANDED_UNCHANGED):
            return
        disk = await _run_in_worker(loop, _disk_text, filepath)
        if disk is None and not os.path.isfile(filepath):
            return
        if not indexer.is_current_generation(filepath, generation):
            return
        # A file that is there and is not text has nothing to analyse, but the
        # files that include it no longer lack it.
        if disk is not None:
            reading = indexer.reindex_clock()
            handed = indexer.indexed_parse(filepath, disk)
            pipeline_result = await _run_in_worker(
                loop, _run_pipeline, disk, filepath, "change", handed
            )
            if not indexer.is_current_generation(filepath, generation):
                return
            _note_analysis(filepath, disk, reading, pipeline_result)
        await _show_own_lists_again(filepath, begun)
        await _start_includer_pass(
            filepath, generation, unchanged=False, lists_owed=lists_owed
        )

    async def _arrival_includer_pass(
        filepath: str, generation: int, lists_owed: Optional[Set[str]] = None
    ) -> None:
        """The includer pass owed since a file became a workspace file.

        The files that include it are found by name, since none had an edge
        to it when last read; they and the files that include them are
        re-indexed, as an includer pass re-indexes a file's includers. A lost
        parser lock hands the pass to its retry.

        Args:
            filepath: The file.
            generation: Its event's generation.
            lists_owed: Where the pass puts the files that it read, for a caller
                that makes the lists of the documents with unsaved text once, after
                several passes. None has the pass make them.
        """
        lost = await _try_pass_by_name(filepath, generation, lists_owed)
        if lost is None:
            return
        logger.warning(
            "includer pass of %s lost the parser lock (%s); "
            "retrying in the background",
            filepath,
            lost,
        )
        if server.indexer.is_current_generation(filepath, generation):
            _register_task(
                _reindex_retries, filepath, _retry_pass_by_name(filepath, generation)
            )

    async def _try_pass_by_name(
        filepath: str, generation: int, lists_owed: Optional[Set[str]] = None
    ) -> Optional[TimeoutError]:
        """Run an arrival's includer pass once, as ``_arrival_includer_pass`` says.

        Returns:
            The error of a pass that lost the parser lock; None when the pass
            ended in any other way, a failure included, which is logged.
        """
        try:
            named = await _run_in_worker(
                asyncio.get_running_loop(), server.indexer.includers_by_name, filepath
            )
            read: Set[str] = set()
            if named:
                read = await _named_pass(filepath, named, generation, arrived=True)
            elif server.indexer.is_current_generation(filepath, generation):
                _includers_owed.discard(filepath)
                _includers_owed_by_name.discard(filepath)
                read = {filepath}
            if lists_owed is not None:
                lists_owed |= read
            elif read:
                await _make_lists_again(read)
        except TimeoutError as exc:
            return exc
        except Exception:
            logger.warning("Includer pass failed for %s", filepath, exc_info=True)
        return None

    async def _retry_pass_by_name(filepath: str, generation: int) -> None:
        """Retry an arrival's includer pass that lost the parser lock.

        It waits, gives up and is cancelled as ``_retry_reindex`` is. Each
        attempt finds the includers by name again. It stops at the first
        attempt that does not lose the lock, and before one that is no longer
        due.
        """
        for delay in _REINDEX_RETRY_DELAYS_S:
            await asyncio.sleep(delay)
            if not _pass_by_name_due(filepath, generation):
                return
            if await _try_pass_by_name(filepath, generation) is None:
                return
        logger.warning(
            "includer pass of %s abandoned after %d retries: "
            "the parser lock stayed busy",
            filepath,
            len(_REINDEX_RETRY_DELAYS_S),
        )

    async def _removal_pass(removed: List[str], includers: List[str]) -> Set[str]:
        """The includer pass owed since files went: one pass for all of them.

        A lost parser lock hands the pass to its retry. The open documents that
        include one of the files do not wait for that: they are parsed again now.

        Args:
            removed: The files that went.
            includers: The files that included any of them.

        Returns:
            What ``_named_pass`` returns; none when the pass lost the lock.
        """
        # The pass runs as an event of one of the files, so a file that is back stops
        # it by its newer event. Another file then takes its place. One whose own open
        # or save runs now does not, as a new generation would stop that.
        generations = {
            path: server.indexer.next_reindex_generation(path)
            for path in removed
            if path == removed[0] or not _events_running[path]
        }
        try:
            return await _pass_of_removed(generations, removed, includers)
        except TimeoutError as exc:
            logger.warning(
                "includer pass of %s lost the parser lock (%s); "
                "retrying in the background",
                removed[0],
                exc,
            )
        gone = [
            path
            for path, generation in generations.items()
            if server.indexer.is_current_generation(path, generation)
        ]
        if gone:
            _register_shared_task(
                _reindex_retries,
                gone,
                _retry_removal_pass(generations, removed, includers),
            )
        documents = server.workspace.text_documents.values()
        await _make_lists_again({*removed, *includers}, [doc.uri for doc in documents])
        return set()

    async def _pass_of_removed(
        generations: Dict[str, int], removed: List[str], includers: List[str]
    ) -> Set[str]:
        """Run the pass of ``_removal_pass`` once, as the first file's that can.

        When a newer event of that file stops it, that file has its own pass, and the
        next one takes over for the files that included the others.

        Returns:
            What ``_named_pass`` returns; none when every file has a newer event.

        Raises:
            TimeoutError: The pass lost the parser lock.
        """
        for event, generation in generations.items():
            if server.indexer.is_current_generation(event, generation):
                read = await _named_pass(event, includers, generation, gone=removed)
                if read:
                    return read
        return set()

    async def _retry_removal_pass(
        generations: Dict[str, int], removed: List[str], includers: List[str]
    ) -> None:
        """Retry the pass of ``_removal_pass`` that lost the parser lock.

        It waits and gives up as ``_retry_reindex`` does. It stops at the first
        attempt that does not lose the lock, and is cancelled once each of the files
        has a newer event.
        """
        for delay in _REINDEX_RETRY_DELAYS_S:
            await asyncio.sleep(delay)
            try:
                read = await _pass_of_removed(generations, removed, includers)
                if read:
                    await _make_lists_again(read)
                return
            except TimeoutError:
                continue
            except Exception:
                logger.warning(
                    "Re-indexing the includers of %s failed", removed[0], exc_info=True
                )
                return
        logger.warning(
            "includer pass of %s abandoned after %d retries: "
            "the parser lock stayed busy",
            removed[0],
            len(_REINDEX_RETRY_DELAYS_S),
        )

    def _pass_by_name_due(filepath: str, generation: int) -> bool:
        """Return whether *filepath* is owed a pass by name that may start now.

        Asked after a wait: a newer event of the file runs its own pass, and a
        file gone from disk has none to run.
        """
        return (
            filepath in _includers_owed_by_name
            and server.indexer.is_current_generation(filepath, generation)
            and os.path.isfile(filepath)
        )

    def _pass_by_name_waits_for_an_event(filepath: str) -> bool:
        """Return whether *filepath* is owed a pass by name that nothing will run.

        False while such a pass of the file is queued or runs, while a retry
        of the file waits or runs, and while an open or a save of it runs: a
        re-index that lands starts the pass. When that work then ends without
        a completed pass, the pass stays owed and the file's next open or save
        starts it.
        """
        if filepath not in _includers_owed_by_name or _events_running[filepath]:
            return False
        retry = _reindex_retries.get(filepath)
        if retry is not None and not retry.done():
            return False
        return not any(
            by_name == filepath and not task.done()
            for task, by_name in _includer_passes.items()
        )

    async def _follow_disk(
        added: List[str], removed: List[str], includers: List[str]
    ) -> None:
        """Re-index what a refresh of the workspace files owes, file by file.

        Many files can come or go at once, with a change of branch say. So the
        documents with unsaved text are parsed once, when all the files are read.

        A file can go before its arrival is followed. A list made meanwhile can
        have found it, although the index never read the document beside it and so
        does not count it among the file's includers. When a file went, the open
        documents that no pass read are parsed again too, if they include it.

        At the end the lists are compared with the disk (``_mend_missing_includes``),
        which is all that is done when the same files are there.
        """
        if server.indexer is None:
            return
        included = server.diagnostic_cache.included_errors
        for path in removed:
            if path in included.addresses:
                _cleared_errors[path] = included.of_file(path)
        lists_owed: Set[str] = set()
        if removed:
            try:
                lists_owed |= await _removal_pass(removed, includers)
            except Exception:
                logger.warning(
                    "Re-indexing the includers of %s failed", removed[0], exc_info=True
                )
        for path in added:
            try:
                await _arrive(path, lists_owed)
            except Exception:
                logger.warning(
                    "The Live re-index of %s on its arrival failed",
                    path,
                    exc_info=True,
                )
        unread: List[str] = []
        if removed:
            documents = server.workspace.text_documents.values()
            unread = [
                doc.uri for doc in documents if uri_to_path(doc.uri) not in lists_owed
            ]
        if lists_owed:
            await _make_lists_again(lists_owed, unread)
        await _mend_missing_includes(server)
        # When a cleared file is back, the lists can report in it what they did
        # before, and an unchanged report shows nothing.
        for path, errors in list(_cleared_errors.items()):
            uri = included.addresses.get(path)
            if uri is None or included.of_file(path) != errors:
                del _cleared_errors[path]
            elif os.path.isfile(path):
                del _cleared_errors[path]
                show_opened_or_closed_file(server, uri)

    def _log_follow_failure(future: "concurrent.futures.Future[None]") -> None:
        """Log the exception a scheduled follow-up of a refresh ended with, if any."""
        if future.cancelled():
            return
        exc = future.exception()
        if exc is not None:
            logger.warning("A refresh's re-index failed", exc_info=exc)

    def reindex_after_disk_refresh(
        added: List[str],
        removed: List[str],
        includers: List[str],
        loop: Optional[asyncio.AbstractEventLoop] = None,
    ) -> Optional["concurrent.futures.Future[None]"]:
        """Schedule on the event loop the re-index that a workspace-file refresh owes.

        Each added file gets an open's Live re-index, open or not, and
        the files that included a removed file are re-indexed. With no file added
        or removed, only the open documents' lists are compared with the disk.
        Called on the event loop (a document event's look) or from another thread
        (a tool call's look, ``ivy_index``'s refresh); nothing waits for the work.

        Args:
            added: The files the refresh found added, but the one a document
                event analyses itself.
            removed: The files it found removed, already forgotten.
            includers: The files that included a removed file.
            loop: The server's event loop; ``server.event_loop`` when not given.

        Returns:
            The scheduled work's future when scheduled from another thread,
            else None.
        """
        # Before the lists are compared: one that is stored later is checked then.
        server.diagnostic_cache.note_look()
        try:
            running: Optional[asyncio.AbstractEventLoop] = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        target = loop or getattr(server, "event_loop", None) or running
        if target is None:
            logger.warning(
                "A refresh's re-index of %d added and %d including files was not "
                "scheduled: no event loop is known",
                len(added),
                len(includers),
            )
            return None
        work = _follow_disk(list(added), list(removed), list(includers))
        if running is target:
            task = target.create_task(work)
            _includer_passes[task] = None
            task.add_done_callback(_includer_passes.pop)
            return None
        try:
            future = asyncio.run_coroutine_threadsafe(work, target)
        except RuntimeError:
            work.close()
            logger.warning("A refresh's re-index was not scheduled", exc_info=True)
            return None
        future.add_done_callback(_log_follow_failure)
        return future

    server.reindex_after_disk_refresh = reindex_after_disk_refresh

    async def _follow_the_disk(filepath: str, own: bool) -> bool:
        """Bring the workspace files to the disk before a document event's analysis.

        A look at the folders the last walk read, on the loop; only when one
        moved are the files read again, in a worker, and the refresh followed
        up (``_follow_workspace_folders``). A failed look is logged and the event
        goes on.

        Args:
            filepath: The event's file.
            own: Whether the event re-indexes its file itself (an open, a
                save), so the follow-up leaves it to the event.

        Returns:
            True when the event's own file is one the refresh found added:
            its includer pass then finds the files that include it by name.
        """
        resolver = getattr(getattr(server, "indexer", None), "resolver", None)
        try:
            if resolver is None or not resolver.folders_moved():
                return False
        except Exception:
            logger.warning(
                "The look at the workspace's folders before %s's analysis failed",
                filepath,
                exc_info=True,
            )
            return False
        from ivy_lsp.lsp.commands_helpers import _follow_workspace_folders

        event_file = os.path.abspath(filepath) if own else None
        return await _follow_workspace_folders(server, event_file)

    def _forget_change_analysis(uri: str, analysis: asyncio.Future[Any]) -> None:
        """Drop *analysis* from *uri*'s running change analyses: it has ended."""
        running = _change_analyses.get(uri)
        if running is None:
            return
        running.discard(analysis)
        if not running:
            del _change_analyses[uri]

    async def _reread_disk(
        filepath: str, change_analyses: Set[asyncio.Future[Any]]
    ) -> None:
        """Give the semantic model the disk text of a document closed unsaved.

        The document's changes wrote rows made from text the client has now
        discarded. The disk text is analysed as an open analyses it, from the
        parse the index holds when that is the disk text, and the analysis is
        put on record for the next open. A file that is gone from disk, or that is
        not text, loses its rows instead, and the pipeline no longer counts it as
        analysed. The document's change analyses still running are waited for
        first, so no discarded text lands last.

        Args:
            filepath: The closed document's path on disk.
            change_analyses: The analyses of the document's changes that were
                running in workers when the document closed.
        """
        if change_analyses:
            await asyncio.wait(change_analyses)
        loop = asyncio.get_running_loop()
        indexer = server.indexer if filepath.endswith(".ivy") else None
        reading = indexer.reindex_clock() if indexer is not None else None
        disk = await _run_in_worker(loop, _disk_text, filepath)
        if disk is None:
            model = _get_semantic_model()
            if model is not None:
                model.remove_file(filepath)
            server.analysis_pipeline.invalidate_files({filepath})
            logger.debug("Closed %s cannot be read: its rows are removed", filepath)
            return
        handed = indexer.indexed_parse(filepath, disk) if indexer is not None else None
        pipeline_result = await _run_in_worker(
            loop, _run_pipeline, disk, filepath, "change", handed
        )
        if indexer is not None and reading is not None:
            _note_analysis(filepath, disk, reading, pipeline_result)
        logger.debug("Closed %s: the semantic model holds its disk text", filepath)

    @server.feature(lsp.TEXT_DOCUMENT_DID_OPEN)
    async def did_open(params: lsp.DidOpenTextDocumentParams) -> None:
        uri = params.text_document.uri
        show_opened_or_closed_file(server, uri)
        _note_set_up(uri)
        server.last_active_uri = uri
        doc = server.workspace.get_text_document(uri)
        filepath = uri_to_path(uri)
        source, version = doc.source or "", doc.version

        # Record the document as holding unsaved text if it differs from disk
        ws_ctx = getattr(server, "workspace_context", None)
        if ws_ctx is not None and hasattr(ws_ctx, "unsaved_overlay"):
            try:
                ws_ctx.unsaved_overlay.note_open(filepath, doc)
            except Exception:
                logger.debug("Overlay notification failed on open", exc_info=True)
        # A file created since the last walk is listed before its own
        # re-index resolves its includes.
        arrived = await _follow_the_disk(filepath, own=True)
        if (
            not arrived
            and filepath.endswith(".ivy")
            and server.indexer is not None
            and await _publish_unchanged_open(uri, filepath, source, version)
        ):
            return
        await _publish_for_event(uri, filepath, source, "change", version, arrived)

    @server.feature(lsp.TEXT_DOCUMENT_DID_CHANGE)
    async def did_change(params: lsp.DidChangeTextDocumentParams) -> None:
        # did_change intentionally skips _reindex_before_publish: the buffer
        # diverges from disk during editing, and reindex reads from disk.
        # Indexer freshness is restored on didSave.
        uri = params.text_document.uri
        _note_set_up(uri)
        server.last_active_uri = uri

        # Immediate structural diagnostics (no debounce) for fast feedback
        try:
            doc = server.workspace.get_text_document(uri)
            filepath = uri_to_path(uri)
            source = doc.source or ""

            # Record that the document holds unsaved text; it is read on demand
            ws_ctx = getattr(server, "workspace_context", None)
            if ws_ctx is not None and hasattr(ws_ctx, "unsaved_overlay"):
                try:
                    ws_ctx.unsaved_overlay.note_change(filepath, doc)
                except Exception:
                    logger.debug("Overlay notification failed", exc_info=True)
            fast_diags = check_structural_issues(source, filepath, server.indexer)
            # Stored without asking for a new pull: a client that pulls asks
            # for the document right after it sends the change.
            server.diagnostic_cache.update_fast(uri, source, fast_diags)
            server.text_document_publish_diagnostics(
                lsp.PublishDiagnosticsParams(
                    uri=uri, version=doc.version, diagnostics=fast_diags
                )
            )
        except Exception:
            logger.warning("Immediate T1 push failed for %s", uri, exc_info=True)

        async def _debounced():
            try:
                await asyncio.sleep(get_config().debounce_delay)
                doc = server.workspace.get_text_document(uri)
                filepath = uri_to_path(uri)
                await _follow_the_disk(filepath, own=False)
                source = doc.source or ""
                begun = server.diagnostic_cache.begin_list()
                loop = asyncio.get_running_loop()
                analysis = loop.run_in_executor(
                    None, _run_pipeline, source, filepath, "change"
                )
                _change_analyses.setdefault(uri, set()).add(analysis)
                analysis.add_done_callback(
                    functools.partial(_forget_change_analysis, uri)
                )
                # Shielded: a cancel of this job leaves the analysis running
                # to its end, which is what a close of the document waits for.
                pipeline_result = await asyncio.shield(analysis)
                diags = await loop.run_in_executor(
                    None,
                    compute_diagnostics,
                    server.parser,
                    source,
                    path_as_written(uri),
                    server.indexer,
                    _get_semantic_model(),
                    pipeline_result,
                )
                await _show_or_make_again(uri, source, doc.version, diags, begun)
            except TimeoutError as exc:
                _retry_list_later(server, doc, doc.version, begun, exc)
            except asyncio.CancelledError:
                logger.debug("Debounced diagnostics task cancelled for %s", uri)
            except Exception:
                logger.warning(
                    "Debounced diagnostics failed for %s", uri, exc_info=True
                )

        _register_task(_debounce_tasks, uri, _debounced())

    @server.feature(lsp.TEXT_DOCUMENT_DID_SAVE)
    async def did_save(params: lsp.DidSaveTextDocumentParams) -> None:
        uri = params.text_document.uri
        _note_set_up(uri)
        filepath = uri_to_path(uri)
        # The saved text is the file's again: the document holds no unsaved text
        ws_ctx = getattr(server, "workspace_context", None)
        if ws_ctx is not None and hasattr(ws_ctx, "unsaved_overlay"):
            ws_ctx.unsaved_overlay.drop(filepath)
        # What Ivy said of an older text of the file is out of date, and a
        # file with no check target gets no check that would replace it.
        if server.diagnostic_cache.drop_deep_of_another_text(uri):
            server.ask_for_new_pull()
        doc = server.workspace.get_text_document(uri)
        source, version = doc.source or "", doc.version
        server.diagnostic_cache.note_save(uri, source)
        # The save analyses the same text, so the edit's pending change job
        # goes: in its sleep it never parses, in its worker it never publishes.
        pending = _debounce_tasks.get(uri)
        if pending is not None and not pending.done():
            _record_superseded(filepath, None, "change job")
        _cancel_task(_debounce_tasks, uri)
        arrived = await _follow_the_disk(filepath, own=True)
        diags = await _publish_for_event(
            uri, filepath, source, "save", version, arrived
        )
        if diags is None:
            # The save stopped before its publish. A newer save runs its own
            # deep check, and a newer version of the document makes this one's moot.
            # A save whose own parse lost the parser lock has none.
            return

        async def _deep():
            try:
                from ivy_lsp.lsp.commands_helpers import (
                    _last_walk,
                    resolve_check_target,
                )

                deep_filepath = resolve_check_target(server, filepath, source)
                if deep_filepath is None:
                    # No check target: nothing to check. The save's own store
                    # already asked when it changed the entry; this ask stays
                    # because every deep check, run or not, ends with one.
                    server.ask_for_new_pull()
                    return
                walk = _last_walk(server)
                result = await server.ivy.check(deep_filepath, timeout=30.0)
                # An include that went and returned as Ivy ran is seen by this look.
                await _follow_the_disk(filepath, own=False)
                if result["timed_out"]:
                    StructuredLogAdapter(logger, {}).warning(
                        "Deep diagnostics timed out for %s",
                        deep_filepath,
                        extra={
                            "event": LogEvent(
                                LogCategory.DIAGNOSTIC,
                                "diagnostics",
                                {"filepath": deep_filepath},
                            )
                        },
                    )
                # A check that cannot run or timed out leaves no deep diagnostics.
                # A run of a test reports on every file it includes: the document
                # shows those whose file is its own, and those that name no file.
                if result["cannot_run"] or result["timed_out"]:
                    deep = []
                else:
                    deep = [
                        d.to_lsp()
                        for d in diagnostics_from_run(
                            document_diagnostics(result, filepath)
                        )
                    ]
                # An edit made while Ivy ran has its own diagnostics: Ivy's are
                # of a text that is gone, so they are neither stored nor shown.
                # A document that was closed and opened again is another object.
                now = (
                    server.workspace.get_text_document(uri)
                    if is_open(server, uri)
                    else doc
                )
                if (now.source or "") == source:
                    # A new file may have mended an include while Ivy ran.
                    entry = server.diagnostic_cache.get(uri)
                    if entry is not None:
                        deep = without_found_includes(diags, entry.diagnostics, deep)
                    if walk is not _last_walk(server):
                        # As at a verify: Ivy had no links yet, or a file may have
                        # gone and returned, so the server judges what Ivy missed.
                        deep = without_includes_found_now(server, uri, source, deep)
                    store_and_ask_for_pull(server, uri, source, deep=deep)
                    _publish_cached(
                        server, uri, now.version, diags + without_repeats(diags, deep)
                    )
                # Every deep check ends by asking a client that pulls to pull
                # again, whether or not it stored or its store changed the entry.
                server.ask_for_new_pull()
            except asyncio.CancelledError:
                logger.debug("Deep diagnostics task cancelled for %s", uri)
            except Exception:
                logger.warning(
                    "Deep diagnostics task failed for %s", uri, exc_info=True
                )

        _register_task(_deep_tasks, uri, _deep())

    @server.feature(lsp.TEXT_DOCUMENT_DID_CLOSE)
    def did_close(params: lsp.DidCloseTextDocumentParams) -> None:
        """Forget a closed document, and re-read its disk if it held unsaved text."""
        uri = params.text_document.uri
        filepath = uri_to_path(uri)
        _set_up_marks.pop(uri, None)
        # A closed document holds no unsaved text
        ws_ctx = getattr(server, "workspace_context", None)
        held_unsaved_text = False
        if ws_ctx is not None and hasattr(ws_ctx, "unsaved_overlay"):
            held_unsaved_text = filepath in ws_ctx.unsaved_overlay.unsaved_paths()
            ws_ctx.unsaved_overlay.drop(filepath)
        change_analyses = set(_change_analyses.get(uri, ()))
        _cancel_task(_debounce_tasks, uri)
        _cancel_task(_deep_tasks, uri)
        # The retry of a re-index goes on: it brings the file's index rows.
        _cancel_task(server.diagnostic_cache.list_retries, uri)
        # Clear diagnostics for the closed document, but the errors that an open
        # document which includes it reports in it.
        server.diagnostic_cache.invalidate(uri)
        publish_included_errors(server, uri, [])
        if not show_opened_or_closed_file(server, uri):
            server.text_document_publish_diagnostics(
                lsp.PublishDiagnosticsParams(uri=uri, diagnostics=[])
            )
        if held_unsaved_text and getattr(server, "analysis_pipeline", None):
            _register_task(_disk_rereads, uri, _reread_disk(filepath, change_analyses))

    # -- LSP 3.17 Pull Diagnostics -----------------------------------------
    #
    # A pull is a query: it answers with what open, change and save stored in
    # the diagnostic cache, and computes only for a text nothing stored. It
    # never runs the analysis pipeline.

    def _text_of(uri: str) -> Optional[str]:
        """Return the text of an open document, or of the file *uri* names.

        None when that file is gone or cannot be read as text.
        """
        try:
            return server.workspace.get_text_document(uri).source or ""
        except (OSError, UnicodeDecodeError):
            return None

    async def _compute_for_pull(
        uri: str, source: str, filepath: str
    ) -> Tuple[List[lsp.Diagnostic], str, Optional[int]]:
        """Compute the diagnostics of a text the cache holds nothing for.

        The index's cached parse of *source* serves when it holds one, as for
        a republish; otherwise *source* is parsed once. The semantic model's
        diagnostics are read, never brought up to date.

        Args:
            uri: The document's URI.
            source: The text pulled.
            filepath: The file it belongs to.

        Returns:
            The diagnostics, the way they were made (``"index parse"``,
            ``"own parse"``, or ``"no parser"`` when there is no parser and
            only the structural checks ran), and a list number taken before the
            parse; None for the index's parse, whose age is not known.
        """
        begun: Optional[int] = server.diagnostic_cache.begin_list()
        parse_result = None
        if server.indexer is not None:
            parse_result = server.indexer.indexed_parse(filepath, source)
        if parse_result is not None:
            parser, way, begun = None, "index parse", None
        else:
            parser = server.parser
            way = "no parser" if parser is None else "own parse"
        diags = await _run_in_worker(
            asyncio.get_running_loop(),
            compute_diagnostics,
            parser,
            source,
            path_as_written(uri),
            server.indexer,
            _get_semantic_model(),
            parse_result,
        )
        return diags, way, begun

    def _entry_id(uri: str) -> Optional[str]:
        """The result id of the entry the cache holds for *uri*, or None."""
        entry = server.diagnostic_cache.get(uri)
        return None if entry is None else entry.result_id

    def _store_pull_result(
        uri: str,
        source: str,
        diags: List[lsp.Diagnostic],
        parsed_after: Optional[int],
        seen_id: Optional[str],
    ) -> Tuple[str, List[lsp.Diagnostic], str]:
        """Store what a pull computed, unless a document event stored meanwhile.

        A document event's result replaces a pull's, never the reverse. The
        pull stores only when the cache entry is still the one it saw before
        computing. When an open, change or save stored a result for *source*
        meanwhile, the pull answers with that one; when it stored another
        text, the pull answers with its own diagnostics for the text the
        client asked about and stores nothing. The checks and the store run on
        the event loop, with no wait between them, so no event store lands in
        between. An open document's list that is stored is checked against the
        last look at the folders, as one that is shown is.

        Args:
            uri: The document's URI.
            source: The text pulled.
            diags: The diagnostics the pull computed for it.
            parsed_after: The number ``_compute_for_pull`` returned with them.
            seen_id: The entry's result id before the pull computed, or None
                when there was no entry.

        Returns:
            The result id and diagnostics to answer with, and what became of
            the store: ``"stored"``, ``"superseded"`` (an event's result for
            *source* answers) or ``"overtaken"`` (an event stored another
            text; nothing is stored).
        """
        cache = server.diagnostic_cache
        stored = cache.get_merged_for_text(uri, source)
        if stored is not None:
            return stored[0], stored[1], "superseded"
        if _entry_id(uri) == seen_id:
            result_id = cache.update_fast(uri, source, diags)
            _check_after_look(server, uri, parsed_after)
            return result_id, diags, "stored"
        return cache.result_id_for(source, diags), diags, "overtaken"

    def _record_pull(
        filepath: str, way: str, report: str, store: Optional[str] = None
    ) -> None:
        """Record how one per-document pull was answered.

        *store* is what became of the store of a result the pull computed by
        *way* (see ``_store_pull_result``); None when it computed nothing.
        """
        log_phase(
            logger,
            category=LogCategory.DIAGNOSTIC,
            phase="pull",
            message="Pull answered",
            data={
                "filepath": filepath,
                "way": way,
                "report": report,
                "store": store,
            },
            level=logging.DEBUG,
        )

    @server.feature(
        lsp.TEXT_DOCUMENT_DIAGNOSTIC,
        lsp.DiagnosticOptions(
            identifier="ivy",
            inter_file_dependencies=True,
            workspace_diagnostics=True,
        ),
    )
    async def text_document_diagnostic(
        params: lsp.DocumentDiagnosticParams,
    ) -> (
        lsp.RelatedFullDocumentDiagnosticReport
        | lsp.RelatedUnchangedDocumentDiagnosticReport
    ):
        uri = params.text_document.uri
        filepath = uri_to_path(uri)
        cache = server.diagnostic_cache
        mode = get_active_mode()

        # Fast path: unchanged
        if params.previous_result_id is not None:
            entry = cache.get(uri)
            if (
                entry is not None
                and _sent_id(entry.result_id, mode) == params.previous_result_id
            ):
                _record_pull(filepath, "cache", "unchanged")
                return lsp.RelatedUnchangedDocumentDiagnosticReport(
                    result_id=params.previous_result_id,
                )

        source = _text_of(uri)
        if source is None:
            _record_pull(filepath, "unreadable", "full")
            return lsp.RelatedFullDocumentDiagnosticReport(
                items=[],
                result_id="empty",
            )

        stored = cache.get_merged_for_text(uri, source)
        if stored is not None:
            _record_pull(filepath, "cache", "full")
            return lsp.RelatedFullDocumentDiagnosticReport(
                items=mode.shown(stored[1]),
                result_id=_sent_id(stored[0], mode),
            )

        seen_id = _entry_id(uri)
        diags, way, begun = await _compute_for_pull(uri, source, filepath)
        result_id, items, store = _store_pull_result(uri, source, diags, begun, seen_id)
        _record_pull(filepath, way, "full", store)
        return lsp.RelatedFullDocumentDiagnosticReport(
            items=mode.shown(items),
            result_id=_sent_id(result_id, mode),
        )

    def _with_reported(
        filepath: Optional[str], answer: Tuple[str, List[lsp.Diagnostic]]
    ) -> Tuple[str, List[lsp.Diagnostic]]:
        """Add to a closed file's list what open documents report in the file.

        A push shows it to any other client; a client that pulls gets no push.

        Args:
            filepath: The file's real path; None for an open document.
            answer: The result id and the diagnostics of the file's own list.

        Returns:
            Both with the reported errors that the list lacks. As they are for an
            open document, and when there are none.
        """
        if filepath is None:
            return answer
        result_id, items = answer
        cache = server.diagnostic_cache
        reported = cache.included_errors.of_file(filepath)
        more = [error for error in reported if error not in items]
        if not more:
            return answer
        return cache.result_id_for(result_id, more), [*items, *more]

    def _reported_in_unlisted_files(
        listed: Set[str], answered: Iterable[str]
    ) -> Dict[str, List[lsp.Diagnostic]]:
        """Return what a pull of the workspace says of files that it does not list.

        It lists no file that no test reads, none outside the index, and none that
        cannot be read. An open document can report an error in one all the same.

        Args:
            listed: The real paths of the files that it lists.
            answered: The URIs that the client was given a list for before.

        Returns:
            The reported errors by URI. A URI of *answered* that has none any more
            is given no error, so that the client clears it.
        """
        included = server.diagnostic_cache.included_errors
        reported = {
            uri: included.of_file(path)
            for path, uri in included.addresses.items()
            if path not in listed
        }
        for uri in answered:
            if uri not in reported:
                reported[uri] = []
        return reported

    @server.feature(lsp.WORKSPACE_DIAGNOSTIC)
    async def workspace_diagnostic(
        params: lsp.WorkspaceDiagnosticParams,
    ) -> lsp.WorkspaceDiagnosticReport:
        cache = server.diagnostic_cache
        mode = get_active_mode()
        items: list = []
        # How many files each way answered; one record per workspace pull.
        ways: Dict[str, int] = dict.fromkeys(
            (
                "unchanged",
                "cache",
                "index parse",
                "own parse",
                "no parser",
                "unreadable",
            ),
            0,
        )

        # Build lookup of previous result IDs
        prev_ids: Dict[str, str] = {}
        for prev in params.previous_result_ids:
            prev_ids[prev.uri] = prev.value

        # Collect URIs: open docs + indexed workspace files. An open one keeps the
        # URI the client gave it, under which its events store.
        open_docs = [doc.uri for doc in server.workspace.text_documents.values()]
        open_paths = {uri_to_path(doc_uri) for doc_uri in open_docs}
        # Each URI's file, by its real path; None for an open document.
        uris: Dict[str, Optional[str]] = dict.fromkeys(open_docs)
        if server.indexer is not None:
            graph = getattr(server.indexer, "requirement_graph", None)
            for fp in server.indexer.get_all_ivy_file_paths():
                # Skip files not in any test scope (orphans)
                if graph is not None and not graph.get_tests_for_file(fp):
                    continue
                if fp not in open_paths:
                    uris[Path(fp).as_uri()] = fp

        def answer_from_store(
            uri: str, stored_id: str, stored: List[lsp.Diagnostic]
        ) -> None:
            """Give *stored*, or say that the client has it already."""
            rid = _sent_id(stored_id, mode)
            if prev_ids.get(uri) == rid:
                ways["unchanged"] += 1
                items.append(
                    lsp.WorkspaceUnchangedDocumentDiagnosticReport(
                        uri=uri, version=None, result_id=rid
                    )
                )
                return
            ways["cache"] += 1
            items.append(
                lsp.WorkspaceFullDocumentDiagnosticReport(
                    uri=uri, items=mode.shown(stored), version=None, result_id=rid
                )
            )

        for uri in sorted(uris):
            cached = cache.get_merged(uri)
            if cached is not None:
                answer_from_store(uri, *_with_reported(uris[uri], cached))
                continue

            # Compute fresh (fallback for uncached files). A file no document
            # event analysed keeps the entry its first poll stores here until
            # the server restarts: later polls answer Unchanged over it, even
            # when the file changes on disk.
            filepath = uri_to_path(uri)
            source = _text_of(uri)
            if source is None:
                ways["unreadable"] += 1
                del uris[uri]  # Only what an open document reports in it is given.
                continue

            # The cached branch above answers any entry, so there is none yet.
            seen_id = _entry_id(uri)
            diags, way, begun = await _compute_for_pull(uri, source, filepath)
            # Counted by the way it computed: a pull whose store an event
            # superseded or overtook still paid for it.
            ways[way] += 1
            rid, answered, _store = _store_pull_result(
                uri, source, diags, begun, seen_id
            )
            rid, answered = _with_reported(uris[uri], (rid, answered))
            items.append(
                lsp.WorkspaceFullDocumentDiagnosticReport(
                    uri=uri,
                    items=mode.shown(answered),
                    version=None,
                    result_id=_sent_id(rid, mode),
                )
            )

        listed = open_paths.union(fp for fp in uris.values() if fp is not None)
        unlisted = _reported_in_unlisted_files(
            listed, [uri for uri in prev_ids if uri not in uris]
        )
        for uri, reported in sorted(unlisted.items()):
            answer_from_store(uri, cache.result_id_for("", reported), reported)

        log_phase(
            logger,
            category=LogCategory.DIAGNOSTIC,
            phase="workspace_pull",
            message="Workspace pull answered",
            data=ways,
            level=logging.DEBUG,
        )
        return lsp.WorkspaceDiagnosticReport(items=items)

    return replay_opens_from_set_up
