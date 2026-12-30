"""Parser state isolation for safe sequential Ivy parsing."""

import os
import threading
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable, List, Optional, Tuple

from ivy_lsp.core.environment import ivy_stdlib_dir
from ivy_lsp.core.parsing import token_stream
from ivy_lsp.core.parsing.ivy_printers import add_missing_printers
from ivy_lsp.infra.config import get_config
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.observability.core import add_wait

logger = get_logger(__name__)

# Serializes access to Ivy's module-level globals across threads.
# Without this, two parses on different threads clobber each other's state.
_ivy_state_lock = threading.Lock()

# Lets one build run at a time in this process: the semantic-model build, the
# requirement-graph build and an index build.  Not ticket 13's per-directory
# ``.build.lock`` file lock (``infra/utils/serialization.py``), and not the
# per-file parser lock above: a build holds this for its whole run and takes
# the parser lock inside it, file by file.  Interactive parses never take it.
_ivy_build_lock = threading.Lock()

# ``(name, since)`` of whoever holds each lock, with ``since`` from
# ``time.monotonic()``.  Written right after a successful acquire and cleared
# right before every release, so a reader sees a holder only while the lock is
# held (a read can still race a release, hence the ``unknown`` fallback below).
_parser_lock_holder: Optional[Tuple[str, float]] = None
_build_lock_holder: Optional[Tuple[str, float]] = None


def _held_for(record: Optional[Tuple[str, float]]) -> Optional[Tuple[str, float]]:
    """Turn a ``(name, since)`` record into ``(name, held_seconds)``."""
    if record is None:
        return None
    name, since = record
    return name, max(0.0, time.monotonic() - since)


def parser_lock_holder() -> Optional[Tuple[str, float]]:
    """Report who holds the parser lock.

    Returns:
        ``(holder_name, held_seconds)``, or ``None`` when nobody holds it.
    """
    return _held_for(_parser_lock_holder)


def build_lock_holder() -> Optional[Tuple[str, float]]:
    """Report who holds the process-wide build lock.

    Returns:
        ``(holder_name, held_seconds)``, or ``None`` when nobody holds it.
    """
    return _held_for(_build_lock_holder)


def acquire_build_lock(holder: str) -> None:
    """Block until the build lock is acquired, then stamp *holder* on it.

    There is no timeout: a queued build waits for the running one (cancel is
    a separate mechanism).

    Args:
        holder: Label of the build taking the lock, e.g. ``semantic_model``.
    """
    global _build_lock_holder
    _ivy_build_lock.acquire()
    _build_lock_holder = (holder, time.monotonic())


def release_build_lock() -> None:
    """Clear the build lock's holder stamp, then release the lock."""
    global _build_lock_holder
    _build_lock_holder = None
    _ivy_build_lock.release()


class _IvyBuildGate:
    """The build lock as a ``LazyAsyncBuilder`` gate (``lazy_builder.BuildGate``).

    Delegates to :func:`acquire_build_lock`, :func:`release_build_lock` and
    :func:`build_lock_holder`: a builder's thread holds the lock under its
    holder label for its whole build, and a queued builder names who holds it.
    """

    def acquire(self, holder: str) -> None:
        """Block until the build lock is acquired, then stamp *holder* on it."""
        acquire_build_lock(holder)

    def release(self) -> None:
        """Clear the holder stamp and release the build lock."""
        release_build_lock()

    def holder(self) -> Optional[Tuple[str, float]]:
        """Return ``(holder_name, held_seconds)``, or ``None`` when it is free."""
        return build_lock_holder()


# The gate the MCP server's semantic-model and requirement-graph builders queue on.
ivy_build_gate = _IvyBuildGate()


@dataclass
class ParseResult:
    """Result of parsing an Ivy source file."""

    ast: Optional[Any] = None
    errors: List[Any] = field(default_factory=list)
    success: bool = False
    filename: Optional[str] = None


class ParserSession:
    """Context manager that isolates Ivy parser global state.

    Saves and restores all mutable globals across ivy_parser, ivy_utils,
    and ivy_ast modules to allow safe sequential parsing without
    state leakage between files.

    Acquires ``_ivy_state_lock`` on entry so that only one thread can
    touch the shared Ivy globals at a time.

    Args:
        timeout: Seconds to wait for the lock.  ``None`` waits the configured
            ``lock_timeout`` (``IVY_LSP_LOCK_TIMEOUT`` or the ``.ivy-lsp.yaml``
            key; 30 s by default, at least 5 s), read when the session is built.
        holder: Label stamped on the lock while this session holds it.
            ``None`` uses the current thread's name.
        labels_apart: True puts Ivy's label counter back on exit.  Ivy numbers
            each monitor's body and each assertion's label from one counter
            for the whole process, so a parse moves the numbers every later
            parse gives.  For a parse whose rows join no index: its labels then
            leave the numbering of the index's own parses as it was.  A parse
            for an index keeps the counter moving, so no two files of the
            index share a number.

    Raises:
        TimeoutError: On entry, if the lock is not acquired in time.  The
            instance carries ``holder`` (the label of the session holding
            the lock, ``unknown`` if it was released meanwhile) and
            ``held_s`` (how long it had held it).
    """

    def __init__(
        self,
        timeout: Optional[float] = None,
        holder: Optional[str] = None,
        labels_apart: bool = False,
    ) -> None:
        """Store the lock acquisition timeout, the holder label and the labels' fate."""
        self._timeout = timeout if timeout is not None else get_config().lock_timeout
        self._holder = holder or threading.current_thread().name
        self._labels_apart = labels_apart

    def __enter__(self):
        """Acquire the parser lock and save all Ivy parser globals."""
        global _parser_lock_holder
        asked = time.perf_counter()
        self._lock_acquired = _ivy_state_lock.acquire(timeout=self._timeout)
        add_wait("parser_lock_ms", (time.perf_counter() - asked) * 1000)
        if not self._lock_acquired:
            current = parser_lock_holder()
            holder, held_s = current if current is not None else ("unknown", 0.0)
            exc = TimeoutError(
                f"Failed to acquire Ivy parser state lock within "
                f"{self._timeout}s; held by {holder} for {held_s:.1f}s"
            )
            exc.holder = holder  # type: ignore[attr-defined]
            exc.held_s = held_s  # type: ignore[attr-defined]
            raise exc
        _parser_lock_holder = (self._holder, time.monotonic())

        # __exit__ never runs when __enter__ raises, so the lock would otherwise
        # stay held for the process lifetime (map #9 ticket 02, defect 2).
        # Release-and-re-raise is the whole fix: the raising region is the
        # imports and the reads; the resets below them are plain module-attribute
        # writes, so nothing needs restoring.  BaseException so a
        # KeyboardInterrupt/SystemExit mid-setup does not leak the lock either.
        try:
            import ivy.ivy_ast as ia
            import ivy.ivy_parser as ip
            import ivy.ivy_utils as iu

            # Here because no formula exists before a parse session opens.
            add_missing_printers(ia)

            # Cache module refs for safe restore in __exit__
            self._ip = ip
            self._iu = iu
            self._ia = ia

            # Save all 12 globals
            self._saved = {
                "ip.error_list": ip.error_list,
                "ip.stack": ip.stack,
                "ip.special_attribute": ip.special_attribute,
                "ip.parent_object": ip.parent_object,
                "ip.global_attribute": ip.global_attribute,
                "ip.common_attribute": ip.common_attribute,
                "ip.importer": getattr(ip, "importer", None),
                "iu.filename": iu.filename,
                "iu.ivy_language_version": iu.ivy_language_version,
                "ia.lf_counter": ia.lf_counter,
                "ia.reference_lineno": ia.reference_lineno,
                "ia.always_clone_with_fresh_id": ia.always_clone_with_fresh_id,
            }
            # Never reset: the counter runs on from parse to parse.  Read here
            # so a session whose labels stay apart can put it back.
            self._label_counter = ip.label_counter

            # Reset to clean defaults
            ip.error_list = []
            ip.stack = []
            ip.special_attribute = None
            ip.parent_object = None
            ip.global_attribute = None
            ip.common_attribute = None
            ip.importer = None
            iu.filename = None
            iu.ivy_language_version = token_stream.ENGINE_LANGUAGE_VERSION
            ia.lf_counter = 0
            ia.reference_lineno = None
            ia.always_clone_with_fresh_id = False
        except BaseException:
            self._lock_acquired = False
            _parser_lock_holder = None
            _ivy_state_lock.release()
            raise

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Restore saved Ivy parser globals and release the parser lock."""
        global _parser_lock_holder
        try:
            import ivy.ivy_ast as ia
            import ivy.ivy_parser as ip
            import ivy.ivy_utils as iu

            # Put back first: no restore below can then keep it from being done.
            if self._labels_apart:
                ip.label_counter = self._label_counter
            ip.error_list = self._saved["ip.error_list"]
            ip.stack = self._saved["ip.stack"]
            ip.special_attribute = self._saved["ip.special_attribute"]
            ip.parent_object = self._saved["ip.parent_object"]
            ip.global_attribute = self._saved["ip.global_attribute"]
            ip.common_attribute = self._saved["ip.common_attribute"]
            ip.importer = self._saved["ip.importer"]
            iu.filename = self._saved["iu.filename"]
            iu.ivy_language_version = self._saved["iu.ivy_language_version"]
            ia.lf_counter = self._saved["ia.lf_counter"]
            ia.reference_lineno = self._saved["ia.reference_lineno"]
            ia.always_clone_with_fresh_id = self._saved["ia.always_clone_with_fresh_id"]
        except Exception:
            logger.error(
                "CRITICAL: Failed to restore Ivy parser global state. "
                "Subsequent parses may be corrupted.",
                exc_info=True,
            )
        finally:
            if self._lock_acquired:
                _parser_lock_holder = None
                _ivy_state_lock.release()
        return False  # don't suppress exceptions


class IvyParserWrapper:
    """Safe wrapper around ivy_parser.parse() with state isolation.

    Args:
        resolve_callback: Optional callback matching the signature
            ``(include_name: str, from_file: str) -> Optional[str]``.
            When set, the parser delegates ``include`` resolution to this
            callback before falling back to the built-in same-dir / stdlib
            search.  Typically wired to :meth:`IncludeResolver.resolve`.
        stdlib_resolve_callback: Optional ``(include_name: str) ->
            Optional[str]``, typically :meth:`IncludeResolver.resolve_stdlib`.
            Used for the stdlib half of the built-in fallback. Without it
            that half reaches the *installed* ivy package, which can be an
            older copy of the standard library than the workspace's.
    """

    def __init__(
        self,
        resolve_callback: Optional[Callable[[str, str], Optional[str]]] = None,
        stdlib_resolve_callback: Optional[Callable[[str], Optional[str]]] = None,
    ) -> None:
        """Store the optional include-resolution callbacks."""
        self._resolve_callback = resolve_callback
        self._stdlib_resolve_callback = stdlib_resolve_callback

    def _stdlib_path(self, name: str) -> Optional[str]:
        """Resolve *name* against the standard library.

        Args:
            name: The bare module name from ``include X``, without ``.ivy``.

        Returns:
            An existing absolute path, or None when the module is not in the
            standard library this parser should be reading.

        A supplied resolver's answer is final: it resolves against the same
        stdlib the workspace stages from, so falling back to the installed
        package afterwards would reintroduce precisely the mismatch the
        resolver exists to prevent -- two copies of one module, silently
        differing in arity.
        """
        if self._stdlib_resolve_callback is not None:
            return self._stdlib_resolve_callback(name)
        std_dir = ivy_stdlib_dir()
        if std_dir is None:
            # ivy_stdlib_dir already logged why; say which module went unresolved.
            logger.warning(
                "Could not resolve stdlib module %r: Ivy reported no stdlib directory",
                name,
            )
            return None
        candidate = os.path.join(std_dir, name + ".ivy")
        return candidate if os.path.isfile(candidate) else None

    def parse_labels_apart(
        self,
        source: str,
        filename: str = "<string>",
        timeout: Optional[float] = None,
        holder: Optional[str] = None,
    ) -> ParseResult:
        """Parse as :meth:`parse` does, leaving Ivy's label counter where it was.

        For a parse whose rows join no index (:class:`ParserSession`,
        ``labels_apart``): the index's own later parses then number their
        monitors and assertions as they would have without it.

        Args:
            source: Ivy source code to parse.
            filename: Logical filename for error messages.
            timeout: Seconds to wait for the parser lock.  ``None`` uses the
                default.
            holder: Label stamped on the parser lock while this parse holds
                it.  ``None`` uses the current thread's name.

        Returns:
            The parse, as :meth:`parse` gives it.

        Raises:
            TimeoutError: If the lock cannot be acquired within *timeout*.
        """
        return self.parse(
            source, filename, timeout=timeout, holder=holder, labels_apart=True
        )

    def parse(
        self,
        source: str,
        filename: str = "<string>",
        timeout: Optional[float] = None,
        holder: Optional[str] = None,
        labels_apart: bool = False,
    ) -> ParseResult:
        """Parse Ivy source with full global state isolation.

        Args:
            source: Ivy source code to parse.
            filename: Logical filename for error messages.
            timeout: Seconds to wait for the parser lock.  ``None`` uses
                the default.  Use a short value (e.g. 0.5) for UI features
                that can fall back to cached data.
            holder: Label stamped on the parser lock while this parse holds
                it.  ``None`` uses the current thread's name.
            labels_apart: True leaves Ivy's label counter where this parse
                found it (:class:`ParserSession`), for a parse whose rows join
                no index.

        Raises:
            TimeoutError: If the lock cannot be acquired within *timeout*.

        Never raises for parse errors — captures those into ParseResult.
        """
        try:
            import ivy.ivy_parser as ip
            import ivy.ivy_utils as iu
        except (ImportError, ModuleNotFoundError) as exc:
            raise RuntimeError(
                f"Z3 is required but not available: {exc}. "
                "Install via 'pip install z3-solver'."
            ) from exc

        with ParserSession(timeout=timeout, holder=holder, labels_apart=labels_apart):
            iu.filename = filename
            # The file being parsed, by real path: Ivy's include guard is by
            # bare name and never holds it, so an include cycle would read it
            # a second time.  The resolver answers real paths.
            root_path = os.path.realpath(filename) if os.path.isfile(filename) else None

            def _lsp_importer(name: str):
                """Resolve and parse an included module."""
                fname = name + ".ivy"
                current_file = iu.filename or filename
                candidate = None

                # Try resolve callback first (covers all 4 levels:
                # same-dir, staging, workspace root, stdlib)
                if self._resolve_callback is not None:
                    candidate = self._resolve_callback(name, current_file)

                # A lint-oriented callback may answer "this include resolves"
                # with a marker rather than a loadable path.  Degrade to the
                # built-in search instead of aborting the parse, but say so:
                # that search reaches the installed ivy package's stdlib,
                # which can be an older copy than the workspace one and can
                # therefore supply a different definition of the same module.
                if candidate is not None and not os.path.isfile(candidate):
                    logger.warning(
                        "Include callback returned a non-file path for %r "
                        "(from %s): %r -- falling back to the built-in search",
                        name,
                        current_file,
                        candidate,
                    )
                    candidate = None

                # Fallback: original 2-level search (same dir + stdlib)
                if candidate is None:
                    from_dir = os.path.dirname(os.path.abspath(current_file))
                    candidate = os.path.join(from_dir, fname)
                    if not os.path.isfile(candidate):
                        candidate = self._stdlib_path(name)

                if candidate is None or not os.path.isfile(candidate):
                    raise iu.IvyError(
                        None,
                        "module {} not found".format(fname),
                    )
                if root_path is not None and os.path.realpath(candidate) == root_path:
                    # An include cycle leads back to the file being parsed: it
                    # is read once, as itself, as Ivy reads a module a test
                    # includes.  The empty parse pushes the frame Ivy's include
                    # rule pops after the importer returns.
                    logger.debug(
                        "Include %r from %s is the file being parsed; not read again",
                        name,
                        current_file,
                    )
                    with iu.SourceFile(candidate):
                        return ip.parse("", nested=True)
                try:
                    with open(candidate) as f:
                        content = f.read()
                except UnicodeDecodeError as exc:
                    # The decoder's own error names neither the file nor a line.
                    line = exc.object.count(b"\n", 0, exc.start) + 1
                    raise iu.IvyError(
                        SimpleNamespace(lineno=iu.Location(candidate, line)),
                        f"the file is not {exc.encoding.upper()} text "
                        f"(byte 0x{exc.object[exc.start]:02x})",
                    ) from exc
                with iu.SourceFile(candidate):
                    return ip.parse(content, nested=True)

            ip.importer = _lsp_importer

            # Suppress Redefining errors during parse.  Ivy raises one
            # when two files in the include closure each declare the
            # same name, and it would abort the parse.  We patch
            # report_error to skip them so the AST builds successfully.
            # The file being parsed is never one of the two: the importer
            # above refuses an include of it, so it is read once.
            from ivy.ivy_parser import Redefining

            _orig_report_error = ip.report_error

            def _filtered_report_error(error):
                if isinstance(error, Redefining):
                    return
                _orig_report_error(error)

            ip.report_error = _filtered_report_error

            try:
                ast = ip.parse(source)
                return ParseResult(ast=ast, errors=[], success=True, filename=filename)
            except iu.ErrorList as e:
                from ivy_lsp.infra.utils.ivy_output import format_ivy_errors

                logger.debug(
                    "Parse errors for %s (%d error(s)): %s",
                    filename,
                    len(e.errors),
                    format_ivy_errors(list(e.errors)),
                )
                return ParseResult(
                    ast=None,
                    errors=list(e.errors),
                    success=False,
                    filename=filename,
                )
            except iu.IvyError as e:
                logger.debug("Parse error for %s: %s", filename, e)
                return ParseResult(
                    ast=None,
                    errors=[e],
                    success=False,
                    filename=filename,
                )
            except Exception as e:
                logger.warning(
                    "Unexpected parse error for %s: %s", filename, e, exc_info=True
                )
                return ParseResult(
                    ast=None,
                    errors=[e],
                    success=False,
                    filename=filename,
                )
            finally:
                ip.report_error = _orig_report_error
