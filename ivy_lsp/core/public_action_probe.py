"""The child side of the public-action probe (Engine Landing 67, R1).

:meth:`ivy_lsp.core.ivy_run.IvyRunner.probe` runs :func:`main` in a
subprocess under ``sys.executable``, from the staged file's directory, with
the file's basename as the one argument::

    import sys; from ivy_lsp.core.public_action_probe import main; sys.exit(main())

:func:`main` loads the file once, as ``ivy_check``'s ``main`` does, then walks
``ivy_check``'s own per-isolate loop (``check_module``,
``ivy/ivy_check.py:888-941``) without ever calling ``check_isolate``, so no
solver query is made. It prints one :data:`RESULT_MARKER` line holding a JSON
object, last on stdout, after whatever Ivy prints first (``import
ivy.ivy_check`` itself prints ``starting ivy_check...``)::

    {"status": "ok", "isolates": {<name>: {"actions": [<bare name>, ...],
                                           "skipped": null | <reason>,
                                           "skip_detail": null | <phrase>,
                                           "error": null | <Ivy's error>,
                                           "crashed": null | <how Ivy died>}}}
    {"status": "load_failed", "message": <Ivy's error>}

Each isolate's entry is exactly one of four kinds: checkable (``actions``
listed, the other four null); skipped (``actions`` empty, ``skipped`` a key of
:data:`SKIP_REASONS`, ``skip_detail`` its phrase); failed (``actions`` empty,
``error`` the error of Ivy's own that its ``create_isolate`` raised, or printed
before it exited there); or crashed (``actions`` empty, ``crashed`` the exception of
Python's, with none of Ivy's before it, that ``create_isolate`` died on, or its exit
with no error printed).
``load_failed`` is only for the module load itself: one isolate's failure never
hides another's actions (the controller's Ruling 7).

**No Ivy import at module level.** The server process imports
:data:`RESULT_MARKER` and :data:`SKIP_REASONS` from here, and ``import
ivy.ivy_check`` prints to stdout and registers Ivy's parameters, so every Ivy
import lives inside :func:`main`. ``tests/test_public_action_probe.py``
pins that in a fresh interpreter. Nothing here imports ``ivy_lsp.mcp``.

**The child imports this file from the working tree.** As with the compile
worker, a live server's probe child runs whatever this file says now, not what
the server loaded. The parent validates the result line against the shape
above, so a child from another revision reads as ``unparseable``, never as a
wrong success.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import sys
import traceback
from typing import Any

#: Prefix of the one result line; the parent reads the last line carrying it.
RESULT_MARKER = "@@ivy-lsp:public-action-probe@@ "

#: Why ``ivy_check`` never checks an action of an isolate: the closed
#: vocabulary of 67 R1/R3 plus the controller's Ruling 6 (``method``), code ->
#: a phrase a caller can quote. ``method``'s phrase is a template; an entry's
#: ``skip_detail`` is the phrase with ``{method}`` filled in.
SKIP_REASONS: dict[str, str] = {
    "extract": "it is an extract, so nothing in it is verified",
    "trusted": "it is a trusted isolate, which ivy_check never checks",
    "isolate_proof": (
        "it has an isolate proof, which ivy_check checks by the proof, "
        "never action by action"
    ),
    "method": "it is checked by method {method}, which ignores action=",
}

# `check_module`'s dispatch (ivy_check.py:924-937): these methods go to a model
# checker or a converter, never to `check_isolate`, so `action=` is never read.
# Any other method, `ic` included, reaches `check_isolate`.
_ACTIONLESS_METHODS = frozenset({"convert_to_mypyvy", "mc", "vmt"})
_ACTIONLESS_METHOD_PREFIX = "bmc["

# The first error that Ivy printed, with any place before it, and what follows.
_PRINTED_ERROR = re.compile(r"^(?:[^\n]*: )?error: .*", re.MULTILINE | re.DOTALL)


def _entry(
    actions: list[str] | None = None,
    skipped: str | None = None,
    method: str | None = None,
    error: str | None = None,
    crashed: str | None = None,
) -> dict[str, Any]:
    return {
        "actions": actions or [],
        "skipped": skipped,
        "skip_detail": (
            SKIP_REASONS[skipped].format(method=method) if skipped else None
        ),
        "error": error,
        "crashed": crashed,
    }


def _ivys_own(exc: BaseException | None) -> BaseException | None:
    """The exception of the ``ivy`` package in *exc*'s traceback, or None.

    Ivy raises some errors of a model with a class that is no ``IvyError`` of
    ``ivy_utils``, such as ``ivy.logic.SortError``, whatever it derives from. The
    chain is followed as a traceback prints it, so an error of Python's that came
    out of one of Ivy's counts too. Any other error of Python's, or of this
    package's, says nothing of the model. A chain may lead back to one of its own
    exceptions, and it then ends there.
    """
    seen: set[int] = set()
    while exc is not None and type(exc).__module__.partition(".")[0] != "ivy":
        if id(exc) in seen:
            return None
        seen.add(id(exc))
        if exc.__cause__ is not None or exc.__suppress_context__:
            exc = exc.__cause__
        else:
            exc = exc.__context__
    return exc


def _last_words(exc: BaseException) -> str:
    """The text that ends the traceback of *exc*: the class, and any message."""
    return "".join(traceback.format_exception_only(exc)).strip()


def _exit_words(exc: SystemExit, printed: str) -> str:
    """Say how Ivy exited when it printed no error: the status, the last line."""
    lines = printed.strip().splitlines()
    ending = f"after it printed: {lines[-1]}" if lines else "and said nothing"
    return f"Ivy exited with {exc.code!r} {ending}"


def _emit(payload: dict[str, Any]) -> None:
    print(RESULT_MARKER + json.dumps(payload, sort_keys=True), flush=True)


def main() -> int:
    """Probe the ``.ivy`` file named on the command line; print one result line.

    The load copies ``ivy_check.main`` (``ivy/ivy_check.py:955-968``): the
    SIGINT default, ``ivy_alpha.test_bottom = False``, ``read_params()``, the
    argument check, and ``source_file(..., create_isolate=False)`` inside
    ``im.Module()``. One deliberate departure: ``source_file`` and
    ``ErrorPrinter`` print an ``IvyError`` and ``sys.exit(1)``, which would
    leave no result line and make a load failure indistinguishable from a
    crash. So ``source_file``'s body (``SourceFile``, ``ivy_load_file``, the
    module name) is inlined, and a load ``IvyError`` is printed as Ivy prints
    it and then reported as ``load_failed``. The load catches ``IvyError``
    only, as ``ErrorPrinter`` does: any other exception is a traceback here
    as in ``ivy_check``, and the parent reads the missing line as
    ``unparseable``.

    Per isolate, in ``sorted(im.module.isolates)`` order as ``check_module``
    visits them when no ``isolate=`` is given:

    - an empty ``verified()`` (every ``extract``) -> ``skipped: "extract"``;
    - a ``TrustedIsolateDef`` -> ``skipped: "trusted"``;
    - otherwise ``with im.module.copy(): create_isolate(name)``, and then:

      - an ``IvyError`` from it -> ``error``: Ivy's message. Only this isolate
        fails, as ``ivy_check isolate=<another>`` builds only that other one
        (Ruling 7). It is not printed, so the file's ``diagnostics`` never
        carry another isolate's error;
      - another exception from it whose class is Ivy's own, such as
        ``ivy.logic.SortError``, or that came out of one -> ``error``: the text
        that would end the traceback of Ivy's own, which is the class alone when
        there is no message;
      - Ivy printing an error and exiting -> ``error``: that error, which is
        kept out of the output as an ``IvyError`` is;
      - any other exception from it, or an exit with no error printed ->
        ``crashed``: the text that would end the traceback, or how Ivy exited.
        It says nothing of the model;
      - ``get_isolate_method`` (read, as ``check_module`` reads it, after
        ``create_isolate``) naming ``mc``, ``vmt``, ``convert_to_mypyvy`` or
        ``bmc[...]`` -> ``skipped: "method"``: those never reach
        ``check_isolate`` (Ruling 6);
      - an isolate proof, which routes ``check_isolate`` to the proof checker
        and never reads ``action=`` -> ``skipped: "isolate_proof"``;
      - else the isolate's ``public_actions`` with ``ext:`` stripped, sorted.

    ``check_isolate_completeness`` is not run: ``check_module`` runs it only
    when no ``isolate=`` is given, and a per-action check always names one.

    Returns:
        The exit status: 0 after an ``ok`` line, 1 after a ``load_failed``
        line (``ivy_check`` exits 1 on the same error).
    """
    import signal

    signal.signal(signal.SIGINT, signal.SIG_DFL)

    # `ivy_check` is imported once, never run as `-m`: it registers its
    # Parameters here exactly as the checker's own run does, so the probe sees
    # the parameter defaults the checker would.
    from ivy import ivy_alpha, ivy_ast, ivy_check, ivy_compiler, ivy_init, ivy_isolate
    from ivy import ivy_module as im
    from ivy import ivy_utils as iu

    ivy_alpha.test_bottom = False
    ivy_init.read_params()
    if len(sys.argv) != 2 or not sys.argv[1].endswith("ivy"):
        ivy_check.usage()
    filename = sys.argv[1]

    with im.Module():
        try:
            with iu.SourceFile(filename):
                ivy_compiler.ivy_load_file(
                    ivy_init.open_read(filename), create_isolate=False
                )
                im.module.name = filename[: filename.rindex(".")]
        except iu.IvyError as exc:
            if not hasattr(exc, "filename"):
                exc.filename = filename
            print(str(exc))
            _emit({"status": "load_failed", "message": str(exc)})
            return 1

        isolates: dict[str, dict[str, Any]] = {}
        for name in sorted(im.module.isolates):
            idef = im.module.isolates[name]
            if len(idef.verified()) == 0:
                isolates[name] = _entry(skipped="extract")
                continue
            if isinstance(idef, ivy_ast.TrustedIsolateDef):
                isolates[name] = _entry(skipped="trusted")
                continue
            # The copy is restored on leaving the block, so a failed isolate
            # leaves the loaded module as it was for the next one.
            with im.module.copy():
                printed = io.StringIO()
                failed: dict[str, Any] | None = None
                try:
                    with contextlib.redirect_stdout(printed):
                        ivy_isolate.create_isolate(name)
                except iu.IvyError as exc:
                    failed = _entry(error=str(exc))
                except SystemExit as exc:
                    reported = _PRINTED_ERROR.search(printed.getvalue())
                    if reported is None:
                        failed = _entry(crashed=_exit_words(exc, printed.getvalue()))
                    else:
                        failed = _entry(error=reported.group().strip())
                        printed.truncate(reported.start())
                except Exception as exc:
                    own = _ivys_own(exc)
                    failed = (
                        _entry(crashed=_last_words(exc))
                        if own is None
                        else _entry(error=_last_words(own))
                    )
                said = printed.getvalue()
                # Ivy may stop in the middle of a line, and the result line, or the
                # next isolate's text, must open one of its own.
                print(said, end="\n" if said and not said.endswith("\n") else "")
                if failed is not None:
                    isolates[name] = failed
                    continue
                method = ivy_check.get_isolate_method(name)
                if method in _ACTIONLESS_METHODS or method.startswith(
                    _ACTIONLESS_METHOD_PREFIX
                ):
                    isolates[name] = _entry(skipped="method", method=method)
                    continue
                if im.module.isolate_proof is not None:
                    isolates[name] = _entry(skipped="isolate_proof")
                    continue
                actions = {
                    action[len("ext:") :] if action.startswith("ext:") else action
                    for action in im.module.public_actions
                }
                isolates[name] = _entry(actions=sorted(actions))

    _emit({"status": "ok", "isolates": isolates})
    return 0
