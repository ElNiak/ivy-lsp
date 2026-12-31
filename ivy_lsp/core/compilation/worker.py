"""Subprocess worker for isolated Ivy compilation.

Launched indirectly via ``compiler_manager._worker_entry()`` trampoline.
Runs the full Ivy compiler pipeline in an isolated process, extracts
a :class:`CompiledModuleIR`, and sends it back via a
``multiprocessing.Connection`` pipe.
"""

from __future__ import annotations

import hashlib
import io
import os
import sys
import time
from multiprocessing.connection import Connection
from typing import Optional

from ivy_lsp.core.compilation.ir import CompiledModuleIR
from ivy_lsp.infra.observability import get_logger
from ivy_lsp.infra.utils.child_python import use_the_library_of_z3s_package

logger = get_logger(__name__)


def scratch_path_for(scratch_dir: str, filename: str, content_hash: str) -> str:
    """Compute the private scratch-file path for one compile.

    Both the worker (which writes the file) and :class:`CompilerManager`
    (which unlinks it afterward) call this so they always agree on the
    path without any extra round trip through the result pipe.

    Args:
        scratch_dir: Per-manager private temp directory
            (``CompilerManager._scratch_dir``).
        filename: The original (real) source file path -- only its
            basename is used, so the scratch file's extension and display
            name match the source it was compiled from.
        content_hash: ``hashlib.sha256(source.encode()).hexdigest()`` of
            the exact source text being compiled.

    Returns:
        The absolute path of the scratch file for this compile.
    """
    return os.path.join(
        scratch_dir, f"{content_hash[:16]}-{os.path.basename(filename)}"
    )


class _LimitedWriter(io.TextIOBase):
    """Captures the first *limit* lines written, then silently discards the rest.

    Used to replace sys.stderr in worker subprocesses so that the Ivy
    compiler's "redefining" warnings (2500+ lines per file) don't flood
    the log while still preserving the first *limit* lines for diagnostics.
    """

    def __init__(self, limit: int = 50) -> None:
        self._limit = limit
        self._lines: list[str] = []
        self._count = 0
        self._buf = ""

    def write(self, s: str) -> int:
        if self._count >= self._limit:
            return len(s)
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if self._count < self._limit:
                self._lines.append(line)
                self._count += 1
        return len(s)

    def flush(self) -> None:
        pass

    def getvalue(self) -> str:
        """Return captured lines joined by newlines."""
        lines = list(self._lines)
        if self._buf and self._count < self._limit:
            lines.append(self._buf)
        return "\n".join(lines)

    @property
    def truncated(self) -> bool:
        return self._count >= self._limit


def _record_install(canonical_root: Optional[str], real_stderr) -> Optional[str]:
    """Record this worker's Ivy install; return its origin for the DIAG line.

    Never raises, so a recording failure never costs the compile: it is logged
    at WARNING and the origin reads as None. On a mismatch the one-line
    message also goes to *real_stderr*, because the logging WARNING reaches
    only the worker's stderr capture, which a successful compile discards.

    Args:
        canonical_root: The parent's canonical Ivy root, or None.
        real_stderr: The stream that was ``sys.stderr`` before the capture
            replaced it, or None.

    Returns:
        The recorded ``ivy.ivy_check`` origin, or None when unknown.
    """
    try:
        # Imported here, not at module top: the spawned child imports this
        # module from the working tree, and a broken import must cost only
        # the record.
        from ivy_lsp.core.environment import record_ivy_install

        install = record_ivy_install("compile_worker", canonical_root=canonical_root)
    except Exception as exc:
        logger.warning(
            "Compile worker could not record its Ivy install (canonical_root=%s): "
            "%s: %s",
            canonical_root,
            type(exc).__name__,
            exc,
        )
        return None
    if install.match is False and real_stderr is not None:
        try:
            real_stderr.write(install.mismatch_message() + "\n")
            real_stderr.flush()
        except (OSError, ValueError) as write_err:
            logger.debug("Could not write the Ivy mismatch line: %s", write_err)
    return install.origin


def compiler_worker(
    source: str,
    filename: str,
    result_conn: Connection,
    cwd: Optional[str],
    scratch_dir: str,
    canonical_root: Optional[str] = None,
) -> None:
    """Run the full Ivy compilation pipeline in an isolated process.

    1. Set CWD to *cwd* (for include resolution; *filename*'s siblings and
       any layered includes are resolved relative to it), import Ivy, and
       record which Ivy this process imported.
    2. Write source to a private scratch file under *scratch_dir* -- never
       into *cwd*, which in production holds symlinks to real protocol
       ``.ivy`` files -- and load it via ``ivy_load_file`` (matching the
       ``ivyc`` code path) instead of ``ivy_from_string``.
    3. Extract :class:`CompiledModuleIR` from the populated Module.
    4. Send the IR back via *result_conn*.

    Never raises -- sends a failed IR on any exception.

    Args:
        source: The Ivy source text to compile.
        filename: The original (real) source file path. Used for the
            module name, error messages (via ``iu.SourceFile``), and to
            name the scratch file.
        result_conn: Pipe end to send the resulting
            :class:`CompiledModuleIR` back to the parent process.
        cwd: Directory to ``chdir`` into before compiling, so relative
            includes resolve the same way they would for a real build.
            ``None`` means no ``chdir`` (compile in the worker's own CWD).
        scratch_dir: Private per-manager temp directory to write this
            compile's source into. Required -- the worker never falls
            back to writing elsewhere.
        canonical_root: The parent's canonical Ivy root, recorded as-is.
            It defaults to None (the worker computes its own) because a
            running parent loaded before this parameter existed passes
            only the five arguments above.
    """
    # --- FD isolation ---
    # stdout is the JSON-RPC pipe back to the parent; any write corrupts it.
    # stderr inherits the parent's stderr and floods it with "redefining" warnings.
    # The real stderr is kept for the one line that must reach it (an Ivy
    # install mismatch); the capture is discarded on a successful compile.
    _real_stderr = sys.stderr
    _captured_stderr = _LimitedWriter(50)
    sys.stdout = open(os.devnull, "w")  # noqa: SIM115 — intentional devnull redirect
    sys.stderr = _captured_stderr  # type: ignore[assignment]

    start = time.monotonic()
    try:
        if cwd:
            os.chdir(cwd)

        # The folder may come from someone else, and Z3 would look there first.
        use_the_library_of_z3s_package()
        import ivy.ivy_compiler as ic
        import ivy.ivy_logic as il
        import ivy.ivy_module as im
        import ivy.ivy_utils as iu

        # Never raises; warns when the imported Ivy is not the canonical one.
        origin = _record_install(canonical_root, _real_stderr)

        # --- Step 8: Diagnostic instrumentation ---
        # `ivy.__file__` is None under the production (namespace) install, so
        # the DIAG line names the recorded ivy_check origin instead.
        logger.debug(
            "DIAG: subprocess env — ivy_check origin=%s, "
            "std_include_dir=%s, "
            "ivy_version=%s, "
            "cwd=%s, "
            "scratch_dir=%s",
            origin,
            iu.get_std_include_dir(),
            iu.get_string_version(),
            os.getcwd(),
            scratch_dir,
        )
        # Check stdlib files exist
        std_dir = iu.get_std_include_dir()
        for name in ("collections.ivy", "collections_impl.ivy", "order.ivy"):
            path = os.path.join(std_dir, name)
            logger.debug("DIAG: stdlib %s exists=%s", path, os.path.isfile(path))

        # Monkey-patch import_module to trace every include resolution
        _orig_import_module = getattr(ic, "import_module", None)

        if _orig_import_module is not None:

            def _traced_import_module(name: str):  # type: ignore[no-untyped-def]
                fname = name + ".ivy"
                cwd_path = os.path.join(os.getcwd(), fname)
                std_path = os.path.join(iu.get_std_include_dir(), fname)
                logger.debug(
                    "DIAG: import_module(%r) — cwd_exists=%s std_exists=%s",
                    name,
                    os.path.isfile(cwd_path),
                    os.path.isfile(std_path),
                )
                try:
                    result = _orig_import_module(name)
                    logger.debug("DIAG: import_module(%r) — SUCCESS", name)
                    return result
                except Exception as exc:
                    logger.debug("DIAG: import_module(%r) — FAILED: %s", name, exc)
                    raise

            ic.import_module = _traced_import_module  # type: ignore[attr-defined]

        # Stdlib resolution: no longer symlinked into cwd. import_module()
        # (ivy_compiler.py) already falls back to get_std_include_dir()
        # when a module isn't found in the CWD, so nothing needs staging
        # here -- and staging it meant writing into a directory that, in
        # production, holds symlinks to real protocol files. Layered
        # staging (a later ticket) links the stdlib per layer instead.

        # --- ivyc-equivalent initialization ---
        # These match what ivy_to_cpp.main_int does for target=test.
        # Without them, ivy_from_string() fails on symbol resolution
        # for imported actions, struct destructors, and sort interpretations.
        iso = None
        ivy_ast = None
        try:
            import ivy.ivy_actions as ia
            import ivy.ivy_ast as ivy_ast
            import ivy.ivy_isolate as iso
            import ivy.ivy_solver as slv

            ia.set_determinize(True)
            slv.set_use_native_enums(True)
            iso.set_interpret_all_sorts(True)
            ic.set_verifying(False)
        except (ImportError, AttributeError) as init_err:
            logger.debug("Optional ivyc init flags unavailable: %s", init_err)

        iu.set_parameters(
            {
                "coi": "false",
                "create_imports": "true",
                "enforce_axioms": "true",
                "ui": "none",
                "isolate_mode": "test",
                "assume_invariants": "false",
                "keep_destructors": "true",
            }
        )

        # Write source to a private scratch file so ivy_load_file sees a
        # real file object, matching ivyc's source_file() code path
        # exactly. This avoids ivy_from_string()'s StringIO path, which
        # causes "vector undefined in instantiation" errors due to PLY
        # parser state divergence in subprocess contexts -- and it must
        # never be *cwd*, which in production holds symlinks to real
        # protocol files (writing through the symlink would edit them).
        basename = os.path.basename(filename)
        content_hash = hashlib.sha256(source.encode()).hexdigest()
        scratch_path = scratch_path_for(scratch_dir, filename, content_hash)
        with open(scratch_path, "w") as wf:
            wf.write(source)

        with im.Module():
            # Add _generating symbol for test target (QUIC tests use this)
            try:
                im.module.sig.add_symbol(  # type: ignore[union-attr]
                    "_generating", il.BooleanSort()
                )
            except (AttributeError, TypeError) as sym_err:
                logger.debug("Could not add _generating symbol: %s", sym_err)

            # Match ivyc's source_file(): SourceFile context + real file.
            # SourceFile(filename) uses the *original* path -- it only sets
            # the module-global used in error messages, so diagnostics
            # still point at the real file even though the parser reads
            # the scratch copy.
            with iu.SourceFile(filename):
                with open(scratch_path, "r") as sf:
                    ic.ivy_load_file(sf, create_isolate=False)
                try:
                    im.module.name = basename[  # type: ignore[union-attr]
                        : basename.rindex(".")
                    ]
                except ValueError:
                    im.module.name = basename  # type: ignore[union-attr]

            # Isolate selection (outside SourceFile context, matching ivyc)
            isolate = ic.isolate.get()
            if isolate is not None:
                isolates = [isolate]
            else:
                assert ivy_ast is not None, "ivy_ast import failed earlier"
                extracts = [
                    (x, y)
                    for x, y in im.module.isolates.items()  # type: ignore[union-attr]
                    if isinstance(y, ivy_ast.ExtractDef)
                ]
                if not extracts:
                    isol = ivy_ast.ExtractDef(
                        ivy_ast.Atom("extract"), ivy_ast.Atom("this")
                    )
                    isol.with_args = 1  # type: ignore[attr-defined]
                    im.module.isolates["extract"] = isol  # type: ignore[union-attr]
                    isolates = ["extract"]
                else:
                    isolates = [ex[0] for ex in extracts]

            # Per-isolate processing (matching ivyc line 8747)
            try:
                if isolates and iso is not None:
                    iso.create_isolate(isolates[0])
                    im.module.labeled_axioms.extend(  # type: ignore[union-attr]
                        im.module.labeled_props
                    )
                    im.module.labeled_props = []  # type: ignore[union-attr]
            except Exception as iso_err:
                logger.debug(
                    "Isolate creation failed (non-fatal for LSP): %s",
                    iso_err,
                )

            duration = time.monotonic() - start

            from ivy_lsp.core.compilation.extractor import extract_compiled_module_ir

            ir = extract_compiled_module_ir(im.module, il.sig, filename, duration)
        result_conn.send(ir)
    except Exception as exc:
        logger.warning("Compilation failed for %s: %s", filename, exc, exc_info=True)
        duration = time.monotonic() - start
        errors = [str(exc)]
        # Include captured compiler stderr for diagnostics
        captured = _captured_stderr.getvalue()
        if captured:
            errors.append(f"compiler stderr (first 50 lines):\n{captured}")
        ir = CompiledModuleIR.empty(filename, errors=errors, duration=duration)
        try:
            result_conn.send(ir)
        except OSError:
            logger.debug("Could not send error IR for %s: pipe broken", filename)
    finally:
        try:
            result_conn.close()
        except OSError:
            logger.debug("Could not close connection for %s", filename)
