"""A compiler manager that compiles nothing and answers at once."""

from __future__ import annotations

from ivy_lsp.core.compilation.ir import CompiledModuleIR


class FakeCompilerManager:
    """CompilerManager stub that calls back immediately.

    Args:
        results: The compiled module each file's compile delivers, by path. A file
            it does not name gets an empty one.
    """

    def __init__(self, results=None):
        self._results = results or {}
        self.compile_calls = []

    def compile_async(self, source, filepath, callback):
        self.compile_calls.append(filepath)
        ir = self._results.get(filepath, CompiledModuleIR.empty(filepath))
        callback(ir)

    def get_cached(self, filepath):
        return self._results.get(filepath)

    def cached_count(self, filepaths, cancelled=None):
        return sum(1 for f in filepaths if self.get_cached(f) is not None)

    def get_stats(self):
        return {
            "cachedFiles": len(self._results),
            "activeProcesses": 0,
            "maxConcurrent": 1,
        }

    def shutdown(self):
        pass
