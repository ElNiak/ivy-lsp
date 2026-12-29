"""The deep trace wraps the engine's functions, but not the ones that write its records.

A wrapped logging function would record its own calls beside those a reader looks for.
The trace changes the engine's modules in place, so it runs in a process of its own.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from tests.helpers.mcp_child import ivy_lsp_root

pytestmark = pytest.mark.unit

_TRACE = """
import importlib, inspect, json, pkgutil, sys

import ivy_lsp
from ivy_lsp.infra import observability
from ivy_lsp.infra.observability import enable_package_instrumentation

names = [m.name for m in pkgutil.walk_packages(
    observability.__path__, observability.__name__ + ".")]
names += [observability.__name__, "ivy_lsp.infra.config", "ivy_lsp.infra.utils.hashing"]


def functions(name):
    module = importlib.import_module(name)
    held = {}
    for key, value in vars(module).items():
        if getattr(value, "__module__", None) != name:
            continue
        if inspect.isfunction(value):
            held[f"{name}.{key}"] = value
        elif inspect.isclass(value):
            held.update({f"{name}.{key}.{m}": f for m, f in vars(value).items()
                         if inspect.isfunction(f)})
    return held


before = {name: functions(name) for name in names}
enable_package_instrumentation("ivy_lsp")
wrapped = []
for name in names:
    now = functions(name)
    wrapped += [f for f, was in before[name].items() if now[f] is not was]
print(json.dumps({"names": names, "wrapped": wrapped}))
"""


def test_the_deep_trace_wraps_no_logging_or_config_function() -> None:
    done = subprocess.run(
        [sys.executable, "-c", _TRACE],
        env={**os.environ, "PYTHONPATH": ivy_lsp_root()},
        capture_output=True,
        text=True,
        timeout=100,
    )
    assert done.returncode == 0, done.stderr
    seen = json.loads(done.stdout.splitlines()[-1])
    assert "ivy_lsp.infra.observability.session" in seen["names"]
    # The control: a module outside the two is wrapped, so the trace did run.
    assert seen["wrapped"], "the trace wrapped nothing"
    assert {name.rsplit(".", 1)[0] for name in seen["wrapped"]} == {
        "ivy_lsp.infra.utils.hashing"
    }
