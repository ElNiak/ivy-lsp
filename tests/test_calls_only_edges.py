"""The semantic model's only edges are CALLS.

A call is every action Ivy compiles as one inside an action's, a monitor's or an
``implement``'s body: a ``call`` statement, and an inline call, an action named inside
an expression (an assignment's right side, a ``var`` initialiser, a condition, a
call's argument, a requirement), which Ivy runs before the statement that uses its
result. A bare name Ivy reads as the body's parameter, return or local is never a
call; a dotted one through such a value is a method call (``TestMethodCalls``). A
``while`` condition, a string, or anything in ``after init`` is never a call. A call's
source is the declaration whose body holds it, found by position; a call in a monitor
(``before``/``after``/``around X``) or in ``implement X`` is a call by X. Its target is
the name Ivy resolves from where the call is written: the innermost enclosing object
that declares the name's first part supplies the prefix, else the name stands as
written. The target is looked up in the caller's own file, then in its File scope,
with one edge to each holder that is an action. A build that has no test scopes (the
MCP server's rebuild from source) uses each file's own include lines, followed
transitively. Both extractors give the same edges for the same text: the regex path,
which builds every stored model from the precomputed rows, and the parser path of a
live build. An action calling itself gives a self-edge. A model stored at format 18
holds edge types this engine no longer declares, and one stored at 19 lacks every
inline call and the bare ``f(y);``, ``(a,b) := f(x)`` and ``call x := f(y)``
statements (Ivy's parser makes them calls; the old regex path read only
``call name``), and one stored at 21 lacks every call made in a module's body, so
each such index is refused before any pickle is read.
"""

from __future__ import annotations

import gzip
import json
import os
import pickle
from pathlib import Path
from typing import Dict, Iterable, Set, Tuple

import ivy.ivy_ast  # noqa: F401
import pytest

from ivy_lsp.core.semantic.edges import SemanticEdgeType
from ivy_lsp.core.semantic.model_builder import build_semantic_model
from ivy_lsp.core.semantic.nodes import SymbolNode
from ivy_lsp.core.workspace.context import WorkspaceContext
from ivy_lsp.core.workspace.detection import WorkspaceConfig
from ivy_lsp.infra.config import reset_config
from ivy_lsp.lsp.index_builder import IndexBuilder
from tests.helpers.call_edges import (
    Edge,
    End,
    build_live,
    build_stored,
    calls_of,
    edges_of,
    end_of,
    file_scopes,
    folder_resolver,
    ivy_files_in,
    stored_rows,
    write_texts,
)
from tests.helpers.navigation_texts import (
    COPIED_LOCALS,
    FIELD_CHAINS,
    FIELD_READS,
    METHODS,
    NAV_FILES,
    PAIR_READS,
    STATE_READS,
    VARIANT_COPY,
)

pytestmark = pytest.mark.unit


NAV_EDGES: Set[Edge] = {
    (("frame.ping.handle", "frames.ivy"), ("frame.ping.log_ping", "frames.ivy")),
    (("frame.ack.handle", "frames.ivy"), ("frame.ack.log_ack", "frames.ivy")),
    (("frame.ack.handle", "frames.ivy"), ("frame.ack.audit", "frames.ivy")),
    (("frame.ack.handle", "frames.ivy"), ("foo", "behavior.ivy")),
    (("first", "misc.ivy"), ("log_a", "misc.ivy")),
    (("holder.inner", "misc.ivy"), ("holder.log_c", "misc.ivy")),
    (("rec", "misc.ivy"), ("rec", "misc.ivy")),
    (("user", "misc.ivy"), ("log_a", "misc.ivy")),
    (("user", "misc.ivy"), ("getv", "misc.ivy")),
    (("ext_send", "misc.ivy"), ("log_b", "misc.ivy")),
}

# Every form Ivy compiles as a call, each in an action of its own, and the names it
# never reads as one. `fv` and `g` are functions; `handle`, `ready` and `absv` are
# actions that a parameter or a local shares a name with.
INLINE = """#lang ivy1.7

type cid

individual st : cid
individual st2 : cid

function fv(X:cid) : cid
function g(X:cid) : cid

action f(c:cid) returns (r:cid) = {
    r := c
}
action h(c:cid)
action z returns (r:cid)
action log_a(c:cid)
action handle returns (r:cid)
action ready returns (b:bool)
action two(c:cid) returns (a:cid, b:cid)
action absv(c:cid) returns (r:cid)
action pred(c:cid) returns (b:bool)
action ext(c:cid)
action k(handle:cid)

action a_assign(c:cid) = {
    st := f(c)
}

action a_var(c:cid) = {
    var x := f(c);
    st := x
}

action a_nested(c:cid) = {
    st := g(f(c))
}

action a_if(c:cid) = {
    if f(c) = c {
        st := c
    }
}

action a_require(c:cid) = {
    require f(c) = c;
    st := c
}

action a_callarg(c:cid) = {
    call h(f(c))
}

action a_zero = {
    st := z
}

before h {
    st := f(c)
}

implement ext {
    st := f(c)
}

action a_bare(c:cid) = {
    log_a(c);
    st := c
}

action a_tuple(c:cid) = {
    (st, st2) := two(c)
}

action a_callassign(c:cid) = {
    call st := f(c)
}

action a_abs(c:cid) = {
    var absv := absv(c);
    st := absv
}

action a_fv(c:cid) = {
    st := fv(c)
}

action a_param(handle:cid) = {
    st := handle
}

action a_local(c:cid) = {
    var ready := true;
    if ready {
        st := c
    }
}

action a_var_scope(c:cid) = {
    if c = c {
        var ready := true;
        st := c
    };
    if ready {
        st := c
    }
}

action a_while(c:cid) = {
    while pred(c) {
        st := f(c)
    }
}

action a_string(c:cid) = {
    st := "handle"
}

action a_label(c:cid) = {
    require [ready] pred(c);
    st := c
}

action a_native(c:cid) = {
    <<< `log_a`(`c`); >>>
}

action a_some(c:cid) = {
    if some ready:cid. ready = c {
        st := ready
    } else {
        if ready {
            st := c
        }
    }
}

action a_some_then(c:cid) = {
    if some ready:cid. ready = c {
        st := ready
    }
}

before k {
    st := handle
}

after init {
    st := z
}
"""

INLINE_FILES = {"inline.ivy": INLINE}


def _inline(source: str, target: str) -> Edge:
    return ((source, "inline.ivy"), (target, "inline.ivy"))


INLINE_EDGES: Set[Edge] = {
    _inline("a_assign", "f"),
    _inline("a_var", "f"),
    _inline("a_nested", "f"),
    _inline("a_if", "f"),
    _inline("a_require", "f"),
    _inline("a_callarg", "h"),
    _inline("a_callarg", "f"),
    _inline("a_zero", "z"),
    _inline("h", "f"),
    _inline("ext", "f"),
    _inline("a_bare", "log_a"),
    _inline("a_tuple", "two"),
    _inline("a_callassign", "f"),
    _inline("a_abs", "absv"),
    _inline("a_label", "pred"),
    _inline("a_some", "ready"),
    _inline("a_while", "f"),
    _inline("a_var_scope", "ready"),
}

# A name whose only holder in the caller's File scope is a function: an action of that
# name sits in a file outside the scope.
FUNCTION_FILES = {
    "types.ivy": "#lang ivy1.7\n\ntype cid\n",
    "fn_caller.ivy": (
        "#lang ivy1.7\n\ninclude types\n\nindividual st : cid\n"
        "function dup(X:cid) : cid\n\n"
        "action go3(c:cid) = {\n    st := dup(c)\n}\n\n"
        "action go4(c:cid) = {\n    call dup(c)\n}\n"
    ),
    "fn_far.ivy": (
        "#lang ivy1.7\n\ninclude types\n\naction dup(c:cid) returns (r:cid)\n"
    ),
}

FUNCTION_SCOPES = {"fn_caller.ivy": {"fn_caller.ivy", "types.ivy"}}

SCOPE_FILES = {
    "types.ivy": "#lang ivy1.7\n\ntype cid\n",
    "caller.ivy": (
        "#lang ivy1.7\n\ninclude types\n\naction go(c:cid) = {\n    call bar(c)\n}\n"
    ),
    "sib1.ivy": "#lang ivy1.7\n\ninclude types\n\naction bar(c:cid)\n",
    "sib2.ivy": "#lang ivy1.7\n\ninclude types\n\naction bar(c:cid)\n",
    "outside.ivy": "#lang ivy1.7\n\ninclude types\n\naction bar(c:cid)\n",
    "own.ivy": (
        "#lang ivy1.7\n\ninclude types\n\naction bar(c:cid)\n\n"
        "action go2(c:cid) = {\n    call bar(c)\n}\n"
    ),
}

# As if one test included caller, sib1 and sib2, and another own, sib1 and sib2.
SCOPES = {
    "caller.ivy": {"caller.ivy", "types.ivy", "sib1.ivy", "sib2.ivy"},
    "own.ivy": {"own.ivy", "types.ivy", "sib1.ivy", "sib2.ivy"},
}


@pytest.fixture(autouse=True)
def _fresh_config():
    reset_config()
    yield
    reset_config()


def _from(edges: Iterable[Edge], qualified_name: str) -> Set[End]:
    return {dst for src, dst in edges if src[0] == qualified_name}


class TestTheEdgeTypes:
    def test_calls_is_the_only_edge_type(self):
        assert [member.name for member in SemanticEdgeType] == ["CALLS"]

    def test_a_built_model_holds_calls_edges_only(self, tmp_path):
        root = write_texts(tmp_path, NAV_FILES)
        model = build_stored(root, {})
        kinds = {etype for etype, _src, _dst in edges_of(model)}
        assert kinds == {SemanticEdgeType.CALLS}
        assert model.edge_count() == len(calls_of(model))


class TestTheStoredPath:
    """The rows an index build stores, read by the regex extractor."""

    def test_every_call_edge(self, tmp_path):
        root = write_texts(tmp_path, NAV_FILES)
        assert (
            calls_of(
                build_stored(root, {"behavior.ivy": {"behavior.ivy", "frames.ivy"}})
            )
            == NAV_EDGES
        )

    def test_the_source_is_the_declaration_holding_the_call(self, tmp_path):
        root = write_texts(tmp_path, NAV_FILES)
        calls = calls_of(build_stored(root, {}))
        assert _from(calls, "frame.ping.handle") == {
            ("frame.ping.log_ping", "frames.ivy")
        }
        assert ("frame.ack.log_ack", "frames.ivy") in _from(calls, "frame.ack.handle")

    def test_a_monitor_call_is_a_call_by_the_monitored_action(self, tmp_path):
        root = write_texts(tmp_path, NAV_FILES)
        calls = calls_of(build_stored(root, {}))
        assert ("frame.ack.audit", "frames.ivy") in _from(calls, "frame.ack.handle")
        assert ("frame.ack.audit", "frames.ivy") not in _from(
            calls, "frame.ping.handle"
        )

    def test_a_top_level_monitor_resolves_from_where_it_is_written(self, tmp_path):
        root = write_texts(tmp_path, NAV_FILES)
        calls = calls_of(
            build_stored(root, {"behavior.ivy": {"behavior.ivy", "frames.ivy"}})
        )
        assert ("foo", "behavior.ivy") in _from(calls, "frame.ack.handle")
        assert ("frame.ack.foo", "frames.ivy") not in _from(calls, "frame.ack.handle")

    def test_an_implement_call_is_a_call_by_the_implemented_action(self, tmp_path):
        root = write_texts(tmp_path, NAV_FILES)
        assert _from(calls_of(build_stored(root, {})), "ext_send") == {
            ("log_b", "misc.ivy")
        }

    def test_braces_in_comments_and_native_code_do_not_end_a_body(self, tmp_path):
        root = write_texts(tmp_path, NAV_FILES)
        calls = calls_of(build_stored(root, {}))
        assert _from(calls, "first") == {("log_a", "misc.ivy")}
        assert _from(calls, "holder.inner") == {("holder.log_c", "misc.ivy")}

    def test_an_action_calling_itself_gives_a_self_edge(self, tmp_path):
        root = write_texts(tmp_path, NAV_FILES)
        assert _from(calls_of(build_stored(root, {})), "rec") == {("rec", "misc.ivy")}

    def test_a_var_initialiser_call_gives_an_edge(self, tmp_path):
        root = write_texts(tmp_path, NAV_FILES)
        assert _from(calls_of(build_stored(root, {})), "user") == {
            ("log_a", "misc.ivy"),
            ("getv", "misc.ivy"),
        }

    def test_after_init_gives_no_edge(self, tmp_path):
        root = write_texts(tmp_path, NAV_FILES)
        calls = calls_of(build_stored(root, {}))
        assert ("reset", "misc.ivy") not in {dst for _src, dst in calls}


class TestTheFileScope:
    def test_each_holder_in_the_file_scope_gets_an_edge_and_none_outside(
        self, tmp_path
    ):
        root = write_texts(tmp_path, SCOPE_FILES)
        calls = calls_of(build_stored(root, SCOPES))
        assert _from(calls, "go") == {("bar", "sib1.ivy"), ("bar", "sib2.ivy")}

    def test_the_callers_own_file_comes_first(self, tmp_path):
        root = write_texts(tmp_path, SCOPE_FILES)
        calls = calls_of(build_stored(root, SCOPES))
        assert _from(calls, "go2") == {("bar", "own.ivy")}

    def test_a_build_without_test_scopes_uses_the_files_own_include_closure(
        self, tmp_path
    ):
        root = write_texts(tmp_path, SCOPE_FILES)
        calls = calls_of(build_live(root, None))
        assert _from(calls, "go") == set()
        assert _from(calls, "go2") == {("bar", "own.ivy")}


class TestBothExtractorsAgree:
    def test_the_parser_path_gives_the_stored_paths_edges(self, tmp_path):
        root = write_texts(tmp_path, NAV_FILES)
        scopes = {"behavior.ivy": {"behavior.ivy", "frames.ivy"}}
        assert calls_of(build_live(root, scopes)) == calls_of(
            build_stored(root, scopes)
        )

    def test_the_parser_path_with_no_scopes_gives_the_same_edges_here(self, tmp_path):
        root = write_texts(tmp_path, NAV_FILES)
        assert calls_of(build_live(root, None)) == NAV_EDGES

    def test_two_builds_give_the_same_edges(self, tmp_path):
        root = write_texts(tmp_path, SCOPE_FILES)
        assert calls_of(build_stored(root, SCOPES)) == calls_of(
            build_stored(root, SCOPES)
        )

    def test_merging_two_models_adds_no_edge(self, tmp_path):
        (tmp_path / "nav").mkdir()
        (tmp_path / "scope").mkdir()
        nav = write_texts(tmp_path / "nav", NAV_FILES)
        scope = write_texts(tmp_path / "scope", SCOPE_FILES)
        first, second = build_stored(nav, {}), build_stored(scope, SCOPES)
        expected = calls_of(first) | calls_of(second)
        first.merge_from(second)
        assert calls_of(first) == expected


class TestCallHierarchyReadsCallsOnly:
    def test_incoming_calls_of_a_callee_name_its_true_caller(self, tmp_path):
        from ivy_lsp.lsp.navigation.call_hierarchy import get_incoming_calls

        root = write_texts(tmp_path, NAV_FILES)
        model = build_stored(root, {})
        results = get_incoming_calls(
            None, "frame.ack.log_ack", os.path.join(root, "frames.ivy"), model=model
        )
        # One item, named by its leaf, on frame.ack.handle's 0-based row line 15.
        assert [r.from_.name for r in results] == ["handle"]
        assert results[0].from_.uri.endswith("frames.ivy")
        assert results[0].from_.range.start.line == 15
        assert all(r.from_.range.start.line != 7 for r in results)


class TestTheIndexBuildUsesTheFileScope:
    """The stored model's File scope comes from the build's own test scopes."""

    def test_a_stored_call_reaches_every_holder_in_the_tests_closure(self, tmp_path):
        proto = tmp_path / "protocol-testing" / "p"
        (proto / "p_stack").mkdir(parents=True)
        (proto / "p_tests").mkdir()
        for name in ("types.ivy", "caller.ivy", "sib1.ivy", "sib2.ivy", "outside.ivy"):
            (proto / "p_stack" / name).write_text(SCOPE_FILES[name])
        (proto / "p_tests" / "p_go_test.ivy").write_text(
            "#lang ivy1.7\n\ninclude caller\ninclude sib1\ninclude sib2\n\nexport go\n"
        )
        config = WorkspaceConfig(workspace_root=str(tmp_path), detected_by="test")
        summary = IndexBuilder(str(tmp_path), config).build_protocol(str(proto))
        assert summary["status"] == "ok", summary
        with gzip.open(
            str(proto / ".ivy-index" / "semantic_model.pickle.gz"), "rb"
        ) as fh:
            model = pickle.load(fh)
        assert _from(calls_of(model), "go") == {
            ("bar", "sib1.ivy"),
            ("bar", "sib2.ivy"),
        }


def _assert_refused_unread(tmp_path: Path, monkeypatch, version: int) -> None:
    """An index stored at *version* is refused by its number before a pickle is read."""
    marker = {
        "version": 3,
        "workspace_layers": [{"id": "default", "include_paths": ["protocol-testing"]}],
    }
    (tmp_path / ".ivyworkspace").write_text(json.dumps(marker))
    monkeypatch.delenv("IVY_WORKSPACE_ROOT", raising=False)
    home = tmp_path / "protocol-testing" / "bgp"
    home.mkdir(parents=True)
    # A source keeps the load from setting the directory aside as empty.
    (home / "bgp.ivy").write_text("#lang ivy1.7\n")
    index_dir = home / ".ivy-index"
    index_dir.mkdir()
    (index_dir / "manifest.json").write_text(
        json.dumps({"version": version, "protocol": "bgp", "files": {}})
    )
    # Pickles no engine can read: a load that read one before checking the
    # format would quarantine it (renamed ``<name>.corrupt-<stamp>``).
    pickles = ("semantic_model.pickle.gz", "requirement_graph.pickle.gz")
    for name in pickles:
        (index_dir / name).write_bytes(gzip.compress(b"not a pickle"))
    ctx = WorkspaceContext.load(str(tmp_path))
    assert "bgp" not in ctx.protocol_indexes
    assert ctx.index_refusals["bgp"].startswith(f"its format version is {version};")
    assert sorted(p.name for p in index_dir.iterdir()) == sorted(
        ["manifest.json", *pickles]
    )


class TestAnIndexStoredAtFormat18:
    """A model stored at 18 holds edge types this engine no longer declares."""

    def test_is_refused_before_its_pickles_are_read(self, tmp_path, monkeypatch):
        _assert_refused_unread(tmp_path, monkeypatch, 18)


class TestAnIndexStoredAtFormat19:
    """A model stored at 19 lacks every inline call."""

    def test_is_refused_before_its_pickles_are_read(self, tmp_path, monkeypatch):
        _assert_refused_unread(tmp_path, monkeypatch, 19)


@pytest.fixture
def build(edge_build):
    """The stored build in one run of a test, the live build in the other."""
    return edge_build


class TestInlineCalls:
    """Every action Ivy compiles as a call inside a body gives an edge on both paths."""

    def _calls(self, build, tmp_path) -> Set[Edge]:
        return calls_of(build(write_texts(tmp_path, INLINE_FILES), {}))

    @pytest.mark.parametrize(
        "source,targets",
        [
            ("a_assign", {"f"}),
            ("a_var", {"f"}),
            ("a_if", {"f"}),
            ("a_require", {"f"}),
            ("a_callarg", {"h", "f"}),
            ("a_label", {"pred"}),
            ("a_some", {"ready"}),
            ("a_while", {"f"}),
            ("a_var_scope", {"ready"}),
        ],
    )
    def test_an_inline_call_gives_an_edge(self, build, tmp_path, source, targets):
        assert _from(self._calls(build, tmp_path), source) == {
            (t, "inline.ivy") for t in targets
        }

    def test_a_nested_call_reaches_the_action_and_not_the_function(
        self, build, tmp_path
    ):
        assert _from(self._calls(build, tmp_path), "a_nested") == {("f", "inline.ivy")}

    def test_a_zero_argument_action_named_without_parentheses_is_a_call(
        self, build, tmp_path
    ):
        assert _from(self._calls(build, tmp_path), "a_zero") == {("z", "inline.ivy")}

    def test_a_monitor_and_an_implement_credit_the_action_they_attach_to(
        self, build, tmp_path
    ):
        calls = self._calls(build, tmp_path)
        assert _from(calls, "h") == {("f", "inline.ivy")}
        assert _from(calls, "ext") == {("f", "inline.ivy")}

    @pytest.mark.parametrize(
        "source,target",
        [("a_bare", "log_a"), ("a_tuple", "two"), ("a_callassign", "f")],
    )
    def test_each_call_form_ivys_parser_makes(self, build, tmp_path, source, target):
        assert _from(self._calls(build, tmp_path), source) == {(target, "inline.ivy")}

    def test_a_local_declared_from_a_call_of_its_own_name(self, build, tmp_path):
        # `var absv := absv(c)`: the right side calls the action; `st := absv`
        # after it reads the local (Ivy's `loc:absv`).
        assert _from(self._calls(build, tmp_path), "a_abs") == {("absv", "inline.ivy")}

    @pytest.mark.parametrize(
        "source",
        [
            "a_fv",
            "a_param",
            "a_local",
            "a_some_then",
            "a_string",
            "a_native",
            "k",
            "init",
        ],
    )
    def test_no_edge(self, build, tmp_path, source):
        """No edge for a name Ivy never compiles as a call or a call nothing credits."""
        # A function, a parameter, a local, an ``if some`` binder used only in
        # its then-block, a string, native code, a monitor's parameter, ``after init``
        # and a call to ``init``, which the fixture does not declare.
        assert _from(self._calls(build, tmp_path), source) == set()

    def test_every_form_gives_exactly_these_edges(self, build, tmp_path):
        assert self._calls(build, tmp_path) == INLINE_EDGES


class TestTheTargetIsAnAction:
    """Only a holder that is an action receives an edge, for every reference."""

    def test_an_inline_name_held_only_by_a_function_gives_no_edge(
        self, build, tmp_path
    ):
        root = write_texts(tmp_path, FUNCTION_FILES)
        assert _from(calls_of(build(root, FUNCTION_SCOPES)), "go3") == set()

    def test_a_call_statement_to_a_function_gives_no_edge(self, build, tmp_path):
        root = write_texts(tmp_path, FUNCTION_FILES)
        assert _from(calls_of(build(root, FUNCTION_SCOPES)), "go4") == set()


class TestBothExtractorsAgreeOnEveryForm:
    def test_the_parser_path_gives_the_stored_paths_edges(self, tmp_path):
        root = write_texts(tmp_path, INLINE_FILES)
        assert calls_of(build_live(root, None)) == calls_of(build_stored(root, {}))


# A module's members, copied by instances in another file. Ivy compiles a member only
# as each instance's copy, expanded where the instance is written: a member's name
# takes the copy's prefix, a parameter becomes the instance's argument, and any other
# name resolves by the prefix rule from the ``instance`` line (``w.d``'s ``shared`` is
# ``w.shared``; ``a``'s is the top-level one, never the module's declaring object's).
MODULES = """#lang ivy1.7

action recv_x(n:bool) = {}
action shared(n:bool) = {}
action target(x:bool) = {}
action init_only(n:bool) = {}

object holder = {
    action shared(n:bool) = {}
    module ep(p:bool) = {
        individual flag : bool
        action set_ep(b:bool) = {
            flag := b
        }
        action behavior(b:bool) = {
            call set_ep(b);
            call recv_x(b);
            call shared(b)
        }
        after set_ep {
            call recv_x(flag)
        }
        after init {
            call init_only(p)
        }
    }
}

module caller(f) = {
    action go = {
        call f(true)
    }
}

module inner = {
    action go(b:bool) = {
        call recv_x(b)
    }
}

module outer = {
    instance i : inner
    action run(b:bool) = {
        call i.go(b)
    }
}

module plain = {
    action set_pl(b:bool) = {}
    action behave(b:bool) = {
        call set_pl(b);
        call recv_x(b)
    }
}

module lonely = {
    action go(b:bool) = {
        call recv_x(b)
    }
}

module rich(f, k) = {
    action ext(b:bool)
    implement ext {
        call recv_x(b)
    }
    specification {
        action spec_go(b:bool) = {
            call k(b)
        }
    }
    object sub = {
        action g(b:bool) = {}
        action sib(b:bool) = {
            call g(b)
        }
    }
    after sub.g {
        call recv_x(b)
    }
    instantiate plain
    action ar(b:bool) = {}
    around ar {
        call recv_x(b);
        ...
        call target(b)
    }
    after f {
        call recv_x(x)
    }
    after recv_x {
        call target(n)
    }
}
"""

COPIES = """#lang ivy1.7

include modules

instance a : holder.ep(true)
instance b : holder.ep(false)
instance c : caller(target)
instance o : outer
instance r : rich(target, shared)

object w = {
    action shared(n:bool) = {}
    instance d : holder.ep(true)
}
instance w.e : plain

object z = {
    instantiate plain
}

action drive = {
    call a.set_ep(true);
    call b.set_ep(false)
}
"""

MODULE_FILES = {"modules.ivy": MODULES, "copies.ivy": COPIES}
MODULE_SCOPES = {"copies.ivy": {"copies.ivy", "modules.ivy"}}


def _copy(source: str, target: str, target_file: str = "copies.ivy") -> Edge:
    return ((source, "copies.ivy"), (target, target_file))


MODULE_EDGES: Set[Edge] = {
    _copy("a.behavior", "a.set_ep"),
    _copy("a.behavior", "recv_x", "modules.ivy"),
    _copy("a.behavior", "shared", "modules.ivy"),
    _copy("a.set_ep", "recv_x", "modules.ivy"),
    _copy("b.behavior", "b.set_ep"),
    _copy("b.behavior", "recv_x", "modules.ivy"),
    _copy("b.behavior", "shared", "modules.ivy"),
    _copy("b.set_ep", "recv_x", "modules.ivy"),
    _copy("c.go", "target", "modules.ivy"),
    _copy("o.i.go", "recv_x", "modules.ivy"),
    _copy("o.run", "o.i.go"),
    _copy("w.d.behavior", "w.d.set_ep"),
    _copy("w.d.behavior", "recv_x", "modules.ivy"),
    _copy("w.d.behavior", "w.shared"),
    _copy("w.d.set_ep", "recv_x", "modules.ivy"),
    _copy("z.behave", "z.set_pl"),
    _copy("z.behave", "recv_x", "modules.ivy"),
    _copy("w.e.behave", "w.e.set_pl"),
    _copy("w.e.behave", "recv_x", "modules.ivy"),
    _copy("drive", "a.set_ep"),
    _copy("drive", "b.set_ep"),
    # ``rich``: an ``implement``, a ``specification`` section, a nested object's
    # sibling call and a monitor on its member, a nested ``instantiate``, an
    # ``around``, two parameters, and monitors on a parameter and a free action
    # (credited to the action Ivy names, whose holder is in modules.ivy).
    _copy("r.ext", "recv_x", "modules.ivy"),
    _copy("r.spec_go", "shared", "modules.ivy"),
    _copy("r.sub.sib", "r.sub.g"),
    _copy("r.sub.g", "recv_x", "modules.ivy"),
    _copy("r.behave", "r.set_pl"),
    _copy("r.behave", "recv_x", "modules.ivy"),
    _copy("r.ar", "recv_x", "modules.ivy"),
    _copy("r.ar", "target", "modules.ivy"),
    (("target", "modules.ivy"), ("recv_x", "modules.ivy")),
    (("recv_x", "modules.ivy"), ("target", "modules.ivy")),
}


class TestModuleBodyCalls:
    """A call in a module's body is credited to each instance's copy, on both paths."""

    def _calls(self, build, tmp_path) -> Set[Edge]:
        return calls_of(build(write_texts(tmp_path, MODULE_FILES), MODULE_SCOPES))

    @pytest.mark.parametrize(
        "source,targets",
        [
            ("a.behavior", {"a.set_ep", "recv_x", "shared"}),
            ("b.behavior", {"b.set_ep", "recv_x", "shared"}),
        ],
    )
    def test_each_copy_calls_its_own_member_and_the_free_actions(
        self, build, tmp_path, source, targets
    ):
        own = {t for t in targets if "." in t}
        free = targets - own
        assert _from(self._calls(build, tmp_path), source) == {
            (t, "copies.ivy") for t in own
        } | {(t, "modules.ivy") for t in free}

    def test_a_copy_never_calls_another_copys_member(self, build, tmp_path):
        calls = self._calls(build, tmp_path)
        assert ("b.set_ep", "copies.ivy") not in _from(calls, "a.behavior")
        assert ("a.set_ep", "copies.ivy") not in _from(calls, "b.behavior")

    def test_a_call_through_each_instances_name_reaches_its_own_member(
        self, build, tmp_path
    ):
        assert _from(self._calls(build, tmp_path), "drive") == {
            ("a.set_ep", "copies.ivy"),
            ("b.set_ep", "copies.ivy"),
        }

    def test_a_module_monitor_is_a_call_by_the_copys_mixee(self, build, tmp_path):
        calls = self._calls(build, tmp_path)
        assert _from(calls, "a.set_ep") == {("recv_x", "modules.ivy")}
        assert _from(calls, "b.set_ep") == {("recv_x", "modules.ivy")}

    def test_a_module_parameter_is_the_instances_argument(self, build, tmp_path):
        assert _from(self._calls(build, tmp_path), "c.go") == {
            ("target", "modules.ivy")
        }

    def test_a_free_name_resolves_where_the_instance_is_written(self, build, tmp_path):
        calls = self._calls(build, tmp_path)
        assert ("w.shared", "copies.ivy") in _from(calls, "w.d.behavior")
        assert ("shared", "modules.ivy") not in _from(calls, "w.d.behavior")
        assert ("holder.shared", "modules.ivy") not in _from(calls, "a.behavior")

    def test_a_nested_instance_is_a_copy_too(self, build, tmp_path):
        calls = self._calls(build, tmp_path)
        assert _from(calls, "o.i.go") == {("recv_x", "modules.ivy")}
        assert _from(calls, "o.run") == {("o.i.go", "copies.ivy")}

    def test_an_instantiate_copy_takes_its_objects_prefix(self, build, tmp_path):
        assert _from(self._calls(build, tmp_path), "z.behave") == {
            ("z.set_pl", "copies.ivy"),
            ("recv_x", "modules.ivy"),
        }

    def test_a_dotted_instance_name_is_a_copy_too(self, build, tmp_path):
        assert _from(self._calls(build, tmp_path), "w.e.behave") == {
            ("w.e.set_pl", "copies.ivy"),
            ("recv_x", "modules.ivy"),
        }

    def test_after_init_in_a_module_gives_no_edge(self, build, tmp_path):
        # ``init_only`` is called by the module's ``after init`` and nothing else.
        calls = self._calls(build, tmp_path)
        assert _from(calls, "init") == set()
        assert {src for src, dst in calls if dst[0] == "init_only"} == set()

    def test_a_module_nobody_instantiates_gives_no_edge(self, build, tmp_path):
        # The only callers in modules.ivy are the free actions ``r``'s monitors
        # attach to (``after f``, ``after recv_x``); no module member is one.
        calls = self._calls(build, tmp_path)
        assert {src for src, _ in calls if src[1] == "modules.ivy"} == {
            ("target", "modules.ivy"),
            ("recv_x", "modules.ivy"),
        }

    def test_every_form_gives_exactly_these_edges(self, build, tmp_path):
        assert self._calls(build, tmp_path) == MODULE_EDGES


class TestBothExtractorsAgreeOnModuleCopies:
    def test_the_parser_path_gives_the_stored_paths_edges(self, tmp_path):
        root = write_texts(tmp_path, MODULE_FILES)
        assert calls_of(build_live(root, MODULE_SCOPES)) == calls_of(
            build_stored(root, MODULE_SCOPES)
        )


class TestAnIndexStoredAtFormat21:
    """A model stored at 21 lacks every call made in a module's body."""

    def test_is_refused_before_its_pickles_are_read(self, tmp_path, monkeypatch):
        _assert_refused_unread(tmp_path, monkeypatch, 21)


class TestAnIndexStoredAtFormat22:
    """A model stored at 22 lacks every call made in a library module's body."""

    def test_is_refused_before_its_pickles_are_read(self, tmp_path, monkeypatch):
        _assert_refused_unread(tmp_path, monkeypatch, 22)


class TestAnIndexStoredAtFormat23:
    """A model stored at 23 lacks every call made through a value's sort."""

    def test_is_refused_before_its_pickles_are_read(self, tmp_path, monkeypatch):
        _assert_refused_unread(tmp_path, monkeypatch, 23)


class TestAnIndexStoredAtFormat24:
    """A model stored at 24 places a copy's action rows on its module's member lines."""

    def test_is_refused_before_its_pickles_are_read(self, tmp_path, monkeypatch):
        _assert_refused_unread(tmp_path, monkeypatch, 24)


class TestAnIndexStoredAtFormat25:
    """A model stored at 25 lacks struct field rows and the calls through a field."""

    def test_is_refused_before_its_pickles_are_read(self, tmp_path, monkeypatch):
        _assert_refused_unread(tmp_path, monkeypatch, 25)


class TestAnIndexStoredAtFormat26:
    """A model stored at 26 can hold an address as a requirement's formula text."""

    def test_is_refused_before_its_pickles_are_read(self, tmp_path, monkeypatch):
        _assert_refused_unread(tmp_path, monkeypatch, 26)


class TestAnIndexStoredAtFormat27:
    """A model stored at 27 lacks the calls through a local read from a field."""

    def test_is_refused_before_its_pickles_are_read(self, tmp_path, monkeypatch):
        _assert_refused_unread(tmp_path, monkeypatch, 27)


class TestAnIndexStoredAtFormat28:
    """A model stored at 28 lacks the calls through a local copied whole."""

    def test_is_refused_before_its_pickles_are_read(self, tmp_path, monkeypatch):
        _assert_refused_unread(tmp_path, monkeypatch, 28)


class TestAnIndexStoredAtFormat29:
    """A model stored at 29 carries no format stamp of its own."""

    def test_is_refused_before_its_pickles_are_read(self, tmp_path, monkeypatch):
        _assert_refused_unread(tmp_path, monkeypatch, 29)


# A module and its instances in ONE file: Ivy places each copy's declarations on its
# ``instance`` line, and the copy's rows sit there too (engine-landing 416; the
# engine once put a copy's action rows on the module's member lines). Each copy's
# body is read as Ivy expands it at its instance, never as the file's own text
# (``holder.recv_x`` is never a target).
SAME_FILE = """#lang ivy1.7

action recv_x(n:bool) = {}
action target(x:bool) = {}

object holder = {
    action recv_x(n:bool) = {}
    module ep(f) = {
        action set_ep(b:bool) = {}
        action behavior(b:bool) = {
            call set_ep(b);
            call recv_x(b);
            call f(b)
        }
        after set_ep {
            call recv_x(b)
        }
    }
}

instance a : holder.ep(target)
instance b : holder.ep(recv_x)
"""


def _same(source: str, target: str) -> Edge:
    return ((source, "same.ivy"), (target, "same.ivy"))


SAME_FILE_EDGES: Set[Edge] = {
    _same("a.behavior", "a.set_ep"),
    _same("a.behavior", "recv_x"),
    _same("a.behavior", "target"),
    _same("a.set_ep", "recv_x"),
    _same("b.behavior", "b.set_ep"),
    _same("b.behavior", "recv_x"),
    _same("b.set_ep", "recv_x"),
}


class TestAModuleAndItsInstancesInOneFile:
    def test_each_copy_reads_the_module_as_ivy_expands_it(self, build, tmp_path):
        root = write_texts(tmp_path, {"same.ivy": SAME_FILE})
        assert calls_of(build(root, {})) == SAME_FILE_EDGES


# One module name declared in two files: each instance reads the declaration its own
# file's include closure holds, as Ivy expands it. An instance written in a declaring
# file reads that file's own declaration, even with both declarations in its scope.
TWO_DECLS_FILES = {
    "one.ivy": (
        "#lang ivy1.7\n\naction recv_one(n:bool) = {}\n\nobject holder = {\n"
        "    module ep = {\n        action behavior(b:bool) = {\n"
        "            call recv_one(b)\n        }\n    }\n}\n\n"
        "instance c : holder.ep\n"
    ),
    "two.ivy": (
        "#lang ivy1.7\n\naction recv_two(n:bool) = {}\n\nobject holder = {\n"
        "    module ep = {\n        action behavior(b:bool) = {\n"
        "            call recv_two(b)\n        }\n    }\n}\n"
    ),
    "use_one.ivy": "#lang ivy1.7\n\ninclude one\n\ninstance a : holder.ep\n",
    "use_two.ivy": "#lang ivy1.7\n\ninclude two\n\ninstance b : holder.ep\n",
}

TWO_DECLS_SCOPES = {
    "use_one.ivy": {"use_one.ivy", "one.ivy"},
    "use_two.ivy": {"use_two.ivy", "two.ivy"},
    "one.ivy": {"one.ivy", "two.ivy"},
}


class TestAModuleNameDeclaredInTwoFiles:
    def test_each_copy_reads_the_declaration_its_file_includes(self, build, tmp_path):
        root = write_texts(tmp_path, TWO_DECLS_FILES)
        assert calls_of(build(root, TWO_DECLS_SCOPES)) == {
            (("a.behavior", "use_one.ivy"), ("recv_one", "one.ivy")),
            (("b.behavior", "use_two.ivy"), ("recv_two", "two.ivy")),
            (("c.behavior", "one.ivy"), ("recv_one", "one.ivy")),
        }


# A library module with the network shims' shape (udp_impl.ivy:15): its handler,
# in a parameterized object, calls the module's bodiless callback, and a module
# action calls the object's member. The library file is no file of the build: a
# stored build is handed its rows as the index stores them, the module's row and
# the copy's attribute row inside the body, for its module declarations only.
SHIM = """#lang ivy1.7

module shim_impl(host) = {

    type socket

    object impl(me:host) = {

        action handle_recv(s:socket) = {
            call recv(me,s)
        }

        action open(x:bool) returns (s:socket) = {
        }
    }

    action open(me:host,x:bool) returns (s:socket) = {
        s := impl.open(me,x)
    }

    action recv(me:host,s:socket)

    trusted isolate iso = this

    attribute test = impl
}
"""
SHIM_FILES = {
    "net.ivy": "#lang ivy1.7\n\ninclude shim_impl\n\ntype node\n\n"
    "instance net : shim_impl(node)\n",
}
SHIM_EDGES: Set[Edge] = {
    (("net.impl.handle_recv", "net.ivy"), ("net.recv", "net.ivy")),
    (("net.open", "net.ivy"), ("net.impl.open", "net.ivy")),
}


def _shim_library(tmp_path: Path) -> Tuple[str, str]:
    """Write the protocol file and the library file; return both folders."""
    root = tmp_path / "proto"
    library = tmp_path / "lib"
    root.mkdir()
    library.mkdir()
    (library / "shim_impl.ivy").write_text(SHIM)
    return write_texts(root, SHIM_FILES), str(library)


def _library_rows(library: str):
    """The library file's rows as the index stores them, by its path."""
    from lsprotocol.types import SymbolKind

    from ivy_lsp.core.parsing.symbols import IvySymbol

    path = os.path.join(library, "shim_impl.ivy")
    lines = SHIM.splitlines()
    module = lines.index("module shim_impl(host) = {")
    test = lines.index("    attribute test = impl")
    rows = [
        IvySymbol(
            "shim_impl",
            SymbolKind.Module,
            (module, 0, module, 0),
            file_path=path,
            decl_keyword="module",
        ),
        IvySymbol(
            "net.test",
            SymbolKind.Property,
            (test, 0, test, 0),
            file_path=path,
            decl_keyword="attribute",
        ),
    ]
    return {path: (SHIM, rows)}


def _build_stored_with_library(root: str, library: str):
    return build_semantic_model(
        root=root,
        find_files_fn=ivy_files_in(root),
        include_resolver=folder_resolver(root, library),
        precomputed_extractions=stored_rows(root, library),
        scope_of=file_scopes(root, {}),
        library_files=_library_rows(library),
    )


class TestALibraryModulesCopies:
    """A copy of a library module gives its body's calls on the stored path."""

    def test_each_call_in_the_library_modules_body_is_the_copys(self, tmp_path):
        root, library = _shim_library(tmp_path)
        assert calls_of(_build_stored_with_library(root, library)) == SHIM_EDGES

    def test_the_parser_path_gives_the_stored_paths_edges(self, tmp_path):
        root, library = _shim_library(tmp_path)
        live = build_semantic_model(
            root=root,
            find_files_fn=ivy_files_in(root),
            include_resolver=folder_resolver(root, library),
        )
        assert calls_of(live) == SHIM_EDGES
        assert calls_of(_build_stored_with_library(root, library)) == calls_of(live)

    def test_no_library_row_becomes_a_node(self, tmp_path):
        root, library = _shim_library(tmp_path)
        model = _build_stored_with_library(root, library)
        files = {os.path.basename(n.file) for n in model.get_nodes_by_type(SymbolNode)}
        assert files == {"net.ivy"}


# A method call through a value, ``v.m(…)``, calls the action ``m`` of ``v``'s sort
# as Ivy's compiler finds it: ``S.m`` when declared, else ``parent(S).m`` (the sort's
# name minus its last dotted part); on a sort with variants, each variant's own ``m``
# too. ``METHODS`` (``tests/helpers/navigation_texts.py``) writes every receiver
# form; a call in a module's body is each instance copy's.
METHOD_FILES = {"methods.ivy": METHODS}
METHOD_SCOPES = {"methods.ivy": {"methods.ivy"}}

METHOD_EDGES: Set[Edge] = {
    ((source, "methods.ivy"), (target, "methods.ivy"))
    for source, target in [
        ("user.by_formal", "stream_data.append"),
        ("user.by_return", "stream_data.append"),
        ("user.by_local", "stream_data.append"),
        ("user.by_state", "stream_data.append"),
        ("user.by_inferred", "stream_data.empty"),
        ("user.by_inferred", "stream_data.append"),
        ("user.by_inferred_method", "stream_data.append"),
        ("user.by_field", "stream_data.append"),
        ("user.by_variant", "frame.handle"),
        ("user.by_variant", "frame.ack.handle"),
        ("user.by_sibling", "o.m"),
        ("user.by_tsort", "tdata.append"),
        ("user.by_call_stmt", "stream_data.append"),
        ("stream_data.push", "stream_data.append"),
        ("tdata.push", "tdata.append"),
        ("h.use", "stream_data.append"),
    ]
}


class TestMethodCalls:
    """A call through a value reaches its sort's action, on both paths."""

    def _calls(self, build, tmp_path) -> Set[Edge]:
        return calls_of(build(write_texts(tmp_path, METHOD_FILES), METHOD_SCOPES))

    def test_a_formals_method_call_reaches_its_sorts_member(self, build, tmp_path):
        # `r := s.append(c)`, with `s:stream_data` a parameter.
        assert _from(self._calls(build, tmp_path), "user.by_formal") == {
            ("stream_data.append", "methods.ivy")
        }

    def test_a_returns_method_call_reaches_its_sorts_member(self, build, tmp_path):
        # `r := r.append(c)`, with `r:stream_data` the action's return.
        assert _from(self._calls(build, tmp_path), "user.by_return") == {
            ("stream_data.append", "methods.ivy")
        }

    def test_a_typed_locals_method_call_reaches_its_sorts_member(self, build, tmp_path):
        # `var v : stream_data; v := v.append(c)`.
        assert _from(self._calls(build, tmp_path), "user.by_local") == {
            ("stream_data.append", "methods.ivy")
        }

    def test_a_state_variables_method_call_reaches_its_sorts_member(
        self, build, tmp_path
    ):
        # `sv := sv.append(c)`, with `individual sv : stream_data`.
        assert _from(self._calls(build, tmp_path), "user.by_state") == {
            ("stream_data.append", "methods.ivy")
        }

    def test_a_local_typed_by_its_initialiser_reaches_the_return_sorts_member(
        self, build, tmp_path
    ):
        # `var w := stream_data.empty`: `w` takes `empty`'s return sort; the call
        # of `empty` itself is an edge already.
        assert _from(self._calls(build, tmp_path), "user.by_inferred") == {
            ("stream_data.empty", "methods.ivy"),
            ("stream_data.append", "methods.ivy"),
        }

    def test_a_local_typed_by_a_method_call_reaches_the_return_sorts_member(
        self, build, tmp_path
    ):
        # `var w := s.append(c); w := w.append(c)`: both calls are one edge.
        assert _from(self._calls(build, tmp_path), "user.by_inferred_method") == {
            ("stream_data.append", "methods.ivy")
        }

    def test_a_receiver_of_a_sort_with_variants_reaches_the_sort_and_each_variant(
        self, build, tmp_path
    ):
        # `var f : frame; call f.handle`, with `frame.ack` a variant of `frame`.
        assert _from(self._calls(build, tmp_path), "user.by_variant") == {
            ("frame.handle", "methods.ivy"),
            ("frame.ack.handle", "methods.ivy"),
        }

    def test_a_sort_without_the_member_reaches_its_parents(self, build, tmp_path):
        # `call x.m`, with `x:o.t`: `o.t.m` is not declared, so `o.m`.
        assert _from(self._calls(build, tmp_path), "user.by_sibling") == {
            ("o.m", "methods.ivy")
        }

    def test_an_instances_named_sort_reaches_the_instances_member(
        self, build, tmp_path
    ):
        # `x := x.append(c)`, with `x:tdata.t`: `tdata.append`, never
        # `stream_data.append`.
        assert _from(self._calls(build, tmp_path), "user.by_tsort") == {
            ("tdata.append", "methods.ivy")
        }

    def test_a_call_statement_through_a_value_gives_an_edge(self, build, tmp_path):
        # `call s.append(c)`.
        assert _from(self._calls(build, tmp_path), "user.by_call_stmt") == {
            ("stream_data.append", "methods.ivy")
        }

    def test_a_modules_call_on_this_is_each_copys(self, build, tmp_path):
        # `a := a.append(c)` in `arr`, with `a:this`: the copy's sort is
        # `stream_data`.
        assert _from(self._calls(build, tmp_path), "stream_data.push") == {
            ("stream_data.append", "methods.ivy")
        }

    def test_a_modules_call_on_its_named_sort_is_each_copys(self, build, tmp_path):
        # `a := a.append(c)` in `arr_t`, with `a:t`: the copy's sort is `tdata.t`.
        assert _from(self._calls(build, tmp_path), "tdata.push") == {
            ("tdata.append", "methods.ivy")
        }

    def test_a_modules_call_on_a_parameter_sort_is_each_copys(self, build, tmp_path):
        # `y := x.append(c)` in `holder(s)`, with `x:s`: `h`'s argument is
        # `stream_data`.
        assert _from(self._calls(build, tmp_path), "h.use") == {
            ("stream_data.append", "methods.ivy")
        }

    def test_a_call_through_a_function_member_gives_no_edge(self, build, tmp_path):
        # `b := s.value(i)`: `stream_data.value` is a function.
        calls = self._calls(build, tmp_path)
        assert _from(calls, "user.by_function") == set()
        assert ("stream_data.value", "methods.ivy") not in {dst for _, dst in calls}

    def test_a_call_through_a_struct_field_reaches_the_fields_sorts_member(
        self, build, tmp_path
    ):
        # `var q := p.payload.append(c)`, with `p:pkt` and the top-level `type pkt =
        # struct { payload : stream_data }` (engine-landing 414's R4). Ivy names a
        # top-level struct's field beside it, `payload`: `pkt.payload` is not
        # declared, so the step is `parent(pkt).payload`, of sort `stream_data`.
        assert _from(self._calls(build, tmp_path), "user.by_field") == {
            ("stream_data.append", "methods.ivy")
        }

    def test_after_init_gives_no_edge(self, build, tmp_path):
        """No edge has the ``after init`` body's source, whatever the model names it."""
        # The two builds name the body differently (``init[after1]``, ``init[after2]``):
        # find it by its line.
        model = build(write_texts(tmp_path, METHOD_FILES), METHOD_SCOPES)
        line = METHODS.splitlines().index("after init {") + 1
        body = {
            end_of(model, node.id)
            for node in model.get_nodes_by_type(SymbolNode)
            if node.line == line
        }
        assert body, "the model holds no node on the after init line"
        sources = {src for src, _ in calls_of(model)}
        assert body & sources == set()
        assert {src for src in sources if src[0].startswith("init")} == set()

    def test_a_modules_own_declarations_give_no_edge(self, build, tmp_path):
        # Only the copies (`stream_data.push`, `tdata.push`, `h.use`) are sources,
        # never `arr.push`, `arr_t.push` or `holder.use`.
        calls = self._calls(build, tmp_path)
        assert {
            src
            for src, _ in calls
            if src[0].split(".")[0] in {"arr", "arr_t", "holder"}
        } == set()

    def test_every_form_gives_exactly_these_edges(self, build, tmp_path):
        assert self._calls(build, tmp_path) == METHOD_EDGES


class TestBothExtractorsAgreeOnMethodCalls:
    """Green on the base by design: both builds give today's one edge.

    ``user.by_inferred -> stream_data.empty`` is today's only edge on either build;
    once ``TestMethodCalls`` passes, this pins that both builds give every method
    call's edge alike.
    """

    def test_the_parser_path_gives_the_stored_paths_edges(self, tmp_path):
        root = write_texts(tmp_path, METHOD_FILES)
        assert calls_of(build_live(root, METHOD_SCOPES)) == calls_of(
            build_stored(root, METHOD_SCOPES)
        )


FIELD_CHAIN_FILES = {"chains.ivy": FIELD_CHAINS}

FIELD_CHAIN_EDGES: Set[Edge] = {
    ((source, "chains.ivy"), (target, "chains.ivy"))
    for source, target in [
        ("user.by_chain", "leaf.poke"),
        ("user.by_destructor", "leaf.poke"),
        ("user.by_state", "leaf.poke"),
        ("user.by_frames", "frame.handle"),
        ("user.by_frames", "frame.ack.handle"),
        ("user.by_frames", "frame.ping.handle"),
        ("user.by_parent", "h"),
    ]
}


def _symbol_kinds(model) -> Dict[str, Set[str]]:
    """Each symbol node's kinds, by its qualified name."""
    kinds: Dict[str, Set[str]] = {}
    for node in model.get_nodes_by_type(SymbolNode):
        kinds.setdefault(node.qualified_name, set()).add(node.kind)
    return kinds


class TestFieldChains:
    """A call through a field chain reaches its last field's sort's member (414)."""

    def _calls(self, build, tmp_path) -> Set[Edge]:
        return calls_of(build(write_texts(tmp_path, FIELD_CHAIN_FILES), None))

    def test_a_chain_of_fields_reaches_one_member(self, build, tmp_path):
        # `call a.b.c.poke(y)`, `a:top`: `top.b` (sort `mid`), `mid.c` (sort
        # `leaf`), so `leaf.poke` alone, never `top.poke` or `mid.poke`.
        assert _from(self._calls(build, tmp_path), "user.by_chain") == {
            ("leaf.poke", "chains.ivy")
        }

    def test_a_destructor_of_one_argument_is_a_step(self, build, tmp_path):
        # `call d.dleaf.poke(y)`, `destructor dleaf(X:dobj) : leaf`.
        assert _from(self._calls(build, tmp_path), "user.by_destructor") == {
            ("leaf.poke", "chains.ivy")
        }

    def test_a_destructor_of_two_arguments_is_no_step(self, build, tmp_path):
        """Green on the base by design (412 resolved no chain); a guard of the arity."""
        # `call d.dpair.poke(y)`, `destructor dpair(X:dobj, I:idx) : leaf`: it is
        # declared, so neither `leaf.poke` nor the parent's `poke` is reached; the
        # one-argument `dleaf` beside it is a step (`by_destructor`).
        assert _from(self._calls(build, tmp_path), "user.by_destructor_pair") == set()

    def test_a_state_variables_chain_starts_at_its_longest_declared_prefix(
        self, build, tmp_path
    ):
        # `call st.p.b.c.poke(y)`: `st.p` is the holder (sort `top`), a dotted one;
        # `st.p.b.c` is no state variable.
        assert _from(self._calls(build, tmp_path), "user.by_state") == {
            ("leaf.poke", "chains.ivy")
        }

    def test_a_frame_read_from_a_fields_array_reaches_the_frame_and_each_variant(
        self, build, tmp_path
    ):
        # `var f := p.payload.value(i)`: `fpkt.payload` (sort `frame.arr`), whose
        # copy's `value` returns `frame`; `call f.handle(y)` reaches `frame.handle`
        # and each variant's (R6).
        assert _from(self._calls(build, tmp_path), "user.by_frames") == {
            ("frame.handle", "chains.ivy"),
            ("frame.ack.handle", "chains.ivy"),
            ("frame.ping.handle", "chains.ivy"),
        }

    def test_an_application_inside_the_receiver_gives_no_edge(self, build, tmp_path):
        """No edge on the base either: the call read is the chain's first, a function.

        Its control, ``by_frames``' edge through the same ``value``, needs the walk.
        """
        # `call a.value(i).handle(y)`: Ivy calls `frame.handle` on the value, but
        # an application inside the receiver is not followed (R4).
        model = build(write_texts(tmp_path, FIELD_CHAIN_FILES), None)
        assert _from(calls_of(model), "user.by_application") == set()
        # The members it would reach are nodes, and `by_frames` reaches them.
        assert _symbol_kinds(model)["frame.arr.value"] == {"function"}
        assert ("frame.handle", "chains.ivy") in _from(
            calls_of(model), "user.by_frames"
        )

    def test_a_field_of_a_bracketed_sort_gives_no_edge(self, build, tmp_path):
        """Green on the base by design (412 resolved no chain); a guard of R5."""
        # `var w := tp.items.append(x)`, `items : vector[t]`: the step's sort is no
        # dotted name, and `vector[t].append` a library declaration's member in the
        # corpus (R5). Here it is this file's node, so only the refusal keeps the
        # call from reaching it.
        model = build(write_texts(tmp_path, FIELD_CHAIN_FILES), None)
        assert _from(calls_of(model), "user.by_vector") == set()
        assert _symbol_kinds(model)["vector[t].append"] == {"action"}

    def test_a_field_named_as_the_sorts_member_stops_the_search(self, build, tmp_path):
        # `var z := x.g`, `x:sobj`, the field `sobj.g` and the top-level action `g`:
        # Ivy finds the field first (a destructor, in `sig.symbols`), so `g` is
        # never the member. This is what `field` in `MEMBER_KINDS` changes: the
        # base, which has no node for the field row, gave `by_field_read -> g`.
        calls = self._calls(build, tmp_path)
        assert _from(calls, "user.by_field_read") == set()
        # Positive control: `x.h`, no field `sobj.h`, is the parent's `h`.
        assert _from(calls, "user.by_parent") == {("h", "chains.ivy")}

    def test_every_form_gives_exactly_these_edges(self, build, tmp_path):
        assert self._calls(build, tmp_path) == FIELD_CHAIN_EDGES


class TestBothExtractorsAgreeOnFieldChains:
    """Both builds give one ``CALLS`` set on every field-chain form.

    On the base the two builds already agree (neither resolved a chain), so this
    is red there at its second assert alone: the exact set the two builds share.
    """

    def test_the_parser_path_gives_the_stored_paths_edges(self, tmp_path):
        root = write_texts(tmp_path, FIELD_CHAIN_FILES)
        live = calls_of(build_live(root, None))
        assert live == calls_of(build_stored(root, {}))
        assert live == FIELD_CHAIN_EDGES


def _chain_rows(root: str, reading: str):
    """``chains.ivy``'s Tier 1 rows: the parser's own, or their stored copy."""
    from ivy_lsp.core.parsing.symbols import IvySymbol
    from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor

    path = os.path.join(root, "chains.ivy")
    if reading == "stored":
        return [IvySymbol.from_dict(d) for d in stored_rows(root)[path].symbols]
    result = TieredExtractor(resolve_callback=folder_resolver(root)).extract(
        FIELD_CHAINS, path
    )
    assert result.tier_used == 1, result.errors
    return result.symbols


class TestTheFieldTableIsReadFromTheRows:
    """``fields_from_rows``: each field and destructor row, its kind and step sort."""

    @pytest.mark.parametrize("reading", ["live", "stored"])
    def test_each_field_and_destructor_row_gives_its_kind_and_step_sort(
        self, tmp_path, reading
    ):
        from ivy_lsp.core.parsing import reference_extraction

        root = write_texts(tmp_path, FIELD_CHAIN_FILES)
        table = reference_extraction.fields_from_rows(_chain_rows(root, reading), 1)
        assert table == {
            "mid.c": [("field", "leaf")],
            "top.b": [("field", "mid")],
            "dobj.dleaf": [("destructor", "leaf")],
            # Two arguments: declared, no step.
            "dobj.dpair": [("destructor", None)],
            "frame.ack.n": [("field", "idx")],
            "frame.ping.m": [("field", "idx")],
            "fpkt.payload": [("field", "frame.arr")],
            # The sort as written; the resolver refuses it (R5).
            "tparams.items": [("field", "vector[t]")],
            "sobj.g": [("field", "leaf")],
        }


FIELD_READ_FILES = {"reads.ivy": FIELD_READS}

FIELD_READ_EDGES: Set[Edge] = {
    ((source, "reads.ivy"), ("leaf.poke", "reads.ivy"))
    for source in [
        "user.by_formal",
        "user.by_typed_local",
        "user.by_state",
        "user.by_function",
    ]
}


class TestALocalReadFromAField:
    """A call through a local read from a field reaches the field's sort's member.

    Ivy types ``var w := p.g`` by the field's sort, and so does each build; the
    bracketed field's guard carries a positive control on the same fixture.
    """

    def _calls(self, build, tmp_path) -> Set[Edge]:
        return calls_of(build(write_texts(tmp_path, FIELD_READ_FILES), None))

    def test_a_formals_field_read_types_the_local(self, build, tmp_path):
        # `var w := p.g; call w.poke`, `p:rec`, `g : leaf`.
        assert _from(self._calls(build, tmp_path), "user.by_formal") == {
            ("leaf.poke", "reads.ivy")
        }

    def test_a_typed_locals_field_read_types_the_local(self, build, tmp_path):
        # `var p : rec; var v := p.g; call v.poke`.
        assert _from(self._calls(build, tmp_path), "user.by_typed_local") == {
            ("leaf.poke", "reads.ivy")
        }

    def test_a_state_variables_field_read_types_the_local(self, build, tmp_path):
        # `var s := sv.g; call s.poke`, `individual sv : rec`.
        assert _from(self._calls(build, tmp_path), "user.by_state") == {
            ("leaf.poke", "reads.ivy")
        }

    def test_the_function_form_types_the_local(self, build, tmp_path):
        # `var u := rec.g(p); call u.poke`: the field applied as a function.
        assert _from(self._calls(build, tmp_path), "user.by_function") == {
            ("leaf.poke", "reads.ivy")
        }

    def test_a_field_of_a_bracketed_sort_gives_no_edge(self, build, tmp_path):
        """A bracketed field sort stays unknown; ``method_members`` refuses it too."""
        # `var z := p.items; z := z.append(x)`, `items : vector[t]`: the local's
        # sort stays unknown, though `vector[t].append` is a node of this file.
        model = build(write_texts(tmp_path, FIELD_READ_FILES), None)
        calls = calls_of(model)
        assert _from(calls, "user.by_vector") == set()
        assert _symbol_kinds(model)["vector[t].append"] == {"action"}
        # Positive control: a local read from the dotted field `g` is typed.
        assert _from(calls, "user.by_formal") == {("leaf.poke", "reads.ivy")}

    def test_every_form_gives_exactly_these_edges(self, build, tmp_path):
        assert self._calls(build, tmp_path) == FIELD_READ_EDGES


class TestADestructorOfTwoArgumentsTypesNoLocal:
    """A read through a destructor of two arguments gives its local no sort.

    The destructor takes the call's own argument as well as the value, so it is no
    step of a field chain, and a call through the local names no member: a missing
    edge, never a wrong one.
    """

    def test_its_local_gives_no_edge(self, build, tmp_path):
        calls = calls_of(build(write_texts(tmp_path, {"pairs.ivy": PAIR_READS}), None))
        assert _from(calls, "user.by_pair") == set()
        # Positive control: the one-argument `dleaf` of the same sort types its local.
        assert _from(calls, "user.by_one") == {("leaf.poke", "pairs.ivy")}


class TestBothExtractorsAgreeOnFieldReads:
    """Both builds give one ``CALLS`` set on every field-read form.

    The second assert pins the exact set the two builds share, since agreeing
    alone would hold if neither typed such a local.
    """

    def test_the_parser_path_gives_the_stored_paths_edges(self, tmp_path):
        root = write_texts(tmp_path, FIELD_READ_FILES)
        live = calls_of(build_live(root, None))
        assert live == calls_of(build_stored(root, {}))
        assert live == FIELD_READ_EDGES


STATE_READ_FILES = {"states.ivy": STATE_READS}

# Each action whose local is read from a state variable, by the form of the read.
STATE_READ_SOURCES = [
    pytest.param("user.by_individual", id="individual"),
    pytest.param("user.by_var", id="var"),
    pytest.param("user.by_parameter", id="parameter"),
    pytest.param("user.by_qualified", id="inside_an_object_read_from_outside"),
    pytest.param("o.from_inside", id="inside_an_object_read_from_inside"),
    pytest.param("user.by_table", id="applied_to_its_argument"),
    pytest.param("user.by_copy", id="a_module_copys_individual"),
    pytest.param("user.by_copy_function", id="a_module_copys_nullary_function"),
    pytest.param("user.by_parent_member", id="through_a_value_the_parents_member"),
    pytest.param("user.by_own_member", id="through_a_value_the_sorts_own_member"),
    pytest.param("user.by_applied_member", id="through_a_value_applied_to_it"),
    pytest.param("user.by_state_member", id="a_state_variables_member"),
]

STATE_READ_EDGES: Set[Edge] = {
    ((source, "states.ivy"), ("leaf.poke", "states.ivy"))
    for source in [
        "o.from_inside",
        "user.by_individual",
        "user.by_var",
        "user.by_parameter",
        "user.by_qualified",
        "user.by_table",
        "user.by_copy",
        "user.by_copy_function",
        "user.by_parent_member",
        "user.by_own_member",
        "user.by_applied_member",
        "user.by_state_member",
        "user.by_function",
    ]
} | {(("user.by_two_steps", "states.ivy"), ("rec.poke", "states.ivy"))}


class TestALocalReadFromAStateVariable:
    """A call through a local read from a state variable reaches its sort's member.

    Ivy types ``var q := sv`` by the sort of ``sv``, and so does each build, for the
    name itself and for the name read through a value; the bracketed variable's
    guard carries a positive control on the same fixture.
    """

    def _calls(self, build, tmp_path) -> Set[Edge]:
        return calls_of(build(write_texts(tmp_path, STATE_READ_FILES), {}))

    @pytest.mark.parametrize("source", STATE_READ_SOURCES)
    def test_the_call_reaches_the_variables_sorts_member(self, build, tmp_path, source):
        assert _from(self._calls(build, tmp_path), source) == {
            ("leaf.poke", "states.ivy")
        }

    def test_a_nullary_functions_read_types_the_local(self, build, tmp_path):
        # `var qf := f0; call qf.poke`, `function f0 : leaf`: its declared sort.
        assert _from(self._calls(build, tmp_path), "user.by_function") == {
            ("leaf.poke", "states.ivy")
        }

    def test_a_variable_of_a_bracketed_sort_gives_no_edge(self, build, tmp_path):
        """A bracketed variable sort stays unknown; ``method_members`` refuses it."""
        # `var z := bag; z := z.append(x)`, `individual bag : vector[t]`: the
        # local's sort stays unknown, though `vector[t].append` is a node of this file.
        model = build(write_texts(tmp_path, STATE_READ_FILES), {})
        calls = calls_of(model)
        assert _from(calls, "user.by_bracketed") == set()
        assert _symbol_kinds(model)["vector[t].append"] == {"action"}
        # Positive control: a local read from the variable `sv` of sort `leaf` is typed.
        assert _from(calls, "user.by_individual") == {("leaf.poke", "states.ivy")}

    def test_a_local_read_through_the_first_stays_untyped(self, build, tmp_path):
        # `var ta := sr; var tb := ta.g; call ta.poke; call tb.poke`, `sr : rec`,
        # `g : leaf`: `ta`, one step from the variable, reaches `rec.poke`; `tb`, read
        # through `ta`, names no member, so no edge reaches `leaf.poke`.
        assert _from(self._calls(build, tmp_path), "user.by_two_steps") == {
            ("rec.poke", "states.ivy")
        }

    def test_every_form_gives_exactly_these_edges(self, build, tmp_path):
        assert self._calls(build, tmp_path) == STATE_READ_EDGES


class TestBothExtractorsAgreeOnStateReads:
    """Both builds give one ``CALLS`` set on every state-variable read form.

    The second assert pins the exact set the two builds share, since agreeing
    alone would hold if neither typed such a local.
    """

    def test_the_parser_path_gives_the_stored_paths_edges(self, tmp_path):
        root = write_texts(tmp_path, STATE_READ_FILES)
        live = calls_of(build_live(root, None))
        assert live == calls_of(build_stored(root, {}))
        assert live == STATE_READ_EDGES


COPIED_LOCAL_FILES = {"copies.ivy": COPIED_LOCALS}

# Each action whose call goes through a copied local, by the form of the copy.
COPIED_LOCAL_SOURCES = [
    pytest.param("user.by_formal", id="a_formals_copy"),
    pytest.param("user.by_typed_local", id="a_typed_locals_copy"),
    pytest.param("user.by_call_typed", id="a_copy_of_a_local_typed_by_a_call"),
    pytest.param("user.by_field_typed", id="a_copy_of_a_local_typed_by_a_field_read"),
    pytest.param("user.by_state_typed", id="a_copy_of_a_local_typed_by_a_state_read"),
    pytest.param("user.by_copy_of_copy", id="a_copy_of_a_copy"),
    pytest.param("user.by_its_own_name", id="a_copy_of_the_formal_it_hides"),
    pytest.param("user.by_local_hiding_formal", id="a_copy_of_a_local_hiding_a_formal"),
    pytest.param("user.by_copy_then_field", id="a_field_read_through_a_formals_copy"),
    pytest.param("user.by_return_copy", id="a_return_formals_copy"),
    pytest.param(
        "user.by_outer_into_block", id="an_outer_locals_copy_in_a_nested_block"
    ),
    pytest.param("user.by_empty_application", id="a_formal_applied_to_nothing"),
    pytest.param("mc.go", id="inside_a_modules_body"),
]

COPIED_LOCAL_EDGES: Set[Edge] = {
    ((source, "copies.ivy"), ("leaf.poke", "copies.ivy"))
    for source in [
        "mc.go",
        "user.by_formal",
        "user.by_typed_local",
        "user.by_call_typed",
        "user.by_field_typed",
        "user.by_state_typed",
        "user.by_copy_of_copy",
        "user.by_its_own_name",
        "user.by_local_hiding_formal",
        "user.by_copy_then_field",
        "user.by_return_copy",
        "user.by_outer_into_block",
        "user.by_empty_application",
    ]
} | {
    (("user.by_call_typed", "copies.ivy"), ("make_leaf", "copies.ivy")),
    (("user.by_inferred_copy_then_field", "copies.ivy"), ("make_rec", "copies.ivy")),
}


class TestALocalCopiedFromAFormalOrALocal:
    """A call through a local copied from a formal or a local reaches its source's sort.

    Ivy types ``var q := p`` by the sort of ``p``, and so does each build: the copy
    takes its source's receiver, whether that is a written sort or the one the
    source's own initialiser gives. Each guard carries a positive control on the same
    fixture.
    """

    def _calls(self, build, tmp_path) -> Set[Edge]:
        return calls_of(build(write_texts(tmp_path, COPIED_LOCAL_FILES), {}))

    @pytest.mark.parametrize("source", COPIED_LOCAL_SOURCES)
    def test_the_call_reaches_the_sources_sorts_member(self, build, tmp_path, source):
        reached = {
            target
            for target in _from(self._calls(build, tmp_path), source)
            if target[0].endswith(".poke")
        }
        assert reached == {("leaf.poke", "copies.ivy")}

    def test_a_member_read_through_an_inferred_copy_stays_untyped(
        self, build, tmp_path
    ):
        # `var ai := make_rec; var bi := ai; var ci := bi.g; call ci.poke`: `bi`
        # carries `ai`'s inferred receiver, and a field read through an inferred
        # local names no member, so only the initialiser's call has an edge.
        calls = self._calls(build, tmp_path)
        assert _from(calls, "user.by_inferred_copy_then_field") == {
            ("make_rec", "copies.ivy")
        }
        # Positive control: through a formal's copy, the same field read is one step.
        assert _from(calls, "user.by_copy_then_field") == {("leaf.poke", "copies.ivy")}

    def test_a_some_binders_copy_gives_no_edge(self, build, tmp_path):
        # `if some x:leaf. ok(x) { var qx := x; call qx.poke }`: a binder's sort is
        # never read, so its copy has none either.
        calls = self._calls(build, tmp_path)
        assert _from(calls, "user.by_binder") == set()
        # Positive control: a formal's copy of the same sort is typed.
        assert _from(calls, "user.by_formal") == {("leaf.poke", "copies.ivy")}

    def test_a_copy_of_a_bracketed_sort_gives_no_edge(self, build, tmp_path):
        # `var qz := z0; qz := qz.append(e)`, `z0:vector[t]`: the source's sort is no
        # dotted name, so the copy's stays unknown, though `vector[t].append` is a
        # node of this file.
        model = build(write_texts(tmp_path, COPIED_LOCAL_FILES), {})
        calls = calls_of(model)
        assert _from(calls, "user.by_unknown_sort") == set()
        assert _symbol_kinds(model)["vector[t].append"] == {"action"}
        # Positive control: a formal's copy of a dotted sort is typed.
        assert _from(calls, "user.by_formal") == {("leaf.poke", "copies.ivy")}

    def test_every_form_gives_exactly_these_edges(self, build, tmp_path):
        assert self._calls(build, tmp_path) == COPIED_LOCAL_EDGES


class TestBothExtractorsAgreeOnCopiedLocals:
    """Both builds give one ``CALLS`` set on every copied-local form.

    The second assert pins the exact set the two builds share, since agreeing
    alone would hold if neither typed such a local.
    """

    def test_the_parser_path_gives_the_stored_paths_edges(self, tmp_path):
        root = write_texts(tmp_path, COPIED_LOCAL_FILES)
        live = calls_of(build_live(root, None))
        assert live == calls_of(build_stored(root, {}))
        assert live == COPIED_LOCAL_EDGES


# A copy written in parentheses. Ivy's parser drops them, so `var q := (p)` is the copy
# `var q := p` on both builds; a copy without parentheses is the positive control.
PARENTHESISED_COPY = """#lang ivy1.7

object leaf = {
    type this
    action poke(x:this)
}

object user = {
    action by_parenthesised(p:leaf) = {
        var q := (p);
        call q.poke
    }
    action by_whole(p:leaf) = {
        var w := p;
        call w.poke
    }
}
"""


class TestACopyInParenthesesIsTyped:
    """A copy in parentheses is typed as the copy without them is, on both builds."""

    def test_the_call_reaches_the_sources_sorts_member(self, build, tmp_path):
        root = write_texts(tmp_path, {"parenthesised.ivy": PARENTHESISED_COPY})
        calls = calls_of(build(root, {}))
        assert _from(calls, "user.by_parenthesised") == {
            ("leaf.poke", "parenthesised.ivy")
        }
        # Positive control: the copy without parentheses is typed.
        assert _from(calls, "user.by_whole") == {("leaf.poke", "parenthesised.ivy")}


# A formal applied to an argument is no copy of it: Ivy's parser reads the text,
# though its compiler refuses to apply a value (`p()`, applied to nothing, is the
# copy itself); a formal copied whole is the positive control.
APPLIED_COPY = """#lang ivy1.7

object leaf = {
    type this
    action poke(x:this)
}

object user = {
    action by_applied(p:leaf) = {
        var q := p(p);
        call q.poke
    }
    action by_whole(p:leaf) = {
        var w := p;
        call w.poke
    }
}
"""


class TestAnAppliedFormalIsNoCopy:
    """A local initialised by a formal applied to an argument stays untyped."""

    def test_the_call_through_it_gives_no_edge(self, build, tmp_path):
        calls = calls_of(
            build(write_texts(tmp_path, {"applied.ivy": APPLIED_COPY}), None)
        )
        assert _from(calls, "user.by_applied") == set()
        # Positive control: the formal copied whole types its local.
        assert _from(calls, "user.by_whole") == {("leaf.poke", "applied.ivy")}


# A formal named as an instance: Ivy renames the formal `fml:s`, so `s.append` is the
# formal's sort's member, never the instance `s`'s.
SHADOW = """#lang ivy1.7

type pos
type byte

module arr(dom,rng) = {
    type this
    action append(a:this, c:rng) returns (a:this)
}

module other(dom,rng) = {
    type this
    action append(a:this, c:rng) returns (a:this)
}

instance stream_data : arr(pos,byte)
instance s : other(pos,byte)

object user = {
    action go(s:stream_data, c:byte) = {
        s := s.append(c)
    }
}
"""


class TestAFormalShadowsAnInstanceOfItsName:
    """A receiver's written name is never looked up whole: a formal hides one."""

    def test_the_call_reaches_the_formals_sort_not_the_instance(self, build, tmp_path):
        # `s := s.append(c)`, with `s:stream_data` and `instance s : other(…)`.
        calls = calls_of(build(write_texts(tmp_path, {"shadow.ivy": SHADOW}), None))
        assert _from(calls, "user.go") == {("stream_data.append", "shadow.ivy")}


# A field chain through a formal, where the formal's own sort also declares the
# chain's last part: the chain resolves through the field, never on that part.
FIELD_TRAP = """#lang ivy1.7

type byte

object payload_t = {
    type this
    action append(a:this, c:byte) returns (a:this)
}

object pkt = {
    type this = struct {
        payload : payload_t
    }
    action append(p:this, c:byte) returns (p:this)
    action seal(p:this) returns (p:this)
}

object user = {
    action go(p:pkt, c:byte) = {
        var q := p.payload.append(c);
        p := p.seal
    }
}
"""


class TestAFieldChainReachesItsFieldsSortNeverItsLastPart:
    """A field chain (414's R4) reaches its field's sort's member, never the value's."""

    def test_the_chain_reaches_the_fields_sorts_member_and_the_direct_call_its_own(
        self, build, tmp_path
    ):
        # `p.payload.append(c)`: `pkt.payload` is the sort's own field (`S.f`, an
        # object's struct), so `payload_t.append`, though `pkt.append` exists;
        # `p := p.seal`: the direct call through the formal.
        calls = calls_of(build(write_texts(tmp_path, {"field.ivy": FIELD_TRAP}), None))
        assert _from(calls, "user.go") == {
            ("payload_t.append", "field.ivy"),
            ("pkt.seal", "field.ivy"),
        }


# A local is typed one step from a receiver Ivy types directly (a formal, a return, a
# `var v : S`); never by a member read through another inferred local (a copy of one
# carries its receiver over unchanged). Each sort's member has its
# own name.
TWO_STEPS = """#lang ivy1.7

object c_sort = {
    type this
    action poke(c:this)
}

object b_sort = {
    type this
    action next2(b:this) returns (c:c_sort)
}

object a_sort = {
    type this
    action next(a:this) returns (b:b_sort)
}

object user = {
    action two_steps(s:a_sort) = {
        var w := s.next;
        var x := w.next2;
        call x.poke
    }
}
"""


class TestALocalIsTypedOneStepOnly:
    """A local typed from a call on a formal is typed; one typed through it is not."""

    def test_a_local_two_inferences_from_a_formal_has_no_sort(self, build, tmp_path):
        # `var w := s.next` (typed, `s` a formal), `var x := w.next2` (typed, one
        # step), `call x.poke` (`x` came through the inferred `w`: no edge).
        calls = calls_of(build(write_texts(tmp_path, {"two.ivy": TWO_STEPS}), None))
        assert _from(calls, "user.two_steps") == {
            ("a_sort.next", "two.ivy"),
            ("b_sort.next2", "two.ivy"),
        }


# A `some` binder named as a typed local hides it where the binder is bound.
BINDER = """#lang ivy1.7

type byte

object stream_data = {
    type this
    action append(a:this, c:byte) returns (a:this)
    action poke(a:this)
}

object other = {
    type this
    relation q(x:this)
    action poke(a:this)
}

object user = {
    action go(c:byte) = {
        var s : stream_data;
        if some s:other. other.q(s) {
            call s.poke
        };
        s := s.append(c)
    }
}
"""


class TestASomeBinderHidesATypedLocal:
    """A call through a ``some`` binder has no edge, though a local shares its name."""

    def test_the_call_through_the_binder_gives_no_edge(self, build, tmp_path):
        # `if some s:other. other.q(s) { call s.poke }` hides `var s : stream_data`
        # in the then-block; `s := s.append(c)` after it is the local's.
        calls = calls_of(build(write_texts(tmp_path, {"binder.ivy": BINDER}), None))
        assert _from(calls, "user.go") == {("stream_data.append", "binder.ivy")}


class TestAModuleCopysVariantIsReadByBothBuilds:
    """A module copy's variant is a variant of its base on both builds.

    Engine-landing 414 reads the variants from the rows, and the copy's
    ``variant`` row sits on its ``instance`` line, so the copy's own ``m`` is a
    member of a call through the base, as Ivy's compiler reads it. 412 pinned
    D19's limitation here (the base's ``m`` alone).
    """

    def test_a_call_through_the_base_reaches_the_base_and_the_copys_member(
        self, build, tmp_path
    ):
        # `call x.m`, with `x:base` and `instance copy_ep : ep`, where `ep` holds
        # `variant this of base`.
        calls = calls_of(build(write_texts(tmp_path, {"copy.ivy": VARIANT_COPY}), None))
        assert _from(calls, "user.go") == {
            ("base.m", "copy.ivy"),
            ("copy_ep.m", "copy.ivy"),
        }


# The parser path's corner forms (Ivy's parse of each is in Task 3's `probe_parse`).
CORNERS = """#lang ivy1.7

type pos
type byte

module arr(dom,rng) = {
    type this
    action append(a:this, c:rng) returns (a:this)
    action empty returns (a:this)
}

instance stream_data : arr(pos,byte)

object frame = {
    type this
    action handle(f:this)
}

object o = {
    type t
    action m(x:t)
    action nested_local(c:byte) = {
        var v : t;
        call v.m
    }
    action nested_init = {
        var v : t := v;
        call v.m
    }
}

object user = {
    action typed_init(c:byte) = {
        var v : stream_data := stream_data.empty;
        v := v.append(c)
    }
    action shadow(s:stream_data, c:byte) = {
        var s : frame;
        call s.handle
    }
    action outer_init(w:stream_data, c:byte) = {
        var w := w.append(c);
        w := w.append(c)
    }
}
"""


class TestTheParserPathsCornerFormsAgreeWithTheStoredPath:
    """Forms no other test writes give the same explicit edges on both builds."""

    def _calls(self, build, tmp_path) -> Set[Edge]:
        return calls_of(build(write_texts(tmp_path, {"corners.ivy": CORNERS}), None))

    def test_a_sort_written_with_an_initialiser_types_the_local(self, build, tmp_path):
        # `var v : stream_data := stream_data.empty; v := v.append(c)`.
        assert _from(self._calls(build, tmp_path), "user.typed_init") == {
            ("stream_data.empty", "corners.ivy"),
            ("stream_data.append", "corners.ivy"),
        }

    def test_a_written_sort_that_is_no_dotted_name_is_read_in_its_object(
        self, build, tmp_path
    ):
        # `var v : t; call v.m` in `object o`: the sort is `o.t`, so `o.m`.
        assert _from(self._calls(build, tmp_path), "o.nested_local") == {
            ("o.m", "corners.ivy")
        }

    def test_a_nested_sort_written_with_an_initialiser_is_read_in_its_object(
        self, build, tmp_path
    ):
        # `var v : t := v; call v.m` in `object o`.
        assert _from(self._calls(build, tmp_path), "o.nested_init") == {
            ("o.m", "corners.ivy")
        }

    def test_a_local_shadows_a_formal_of_its_name(self, build, tmp_path):
        # `shadow(s:stream_data, …)` with `var s : frame; call s.handle`.
        assert _from(self._calls(build, tmp_path), "user.shadow") == {
            ("frame.handle", "corners.ivy")
        }

    def test_an_initialiser_is_read_with_the_outer_names(self, build, tmp_path):
        # `outer_init(w:stream_data, …)` with `var w := w.append(c)`: the
        # initialiser's `w` is the formal.
        assert _from(self._calls(build, tmp_path), "user.outer_init") == {
            ("stream_data.append", "corners.ivy")
        }


class TestTheLiveBuildBelowTierOneReadsVariants:
    """A live build with no include resolver reads each file at tier 2, variants too."""

    def test_a_variants_member_is_an_edge_at_tier_two(self, tmp_path):
        # `var f : frame; call f.handle`, `frame.ack` a variant of `frame`: read
        # from the lexer scan's `variant` row (`variants_from_rows`), as at Tier 1.
        root = write_texts(tmp_path, METHOD_FILES)
        records = []
        model = build_semantic_model(
            root=root,
            find_files_fn=ivy_files_in(root),
            include_resolver=None,
            scope_of=file_scopes(root, METHOD_SCOPES),
            file_records=records,
        )
        assert {record.tier for record in records} == {2}
        assert _from(calls_of(model), "user.by_variant") == {
            ("frame.handle", "methods.ivy"),
            ("frame.ack.handle", "methods.ivy"),
        }


# `while some x:ss. …` binds `x` in the loop's body, so the outer `var x : tt` is hidden
# there; the call before the loop reaches a member the loop's call does not. Ivy's
# compiler refuses a binder named as a local in scope ("redefining symbol"), so this
# pins what both builds read from a text that parses and does not compile.
WHILE_SOME = """#lang ivy1.7

type byte

object tt = {
    type this
    action m(x:this)
    action k(x:this)
}

object ss = {
    type this
    action m(x:this)
}

object user = {
    action go_loop(c:byte) = {
        var x : tt;
        call x.k;
        while some x:ss. x = x {
            call x.m
        }
    }
}
"""


class TestAWhileSomeBinderHidesATypedLocal:
    """A call through a ``while some`` binder has no edge, a local sharing its name."""

    def test_the_loops_call_through_the_binder_gives_no_edge(self, build, tmp_path):
        # `var x : tt; call x.k; while some x:ss. x = x { call x.m }`.
        calls = calls_of(build(write_texts(tmp_path, {"loops.ivy": WHILE_SOME}), {}))
        assert _from(calls, "user.go_loop") == {("tt.k", "loops.ivy")}


# A `while some` binder is bound in the loop's body, where Ivy's parser renames it: a
# name it shares with a formal is the binder there, whose sort is never read, so a call
# through it, or through a local copied from it, has no edge; past the loop's close the
# name is the formal again. Every formal here is of sort `rec`, so a call through a
# binder's name that reached a member of `rec` from inside its loop went through the
# outer name. Ivy compiles this text, and each call through a binder's name to the
# binder's own sort's member (`leaf.poke`), which neither build reads.
WHILE_SOME_BINDERS = """#lang ivy1.7

type idx
relation (X:idx < Y:idx)

object leaf = {
    type this
    action poke(x:this)
}

object rec = {
    type this
    action poke(x:this)
    action prod(x:this)
}

relation ok(X:leaf)
relation ok2(X:leaf, Y:leaf)
relation busy(X:rec)
function rank(X:leaf) : idx
individual budget : idx

action tick

module m = {
    action go(x:rec) = {
        while some x:leaf. ok(x) {
            call x.poke
        }
    }
    action cp(x:rec) = {
        while some x:leaf. ok(x) {
            var qm := x;
            call qm.poke
        }
    }
    action past(x:rec) = {
        while some x:leaf. ok(x) {
            call x.poke
        };
        call x.prod
    }
}

instance mc : m

object user = {
    action direct(x:rec) = {
        while some x:leaf. ok(x) {
            call x.poke
        }
    }
    action copied(x:rec) = {
        while some x:leaf. ok(x) {
            var q := x;
            call q.poke
        }
    }
    action parenthesised(x:rec) = {
        while some (x:leaf) ok(x) {
            call x.poke
        }
    }
    action second_binder(x:rec, y:rec) = {
        while some x:leaf, y:leaf. ok2(x,y) {
            call y.poke
        }
    }
    action second_parenthesised(x:rec, y:rec) = {
        while some (x:leaf, y:leaf) ok2(x,y) {
            call y.poke
        }
    }
    action minimized(x:rec) = {
        while some x:leaf. ok(x) minimizing rank(x) {
            call x.poke
        }
    }
    action maximized(x:rec) = {
        while some x:leaf. ok(x) maximizing rank(x) {
            call x.poke
        }
    }
    action with_clauses(x:rec) = {
        while some x:leaf. ok(x)
        invariant true
        decreases budget
        {
            call x.poke
        }
    }
    action nested(x:rec) = {
        while some x:leaf. ok(x) {
            while some x:leaf. ok(x) {
                call x.poke
            };
            call x.poke
        }
    }
    action siblings(x:rec, y:rec) = {
        while some x:leaf. ok(x) {
            call x.poke
        };
        while some y:leaf. ok(y) {
            call y.poke
        }
    }
    action nested_two_names(x:rec, y:rec) = {
        while some x:leaf. ok(x) {
            while some y:leaf. ok(y) {
                call y.poke
            };
            call y.prod
        }
    }
    action second_statement(x:rec) = {
        while some x:leaf. ok(x) {
            call tick;
            call x.poke
        }
    }
    action past_the_loop(x:rec) = {
        while some x:leaf. ok(x) {
            call x.poke
        };
        call x.prod
    }
    action other_local(x:rec) = {
        while some x:leaf. ok(x) {
            var z : rec;
            call z.poke
        }
    }
    action plain(x:rec) = {
        while busy(x) {
            call x.poke
        }
    }
    action watched(x:rec)
}

after user.watched {
    while some x:leaf. ok(x) {
        call x.poke
    };
    call x.prod
}
"""

WHILE_SOME_BINDER_FILES = {"binders.ivy": WHILE_SOME_BINDERS}

# Each action whose only call goes through a `while some` binder, by the binder's form.
WHILE_SOME_BINDER_SOURCES = [
    pytest.param("user.direct", id="a_call_through_the_binder"),
    pytest.param("user.copied", id="a_call_through_a_copy_of_the_binder"),
    pytest.param("user.parenthesised", id="a_binder_in_parentheses"),
    pytest.param("user.second_binder", id="the_second_of_two_binders"),
    pytest.param(
        "user.second_parenthesised", id="the_second_of_two_binders_in_parentheses"
    ),
    pytest.param("user.minimized", id="a_minimizing_condition"),
    pytest.param("user.maximized", id="a_maximizing_condition"),
    pytest.param("user.with_clauses", id="an_invariant_and_a_decreases_clause"),
    pytest.param("user.nested", id="two_nested_loops_binding_one_name"),
    pytest.param("user.siblings", id="two_loops_one_after_the_other"),
    pytest.param("mc.go", id="inside_a_modules_body"),
    pytest.param("mc.cp", id="a_copy_inside_a_modules_body"),
]

WHILE_SOME_BINDER_EDGES: Set[Edge] = {
    (("user.second_statement", "binders.ivy"), ("tick", "binders.ivy")),
    (("user.nested_two_names", "binders.ivy"), ("rec.prod", "binders.ivy")),
    (("user.watched", "binders.ivy"), ("rec.prod", "binders.ivy")),
    (("user.past_the_loop", "binders.ivy"), ("rec.prod", "binders.ivy")),
    (("mc.past", "binders.ivy"), ("rec.prod", "binders.ivy")),
    (("user.other_local", "binders.ivy"), ("rec.poke", "binders.ivy")),
    (("user.plain", "binders.ivy"), ("rec.poke", "binders.ivy")),
}


class TestAWhileSomeBinderHidesAFormalInTheLoopsBody:
    """A ``while some`` binder hides a formal of its name in the loop's body alone.

    Ivy renames the binder in the body, so a call through the name there never
    reaches the formal's sort, on either build; the binder's own sort is not read,
    so the call has no edge. Each guard carries a positive control on the same
    fixture.
    """

    def _calls(self, build, tmp_path) -> Set[Edge]:
        return calls_of(build(write_texts(tmp_path, WHILE_SOME_BINDER_FILES), {}))

    @pytest.mark.parametrize("source", WHILE_SOME_BINDER_SOURCES)
    def test_a_call_through_the_binder_gives_no_edge(self, build, tmp_path, source):
        model = build(write_texts(tmp_path, WHILE_SOME_BINDER_FILES), {})
        calls = calls_of(model)
        # The action is in the model: no edge is read from it, not from its absence.
        assert source in _symbol_kinds(model)
        assert _from(calls, source) == set()
        # Positive control: with no binder, the same call through the formal is typed.
        assert _from(calls, "user.plain") == {("rec.poke", "binders.ivy")}

    def test_an_inner_loops_binder_is_bound_in_its_own_body_alone(
        self, build, tmp_path
    ):
        # An outer loop binding `x` holds `while some y:leaf. … { call y.poke }` and
        # then `call y.prod`: past the inner loop's close, still in the outer one,
        # `y` is the formal.
        calls = self._calls(build, tmp_path)
        assert _from(calls, "user.nested_two_names") == {("rec.prod", "binders.ivy")}

    def test_a_monitors_body_binds_the_binder_too(self, build, tmp_path):
        # `after user.watched { while some x:leaf. … { call x.poke }; call x.prod }`:
        # the monitor has no header, so `x` past the loop is the action's own formal.
        calls = self._calls(build, tmp_path)
        assert _from(calls, "user.watched") == {("rec.prod", "binders.ivy")}

    def test_a_later_statement_of_the_body_is_in_the_binders_scope(
        self, build, tmp_path
    ):
        # `while some x:leaf. ok(x) { call tick; call x.poke }`: the binder is bound
        # to the loop's close, past the body's first statement.
        calls = self._calls(build, tmp_path)
        assert _from(calls, "user.second_statement") == {("tick", "binders.ivy")}

    def test_the_name_is_the_formal_again_past_the_loops_close(self, build, tmp_path):
        # `while some x:leaf. ok(x) { call x.poke }; call x.prod`: the second call
        # goes through the formal `x:rec`, in an object's body and in a module's.
        calls = self._calls(build, tmp_path)
        assert _from(calls, "user.past_the_loop") == {("rec.prod", "binders.ivy")}
        assert _from(calls, "mc.past") == {("rec.prod", "binders.ivy")}

    def test_a_local_declared_in_the_loops_body_keeps_its_own_sort(
        self, build, tmp_path
    ):
        # `while some x:leaf. ok(x) { var z : rec; call z.poke }`.
        calls = self._calls(build, tmp_path)
        assert _from(calls, "user.other_local") == {("rec.poke", "binders.ivy")}

    def test_every_form_gives_exactly_these_edges(self, build, tmp_path):
        assert self._calls(build, tmp_path) == WHILE_SOME_BINDER_EDGES


class TestBothExtractorsAgreeOnWhileSomeBinders:
    """Both builds give one ``CALLS`` set on each ``while some`` form the fixture holds.

    The second assert pins the exact set the two builds share, since agreeing
    alone would hold if both read the outer name.
    """

    def test_the_parser_path_gives_the_stored_paths_edges(self, tmp_path):
        root = write_texts(tmp_path, WHILE_SOME_BINDER_FILES)
        live = calls_of(build_live(root, None))
        assert live == calls_of(build_stored(root, {}))
        assert live == WHILE_SOME_BINDER_EDGES


# A `while some` condition that names an action: a loop's condition is never a call,
# whether or not it binds a name. The text parses, and Ivy's compiler refuses it, an
# action being no symbol a condition can hold.
WHILE_SOME_CONDITION = """#lang ivy1.7

object leaf = {
    type this
    action poke(x:this)
}

object rec = {
    type this
    action poke(x:this)
}

action chk(x:leaf) returns (b:bool)

object user = {
    action looped(x:rec) = {
        while some x:leaf. chk(x) {
            call x.poke
        }
    }
    action called(x:leaf) = {
        var b := chk(x)
    }
}
"""


class TestAWhileSomeConditionIsNeverACall:
    """A ``while some`` condition's names are no candidates, as any loop's are none."""

    def test_an_action_named_in_the_condition_gives_no_edge(self, build, tmp_path):
        root = write_texts(tmp_path, {"condition.ivy": WHILE_SOME_CONDITION})
        calls = calls_of(build(root, {}))
        assert _from(calls, "user.looped") == set()
        # Positive control: the same name, applied in a body, is a call.
        assert _from(calls, "user.called") == {("chk", "condition.ivy")}


# A method call through a monitor's or an `implement`'s formal, each header form the
# review tried (M7), every mixee in the same file.
MONITOR_FORMALS = """#lang ivy1.7

type pos
type byte

module arr(dom,rng) = {
    type this
    action append(a:this, c:rng) returns (a:this)
}

instance stream_data : arr(pos,byte)

object o = {
    type t
    action m(x:t)
    action b(s:t)
    action b2(s:t)
    before b2(s:t) {
        call s.m
    }
}

before o.b(s:o.t) {
    call s.m
}

object user = {
    action a(s:stream_data, c:byte)
    action k(s:stream_data)
}

after user.a {
    s := s.append(c)
}

implement user.k(s:stream_data) {
    s := s.append(0)
}
"""


class TestAMonitorsAndAnImplementsFormalsInOneFile:
    """Review M7: the valid header forms give the same exact edges on both builds."""

    def test_each_header_form_reaches_its_formals_sorts_member(self, build, tmp_path):
        # `before b2(s:t)` inside `object o` (`t` is `o.t`), `before o.b(s:o.t)` at
        # the top level, `after user.a` (the mixee's formals), and `implement
        # user.k(s:stream_data)`; each mixee in this file.
        calls = calls_of(
            build(write_texts(tmp_path, {"mon.ivy": MONITOR_FORMALS}), None)
        )
        assert calls == {
            (("o.b", "mon.ivy"), ("o.m", "mon.ivy")),
            (("o.b2", "mon.ivy"), ("o.m", "mon.ivy")),
            (("user.a", "mon.ivy"), ("stream_data.append", "mon.ivy")),
            (("user.k", "mon.ivy"), ("stream_data.append", "mon.ivy")),
        }

    def test_the_live_build_reads_the_file_at_tier_one(self, tmp_path):
        root = write_texts(tmp_path, {"mon.ivy": MONITOR_FORMALS})
        records = []
        build_semantic_model(
            root=root,
            find_files_fn=ivy_files_in(root),
            include_resolver=folder_resolver(root),
            file_records=records,
        )
        assert {record.tier for record in records} == {1}


# A monitor whose mixee another file declares (ruling D32b): the body's formals are
# its own header's, or, with no header, the mixee's, as Ivy's parse gives them. The
# corpus shapes: `after X(…, pkt:S)` at the top level (`ivy_quic_shim_mim.ivy:80`),
# `around X {` with no header (`quic_server_test_0rtt.ivy:189`), `after X(…)` in an
# `object packet = { ... }` extension (`apt_shim.ivy:43`) and `implement net.recv(…)`
# (`quic_shim_mim.ivy:141`).
MIXEE_LIB = """#lang ivy1.7

type byte

module seq = {
    type this
    action next(x:this) returns (y:this)
}

module arr(dom,rng) = {
    type this
    function begin(a:this) : dom
    action append(a:this, c:rng) returns (a:this)
}

instance pos : seq
instance pkts : arr(pos,byte)

object packet = {
    type this
    instance idx : seq
    instance parr : arr(idx,this)
    action forward_to_client(src:byte, pkt:packet.parr)
}

action forward(src:byte, pkt:pkts)
action send(c:byte, end:pos)

object net = {
    action recv(src:byte, ps:pkts)
}
"""

MIXEE_MAIN = """#lang ivy1.7

include mixee_lib

action local_one(pkt:pkts, c:byte)

after local_one {
    pkt := pkt.append(c)
}

after forward(src:byte, pkt:pkts) {
    var idx := pkt.begin;
    idx := idx.next
}

around send {
    require c = c;
    ...
    end := end.next
}

object packet = {
    ...
    after forward_to_client(src:byte, pkt:packet.parr) {
        var i := pkt.begin;
        i := i.next
    }
}

implement net.recv(src:byte, ps:pkts) {
    var i := ps.begin;
    i := i.next
}
"""

MIXEE_FILES = {"mixee_lib.ivy": MIXEE_LIB, "mixee_main.ivy": MIXEE_MAIN}
MIXEE_SCOPES = {
    "mixee_main.ivy": {"mixee_main.ivy", "mixee_lib.ivy"},
    "mixee_lib.ivy": {"mixee_lib.ivy"},
}


class TestAMonitorsFormalsWhenItsMixeeIsInAnotherFile:
    """Ruling D32b: a monitor's body types its formals on both builds."""

    def test_each_monitor_reaches_its_formals_sorts_member(self, build, tmp_path):
        # `local_one`'s mixee is in this file (the positive control); the four
        # others' mixees are in `mixee_lib.ivy`, so only the body's own formals
        # (`pkt`, `end`, `ps`) type the calls.
        calls = calls_of(build(write_texts(tmp_path, MIXEE_FILES), MIXEE_SCOPES))
        assert calls == {
            (("local_one", "mixee_main.ivy"), ("pkts.append", "mixee_lib.ivy")),
            (("forward", "mixee_lib.ivy"), ("pos.next", "mixee_lib.ivy")),
            (("send", "mixee_lib.ivy"), ("pos.next", "mixee_lib.ivy")),
            (
                ("packet.forward_to_client", "mixee_lib.ivy"),
                ("packet.idx.next", "mixee_lib.ivy"),
            ),
            (("net.recv", "mixee_lib.ivy"), ("pos.next", "mixee_lib.ivy")),
        }

    def test_the_live_build_reads_both_files_at_tier_one(self, tmp_path):
        root = write_texts(tmp_path, MIXEE_FILES)
        records = []
        build_semantic_model(
            root=root,
            find_files_fn=ivy_files_in(root),
            include_resolver=folder_resolver(root),
            scope_of=file_scopes(root, MIXEE_SCOPES),
            file_records=records,
        )
        assert {record.tier for record in records} == {1}


# Two monitors on one line, both mixees in another file (review I-1, ruling D36): in
# `fa`'s body `y` is the state variable (`s1`), in `fd`'s the formal (`s2`). Each body's
# formals are its own generated row's, matched by name, never its line neighbour's.
TWO_ON_A_LINE_LIB = """#lang ivy1.7
type byte
object s1 = {
    type this
    action m(x:this)
}
object s2 = {
    type this
    action m(x:this)
}
action fa(x:s1)
action fb(x:s2)
action fc(x:s1, y:byte)
action fd(y:s2)
"""

TWO_ON_A_LINE_MAIN = """#lang ivy1.7
include plib
individual y : s1
after fa { call y.m } after fd { call y.m }
"""

TWO_ON_A_LINE_FILES = {"plib.ivy": TWO_ON_A_LINE_LIB, "p5_main.ivy": TWO_ON_A_LINE_MAIN}
TWO_ON_A_LINE_SCOPES = {
    "p5_main.ivy": {"p5_main.ivy", "plib.ivy"},
    "plib.ivy": {"plib.ivy"},
}


class TestTwoMonitorsOnOneLineReadTheirOwnFormals:
    """Ruling D36: a monitor's body never takes another monitor's formals."""

    def test_the_first_monitor_reaches_its_own_state_variables_member(
        self, build, tmp_path
    ):
        # `after fa { call y.m }`: `fa(x:s1)` has no `y`, so `y` is the state
        # variable, `s1.m`; never `s2.m` from `fd(y:s2)`, written on the same line.
        # `fd`'s own edge is the live build's alone (the regex path's one owner per
        # line), so only `fa`'s edges are compared.
        files, scopes = TWO_ON_A_LINE_FILES, TWO_ON_A_LINE_SCOPES
        calls = calls_of(build(write_texts(tmp_path, files), scopes))
        assert _from(calls, "fa") == {("s1.m", "plib.ivy")}

    def test_the_live_build_reads_both_files_at_tier_one(self, tmp_path):
        root = write_texts(tmp_path, TWO_ON_A_LINE_FILES)
        records = []
        build_semantic_model(
            root=root,
            find_files_fn=ivy_files_in(root),
            include_resolver=folder_resolver(root),
            scope_of=file_scopes(root, TWO_ON_A_LINE_SCOPES),
            file_records=records,
        )
        assert {record.tier for record in records} == {1}


# A chained method call `v.m(x).n(y)` (ruling D32a): Ivy compiles `v.m` on `v`'s sort,
# then `.n` on its return value, which no ruling types. Ivy's parse joins the chain into
# one name, `v.m.n`, with both argument lists, the shape of a field chain; the text
# tells them apart. The corpus site is a module's `implement` that another file copies
# (`quic_protection.ivy:125`, `pkt := hdr.extend(pnum).extend(pyld)`).
CHAIN_LIB = """#lang ivy1.7

type pos
type byte

module arr(dom,rng) = {
    type this
    action segment(a:this, lo:dom, hi:dom) returns (a:this)
    action extend(a:this, b:this) returns (a:this)
    action seal(a:this) returns (a:this)
}

instance stream_data : arr(pos,byte)

module prot_m = {
    action encrypt(lo:pos, hi:pos, pkt:stream_data) returns (pkt:stream_data)
    implement encrypt {
        var hdr := pkt.segment(lo, hi);
        var pyld := pkt.segment(hi, hi);
        pkt := hdr.extend(pyld).extend(pyld)
    }
}
"""

CHAIN_MAIN = """#lang ivy1.7

include chain_lib

instance prot : prot_m

object user = {
    action chain(s:stream_data, t:stream_data) returns (s:stream_data) = {
        s := s.extend(t).extend(t);
        s := s.seal
    }
    action init_chain(s:stream_data, t:stream_data) = {
        var w := s.extend(t).extend(t);
        w := w.seal
    }
}
"""

CHAIN_FILES = {"chain_lib.ivy": CHAIN_LIB, "chain_main.ivy": CHAIN_MAIN}
CHAIN_SCOPES = {
    "chain_main.ivy": {"chain_main.ivy", "chain_lib.ivy"},
    "chain_lib.ivy": {"chain_lib.ivy"},
}


class TestAChainedMethodCallGivesItsFirstCallsEdge:
    """Ruling D32a: a chain's first call is an edge on both builds, its next none."""

    def test_the_chains_first_call_is_an_edge(self, build, tmp_path):
        # `pkt := hdr.extend(pyld).extend(pyld)` in a copy of `prot_m` (the module
        # in `chain_lib.ivy`, its instance in `chain_main.ivy`); `s := s.extend(t)
        # .extend(t)` beside the direct call `s := s.seal`, the positive control.
        # `var w := s.extend(t).extend(t)` types no `w`: `w.seal` gives no edge.
        calls = calls_of(build(write_texts(tmp_path, CHAIN_FILES), CHAIN_SCOPES))
        lib = "chain_lib.ivy"
        assert calls == {
            (("prot.encrypt", "chain_main.ivy"), ("stream_data.segment", lib)),
            (("prot.encrypt", "chain_main.ivy"), ("stream_data.extend", lib)),
            (("user.chain", "chain_main.ivy"), ("stream_data.extend", lib)),
            (("user.chain", "chain_main.ivy"), ("stream_data.seal", lib)),
            (("user.init_chain", "chain_main.ivy"), ("stream_data.extend", lib)),
        }

    def test_the_live_build_reads_both_files_at_tier_one(self, tmp_path):
        root = write_texts(tmp_path, CHAIN_FILES)
        records = []
        build_semantic_model(
            root=root,
            find_files_fn=ivy_files_in(root),
            include_resolver=folder_resolver(root),
            scope_of=file_scopes(root, CHAIN_SCOPES),
            file_records=records,
        )
        assert {record.tier for record in records} == {1}


# A receiver-less `fs.m` whose exact name a function holds, `fs` also a state variable
# (ruling D34): Ivy finds the symbol `fs.m` first (`find_polymorphic_symbol`,
# `ivy_compiler.py:163`), so the call is never a method call, as navigation reads it
# (D28). `gs.m`, with no `gs.m` declared, is the state variable's method call.
EXACT_LIB = """#lang ivy1.7

object s = {
    type this
    action m(x:this)
}

object fs = {
    function m : bool
}
"""

EXACT_MAIN = """#lang ivy1.7

include exact_lib

individual fs : s
individual gs : s

object user = {
    action go = {
        var b := fs.m
    }
    action ctl = {
        call gs.m
    }
}
"""

EXACT_FILES = {"exact_lib.ivy": EXACT_LIB, "exact_main.ivy": EXACT_MAIN}
EXACT_SCOPES = {
    "exact_main.ivy": {"exact_main.ivy", "exact_lib.ivy"},
    "exact_lib.ivy": {"exact_lib.ivy"},
}


class TestAMemberHoldingTheExactNameStopsTheStateVariableRoute:
    """Ruling D34: a member of any kind holding ``v.m`` stops the state route."""

    def test_the_functions_name_gives_no_edge_and_the_state_call_does(
        self, build, tmp_path
    ):
        # `var b := fs.m`: the function `fs.m`, never `s.m` through `fs : s`;
        # `call gs.m`: `s.m` through `gs : s`, the positive control.
        calls = calls_of(build(write_texts(tmp_path, EXACT_FILES), EXACT_SCOPES))
        assert calls == {(("user.ctl", "exact_main.ivy"), ("s.m", "exact_lib.ivy"))}

    def test_the_live_build_reads_both_files_at_tier_one(self, tmp_path):
        root = write_texts(tmp_path, EXACT_FILES)
        records = []
        build_semantic_model(
            root=root,
            find_files_fn=ivy_files_in(root),
            include_resolver=folder_resolver(root),
            scope_of=file_scopes(root, EXACT_SCOPES),
            file_records=records,
        )
        assert {record.tier for record in records} == {1}


# A bracket around the first part of a dotted name. Ivy's parser drops the brackets and
# joins the term with the name after its dot, so `(s).next(c)` is the call `s.next(c)`
# wherever a term may stand: a right side, a call's argument, a condition, a left side.
# (A `call` statement takes no bracketed callee.) Each bracketed form sits beside the
# same text written without brackets, and every sort declares `poke`.
BRACKETED_NAMES = """#lang ivy1.7

type idx

object leaf = {
    type this
    action poke(x:this)
}

object seq = {
    type this
    action next(s:this, c:idx) returns (r:leaf)
    action more(s:this, c:idx) returns (r:this)
    action ready(s:this) returns (b:bool)
    action poke(x:this)
}

object rec = {
    type this = struct {
        g : leaf,
        q : seq
    }
    action poke(x:this)
}

individual sr : rec

module m = {
    action go(s:seq, c:idx) returns (r:leaf) = {
        r := (s).next(c)
    }
}

instance mc : m

object user = {
    action as_right_side(s:seq, c:idx) returns (r:leaf) = {
        r := (s).next(c)
    }
    action plain_right_side(s:seq, c:idx) returns (r:leaf) = {
        r := s.next(c)
    }
    action as_argument(s:seq, c:idx) = {
        call leaf.poke((s).next(c))
    }
    action as_condition(s:seq) = {
        if (s).ready {
            call s.poke
        }
    }
    action in_two_pairs(s:seq, c:idx) returns (r:leaf) = {
        r := ((s)).next(c)
    }
    action with_blanks_inside(s:seq, c:idx) returns (r:leaf) = {
        r := ( s ).next(c)
    }
    action through_a_field(p:rec, c:idx) returns (r:leaf) = {
        r := (p).q.next(c)
    }
    action plain_through_a_field(p:rec, c:idx) returns (r:leaf) = {
        r := p.q.next(c)
    }
    action a_dotted_head(p:rec, c:idx) returns (r:leaf) = {
        r := (p.q).next(c)
    }
    action a_state_variable(c:idx) returns (r:leaf) = {
        r := (sr).q.next(c)
    }
    action plain_state_variable(c:idx) returns (r:leaf) = {
        r := sr.q.next(c)
    }
    action a_chain(s:seq, c:idx) returns (r:leaf) = {
        r := (s).more(c).next(c)
    }
    action plain_chain(s:seq, c:idx) returns (r:leaf) = {
        r := s.more(c).next(c)
    }
    action a_joined_name_in_brackets(p:rec, c:idx) returns (r:leaf) = {
        r := ((p).q).next(c)
    }
    action over_two_lines(s:seq, c:idx) returns (r:leaf) = {
        r := (s
        ).next(c)
    }
    action after_a_binder_list(s:seq) = {
        require forall (X:idx) (s).ready;
        call s.poke
    }
    action after_a_label(s:seq, c:idx) = {
        require [lbl] (s).more(c).ready;
        call s.poke
    }
    action plain_after_a_label(s:seq, c:idx) = {
        require [lbl] s.more(c).ready;
        call s.poke
    }
    action on_a_left_side(p:rec, v:leaf) returns (o:rec) = {
        o := p;
        (o).g := v
    }
}
"""

BRACKETED_NAME_FILES = {"names.ivy": BRACKETED_NAMES}

# Each action that writes a call through a bracketed name, with the members it calls.
BRACKETED_NAME_CALLS = [
    pytest.param("user.as_right_side", {"seq.next"}, id="a_right_side"),
    pytest.param("user.as_argument", {"leaf.poke", "seq.next"}, id="an_argument"),
    pytest.param("user.as_condition", {"seq.ready", "seq.poke"}, id="a_condition"),
    pytest.param("user.in_two_pairs", {"seq.next"}, id="two_pairs_of_brackets"),
    pytest.param("user.with_blanks_inside", {"seq.next"}, id="blanks_in_the_brackets"),
    pytest.param("user.through_a_field", {"seq.next"}, id="a_field_after_the_name"),
    pytest.param("user.a_dotted_head", {"seq.next"}, id="a_dotted_name_in_brackets"),
    pytest.param("user.a_state_variable", {"seq.next"}, id="a_state_variable"),
    pytest.param("user.a_chain", {"seq.more"}, id="a_chain_after_the_name"),
    pytest.param(
        "user.a_joined_name_in_brackets", {"seq.next"}, id="a_joined_name_in_brackets"
    ),
    pytest.param("user.over_two_lines", {"seq.next"}, id="brackets_closed_a_line_on"),
    pytest.param(
        "user.after_a_binder_list",
        {"seq.ready", "seq.poke"},
        id="after_a_quantifiers_binder_list",
    ),
    pytest.param("user.after_a_label", {"seq.more", "seq.poke"}, id="after_a_label"),
    pytest.param("mc.go", {"seq.next"}, id="inside_a_modules_body"),
]

# The same text written without brackets: each bracketed form's control.
PLAIN_NAME_CALLS = {
    "user.plain_right_side": {"seq.next"},
    "user.plain_through_a_field": {"seq.next"},
    "user.plain_state_variable": {"seq.next"},
    "user.plain_chain": {"seq.more"},
    "user.plain_after_a_label": {"seq.more", "seq.poke"},
}

BRACKETED_NAME_EDGES: Set[Edge] = {
    ((source, "names.ivy"), (member, "names.ivy"))
    for source, members in [
        *((param.values[0], param.values[1]) for param in BRACKETED_NAME_CALLS),
        *PLAIN_NAME_CALLS.items(),
    ]
    for member in members
}


class TestACallThroughABracketedName:
    """A call written ``(s).next(c)`` is the call ``s.next(c)`` on both builds.

    Ivy joins a bracketed term with the name after its dot, and so does each build:
    the call reaches the member of the name's sort, as the same text without
    brackets does. A chain after it gives its first call, as a plain chain does.
    """

    def _calls(self, build, tmp_path) -> Set[Edge]:
        return calls_of(build(write_texts(tmp_path, BRACKETED_NAME_FILES), {}))

    @pytest.mark.parametrize("source, members", BRACKETED_NAME_CALLS)
    def test_the_call_reaches_the_names_sorts_member(
        self, build, tmp_path, source, members
    ):
        assert _from(self._calls(build, tmp_path), source) == {
            (member, "names.ivy") for member in members
        }

    @pytest.mark.parametrize("source, members", sorted(PLAIN_NAME_CALLS.items()))
    def test_the_same_text_without_brackets_gives_the_same_call(
        self, build, tmp_path, source, members
    ):
        assert _from(self._calls(build, tmp_path), source) == {
            (member, "names.ivy") for member in members
        }

    def test_every_form_gives_exactly_these_edges(self, build, tmp_path):
        # `(o).g := v` in `on_a_left_side` is the field update `o.g := v`: no edge.
        assert self._calls(build, tmp_path) == BRACKETED_NAME_EDGES


class TestBothExtractorsAgreeOnBracketedNames:
    """Both builds give one ``CALLS`` set on every bracketed-name form.

    The second assert pins the exact set the two builds share, since agreeing
    alone would hold if neither read such a name.
    """

    def test_the_parser_path_gives_the_stored_paths_edges(self, tmp_path):
        root = write_texts(tmp_path, BRACKETED_NAME_FILES)
        live = calls_of(build_live(root, None))
        assert live == calls_of(build_stored(root, {}))
        assert live == BRACKETED_NAME_EDGES

    def test_the_live_build_reads_the_file_at_tier_one(self, tmp_path):
        root = write_texts(tmp_path, BRACKETED_NAME_FILES)
        records = []
        build_semantic_model(
            root=root,
            find_files_fn=ivy_files_in(root),
            include_resolver=folder_resolver(root),
            file_records=records,
        )
        assert {record.tier for record in records} == {1}


# A `var` local whose initialiser is written in brackets. Ivy's parser drops every pair
# that wraps the initialiser whole (`(p)`, `((p))`), and joins a bracketed first part
# with the name after its dot (`(sr).g`), so each local here is typed as the same
# initialiser without brackets types it. Each local has its own name, so each `call`
# line is written once.
BRACKETED_INITIALISERS = """#lang ivy1.7

type idx

object leaf = {
    type this
    action poke(x:this)
}

object seq = {
    type this
    action next(s:this, c:idx) returns (r:leaf)
    action poke(x:this)
}

object rec = {
    type this = struct {
        g : leaf
    }
    action poke(x:this)
}

action make_leaf(c:idx) returns (r:leaf)

individual sv : leaf
individual sr : rec

module m = {
    action whole(p:leaf) = {
        var wm := (p);
        call wm.poke
    }
    action joined(s:seq, i:idx) = {
        var jm := (s).next(i);
        call jm.poke
    }
}

instance mi : m

object user = {
    action by_formal(p:leaf) = {
        var wa := (p);
        call wa.poke
    }
    action by_local(p:leaf) = {
        var wb0 := p;
        var wb := (wb0);
        call wb.poke
    }
    action by_state = {
        var wc := (sv);
        call wc.poke
    }
    action by_field = {
        var wd := (sr.g);
        call wd.poke
    }
    action by_call(i:idx) = {
        var we := (make_leaf(i));
        call we.poke
    }
    action by_method(s:seq, i:idx) = {
        var wf := (s.next(i));
        call wf.poke
    }
    action by_two_pairs(p:leaf) = {
        var wg := ((p));
        call wg.poke
    }
    action by_blank_pairs(p:leaf) = {
        var wh := ( (p) );
        call wh.poke
    }
    action by_three_lines(p:leaf) = {
        var wi := (
            p
        );
        call wi.poke
    }
    action by_empty_application(p:leaf) = {
        var wj := (p());
        call wj.poke
    }
    action by_copy_of_it(p:leaf) = {
        var wk0 := (p);
        var wk := wk0;
        call wk.poke
    }
    action by_name_then_field = {
        var ja := (sr).g;
        call ja.poke
    }
    action by_formal_then_field(r:rec) = {
        var jb := (r).g;
        call jb.poke
    }
    action by_name_then_method(s:seq, i:idx) = {
        var jc := (s).next(i);
        call jc.poke
    }
    action by_wrapped_joined_name = {
        var jd := ((sr).g);
        call jd.poke
    }
    action by_two_pairs_then_field = {
        var je := ((sr)).g;
        call je.poke
    }
}
"""

BRACKETED_INITIALISER_FILES = {"inits.ivy": BRACKETED_INITIALISERS}

# Each action whose call goes through a local initialised in brackets, by the form.
BRACKETED_INITIALISER_SOURCES = [
    pytest.param("user.by_formal", id="a_formals_copy"),
    pytest.param("user.by_local", id="a_locals_copy"),
    pytest.param("user.by_state", id="a_state_variable_read"),
    pytest.param("user.by_field", id="a_field_read"),
    pytest.param("user.by_call", id="a_call_with_an_argument"),
    pytest.param("user.by_method", id="a_method_call_through_a_formal"),
    pytest.param("user.by_two_pairs", id="two_pairs_of_brackets"),
    pytest.param("user.by_blank_pairs", id="two_pairs_with_blanks_between"),
    pytest.param("user.by_three_lines", id="brackets_on_three_lines"),
    pytest.param("user.by_empty_application", id="a_formal_applied_to_nothing"),
    pytest.param("user.by_copy_of_it", id="a_copy_of_the_bracketed_local"),
    pytest.param("user.by_name_then_field", id="a_bracketed_name_then_a_field"),
    pytest.param("user.by_formal_then_field", id="a_bracketed_formal_then_a_field"),
    pytest.param("user.by_name_then_method", id="a_bracketed_name_then_a_method"),
    pytest.param("user.by_wrapped_joined_name", id="a_joined_name_wrapped_whole"),
    pytest.param("user.by_two_pairs_then_field", id="two_pairs_then_a_field"),
    pytest.param("mi.whole", id="wrapped_whole_inside_a_modules_body"),
    pytest.param("mi.joined", id="a_joined_name_inside_a_modules_body"),
]

BRACKETED_INITIALISER_EDGES: Set[Edge] = {
    ((param.values[0], "inits.ivy"), ("leaf.poke", "inits.ivy"))
    for param in BRACKETED_INITIALISER_SOURCES
} | {
    (("user.by_call", "inits.ivy"), ("make_leaf", "inits.ivy")),
    (("user.by_method", "inits.ivy"), ("seq.next", "inits.ivy")),
    (("user.by_name_then_method", "inits.ivy"), ("seq.next", "inits.ivy")),
    (("mi.joined", "inits.ivy"), ("seq.next", "inits.ivy")),
}


class TestALocalInitialisedInBrackets:
    """A call through a local initialised in brackets reaches its sort's member.

    Ivy types ``var q := (p)`` as ``var q := p`` and ``var d := (sr).g`` as
    ``var d := sr.g``, and so does each build.
    """

    def _calls(self, build, tmp_path) -> Set[Edge]:
        return calls_of(build(write_texts(tmp_path, BRACKETED_INITIALISER_FILES), {}))

    @pytest.mark.parametrize("source", BRACKETED_INITIALISER_SOURCES)
    def test_the_call_reaches_the_initialisers_sorts_member(
        self, build, tmp_path, source
    ):
        reached = {
            target
            for target in _from(self._calls(build, tmp_path), source)
            if target[0].endswith(".poke")
        }
        assert reached == {("leaf.poke", "inits.ivy")}

    def test_every_form_gives_exactly_these_edges(self, build, tmp_path):
        assert self._calls(build, tmp_path) == BRACKETED_INITIALISER_EDGES


class TestBothExtractorsAgreeOnBracketedInitialisers:
    """Both builds give one ``CALLS`` set on every bracketed-initialiser form.

    The second assert pins the exact set the two builds share, since agreeing
    alone would hold if neither typed such a local.
    """

    def test_the_parser_path_gives_the_stored_paths_edges(self, tmp_path):
        root = write_texts(tmp_path, BRACKETED_INITIALISER_FILES)
        live = calls_of(build_live(root, None))
        assert live == calls_of(build_stored(root, {}))
        assert live == BRACKETED_INITIALISER_EDGES

    def test_the_live_build_reads_the_file_at_tier_one(self, tmp_path):
        root = write_texts(tmp_path, BRACKETED_INITIALISER_FILES)
        records = []
        build_semantic_model(
            root=root,
            find_files_fn=ivy_files_in(root),
            include_resolver=folder_resolver(root),
            file_records=records,
        )
        assert {record.tier for record in records} == {1}


# Initialisers that open with a bracket and are no one call: a bracket that closes
# before the statement ends and a bracketed formula, each a comparison, which Ivy
# gives the sort Boolean; and a local with a written sort, which decides whatever the
# initialiser is. A local typed by the name in the first bracket would show as an edge
# to that name's sort's `poke`. The text parses and does not compile on purpose (a
# Boolean has no member `poke`, and a `leaf` does not fit a `rec` local): it pins what
# both builds read, as `WHILE_SOME` does.
NOT_ONE_CALL = """#lang ivy1.7

type idx

object leaf = {
    type this
    action poke(x:this)
}

object rec = {
    type this = struct {
        g : leaf
    }
    action poke(x:this)
}

action make_leaf(c:idx) returns (r:leaf)

individual sv : leaf
individual sr : rec

object user = {
    action a_comparison_of_brackets(p:leaf, q:leaf) = {
        var sa := (p) = (q);
        call sa.poke
    }
    action a_bracket_then_more(i:idx, j:idx) = {
        var sb := (make_leaf(i)) = make_leaf(j);
        call sb.poke
    }
    action a_bracketed_formula = {
        var sd := (sr.g = sv);
        call sd.poke
    }
    action a_written_sort(p:leaf) = {
        var se : rec := (p);
        call se.poke
    }
    action a_bracketed_copy(p:leaf) = {
        var sf := (p);
        call sf.poke
    }
}
"""

NOT_ONE_CALL_FILES = {"formulas.ivy": NOT_ONE_CALL}

NOT_ONE_CALL_EDGES: Set[Edge] = {
    (("user.a_bracket_then_more", "formulas.ivy"), ("make_leaf", "formulas.ivy")),
    (("user.a_written_sort", "formulas.ivy"), ("rec.poke", "formulas.ivy")),
    (("user.a_bracketed_copy", "formulas.ivy"), ("leaf.poke", "formulas.ivy")),
}


class TestAnInitialiserThatIsNoOneCall:
    """A comparison that opens with a bracket types no local by its first name."""

    @pytest.mark.parametrize(
        "source",
        [
            pytest.param("user.a_comparison_of_brackets", id="a_bracket_closed_early"),
            pytest.param("user.a_bracketed_formula", id="a_bracketed_formula"),
        ],
    )
    def test_the_call_through_it_gives_no_edge(self, build, tmp_path, source):
        model = build(write_texts(tmp_path, NOT_ONE_CALL_FILES), {})
        assert source in _symbol_kinds(model)
        assert _from(calls_of(model), source) == set()
        # Positive control: a copy wrapped whole in brackets is typed.
        assert _from(calls_of(model), "user.a_bracketed_copy") == {
            ("leaf.poke", "formulas.ivy")
        }

    def test_a_bracketed_call_followed_by_more_types_nothing(self, build, tmp_path):
        # `var sb := (make_leaf(i)) = make_leaf(j); call sb.poke`: the initialiser's
        # two inline calls are one edge, and no call goes through `sb`.
        calls = calls_of(build(write_texts(tmp_path, NOT_ONE_CALL_FILES), {}))
        assert _from(calls, "user.a_bracket_then_more") == {
            ("make_leaf", "formulas.ivy")
        }

    def test_a_written_sort_decides_whatever_the_brackets_hold(self, build, tmp_path):
        # `var se : rec := (p); call se.poke`, `p:leaf`: the written sort's member.
        calls = calls_of(build(write_texts(tmp_path, NOT_ONE_CALL_FILES), {}))
        assert _from(calls, "user.a_written_sort") == {("rec.poke", "formulas.ivy")}

    def test_every_form_gives_exactly_these_edges(self, build, tmp_path):
        calls = calls_of(build(write_texts(tmp_path, NOT_ONE_CALL_FILES), {}))
        assert calls == NOT_ONE_CALL_EDGES


# Brackets that are no bracketed name: a function's argument list followed by a member.
# `other(s).next(c)` is the chain `other(s)` then `.next`, which Ivy compiles on the
# function's result, of sort `far`; `s`, the argument, is of sort `seq`, which declares
# `next` too, so reading the argument list as a bracketed name would show as an edge to
# `seq.next`. A bracket holding the application, and a bracketed argument, are that
# chain too. The bracketed name itself is the positive control. Ivy's own callee,
# `far.next`, is a chain through a function, which neither build reads; it is not
# pinned here.
ARGUMENT_LISTS = """#lang ivy1.7

type idx

object leaf = {
    type this
    action poke(x:this)
}

object far = {
    type this
    action next(s:this, c:idx) returns (r:leaf)
    action poke(x:this)
}

object seq = {
    type this
    action next(s:this, c:idx) returns (r:leaf)
    action poke(x:this)
}

function other(X:seq) : far

object user = {
    action an_argument_list(s:seq, c:idx) returns (r:leaf) = {
        r := other(s).next(c)
    }
    action a_bracketed_application(s:seq, c:idx) returns (r:leaf) = {
        r := (other(s)).next(c)
    }
    action a_bracketed_argument(s:seq, c:idx) returns (r:leaf) = {
        r := other((s)).next(c)
    }
    action a_bracketed_name(s:seq, c:idx) returns (r:leaf) = {
        r := (s).next(c)
    }
}
"""

ARGUMENT_LIST_FILES = {"lists.ivy": ARGUMENT_LISTS}


class TestAnArgumentListIsNoBracketedName:
    """A member after a function's argument list is never the argument's member."""

    @pytest.mark.parametrize(
        "source",
        [
            pytest.param("user.an_argument_list", id="an_argument_list"),
            pytest.param("user.a_bracketed_application", id="a_bracketed_application"),
            pytest.param("user.a_bracketed_argument", id="a_bracketed_argument"),
        ],
    )
    def test_the_member_is_not_read_through_the_argument(self, build, tmp_path, source):
        model = build(write_texts(tmp_path, ARGUMENT_LIST_FILES), {})
        assert source in _symbol_kinds(model)
        assert ("seq.next", "lists.ivy") not in _from(calls_of(model), source)
        # Positive control: the argument's name in brackets of its own is that call.
        assert _from(calls_of(model), "user.a_bracketed_name") == {
            ("seq.next", "lists.ivy")
        }

    def test_the_live_build_reads_the_file_at_tier_one(self, tmp_path):
        root = write_texts(tmp_path, ARGUMENT_LIST_FILES)
        records = []
        build_semantic_model(
            root=root,
            find_files_fn=ivy_files_in(root),
            include_resolver=folder_resolver(root),
            file_records=records,
        )
        assert {record.tier for record in records} == {1}


# A subscripted symbol's argument list. Ivy applies a symbol with its subscripts
# (`bfe[0][3](x)`, a bit field), so the brackets after the last `]` are an argument
# list, as after the symbol alone, and `s` in `bfe[0][3](s).next(c)` is an argument,
# never the first part of `s.next`. The text parses and does not compile on purpose (a
# bit field of an uninterpreted sort, and a member of its result): it pins what both
# builds read. The bracketed name itself is the positive control.
SUBSCRIPTED_SYMBOL = """#lang ivy1.7

type idx

object leaf = {
    type this
    action poke(x:this)
}

object seq = {
    type this
    action next(s:this, c:idx) returns (r:leaf)
    action poke(x:this)
}

object user = {
    action a_subscripted_symbol(s:seq, c:idx) returns (r:leaf) = {
        r := bfe[0][3](s).next(c)
    }
    action a_bracketed_name(s:seq, c:idx) returns (r:leaf) = {
        r := (s).next(c)
    }
}
"""


class TestASubscriptedSymbolsArgumentListIsNoBracketedName:
    """A member after a subscripted symbol's argument list is not its argument's."""

    def test_the_member_is_not_read_through_the_argument(self, build, tmp_path):
        model = build(write_texts(tmp_path, {"bits.ivy": SUBSCRIPTED_SYMBOL}), {})
        assert "user.a_subscripted_symbol" in _symbol_kinds(model)
        assert _from(calls_of(model), "user.a_subscripted_symbol") == set()
        # Positive control: the argument's name in brackets of its own is that call.
        assert _from(calls_of(model), "user.a_bracketed_name") == {
            ("seq.next", "bits.ivy")
        }


# A blank beside a name's dot. Ivy's parser joins `s .next(c)`, `s. next(c)` and their
# bracketed forms as it joins `s.next(c)`, so the parser path reads the call. The text
# path reads a name whose parts touch their dots: a blank BEFORE the dot leaves `s`
# alone, so the stored build has no edge; a blank AFTER it leaves `next` a name of its
# own, which resolves here to `user.next`, an action of the enclosing object, so the
# stored build has an edge Ivy never compiles. Both sides are pinned, so a change to
# either is seen; the bracketed name with no blank is the positive control.
BLANK_BESIDE_THE_DOT = """#lang ivy1.7

type idx

object leaf = {
    type this
    action poke(x:this)
}

object seq = {
    type this
    action next(s:this, c:idx) returns (r:leaf)
    action poke(x:this)
}

object rec = {
    type this = struct {
        q : seq
    }
}

object user = {
    action next(c:idx)
    action before_bracketed(s:seq, c:idx) returns (r:leaf) = {
        r := (s) .next(c)
    }
    action before_plain(s:seq, c:idx) returns (r:leaf) = {
        r := s .next(c)
    }
    action before_a_later_dot(p:rec, c:idx) returns (r:leaf) = {
        r := (p).q .next(c)
    }
    action after_bracketed(s:seq, c:idx) returns (r:leaf) = {
        r := (s). next(c)
    }
    action after_plain(s:seq, c:idx) returns (r:leaf) = {
        r := s. next(c)
    }
    action joined(s:seq, c:idx) returns (r:leaf) = {
        r := (s).next(c)
    }
}
"""

BLANK_BEFORE = ["user.before_bracketed", "user.before_plain", "user.before_a_later_dot"]
BLANK_AFTER = ["user.after_bracketed", "user.after_plain"]


class TestANameWithABlankBesideADotIsReadOnTheLiveBuildOnly:
    """A blank beside a dot keeps the stored build from reading the name whole."""

    @pytest.mark.parametrize("source", BLANK_BEFORE + BLANK_AFTER)
    def test_the_live_build_reads_the_call(self, tmp_path, source):
        root = write_texts(tmp_path, {"blank.ivy": BLANK_BESIDE_THE_DOT})
        assert _from(calls_of(build_live(root, None)), source) == {
            ("seq.next", "blank.ivy")
        }

    @pytest.mark.parametrize("source", BLANK_BEFORE)
    def test_the_stored_build_gives_no_edge_for_a_blank_before(self, tmp_path, source):
        root = write_texts(tmp_path, {"blank.ivy": BLANK_BESIDE_THE_DOT})
        calls = calls_of(build_stored(root, {}))
        assert _from(calls, source) == set()
        # Positive control: with no blank the bracketed name is read whole.
        assert _from(calls, "user.joined") == {("seq.next", "blank.ivy")}

    @pytest.mark.parametrize("source", BLANK_AFTER)
    def test_the_stored_build_reads_the_tail_alone_after_a_blank(
        self, tmp_path, source
    ):
        root = write_texts(tmp_path, {"blank.ivy": BLANK_BESIDE_THE_DOT})
        calls = calls_of(build_stored(root, {}))
        assert _from(calls, source) == {("user.next", "blank.ivy")}
        # Positive control: with no blank the bracketed name is read whole.
        assert _from(calls, "user.joined") == {("seq.next", "blank.ivy")}


# A bracketed first part closed on the next line, then a chain. The text path joins the
# name across the line break and reads the chain's first call, as it reads a chain
# written on one line. The parser path locates the joined name on its last dot's line,
# where the first part is not written, so it keeps the name whole and gives no edge, as
# for any chain written across lines. Both sides are pinned; the same chain on one line
# is the positive control, and a single call closed on the next line agrees on both
# builds (`BRACKETED_NAMES`).
SPLIT_BRACKETED_CHAIN = """#lang ivy1.7

type idx

object leaf = {
    type this
    action poke(x:this)
}

object seq = {
    type this
    action next(s:this, c:idx) returns (r:leaf)
    action more(s:this, c:idx) returns (r:this)
    action poke(x:this)
}

object user = {
    action over_two_lines(s:seq, c:idx) returns (r:leaf) = {
        r := (s
        ).more(c).next(c)
    }
    action on_one_line(s:seq, c:idx) returns (r:leaf) = {
        r := (s).more(c).next(c)
    }
}
"""


class TestABracketedChainClosedALineOnIsReadOnTheStoredBuildOnly:
    """A chain after a bracket closed on the next line is the stored build's alone."""

    def test_the_stored_build_reads_the_first_call(self, tmp_path):
        root = write_texts(tmp_path, {"split.ivy": SPLIT_BRACKETED_CHAIN})
        calls = calls_of(build_stored(root, {}))
        assert _from(calls, "user.over_two_lines") == {("seq.more", "split.ivy")}

    def test_the_live_build_gives_no_edge(self, tmp_path):
        root = write_texts(tmp_path, {"split.ivy": SPLIT_BRACKETED_CHAIN})
        calls = calls_of(build_live(root, None))
        assert _from(calls, "user.over_two_lines") == set()
        # Positive control: on one line the live build reads the first call.
        assert _from(calls, "user.on_one_line") == {("seq.more", "split.ivy")}


# A bracketed dotted name whose last part is an action taking only its receiver.
# `(s.again).next(c)` is the one name `s.again.next`, as `s.again.next(c)` is: Ivy
# compiles both to a call of `seq.again`, then of `seq.next` on its result. Neither
# build tells an action from a field in the middle of a dotted name, so both give no
# edge, for the name in brackets as for the plain one. What is pinned is that the two
# read alike; the brackets alone, `(s.again)`, are the positive control.
BRACKETED_ACTION_NAME = """#lang ivy1.7

type idx

object leaf = {
    type this
    action poke(x:this)
}

object seq = {
    type this
    action next(s:this, c:idx) returns (r:leaf)
    action again(s:this) returns (r:this)
    action poke(x:this)
}

object user = {
    action bracketed(s:seq, c:idx) returns (r:leaf) = {
        r := (s.again).next(c)
    }
    action plain(s:seq, c:idx) returns (r:leaf) = {
        r := s.again.next(c)
    }
    action alone(s:seq) returns (r:seq) = {
        r := (s.again)
    }
}
"""


class TestABracketedNameReadsAsTheSameNameWithoutBrackets:
    """A member after a bracketed action's name is read as after the plain name."""

    def test_an_action_in_the_middle_gives_no_edge_in_either_form(
        self, build, tmp_path
    ):
        model = build(write_texts(tmp_path, {"again.ivy": BRACKETED_ACTION_NAME}), {})
        calls = calls_of(model)
        assert {"user.bracketed", "user.plain"} <= set(_symbol_kinds(model))
        assert _from(calls, "user.bracketed") == _from(calls, "user.plain") == set()
        # Positive control: the bracketed name with no member after it is the call.
        assert _from(calls, "user.alone") == {("seq.again", "again.ivy")}
