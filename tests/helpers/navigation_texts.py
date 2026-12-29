"""Ivy texts that write a call through every form of receiver.

The tests of the model's ``CALLS`` edges and those of go-to-definition and hover
read the same texts.
"""

from __future__ import annotations

FRAMES = """#lang ivy1.7

type cid

object frame = {
    object ping = {
        action log_ping(c:cid)
        action handle(c:cid) = {
            call log_ping(c)
        }
    }
    object ack = {
        action log_ack(c:cid)
        action audit(c:cid)
        action foo(c:cid)
        action handle(c:cid) = {
            call log_ack(c)
        }
        around handle {
            call audit(c);
            ...
            call audit(c)
        }
    }
}
"""


# A monitor of a dotted action written at top level, in another file: its call
# resolves from top level, so `foo` is this file's `foo`, never `frame.ack.foo`.
BEHAVIOR = """#lang ivy1.7

include frames

action foo(c:cid)

before frame.ack.handle {
    call foo(c)
}
"""


MISC = """#lang ivy1.7

type cid

action log_a(c:cid)
action log_b(c:cid)
action reset
action getv(c:cid) returns (r:cid) = {
    r := c
}

action first(c:cid) = {
    # a stray } in a comment
    call log_a(c)
}

object holder = {
    <<< impl
        void unbalanced() {
    >>>
    action log_c(c:cid)
    action inner(c:cid) = {
        call log_c(c)
    }
}

action rec(c:cid) = {
    call rec(c)
}

action user(c:cid) = {
    var x := getv(c);
    call log_a(x)
}

action ext_send(c:cid)

implement ext_send {
    call log_b(c)
}

after init {
    call reset
}
"""


NAV_FILES = {"frames.ivy": FRAMES, "behavior.ivy": BEHAVIOR, "misc.ivy": MISC}


# Every receiver form a method call is written through: a formal (a parameter, or a
# return), a ``var v : S`` local, a state variable, a local typed by its initialiser
# (an action's return sort, or a method call's), a function member, a struct field,
# a sort with variants, a sort with no member of the name (its parent's), an
# instance's named sort (``tdata.t``), a ``call`` statement, three module bodies
# (each copy's), and ``after init``.
METHODS = """#lang ivy1.7

type pos
type byte

module arr(dom,rng) = {
    type this
    action append(a:this, c:rng) returns (a:this)
    action empty returns (a:this)
    function value(a:this, i:dom) : rng
    action push(a:this, c:rng) returns (a:this) = {
        a := a.append(c)
    }
}

module arr_t(dom,rng) = {
    type t
    action append(a:t, c:rng) returns (a:t)
    action push(a:t, c:rng) returns (a:t) = {
        a := a.append(c)
    }
}

module holder(s) = {
    action use(x:s, c:byte) returns (y:s) = {
        y := x.append(c)
    }
}

instance stream_data : arr(pos,byte)
instance tdata : arr_t(pos,byte)
instance h : holder(stream_data)

individual sv : stream_data

type pkt = struct {
    payload : stream_data
}

object frame = {
    type this
    action handle(f:this)
    object ack = {
        variant this of frame = struct {
            n : pos
        }
        action handle(f:this)
    }
}

object o = {
    type t
    action m(x:t)
}

object user = {
    action by_formal(s:stream_data, c:byte) returns (r:stream_data) = {
        r := s.append(c)
    }
    action by_return(c:byte) returns (r:stream_data) = {
        r := r.append(c)
    }
    action by_local(c:byte) = {
        var v : stream_data;
        v := v.append(c)
    }
    action by_state(c:byte) = {
        sv := sv.append(c)
    }
    action by_inferred(c:byte) = {
        var w := stream_data.empty;
        w := w.append(c)
    }
    action by_inferred_method(s:stream_data, c:byte) = {
        var w := s.append(c);
        w := w.append(c)
    }
    action by_function(s:stream_data, i:pos) returns (b:byte) = {
        b := s.value(i)
    }
    action by_field(p:pkt, c:byte) = {
        var q := p.payload.append(c)
    }
    action by_variant = {
        var f : frame;
        call f.handle
    }
    action by_sibling(x:o.t) = {
        call x.m
    }
    action by_tsort(x:tdata.t, c:byte) = {
        x := x.append(c)
    }
    action by_call_stmt(s:stream_data, c:byte) = {
        call s.append(c)
    }
}

after init {
    var c : byte;
    sv := sv.append(c)
}
"""


# A decoy of each member's name. A lookup by the bare name ranks a file's rows by
# their line, so the decoys come before the modules. The ``append`` decoy is a
# function, as 412 wrote it: an action named ``append`` before ``arr`` was then the
# line the engine placed each copy's ``append`` row on. Each copy's row now sits on
# its ``instance`` line, where Ivy places it (engine-landing 416, whose
# ``tests/test_module_copy_placement.py`` holds the action decoy); the hover pins
# of ``tests/test_method_call_navigation.py`` read the function decoy's signature.
DECOYS = """
object decoy = {
    function append(c:byte) : byte
    action handle
    action m(c:byte)
    function value(c:byte) : byte
}
"""


NAV_METHODS = METHODS.replace("\nmodule arr(", DECOYS + "\nmodule arr(", 1)


# Every receiver form a field chain is written through (engine-landing 414's R4-R6),
# as Ivy's `compile_field_reference_rec` (`ivy/ivy_compiler.py:162-194`) steps through
# it: one field per step, `S.f` before `parent(S).f`, each step a struct field or a
# destructor of one argument whose sort is the next step's. Each sort on a chain also
# declares the member's name (`mid.poke`, `top.poke`, `dobj.poke`), so a walk that
# stopped early would reach another member. `by_frames` is quic's frame dispatch
# (`quic/tls_stack/quic_infer.ivy:70`, `:86`): a local read from a field's array copy,
# then a call on it through the frame's variants. `vector` is declared here, as
# `collections.ivy` declares it, so `vector[t].append` is a node of this file: only
# the bracketed sort's refusal keeps `by_vector`'s call from reaching it.
FIELD_CHAINS = """#lang ivy1.7

type byte
type idx
type t

module array(domain,range) = {
    type this
    function value(a:this, i:domain) : range
}

module vector(range) = {
    type this
    action append(a:this, v:range) returns (a:this)
}

autoinstance vector[range] : vector(range)

object leaf = {
    type this
    action poke(x:this, y:byte)
}

object mid = {
    type this = struct {
        c : leaf
    }
    action poke(x:this, y:byte)
}

object top = {
    type this = struct {
        b : mid
    }
    action poke(x:this, y:byte)
}

object dobj = {
    type this
    destructor dleaf(X:dobj) : leaf
    destructor dpair(X:dobj, I:idx) : leaf
    action poke(x:this, y:byte)
}

object st = {
    individual p : top
}

object frame = {
    type this
    action handle(f:this, y:byte)
    object ack = {
        variant this of frame = struct {
            n : idx
        }
        action handle(f:this, y:byte)
    }
    object ping = {
        variant this of frame = struct {
            m : idx
        }
        action handle(f:this, y:byte)
    }
    instance arr : array(idx,this)
}

object fpkt = {
    type this = struct {
        payload : frame.arr
    }
}

object tparams = {
    type this = struct {
        items : vector[t]
    }
}

object sobj = {
    type this = struct {
        g : leaf
    }
}

action g(x:sobj, y:byte)
action h(x:sobj, y:byte)

object user = {
    action by_chain(a:top, y:byte) = {
        call a.b.c.poke(y)
    }
    action by_destructor(d:dobj, y:byte) = {
        call d.dleaf.poke(y)
    }
    action by_destructor_pair(d:dobj, y:byte) = {
        call d.dpair.poke(y)
    }
    action by_state(y:byte) = {
        call st.p.b.c.poke(y)
    }
    action by_frames(p:fpkt, i:idx, y:byte) = {
        var f := p.payload.value(i);
        call f.handle(y)
    }
    action by_application(a:frame.arr, i:idx, y:byte) = {
        call a.value(i).handle(y)
    }
    action by_vector(tp:tparams, x:t) = {
        var w := tp.items.append(x)
    }
    action by_field_read(x:sobj) = {
        var z := x.g
    }
    action by_parent(x:sobj, y:byte) = {
        call x.h(y)
    }
}
"""


# A local initialised by a bare read of a struct field, Ivy typing it by the field's
# sort, as in quic's `var idx := f.offset; idx := idx.next`
# (`quic/quic_stack/quic_frame.ivy:1091-1094`): through a formal, a `var p : rec`
# local and a state variable (the method form), and as the field applied as a
# function (the function form). `rec` declares `poke` too, so a local typed by its
# receiver's sort would reach `rec.poke`. `by_vector` reads a field of the bracketed
# sort `vector[t]`, whose `append` is this file's node through the `autoinstance`,
# so only the refusal of a bracketed sort keeps the call from reaching it.
FIELD_READS = """#lang ivy1.7

type t

module vector(range) = {
    type this
    action append(a:this, v:range) returns (a:this)
}

autoinstance vector[range] : vector(range)

object leaf = {
    type this
    action poke(x:this)
}

object rec = {
    type this = struct {
        g : leaf,
        items : vector[t]
    }
    action poke(x:this)
}

individual sv : rec

object user = {
    action by_formal(p:rec) = {
        var w := p.g;
        call w.poke
    }
    action by_typed_local = {
        var p : rec;
        var v := p.g;
        call v.poke
    }
    action by_state = {
        var s := sv.g;
        call s.poke
    }
    action by_function(p:rec) = {
        var u := rec.g(p);
        call u.poke
    }
    action by_vector(p:rec, x:t) = {
        var z := p.items;
        z := z.append(x)
    }
}
"""


# A local read through a destructor of two arguments, `var w := d.dpair(i)`, beside
# one read through the one-argument `dleaf` of the same sort. The field table reads
# each row's arity (`fields_from_rows`), so this is the step rule as the builds apply
# it, not as a test's own table states it.
PAIR_READS = """#lang ivy1.7

type idx

object leaf = {
    type this
    action poke(x:this)
}

object dobj = {
    type this
    destructor dleaf(X:dobj) : leaf
    destructor dpair(X:dobj, I:idx) : leaf
}

object user = {
    action by_pair(d:dobj, i:idx) = {
        var w := d.dpair(i);
        call w.poke
    }
    action by_one(d:dobj) = {
        var v := d.dleaf;
        call v.poke
    }
}
"""


# A local initialised by a read of a state variable, Ivy typing it by the variable's
# sort. The name itself: written `individual`, `var` or `parameter`; inside an object,
# read from outside and from inside it; applied to its argument; held by a module's
# copy, as an individual and as a 0-ary function. The name read through a value, which
# Ivy finds as a member of the value's sort (`holder.own`) or of that sort's parent
# (`sv`, `keyed`) and applies to the value when it takes one; and the name read as a
# state variable's member, with no value written (`st.own`). `rec` and `holder`
# declare `poke` too, so a local typed by its receiver's sort would reach theirs.
# `by_function` reads a top-level 0-ary function, whose declared sort types its local.
# `by_two_steps` reads a second local through the first: the first is typed, the
# second is not. `by_bracketed` reads a variable of the bracketed sort `vector[t]`,
# whose `append` is this file's node through the `autoinstance`.
STATE_READS = """#lang ivy1.7

type idx
type t

module vector(range) = {
    type this
    action append(a:this, v:range) returns (a:this)
}

autoinstance vector[range] : vector(range)

module cell(range) = {
    individual held : range
    function kept : range
}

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

object holder = {
    type this
    individual own : leaf
    action poke(x:this)
}

individual sv : leaf
var sw : leaf
parameter sp : leaf
function f0 : leaf
individual tbl(I:idx) : leaf
individual keyed(X:rec) : leaf
individual bag : vector[t]
individual st : holder
individual sr : rec

instance c : cell(leaf)

object o = {
    individual held : leaf
    action from_inside = {
        var qi := held;
        call qi.poke
    }
}

object user = {
    action by_individual = {
        var qv := sv;
        call qv.poke
    }
    action by_var = {
        var qw := sw;
        call qw.poke
    }
    action by_parameter = {
        var qp := sp;
        call qp.poke
    }
    action by_qualified = {
        var qo := o.held;
        call qo.poke
    }
    action by_table(i:idx) = {
        var qt := tbl(i);
        call qt.poke
    }
    action by_copy = {
        var qc := c.held;
        call qc.poke
    }
    action by_copy_function = {
        var qk := c.kept;
        call qk.poke
    }
    action by_parent_member(p:rec) = {
        var wp := p.sv;
        call wp.poke
    }
    action by_own_member(p:holder) = {
        var wo := p.own;
        call wo.poke
    }
    action by_applied_member(p:rec) = {
        var wk := p.keyed;
        call wk.poke
    }
    action by_state_member = {
        var ws := st.own;
        call ws.poke
    }
    action by_function = {
        var qf := f0;
        call qf.poke
    }
    action by_two_steps = {
        var ta := sr;
        var tb := ta.g;
        call ta.poke;
        call tb.poke
    }
    action by_bracketed(x:t) = {
        var z := bag;
        z := z.append(x)
    }
}
"""


# A local copied from a formal or from another local (`var q := p`): Ivy's
# `compile_local` gives it its source's sort. Each build carries the source's receiver
# over unchanged, a written sort or the one an initialiser gives, so a copy adds no
# lookup; a member read through an inferred local stays untyped, as `TWO_STEPS` of
# `tests/test_calls_only_edges.py` pins. Each local has its own name, so each `call`
# line is written once.
COPIED_LOCALS = """#lang ivy1.7

type idx
type t

module vector(range) = {
    type this
    action append(a:this, v:range) returns (a:this)
}

autoinstance vector[range] : vector(range)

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

action make_leaf returns (r:leaf)
action make_rec returns (r:rec)

individual sv : leaf
relation ok(X:leaf)

module m = {
    action go(p:leaf) = {
        var qm := p;
        call qm.poke
    }
}

instance mc : m

object user = {
    action by_formal(p:leaf) = {
        var qf := p;
        call qf.poke
    }
    action by_typed_local = {
        var tl : leaf;
        var qt := tl;
        call qt.poke
    }
    action by_call_typed = {
        var ac := make_leaf;
        var bc := ac;
        call bc.poke
    }
    action by_field_typed(s:rec) = {
        var af := s.g;
        var bf := af;
        call bf.poke
    }
    action by_state_typed = {
        var av := sv;
        var bv := av;
        call bv.poke
    }
    action by_copy_of_copy(p:leaf) = {
        var ab := p;
        var bb := ab;
        call bb.poke
    }
    action by_its_own_name(own:leaf) = {
        var own := own;
        call own.poke
    }
    action by_local_hiding_formal(h:rec) = {
        var h : leaf;
        var qh := h;
        call qh.poke
    }
    action by_copy_then_field(s:rec) = {
        var ar := s;
        var br := ar.g;
        call br.poke
    }
    action by_return_copy returns (r:leaf) = {
        var qr := r;
        call qr.poke
    }
    action by_outer_into_block(p:leaf) = {
        var ob := p;
        if true {
            var ib := ob;
            call ib.poke
        }
    }
    action by_empty_application(p:leaf) = {
        var qe := p();
        call qe.poke
    }
    action by_inferred_copy_then_field = {
        var ai := make_rec;
        var bi := ai;
        var ci := bi.g;
        call ci.poke
    }
    action by_binder = {
        if some x:leaf. ok(x) {
            var qx := x;
            call qx.poke
        }
    }
    action by_unknown_sort(z0:vector[t], e:t) = {
        var qz := z0;
        qz := qz.append(e)
    }
}
"""


# Ivy 1.7 copies a module's `variant` into each instance, on the instance's line; both
# builds read that copy's `variant` row (engine-landing 414), so a call through the base
# reaches the base's `m` and the copy's.
VARIANT_COPY = """#lang ivy1.7

type byte

object base = {
    type this
    action m(x:this)
}

module ep = {
    variant this of base = struct {
        n : byte
    }
    action m(x:this)
}

instance copy_ep : ep

object user = {
    action go(x:base) = {
        call x.m
    }
}
"""
