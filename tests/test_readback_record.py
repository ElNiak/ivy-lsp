"""Read-backs are keyed by witness content, so they survive a reindex."""

import json

import pytest

from ivy_lsp.core.semantic.readback import (
    READBACK_FILENAME,
    ReadbackRecord,
    assertion_sites,
    load_readbacks_to_change,
    read_stored_readbacks,
    save_readbacks,
    witness_hash,
)


def test_hash_is_stable_across_whitespace():
    assert witness_hash("a > 0 ;", "require") == witness_hash("a  >  0", "require")


def test_hash_changes_when_the_predicate_changes():
    assert witness_hash("a > 0", "require") != witness_hash("a >= 0", "require")


def test_hash_changes_when_the_kind_changes():
    assert witness_hash("a > 0", "require") != witness_hash("a > 0", "assert")


def test_hash_is_of_the_tokens_and_not_of_the_spaces_between_them():
    """A read-back is paid for, so a reformatted line must not cost a new one."""
    spaced = witness_hash("( a & b ) | c.d ~= 0", "require", ["if g( x )"])
    assert spaced == witness_hash("(a&b)|c.d~=0", "require", ["if g(x)"])
    assert spaced == witness_hash("(a & b) # why\n | c.d ~= 0;", "require", ["if g(x)"])
    assert witness_hash("a - > b", "require") != witness_hash("a -> b", "require")


def test_hash_does_not_collapse_all_whitespace():
    """Pins the normalizer to collapsing whitespace runs, not deleting them.

    Distinct tokens separated only by whitespace ("not x") must not collide
    with the same tokens run together ("notx") — the normalizer must never
    be widened to `_WS.sub("", ...)`.
    """
    assert witness_hash("not x", "require") != witness_hash("notx", "require")


def test_hash_changes_when_the_conditions_around_the_predicate_change():
    plain = witness_hash("a > 0", "require")
    under = witness_hash("a > 0", "require", ["if g"])
    assert len({plain, under, witness_hash("a > 0", "require", ["else g"])}) == 3
    assert under != witness_hash("a > 0", "require", ["if g", "if h"])
    assert under == witness_hash("a  > 0;", "require", ["if  g"])


def test_hash_changes_when_the_event_does():
    """The words of another handler are checked at another moment."""
    before = witness_hash("a > 0", "require", ["if g"], "before o.f")
    others = [
        witness_hash("a > 0", "require", ["if g"], event)
        for event in ("", "after o.f", "before o.g", "action o.f", "implement o.f")
    ]
    assert len({before, *others}) == 6
    assert before == witness_hash("a > 0", "require", ["if g"], "before  o . f # why")


def _sites(source):
    return [
        (site.line, site.kind, site.formula_text, site.conditions, site.tags)
        for site in assertion_sites(source, "m.ivy")
    ]


_BODY = """#lang ivy1.7
action f(x:t) = {
    # [rfc1:1] the tag leads the comment above
    require x > 0;
    if g(x) {
        assert x > 1; # [rfc1:2]
    } else {
        ensure p(x)
            & q(x); # [rfc1:3, rfc1:4]
    };
    y := x; # [rfc1:5]
    assume r(x)
}
"""


def test_every_assertion_of_a_body_has_its_words_its_conditions_and_its_tags():
    """A tag on a statement's last line is the statement's, as coverage credits it."""
    assert _sites(_BODY) == [
        (3, "require", "x > 0", (), ("rfc1:1",)),
        (5, "assert", "x > 1", ("if g(x)",), ("rfc1:2",)),
        (7, "ensure", "p(x) & q(x)", ("else g(x)",), ("rfc1:3", "rfc1:4")),
        (11, "assume", "r(x)", (), ()),
    ]


def _events(source):
    return [site.event for site in assertion_sites(source, "m.ivy")]


def test_the_event_of_an_assertion_is_the_handler_it_stands_in():
    """``around`` is read as Ivy reads it: a ``before`` and an ``after``."""
    source = """#lang ivy1.7
action f(x:t) = { require x > 0; }
before f { require x > 0; }
after f(x:t) { require x > 0; }
implement f { require x > 0; }
around f { require x > 0; ... require x > 0; }
invariant x > 0
"""
    assert _events(source) == [
        "action f",
        "before f",
        "after f",
        "implement f",
        "before f",
        "after f",
        "",
    ]


def test_an_events_action_has_the_name_it_is_declared_by():
    """So one action is one event however its handler writes it, and no two are one."""
    source = """#lang ivy1.7
object a = {
    action go(x:t)
    before go { require x > 0; }
    object b = {
        action go(x:t)
        before go { require x > 0; }
    }
}
before a . go { require x > 0; }
before a.b.go { require x > 0; }
module m(act) = {
    before act.go { require x > 0; }
}
before included.go { require x > 0; }
"""
    assert _events(source) == [
        "before a.go",
        "before a.b.go",
        "before a.go",
        "before a.b.go",
        "before m.act.go",
        "before included.go",
    ]


def test_an_action_the_file_does_not_declare_is_told_apart_by_the_bodies_around():
    """An included file may declare one such action in each of two objects."""
    source = """#lang ivy1.7
include packets
object packet = {
    ...
    object p = {
        ...
        before replay(x:t) { require x > 0; }
        around replay { require x > 0; ... }
    }
    object q = { ... before replay { require x > 0; } }
}
object packet = { ... object p = { ... before  replay { require x > 0; } } }
module m(act) = { before replay { require x > 0; } }
before packet.p.replay { require x > 0; }
"""
    assert _events(source) == [
        "before replay in packet.p",
        "before replay in packet.p",
        "before replay in packet.q",
        "before replay in packet.p",
        "before replay in m",
        "before packet.p.replay",
    ]


def test_a_declared_action_and_init_are_one_event_in_every_body():
    """Ivy looks the action up from the inside out, and has one ``init``."""
    source = """#lang ivy1.7
action send(x:t)
object p = {
    before send { require x > 0; }
    after init { ensure x > 0; }
}
object q = {
    before send { require x > 0; }
    after init { ensure x > 0; }
}
"""
    assert _events(source) == ["before send", "after init"] * 2


def test_a_statement_after_another_on_its_line_has_the_tag_of_its_own_last_line():
    source = """#lang ivy1.7
action f(required:t) = {
    require required & b; require required
        & b; # [rfc1:2]
}
"""
    assert _sites(source) == [
        (2, "require", "required & b", (), ()),
        (2, "require", "required & b", (), ("rfc1:2",)),
    ]


def test_a_declared_invariant_is_an_assertion_up_to_the_next_declaration():
    source = """#lang ivy1.7
# [rfc1:1] holds at every state
invariant [ratio] a(C) = 0
    | b(C) = a(C) / 3  # a comment is none of its words

relation r(C:t)
object o = {
    invariant r(C) -> a(C) = 0 # [rfc1:2]
}
invariant forall X, Y. r(X) & r(Y) -> X = Y proof { tactic auto }
"""
    assert _sites(source) == [
        (2, "invariant", "a(C) = 0 | b(C) = a(C) / 3", (), ("rfc1:1",)),
        (7, "invariant", "r(C) -> a(C) = 0", (), ("rfc1:2",)),
        (9, "invariant", "forall X, Y. r(X) & r(Y) -> X = Y", (), ()),
    ]


def test_a_loops_own_invariant_is_no_declared_one():
    source = """#lang ivy1.7
action f = {
    while i < n
        invariant i <= n # [rfc1:1]
    {
        require i < n; # [rfc1:2]
    }
}
"""
    assert _sites(source) == [(5, "require", "i < n", ("while i < n",), ("rfc1:2",))]


def test_a_text_ivys_lexer_refuses_is_read_too():
    """The key must not depend on whether Ivy read the file."""
    source = "action f = { require $ x > 0; # [rfc1:1]\n}\n"
    source += "action g = { if c { require y; } }\n"
    assert _sites(source)[1:] == [(2, "require", "y", ("if c",), ())]


def test_roundtrip_through_disk(tmp_path):
    rec = ReadbackRecord(
        witness_hash=witness_hash("a > 0", "require"),
        rendering="Asserts that a is strictly greater than zero.",
        model="claude-opus-5",
        created_at="2026-09-09T00:00:00Z",
        req_ids=["rfc4271:4.2"],
        answers={"rfc4271:4.2": {"answer": "matches", "answered_at": "2026-09-10"}},
    )
    save_readbacks(str(tmp_path), {rec.witness_hash: rec})
    back = read_stored_readbacks(str(tmp_path))[0]
    assert back[rec.witness_hash] == rec


def test_an_answer_that_is_none_of_the_three_is_read_as_no_answer(tmp_path):
    """So a file edited by hand never counts as confirmed or as disputed."""
    entry = {"witness_hash": "w", "rendering": "r", "model": "m", "created_at": "t"}
    good = {"answer": "matches", "answered_at": "t"}
    bad = {"b": {"answer": ["matches"]}, "c": {"answer": "yes"}, "d": "matches"}
    stored = {"w": {**entry, "answers": {"a": good, **bad}}}
    stored["none"] = {**entry, "answers": None}
    (tmp_path / READBACK_FILENAME).write_text(json.dumps(stored))

    records, faults = read_stored_readbacks(str(tmp_path))

    assert (records["w"].answers, records["none"].answers) == ({"a": good}, {})
    assert records["w"].answer_on("b") == {"answer": None, "answered_at": None}
    [fault] = faults
    assert fault.startswith("entry w has an answer that is none of matches")


def test_load_is_empty_when_absent(tmp_path):
    assert read_stored_readbacks(str(tmp_path))[0] == {}


def test_load_returns_empty_for_non_object_json(tmp_path):
    """A valid-but-wrong-shape file (e.g. a JSON array) must not crash.

    A top-level JSON array is neither absent, unreadable, nor invalid JSON, but it
    is not the documented object shape either.
    """
    (tmp_path / READBACK_FILENAME).write_text(json.dumps(["not", "an", "object"]))
    assert read_stored_readbacks(str(tmp_path))[0] == {}


@pytest.mark.parametrize(
    "damage",
    ["{", "[1]", "[" * 100_000, None],
    ids=["cut off", "a list", "too deep", "a folder"],
)
def test_a_file_that_cannot_be_read_is_one_fault(tmp_path, damage):
    path = tmp_path / READBACK_FILENAME
    path.write_text(damage) if damage else path.mkdir()

    records, faults = read_stored_readbacks(str(tmp_path))

    assert (records, len(faults)) == ({}, 1)


def _stored(folder, **more):
    """Write one read-back with *more* fields, as JSON that a person may have edited."""
    entry = {"witness_hash": "w", "rendering": "r", "model": "m", "created_at": "t"}
    text = json.dumps({"w": {**entry, **more}})
    (folder / READBACK_FILENAME).write_text(text)
    return text


@pytest.mark.parametrize("field", ["req_ids", "answers"])
def test_a_null_holds_nothing_so_the_file_can_be_changed(tmp_path, field):
    _stored(tmp_path, **{field: None})

    [record] = load_readbacks_to_change(str(tmp_path)).values()

    assert (record.req_ids, record.answers) == ([], {})


@pytest.mark.parametrize("doubled", ["w", "rendering"])
def test_a_key_that_stands_twice_keeps_the_file_from_being_changed(tmp_path, doubled):
    """As a merge of two branches can leave it; a reader gets only the last one."""
    text = _stored(tmp_path)
    again = text[1:-1] if doubled == "w" else '"rendering": "s"'
    end = "}" if doubled == "w" else "}}"
    path = tmp_path / READBACK_FILENAME
    path.write_text(text[: -len(end)] + f", {again}" + end)

    with pytest.raises(ValueError, match=f"the key {doubled} stands more than once"):
        load_readbacks_to_change(str(tmp_path))


def test_faults_of_one_kind_are_told_once(tmp_path):
    """A newer version that adds a field leaves the same fault in every entry."""
    entry = {"rendering": "r", "model": "m", "created_at": "t", "a_later_field": 1}
    stored = {f"w{n}": {"witness_hash": f"w{n}", **entry} for n in range(300)}
    (tmp_path / READBACK_FILENAME).write_text(json.dumps(stored))

    assert read_stored_readbacks(str(tmp_path)) == (
        {},
        ["entry w0 has a missing or an unknown field (and 299 more)"],
    )


def test_save_raises_when_the_target_cannot_be_created(tmp_path):
    """A lost LLM-generated rendering must surface as an error, not silence.

    `save_readbacks` calls `os.makedirs(index_dir, exist_ok=True)`; pointing
    it at a path that already exists as a plain file makes that raise
    `FileExistsError`, which must propagate rather than being logged away.
    """
    blocked = tmp_path / "not_a_directory"
    blocked.write_text("occupied")
    with pytest.raises(OSError):
        save_readbacks(str(blocked), {})


def test_a_failed_save_leaves_the_previous_records_intact(tmp_path, monkeypatch):
    """A failed write must not cost the renderings already on disk.

    The original ``open(path, "w")`` truncated before writing, and
    nothing can be read from a truncated file -- so a crash mid-write cost every
    rendering recorded so far. Writing to a temp file and
    ``os.replace``-ing it into place makes the swap atomic.
    """
    first = ReadbackRecord(
        witness_hash="abc123",
        rendering="Asserts h is zero or at least three.",
        model="claude-opus-5",
        created_at="2026-09-09T00:00:00+00:00",
        req_ids=["rfc4271:4.2.2"],
    )
    save_readbacks(str(tmp_path), {first.witness_hash: first})

    def _boom(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("ivy_lsp.core.semantic.readback.os.replace", _boom)
    second = ReadbackRecord(
        witness_hash="def456",
        rendering="Asserts something else.",
        model="claude-opus-5",
        created_at="2026-09-09T00:00:01+00:00",
    )
    with pytest.raises(OSError):
        save_readbacks(str(tmp_path), {second.witness_hash: second})

    survivors = read_stored_readbacks(str(tmp_path))[0]
    assert list(survivors) == ["abc123"]
    assert survivors["abc123"].rendering.startswith("Asserts h is zero")


def test_a_failed_save_leaves_no_temp_file_behind(tmp_path, monkeypatch):
    """Residue would accumulate in .ivy-index/ on every failed write."""
    monkeypatch.setattr(
        "ivy_lsp.core.semantic.readback.os.replace",
        lambda *_a, **_k: (_ for _ in ()).throw(OSError("disk full")),
    )
    with pytest.raises(OSError):
        save_readbacks(str(tmp_path), {})

    assert list(tmp_path.iterdir()) == []


def test_a_successful_save_leaves_no_temp_file_behind(tmp_path):
    record = ReadbackRecord(
        witness_hash="abc123",
        rendering="Asserts h is zero.",
        model="claude-opus-5",
        created_at="2026-09-09T00:00:00+00:00",
    )
    save_readbacks(str(tmp_path), {record.witness_hash: record})

    assert [p.name for p in tmp_path.iterdir()] == [READBACK_FILENAME]
