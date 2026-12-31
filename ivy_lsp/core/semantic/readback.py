"""Blind read-back records: what an Ivy predicate literally asserts.

A read-back is a *rendering*, never a verdict. It is produced by an auditor
that has not seen the RFC requirement the predicate is tagged with, so that
the human comparing the two is not reading a rationalisation.

Records are keyed by the content of the witness rather than by file and line:
the statement's keyword, its predicate as written, the event it watches and the
tests around it. So a read-back survives reindexing and unrelated edits, and is
invalidated exactly when one of the four changes (`ReadbackReading`). The same
words at another event, or under other tests, are another witness, with a
read-back of their own.

Reading and writing are deliberately asymmetric, and that asymmetry is not a
bug to "harmonize": `read_stored_readbacks` never raises and says what it could not
read, since a report or a coverage figure is worth having without what cannot be read. A
`ReadbackRecord.rendering` is an LLM-generated audit artifact, and an answer is
the user's own, not derived data, so nothing may silently drop one:
`save_readbacks` raises on failure, and a writer starts from
`load_readbacks_to_change`, which refuses a file that it cannot read whole.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Literal,
    Optional,
    Sequence,
    Set,
    Tuple,
    get_args,
)

from ivy_lsp.core.analysis.lexer_requirement_extractor import (
    _declared_actions,
    requirements_from_tokens,
)
from ivy_lsp.core.parsing.fallback_scanner import _DECLARATION_WORDS
from ivy_lsp.core.parsing.object_scopes import (
    Scope,
    enclosing_path,
    module_parameters,
    token_scopes,
)
from ivy_lsp.core.parsing.source_scan import mask_comments_and_native
from ivy_lsp.core.parsing.token_stream import tokenize_by_pattern
from ivy_lsp.core.semantic.nodes import RfcAnnotation
from ivy_lsp.core.semantic.rfc_annotations import (
    annotated_code_index,
    parse_file_rfc_annotations,
)
from ivy_lsp.infra.utils.protocol_store import in_its_protocol
from ivy_lsp.infra.utils.source_masking import mask_non_code

READBACK_FILENAME = "readbacks.json"

_WS = re.compile(r"\s+")


def _one_line(text: str) -> str:
    return _WS.sub(" ", text.strip().rstrip(";").strip())


def _spaced(text: str) -> str:
    """The text's tokens, one space between two of them, no semicolon at the end."""
    return " ".join(tok.value for tok in tokenize_by_pattern(text).tokens).rstrip("; ")


def witness_hash(
    formula_text: str, kind: str, conditions: Sequence[str] = (), event: str = ""
) -> str:
    """A stable key for one asserted predicate, its event and the tests around it.

    It is a key of the tokens alone: spaces, line breaks, comments and a trailing
    semicolon are no part of it, so reformatting does not invalidate a read-back,
    while any change to the predicate's tokens, the event's or a condition's does.

    Args:
        formula_text: The predicate alone, without the keyword.
        kind: The statement keyword, e.g. ``"require"``.
        conditions: The tests around the statement, as `AssertionSite` holds
            them.
        event: The event the statement watches, as `AssertionSite` names it.

    Returns:
        A hex digest identifying the keyword, the predicate, the event and the
        conditions.
    """
    # The event keeps its place when there is none, and no part holds a line break,
    # so two different witnesses never join alike.
    parts = [f"{kind}:{_spaced(formula_text)}", *map(_spaced, (event, *conditions))]
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AssertionSite:
    """One statement of a source that asserts a predicate.

    Attributes:
        kind: Its keyword: ``require``, ``ensure``, ``assume``, ``assert`` or
            ``invariant``.
        formula_text: The predicate as written, comments left out, on one line.
        event: The handler it stands in: ``before``, ``after``, ``around`` or
            ``implement``, or ``action`` for an action's own body, and the action's
            name; ``""`` outside every body. An ``around`` is a ``before`` up to its
            ``...`` and an ``after`` from there. The name is the one the file
            declares the action by, whole, so two handlers that write it differently
            watch one event, and two objects' actions of one name are two: a nested
            object's is ``frame.ack.handle``, and one that a module's parameter
            stands for is named by the module and the parameter. Of an action the
            file does not declare, which body's it is cannot be told, so it is named
            as the handler writes it and by the bodies the handler stands in:
            ``before replay in packet.p``. Two such actions are two events, unless the
            file itself declares one of that name in a body around both handlers or
            outside every body; and one that is written in two bodies is two as well.
            A ``subclass`` or a ``process`` body is not read as a body. ``init`` is
            Ivy's own moment and the same in every body.
        conditions: The tests around it, outermost first, each after the word
            that opens its branch: ``if g(x)``, ``else g(x)``, ``while i < n``.
        line: The 0-based line of the keyword.
        last_line: The 0-based line the predicate ends on.
        tags: The RFC tags on any of these lines, or in a comment that leads
            to one of them, as coverage attributes a tag to its code.
    """

    kind: str
    formula_text: str
    event: str
    conditions: Tuple[str, ...]
    line: int
    last_line: int
    tags: Tuple[str, ...] = ()

    @property
    def witness_hash(self) -> str:
        """The key a read-back of this statement is stored under."""
        return witness_hash(self.formula_text, self.kind, self.conditions, self.event)


# What ends a declared invariant beside the next declaration: its scope's brace.
_INVARIANT_ENDS = _DECLARATION_WORDS | {"{", "}", ";"}


def _in_a_loops_header(tokens: Sequence[Any], i: int) -> bool:
    for tok in reversed(tokens[:i]):
        if tok.value in ("{", "}", ";"):
            return False
        if tok.value == "while":
            return True
    return False


def _declared_invariants(tokens: Sequence[Any], code: str) -> List[AssertionSite]:
    """The ``invariant`` declarations, which no action's body holds.

    A ``[label]`` is the declaration's name and no part of the predicate. A
    loop's own invariant is left out: the reader of bodies does not say what
    stands around it, so it would get a key that no change of that would move.
    """
    sites = []
    for i, tok in enumerate(tokens):
        if tok.value != "invariant" or _in_a_loops_header(tokens, i):
            continue
        start = i + 1
        if tokens[start:] and tokens[start].value == "[":
            start = next(
                (j + 1 for j in range(start, len(tokens)) if tokens[j].value == "]"),
                len(tokens),
            )
        stop = next(
            (
                j
                for j in range(start, len(tokens))
                if tokens[j].value in _INVARIANT_ENDS
            ),
            len(tokens),
        )
        if start >= stop:
            continue
        last = tokens[stop - 1]
        text = _one_line(code[tokens[start].lexpos : last.lexpos + len(last.value)])
        sites.append(
            AssertionSite("invariant", text, "", (), tok.lineno - 1, last.lineno - 1)
        )
    return sites


def _tags_by_line(
    source: str, annotations: Iterable[RfcAnnotation]
) -> Dict[int, List[str]]:
    """The RFC tags of each 0-based line of code, as coverage attributes them."""
    raw = source.split("\n")
    masked = mask_non_code(source).split("\n")
    tags: Dict[int, List[str]] = defaultdict(list)
    for ann in annotations:
        at = annotated_code_index(raw, masked, ann.line)
        if at is not None:
            tags[at] += ann.tags
    return tags


def _names_whole_actions(
    tokens: List[Any], scopes: List[Tuple[Scope, ...]]
) -> Callable[[str], bool]:
    """Tell whether a row's action is named whole, from what its file declares."""
    declared = {*_declared_actions(tokens, scopes), "init"}
    passed = module_parameters(tokens, scopes)

    def named_whole(action: str) -> bool:
        return action in declared or any(
            action == name or action.startswith(f"{name}.") for name in passed
        )

    return named_whole


def assertion_sites(source: str, filepath: str) -> List[AssertionSite]:
    """Read every asserting statement of a source: its event, conditions and tags.

    The text is always read by pattern, never by Ivy's lexer, so that a witness
    is the same in a process without Ivy and in a file that Ivy's lexer refuses.

    Args:
        source: The text of one ``.ivy`` file.
        filepath: Its path.

    Returns:
        The statements, in line order.
    """
    stream = tokenize_by_pattern(source, filepath)
    code = mask_comments_and_native(source)
    scopes = token_scopes(stream.tokens)
    named_whole = _names_whole_actions(stream.tokens, scopes)
    # Where each word ends that a statement's keyword can be, and the bodies around
    # it, by its line.
    keywords: Dict[Tuple[int, str], List[Tuple[int, Tuple[Scope, ...]]]]
    keywords = defaultdict(list)
    for tok, around in zip(stream.tokens, scopes):
        end = tok.lexpos + len(tok.value)
        keywords[tok.lineno - 1, tok.value].append((end, around))
    sites = _declared_invariants(stream.tokens, code)
    # Its tier is what makes a row carry the tests around it.
    for row in requirements_from_tokens(stream, filepath, "lexer")[0]:
        # A line may hold several statements, and the rows are in source order.
        start, around = keywords[row.line, row.kind].pop(0)
        end = start
        for word in row.formula_text.split():
            end = code.index(word, end) + len(word)
        conditions = tuple(f"{c['kind']} {c['text']}" for c in row.conditions or ())
        last_line = row.line + code.count("\n", start, end)
        handler = "action" if row.mixin_kind == "direct" else row.mixin_kind
        event = f"{handler} {row.monitor_action}"
        path = enclosing_path(around)
        if path and not named_whole(row.monitor_action):
            event += f" in {'.'.join(path)}"
        sites.append(
            AssertionSite(
                row.kind, row.formula_text, event, conditions, row.line, last_line
            )
        )

    tags_at = _tags_by_line(source, parse_file_rfc_annotations(source, filepath))
    tagged = []
    for site in sorted(sites, key=lambda site: site.line):
        lines = range(site.line, site.last_line + 1)
        tags = dict.fromkeys(tag for at in lines for tag in tags_at.get(at, ()))
        tagged.append(replace(site, tags=tuple(tags)))
    return tagged


#: What a user may answer when a rendering stands beside its requirement.
Answer = Literal["matches", "does_not_match", "unsure"]
ANSWERS = get_args(Answer)


@dataclass
class ReadbackRecord:
    """One auditor rendering of what a predicate literally asserts.

    ``req_ids`` are the requirement ids of the time it was recorded: they say what
    a stale record was about. A current one is paired by the tags its statement
    carries in the source (`ReadbackReading`). ``answers`` holds what the user said
    of this rendering beside a requirement, by its id: ``{"answer": one of `ANSWERS`,
    "answered_at": the time}``. It says nothing of another requirement's sentence, so
    one that the user has not compared is not in it.
    """

    witness_hash: str
    rendering: str
    model: str
    created_at: str
    req_ids: List[str] = field(default_factory=list)
    answers: Dict[str, Dict[str, str]] = field(default_factory=dict)

    def answer_on(self, req_id: str) -> Dict[str, Optional[str]]:
        """What the user said of this rendering beside one requirement.

        Args:
            req_id: The requirement's id.

        Returns:
            Its entry of ``answers``, each value None when it has none.
        """
        given = self.answers.get(req_id, {})
        return {key: given.get(key) for key in ("answer", "answered_at")}


def readbacks_version(index_dir: str) -> Optional[Tuple[int, int, int]]:
    """What changes whenever `save_readbacks` writes: a kept answer is dated by it.

    Args:
        index_dir: Directory that holds ``readbacks.json``.

    Returns:
        The file's number, time and size, or None when it cannot be read.
    """
    try:
        stat = os.stat(os.path.join(index_dir, READBACK_FILENAME))
    except OSError:
        return None
    return stat.st_ino, stat.st_mtime_ns, stat.st_size


class ReadbacksNotUnderstood(ValueError):
    """The stored read-backs are there, and not all of them can be read."""


def load_readbacks_to_change(index_dir: str) -> Dict[str, ReadbackRecord]:
    """Read every stored read-back, for a caller that writes the file back.

    Args:
        index_dir: Directory containing ``readbacks.json``.

    Returns:
        The records of `read_stored_readbacks`; empty when the file is absent.

    Raises:
        ReadbacksNotUnderstood: If the file cannot be read, or holds anything that a
            write of the returned records would lose. The text names the file, what
            is wrong and what to do.
    """
    records, faults = read_stored_readbacks(index_dir)
    if faults:
        path = os.path.join(index_dir, READBACK_FILENAME)
        raise ReadbacksNotUnderstood(
            f"{path} is left as it is, because writing it again would lose what this "
            f"version cannot read: {'; '.join(faults)}. Repair the file, or move it "
            "to another name to start a new one, and call again."
        )
    return records


def read_stored_readbacks(
    index_dir: str,
) -> Tuple[Dict[str, ReadbackRecord], List[str]]:
    """Read the stored read-backs, and say what of the file was not understood.

    It is for a reader. A caller that writes the file back takes
    `load_readbacks_to_change`, which leaves nothing out.

    Args:
        index_dir: Directory containing ``readbacks.json``.

    Returns:
        A mapping from witness hash to its `ReadbackRecord`, and one text for each kind
        of fault: the file as a whole, a key that stands twice, an entry left out, or a
        field read as empty. Every record has a list ``req_ids``, so consumers may
        iterate it without guarding, and ``answers`` that are each one of `ANSWERS`.
        Both are empty when the file is absent.
    """
    path = os.path.join(index_dir, READBACK_FILENAME)
    #: The entries with each kind of fault, as a newer version leaves it in all of them.
    faulty: Dict[str, List[str]] = defaultdict(list)

    def _object(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        # JSON keeps the last of two equal keys, as a merge of two branches can leave.
        for key, count in Counter(key for key, _ in pairs).items():
            if count > 1:
                what = "stands more than once, and only the last one is read"
                faulty[what].append(f"the key {key}")
        return dict(pairs)

    try:
        with open(in_its_protocol(path), "r", encoding="utf-8") as handle:
            raw = json.load(handle, object_pairs_hook=_object)
    except FileNotFoundError:
        return {}, []
    except OSError as exc:
        return {}, [f"it cannot be read ({exc.strerror})"]
    except (ValueError, RecursionError) as exc:
        return {}, [f"it is not valid JSON ({exc})"]
    if not isinstance(raw, dict):
        return {}, [f"expected an object, got {type(raw).__name__}"]
    out: Dict[str, ReadbackRecord] = {}
    for key, value in raw.items():
        try:
            record = ReadbackRecord(**value)
        except TypeError:
            faulty["has a missing or an unknown field"].append(f"entry {key}")
            continue
        # ``"req_ids": null`` survives construction: a ``default_factory``
        # does not fire for a key that is present and null, and the
        # ``TypeError`` guard above only catches a bad *signature*. It then
        # breaks every consumer that iterates it. Normalising here -- the one
        # boundary where untrusted JSON enters -- is what stops that reaching
        # `ivy_coverage`, where the exception would surface through
        # ``@safe_tool`` as an error response and cost the caller its whole
        # tag-coverage result. The check is by type rather than against None
        # so a string or a number lands here too, instead of being unioned
        # character by character. A null holds nothing, so it is no fault.
        if not isinstance(record.req_ids, list):
            if record.req_ids is not None:
                faulty[
                    f"has req_ids of type {type(record.req_ids).__name__}, not a list, "
                    "read as no requirement ids"
                ].append(f"entry {key}")
            record.req_ids = []
        stored = record.answers
        given = stored if isinstance(stored, dict) else {}
        record.answers = {
            req_id: entry
            for req_id, entry in given.items()
            if isinstance(entry, dict) and entry.get("answer") in ANSWERS
        }
        if stored is not None and record.answers != stored:
            faulty[
                f"has an answer that is none of {', '.join(ANSWERS)}, read as no answer"
            ].append(f"entry {key}")
        out[key] = record
    return out, [
        f"{named[0]} {what}"
        + (f" (and {len(named) - 1} more)" if len(named) > 1 else "")
        for what, named in faulty.items()
    ]


@dataclass(frozen=True)
class ReadbackReading:
    """Stored read-backs beside what the sources assert now.

    ``ivy_readback(report)``, ``ivy_coverage(stats)`` and ``ivy_rfc`` all say what
    the read-backs of a requirement are, and a reviewer reads them side by side, so
    each of them reads it here.

    Attributes:
        records: Every stored record, by its witness.
        tags: The RFC tags of each witness that a tagged statement of the sources
            has now, over every such statement.
        tagged: The tags of each tagged line of the sources, and whether its
            assertion is trivial, as `credit_exact_ids` takes them.
        statements: The first tagged statement of each witness in ``tags``. Its event
            and its conditions are the witness's; its line and its tags are its own.
    """

    records: Dict[str, ReadbackRecord]
    tags: Dict[str, Tuple[str, ...]]
    tagged: List[Tuple[List[str], bool]] = field(default_factory=list)
    statements: Dict[str, AssertionSite] = field(default_factory=dict)

    @property
    def current(self) -> Dict[str, ReadbackRecord]:
        """The records whose witness stands in the sources, by it."""
        return {key: rec for key, rec in self.records.items() if key in self.tags}

    @property
    def stale(self) -> List[ReadbackRecord]:
        """The records that no tagged statement has the witness of."""
        return [rec for key, rec in self.records.items() if key not in self.tags]

    @property
    def req_ids(self) -> Set[str]:
        """The requirement ids that the statements with a current record name."""
        return {tag for key in self.current for tag in self.tags[key]}

    def counts(self, covered: Set[str]) -> Dict[str, int]:
        """Count the covered requirements by what the user said of their read-backs.

        A statement without a current record holds no requirement back: the counts
        say what was compared, and coverage alone says what is asserted.

        Args:
            covered: The ids of the requirements that tag coverage credits. No
                other id is counted.

        Returns:
            ``confirmed``, the requirements for which each current record was
            answered ``matches``; ``disputed``, those for which one was answered
            ``does_not_match``; and ``unconfirmed``, the rest: no current record,
            or one that is unanswered for it or answered ``unsure``.
        """
        answers: Dict[str, Set[Optional[str]]] = {req_id: set() for req_id in covered}
        for key, record in self.current.items():
            for req_id in covered.intersection(self.tags[key]):
                answers[req_id].add(record.answer_on(req_id)["answer"])
        disputed = sum("does_not_match" in given for given in answers.values())
        confirmed = sum(given == {"matches"} for given in answers.values())
        return {
            "confirmed": confirmed,
            "disputed": disputed,
            "unconfirmed": len(covered) - confirmed - disputed,
        }


def hold_readbacks(
    records: Dict[str, ReadbackRecord], sources: Iterable[Tuple[str, str]]
) -> ReadbackReading:
    """Hold stored read-backs against the text of the sources.

    Args:
        records: The stored records, as `read_stored_readbacks` returns them.
        sources: The path and the text of each source.

    Returns:
        The records with the tags of every statement they may describe, and one
        statement of each witness.
    """
    tags: Dict[str, Dict[str, None]] = defaultdict(dict)
    tagged: List[Tuple[List[str], bool]] = []
    statements: Dict[str, AssertionSite] = {}
    for path, text in sources:
        annotations = parse_file_rfc_annotations(text, path)
        tagged += [(ann.tags, ann.trivial) for ann in annotations]
        if not annotations:
            continue  # Most files carry none, and reading the statements is slow.
        for site in assertion_sites(text, path):
            if site.tags:
                key = site.witness_hash
                tags[key].update(dict.fromkeys(site.tags))
                statements.setdefault(key, site)
    now = {key: tuple(names) for key, names in tags.items()}
    return ReadbackReading(records, now, tagged, statements)


def save_readbacks(index_dir: str, records: Dict[str, ReadbackRecord]) -> None:
    """Write read-backs to *index_dir*, creating it if needed.

    Unlike `read_stored_readbacks`, this raises on a failure: a
    `ReadbackRecord.rendering` is an LLM-generated audit artifact, so a
    caller must be able to tell "recorded" from "silently dropped" rather
    than lose one to an unreported disk error.

    The write goes to a temp file in *index_dir* and is then `os.replace`-d
    into place, so a reader never observes a half-written file. A plain
    ``open(path, "w")`` truncates first, so a crash mid-write would leave a file
    that nobody can read, and with it every rendering recorded so far would be
    lost. That is the same loss this function's raise-on-failure contract exists
    to prevent, arriving by a different route.

    Args:
        index_dir: Directory to write ``readbacks.json`` into.
        records: Mapping from witness hash to its `ReadbackRecord`.

    Raises:
        OSError: If *index_dir* cannot be created, or ``readbacks.json``
            cannot be written. The existing file is left intact in that case.
    """
    os.makedirs(in_its_protocol(index_dir), exist_ok=True)
    path = os.path.join(index_dir, READBACK_FILENAME)
    # Serialize before opening anything: a serialization failure must not
    # cost the caller the file that is already on disk.
    payload = json.dumps({k: asdict(v) for k, v in records.items()}, indent=2)
    fd, tmp_path = tempfile.mkstemp(
        dir=index_dir, prefix=f".{READBACK_FILENAME}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise
