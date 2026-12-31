"""Ivy files whose instances copy a module, each read by Ivy's own parser."""

from __future__ import annotations

# A module's body, copied by instances in another file: a member of the copy, a
# parameter given an action, a free name the module's declaring object also declares
# (the copy's is the top-level one), a monitor on a member, an ``instantiate`` in an
# object, a nested instance and a module nobody instantiates. ``mon``'s formals come
# from an ``implement``'s own header (``c``) and from a free mixee's row in this
# file, not the instance's (``n``): neither is ever a reference.
MODULE_BODIES = """#lang ivy1.7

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

module plain = {
    action go(b:bool) = {
        call recv_x(b)
    }
}

module outer = {
    instance i : plain
}

module lonely = {
    action alone(b:bool) = {
        call recv_x(b)
    }
}

module mon = {
    action set_ep(b:bool)
    implement set_ep(c:bool) {
        call target(c)
    }
    after recv_x {
        call target(n)
    }
}
"""


MODULE_USES = """#lang ivy1.7

include bodies

instance a : holder.ep(target)

object z = {
    instantiate plain
}

instance o : outer

instance m : mon
"""


def extracted_files(tmp_path, texts=None):
    """Each file's text and tier-1 extraction, the instances' file included.

    Args:
        tmp_path: The folder the files are written in.
        texts: Each file's text, by its name; None writes ``MODULE_BODIES`` and
            ``MODULE_USES``.

    Returns:
        ``(text, extraction)`` by file path.
    """
    from ivy_lsp.core.parsing.tiered_extractor import TieredExtractor

    def resolve(name, _from_file):
        path = tmp_path / f"{name}.ivy"
        return str(path) if path.is_file() else None

    if texts is None:
        texts = {"bodies.ivy": MODULE_BODIES, "uses.ivy": MODULE_USES}
    for name, text in texts.items():
        (tmp_path / name).write_text(text)
    extractor = TieredExtractor(resolve_callback=resolve)
    files = {}
    for name, text in texts.items():
        path = str(tmp_path / name)
        result = extractor.extract(text, path)
        assert result.tier_used == 1, result.errors
        files[path] = (text, result)
    return files
