"""Regression test: tier3 compile enrichment must not delete RFC annotations.

``SemanticModel.update_file`` documents that it "Preserves data from other
tiers for the same file", but its removal filter (``existing_rank <=
new_rank``) treats tier3 as the highest rank, so a tier3 update wipes
tier1/tier2 nodes too. ``enrich_semantic_model``
(``ivy_lsp/core/compilation/graph_enrichment.py``) builds its ``nodes``
list from the compiled IR's sorts/symbols/actions only -- it never
re-supplies ``RfcAnnotation``, because RFC bracket-tag comments are
stripped from the source before it reaches the compiler. Before the fix,
this meant every compiled file lost 100% of its RFC coverage annotations.

This test seeds the model at tier1 (an RfcAnnotation) and tier2 (a
SymbolNode), then drives a real tier3 update through
``enrich_semantic_model`` -- the actual call site of the fix -- supplying
only a compiled type (TypeNode), and asserts the RFC annotation survives.

Note: it deliberately does NOT assert that the tier2 SymbolNode survives.
Unlike RfcAnnotation, SymbolNode/TypeNode full-replace-on-tier3 semantics
are intentional: tier3 is meant to supersede tier1/tier2 type/symbol data
with the compiler's authoritative view. Per-type tier scoping (skip
removal for node types absent from the incoming batch) was considered and
rejected as the fix: ``run_tier1`` legitimately calls
``update_file(fp, [], [], "tier1")`` when the last RFC comment is deleted
from a file, and under per-type scoping that empty batch would never
remove the stale annotation, since "no annotations in this batch" is
indistinguishable from "tier1 doesn't own annotations" -- the deleted
annotation would persist forever.

Note on the fix location: per the task's explicit constraint,
``SemanticModel.update_file`` itself is NOT changed -- it keeps its
existing full-replace-by-rank algorithm. The fix instead lives in the
caller, ``enrich_semantic_model``, which now re-reads the model's
existing RfcAnnotation nodes for the file and re-supplies them in its
``nodes`` list before calling ``update_file``. Consequently this test
exercises ``enrich_semantic_model`` directly rather than calling
``model.update_file(...)`` in isolation: a test that bypasses
``enrich_semantic_model`` never reaches the fixed code and would remain
red even after the fix.
"""

from ivy_lsp.core.compilation.graph_enrichment import enrich_semantic_model
from ivy_lsp.core.compilation.ir import CompiledModuleIR, SortIR
from ivy_lsp.core.semantic.model import SemanticModel
from ivy_lsp.core.semantic.nodes import RfcAnnotation, SymbolNode


def test_tier3_enrichment_preserves_tier1_rfc_annotations():
    """Tier3 compile enrichment cannot see RFC comments, so it must not delete them."""
    model = SemanticModel()

    # Seed tier1: an RFC annotation the compiler can never reproduce.
    ann = RfcAnnotation(id="f.ivy:10:0", file="f.ivy", line=10, tags=["rfc4271:6.1"])
    model.update_file("f.ivy", [ann], [], "tier1")

    # Seed tier2: an AST-derived symbol, alongside the same annotation
    # re-supplied -- mirroring exactly what the real run_tier2() does
    # (analysis_pipeline.py always re-includes RFC annotations in its
    # tier2 batch; see the "Reuse RFC annotations from T1" comment there).
    tier2_sym = SymbolNode(
        id="f.ivy:3:bar",
        name="bar",
        qualified_name="bar",
        kind="relation",
        file="f.ivy",
        line=3,
        tier="tier2",
    )
    model.update_file("f.ivy", [tier2_sym, ann], [], "tier2")

    # Drive a real tier3 update through enrich_semantic_model, supplying
    # only a compiled type -- exactly the shape of a real compile pass.
    ir = CompiledModuleIR(
        sorts={
            "pkt_type": SortIR(
                name="pkt_type", is_enumerated=True, constructors=("initial",)
            ),
        },
        success=True,
        source_file="f.ivy",
    )
    enrich_semantic_model(model, ir, "f.ivy")

    surviving = model.get_nodes_by_type(RfcAnnotation)
    assert (
        surviving
    ), "tier3 enrichment wiped the tier1 RFC annotations it cannot reproduce"
    assert surviving[0].id == "f.ivy:10:0"
