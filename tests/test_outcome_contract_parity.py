"""The vendored copy in panther-ivy-plugin must stay byte-identical."""

from ivy_lsp.mcp import outcome as oc


def test_module_matches_its_recorded_hash():
    assert oc.self_hash() == oc.OUTCOME_CONTRACT_SHA256, (
        "outcome.py changed without updating OUTCOME_CONTRACT_SHA256. "
        "Run scripts/update_outcome_hash.py, then copy the file to "
        "panther-ivy-plugin/plugins/panther-ivy-plugin/hooks/scripts/lib/"
        "outcome_contract.py"
    )
