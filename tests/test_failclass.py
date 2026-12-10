from pta.agents import failclass


def test_single_cause_and_mixed():
    assert failclass.classify(["visual_qa: frame 0: x"]) == "render_or_script"
    assert failclass.classify(["claims_sourced: line 6"]) == "script"
    assert failclass.classify(["rights: dataset:cpi: not in rights ledger"]) == "data"
    assert failclass.classify(["caption_sync: c"]) == "voice"
    assert failclass.classify(["container: d"]) == "render"
    assert failclass.classify(["numbers_in_context: a", "visual_qa: b"]) == "render_or_script"
    assert failclass.classify(["claims_sourced: a", "visual_qa: b"]) == "mixed"
    assert failclass.classify([]) == "unknown" and failclass.classify(["new_check: z"]) == "unknown"
