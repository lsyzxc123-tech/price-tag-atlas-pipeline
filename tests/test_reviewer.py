import copy
import json

import pytest

from pta import plan as planmod
from pta.adapters.tts_kokoro import FakeTTS
from pta.agents import packager, producer, reviewer


def nums(plan, cpi):
    return reviewer.check_numbers(planmod.resolve(plan), {"cpi_u": cpi}.__getitem__)


def test_shipped_plans_are_valid_and_numbers_trace(cpi):
    from pathlib import Path
    for p in sorted((Path(__file__).resolve().parents[1] / "plans").glob("*.json")):
        raw = planmod.load_raw(p)
        assert planmod.fill_values(raw, {"cpi_u": cpi}.__getitem__) == raw, f"{p.name}: run `pta fill`"
        assert nums(raw, cpi) == []
        assert not any(reviewer.check_language(raw).values())


@pytest.mark.parametrize("mutate, expect", [
    (lambda p: p["script"][1].__setitem__("cap", "It still lost $25."), "caption number 25"),
    (lambda p: p["data_points"]["rise"].__setitem__("value", 33.0), "data point rise"),
    (lambda p: p["script"][5]["scene"]["bars"][0].__setitem__("value", 35), "scene value=35"),
    (lambda p: p["script"][6]["scene"]["mark"].__setitem__("label", "9.9%"), "on-screen number 9.9"),
    (lambda p: p["script"][4]["scene"]["counter"].__setitem__("to", 140), "counter to=140"),
    (lambda p: p["script"][9].__setitem__("facts", []), "caption number 3.7"),
    (lambda p: p["script"][9].__setitem__("facts", ["nope"]), "unknown facts"),
    (lambda p: p["script"][9]["scene"].__setitem__("kicker", "SEP '24 → SEP '26"), "on-screen number 24"),
])
def test_number_check_catches_tampering(sample_plan, cpi, mutate, expect):
    p = copy.deepcopy(sample_plan)
    mutate(p)
    errs = nums(p, cpi)
    assert any(expect in e for e in errs), errs


def test_rounding_is_half_up():
    assert planmod.round_half_up(2.5, 0) == 3 and planmod.round_half_up(0.125, 2) == 0.13
    assert reviewer.tokens("SEP '25 → $1,234.50 and 9.1%") == [(25.0, 0, True), (1234.5, 2, False), (9.1, 1, False)]


def test_language_lint(sample_plan):
    p = copy.deepcopy(sample_plan)
    p["script"][2]["say"] = "Let's dive in. My friend once paid less, so you should buy now. Guaranteed."
    r = reviewer.check_language(p)
    assert r["banned"] and r["advice"] and r["anecdote"]


def test_originality(sample_plan, con):
    assert reviewer.check_originality(sample_plan, con) == []
    con.execute("INSERT INTO scripts(video_id, format, hook, text, occupation, region, plan_sha256) VALUES(?,?,?,?,?,?,?)",
                ("old", "short", "Nobody touched your $50 bill.", planmod.script_text(sample_plan), "nurse", "New York", "x"))
    p = {**sample_plan, "occupation": "nurse", "region": "New York"}
    errs = " | ".join(reviewer.check_originality(p, con))
    assert "similarity" in errs and "hook shape" in errs and "same occupation" in errs and "same region" in errs
    assert reviewer.cosine("rent is up again this year", "a nurse earns this much per hour") == 0


def test_schema_rejects_bad_plans(sample_plan, tmp_path):
    import jsonschema
    for mutate in (lambda p: p.pop("disclosure"), lambda p: p["data_points"].__setitem__("x", {"literal": 3}),
                   lambda p: p["script"][0]["scene"].__setitem__("type", "stock_footage"), lambda p: p.__setitem__("format", "square")):
        p = copy.deepcopy(sample_plan)
        mutate(p)
        f = tmp_path / "p.json"
        f.write_text(json.dumps(p))
        with pytest.raises(jsonschema.ValidationError):
            planmod.load_raw(f)


MINI = {"hook": 0, "hook2": 1, "last": 9, "loop": 11}


@pytest.fixture()
def mini_plan(sample_plan, tmp_path):
    p = copy.deepcopy(sample_plan)
    p["video_id"] = "t001-mini"
    p["script"] = [p["script"][i] for i in MINI.values()]
    f = tmp_path / "mini.json"
    f.write_text(json.dumps(p))
    return f


@pytest.mark.slow
def test_end_to_end_gate(mini_plan, con):
    """Render with the fake voice, then prove the gate: no PASS, no package; unknown asset, no PASS."""
    m = producer.produce(mini_plan, con, tts=FakeTTS(), workers=2)
    out = producer.latest("t001-mini")
    assert (out / "video.mp4").exists() and m["cost_usd"] == 0 and m["version"] == 1
    assert producer.produce(mini_plan, con, tts=FakeTTS(), workers=2)["idempotency_key"] == m["idempotency_key"]
    assert len(list(out.parent.glob("v*"))) == 1  # same inputs: no second render

    with pytest.raises(RuntimeError, match="not reviewed"):
        packager.package("t001-mini", con)
    r = reviewer.review("t001-mini", con)
    by = {c["name"]: c["result"] for c in r["checks"]}
    assert by["numbers_vs_source"] == "PASS" and by["container"] == "FAIL" and by["word_count"] == "FAIL"
    assert by["rights"] == "PASS" and by["visual_qa"] == "NA" and r["verdict"] == "REVISE"
    with pytest.raises(RuntimeError, match="never packaged"):
        packager.package("t001-mini", con)

    con.execute("DELETE FROM rights_ledger WHERE asset_id='font:inter-display'")
    r2 = reviewer.review("t001-mini", con, write=False)
    assert {c["name"]: c["result"] for c in r2["checks"]}["rights"] == "FAIL"

    # a forged PASS still cannot ship a file that changed after review
    forged = {**r, "verdict": "PASS"}
    (out / "review.json").write_text(json.dumps(forged))
    with open(out / "video.mp4", "ab") as f:
        f.write(b"x")
    with pytest.raises(RuntimeError, match="changed after review"):
        packager.package("t001-mini", con)


def test_description_always_carries_disclosure(sample_plan):
    meta = {"cpi_u": {"title": "CPI-U", "publisher": "BLS", "landing_url": "https://www.bls.gov/cpi/", "last": "2026-09", "caveats": ""}}
    d = packager.build_description(sample_plan, {"datasets": {"cpi_u": {"retrieved": "2026-11-30"}}}, meta)
    assert "AI-generated narration" in d and "Not financial advice" in d and "retrieved 2026-11-30" in d and "#inflation" in d
    assert "human-reviewed" not in d and "Note" not in d and "http" not in d  # nothing untrue, nothing that is not needed
    assert "- BLS: CPI-U, data through 2026-09, retrieved 2026-11-30" in d and len(d) < 500
    long = {**sample_plan, "description": "First sentence is short. " + "Method detail " * 30 + "."}
    assert packager.build_description(long, {"datasets": {}}, {}).startswith("First sentence is short.\n")
    assert packager.lead({**sample_plan, "description": "x" * 300}) == sample_plan["titles"][-1]


@pytest.mark.slow
def test_layout_overflow_flags_clipped_text(sample_plan, cpi):
    from pta.adapters.tts_kokoro import SR, FakeTTS
    from pta.render import frames
    load = {"cpi_u": cpi}.__getitem__

    def run(p):
        plan = planmod.resolve(p)
        tl = frames.timeline(plan, [len(FakeTTS().synth(line["say"])) / SR for line in plan["script"]])
        return reviewer.check_layout(plan, tl, load)
    assert run(sample_plan) == []
    bad = copy.deepcopy(sample_plan)
    bad["script"][5]["scene"]["title"] = "A TITLE THAT IS MUCH TOO LONG TO FIT ON A PHONE SCREEN AT THIS SIZE"
    assert any("TOO LONG" in e for e in run(bad))


def test_numbers_must_settle_before_the_cut():
    bars = {"type": "bar_compare", "bars": [{"label": "A", "value": 47}, {"label": "B", "value": 71, "delay": 1.6}]}
    plan = {"script": [{"id": "ok", "scene": bars}, {"id": "short", "scene": bars},
                       {"id": "year", "scene": {"type": "big_number", "value": 2024, "count": False}}]}
    tl = {"starts": [0.0, 4.0, 4.9], "ends": [4.0, 4.9, 6.0]}
    errs = reviewer.check_settled(plan, tl)
    assert len(errs) == 1 and "short" in errs[0]  # 0.9 s scene: the bars land at 55% and leave under 0.5 s of hold
