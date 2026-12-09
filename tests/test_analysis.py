"""Analysis stage P1: shadow measurements. A synthetic video (flat colours that change at the planned scene changes, a
repeated picture, one still stretch) stands in for a render so the file measurements can be checked against known truth."""
import json
import subprocess

import numpy as np
import pytest

from pta import plan as planmod
from pta.adapters.tts_kokoro import SR, FakeTTS
from pta.agents import analysis
from pta.render import audio, frames

FPS, W, H = 10, 72, 128


@pytest.fixture()
def folder(tmp_path, sample_plan):
    import soundfile as sf
    plan = planmod.resolve(sample_plan)
    clips = [FakeTTS().synth(l["say"], l.get("speed", 1.0)) for l in plan["script"]]
    tl = frames.timeline(plan, [len(c) / SR for c in clips])
    tr = audio.mix(plan, tl, clips)
    out = tmp_path / "v1"
    out.mkdir()
    types = [l["scene"]["type"] for l in plan["script"]]
    shade, tone = [], 0
    for i, t in enumerate(types):          # black and white flip at every scene-type change: a jump no score can miss
        tone = tone if i == 0 or t == types[i - 1] else 1 - tone
        shade.append(30 if tone == 0 else 225)
    rng = np.random.default_rng(1)
    raw = bytearray()
    for n in range(int(tl["total"] * FPS)):
        t = n / FPS
        i = max(k for k, s in enumerate(tl["starts"]) if t >= s - 1e-9) if t >= tl["starts"][0] else 0
        base = shade[i]
        fr = np.full((H, W), base, np.uint8)
        fr[:2 + (n % 3), :] = 255 - base      # a thin moving edge: motion that is not a cut
        raw += fr.tobytes()
    sf.write(out / "mix.wav", tr["mix"], audio.SR, subtype="PCM_16")
    sf.write(out / "voice.wav", tr["voice"], audio.SR, subtype="PCM_16")
    p = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}", "-r", str(FPS),
                        "-i", "-", "-i", str(out / "mix.wav"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out / "video.mp4")],
                       input=bytes(raw), capture_output=True)
    assert p.returncode == 0, p.stderr
    (out / "plan.json").write_text(json.dumps(sample_plan))
    (out / "timeline.json").write_text(json.dumps(tl))
    return out, plan, tl


def test_plan_items(sample_plan):
    plan = planmod.resolve(sample_plan)
    tl = frames.timeline(plan, [3.0] * len(plan["script"]))
    v = analysis.scene_variety(plan, tl, "short")
    assert v["source"] == "plan" and v["measured"] == len({l["scene"]["type"] for l in plan["script"]})
    assert all("t" in e and "t_end" in e for e in v["evidence"])
    r = analysis.scene_run(plan, tl, "short")
    assert r["measured"] >= 1 and r["threshold_basis"].startswith("design")
    c = analysis.first_cut_plan(plan, tl, "short")
    assert c["measured"] == pytest.approx(tl["starts"][1] if plan["script"][1]["scene"]["type"] != plan["script"][0]["scene"]["type"] else c["measured"])


def test_scene_run_flags_and_exempts():
    mk = lambda ty, extra=None: {"say": "x", "cap": "x", "scene": {"type": ty, **(extra or {})}}
    plan = {"script": [mk("a"), mk("b"), mk("b"), mk("b")]}
    tl = {"starts": [0, 1, 2, 3], "ends": [1, 2, 3, 4], "durs": [1] * 4}
    assert analysis.scene_run(plan, tl, "short")["result"] == "WARN"
    plan = {"script": [mk("a"), mk("b"), mk("b", {"draw_from": 1.0}), mk("b", {"draw_from": 2.0})]}
    assert analysis.scene_run(plan, tl, "short")["result"] == "PASS"       # callout-only lines do not extend the run


def test_caption_cps():
    ok = analysis.caption_cps([(0.0, 1.0, "twelve chars"), (1.0, 2.0, "fine")])
    bad = analysis.caption_cps([(0.0, 0.5, "this is far too many characters")])
    assert ok["result"] == "PASS" and bad["result"] == "WARN" and bad["evidence"][0]["t_end"] == 0.5
    assert analysis.caption_cps([])["result"] == "NA"


@pytest.mark.slow  # needs ffmpeg: the fast CI job has none, the full job installs it
def test_file_measurements_on_known_video(folder):
    out, plan, tl = folder
    res = analysis.write(out, root=out.parents[1])
    assert analysis.validate(res) == []
    by = {(i["id"], i["source"]): i for i in res["items"]}
    assert res["mode"] == "shadow" and res["proposals"] == []
    # the synthetic video changes colour exactly at each planned scene-type change, so every one must be found
    assert by[("cut_alignment", "file")]["measured"] == 0
    fc = by[("first_cut", "file")]
    types = [l["scene"]["type"] for l in plan["script"]]
    first = next(i for i in range(1, len(types)) if types[i] != types[0])
    assert fc["measured"] == pytest.approx(tl["starts"][first], abs=0.2)
    assert ("first_cut_plan_vs_file", "file") not in by
    assert by[("clipping", "file")]["measured"] == 0
    assert by[("voice_over_bed", "file")]["result"] in ("PASS", "WARN")
    for k in ("pronunciation_roundtrip", "graph_text_file", "graph_bars_file"):  # the test video is a 72x128 stand-in: no chart can be measured in it
        assert by[(k, "file")]["result"] == "NA" and by[(k, "file")]["reason"]
    assert all(by[(f"graph_{q}_plan", "plan")]["result"] == "PASS" for q in ("values", "scale", "layout", "palette", "settle"))
    assert ("graph_geometry", "file") not in by
    assert (out / "analysis.json").exists() and res["run_seconds"]["total"] > 0


@pytest.mark.slow  # needs ffmpeg: the fast CI job has none, the full job installs it
def test_still_stretch_is_flagged(tmp_path, folder):
    out, plan, tl = folder
    # a video that never moves at all
    rawv = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", f"color=c=gray:s={W}x{H}:r={FPS}:d={tl['total']:.1f}",
                           "-pix_fmt", "yuv420p", "-y", str(out / "still.mp4")], capture_output=True)
    assert rawv.returncode == 0
    items = analysis.picture_items(out / "still.mp4", tl, "short")
    sc = next(i for i in items if i["id"] == "screen_change")
    assert sc["result"] == "WARN" and sc["evidence"][0]["t"] == 0.0


@pytest.mark.slow  # needs ffmpeg: the fast CI job has none, the full job installs it
def test_missing_files_are_na_with_reason(folder):
    out, plan, tl = folder
    (out / "mix.wav").unlink()
    items = analysis.audio_items(out / "video.mp4", out, tl)
    na = [i for i in items if i["result"] == "NA"]
    assert {i["id"] for i in na} >= {"voice_over_bed", "clipping"} and all(i["reason"] for i in na)


def test_validate_rejects_missing_evidence():
    bad = {"mode": "shadow", "proposals": [], "items": [{"id": "x", "source": "file", "result": "PASS", "evidence": [{"t": 1.0}]},
                                                       {"id": "y", "source": "plan", "result": "NA"}]}
    assert len(analysis.validate(bad)) == 2
    assert analysis.validate({**bad, "mode": "enforce", "items": []})


def test_analysis_never_touches_the_verdict():
    import inspect
    from pta.agents import reviewer
    src = inspect.getsource(reviewer.review)
    assert "analysis.write" in src and src.index("analysis.write") > src.index("verdict =")


def _fake(root, vid, fmt, results, sha="a", at="2026-01-01T00:00:00+00:00", ver="a3"):
    d = root / vid / "produce" / "v1"
    d.mkdir(parents=True)
    items = []
    for i, (res, m) in enumerate(results):
        it = {"id": f"x{i}", "source": "file", "result": res, "method": ""}
        if res == "NA":
            it["reason"] = "no recognizer"
        else:
            it.update({"measured": m, "unit": "u", "evidence": [{"t": 0, "t_end": 1}]})
        items.append(it)
    (d / "analysis.json").write_text(json.dumps({"video_id": vid, "format": fmt, "video_sha256": sha, "analyzed_at": at,
                                                 "analyzer_version": ver, "items": items}))


def test_aggregate_counts_dedups_and_skips_bad_files(tmp_path):
    _fake(tmp_path, "a", "short", [("PASS", 1.0), ("NA", None)])
    _fake(tmp_path, "b", "short", [("WARN", 3.0), ("NA", None)])
    _fake(tmp_path, "c", "long", [("PASS", 9.0), ("PASS", 9.0)])
    _fake(tmp_path, "a2", "short", [("FAIL", 7.0), ("NA", None)], sha="a")      # not same video_id: counted separately
    bad = tmp_path / "z" / "produce" / "v1"
    bad.mkdir(parents=True)
    (bad / "analysis.json").write_text("{not json")
    r = analysis.aggregate(tmp_path)
    assert r["videos"] == 4 and len(r["files_skipped"]) == 1
    row = {(x["format"], x["id"]): x for x in r["rows"]}
    s0 = row[("short", "x0")]
    assert s0["n"] == 3 and s0["results"] == {"PASS": 1, "WARN": 1, "FAIL": 1}
    assert s0["measured"] == {"n": 3, "min": 1.0, "median": 3.0, "max": 7.0}
    s1 = row[("short", "x1")]
    assert s1["na_share"] == 1.0 and s1["measured"] is None and s1["scored"] == 0
    assert s1["na_reasons"] == {"no recognizer": 3}
    assert analysis.aggregate(tmp_path, fmt="long")["videos"] == 1


def test_aggregate_same_render_analysed_twice_counts_once(tmp_path):
    root = tmp_path
    _fake(root, "a", "short", [("FAIL", 9.0)], at="2026-01-01T00:00:00+00:00")
    d2 = root / "a" / "produce" / "v2"
    d2.mkdir()
    (d2 / "analysis.json").write_text(json.dumps({"video_id": "a", "format": "short", "video_sha256": "a",
        "analyzed_at": "2026-01-02T00:00:00+00:00", "analyzer_version": "a3",
        "items": [{"id": "x0", "source": "file", "result": "PASS", "method": "", "measured": 1.0, "unit": "u", "evidence": [{"t": 0, "t_end": 1}]}]}))
    r = analysis.aggregate(root)
    assert r["videos"] == 1 and r["rows"][0]["results"] == {"PASS": 1}


def test_aggregate_empty_root(tmp_path):
    assert analysis.aggregate(tmp_path)["rows"] == []
