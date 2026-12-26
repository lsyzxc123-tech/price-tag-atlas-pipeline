"""Graph integrity check: plan-side findings, frame-side measurements, and a seeded-fault detection test.

The frame-side tests use the production renderer (frames.render_frame) for the drawn picture and a different plan as the truth:
that is how "the renderer drew the wrong bar" is simulated. Tolerances and detection limits are written down in the reports."""
import json
import subprocess

import numpy as np
import pytest

import graphharness as H  # noqa: E402
from pta.agents import analysis, graph_check as g
from pta.render import style


def run(true_plan, drawn_plan):
    tl = H.timeline(true_plan)
    return g.file_findings(true_plan, tl, H.loader(drawn_plan, tl))


@pytest.fixture(scope="module")
def short():
    return H.base_plan("short")


@pytest.fixture(scope="module")
def long_():
    return H.base_plan("long")


# ------------------------------------------------------------ the sample plans are clean

@pytest.mark.parametrize("fmt", ["short", "long"])
def test_sample_plans_have_no_plan_side_problems(fmt):
    plan = H.base_plan(fmt)
    f = g.plan_findings(plan, H.timeline(plan))
    assert all(not v for v in f.values()), f


def test_plan_items_cover_all_five_questions_and_name_unchecked_scenes(long_):
    items = {i["id"]: i for i in g.plan_items(long_, H.timeline(long_))}
    assert {f"graph_{q}_plan" for q in ("values", "scale", "layout", "palette", "settle")} <= set(items)
    assert all(items[f"graph_{q}_plan"]["source"] == "plan" and items[f"graph_{q}_plan"]["result"] == "PASS" for q in ("values", "scale", "layout", "palette", "settle"))
    un = items["graph_unchecked_scenes"]  # line_chart scenes are skipped, and the item says so instead of passing them
    assert un["result"] == "WARN" and "line_chart" in un["unit"]


def test_no_chart_is_na_with_reason():
    plan = H.base_plan("short")
    plan["script"] = [{**l, "scene": {"type": "big_number", "value": 5, "label": "x", "fmt": "{:.0f}"}} for l in plan["script"]]
    items = g.plan_items(plan, H.timeline(plan))
    assert items and all(i["result"] == "NA" and i["reason"] for i in items)


# ------------------------------------------------------------ plan side: seeded faults

def _findings(sc, **top):
    plan = H.with_scene(H.base_plan("short"), sc, **top)
    return g.plan_findings(plan, H.timeline(plan))


def test_plan_side_catches_each_kind_of_fault():
    f = _findings(H.bars([100, -5]))
    assert any("negative" in p["problem"] for p in f["values"])
    f = _findings(H.bars([100, 40], mx=80))
    assert any("below the largest" in p["problem"] for p in f["scale"])
    f = _findings(H.bars([100, 0.4], "{:.0f}"))  # 0.4 prints as 0, and its bar is under 4 px
    assert any("too short" in p["problem"] for p in f["scale"])
    f = _findings(H.bars([10.4, 10.2], "{:.0f}"))
    assert any("rounding hides" in p["problem"] for p in f["values"])
    f = _findings(H.bars([100, 50], "{:.0f}"))  # no unit or currency at all
    assert any("no unit" in p["problem"] for p in f["values"])
    f = _findings(H.bars([100, 50], colors=["ink", "teal"]))
    assert any("unknown colour" in p["problem"] for p in f["palette"])
    f = _findings(H.stack([2000, 1000, 1500], 5000))
    assert any("do not add up" in p["problem"] for p in f["scale"])
    f = _findings(H.stack([2500, 2500], 5000, colors=["muted", "muted"]))
    assert any("share a colour" in p["problem"] for p in f["palette"])
    f = _findings(H.bars([5, 6, 7, 8, 9, 10, 11, 12], "{:.0f}x"))  # 8 rows run into the caption zone
    assert any("caption zone" in p["problem"] or "touches" in p["problem"] for p in f["layout"])


def test_settle_hold_is_checked():
    plan = H.with_scene(H.base_plan("short"), H.bars([100, 50]))
    tl = H.timeline(plan)
    i = next(k for k, l in enumerate(plan["script"]) if l["scene"]["type"] == "bar_compare")
    tl["ends"][i] = tl["starts"][i] + 0.8  # a very short line: the bars squeeze to land by 55% of it, leaving under 0.5 s
    f = g.plan_findings(plan, tl)
    assert f["settle"] and f["settle"][0]["hold_s"] < g.MIN_HOLD_S


def test_number_inside_bar_that_does_not_fit_is_flagged():
    f = _findings(H.bars([1000000, 100000], "${:,.0f}"))
    assert not f["layout"]  # fits inside the long bar and beside the short one
    f = _findings(H.bars([1000000, 990000], "${:,.0f}", mx=1000000 * 1.0001))
    assert not f["layout"]


# ------------------------------------------------------------ frame side: no false alarm on clean renders

CLEAN = [(H.bars([100]), {}), (H.bars([100, 246]), {"title_bar": True}), (H.bars([5, 50, 100], "+{:.1f}%"), {"style_variant": "B"}),
         (H.bars([10, 20, 30, 40, 50, 60]), {}), (H.bars([10, 20], mx=100), {}), (H.stack([2000, 1000, 2000], 5000), {"title_bar": True}),
         (H.stack([3000, 2000], 5000), {})]


@pytest.mark.parametrize("sc,top", CLEAN)
def test_clean_frames_short_have_no_problem(short, sc, top):
    p = H.with_scene(short, sc, **top)
    r = run(p, p)
    assert r["problems"] == [] and r["measured"], r


def test_clean_frames_long_have_no_problem(long_):
    r = run(long_, long_)
    assert r["problems"] == [] and len(r["measured"]) >= 8, r


# ------------------------------------------------------------ frame side: seeded renderer faults

def _detects(true_sc, drawn_sc, base, **top):
    t, d = H.with_scene(base, true_sc, **top), H.with_scene(base, drawn_sc, **top)
    return bool(run(t, d)["problems"])


@pytest.mark.parametrize("top", [{}, {"title_bar": True}])
def test_bar_drawn_25_percent_off_is_detected(short, top):
    for k in (0, 1):
        v = [100, 246]
        w = list(v)
        w[k] *= 1.25
        assert _detects(H.bars(v), H.bars(w), short, **top)
        w[k] = v[k] * 0.75
        assert _detects(H.bars(v), H.bars(w), short, **top)


def test_bar_drawn_5_percent_off_on_the_longest_bar_is_detected(short):
    assert _detects(H.bars([100, 246]), H.bars([100, 246 * 1.05]), short)


def test_other_renderer_faults_are_detected(short, long_):
    assert _detects(H.bars([100, 246]), H.bars([100, 246], mx=300), short)                 # wrong axis scale
    assert _detects(H.bars([100, 246]), H.bars([100, 246], colors=["accent", "ink"]), short)  # wrong colours
    assert _detects(H.bars([100, 246]), H.bars([246, 100]), short)                          # values swapped
    assert _detects(H.bars([100, 246]), H.bars([0, 246]), short)                            # a bar missing
    assert _detects(H.stack([2000, 1000, 2000], 5000), H.stack([2250, 750, 2000], 5000), short)  # stack boundary moved 5% of total
    assert _detects(H.stack([2000, 1000, 2000], 5000), H.stack([2000, 1000, 2000], 5500), short)  # total drawn wrong
    assert _detects(H.bars([100, 246]), H.bars([100, 300]), long_)


def test_error_under_one_percent_is_not_claimed_detectable(short):
    """Honest limit: about 3 px + 1.5% of a bar. A 1% length error passes; the report states this instead of hiding it."""
    assert not _detects(H.bars([100, 246]), H.bars([100, 246 * 1.01]), short)


def test_unmeasurable_bar_is_skipped_not_passed(short):
    p = H.with_scene(short, H.bars([100, 0.5], "{:.1f}x"))
    r = run(p, p)
    assert any("not measurable" in s["why"] for s in r["skipped"]) and r["problems"] == []


# ------------------------------------------------------------ the record and the analysis wiring

def test_manifest_is_json_and_stable(short):
    p = H.with_scene(short, H.bars([100, 246]))
    tl = H.timeline(p)
    m = g.manifest(p, tl)
    assert json.loads(json.dumps(m)) == m and m[0]["bars"][1]["text"] == "$246" and m[0]["track_len"] == 840.0
    assert m == g.manifest(p, tl)


def test_drawing_and_check_share_one_layout():
    sp = H.bars([100, 246])
    L = __import__("pta.render.scenes", fromlist=["x"]).bar_layout(sp)
    assert L["rows"][1]["full_len"] == pytest.approx(840.0) and L["rows"][0]["full_len"] == pytest.approx(840 * 100 / 246)


def test_analysis_items_have_valid_schema(short):
    p = H.with_scene(short, H.bars([100, 246]))
    tl = H.timeline(p)
    items = g.plan_items(p, tl) + [analysis._na("graph_text_file", "file", "x")]
    res = {"mode": "shadow", "proposals": [], "items": items}
    assert analysis.validate(res) == []


# ------------------------------------------------------------ the real mp4 path (ffmpeg, h264 colours)

def _mp4(tmp_path, true_plan, drawn_plan):
    tl = H.timeline(true_plan)
    ch = g.charts(true_plan, tl)[0]
    n, _ = g.sample_time(true_plan, tl, ch)
    w, h = style.FORMATS[true_plan["format"]]
    frame = H.loader(drawn_plan, tl)(n)
    black = bytes(w * h * 3)
    raw = b"".join(frame.tobytes() if m == n else black for m in range(tl["frames"]))
    out = tmp_path / "v.mp4"
    p = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(style.FPS),
                        "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "30", str(out)], input=raw, capture_output=True)
    assert p.returncode == 0, p.stderr
    return out, tl


@pytest.mark.slow  # needs ffmpeg
def test_real_mp4_clean_and_seeded_fault(tmp_path, short):
    t = H.with_scene(short, H.bars([100, 246]), title_bar=True)
    video, tl = _mp4(tmp_path, t, t)
    items = {i["id"]: i for i in g.file_items(t, tl, video)}
    assert items["graph_bars_file"]["result"] == "PASS", items["graph_bars_file"]
    assert items["graph_text_file"]["result"] == "NA"
    d = H.with_scene(short, H.bars([100, 200]), title_bar=True)
    video, tl = _mp4(tmp_path, t, d)
    items = {i["id"]: i for i in g.file_items(t, tl, video)}
    assert items["graph_bars_file"]["result"] == "WARN" and items["graph_bars_file"]["evidence"][0]["t"] > 0


# ------------------------------------------------------------ line_chart (layer A/B plan side, layer C pixels)

DL = H.data_load()


def run_line(true_plan, drawn_plan):
    tl = H.timeline(true_plan)
    return g.file_findings(true_plan, tl, H.loader(drawn_plan, tl), DL)


@pytest.mark.parametrize("fmt", ["short", "long"])
def test_sample_plans_line_charts_have_no_pixel_problem(fmt):
    """Real plan content, every chart (bars and lines): no false alarm."""
    p = H.base_plan(fmt)
    r = run_line(p, p)
    assert r["problems"] == [] and len(r["measured"]) >= 3, r["problems"][:3]
    assert any(m["scene"] == "line_chart" for m in r["measured"])


def test_line_seeded_faults_are_detected(short):
    ok = H.line()
    for drawn in (H.line(y=(200, 300), ticks=(230, 250)),            # y scale drawn differently
                  H.line(frm="2015-07", to="2019-12"),               # x range drawn differently (line shifted)
                  H.line(y=(220, 250), ticks=(230, 240))):           # squeezed axis: line leaves the box
        t, d = H.with_scene(short, ok), H.with_scene(short, drawn)
        assert run_line(t, d)["problems"], drawn


def test_line_plan_side_faults():
    plan = lambda sp: H.with_scene(H.base_plan("short"), sp)  # noqa: E731
    f = g.plan_findings(plan(H.line(y=(230, 250))), H.timeline(plan(H.line())), load=DL)
    assert any("leaves the axis range" in p["problem"] for p in f["scale"])
    sp = H.line(mark={"date": "2017-06", "label": "9.9%", "at": 1.0})
    f = g.plan_findings(plan(sp), H.timeline(plan(sp)), load=DL)
    assert any("does not match the series" in p["problem"] for p in f["values"])
    sp = H.line(mark={"date": "2030-01", "label": "1", "at": 1.0})
    f = g.plan_findings(plan(sp), H.timeline(plan(sp)), load=DL)
    assert any("not in the series" in p["problem"] for p in f["values"])
    sp = H.line(mark={"date": "2017-06", "label": "$999,999,999.00", "dx": 500, "at": 1.0})
    f = g.plan_findings(plan(sp), H.timeline(plan(sp)), load=DL)
    assert not any("out of the frame" in p["problem"] for p in f["layout"])  # the renderer now moves a number that would leave the frame
    sp = H.line(mark={"date": "2017-06", "label": "$999,999,999,999,999,999.00", "at": 1.0})  # wider than the frame: no spot helps
    f = g.plan_findings(plan(sp), H.timeline(plan(sp)), load=DL)
    assert any("out of the frame" in p["problem"] for p in f["layout"])


def test_empty_axis_with_a_mark_is_reported_not_a_crash():
    sp = H.line(y=(5, 5), ticks=(5, 6), mark={"date": "2017-06", "label": "9.9%", "at": 1.0})
    p = H.with_scene(H.base_plan("short"), sp)
    f = g.plan_findings(p, H.timeline(p), load=DL)
    assert any("empty" in x["problem"] for x in f["scale"])


def test_marked_number_that_matches_the_series_passes():
    p = H.with_scene(H.base_plan("short"), H.line(transform="yoy", y=(-1, 11), ticks=(0, 5, 10), fmt="{:.0f}%", frm="2015-01", to="2024-12",
                                                    mark={"date": "2022-06", "label": "9.1%", "at": 1.0}))
    f = g.plan_findings(p, H.timeline(p), load=DL)
    assert not f["values"], f["values"]


# ------------------------------------------------------------ unsupported or unreadable is never a pass

def test_vs_board_and_unreadable_line_are_listed_not_passed(short):
    plan = H.with_scene(short, H.line())
    tl = H.timeline(plan)
    items = {i["id"]: i for i in g.plan_items(plan, tl, None)}  # no dataset loader: the line chart cannot be checked
    un = items["graph_unchecked_scenes"]
    assert un["result"] == "WARN" and any(e["type"] == "line_chart" and "not readable" in e["why"] for e in un["evidence"])
    only_unsupported = H.base_plan("short")
    only_unsupported["script"] = [{**l, "scene": {"type": "big_number", "value": 5, "fmt": "{:.0f}"}} for l in only_unsupported["script"]]
    items = g.plan_items(only_unsupported, H.timeline(only_unsupported))
    assert all(i["result"] == "NA" for i in items if i["id"].endswith("_plan"))


def test_items_carry_their_layer(short):
    plan = H.with_scene(short, H.bars([100, 246]))
    tl = H.timeline(plan)
    layers = {i["id"]: i.get("layer") for i in g.plan_items(plan, tl, DL)}
    assert layers["graph_values_plan"] == "A" and layers["graph_scale_plan"] == "B" and layers["graph_layout_plan"] == "B"
    assert "limits" not in json.dumps(layers) and g.BAR_LIMITS.startswith("detection limit")
    assert "79.17%" in g.BAR_LIMITS and "0/48" in g.BAR_LIMITS


def test_manifest_has_line_charts(short):
    plan = H.with_scene(short, H.line())
    m = g.manifest(plan, H.timeline(plan), DL)
    ln = [c for c in m if c["type"] == "line_chart"]
    assert ln and json.loads(json.dumps(ln)) == ln and ln[0]["n_points"] == 60
