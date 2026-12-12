"""Video analysis, stage P1: code measurements written next to review.json as analysis.json. SHADOW ONLY.

What it is: a record. Nothing here changes a verdict, a threshold, a plan rule or an experiment arm, and no code path
turns a finding into a policy change (`proposals` stays empty; a person or the weekly audit reads the numbers).
What it is not: a second reviewer. The checks in `reviewer.py` keep every FAIL rule they have.

Every item carries
  source   "plan"  judged from plan.json / timeline.json / subs.srt alone (what the renderer was told to do)
           "file"  measured by decoding the real mp4 / wav (what the renderer did)
           The same subject measured both ways is two items; when they disagree an extra item `*_plan_vs_file`
           records the gap as a render-defect candidate.
  result   PASS | WARN | NA   (FAIL is reserved for items an owner has switched to enforce; none are in P1)
  evidence at least one {t, t_end, ...} with seconds, or a reason when the result is NA
  threshold_basis  where the number comes from. "design" values are hypotheses and can never be enforced.

Cost: no API call, no new dependency (FFmpeg, numpy, Pillow, soundfile are already used by the renderer).
"""
from __future__ import annotations

import datetime as dt
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from ..core.hashing import sha256_file

ANALYZER_VERSION = "a3"

# Thresholds. All "design": research hypotheses (VISUAL_ENGAGEMENT_STUDY 7 / VIDEO_ANALYSIS_DESIGN), not enforceable.
MIN_SCENE_TYPES = {"short": 5, "long": 6}
MAX_RUN = {"short": 3, "long": 4}          # a run of this many same-type lines or more is flagged
FIRST_CUT_S = {"short": 3.0, "long": 8.0}
MAX_CPS = 20.0                              # caption characters per second
SCENE_CUT_SCORE = 0.07                      # calibrated on a preset-11 render (s001): cuts between paper-look scenes score 0.08-0.23, not > 0.3
CUT_TOLERANCE_S = 0.35                      # a planned scene change must have a decoded cut this close
REPEAT_HAMMING = 4                          # dHash distance (of 64) that counts as the same picture
REPEAT_MIN_GAP_S = 10.0
STILL_DIFF = 0.004                          # mean abs pixel change per sample below which a window is "still"
SHORT_TERM_SWING_DB = 8.0
VOICE_OVER_BED_MIN_DB = 6.0                 # speech should sit at least this far above music+sfx
DESIGN = "design (hypothesis, no official figure; cannot be enforced)"

NUM_TOKEN = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?")


def _item(id_: str, source: str, result: str, *, measured=None, unit=None, threshold=None, basis=None, method="",
          evidence=None, reason=None) -> dict:
    it = {"id": id_, "source": source, "result": result, "method": method}
    if result == "NA":
        it["reason"] = reason or "not measurable"
        return it
    if not evidence:
        raise ValueError(f"{id_}: a measured item needs evidence with seconds")
    it.update({"measured": measured, "unit": unit})
    if threshold is not None:
        it.update({"threshold": threshold, "threshold_basis": basis or DESIGN})
    it["evidence"] = evidence
    return it


def _na(id_: str, source: str, reason: str, method: str = "") -> dict:
    return _item(id_, source, "NA", reason=reason, method=method)


# ---------------------------------------------------------------- plan source

def _scene_types(plan: dict) -> list[str]:
    return [line["scene"]["type"] for line in plan["script"]]


def scene_variety(plan: dict, tl: dict, kind: str) -> dict:
    types = _scene_types(plan)
    distinct = sorted(set(types))
    need = MIN_SCENE_TYPES[kind]
    ev = [{"t": round(tl["starts"][i], 2), "t_end": round(tl["ends"][i], 2), "line": i, "scene": ty} for i, ty in enumerate(types)]
    return _item("scene_variety", "plan", "PASS" if len(distinct) >= need else "WARN", measured=len(distinct), unit="scene types",
                 threshold=need, method="distinct scene.type over script lines (rehook counts)", evidence=ev)


def scene_run(plan: dict, tl: dict, kind: str) -> dict:
    """Longest run of lines with the same scene type. A line that only moves a callout over an existing chart
    (`draw_from` set) does not lengthen a run (VISUAL_ENGAGEMENT 7)."""
    limit = MAX_RUN[kind]
    runs, cur = [], None
    for i, line in enumerate(plan["script"]):
        ty, exempt = line["scene"]["type"], "draw_from" in line["scene"]
        if cur and cur["type"] == ty:
            cur["end"] = i
            if not exempt:
                cur["len"] += 1
        else:
            cur = {"type": ty, "start": i, "end": i, "len": 1}
            runs.append(cur)
    longest = max(runs, key=lambda r: r["len"])
    flagged = [r for r in runs if r["len"] >= limit]
    ev = [{"t": round(tl["starts"][r["start"]], 2), "t_end": round(tl["ends"][r["end"]], 2), "line": r["start"], "scene": r["type"],
           "run_lines": r["len"]} for r in (flagged or [longest])]
    return _item("scene_run", "plan", "WARN" if flagged else "PASS", measured=longest["len"], unit="lines in a row",
                 threshold=limit, method="longest run of equal scene.type; draw_from-only lines do not extend a run", evidence=ev)


def _first_change_line(plan: dict) -> int | None:
    types = _scene_types(plan)
    return next((i for i in range(1, len(types)) if types[i] != types[0]), None)


def first_cut_plan(plan: dict, tl: dict, kind: str) -> dict:
    i = _first_change_line(plan)
    lim = FIRST_CUT_S[kind]
    if i is None:
        return _item("first_cut", "plan", "WARN", measured=None, unit="s", threshold=lim, method="start of first line whose scene type differs from line 0",
                     evidence=[{"t": 0.0, "t_end": round(tl["total"], 2), "scene": _scene_types(plan)[0], "note": "scene type never changes"}])
    t = tl["starts"][i]
    return _item("first_cut", "plan", "PASS" if t <= lim else "WARN", measured=round(t, 2), unit="s", threshold=lim,
                 method="start of first line whose scene type differs from line 0",
                 evidence=[{"t": 0.0, "t_end": round(t, 2), "line": i, "from": _scene_types(plan)[0], "to": _scene_types(plan)[i]}])


def _srt_cues(text: str) -> list[tuple[float, float, str]]:
    from .reviewer import parse_srt
    return parse_srt(text)


def caption_cps(cues: list[tuple[float, float, str]]) -> dict:
    if not cues:
        return _na("caption_cps", "plan", "no caption cues", "subs.srt")
    rows = [(len(c.replace("\n", " ")) / max(e - s, 1e-3), s, e, c) for s, e, c in cues]
    worst = sorted(rows, reverse=True)[:3]
    over = [r for r in rows if r[0] > MAX_CPS]
    ev = [{"t": round(s, 2), "t_end": round(e, 2), "cps": round(v, 1), "text": c.replace("\n", " ")} for v, s, e, c in (sorted(over, reverse=True)[:5] or worst[:1])]
    return _item("caption_cps", "plan", "WARN" if over else "PASS", measured=round(worst[0][0], 1), unit="chars/s (max cue)",
                 threshold=MAX_CPS, method="characters per second of every subs.srt cue (words are shown one chunk at a time)", evidence=ev)


def pace(plan: dict, tl: dict) -> list[dict]:
    """Words per minute of narration and numbers per minute (a proxy for how much the viewer must take in)."""
    rows = []
    for i, line in enumerate(plan["script"]):
        w = len(line["say"].split())
        rows.append({"t": round(tl["starts"][i], 2), "t_end": round(tl["starts"][i] + tl["durs"][i], 2), "line": i,
                     "wpm": round(w * 60 / max(tl["durs"][i], 1e-3)), "numbers": len(NUM_TOKEN.findall(line["say"] + " " + line.get("cap", "")))})
    fastest = max(rows, key=lambda r: r["wpm"])
    total_min = tl["total"] / 60
    nums = sum(r["numbers"] for r in rows)
    wpm_all = round(sum(len(l["say"].split()) for l in plan["script"]) / total_min)
    return [
        _item("narration_wpm", "plan", "PASS", measured=wpm_all, unit="words/min (whole video)",
              method="say words / video minutes; evidence is the fastest line", evidence=[fastest]),
        _item("numbers_per_minute", "plan", "PASS", measured=round(nums / total_min, 1), unit="numbers/min",
              method="numeric tokens in say + cap per video minute; evidence is the densest line",
              evidence=[max(rows, key=lambda r: r["numbers"])]),
    ]


# ---------------------------------------------------------------- file source

def _ffmpeg(args: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(["ffmpeg", "-hide_banner", "-nostats", *args], capture_output=True, **kw)


def decoded_cuts(video: Path) -> list[float]:
    """Times where the decoded picture jumps (ffmpeg scene score)."""
    p = _ffmpeg(["-i", str(video), "-an", "-vf", f"select='gt(scene,{SCENE_CUT_SCORE})',showinfo", "-f", "null", "-"], text=True)
    ts = [float(x) for x in re.findall(r"pts_time:([\d.]+)", p.stderr)]
    return [t for k, t in enumerate(ts) if k == 0 or t - ts[k - 1] > 0.15]   # one cut = the first of a burst of frames


def sample_frames(video: Path, fps: float, width: int = 72, height: int = 128) -> np.ndarray:
    """Tiny gray frames, shape (n, h, w) float 0..1, taken at `fps` samples per second."""
    p = _ffmpeg(["-i", str(video), "-an", "-vf", f"fps={fps},scale={width}:{height}:flags=area,format=gray", "-f", "rawvideo", "-"])
    raw = np.frombuffer(p.stdout, dtype=np.uint8)
    n = len(raw) // (width * height)
    return raw[: n * width * height].reshape(n, height, width).astype(np.float32) / 255.0


def _dhash(fr: np.ndarray) -> int:
    from PIL import Image
    im = Image.fromarray((fr * 255).astype(np.uint8)).resize((9, 8), Image.BOX)
    a = np.asarray(im, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def cut_items(video: Path, plan: dict, tl: dict, kind: str) -> list[dict]:
    cuts = decoded_cuts(video)
    lim = FIRST_CUT_S[kind]
    i = _first_change_line(plan)
    first = next((c for c in cuts if c > 0.2), None)
    out = []
    ev = [{"t": 0.0, "t_end": round(first if first is not None else tl["total"], 2), "cut_times": [round(c, 2) for c in cuts[:6]]}]
    out.append(_item("first_cut", "file", "PASS" if first is not None and first <= lim else "WARN",
                     measured=None if first is None else round(first, 2), unit="s", threshold=lim,
                     method=f"first ffmpeg scene score > {SCENE_CUT_SCORE} after 0.2 s", evidence=ev))
    # every planned scene-type change should show up as a decoded jump near its start
    types = _scene_types(plan)
    changes = [k for k in range(1, len(types)) if types[k] != types[k - 1]]
    missing = [{"t": round(tl["starts"][k], 2), "t_end": round(tl["ends"][k], 2), "line": k, "from": types[k - 1], "to": types[k]}
               for k in changes if not any(abs(c - tl["starts"][k]) <= CUT_TOLERANCE_S for c in cuts)]
    ev = missing[:6] or [{"t": 0.0, "t_end": round(tl["total"], 2), "note": f"all {len(changes)} planned type changes have a decoded jump within {CUT_TOLERANCE_S}s"}]
    out.append(_item("cut_alignment", "file", "WARN" if missing else "PASS", measured=len(missing), unit=f"of {len(changes)} planned changes without a decoded cut",
                     threshold=0, basis="design (a jump score can miss a soft transition: read as a candidate, not a defect)",
                     method="planned scene-type change times from timeline vs ffmpeg scene cuts", evidence=ev))
    plan_t = tl["starts"][i] if i is not None else None
    if plan_t is not None and first is not None and abs(plan_t - first) > 0.5:
        out.append(_item("first_cut_plan_vs_file", "file", "WARN", measured=round(first - plan_t, 2), unit="s (file minus plan)",
                         method="first_cut measured both ways", evidence=[{"t": round(min(plan_t, first), 2), "t_end": round(max(plan_t, first), 2),
                                                                           "plan_s": round(plan_t, 2), "file_s": round(first, 2), "note": "render-defect candidate"}]))
    return out


def picture_items(video: Path, tl: dict, kind: str) -> list[dict]:
    fps = 2.0 if kind == "short" else 1.0
    fr = sample_frames(video, fps)
    if len(fr) < 4:
        return [_na("screen_change", "file", "fewer than 4 frames decoded"), _na("picture_repeat", "file", "fewer than 4 frames decoded")]
    diff = np.abs(np.diff(fr, axis=0)).mean(axis=(1, 2))   # change between samples i and i+1
    # first three seconds
    k3 = max(1, int(3 * fps))
    first3 = diff[:k3]
    out = [_item("opening_change", "file", "PASS" if first3.max() > STILL_DIFF * 5 else "WARN", measured=round(float(first3.mean()), 4), unit="mean abs pixel change per sample (0..1)",
                 threshold=None, method=f"gray {fr.shape[2]}x{fr.shape[1]} samples at {fps:g}/s over 0-3 s; PASS if any step moves > {STILL_DIFF * 5:.3f}",
                 evidence=[{"t": 0.0, "t_end": 3.0, "peak": round(float(first3.max()), 4), "peak_at": round((int(first3.argmax()) + 1) / fps, 2)}])]
    # 5 s windows
    win = int(5 * fps)
    rows = []
    for a in range(0, len(diff), win):
        seg = diff[a:a + win]
        rows.append({"t": round(a / fps, 1), "t_end": round(min((a + win) / fps, tl["total"]), 1), "change": round(float(seg.mean()), 4)})
    still = [r for r in rows if r["change"] < STILL_DIFF]
    out.append(_item("screen_change", "file", "WARN" if still else "PASS", measured=round(min(r["change"] for r in rows), 4), unit="lowest 5 s window mean change",
                     threshold=STILL_DIFF, method="mean abs pixel change between consecutive samples per 5 s window (counters and camera drift count as change)",
                     evidence=(still or [min(rows, key=lambda r: r["change"])])[:6]))
    # near-identical pictures far apart
    hashes = [_dhash(f) for f in fr]
    reps = []
    gap = int(REPEAT_MIN_GAP_S * fps)
    for a in range(len(hashes)):
        for b in range(a + gap, len(hashes)):
            if bin(hashes[a] ^ hashes[b]).count("1") <= REPEAT_HAMMING:
                reps.append({"t": round(a / fps, 1), "t_end": round(b / fps, 1), "distance": bin(hashes[a] ^ hashes[b]).count("1")})
                break
    # collapse consecutive pairs of the same repeat
    kept, last = [], -99
    for r in reps:
        if r["t"] - last >= 3:
            kept.append(r)
        last = r["t"]
    out.append(_item("picture_repeat", "file", "WARN" if kept else "PASS", measured=len(kept), unit="repeated pictures",
                     threshold=0, method=f"9x8 difference hash, Hamming <= {REPEAT_HAMMING}, pairs >= {REPEAT_MIN_GAP_S:g}s apart (t = first, t_end = repeat)",
                     evidence=kept[:6] or [{"t": 0.0, "t_end": round(tl["total"], 2), "note": "no near-identical pictures"}]))
    return out


def audio_items(video: Path, out: Path, tl: dict) -> list[dict]:
    items = []
    p = _ffmpeg(["-i", str(video), "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"], text=True)
    shorts = [(float(t), float(s)) for t, s in re.findall(r"t:\s*([\d.]+)\s+TARGET:\S+ LUFS\s+M:\s*\S+\s+S:\s*(-?[\d.]+)", p.stderr)]
    shorts = [(t, s) for t, s in shorts if s > -60 and t >= 3.0]   # ignore the 3 s the short-term window needs to fill
    if len(shorts) > 10:
        vals = np.array([s for _, s in shorts])
        lo, hi = float(np.percentile(vals, 5)), float(np.percentile(vals, 95))
        swing = hi - lo
        t_lo, t_hi = shorts[int(vals.argmin())][0], shorts[int(vals.argmax())][0]
        items.append(_item("short_term_loudness_swing", "file", "WARN" if swing > SHORT_TERM_SWING_DB else "PASS", measured=round(swing, 1), unit="dB (p95 - p5 of 3 s loudness)",
                           threshold=SHORT_TERM_SWING_DB, method="ffmpeg ebur128 short-term loudness, first 3 s skipped",
                           evidence=[{"t": round(min(t_lo, t_hi), 1), "t_end": round(max(t_lo, t_hi), 1), "quietest_s": round(t_lo, 1), "quietest_lufs": round(float(vals.min()), 1),
                                      "loudest_s": round(t_hi, 1), "loudest_lufs": round(float(vals.max()), 1)}]))
    else:
        items.append(_na("short_term_loudness_swing", "file", "ebur128 gave too few short-term values"))
    mix_p, voice_p = out / "mix.wav", out / "voice.wav"
    if not (mix_p.exists() and voice_p.exists()):
        return items + [_na("voice_over_bed", "file", "mix.wav or voice.wav is missing from this render folder"),
                        _na("clipping", "file", "mix.wav is missing from this render folder")]
    import soundfile as sf
    mix, sr = sf.read(mix_p, dtype="float64")
    voice, sr2 = sf.read(voice_p, dtype="float64")
    n = min(len(mix), len(voice))
    mix, voice = mix[:n], voice[:n]
    clipped = np.flatnonzero(np.abs(mix) >= 0.999)
    ev = [{"t": round(float(clipped[0] / sr), 2), "t_end": round(float(clipped[-1] / sr), 2), "samples": int(len(clipped))}] if len(clipped) else \
        [{"t": 0.0, "t_end": round(n / sr, 2), "peak": round(float(np.abs(mix).max()), 3)}]
    items.append(_item("clipping", "file", "WARN" if len(clipped) else "PASS", measured=int(len(clipped)), unit="samples at full scale (mix.wav, before loudness pass)",
                       threshold=0, method="count of |sample| >= 0.999", evidence=ev))
    # speech level vs everything else, per line (bed = mix - voice; approximate because the mixer scales and limits)
    bed = mix - voice
    rows = []
    for i, (s, d) in enumerate(zip(tl["starts"], tl["durs"])):
        a, b = int(s * sr), min(int((s + d) * sr), n)
        if b - a < sr // 4:
            continue
        v = float(np.sqrt(np.mean(voice[a:b] ** 2)))
        r = float(np.sqrt(np.mean(bed[a:b] ** 2)))
        if v > 1e-4 and r > 1e-6:
            rows.append({"t": round(s, 2), "t_end": round(s + d, 2), "line": i, "voice_over_bed_db": round(20 * np.log10(v / r), 1)})
    if rows:
        worst = min(rows, key=lambda r: r["voice_over_bed_db"])
        low = [r for r in rows if r["voice_over_bed_db"] < VOICE_OVER_BED_MIN_DB]
        items.append(_item("voice_over_bed", "file", "WARN" if low else "PASS", measured=worst["voice_over_bed_db"], unit="dB (lowest line)",
                           threshold=VOICE_OVER_BED_MIN_DB, method="RMS of voice.wav vs (mix.wav - voice.wav) inside each narrated line; approximate, the mixer limits and rescales",
                           evidence=(sorted(low, key=lambda r: r["voice_over_bed_db"])[:5] or [worst])))
    else:
        items.append(_na("voice_over_bed", "file", "no narrated line long enough to measure"))
    return items


# ---------------------------------------------------------------- not measurable in P1 (said so, with the reason)

def not_measured() -> list[dict]:
    return [
        _na("first_frame_result_visible", "plan", "the renderer does not record whether the result number is on the first frame"),
    ]


SPEECH_TIMEOUT_S = 600


def _within(fn, arg, seconds: float):
    """Run fn(arg) in a daemon thread; a recognizer that hangs costs this one item (NA), never the run."""
    import threading
    box: dict = {}

    def go():
        try:
            box["v"] = fn(arg)
        except BaseException as e:  # noqa: BLE001  re-raised in the caller
            box["e"] = e
    th = threading.Thread(target=go, daemon=True)
    th.start()
    th.join(seconds)
    if th.is_alive():
        raise TimeoutError(f"speech recognizer still running after {seconds:.0f}s")
    if "e" in box:
        raise box["e"]
    return box["v"]


def graph_plan_items(out: Path, plan: dict, tl: dict) -> list[dict]:
    """Graph integrity, planned geometry (graph_check): bars / stack parts vs the plan values. Also compares the geometry the
    renderer recorded in render_manifest.json with what the plan implies today."""
    from . import graph_check
    load = _dataset_loader()
    items = graph_check.plan_items(plan, tl, load)
    items.append(caption_clear_item(plan, tl, load))
    mf = out / "render_manifest.json"
    if mf.exists():
        rec = json.loads(mf.read_text()).get("graph_geometry")
        if rec is None:
            items.append(_na("graph_manifest_recorded", "plan", "this render predates the geometry record in render_manifest.json"))
        else:
            now = json.loads(json.dumps(graph_check.manifest(plan, tl, load)))
            same = rec == now
            items.append(_item("graph_manifest_recorded", "plan", "PASS" if same else "WARN", measured=0 if same else 1, unit="charts whose recorded geometry differs from the plan",
                               threshold=0, method="render_manifest.json graph_geometry vs geometry recomputed from plan.json + timeline.json",
                               evidence=[{"t": 0.0, "t_end": round(tl["total"], 2), "recorded_charts": len(rec), "recomputed_charts": len(now)}]))
    return items


def caption_clear_item(plan: dict, tl: dict, load) -> dict:
    """Scene text on the short's caption row (reviewer.caption_clear), shadow: WARN never changes a verdict."""
    from . import reviewer
    if plan.get("format") != "short":
        return _na("caption_clear", "plan", "long-form captions sit in their own text column")
    try:
        hits = reviewer.caption_clear(plan, tl, load)
    except Exception as e:  # noqa: BLE001 - a scene that cannot be drawn here is reported, not passed
        return _na("caption_clear", "plan", f"could not redraw the frames: {type(e).__name__}")
    return _item("caption_clear", "plan", "WARN" if hits else "PASS", measured=len(hits), unit="scene texts on the caption row",
                 threshold=0, method="every line redrawn at 35/70/97% (same moments as layout_overflow), scene text boxes vs caption row",
                 evidence=hits or [{"t": 0.0, "t_end": round(tl["total"], 2)}])


def graph_file_items(plan: dict, tl: dict, video: Path) -> list[dict]:
    from . import graph_check
    return graph_check.file_items(plan, tl, video, _dataset_loader())


def _dataset_loader():
    """Dataset series by id from the cached datasets, or None-like loader that raises (the chart is then listed as not checked)."""
    from ..adapters.datasets import store
    return lambda ds: store.load(ds)[0]


def pronunciation_item(out: Path, plan: dict, transcriber=None, timeout: float = SPEECH_TIMEOUT_S) -> dict:
    """P2, shadow. Script text vs a speech-to-text reading of voice.wav. A candidate list, not a verdict (see speechcheck).
    Kept apart: critical differences (numbers, units, negation, names), recognizer talk after the voice has stopped
    (`tail_suspect`, labelled never deleted), other minor differences. The raw transcript is kept in the item."""
    import resource
    from . import speechcheck
    voice = out / "voice.wav"
    if not voice.exists():
        return _na("pronunciation_roundtrip", "file", "voice.wav is missing from this render folder")
    t0 = time.perf_counter()
    try:
        heard = _within(transcriber or speechcheck.transcribe, voice, timeout)
    except TimeoutError as e:
        return _na("pronunciation_roundtrip", "file", str(e))
    except ImportError:
        return _na("pronunciation_roundtrip", "file", "faster-whisper is not installed in this runner (optional, P2)")
    except FileNotFoundError:
        return _na("pronunciation_roundtrip", "file", "the speech model folder (models/whisper-base.en) is not on this runner; nothing is downloaded during a run")
    took = round(time.perf_counter() - t0, 1)
    end = speechcheck.speech_end_of(voice)
    r = speechcheck.compare([line["say"] for line in plan["script"]], heard, end)
    crit = [d for d in r["diffs"] if d["critical"]]
    tail = [d for d in r["diffs"] if d["kind"] == "tail_suspect" and not d["critical"]]
    amb = [d for d in r["diffs"] if d["kind"] == "ambiguous_reading"]
    minor = [d for d in r["diffs"] if not d["critical"] and d["kind"] not in ("tail_suspect", "ambiguous_reading")]
    ev = crit + amb + tail
    if not ev:
        ev = [{"t": 0.0, "t_end": round(heard[-1][2], 2) if heard else 0.0, "line": 0, "note": "no critical difference over the whole narration"}]
    it = _item("pronunciation_roundtrip", "file", "WARN" if crit else "PASS", measured=len(crit),
               unit=f"critical differences (numbers, units, negation, names); ambiguous_reading (script reads a number in pairs, recognizer wrote the same digits another way): {len(amb)}; tail_suspect (talk after the voice stopped): {len(tail)}; minor: {len(minor)}",
               threshold=0, basis="design; stand-in recognizer 2026-12-09: ~5% of clean lines show a critical difference and the rate against real listening is not yet known, so a WARN is a candidate to listen to",
               method="faster-whisper base.en int8 transcript vs script `say` words, both normalized (digits spelled out); t in voice.wav seconds", evidence=ev[:20])
    it["transcript"] = " ".join(w for w, _, _ in heard)
    it["speech_end_s"] = None if end is None else round(end, 2)
    it["recognizer_run"] = {"seconds": took, "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)}
    return it


# ---------------------------------------------------------------- comparison, assembly

def previous_diff(out: Path, items: list[dict], fmt: str, video_id: str, root: Path | None = None, limit: int = 5) -> dict | None:
    root = root or out.parents[2]
    cands = []
    for p in root.glob("*/produce/v*/analysis.json"):
        if p.parent == out:
            continue
        try:
            d = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if d.get("format") == fmt and d.get("video_id") != video_id:
            cands.append((d.get("analyzed_at", ""), d))
    prev = [d for _, d in sorted(cands, key=lambda x: x[0])[-limit:]]
    if not prev:
        return None
    cur = {(i["id"], i["source"]): i["measured"] for i in items if i.get("measured") is not None and isinstance(i["measured"], (int, float))}
    diff = {}
    for key, v in cur.items():
        vals = [pi["measured"] for d in prev for pi in d["items"] if (pi["id"], pi["source"]) == key and isinstance(pi.get("measured"), (int, float))]
        if vals:
            diff[f"{key[0]}/{key[1]}"] = {"now": v, "previous_mean": round(float(np.mean(vals)), 3), "n": len(vals)}
    return {"compared_with": [d["video_id"] for d in prev], "diff": diff, "note": "same format, last up to 5 analysed; a difference is not a cause"}


def analyze(out: Path, *, root: Path | None = None) -> dict:
    """Analyse one render folder (video.mp4, plan.json, timeline.json, subs.srt, mix.wav, voice.wav)."""
    from .. import plan as planmod
    t0 = time.perf_counter()
    plan = planmod.resolve(planmod.load_raw(out / "plan.json"))
    tl = json.loads((out / "timeline.json").read_text())
    kind = "short" if plan["format"] == "short" else "long"
    video = out / "video.mp4"
    timings: dict[str, float] = {}

    def timed(name, fn):
        t = time.perf_counter()
        try:
            r = fn()
        except Exception as e:  # noqa: BLE001  a measurement that failed is NA with the reason, never a guess
            r = [_na(name, "file", f"measurement failed: {type(e).__name__}: {str(e)[:120]}")]
        timings[name] = round(time.perf_counter() - t, 2)
        return r if isinstance(r, list) else [r]

    srt = out / "subs.srt"
    items: list[dict] = []
    items += timed("scene_variety", lambda: scene_variety(plan, tl, kind))
    items += timed("scene_run", lambda: scene_run(plan, tl, kind))
    items += timed("first_cut_plan", lambda: first_cut_plan(plan, tl, kind))
    items += timed("caption_cps", lambda: caption_cps(_srt_cues(srt.read_text())) if srt.exists() else _na("caption_cps", "plan", "subs.srt is missing"))
    items += timed("pace", lambda: pace(plan, tl))
    items += timed("cuts", lambda: cut_items(video, plan, tl, kind))
    items += timed("picture", lambda: picture_items(video, tl, kind))
    items += timed("audio", lambda: audio_items(video, out, tl))
    items += timed("pronunciation_roundtrip", lambda: pronunciation_item(out, plan))
    items += timed("graph_plan", lambda: graph_plan_items(out, plan, tl))
    items += timed("graph_file", lambda: graph_file_items(plan, tl, video))
    items += not_measured()
    res = {"video_id": plan.get("video_id") or out.parents[1].name, "format": plan["format"], "video_sha256": sha256_file(video),
           "plan_sha256": planmod.plan_hash(planmod.load_raw(out / "plan.json")), "analyzer_version": ANALYZER_VERSION,
           "analyzed_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "mode": "shadow",
           "items": items, "proposals": []}
    res["vs_previous"] = previous_diff(out, items, plan["format"], res["video_id"], root)
    res["run_seconds"] = {"total": round(time.perf_counter() - t0, 2), "by_step": timings}
    return res


def write(out: Path, *, root: Path | None = None) -> dict:
    res = analyze(out, root=root)
    (out / "analysis.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


def aggregate(root: Path, *, fmt: str | None = None) -> dict:
    """Roll up every analysis.json under root (shadow evidence for a later enforce decision). Read only, no thresholds
    are decided here: it counts. One row per (format, item, source): results, NA reasons, measured spread."""
    runs, skipped = [], []
    for p in sorted(root.glob("*/produce/v*/analysis.json")):
        try:
            d = json.loads(p.read_text())
            if not isinstance(d.get("items"), list):
                raise ValueError("no items")
        except (OSError, ValueError) as e:
            skipped.append({"path": str(p.relative_to(root)), "why": f"{type(e).__name__}"})
            continue
        if fmt and d.get("format") != fmt:
            continue
        runs.append(d)
    # the same video analysed twice (re-render) counts once: the newest analysis per (video_id, video_sha256)
    latest: dict = {}
    for d in runs:
        k = (d.get("video_id"), d.get("video_sha256"))
        if k not in latest or d.get("analyzed_at", "") >= latest[k].get("analyzed_at", ""):
            latest[k] = d
    rows: dict = {}
    for d in latest.values():
        for it in d["items"]:
            r = rows.setdefault((d.get("format"), it.get("id"), it.get("source")),
                                {"format": d.get("format"), "id": it.get("id"), "source": it.get("source"), "n": 0,
                                 "results": {}, "na_reasons": {}, "_m": [], "versions": set()})
            r["n"] += 1
            r["results"][it.get("result")] = r["results"].get(it.get("result"), 0) + 1
            r["versions"].add(d.get("analyzer_version"))
            if it.get("result") == "NA":
                why = str(it.get("reason") or "no reason")[:80]
                r["na_reasons"][why] = r["na_reasons"].get(why, 0) + 1
            elif isinstance(it.get("measured"), (int, float)):
                r["_m"].append(float(it["measured"]))
    out = []
    for r in rows.values():
        m = r.pop("_m")
        r["versions"] = sorted(v for v in r["versions"] if v)
        r["measured"] = ({"n": len(m), "min": round(min(m), 3), "median": round(float(np.median(m)), 3), "max": round(max(m), 3)}
                         if m else None)
        scored = r["n"] - r["results"].get("NA", 0)
        r["na_share"] = round(r["results"].get("NA", 0) / r["n"], 3)
        r["scored"] = scored
        out.append(r)
    out.sort(key=lambda r: (str(r["format"]), str(r["source"]), str(r["id"])))
    return {"videos": len(latest), "files_read": len(runs), "files_skipped": skipped, "rows": out,
            "note": "counts only; no pass/fail threshold or enforce decision is made here"}


def validate(res: dict) -> list[str]:
    """Schema rule: NA has a reason; anything else has evidence with seconds. Returns problems."""
    bad = []
    if res.get("mode") != "shadow" or res.get("proposals"):
        bad.append("P1 analysis must be shadow with no proposals")
    for it in res["items"]:
        if it["source"] not in ("plan", "file"):
            bad.append(f"{it['id']}: source")
        if it["result"] == "NA":
            if not it.get("reason"):
                bad.append(f"{it['id']}: NA without reason")
        elif not it.get("evidence") or not all("t" in e and "t_end" in e for e in it["evidence"]):
            bad.append(f"{it['id']}: evidence without seconds")
    return bad
