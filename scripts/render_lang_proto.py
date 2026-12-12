"""Render one prototype plan of samples/lang_proto locally, measure it and run the code checks. No API call, no upload.

    python scripts/render_lang_proto.py samples/lang_proto/lunch-ko-dynamic.json --lang ko --tts espeak --out /tmp/proto
    python scripts/render_lang_proto.py samples/lang_proto/lunch-en-static.json --lang en --tts kokoro --out /tmp/proto

--check-only skips the frames and the encode (voice, timeline, checks and a few still frames only).
Writes <out>/<video_id>/{video.mp4, contact_sheet.png, still_*.png, report.json}.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from pta import lang, speak
from pta import plan as planmod
from pta.agents import reviewer, screencheck
from pta.render import audio, compose_ffmpeg, frames, style, subtitles

_W: dict = {}


def _init(plan, tl, code):
    lang.use(code)
    _W.update(plan=plan, tl=tl)


def _frame(n: int) -> bytes:
    return frames.render_frame(_W["plan"], _W["tl"], n, _no_data).tobytes()


def _no_data(name):
    raise KeyError(f"prototype plans use no dataset ({name})")


def boundary_errors(cues, voice, plan, tl) -> dict:
    """How far captions that start after a pause (a new line, a full stop or a comma) start from the voice coming back.
    The voice's return is measured on the track (end of the silence nearest the caption); mid-phrase changes have no
    pause to measure against and are not counted."""
    import numpy as np
    from pta.adapters.tts_kokoro import SR
    sil = subtitles.pauses(np.asarray(voice), SR)
    errs = []
    for k, (a, b, text) in enumerate(cues):
        prev = cues[k - 1][2] if k else ""
        if k and prev[-1:] not in ".?!,;:" and not any(abs(a - s) < 0.02 for s in tl["starts"]):
            continue
        near = [g for g in sil if abs(g[1] - a) < 0.8] or ([[a, s] for s in tl["starts"] if abs(s - a) < 0.8])
        if not near:
            continue
        onset = min((g[1] for g in near), key=lambda x: abs(x - a))
        errs.append(round((a - onset) * 1000))
    e = np.abs(np.array(errs)) if errs else np.array([0])
    return {"n": len(errs), "median_abs_ms": int(np.median(e)), "p90_abs_ms": int(np.percentile(e, 90)),
            "max_abs_ms": int(e.max()), "over_150ms": int((e > 150).sum()), "signed_ms": errs}


def caption_metrics(plan, tl) -> dict:
    """Reading load of the captions (owner review 12-10): letters per second, time on screen, changes per minute, and
    how early a key number shows before the voice says it."""
    shown, early = [], []
    for i, line in enumerate(plan["script"]):
        args = (line["cap"], tl["durs"][i], tl["pauses"][i], line.get("say"), tl["words"][i])
        ws = subtitles.caption_word_starts(line["cap"], tl["durs"][i], line.get("say"), tl["words"][i], tl["pauses"][i])
        k = 0
        cw = line["cap"].split()
        for s, e, text in subtitles.chunk_times(*args):
            n = len(text.split())
            # the last caption of a line stays through the gap to the next line
            end = e if e < tl["durs"][i] - 1e-6 else (tl["starts"][i + 1] - tl["starts"][i] if i + 1 < len(tl["starts"]) else e)
            shown.append((end - s, len(text.replace(" ", ""))))
            for j in range(k, k + n):
                if subtitles.is_key(cw[j]) and not subtitles.MODE:  # meaning-unit modes draw a number only once said
                    lead = ws[j] - s
                    if lead > 0.05:
                        early.append([line["id"], cw[j], round(lead, 2)])
            k += n
    d = np.array([x for x, _ in shown])
    c = np.array([y for _, y in shown])
    return {"captions": len(shown), "mean_s": round(float(d.mean()), 2), "min_s": round(float(d.min()), 2),
            "under_1s": int((d < 1.0).sum()), "in_1_5_to_3s": int(((d >= 1.5) & (d <= 3.0)).sum()),
            "changes_per_min": round(len(shown) / tl["total"] * 60, 1),
            "letters_per_s_mean": round(float((c / d).mean()), 1), "letters_per_s_max": round(float((c / d).max()), 1),
            "numbers_shown_before_said": early}


def tts_for(kind: str):
    from pta.adapters import tts_espeak, tts_kokoro
    if kind == "espeak":
        return tts_espeak.EspeakTTS()
    if kind == "kokoro":
        return tts_kokoro.KokoroTTS()
    if kind.startswith("supertonic"):  # supertonic:<sid> (timed by sentence) or supertonic-line:<sid> (one take, estimated)
        from pta.adapters import tts_supertonic
        return tts_supertonic.SupertonicTTS(sid=int(kind.partition(":")[2] or 0), lang=lang.get()["code"],
                                            timed=not kind.startswith("supertonic-line"))
    return tts_kokoro.FakeTTS()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("plan")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--tts", default="fake", help="fake, espeak, kokoro, supertonic or supertonic:<sid>")
    ap.add_argument("--suffix", default="", help="added to the output folder name")
    ap.add_argument("--speed", type=float, default=1.0, help="voice speed for every line, on top of the plan's own")
    ap.add_argument("--out", default="/tmp/lang_proto")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--captions", default="", help="'' (word-timed chunks), semantic or semantic_follow")
    a = ap.parse_args()
    lang.use(a.lang)
    subtitles.use_mode(a.captions)
    raw = planmod.load_raw(a.plan)
    plan = planmod.resolve(raw)
    for line in plan["script"]:  # narration reading rules: digits, %, %p and won are said as words (pta/speak.py)
        line["say"] = speak.spoken(line["say"], a.lang)
    out = Path(a.out) / (plan["video_id"] + a.suffix)
    out.mkdir(parents=True, exist_ok=True)
    rep: dict = {"video_id": plan["video_id"], "lang": a.lang, "tts": a.tts, "motion": plan.get("motion", "static"),
                 "caption_mode": a.captions or "word-timed"}

    t0 = time.time()
    from pta.adapters.tts_kokoro import SR
    tts = tts_for(a.tts)
    made = [tts.synth_timed(line["say"], float(line.get("speed", 1.0)) * a.speed) for line in plan["script"]]
    rep["speed"] = a.speed
    clips, words = [c for c, _ in made], [w for _, w in made]
    tl = frames.timeline(plan, [len(c) / SR for c in clips], [subtitles.pauses(c, SR) for c in clips], words)
    tracks = audio.mix(plan, tl, clips)
    rep["voice_secs"] = round(time.time() - t0, 2)
    rep["duration"] = tl["total"]
    rep["frames"] = tl["frames"]

    t1 = time.time()
    (wlo, whi), (slo, shi) = reviewer.length_limits(plan)
    length = lang.script_length([line["say"] for line in plan["script"]])
    max_chars = lang.get()["caption"]["max_chars"]
    long_caps = [c for line in plan["script"] for _, _, c in subtitles.chunk_times(line["cap"], 1.0)
                 if (subtitles.rows(c.split()) is None if subtitles.MODE else len(c) > max_chars)]
    rep["checks"] = {
        "length": {"value": length, "unit": lang.get()["review"]["unit"], "band": [wlo, whi], "ok": wlo <= length <= whi},
        "container": {"value": tl["total"], "band": [slo, shi], "ok": slo <= tl["total"] <= shi},
        "wording": reviewer.check_language(plan),
        "caption_length": long_caps,
        "layout_overflow": reviewer.check_layout(plan, tl, _no_data),
        "numbers_settled": reviewer.check_settled(plan, tl),
        "screen": screencheck.check(plan, tl, _no_data),
    }
    srt = subtitles.srt(plan["script"], tl["starts"], tl["durs"], tl["pauses"], tl["words"])
    cues = reviewer.parse_srt(srt)
    rep["checks"]["caption_sync"] = reviewer.check_sync(cues, tracks["voice"], audio.SR)
    rep["checks"]["caption_words"] = reviewer.check_words(plan, tl, cues)
    rep["sync_ms"] = boundary_errors(cues, tracks["voice"], plan, tl)
    rep["caption_metrics"] = caption_metrics(plan, tl)
    rep["say"] = [line["say"] for line in plan["script"]]
    rep["check_secs"] = round(time.time() - t1, 2)
    rep["captions"] = [[round(s, 2), round(e, 2), t] for i, line in enumerate(plan["script"])
                       for s, e, t in subtitles.chunk_times(line["cap"], tl["durs"][i], tl["pauses"][i], line.get("say"), tl["words"][i])]

    for i, start in enumerate(tl["starts"]):  # one settled still per line, full size
        n = int((start + (tl["ends"][i] - start) * 0.8) * style.FPS)
        frames.render_frame(plan, tl, n, _no_data).save(out / f"still_{i:02d}.png", optimize=True)
    if plan.get("motion") == "dynamic" and len(tl["starts"]) > 1:  # the wipe at the first cut
        frames.render_frame(plan, tl, int((tl["starts"][1] - 0.04) * style.FPS), _no_data).save(out / "wipe.png", optimize=True)

    if not a.check_only:
        sf.write(out / "mix.wav", tracks["mix"], audio.SR, subtype="PCM_16")
        t2 = time.time()
        ctx = mp.get_context("fork")
        with ctx.Pool(a.workers, initializer=_init, initargs=(plan, tl, a.lang)) as pool:
            compose_ffmpeg.encode(pool.imap(_frame, range(tl["frames"]), chunksize=8), style.FORMATS[plan["format"]], style.FPS,
                                  out / "mix.wav", out / "video.mp4")
        rep["render_secs"] = round(time.time() - t2, 2)
        rep["render_fps"] = round(tl["frames"] / rep["render_secs"], 2)
        rep["mp4_bytes"] = (out / "video.mp4").stat().st_size
        compose_ffmpeg.contact_sheet(out / "video.mp4", out / "contact_sheet.png", [tl["total"] * (k + 0.5) / 12 for k in range(12)])
        (out / "mix.wav").unlink()
    rep["cpu"] = os.cpu_count()
    (out / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: rep[k] for k in rep if k not in ("captions",)}, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    main()
