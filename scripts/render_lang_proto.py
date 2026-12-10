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

import soundfile as sf

from pta import lang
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


def tts_for(kind: str):
    from pta.adapters import tts_espeak, tts_kokoro
    if kind == "espeak":
        return tts_espeak.EspeakTTS()
    if kind == "kokoro":
        return tts_kokoro.KokoroTTS()
    if kind.startswith("supertonic"):  # supertonic or supertonic:<sid>
        from pta.adapters import tts_supertonic
        return tts_supertonic.SupertonicTTS(sid=int(kind.partition(":")[2] or 0), lang=lang.get()["code"])
    return tts_kokoro.FakeTTS()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("plan")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--tts", default="fake", help="fake, espeak, kokoro, supertonic or supertonic:<sid>")
    ap.add_argument("--suffix", default="", help="added to the output folder name")
    ap.add_argument("--out", default="/tmp/lang_proto")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    lang.use(a.lang)
    raw = planmod.load_raw(a.plan)
    plan = planmod.resolve(raw)
    out = Path(a.out) / (plan["video_id"] + a.suffix)
    out.mkdir(parents=True, exist_ok=True)
    rep: dict = {"video_id": plan["video_id"], "lang": a.lang, "tts": a.tts, "motion": plan.get("motion", "static")}

    t0 = time.time()
    from pta.adapters.tts_kokoro import SR
    tts = tts_for(a.tts)
    made = [tts.synth_timed(line["say"], float(line.get("speed", 1.0))) for line in plan["script"]]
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
    long_caps = [c for line in plan["script"] for _, _, c in subtitles.chunk_times(line["cap"], 1.0) if len(c) > max_chars]
    rep["checks"] = {
        "length": {"value": length, "unit": lang.get()["review"]["unit"], "band": [wlo, whi], "ok": wlo <= length <= whi},
        "container": {"value": tl["total"], "band": [slo, shi], "ok": slo <= tl["total"] <= shi},
        "wording": reviewer.check_language(plan),
        "caption_length": long_caps,
        "layout_overflow": reviewer.check_layout(plan, tl, _no_data),
        "numbers_settled": reviewer.check_settled(plan, tl),
        "screen": screencheck.check(plan, tl, _no_data),
    }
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
