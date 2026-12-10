"""Korean voice take check (prototype, isolated; nothing here ships and nothing is paid for).

    python scripts/voice_qa.py PLAN --sid 0 --asr DIR --takes 5 --out OUT [--keep]

For every sentence of the narration (after the reading rules), `--takes` fresh Supertonic takes are made at speed 1.0.
Each take is heard by three recognisers (int8 greedy, int8 beam, fp32 greedy: same model family, different decoding and
precision). Rules fixed before looking at the results (12-10):
- a number phrase (the Korean reading of every digit group in the line, e.g. "팔천 원") counts as heard by one recogniser
  when its letters appear in what that recogniser heard (spaces ignored, recognised digits read with the same rules);
- verdict per take and number: OK when 2 or 3 recognisers hear it; TTS_SUSPECT when no recogniser hears it and at least
  two heard the same other thing there; ASR_SUSPECT otherwise (they disagree: the recognisers, not the voice, are the
  doubtful part). Every take that is not OK on a number is saved as a wav for a human ear;
- a take passes when every number is OK and its letter error rate on the whole sentence (best of the three) is <= 0.15;
- among passing takes the one whose length is closest to the median of the passing takes is chosen (no rushed or
  dragged take); `--keep` makes it the cached take the render uses. A sentence with no passing take is reported and
  keeps its old take: it is not hidden.
- joins: for two sentences in a row, the pitch (semitones) and loudness (dB) of the last 0.3 s voiced against the first
  0.3 s voiced of the next. Reported, not gated (no agreed limit yet).
Prints one JSON report and writes it to OUT/report.json.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
from pta import lang, speak  # noqa: E402
from pta import plan as planmod  # noqa: E402
from pta.adapters import tts_supertonic  # noqa: E402
from pta.adapters.tts_kokoro import SR  # noqa: E402

NUM = re.compile(r"\d[\d,]*(?:\.\d+)?\s*(?:%p|%|원|년)?")


def recognisers(d: Path):
    import sherpa_onnx

    def make(prec: str, method: str):
        sfx = ".int8.onnx" if prec == "int8" else ".onnx"
        return sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(d / f"encoder-epoch-99-avg-1{sfx}"), decoder=str(d / f"decoder-epoch-99-avg-1{sfx}"),
            joiner=str(d / f"joiner-epoch-99-avg-1{sfx}"), tokens=str(d / "tokens.txt"), num_threads=4,
            decoding_method=method)
    return {"int8_greedy": make("int8", "greedy_search"), "int8_beam": make("int8", "modified_beam_search"),
            "fp32_greedy": make("fp32", "greedy_search")}


def hear(rec, clip: np.ndarray) -> str:
    n = int(len(clip) * 16000 / SR)
    x = np.interp(np.linspace(0, len(clip) - 1, n), np.arange(len(clip)), clip).astype("float32")
    x = np.concatenate([np.zeros(3200, "float32"), x, np.zeros(8000, "float32")])
    s = rec.create_stream()
    s.accept_waveform(16000, x)
    rec.decode_stream(s)
    return s.result.text.strip()


def flat(text: str) -> str:
    """Letters only, digits read out with the narration's own rules, so '8천원' and '팔천 원' compare equal."""
    return re.sub(r"[^가-힣]", "", speak.spoken(text, "ko"))


def cer(ref: str, hyp: str) -> float:
    sm = difflib.SequenceMatcher(None, ref, hyp, autojunk=False)
    same = sum(b.size for b in sm.get_matching_blocks())
    return round(1 - same / max(len(ref), 1), 3)


def around(ref: str, hyp: str, phrase: str) -> str:
    """What the recogniser heard where `phrase` sits in the reference (for the TTS-vs-ASR call and the human note)."""
    i = ref.find(phrase)
    sm = difflib.SequenceMatcher(None, ref, hyp, autojunk=False)
    j0 = j1 = None
    for tag, a1, a2, b1, b2 in sm.get_opcodes():
        if a2 > i and a1 < i + len(phrase):
            j0 = b1 if j0 is None else min(j0, b1)
            j1 = b2 if j1 is None else max(j1, b2)
    return hyp[j0:j1] if j0 is not None else ""


def f0_rms(x: np.ndarray, head: bool) -> tuple[float | None, float]:
    """Median pitch (Hz, autocorrelation over 40 ms frames) and loudness (dB) of the first/last 0.3 s with voice."""
    fr = int(0.04 * SR)
    frames = [x[i:i + fr] for i in range(0, len(x) - fr, fr // 2)]
    loud = [f for f in frames if np.sqrt(np.mean(f ** 2)) > 0.02]
    if not loud:
        return None, -99.0
    k = max(1, int(0.3 / 0.02))
    sel = loud[:k] if head else loud[-k:]
    pitches = []
    for f in sel:
        f = f - f.mean()
        ac = np.correlate(f, f, "full")[len(f) - 1:]
        lo, hi = int(SR / 400), int(SR / 70)
        lag = lo + int(np.argmax(ac[lo:hi]))
        if ac[lag] > 0.3 * ac[0]:
            pitches.append(SR / lag)
    rms = float(np.sqrt(np.mean(np.concatenate(sel) ** 2)))
    return (float(np.median(pitches)) if pitches else None), 20 * np.log10(rms)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("plan")
    ap.add_argument("--sid", type=int, default=0)
    ap.add_argument("--asr", required=True)
    ap.add_argument("--takes", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    lang.use("ko")
    out = Path(a.out)
    (out / "flagged").mkdir(parents=True, exist_ok=True)
    plan = planmod.resolve(planmod.load_raw(a.plan))
    tts = tts_supertonic.SupertonicTTS(sid=a.sid, lang="ko")
    recs = recognisers(Path(a.asr))
    sentences = []
    for line in plan["script"]:
        raw = [s for s in re.split(r"(?<=[.?!])\s+", line["say"].strip()) if s]
        for s in raw:
            sentences.append((line["id"], s, speak.spoken(s, "ko")))
    rows, chosen = [], {}
    tally = {"takes": 0, "number_checks": 0, "OK": 0, "TTS_SUSPECT": 0, "ASR_SUSPECT": 0}
    for n, (lid, written, said) in enumerate(sentences):
        ref = flat(said)
        phrases = [re.sub(r"[^가-힣]", "", speak.spoken(m.group(0), "ko")) for m in NUM.finditer(written)]
        takes = []
        for t in range(a.takes):
            x = tts.take(said, 1.0)
            heard = {k: hear(r, x) for k, r in recs.items()}
            flats = {k: flat(v) for k, v in heard.items()}
            nums = []
            for ph in phrases:
                hit = [k for k, f in flats.items() if ph in f]
                there = {k: around(ref, f, ph) for k, f in flats.items() if k not in hit}
                if len(hit) >= 2:
                    v = "OK"
                else:
                    vals = list(there.values())
                    same = max((vals.count(v) for v in set(vals)), default=0)
                    v = "TTS_SUSPECT" if not hit and same >= 2 else "ASR_SUSPECT"
                tally["number_checks"] += 1
                tally[v] += 1
                nums.append({"phrase": ph, "verdict": v, "heard_by": hit, "heard_instead": there})
            best = min(cer(ref, f) for f in flats.values())
            ok = all(x_["verdict"] == "OK" for x_ in nums) and best <= 0.15
            name = f"s{n:02d}-{lid}-take{t}"
            if any(x_["verdict"] != "OK" for x_ in nums):
                sf.write(out / "flagged" / f"{name}.wav", x, SR, subtype="PCM_16")
            takes.append({"take": t, "secs": round(len(x) / SR, 2), "pass": ok, "cer_best": best, "numbers": nums,
                          "heard": heard, "_x": x})
            tally["takes"] += 1
        good = [t for t in takes if t["pass"]]
        pick = None
        if good:
            med = float(np.median([t["secs"] for t in good]))
            pick = min(good, key=lambda t: abs(t["secs"] - med))
            if a.keep:
                tts.keep(said, 1.0, pick["_x"])
            chosen[said] = pick["_x"]
            sf.write(out / f"s{n:02d}-{lid}-chosen.wav", pick["_x"], SR, subtype="PCM_16")
        rows.append({"n": n, "line": lid, "said": said, "numbers": phrases, "passed": f"{len(good)}/{len(takes)}",
                     "chosen_take": pick["take"] if pick else None,
                     "takes": [{k: v for k, v in t.items() if k != "_x"} for t in takes]})
        print(f"{n:02d} {lid:6s} pass {len(good)}/{len(takes)}  {said}", file=sys.stderr)
    joins = []
    for (l1, _, s1), (l2, _, s2) in zip(sentences, sentences[1:]):
        if s1 not in chosen or s2 not in chosen:
            continue
        p1, r1 = f0_rms(chosen[s1], head=False)
        p2, r2 = f0_rms(chosen[s2], head=True)
        joins.append({"from": l1, "to": l2, "same_line": l1 == l2,
                      "pitch_jump_semitones": round(12 * np.log2(p2 / p1), 1) if p1 and p2 else None,
                      "loudness_jump_db": round(r2 - r1, 1)})
    rep = {"plan": a.plan, "voice": f"supertonic-3-int8 sid{a.sid}", "speed": 1.0, "takes_per_sentence": a.takes,
           "tally": tally, "sentences_without_passing_take": [r["said"] for r in rows if r["chosen_take"] is None],
           "joins": joins, "rows": rows}
    (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
