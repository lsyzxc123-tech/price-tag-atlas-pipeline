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

With --sv DIR a recogniser of another family (SenseVoice small: sherpa-onnx release asr-models,
sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2, sha256
f6b2a72ebcb1ac7a764d4cfccd886e6bcb2a95c4657c2199d0ba95ed4b9ea71a; measurement only, never shipped) is
added, and the number verdict becomes (rule v2, fixed 12-11 01:3x KST before the corpus run): a family hears a number
when SenseVoice hears it, or when 2 of the 3 zipformer decoders do. OK = both families; ASR_SUSPECT = one family
(the recognisers disagree: a human ear decides); TTS_SUSPECT = neither family. --sentences FILE checks one sentence per
line (the number corpus) instead of a plan.

Rule v2.1 (12-11, changed AFTER the first corpus run, so stated here): SenseVoice leaves the word for "%" out of its
output (corpus lines on 30%, 3.5%, -3%, 3~5%: heard "30 나", "3.5 에서"), which made every percent line one-family. It
now judges the number without its unit word (퍼센트/포인트/원); the zipformer family still judges number and unit. The
number phrase also takes its counter (22번 -> 스물두 번, 6월 -> 유월), which the first run cut off. --rescore REPORT
re-judges the recognised texts kept in a report with the current rules, with no new takes.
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

# A number with the units and counters written on it ("12%p", "3,000만 원", "22번", "6월"): read out as one phrase, so
# a counter's native reading (스물두 번) or a month's (유월) is what is looked for.
NUM = re.compile(r"[-−]?\d[\d,]*(?:\.\d+)?(?:\s*(?:%p|%|억|만|천|원|년|월|배|개월|개국|개|번째|번|시간|시|살|달|명|가지|잔|마리|가구|분기|분|일|위|인|kg))*")
UNIT = re.compile(r"(퍼센트|포인트|원)$")


def sensevoice(d: Path):
    import sherpa_onnx
    return sherpa_onnx.OfflineRecognizer.from_sense_voice(model=str(d / "model.int8.onnx"), tokens=str(d / "tokens.txt"),
                                                          language="ko", use_itn=True, num_threads=4)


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
    # recognisers space numbers oddly ("45. 6", "1, 700", "8,8"): glue digit groups back before reading them out
    text = re.sub(r"(\d)\.\s+(\d)", r"\1.\2", text)
    text = re.sub(r"(\d),\s+(\d{3})(?!\d)", r"\1\2", text)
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


def phrases_of(written: str) -> list[str]:
    return [re.sub(r"[^가-힣]", "", speak.spoken(m.group(0), "ko")) for m in NUM.finditer(written)]


def judge(phrases: list[str], ref: str, flats: dict[str, str], two_families: bool) -> list[dict]:
    nums = []
    for ph in phrases:
        hit = [k for k, f in flats.items() if (UNIT.sub("", ph) if k == "sensevoice" else ph) in f]
        there = {k: around(ref, f, ph) for k, f in flats.items() if k not in hit}
        if two_families:
            fam = int(sum(k != "sensevoice" for k in hit) >= 2) + int("sensevoice" in hit)
            v = "OK" if fam == 2 else "ASR_SUSPECT" if fam == 1 else "TTS_SUSPECT"
        elif len(hit) >= 2:
            v = "OK"
        else:
            vals = list(there.values())
            same = max((vals.count(x) for x in set(vals)), default=0)
            v = "TTS_SUSPECT" if not hit and same >= 2 else "ASR_SUSPECT"
        nums.append({"phrase": ph, "verdict": v, "heard_by": hit, "heard_instead": there})
    return nums


def gate_ok(nums: list[dict]) -> bool:
    """Gate rule g1 (12-11, fixed before the gate run): every number is heard by 2 of the 3 zipformer decoders, or by
    SenseVoice and at least 1 zipformer decoder. A number no family hears, or heard only by SenseVoice (whose Korean
    number writing is unreliable), blocks the take."""
    for n in nums:
        z = sum(k != "sensevoice" for k in n["heard_by"])
        if not (z >= 2 or ("sensevoice" in n["heard_by"] and z >= 1)):
            return False
    return True


def rescore(path: Path) -> dict:
    """Judge the recognised texts kept in a report again with the current rules (no new takes)."""
    rep = json.loads(path.read_text())
    tally = {"takes": 0, "number_checks": 0, "OK": 0, "TTS_SUSPECT": 0, "ASR_SUSPECT": 0}
    by_kind: dict[str, dict[str, int]] = {}
    lines = []
    for row in rep["rows"]:
        written = row.get("written") or row["said"]
        phrases, ref = phrases_of(written), flat(row["said"])
        passed = 0
        for t in row["takes"]:
            flats = {k: flat(v) for k, v in t["heard"].items()}
            nums = judge(phrases, ref, flats, "sensevoice" in flats)
            t["numbers"] = nums
            t["pass"] = all(x["verdict"] == "OK" for x in nums) and min(cer(ref, f) for f in flats.values()) <= 0.15
            passed += t["pass"]
            tally["takes"] += 1
            for x in nums:
                tally["number_checks"] += 1
                tally[x["verdict"]] += 1
        row["passed"] = f"{passed}/{len(row['takes'])}"
        lines.append([row["line"], row["passed"], row["said"]])
    rep["tally"], rep["rule"] = tally, "v2.1 (rescored)"
    return {"tally": tally, "lines": lines, "report": rep}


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
    ap.add_argument("plan", nargs="?")
    ap.add_argument("--sentences", help="one sentence per line, written as a caption would write it")
    ap.add_argument("--sv", help="SenseVoice directory: adds a second recogniser family (rule v2)")
    ap.add_argument("--sid", type=int, default=0)
    ap.add_argument("--asr")
    ap.add_argument("--takes", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--until-pass", type=int, default=0,
                    help="gate mode: new takes until one passes the gate (rule g1), at most this many per sentence")
    ap.add_argument("--rescore", help="a report.json to judge again with the current rules")
    a = ap.parse_args()
    lang.use("ko")
    if a.rescore:
        r = rescore(Path(a.rescore))
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "report.json").write_text(json.dumps(r["report"], ensure_ascii=False, indent=1))
        print(json.dumps({"tally": r["tally"], "lines": r["lines"]}, ensure_ascii=False))
        return
    out = Path(a.out)
    (out / "flagged").mkdir(parents=True, exist_ok=True)
    tts = tts_supertonic.SupertonicTTS(sid=a.sid, lang="ko")
    recs = recognisers(Path(a.asr))
    if a.sv:
        recs["sensevoice"] = sensevoice(Path(a.sv))
    sentences = []
    if a.sentences:
        for k, s in enumerate(x.strip() for x in Path(a.sentences).read_text().splitlines()):
            if s and not s.startswith("#"):
                sentences.append((f"c{k:02d}", s, speak.spoken(s, "ko")))
    plan = planmod.resolve(planmod.load_raw(a.plan)) if a.plan else {"script": []}
    for line in plan["script"]:
        raw = [s for s in re.split(r"(?<=[.?!])\s+", line["say"].strip()) if s]
        for s in raw:
            sentences.append((line["id"], s, speak.spoken(s, "ko")))
    rows, chosen = [], {}
    tally = {"takes": 0, "number_checks": 0, "OK": 0, "TTS_SUSPECT": 0, "ASR_SUSPECT": 0}
    for n, (lid, written, said) in enumerate(sentences):
        ref = flat(said)
        phrases = phrases_of(written)
        takes = []
        for t in range(a.until_pass or a.takes):
            x = tts.take(said, 1.0)
            heard = {k: hear(r, x) for k, r in recs.items()}
            flats = {k: flat(v) for k, v in heard.items()}
            nums = judge(phrases, ref, flats, bool(a.sv))
            for x_ in nums:
                tally["number_checks"] += 1
                tally[x_["verdict"]] += 1
            best = min(cer(ref, f) for f in flats.values())
            ok = (gate_ok(nums) if a.until_pass else all(x_["verdict"] == "OK" for x_ in nums)) and best <= 0.15
            name = f"s{n:02d}-{lid}-take{t}"
            if any(x_["verdict"] != "OK" for x_ in nums):
                sf.write(out / "flagged" / f"{name}.wav", x, SR, subtype="PCM_16")
            takes.append({"take": t, "secs": round(len(x) / SR, 2), "pass": ok, "cer_best": best, "numbers": nums,
                          "heard": heard, "_x": x})
            tally["takes"] += 1
            if a.until_pass and ok:
                break
        good = [t for t in takes if t["pass"]]
        pick = None
        if good:
            med = float(np.median([t["secs"] for t in good]))
            pick = min(good, key=lambda t: abs(t["secs"] - med))
            if a.keep:
                tts.keep(said, 1.0, pick["_x"])
            chosen[said] = pick["_x"]
            sf.write(out / f"s{n:02d}-{lid}-chosen.wav", pick["_x"], SR, subtype="PCM_16")
        rows.append({"n": n, "line": lid, "written": written, "said": said, "numbers": phrases, "passed": f"{len(good)}/{len(takes)}",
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
           "rule": "v2 (two families)" if a.sv else "v1 (zipformer x3)", "joins": joins, "rows": rows}
    (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
