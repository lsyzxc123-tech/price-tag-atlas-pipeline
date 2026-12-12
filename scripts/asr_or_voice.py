"""Is a misheard number the recogniser's fault or the voice's? (prototype, isolated, measurement only)

    python scripts/asr_or_voice.py --asr DIR [--sv DIR] --sid-takes 2 --out OUT  "sentence" ["sentence" ...]

For each sentence (written as a caption writes it) the same number phrase is put to the recognisers in three ways:
- control A, a different synthesiser (espeak-ng, rule-based: it says exactly the letters it is given, badly but
  without guessing). A recogniser that mishears this the same way has a bias of its own on that phrase;
- control B, all 10 Supertonic voices (sid 0-9), `--sid-takes` takes each. A mishearing in every voice points at the
  text side of the model or at the recogniser; one in a few voices, at those voices;
- the hit rate per recogniser family.
Rules fixed before running (12-11): the phrase is "heard" as in voice_qa.py (v2.1). Verdict per sentence:
  RECOGNISER_BIAS  control A misheard by the zipformer family and Supertonic misheard at a similar rate (within 25 pts)
  VOICE_SPECIFIC   control A heard, and Supertonic misheard in some voices but not others (a voice heard in all takes)
  VOICE_ALL        control A heard, and every voice misheard in at least half its takes
  CLEAN            Supertonic heard in >= 90% of takes
  UNCLEAR          anything else (a human ear decides)
Prints one JSON report and writes OUT/report.json; the misheard Supertonic takes are kept as wavs for listening.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
from voice_qa import flat, hear, judge, phrases_of, recognisers, sensevoice  # noqa: E402

from pta import lang, speak  # noqa: E402
from pta.adapters import tts_espeak, tts_supertonic  # noqa: E402
from pta.adapters.tts_kokoro import SR  # noqa: E402


def heard_ok(recs: dict, x, phrases: list[str], ref: str) -> dict:
    flats = {k: flat(hear(r, x)) for k, r in recs.items()}
    nums = judge(phrases, ref, flats, "sensevoice" in recs)
    zip_ok = all(sum(k != "sensevoice" for k in n["heard_by"]) >= 2 for n in nums)
    sv_ok = all("sensevoice" in n["heard_by"] for n in nums) if "sensevoice" in recs else None
    return {"zipformer": zip_ok, "sensevoice": sv_ok, "flats": flats}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sentences", nargs="+")
    ap.add_argument("--asr", required=True)
    ap.add_argument("--sv")
    ap.add_argument("--sid-takes", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lang.use("ko")
    out = Path(a.out)
    (out / "misheard").mkdir(parents=True, exist_ok=True)
    recs = recognisers(Path(a.asr))
    if a.sv:
        recs["sensevoice"] = sensevoice(Path(a.sv))
    esp = tts_espeak.EspeakTTS()
    voices = [tts_supertonic.SupertonicTTS(sid=s, lang="ko") for s in range(10)]
    rows = []
    for n, written in enumerate(a.sentences):
        said = speak.spoken(written, "ko")
        phrases, ref = phrases_of(written), flat(said)
        ctl = heard_ok(recs, esp.synth(said, 1.0), phrases, ref)
        per_voice, misses = {}, 0
        for v in voices:
            ok = 0
            for t in range(a.sid_takes):
                x = v.take(said, 1.0)
                h = heard_ok(recs, x, phrases, ref)
                ok += h["zipformer"]
                if not h["zipformer"]:
                    misses += 1
                    sf.write(out / "misheard" / f"q{n:02d}-sid{v.sid}-take{t}.wav", x, SR, subtype="PCM_16")
            per_voice[v.sid] = ok / a.sid_takes
        total = 10 * a.sid_takes
        rate_hit = 1 - misses / total
        rates = list(per_voice.values())
        if rate_hit >= 0.9:
            verdict = "CLEAN"
        elif not ctl["zipformer"] and abs((1 - rate_hit) - 1.0) <= 0.25:
            verdict = "RECOGNISER_BIAS"
        elif ctl["zipformer"] and all(r <= 0.5 for r in rates):
            verdict = "VOICE_ALL"
        elif ctl["zipformer"] and any(r == 1.0 for r in rates) and any(r < 1.0 for r in rates):
            verdict = "VOICE_SPECIFIC"
        else:
            verdict = "UNCLEAR"
        rows.append({"written": written, "said": said, "phrases": phrases, "verdict": verdict,
                     "espeak_control": {"zipformer_heard": ctl["zipformer"], "sensevoice_heard": ctl["sensevoice"],
                                        "heard": ctl["flats"]},
                     "supertonic_hit_rate": round(rate_hit, 2), "hit_rate_by_voice": per_voice})
        print(f"{n:02d} {verdict:16s} hit {rate_hit:.2f} espeak {ctl['zipformer']}  {said}", file=sys.stderr)
    rep = {"rule": "asr_or_voice v1 (12-11)", "sid_takes": a.sid_takes, "rows": rows}
    (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps(rep, ensure_ascii=False))


if __name__ == "__main__":
    main()
