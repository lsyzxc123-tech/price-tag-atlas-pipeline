"""Measure caption timing against the voice with a speech recogniser (prototype, isolated; nothing here ships).

    python scripts/measure_sync.py samples/lang_proto/lunch-ko-natural-dynamic.json --tts supertonic:0 --asr DIR

DIR holds the sherpa-onnx Korean zipformer transducer (k2-fsa/sherpa-onnx release asr-models,
sherpa-onnx-zipformer-korean-2024-06-24.tar.bz2). The recogniser gives a time for every token it hears; each spoken
word's start is the time of its first recognised syllable (matched character by character). Every caption chunk is then
compared with the start of the spoken word it begins on. Prints one JSON line with the errors in ms.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from render_lang_proto import tts_for  # noqa: E402

from pta import lang, speak  # noqa: E402
from pta import plan as planmod  # noqa: E402
from pta.adapters.tts_kokoro import SR  # noqa: E402
from pta.render import frames, subtitles  # noqa: E402

HANGUL = re.compile(r"[가-힣0-9a-z]")


def recogniser(d: Path):
    import sherpa_onnx
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(d / "encoder-epoch-99-avg-1.int8.onnx"), decoder=str(d / "decoder-epoch-99-avg-1.int8.onnx"),
        joiner=str(d / "joiner-epoch-99-avg-1.int8.onnx"), tokens=str(d / "tokens.txt"), num_threads=4,
        decoding_method="greedy_search")


def heard(rec, clip: np.ndarray) -> list[tuple[str, float]]:
    """(character, second) for every recognised character."""
    n = int(len(clip) * 16000 / SR)
    x = np.interp(np.linspace(0, len(clip) - 1, n), np.arange(len(clip)), clip).astype("float32")
    x = np.concatenate([np.zeros(3200, "float32"), x, np.zeros(8000, "float32")])  # 0.2 s lead-in, tail
    s = rec.create_stream()
    s.accept_waveform(16000, x)
    rec.decode_stream(s)
    r = s.result
    out = []
    for tok, t in zip(r.tokens, r.timestamps):
        for ch in tok.replace("▁", ""):
            if HANGUL.match(ch.lower()):
                out.append((ch, float(t) - 0.2))
    # The recogniser writes numbers as digits ("22만", "8800원"); read each run of digits out with the narration's
    # rules so it matches the spoken words, every letter at the time of the run's first digit.
    fixed, k = [], 0
    while k < len(out):
        if out[k][0].isdigit():
            j = k
            while j < len(out) and out[j][0].isdigit():
                j += 1
            fixed += [(c, out[k][1]) for c in speak.spoken("".join(c for c, _ in out[k:j]), "ko").replace(" ", "")]
            k = j
        else:
            fixed.append(out[k])
            k += 1
    return fixed


def true_word_starts(say: str, chars: list[tuple[str, float]]) -> list[float | None]:
    words = say.split()
    seq, owner = [], []
    for k, w in enumerate(words):
        for ch in w.lower():
            if HANGUL.match(ch):
                seq.append(ch)
                owner.append(k)
    sm = difflib.SequenceMatcher(None, seq, [c for c, _ in chars], autojunk=False)
    first: dict[int, float] = {}
    for a, b, size in sm.get_matching_blocks():
        for i in range(size):
            first.setdefault(owner[a + i], chars[b + i][1])
    return [first.get(k) for k in range(len(words))]


def chunk_word(cap: str, say: str, dur: float = 10.0, words=None, gaps=None) -> list[int | None]:
    """For each caption chunk, the index of the spoken word it starts on (same matching as subtitles.word_times)."""
    if subtitles.MODE:  # meaning units: the unit's first caption word, matched as the renderer matches it
        m = subtitles.caption_to_spoken(cap, say)
        return [m[a] for _, _, a, _, _ in subtitles._semantic(cap, float(dur), tuple(tuple(g) for g in gaps) if gaps else None, say, tuple(words) if words else None)]
    ch = subtitles.chunks(cap)
    shown = [w for c in ch for w in c]
    spoken = say.split()
    ops = difflib.SequenceMatcher(None, [subtitles._plain(w) for w in shown], [subtitles._plain(w) for w in spoken],
                                  autojunk=False).get_opcodes()
    out, i = [], 0
    for c in ch:
        j = None
        for tag, i1, i2, j1, j2 in ops:
            if i1 <= i < i2:
                if tag == "equal":
                    j = j1 + (i - i1)
                elif j2 > j1:
                    part = sum(subtitles.spoken_len(w) for w in shown[i1:i]) / sum(subtitles.spoken_len(w) for w in shown[i1:i2])
                    j = min(j1 + int(round(part * (j2 - j1))), j2 - 1)
                break
        out.append(j)
        i += len(c)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("plan")
    ap.add_argument("--tts", required=True)
    ap.add_argument("--asr", required=True)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--lang", default="ko")
    ap.add_argument("--captions", default="", help="caption mode, as in render_lang_proto.py")
    a = ap.parse_args()
    lang.use(a.lang)
    subtitles.use_mode(a.captions)
    plan = planmod.resolve(planmod.load_raw(a.plan))
    for line in plan["script"]:
        line["say"] = speak.spoken(line["say"], a.lang)
    tts, rec = tts_for(a.tts), recogniser(Path(a.asr))
    made = [tts.synth_timed(line["say"], float(line.get("speed", 1.0)) * a.speed) for line in plan["script"]]
    clips, words = [c for c, _ in made], [w for _, w in made]
    tl = frames.timeline(plan, [len(c) / SR for c in clips], [subtitles.pauses(c, SR) for c in clips], words)
    errs, rows, said, missed = [], [], 0, 0
    for i, line in enumerate(plan["script"]):
        truth = true_word_starts(line["say"], heard(rec, clips[i]))
        times = subtitles.chunk_times(line["cap"], tl["durs"][i], tl["pauses"][i], line["say"], tl["words"][i])
        for (s, _, text), j in zip(times, chunk_word(line["cap"], line["say"], tl["durs"][i], tl["words"][i], tl["pauses"][i])):
            if j is None or truth[j] is None:
                missed += 1
                continue
            e = round((s - truth[j]) * 1000)
            errs.append(e)
            rows.append([line["id"], text, e])
        said += sum(t is not None for t in truth)
    e = np.abs(np.array(errs))
    print(json.dumps({"tts": a.tts, "speed": a.speed, "chunks_measured": len(errs), "chunks_unmatched": missed,
                      "median_abs_ms": int(np.median(e)), "p90_abs_ms": int(np.percentile(e, 90)), "max_abs_ms": int(e.max()),
                      "over_200ms": int((e > 200).sum()), "early_over_200ms": int(sum(x < -200 for x in errs)),
                      "rows": rows}, ensure_ascii=False))


if __name__ == "__main__":
    main()
