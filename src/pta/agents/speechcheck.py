"""Video analysis, stage P2: speech-to-text round trip on voice.wav. SHADOW ONLY (item `pronunciation_roundtrip`).

The script (`say` of every line) is the independent truth. The transcript is NOT: it is a second reading that can be wrong
too, so a difference is a *candidate* ("the voice said something else than the script, or the recognizer misheard"), never
a verdict. Nothing here changes a review result.

Backend: faster-whisper `base.en` int8 on CPU (optional; without it the item is NA with that reason). Nothing is downloaded
or installed by this module.
"""
from __future__ import annotations

import difflib
import re
from pathlib import Path

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
# words whose change matters for this channel (numbers, units, negation); other differences are recorded as minor
CRITICAL = set(ONES) | set(t for t in TENS if t != "_") | set(
    "hundred thousand million billion point percent dollars euros pounds month year week hour not no never nothing didn't doesn't don't won't can't isn't wasn't".split())


def _below_1000(n: int) -> list[str]:
    out = []
    if n >= 100:
        out += [ONES[n // 100], "hundred"]
        n %= 100
    if n >= 20:
        out.append(TENS[n // 10])
        n %= 10
        if n:
            out.append(ONES[n])
    elif n or not out:
        out.append(ONES[n])
    return out


def cardinal(n: int) -> list[str]:
    if n < 1000:
        return _below_1000(n)
    out = []
    for size, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if n >= size:
            out += _below_1000(n // size) + [name]
            n %= size
    if n:
        out += _below_1000(n)
    return out


def year(n: int) -> list[str]:
    """1970 -> nineteen seventy, 2020 -> twenty twenty, 2009 -> two thousand nine, 1905 -> nineteen oh five."""
    if n % 1000 == 0 or 2000 <= n <= 2009:
        return cardinal(n)
    hi, lo = divmod(n, 100)
    return cardinal(hi) + (["oh", ONES[lo]] if lo < 10 else (cardinal(lo) if lo else ["hundred"]))


_NUM = re.compile(r"\$?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?s?")


def _spell(m: re.Match) -> str:
    t = m.group(0)
    plural = t.endswith("s")
    t = t.rstrip("s")
    cur, pc = t.startswith("$"), t.endswith("%")
    raw = t.strip("$%")
    digits = raw.replace(",", "")
    if "." in digits:
        a, b = digits.split(".")
        words = cardinal(int(a or 0)) + ["point"] + [ONES[int(c)] for c in b]
    else:
        n = int(digits)
        words = year(n) if (1100 <= n <= 2099 and "," not in raw and not cur and not pc) else cardinal(n)
    if plural and words:
        w = words[-1]
        words[-1] = w[:-1] + "ies" if w.endswith("y") else w + "s"
    return " " + " ".join(words) + (" dollars" if cur else "") + (" percent" if pc else "") + " "


def norm(text: str) -> list[str]:
    """Words as they are said: digits spelled out, case/punctuation gone, 'bucks' = 'dollars', filler 'and' dropped."""
    s = text.replace("’", "'")
    s = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", s)  # sound tags the recognizer invents ([BUZZER], (music))
    s = _NUM.sub(_spell, s)
    s = re.sub(r"[^a-z' ]", " ", s.lower().replace("-", " "))
    w = ["dollars" if x in ("bucks", "buck", "dollar") else x for x in s.split() if x != "and"]
    s = " ".join(w).replace("a hundred", "one hundred").replace("a thousand", "one thousand").replace("per cent", "percent")
    s = re.sub(r"ty s\b", "ties", s).replace("thousand s", "thousands")
    return s.split()


def proper_nouns(lines: list[str]) -> set[str]:
    """Words the script capitalizes mid-sentence (cities, agencies, names): a changed one is as serious as a changed number."""
    out = set()
    for ln in lines:
        for k, w in enumerate(re.findall(r"[A-Za-z][A-Za-z']*", ln)):
            if k and w[0].isupper() and w != "I":
                out |= set(norm(w))
    return out


_FRAGMENT = re.compile(r"^(?:[,.]\d|%)")


def glue_fragments(heard: list[tuple[str, float, float]]) -> list[tuple[str, float, float]]:
    """faster-whisper splits numbers into pieces ("$2", ",100"; "2", ".7%,"; "0", ".4", "%"). Put a piece that begins with
    ',digit', '.digit' or '%' back onto the word before it, so "$2,100" and "2.7%," are one word again."""
    out: list[tuple[str, float, float]] = []
    for w, a, b in heard:
        if out and _FRAGMENT.match(w):
            pw, pa, _ = out[-1]
            out[-1] = (pw + w, pa, b)
        else:
            out.append((w, a, b))
    return out


TAIL_SLACK_S = 0.15


def compare(lines: list[str], heard: list[tuple[str, float, float]], speech_end: float | None = None) -> dict:
    """lines: the `say` text of each script line. heard: (word, start, end) of the recognizer, seconds in voice.wav.
    speech_end: when the voice really stops in the file (last loud sample, seconds). A difference that only ADDS heard words after
    that moment is marked kind="tail_suspect" (the recognizer talking over silence). It is a label only: the difference stays in
    the list, keeps its `critical` flag (numbers, units, negation still count), and nothing is deleted or treated as normal.
    Returns {diffs: [{line, t, t_end, expected, heard, critical, kind}], expected_words, heard_words}."""
    exp, line_of = [], []
    for i, ln in enumerate(lines):
        w = norm(ln)
        exp += w
        line_of += [i] * len(w)
    got, when = [], []
    for word, a, b in glue_fragments(heard):
        for t in norm(word):
            got.append(t)
            when.append((a, b))
    crit = CRITICAL | proper_nouns(lines)
    diffs = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, exp, got, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        e, h = exp[i1:i2], got[j1:j2]
        if j1 < j2:
            t, t_end = when[j1][0], when[j2 - 1][1]
        elif got:  # words the voice skipped: stand where the neighbours are
            k = min(max(j1, 1), len(got)) - 1
            t, t_end = when[k][1], when[min(k + 1, len(got) - 1)][0]
        else:
            t, t_end = 0.0, 0.0
        diffs.append({"line": line_of[i1] if i1 < len(line_of) else (line_of[-1] if line_of else 0), "t": round(t, 2), "t_end": round(max(t, t_end), 2),
                      "expected": " ".join(e), "heard": " ".join(h), "critical": bool(set(e + h) & crit),
                      "kind": "tail_suspect" if (speech_end is not None and not e and t >= speech_end - TAIL_SLACK_S) else "other"})
    return {"diffs": diffs, "expected_words": len(exp), "heard_words": len(got)}


MODEL_DIRNAME = "whisper-base.en"


def model_path(model_dir: str | Path | None = None) -> Path:
    from ..core import config
    return Path(model_dir or config.MODEL_DIR) / MODEL_DIRNAME


def speech_end_of(wav: Path, floor: float = 0.02) -> float | None:
    """Seconds at which the last sample louder than `floor` ends (the real end of the voice), or None for a silent file."""
    import soundfile as sf
    x, sr = sf.read(str(wav), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    loud = (abs(x) > floor).nonzero()[0]
    return float(loud[-1] + 1) / sr if len(loud) else None


def transcribe(wav: Path, model_dir: str | Path | None = None) -> list[tuple[str, float, float]]:
    """faster-whisper base.en int8, CPU, from the local model folder only (scripts/get_whisper.sh puts it there; this never
    downloads). ImportError: package missing. FileNotFoundError: model folder missing. Either way the caller records NA."""
    from faster_whisper import WhisperModel  # optional dependency
    path = model_path(model_dir)
    if not (path / "model.bin").is_file():
        raise FileNotFoundError(f"{path}/model.bin")
    model = WhisperModel(str(path), device="cpu", compute_type="int8")
    segs, _ = model.transcribe(str(wav), language="en", word_timestamps=True, beam_size=5, condition_on_previous_text=False)
    return [(w.word.strip(), float(w.start), float(w.end)) for s in segs for w in (s.words or [])]
