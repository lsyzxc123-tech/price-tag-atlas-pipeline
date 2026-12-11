"""Number speech rule n1 (owner GO 2026-12-11): a whole number of four or more digits is spoken as a full English number.

Why: "forty two sixty four" for $4,264 is read as 42.64 by listeners and by the recognizer alike (s014, 2026-12-10). The voice
is told what to say by `say`; the screen shows `cap`; the data is the plan's data points. This rule touches `say` only.

What it does, per script line, using the digits in `cap` as the truth about which number is meant:
- a whole number N of four or more digits in `cap` (with commas or plain, with or without $) that `say` reads in pairs
  ("forty two sixty four", "twelve oh five", "forty two hundred") is spoken in full ("four thousand two hundred sixty four");
- years (1100-2099 written without comma, $ or %), decimals, percentages, amounts with cents and identifiers (ZIP codes,
  account numbers, anything after "code", "id", "no.", "#", seven or more plain digits) keep the reading they have;
- nothing else in the sentence is touched, `cap` and the data points are never written, and a replacement is kept only if
  reading the new words back gives N again. Otherwise the line stays as it was and the reason is returned.

Off unless OPS/config/number_speech.json says mode on; a plan made under it is stamped (`plan["number_speech"]`).
"""
from __future__ import annotations

import json
import re

from ..core import config

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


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


VERSION = "n1"
PATH = config.OPS / "config" / "number_speech.json"
DEFAULT = {"mode": "off", "version": VERSION, "from": None, **config.sample_config("number_speech")}

_NUM_CAP = re.compile(r"(?P<cur>\$)?(?P<int>\d{1,3}(?:,\d{3})+|\d+)(?P<dec>\.\d+)?(?P<pct>%)?")
_ID_WORDS = re.compile(r"(zip|code|id|no\.?|number|account|phone|#)\s*$", re.I)
_WORDS = {w: i for i, w in enumerate(ONES)}
_WORDS.update({t: 10 * i for i, t in enumerate(TENS) if t != "_"})
_SCALE = {"hundred": 100, "thousand": 1000, "million": 10**6, "billion": 10**9}


def settings(now=None, path=None) -> dict:
    import datetime as dt
    try:
        s = {**DEFAULT, **json.loads((path or PATH).read_text())}
    except FileNotFoundError:
        s = dict(DEFAULT)
    now = now or dt.datetime.now(dt.timezone.utc)
    start = dt.datetime.fromisoformat(s["from"]) if s.get("from") else None
    s["active"] = bool(s["mode"] == "on" and (start is None or now >= start))
    return s


def _group(tokens: list[str]) -> int | None:
    """0-999 as English says it: [X hundred] [tens [ones] | teen/ones]. Anything out of order ("forty two sixty") is None."""
    i, n = 0, 0
    if len(tokens) >= 2 and tokens[1] == "hundred" and tokens[0] in _WORDS and 1 <= _WORDS[tokens[0]] <= 9:
        n, i = _WORDS[tokens[0]] * 100, 2
    rest = tokens[i:]
    if not rest:
        return n if i else None
    if len(rest) == 1 and rest[0] in _WORDS:
        return n + _WORDS[rest[0]]
    if len(rest) == 2 and rest[0] in _WORDS and 20 <= _WORDS[rest[0]] <= 90 and rest[1] in _WORDS and 1 <= _WORDS[rest[1]] <= 9:
        return n + _WORDS[rest[0]] + _WORDS[rest[1]]
    return None


def to_int(tokens: list[str]) -> int | None:
    """Value of a standard English whole number ("four thousand two hundred sixty four"), None if it is not one."""
    total, cur, last = 0, [], None
    for t in tokens:
        if t in ("thousand", "million", "billion"):
            g = _group(cur)
            if g is None or g == 0 or (last is not None and _SCALE[t] >= last):
                return None
            total += g * _SCALE[t]
            last, cur = _SCALE[t], []
        else:
            cur.append(t)
    if cur:
        g = _group(cur)
        if g is None:
            return None
        total += g
    elif last is None:
        return None
    return total


def digit_string(tokens: list[str]) -> str | None:
    """The digits a run of number words stands for, so two readings of the same digits can be told from two different numbers:
    "four thousand two hundred sixty four" -> 4264, "forty two sixty four" -> 4264 (read in pairs), "forty two point six four" -> 4264
    (the decimal point is dropped on purpose). None when the words are not a number."""
    if "point" in tokens:
        k = tokens.index("point")
        left, right = to_int(tokens[:k]), tokens[k + 1:]
        return f"{left}{''.join(str(_WORDS[t]) for t in right)}" if left is not None and right and all(t in ONES[:10] for t in right) else None
    n = to_int(tokens)
    if n is not None:
        return str(n)
    for k in range(1, len(tokens)):
        a, b = to_int(tokens[:k]), to_int(tokens[k:])
        if a is not None and b is not None and 10 <= a <= 99 and 10 <= b <= 99:
            return f"{a}{b}"
    if len(tokens) >= 2 and tokens[-1] == "hundred":  # forty two hundred
        a = to_int(tokens[:-1])
        if a is not None and 10 <= a <= 99:
            return f"{a}00"
    for k in range(1, len(tokens) - 1):  # twelve oh five
        a, b = to_int(tokens[:k]), to_int(tokens[k + 1:])
        if tokens[k] == "oh" and a is not None and b is not None and 10 <= a <= 99 and 1 <= b <= 9:
            return f"{a}0{b}"
    return None


def is_pair_reading(tokens: list[str]) -> bool:
    """True when the words are a number read in pairs ("forty two sixty four") and not a standard whole number."""
    return to_int(tokens) is None and digit_string(tokens) is not None and "point" not in tokens


def pair_reading(n: int) -> list[str] | None:
    """How 1000-9999 sounds when read in pairs: 4264 -> forty two sixty four, 1205 -> twelve oh five, 4200 -> forty two hundred."""
    if not 1000 <= n <= 9999:
        return None
    hi, lo = divmod(n, 100)
    if hi < 10:
        return None
    head = cardinal(hi)
    if lo == 0:
        return head + ["hundred"]
    return head + (["oh", ONES[lo]] if lo < 10 else cardinal(lo))


def _clean(word: str) -> str:
    return re.sub(r"[^a-z']", "", word.lower().replace("-", " "))


def _kind(cap: str, m: re.Match) -> str:
    """integer | year | decimal | percent | id for a number found in `cap`."""
    raw = m.group("int")
    if m.group("dec"):
        return "decimal"
    if m.group("pct"):
        return "percent"
    if _ID_WORDS.search(cap[: m.start()]) or (len(raw) >= 7 and "," not in raw):
        return "id"
    n = int(raw.replace(",", ""))
    if "," not in raw and not m.group("cur") and 1100 <= n <= 2099:
        return "year"
    return "integer"


def rewrite_line(say: str, cap: str) -> tuple[str, list[dict]]:
    """(new say, notes). notes: one per whole number of 4+ digits in cap: type, old words, new words, ok/skipped and why."""
    notes: list[dict] = []
    words = say.split()
    plain = [_clean(w) for w in words]
    new_say = say
    for m in _NUM_CAP.finditer(cap):
        kind = _kind(cap, m)
        n = int(m.group("int").replace(",", ""))
        if kind != "integer" or n < 1000:
            continue
        full = cardinal(n)
        pair = pair_reading(n)
        note = {"n": n, "type": kind, "full": " ".join(full)}
        view = [(i, t) for i, t in enumerate(plain) if t and t != "and"]  # "and" is no part of the number
        toks = [t for _, t in view]

        def find(seq):
            return next((k for k in range(len(toks)) if seq and toks[k:k + len(seq)] == seq), None)
        if find(full) is not None:
            notes.append({**note, "status": "already full"})
            continue
        k = find(pair) if pair else None
        if k is None:
            notes.append({**note, "status": "skipped: said another way, not a pair reading"})
            continue
        if to_int(full) != n:  # reading the new words back must give the number in the caption
            notes.append({**note, "status": "skipped: read-back differs"})
            continue
        first, last = view[k][0], view[k + len(pair) - 1][0]
        old = words[first:last + 1]
        tail = re.search(r"[^A-Za-z]*$", old[-1]).group(0)  # punctuation after the last old word goes after the last new one
        repl = list(full)
        if old[0][:1].isupper():
            repl[0] = repl[0].capitalize()
        repl[-1] += tail
        words = words[:first] + repl + words[last + 1:]
        plain = [_clean(w) for w in words]
        new_say = " ".join(words)
        notes.append({**note, "status": "rewritten", "old": " ".join(old), "new": " ".join(repl)})
    return new_say, notes


def apply(plan: dict, settings_: dict | None = None) -> tuple[dict, list[dict]]:
    """Plan with `say` rewritten where the rule applies, plus the notes. Idempotent. A plan is returned unchanged when the
    rule is off. `cap` and the data points are never written (checked)."""
    s = settings_ or settings()
    if not s["active"]:
        return plan, []
    out = json.loads(json.dumps(plan))
    log: list[dict] = []
    for i, line in enumerate(out["script"]):
        new, notes = rewrite_line(line["say"], line.get("cap", ""))
        if new != line["say"]:
            line["say"] = new
        log += [{"line": line.get("id", i), **n} for n in notes]
    assert [ln.get("cap") for ln in out["script"]] == [ln.get("cap") for ln in plan["script"]], "cap must not change"
    assert out["data_points"] == plan["data_points"], "data points must not change"
    out["number_speech"] = s["version"]
    return out, log
