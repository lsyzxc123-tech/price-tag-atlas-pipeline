"""Narration reading rules: how numbers, units and signs are said, kept apart from how captions write them.

A caption writes "12%p" or "10,400원"; a voice reading that literally sounds like a form being read out ("십이
퍼센트포인트"). The narration line (`say`) may use the caption's own digits and signs; `spoken(text, code)` turns them
into words the way a person says them, before the text goes to the voice.

Korean (prototype, 2026-12-10):
- money: 8,000원 -> 팔천 원, 10,400원 -> 만 사백 원, 228,800원 -> 이십이만 팔천팔백 원 (Sino-Korean, groups of 10^4,
  a leading 일 dropped before 십/백/천/만)
- 30% -> 삼십 퍼센트; 12%p -> 십이 포인트 (people say "포인트", not "퍼센트포인트")
- years: 2020년 -> 이천이십 년; counts with native counters are left to the writer (스물두 번)
- other digits -> Sino-Korean reading
English: Kokoro reads digits, "$" and "%" itself; only "pts" and "%p" are expanded.
"""
from __future__ import annotations

import re

_DIG = "영일이삼사오육칠팔구"
_SMALL = [(1000, "천"), (100, "백"), (10, "십")]
_BIG = [(10 ** 12, "조"), (10 ** 8, "억"), (10 ** 4, "만")]


def _under_10000(n: int) -> str:
    out = ""
    for v, name in _SMALL:
        d, n = divmod(n, v)
        if d:
            out += ("" if d == 1 else _DIG[d]) + name
    return out + (_DIG[n] if n else "")


def ko_number(n: int) -> str:
    """Sino-Korean reading of a whole number: 10400 -> 만 사백, 228800 -> 이십이만 팔천팔백."""
    if n == 0:
        return "영"
    parts = []
    for v, name in _BIG:
        d, n = divmod(n, v)
        if d:
            parts.append(("" if d == 1 and name == "만" else _under_10000(d)) + name)
    if n:
        parts.append(_under_10000(n))
    return " ".join(parts)


def _ko_decimal(s: str) -> str:
    whole, _, frac = s.partition(".")
    out = ko_number(int(whole))
    return out + (" 점 " + "".join(_DIG[int(c)] for c in frac) if frac else "")


_NUM = r"(\d[\d,]*(?:\.\d+)?)"


def spoken(text: str, code: str) -> str:
    if code == "ko":
        def num(m: re.Match) -> str:
            return _ko_decimal(m.group(1).replace(",", ""))
        text = re.sub(_NUM + r"\s*%p", lambda m: num(m) + " 포인트", text)
        text = re.sub(_NUM + r"\s*%", lambda m: num(m) + " 퍼센트", text)
        text = re.sub(_NUM + r"\s*원", lambda m: num(m) + " 원", text)
        text = re.sub(_NUM + r"\s*년", lambda m: num(m) + " 년", text)
        return re.sub(_NUM, num, text)
    text = re.sub(_NUM + r"\s*%p", lambda m: m.group(1) + " points", text)
    return re.sub(_NUM + r"\s*pts\b", lambda m: m.group(1) + " points", text)
