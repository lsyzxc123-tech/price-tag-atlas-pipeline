"""Narration reading rules: how numbers, units and signs are said, kept apart from how captions write them.

A caption writes "12%p" or "10,400원"; a voice reading that literally sounds like a form being read out ("십이
퍼센트포인트"). The narration line (`say`) may use the caption's own digits and signs; `spoken(text, code)` turns them
into words the way a person says them, before the text goes to the voice.

Korean (prototype, 2026-12-10):
- money: 8,000원 -> 팔천 원, 10,400원 -> 만 사백 원, 228,800원 -> 이십이만 팔천팔백 원 (Sino-Korean, groups of 10^4,
  a leading 일 dropped before 십/백/천/만)
- 30% -> 삼십 퍼센트; 12%p -> 십이 포인트 (people say "포인트", not "퍼센트포인트")
- years: 2020년 -> 이천이십 년; months 6월 -> 유월, 10월 -> 시월
- counters said with native numbers below 100: 5명 -> 다섯 명, 22번 -> 스물두 번, 20살 -> 스무 살, 2번째 -> 두 번째
  (Sino-Korean kept for 개월·개국 and for labels like 1번 출구); -3% -> 마이너스 삼 퍼센트; 3~5% -> 삼에서 오 퍼센트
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


# Counters read with native Korean numbers (다섯 명, 두 시간, 스무 살) up to 99; from 100 on, Sino-Korean (백 명).
# "개월", "번지" and the like are Sino-Korean and are kept out by the lookahead.
_NATIVE_COUNTERS = ("명", "개", "번", "시간", "시", "살", "달", "마리", "잔", "그릇", "끼", "가지", "군데", "곳", "권", "장", "대", "벌", "켤레")
_NATIVE_ONES = ["", "한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉"]
_NATIVE_TENS = ["", "열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔"]
_ACRONYMS = {"OECD": "오이시디", "GDP": "지디피", "CPI": "씨피아이", "IMF": "아이엠에프"}  # said letter by letter
_MONTHS = {6: "유", 10: "시"}  # the two months said differently from their digits


def ko_native(n: int) -> str:
    """Native Korean number before a counter: 1 -> 한, 20 -> 스무, 22 -> 스물두 (1..99)."""
    if n == 20:
        return "스무"
    return _NATIVE_TENS[n // 10] + _NATIVE_ONES[n % 10]


def spoken(text: str, code: str) -> str:
    if code == "ko":
        def num(m: re.Match) -> str:
            return _ko_decimal(m.group(1).replace(",", ""))
        def signed(m: re.Match) -> str:  # "-3%" / "−3%" said "마이너스 삼 퍼센트"; a hyphen between words is left alone
            return "마이너스 "
        text = re.sub(r"(?:(?<=\s)|^)[-−](?=\d)", signed, text)
        text = re.sub(_NUM + r"\s*[~∼]\s*(?=\d)", lambda m: num(m) + "에서 ", text)  # 3~5% -> 삼에서 오 퍼센트
        for k, v in _ACRONYMS.items():
            text = re.sub(rf"(?<![A-Za-z]){k}(?![A-Za-z])", v, text)
        text = re.sub(_NUM + r"\s*kg(?![A-Za-z])", lambda m: num(m) + " 킬로그램", text)  # "20kg이": 킬로그램 keeps the particle right
        text = re.sub(_NUM + r"\s*km(?![A-Za-z])", lambda m: num(m) + " 킬로미터", text)
        text = re.sub(r"(?<![\d.,])1\s*만", "만", text)  # 1만 원 -> 만 원 (no 일 before 만)
        text = re.sub(_NUM + r"\s*%p", lambda m: num(m) + " 포인트", text)
        text = re.sub(_NUM + r"\s*%", lambda m: num(m) + " 퍼센트", text)
        text = re.sub(_NUM + r"\s*원", lambda m: num(m) + " 원", text)
        text = re.sub(_NUM + r"\s*년", lambda m: num(m) + " 년", text)
        text = re.sub(r"(\d{1,2})\s*월(?!급)", lambda m: _MONTHS.get(int(m.group(1)), ko_number(int(m.group(1)))) + "월", text)

        def native(m: re.Match) -> str:
            n = m.group(1).replace(",", "")
            if "." in n or not 0 < int(n) < 100:
                return _ko_decimal(n) + " " + m.group(2)
            return ko_native(int(n)) + " " + m.group(2)
        counters = "|".join(sorted(_NATIVE_COUNTERS, key=len, reverse=True))
        text = re.sub(_NUM + r"\s*(" + counters + r")(?!월|지|째|호|층|국)(?!\s*(?:출구|버스|국도|게이트|홈|선\b|타자))", native, text)
        text = re.sub(r"(\d+)\s*번째", lambda m: ("첫" if m.group(1) == "1" else ko_native(int(m.group(1)))) + " 번째"
                      if int(m.group(1)) < 100 else ko_number(int(m.group(1))) + " 번째", text)
        return re.sub(_NUM, num, text)
    text = re.sub(_NUM + r"\s*%p", lambda m: m.group(1) + " points", text)
    return re.sub(_NUM + r"\s*pts\b", lambda m: m.group(1) + " points", text)
