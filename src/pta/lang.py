"""Language bundles: everything the engine says or measures in one language, in one place.

One engine serves channels in different languages. What used to be English written into the code (the fonts, how
captions break, the money sign on a scene, the policy wording the reviewer looks for, how a script's length is
counted, the notices in a description) is read from the active bundle instead. English is the default and its values
are exactly the old constants: tests/test_lang_golden.py proves an English render is byte-identical.

A channel picks its bundle with OPS/config/lang.json: {"base": "ko"} plus any keys it overrides. Without that file the
channel is English. Fonts are engine assets (assets/fonts, each one in rights/ledger.json); a bundle names files only.
"""
from __future__ import annotations

import copy
import json
import re
from contextlib import contextmanager

EN: dict = {
    "code": "en",
    "fonts": {"Black": "InterDisplay-Black.otf", "Bold": "InterDisplay-Bold.otf", "SemiBold": "InterDisplay-SemiBold.otf",
              "Medium": "InterDisplay-Medium.otf"},
    "font_asset_ids": ["font:inter-display"],
    "caption": {
        "max_words": 3, "max_chars": 32,
        # a chunk ending on one of these reads as cut off (render/subtitles.py)
        "weak_hard": ["a", "an", "the", "every", "each", "its", "his", "her", "their", "your", "my", "our", "this", "that"],
        "weak_soft": ["of", "to", "in", "on", "at", "by", "for", "from", "with", "and", "or", "but", "than", "as", "is", "are",
                      "was", "were", "be", "per", "more", "less", "about"],
        "weak_suffix_hard": [], "weak_suffix_soft": [],
        "join_capitalised": True,  # "New | York": two capitalised words are one name
        # spoken length of a caption word: letters x char + 1 + digit per digit + "%" + currency sign
        "spoken": {"char": 1, "digit": 4, "percent": 7, "currency": 7},
        "plain": r"[^a-z0-9]",  # what is kept when caption words are matched to spoken words
    },
    "money": {"prefix": "$", "suffix": "", "fmt": "${:,.0f}", "bill_corner": "${}"},
    "text": {"share_of_pay": "{:.0f}% of pay", "wins": "WINS", "vs": "VS", "brand": "PRICE TAG ATLAS",
             "part": "PART {k} OF {n}"},
    "review": {
        "unit": "words",  # how a script's length is counted: words (split on spaces) or syllables (Hangul + digits)
        "length": {"short": [80, 150], "long": [1050, 1450], "long_L": [2100, 2500]},
        "word_re": r"[a-z']+|\d+",
        "banned": [r"in today'?s video", r"let'?s dive in", r"buckle up", r"without further ado", r"smash that",
                   r"you won'?t believe", r"\bshocking\b", r"\binsane\b", r"mind[- ]blowing", r"\bgame[- ]changer\b",
                   r"\bsecret (trick|hack)\b"],
        "advice": [r"\byou (should|need to|must|have to) (buy|sell|invest|move|quit|switch|refinance|save)\b",
                   r"\b(buy|sell|invest) now\b", r"\bguaranteed\b", r"\bget rich\b",
                   r"\b(best|top) (stock|stocks|crypto|investment)s?\b", r"\bi recommend\b",
                   r"\byou (should|need to|must|have to|ought to) (rent|lease|borrow|take out|apply for|negotiate|ask for|cancel|pay off|"
                   r"put|spend|stop)\b", r"\b(don'?t|do not|never) (buy|sell|invest|rent|lease|borrow|refinance)\b",
                   r"\b(risk[- ]free|can'?t lose|sure thing|passive income|financial freedom|get out of debt fast)\b",
                   r"\bwill (make|save|earn) you\b", r"\b(this|my) (strategy|system|method) (will|can) (make|save)\b",
                   r"\b(tax|legal|investment) (tip|hack|loophole)s?\b"],
        "anecdote": [r"\bmy (friend|cousin|neighbou?r|wife|husband|mom|dad|boss|coworker)\b",
                     r"\bi (once|remember|used to|personally)\b", r"\bwhen i was\b"],
    },
    "package": {"language": "en", "ai_disclosure": "Voice: AI-generated narration (synthetic voice, not a real person).",
                "not_advice": "For information and education only. Not financial advice."},
}

# Korean. Prototype values (2026-12-10): nothing here is a pre-registered threshold; the length band and the wording
# lists are first drafts to be checked against real Korean scripts before a Korean channel exists.
KO: dict = {
    "code": "ko",
    # NanumSquare_ac (NAVER, SIL OFL-1.1, Debian fonts-nanum-extra 20200506-1): ExtraBold stands in for Black.
    "fonts": {"Black": "NanumSquare_acEB.ttf", "Bold": "NanumSquare_acB.ttf", "SemiBold": "NanumSquare_acB.ttf",
              "Medium": "NanumSquare_acR.ttf"},
    "font_asset_ids": ["font:nanum-square-ac"],
    "caption": {
        "max_words": 2, "max_chars": 16,
        # determiners and counters that point at the next word
        "weak_hard": ["이", "그", "저", "매", "각", "약", "모든", "어느", "한", "두", "세", "네", "몇", "이런", "그런", "저런", "단"],
        "weak_soft": ["더", "덜", "가장", "제일", "아주", "꽤", "무려", "겨우", "또", "및"],
        # a word ending in the possessive 의 needs its noun; adnominal endings lean on the next word
        "weak_suffix_hard": ["의"], "weak_suffix_soft": ["던", "할", "될", "된", "는데"],
        "join_capitalised": False,
        # a Hangul syllable takes about as long to say as two English letters; digits are read as Sino-Korean numbers
        "spoken": {"char": 2, "digit": 3, "percent": 6, "currency": 2},
        "plain": r"[^a-z0-9가-힣]",
    },
    "money": {"prefix": "", "suffix": "원", "fmt": "{:,.0f}원", "bill_corner": "₩{}"},
    "text": {"share_of_pay": "월급의 {:.0f}%", "wins": "승", "vs": "VS", "brand": "PRICE TAG ATLAS",
             "part": "{n}부 중 {k}부"},
    "review": {
        "unit": "syllables",
        # about 6.5 syllables a second with pauses (measured on the stand-in voice; recheck on the real one)
        "length": {"short": [130, 390], "long": [2300, 3500], "long_L": [4600, 5800]},
        "word_re": r"[가-힣]+|[a-z']+|\d+",
        "banned": [r"오늘 영상에서는", r"바로 시작해 ?보겠", r"끝까지 보시면", r"충격", r"경악", r"역대급", r"미쳤", r"소름",
                   r"꿀팁", r"이것만 알면", r"모르면 손해", r"구독(과|,)? ?좋아요"],
        "advice": [r"지금 (당장 )?(사|파|투자하|매수하|매도하)(세요|셔야|야 ?합니다)", r"무조건", r"원금 ?보장", r"보장(합니다|된다|돼요)",
                   r"확실한 수익", r"부자 ?(되|만들)", r"추천(합니다|드립니다|해요)", r"(대출|갈아타기|이사|해지)(를|하)? ?(하|받)?으?세요",
                   r"(사|팔|투자하|빌리)지 마세요", r"(이|제) (전략|방법)(이|으로) (돈을 )?(벌|모으)", r"절세 ?(꿀팁|비법)",
                   r"손해 ?(안|없)", r"수익 ?(보장|확정)"],
        "anecdote": [r"(제|내) (친구|지인|사촌|이웃|아내|남편|엄마|아빠|어머니|아버지|상사|동료)", r"제가 (예전에|직접|한때|한번)",
                     r"저는 (예전에|한때)", r"제가 .{0,6}(때|시절)"],
    },
    "package": {"language": "ko", "ai_disclosure": "음성: AI가 만든 합성 음성입니다(실제 사람의 목소리가 아닙니다).",
                "not_advice": "정보·교육 목적의 영상이며 투자 권유가 아닙니다."},
}

BUILTIN = {"en": EN, "ko": KO}
_active: dict | None = None


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def bundle(code_or_cfg: str | dict) -> dict:
    """The full bundle for a code ("ko") or a channel config ({"base": "ko", ...overrides})."""
    if isinstance(code_or_cfg, str):
        return copy.deepcopy(BUILTIN[code_or_cfg])
    cfg = {k: v for k, v in code_or_cfg.items() if not k.startswith("_")}
    return _merge(BUILTIN[cfg.pop("base", "en")], cfg)


def _from_ops() -> dict:
    from .core import config
    p = config.OPS / "config" / "lang.json"
    return bundle(json.loads(p.read_text())) if p.exists() else bundle("en")


def get() -> dict:
    global _active
    if _active is None:
        _active = _from_ops()
    return _active


def _clear_caches() -> None:
    from .render import style, subtitles
    style.font.cache_clear()
    subtitles._times.cache_clear()
    subtitles._lang_sets.cache_clear()


def use(code_or_cfg: str | dict | None) -> None:
    """Switch the active bundle (None: back to the channel's own). Rendering in worker processes needs the fork start
    method, or the switch made again in each worker."""
    global _active
    _active = None if code_or_cfg is None else bundle(code_or_cfg)
    _clear_caches()


@contextmanager
def using(code_or_cfg: str | dict):
    prev = _active
    use(code_or_cfg)
    try:
        yield get()
    finally:
        globals()["_active"] = prev
        _clear_caches()


_SYL = re.compile(r"[가-힣0-9]")


def script_length(say_lines: list[str]) -> int:
    """A script's length in the bundle's unit: spoken words, or Hangul syllables and digits."""
    if get()["review"]["unit"] == "syllables":
        return sum(len(_SYL.findall(s)) for s in say_lines)
    return sum(len(s.split()) for s in say_lines)


def money(v) -> str:
    m = get()["money"]
    return f"{m['prefix']}{v}{m['suffix']}"
