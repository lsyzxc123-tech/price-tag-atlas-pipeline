"""Pop captions: 2-3 word chunks timed inside each narration line, numbers in the accent colour."""
from __future__ import annotations

import difflib
import re
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from .. import lang
from . import style
from .style import CREAM, INK, RED, SHADOW, ease, font, lerp


# Where a caption chunk breaks (preset 10). Chunks used to close every third word, so they ended mid-phrase ("Every
# $100 a" / "in the New" / "York metro area"). Now each run of words between punctuation is split into chunks of at
# most CAPTION_MAX_WORDS so that, as far as possible, no chunk ends on a word that needs the next one ("a", "the",
# "of"), no name like "New York" is cut in two, and one-word chunks are rare. Timing still follows the spoken words.
# A chunk ending on a word that points at the next one reads as cut off. Articles and possessives cost the most.
# The word lists live in the language bundle (lang.py); these are the English ones, kept for callers and tests.
WEAK_HARD = set(lang.EN["caption"]["weak_hard"])
WEAK_SOFT = set(lang.EN["caption"]["weak_soft"])


@lru_cache(maxsize=1)
def _lang_sets() -> tuple:
    c = lang.get()["caption"]
    return (set(c["weak_hard"]), set(c["weak_soft"]), tuple(c["weak_suffix_hard"]), tuple(c["weak_suffix_soft"]),
            c["join_capitalised"], c["max_words"], c["spoken"], re.compile(c["plain"]), lang.get()["money"]["prefix"])


def _break_cost(words: list[str], k: int) -> float:
    """Cost of a chunk boundary after words[k-1] (k < len(words))."""
    hard, soft, sfx_hard, sfx_soft, join_caps = _lang_sets()[:5]
    a, b = words[k - 1], words[k]
    al = a.lower().rstrip(".,?!:;")
    cost = 3.0 if a.lower() in hard else 1.5 if a.lower() in soft else 0.0
    if not cost and sfx_hard and al.endswith(sfx_hard):
        cost = 3.0
    elif not cost and sfx_soft and al.endswith(sfx_soft):
        cost = 1.5
    if join_caps and a[:1].isupper() and b[:1].isupper() and k > 1:  # "New | York": one name (a sentence start is not)
        cost += 4.0
    return cost


def _split(words: list[str]) -> list[list[str]]:
    n, m = len(words), _lang_sets()[5]
    best = [0.0] + [float("inf")] * n
    back_at = [0] * (n + 1)
    for e in range(1, n + 1):
        for size in range(1, min(m, e) + 1):
            s = e - size
            alone = 0.4 if is_key(words[s]) else 3.5  # a number on its own is a punch, any other lone word a stutter
            c = best[s] + {1: alone, 2: 0.4}.get(size, 0.0) + (_break_cost(words, e) if e < n else 0.0)
            if c < best[e] - 1e-9:
                best[e], back_at[e] = c, s
    out, e = [], n
    while e:
        out.append(words[back_at[e]:e])
        e = back_at[e]
    return out[::-1]


def chunks(cap: str) -> list[list[str]]:
    out, cur = [], []
    for w in cap.split():
        cur.append(w)
        if w[-1] in ".?!,:;":
            out += _split(cur)
            cur = []
    if cur:
        out += _split(cur)
    return out


PAUSE_MIN = 0.12   # a silence this long inside a narration clip counts as a pause
PAUSE_LEVEL = 0.01
BLIP_MAX = 0.05    # sound shorter than this between two silences is a click, not a word
PUNCT_REACH = 0.7  # a breath belongs to the comma or full stop expected within this many spoken seconds of it
PLAIN_REACH = 0.3  # with no punctuation in reach, to the chunk change expected this close to it
STOP_MAX = 0.2     # "tax", "report", "paychecks": the voice closes for the last consonant (a silence up to this long),
                   # releases it (a sound up to this long), and only then breathes


def pauses(clip: np.ndarray, sr: int) -> list[list[float]]:
    """[start, end] seconds of every silence inside a narration clip (not the lead-in or the tail)."""
    win = max(1, sr // 100)
    loud = np.convolve(np.abs(clip), np.ones(win) / win, "same") > PAUSE_LEVEL
    idx = np.flatnonzero(loud)
    if len(idx) == 0:
        return []
    first, last = int(idx[0]), int(idx[-1])
    edges = np.flatnonzero(np.diff(loud[first:last + 1].astype(np.int8))) + first + 1  # quiet, loud, quiet, ... starts
    runs = [[int(a), int(b)] for a, b in zip(edges[::2], edges[1::2])]                  # [start, end) of each quiet run
    merged: list[list[int]] = []
    for a, b in runs:
        # A click between two silences is not speech. Left in, it splits one breath in two and a caption can be
        # timed onto the click, which the reviewer measures as a caption with silence under it.
        if merged and a - merged[-1][1] < BLIP_MAX * sr and a - merged[-1][1] < min(b - a, merged[-1][1] - merged[-1][0]):
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [[round(a / sr, 3), round(b / sr, 3)] for a, b in merged if (b - a) / sr >= PAUSE_MIN]


def spoken_len(word: str) -> int:
    """Rough length of a caption word as it is spoken. Captions write numbers as digits and the voice says them as
    words ("17%" is "seventeen percent"), so a digit, "%" and "$" each stand for several letters. Counting "17%" as
    three letters put the breath after it on the wrong chunk (l003, 2026-12-01)."""
    sp, cur = _lang_sets()[6], lang.get()["money"]
    sign = cur["prefix"] or cur["suffix"]
    return (sp["char"] * len(word) + 1 + sp["digit"] * sum(c.isdigit() for c in word) + sp["percent"] * ("%" in word)
            + sp["currency"] * (bool(sign) and sign in word))


SNAP = 0.12       # a word that starts this soon after a breath starts with the voice coming back
MIN_SHOWN = 0.08  # a chunk shorter than this means the word times and the caption disagree


def _plain(word: str) -> str:
    return _lang_sets()[7].sub("", word.lower())


def word_times(cap: str, dur: float, say: str, words: list[float], gaps: list | None = None) -> list[tuple[float, float, str]] | None:
    """(start, end, text) per chunk from the measured start of every spoken word (`words`, one per word of `say`).
    A chunk comes up when its first word starts and stays until the next one does. The caption writes numbers
    as digits where the voice says words ("$17" for "seventeen dollars"), so caption words are matched to spoken
    words first. Returns None when the two cannot be matched; the caller then estimates."""
    spoken = say.split()
    if not words or len(words) != len(spoken):
        return None
    ch = chunks(cap)
    shown = [w for c in ch for w in c]
    ops = difflib.SequenceMatcher(None, [_plain(w) for w in shown], [_plain(w) for w in spoken], autojunk=False).get_opcodes()

    def said_at(i: int) -> int | None:  # the spoken word that caption word i starts on
        for tag, i1, i2, j1, j2 in ops:
            if i1 <= i < i2:
                if tag == "equal":
                    return j1 + (i - i1)
                if j2 == j1:  # shown, never said: the next spoken word
                    return j1 if j1 < len(spoken) else None
                part = sum(spoken_len(w) for w in shown[i1:i]) / sum(spoken_len(w) for w in shown[i1:i2])
                return min(j1 + int(round(part * (j2 - j1))), j2 - 1)
        return None

    starts, i = [0.0], len(ch[0])
    for c in ch[1:]:
        j = said_at(i)
        if j is None:
            return None
        t = float(words[j])
        for a, b in gaps or []:
            if a <= t <= b + SNAP:
                # A word cannot start in a silence. Timed just into one, it was said right before it (the model
                # counts the pause as part of the word before, l002 "next to | it."); otherwise it starts
                # as the voice comes back.
                t = float(b) if t - a >= b - t else max(float(a) - SNAP, starts[-1] + MIN_SHOWN)
        starts.append(t)
        i += len(c)
    ends = starts[1:] + [float(dur)]
    if any(e - s < MIN_SHOWN for s, e in zip(starts, ends)):
        return None
    return [(s, e, " ".join(c)) for s, e, c in zip(starts, ends, ch)]


def chunk_times(cap: str, dur: float, gaps: list | None = None, say: str | None = None,
                words: list | None = None) -> list[tuple[float, float, str]]:
    """(start, end, text) per chunk, relative to the line start. With the measured word starts of the line
    (`say` and `words`) each chunk is put on its own words; without them the times are estimated, see `_estimate`."""
    return list(_times(cap, float(dur), tuple(tuple(g) for g in gaps) if gaps else None, say, tuple(words) if words else None))


@lru_cache(maxsize=512)  # the renderer asks again for every frame of a line
def _times(cap: str, dur: float, gaps: tuple | None, say: str | None, words: tuple | None) -> tuple:
    if say and words:
        t = word_times(cap, dur, say, list(words), [list(g) for g in gaps or ()])
        if t is not None:
            return tuple(t)
    return tuple(_estimate(cap, dur, [list(g) for g in gaps] if gaps else None))


def _estimate(cap: str, dur: float, gaps: list | None = None) -> list[tuple[float, float, str]]:
    """(start, end, text) per chunk, relative to the line start, when the word times are not known.

    Captions are timed on the voice's own clock: the clip with its silences (`gaps`, from `pauses`) taken out.
    On that clock a chunk's share is its spoken length. Each breath is tied to the chunk change the voice most
    likely made there: the nearest chunk ending in punctuation, or failing that the nearest chunk change. Then the
    clock is mapped back onto the clip, and a change that falls on a breath shows when the voice comes back.

    Because every chunk owns a stretch of the voice's clock, no caption can start inside a silence or sit wholly
    in one. The earlier version shared clip time and then patched boundaries around the silences one case at a
    time; each long-form found a case the patches missed (s003 0.66 s early, l003 0.34 s, l005 0.42 s, and two
    chunk changes inside one breath, which left a caption up with nobody speaking).
    """
    ch = chunks(cap)
    wts = np.array([sum(spoken_len(w) for w in c) + 2 for c in ch], float)
    clean: list[tuple[float, float]] = []
    for a, b in sorted((float(a), float(b)) for a, b in (gaps or [])):
        if 0 < a < b < dur and (not clean or a > clean[-1][1]):
            clean.append((a, b))
    said, lost = [], 0.0  # where each silence falls on the voice's clock
    for a, b in clean:
        said.append(a - lost)
        lost += b - a
    spoken = dur - lost
    # The closure before a word's last consonant is a silence too, but the word is not over: the breath is the
    # silence after the release. Taken for the breath, it took the sentence's anchor and the real breath went to a
    # later chunk, whose caption then came up before the pause (l003 "about $17 go", 0.13 s then 0.5 s of silence).
    breaths = [g for i, ((a, b), g) in enumerate(zip(clean, said))
               if not (b - a < STOP_MAX and i + 1 < len(clean) and said[i + 1] - g < STOP_MAX)]

    ends, j0, t0 = [0.0] * len(ch), 0, 0.0  # chunk ends on the voice's clock

    def share(j1: int, t1: float) -> None:
        w = np.cumsum(wts[j0:j1 + 1]) / wts[j0:j1 + 1].sum()
        for k in range(j0, j1 + 1):
            ends[k] = t0 + (t1 - t0) * float(w[k - j0])

    for g in breaths:
        if j0 >= len(ch) - 1 or g <= t0:
            break
        rest = np.arange(j0, len(ch) - 1)  # a breath cannot follow the last chunk: `pauses` leaves the tail out
        marks = t0 + np.cumsum(wts[j0:])[:len(rest)] / wts[j0:].sum() * (spoken - t0)  # expected from the last anchor on
        off = np.abs(marks - g)
        punct = [i for i, k in enumerate(rest) if ch[k][-1][-1] in ".?!,;:" and off[i] <= PUNCT_REACH]
        if punct:
            i = min(punct, key=lambda i: off[i])
        elif off.min() <= PLAIN_REACH:
            i = int(off.argmin())
        else:
            continue  # a pause inside a chunk: its words are on both sides, so it stays up through it
        j = int(rest[i])
        share(j, g)
        j0, t0 = j + 1, g
    share(len(ch) - 1, spoken)

    def on_clip(t: float) -> float:  # the voice's clock back onto the clip; a time on a breath lands at its end
        return t + sum(b - a for (a, b), g in zip(clean, said) if g <= t + 1e-9)

    ends = [on_clip(e) for e in ends[:-1]] + [dur]
    starts = [0.0] + ends[:-1]
    return [(float(s), float(e), " ".join(c)) for s, e, c in zip(starts, ends, ch)]


def is_key(word: str) -> bool:
    pre = _lang_sets()[8]
    return any(c.isdigit() for c in word) or (bool(pre) and word.startswith(pre))


def draw(im: Image.Image, cap: str, lt: float, dur: float, inverted: bool, *, left: float | None = None,
         y: float | None = None, size: float | None = None, max_w: float | None = None, gaps: list | None = None,
         say: str | None = None, words: list | None = None) -> None:
    """Centred by default (shorts). Pass `left` for a left-aligned caption (long-form text column)."""
    size, max_w = size or style.CAPTION_SIZE, max_w or style.CAPTION_MAX_W
    times = chunk_times(cap, dur, gaps, say, words)
    j = next((k for k, (s, e, _) in enumerate(times) if lt < e), len(times) - 1)
    s0, _, text = times[j]
    sc = lerp(0.85, 1.0, ease((lt - s0) / 0.09))
    words = text.split()
    f = font(size * sc)
    tw = f.getlength(text)
    if tw > max_w:
        f = font(size * sc * max_w / tw)
        tw = f.getlength(text)
    sp = f.getlength(" ")
    x, y = (im.width / 2 - tw / 2 if left is None else left), (style.CAPTION_Y if y is None else y)
    d = ImageDraw.Draw(im)
    for w in words:
        d.text((x + 3, y + 4), w, font=f, fill=(0, 0, 0) if inverted else SHADOW, anchor="lm")
        d.text((x, y), w, font=f, fill=RED if is_key(w) else (CREAM if inverted else INK), anchor="lm")
        x += f.getlength(w) + sp


def _ts(t: float) -> str:
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def srt(lines: list[dict], starts: list[float], durs: list[float], gaps: list | None = None, words: list | None = None) -> str:
    out, n = [], 1
    for k, (line, s, d) in enumerate(zip(lines, starts, durs)):
        for a, b, text in chunk_times(line["cap"], d, gaps[k] if gaps else None, line.get("say"), words[k] if words else None):
            out.append(f"{n}\n{_ts(s + a)} --> {_ts(s + b)}\n{text}\n")
            n += 1
    return "\n".join(out)


def word_timed(lines: list[dict], durs: list[float], gaps: list | None, words: list | None) -> int:
    """How many lines have their captions on measured word starts (the rest are estimated)."""
    return sum(1 for k, (line, d) in enumerate(zip(lines, durs))
               if words and words[k] and word_times(line["cap"], d, line.get("say", ""), words[k], gaps[k] if gaps else None) is not None)
