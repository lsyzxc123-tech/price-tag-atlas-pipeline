"""Regression tests for the meaning-unit captions (prototype, opt-in): timing, reading load and that no number is on
screen before the voice says it. Synthetic word times only; no voice model is needed."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from pta import lang, speak
from pta.render import style, subtitles


@pytest.fixture(params=["semantic", "semantic_follow"])
def mode(request):
    lang.use("ko")
    subtitles.use_mode(request.param)
    yield request.param
    subtitles.use_mode("")
    lang.use("en")


CAP = "지금은 같은 메뉴가 10,400원."
SAY = speak.spoken("지금은 같은 메뉴가 10,400원이에요.", "ko")  # 지금은 같은 메뉴가 만 사백 원이에요.
WORDS = [0.0, 0.42, 0.70, 1.10, 1.38, 1.62]                 # one start per spoken word
DUR = 2.3


def _red(im: Image.Image) -> int:
    a = np.asarray(im.convert("RGB")).astype(int)
    r, g, b = style.RED
    band = a[style.CAPTION_Y - 160:style.CAPTION_Y + 160]
    return int(((abs(band[..., 0] - r) < 30) & (abs(band[..., 1] - g) < 30) & (abs(band[..., 2] - b) < 30)).sum())


def _frame(lt: float, cap=CAP, say=SAY, words=WORDS, dur=DUR, gaps=None) -> Image.Image:
    im = Image.new("RGB", style.FORMATS["short"], style.CREAM)
    subtitles.draw(im, cap, lt, dur, False, gaps=gaps, say=say, words=words)
    return im


def test_number_is_not_on_screen_before_it_is_said(mode):
    said = subtitles.caption_word_starts(CAP, DUR, SAY, WORDS, None)[3]
    assert said == pytest.approx(1.10)                     # "10,400원." starts on "만"
    for lt in (0.0, 0.5, said - 0.04):
        assert _red(_frame(lt)) == 0, f"number shown at {lt:.2f}s, said at {said:.2f}s"
    assert _red(_frame(said + 0.15)) > 500


def test_number_waits_for_the_voice_after_a_pause(mode):
    gaps = [[1.00, 1.30]]                                   # the word is timed inside a silence: the voice comes back at 1.30
    starts = subtitles.caption_word_starts(CAP, DUR, SAY, WORDS, gaps)
    assert starts[3] == pytest.approx(1.30)
    assert _red(_frame(1.25, gaps=gaps)) == 0


def test_units_hold_at_least_a_second_and_fit_two_rows(mode):
    cap = "물가 오름세가 꺾여도, 오른 가격은 잘 안 내려와요."
    say = "물가 오름세가 꺾여도, 한번 오른 가격은 잘 안 내려와요."
    words = [0.0, 0.32, 0.97, 1.83, 2.17, 2.51, 3.02, 3.18, 3.35]
    times = subtitles.chunk_times(cap, 4.03, None, say, words)
    assert len(times) == 2 and all(e - s >= 1.0 for s, e, _ in times)
    assert times[1][0] == pytest.approx(2.17)               # the second unit comes up with its first word
    for _, _, t in times:
        lay = subtitles.rows(t.split())
        assert lay and len(lay) <= subtitles.SEM_ROWS
        assert all(sum(len(w) for w in r) <= subtitles.SEM_ROW_CHARS for r in lay)


def test_number_and_unit_stay_on_one_row(mode):
    for cap in ("한 달 22번이면, 228,800원.", "6년 전보다 매달 52,800원 더.", "점심이 월급보다 12%p 더 뛰었다."):
        for _, _, t in subtitles.chunk_times(cap, 3.0):
            assert not any(w in ("원", "원.", "%", "%p") for w in t.split())  # a unit never stands alone


def test_follow_mode_dims_words_still_to_come():
    lang.use("ko")
    subtitles.use_mode("semantic_follow")
    try:
        early = np.asarray(_frame(0.05).convert("L")).astype(int)
        late = np.asarray(_frame(1.0).convert("L")).astype(int)
        band = slice(style.CAPTION_Y - 160, style.CAPTION_Y + 160)
        dark = lambda a: int((a[band] < 90).sum())  # noqa: E731 - ink pixels: said words are drawn full strength
        assert dark(late) > dark(early)
    finally:
        subtitles.use_mode("")
        lang.use("en")
