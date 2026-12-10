"""Language bundles (lang.py), the Korean bundle, the dynamic layers (L1 kinetic type and rolling number, L2 wipe and swish)
and the screen check. English byte-identity is tests/test_lang_golden.py."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from pta import lang
from pta.core import config

ROOT = Path(__file__).resolve().parents[1]
PROTO = ROOT / "samples" / "lang_proto"
NANUM_SHA256 = {
    "NanumSquare_acEB.ttf": "5348d0f43d0b1d01e6ac888aafba2048178adc2304dbc5c8f4b3418438f02554",
    "NanumSquare_acB.ttf": "1a266ecb0450fcdd0c7659090b8be784a2029a2f78a4a9501de3394ee284864d",
    "NanumSquare_acR.ttf": "a8c3aa53d5dbab550e7784281801f71f7af54619ca8d33a6e5e7d34d4f06d7e2",
}


@pytest.fixture()
def ko():
    with lang.using("ko") as b:
        yield b


def _tl(plan, secs=3.0):
    from pta.adapters.tts_kokoro import SR, FakeTTS
    from pta.render import frames, subtitles
    clips = [FakeTTS().synth(line["say"]) for line in plan["script"]]
    clips = [np.resize(c, int(secs * SR)) for c in clips]
    return frames.timeline(plan, [len(c) / SR for c in clips], [subtitles.pauses(c, SR) for c in clips])


def _plan(name):
    from pta import plan as planmod
    return planmod.resolve(planmod.load_raw(PROTO / name))


def _none(name):
    raise KeyError(name)


def test_default_bundle_is_english_and_matches_the_old_constants():
    from pta.agents import packager, reviewer
    from pta.render import style, subtitles
    b = lang.get()
    assert b["code"] == "en" and b["caption"]["max_words"] == style.CAPTION_MAX_WORDS
    assert set(b["caption"]["weak_hard"]) == subtitles.WEAK_HARD and b["review"]["banned"] == reviewer.BANNED
    assert b["review"]["advice"] == reviewer.ADVICE and b["review"]["anecdote"] == reviewer.ANECDOTE
    assert tuple(b["review"]["length"]["short"]) == reviewer.WORDS["short"] and b["package"]["ai_disclosure"] == packager.AI_DISCLOSURE


def test_a_channel_picks_its_bundle_in_ops_config(tmp_path, monkeypatch):
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "lang.json").write_text(json.dumps({"base": "ko", "_comment": "x", "caption": {"max_chars": 14}}))
    monkeypatch.setattr(config, "OPS", tmp_path)
    lang.use(None)
    try:
        b = lang.get()
        assert b["code"] == "ko" and b["caption"]["max_chars"] == 14 and b["caption"]["max_words"] == 2  # merged, not replaced
    finally:
        monkeypatch.undo()
        lang.use(None)
    assert lang.get()["code"] == "en"


def test_korean_fonts_are_the_pinned_ofl_files_and_listed_in_the_ledger():
    for name, sha in NANUM_SHA256.items():
        assert hashlib.sha256((config.FONT_DIR / name).read_bytes()).hexdigest() == sha
    ledger = {e["asset_id"]: e for e in json.loads((ROOT / "rights" / "ledger.json").read_text())}
    e = ledger[lang.KO["font_asset_ids"][0]]
    assert e["license"] == "SIL OFL-1.1" and e["commercial_ok"] and (ROOT / e["proof"].split(" ")[0]).exists()
    assert set(lang.KO["fonts"].values()) <= set(NANUM_SHA256)


def test_korean_captions_break_between_phrases(ko):
    from pta.render import subtitles
    ch = subtitles.chunks("2020년 8,000원이던 점심 한 끼, 지금은 10,400원입니다.")
    assert all(1 <= len(c) <= 2 for c in ch)
    assert ["한", "끼,"] in ch  # a counter stays with its noun
    for c in subtitles.chunks("서울의 점심값이 그 도시 월급보다 빨리 올랐다"):
        assert not c[-1].endswith("의") and c[-1] not in ("그", "이")
    assert subtitles.is_key("10,400원") and not subtitles.is_key("점심")


def test_korean_length_is_counted_in_syllables(ko):
    assert lang.script_length(["점심 한 끼.", "2020년"]) == 4 + 5
    assert lang.money("10,400") == "10,400원"


def test_korean_wording_checks(ko):
    from pta.agents import reviewer
    plan = {"titles": ["오늘 영상에서는 충격 공개"], "description": "", "cta": "",
            "script": [{"say": "지금 당장 사세요, 원금 보장입니다. 제 친구가 그랬어요.", "cap": "x"}]}
    found = reviewer.check_language(plan)
    assert found["banned"] and found["advice"] and found["anecdote"]
    clean = {"titles": ["점심값은 30%, 월급은 18%"], "description": "", "cta": "", "script": [{"say": "점심값이 올랐습니다.", "cap": "x"}]}
    assert reviewer.check_language(clean) == {"banned": [], "advice": [], "anecdote": []}


def test_kinetic_rows_fit_and_keep_the_key_phrase_together(ko):
    from pta.render import scenes
    g = scenes.kinetic_layout({"text": "6년 만에 점심값 30% 상승", "key_from": 3, "key_to": 4})
    rows = {}
    for w in g["words"]:
        rows.setdefault(w["y"], []).append(w)
        assert 60 <= w["x"] and w["x"] + w["w"] <= 1020
    keys_rows = {w["y"] for w in g["words"] if w["key"]}
    assert len(keys_rows) == 1 and all(len(r) > 1 for r in rows.values())


def test_rolling_number_lands_on_its_value_before_settle_time():
    from pta.render import scenes, style
    sp = {"type": "roll_number", "value": 228800, "fmt": "{:,.0f}"}
    t = scenes.settle_time(sp, 3.0)
    assert t is not None and t < 3.0 * 0.6

    def draw(lt):
        c = style.Canvas(1080, 1920)
        scenes.roll_number(c, sp, lt, 3.0, {})
        return c.im.tobytes()
    assert draw(t) == draw(t + 0.5) and draw(0.2) != draw(t)


def test_dynamic_plan_wipes_every_cut_and_static_plan_does_not():
    from pta.render import audio, frames
    dyn, st = _plan("lunch-en-dynamic.json"), _plan("lunch-en-static.json")
    tl = _tl(dyn)
    cut = int(tl["starts"][1] * 30)
    a = frames.render_frame(dyn, tl, cut, _none)
    assert a.getpixel((540, 960))[:3] in ((22, 22, 26), (226, 65, 46))  # the band covers the middle at the cut
    b = frames.render_frame(st, _tl(st), cut, _none)
    assert b.getpixel((540, 960))[:3] != (22, 22, 26)
    assert frames.wipe_phase(tl, tl["starts"][1]) == pytest.approx(0.5)
    assert frames.wipe_phase(tl, (tl["starts"][1] + tl["starts"][2]) / 2) is None
    m1, m2 = audio.mix(dyn, tl, [np.zeros(10)] * len(tl["starts"])), audio.mix(dyn, tl, [np.zeros(10)] * len(tl["starts"]))
    assert np.array_equal(m1["mix"], m2["mix"])  # the swish is seeded: same plan, same sound


@pytest.mark.parametrize("name,code", [("lunch-ko-static.json", "ko"), ("lunch-ko-dynamic.json", "ko"),
                                       ("lunch-en-static.json", "en"), ("lunch-en-dynamic.json", "en")])
def test_prototype_plans_pass_the_screen_check_except_the_known_title(name, code):
    from pta.agents import screencheck
    with lang.using(code):
        plan = _plan(name)
        found = screencheck.check(plan, _tl(plan), _none)
    # the stack_bar title sits at y=300 in every language (the approved preset): reported, not fixed here
    assert [f for f in found["unsafe"] if "stack" not in f and "month" not in f.lower() and "한 달" not in f] == []
    assert {k: v for k, v in found.items() if k != "unsafe"} == {k: [] for k in found if k != "unsafe"}


def test_screen_check_finds_missing_letters_overlap_and_squeezed_captions(ko):
    from pta.agents import screencheck
    plan = _plan("lunch-ko-static.json")
    plan["script"][4]["scene"]["kicker"] = "점심값 − 월급"            # U+2212 is not in NanumSquare
    plan["script"][0]["cap"] = "가나다라마바사아자차카타파하가나다라마바사 아자차카타파하가나다라마바사아자"  # one long chunk
    plan["script"][1]["scene"]["bars"][0]["label"] = "2020년 " * 30   # runs off the frame
    found = screencheck.check(plan, _tl(plan), _none)
    assert any("−" in f for f in found["missing_glyph"])
    assert found["caption_squeezed"] and found["off_frame"]


def test_korean_numbers_are_said_the_way_people_say_them():
    from pta.speak import ko_number, spoken
    assert [ko_number(n) for n in (1, 10, 100, 1000, 10000, 10400, 15000, 228800)] == \
        ["일", "십", "백", "천", "만", "만 사백", "만 오천", "이십이만 팔천팔백"]
    assert spoken("8,000원. 6년 전, 30% 올랐고 월급보다 12%p 더.", "ko") == "팔천 원. 육 년 전, 삼십 퍼센트 올랐고 월급보다 십이 포인트 더."
    assert spoken("2020년보다 52,800원", "ko") == "이천이십 년보다 오만 이천팔백 원"
    assert spoken("Lunch ran 12 pts ahead", "en") == "Lunch ran 12 points ahead"
    assert spoken("$10.40, 30%", "en") == "$10.40, 30%"  # the English voice reads these itself


def test_word_starts_anchor_on_comma_pauses_and_fill_by_spoken_length():
    from pta.adapters.tts_supertonic import _word_starts
    words = "지금 같은 메뉴를 시키면, 만 사백 원이 나와요.".split()
    starts = _word_starts(words, 3.0, [[1.30, 1.55]])
    assert starts[0] == 0.0 and starts[4] == pytest.approx(1.55)  # the word after the comma starts as the voice comes back
    assert all(a < b for a, b in zip(starts, starts[1:])) and starts[3] < 1.30
    far = _word_starts(words, 3.0, [[2.70, 2.80]])  # a pause nowhere near the comma is not taken for it
    assert far[4] != pytest.approx(2.80)


@pytest.fixture
def semantic(ko):
    from pta.render import subtitles
    subtitles.use_mode("semantic")
    yield subtitles
    subtitles.use_mode("")


def test_meaning_unit_captions_hold_long_enough_and_fit_two_rows(semantic):
    sub = semantic
    say = "근데 한 달에 스물두 번 먹으면, 이십이만 팔천팔백 원이에요."
    cap = "한 달 22번이면, 228,800원."
    words = [0.0, 0.3, 0.5, 0.8, 1.1, 1.3, 1.6, 2.1, 2.6, 3.0]
    times = sub.chunk_times(cap, 4.3, None, say, words)
    assert [t for _, _, t in times] == ["한 달 22번이면,", "228,800원."]  # the number and its unit stay together
    assert all(e - s >= 1.0 for s, e, _ in times)
    long = "물가 오름세가 꺾여도, 오른 가격은 잘 안 내려와요."
    for _, _, t in sub.chunk_times(long, 4.1):
        lay = sub.rows(t.split())
        assert lay and len(lay) <= 2 and all(sum(len(w) for w in r) <= sub.SEM_ROW_CHARS for r in lay)


def test_meaning_unit_captions_merge_short_phrases(semantic):
    times = semantic.chunk_times("한 끼로 보면, 별거 아닌 것 같죠?", 1.9)
    assert len(times) == 1  # 1.9 s: two phrases under 1 s each read as one caption


def test_word_timed_captions_are_unchanged_without_a_mode(ko):
    from pta.render import subtitles
    subtitles.use_mode("")
    assert [t for _, _, t in subtitles.chunk_times("한 끼로 보면, 별거 아닌 것 같죠?", 1.9)] == \
        ["한 끼로", "보면,", "별거 아닌", "것 같죠?"]


def test_korean_counters_months_signs_and_ranges():
    from pta.speak import spoken
    assert spoken("5명이 3개씩, 22번, 20살, 2시간", "ko") == "다섯 명이 세 개씩, 스물두 번, 스무 살, 두 시간"
    assert spoken("150명, 3개월, 7개국, 1번 출구, 2번째", "ko") == "백오십 명, 삼개월, 칠개국, 일번 출구, 두 번째"
    assert spoken("6월, 10월, 12월 월급", "ko") == "유월, 시월, 십이월 월급"
    assert spoken("-3% 하락, 3~5% 상승, 2.5배", "ko") == "마이너스 삼 퍼센트 하락, 삼에서 오 퍼센트 상승, 이 점 오배"


def test_korean_hours_ten_thousand_units_and_acronyms():
    from pta.speak import spoken
    assert spoken("오후 3시, 1시간 12분", "ko") == "오후 세 시, 한 시간 십이분"
    assert spoken("1만 원, 2만 원, 쌀 20kg이", "ko") == "만 원, 이만 원, 쌀 이십 킬로그램이"
    assert spoken("OECD 38개국 중 1위", "ko") == "오이시디 삼십팔개국 중 일위"
