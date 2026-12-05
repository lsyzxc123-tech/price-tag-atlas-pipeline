import hashlib

import pytest

from pta import plan as planmod
from pta.adapters.tts_kokoro import SR, FakeTTS
from pta.render import audio, frames, style, subtitles


@pytest.fixture()
def rendered(sample_plan, cpi):
    plan = planmod.resolve(sample_plan)
    clips = [FakeTTS().synth(line["say"], line.get("speed", 1.0)) for line in plan["script"]]
    tl = frames.timeline(plan, [len(c) / SR for c in clips])
    return plan, tl, clips, {"cpi_u": cpi}.__getitem__


@pytest.mark.slow
def test_same_input_gives_same_frame_hash(rendered):
    plan, tl, _, load = rendered
    picks = [int((s + 1.0) * style.FPS) for s in tl["starts"]]  # one frame inside every scene
    a = [hashlib.sha256(frames.render_frame(plan, tl, n, load).tobytes()).hexdigest() for n in picks]
    b = [hashlib.sha256(frames.render_frame(plan, tl, n, load).tobytes()).hexdigest() for n in picks]
    assert a == b
    assert len(set(a)) == len(a)  # and every scene actually differs
    assert frames.render_frame(plan, tl, picks[0], load).size == (1080, 1920)


def test_timeline_and_events(rendered):
    plan, tl, _, _ = rendered
    assert tl["starts"] == sorted(tl["starts"]) and tl["frames"] == int(tl["total"] * style.FPS)
    assert tl["starts"][4] - (tl["starts"][3] + tl["durs"][3]) == pytest.approx(0.35, abs=1e-3)  # explicit gap honoured
    kinds = {(e["line"], e["sfx"]) for e in tl["events"]}
    assert (1, "rip") in kinds and (4, "blips") in kinds and (7, "thump") in kinds


@pytest.mark.slow
def test_audio_mix_is_deterministic_and_drops_music_on_rehook(rendered):
    plan, tl, clips, _ = rendered
    a, b = audio.mix(plan, tl, clips), audio.mix(plan, tl, clips)
    assert (a["mix"] == b["mix"]).all() and abs(a["mix"]).max() <= 0.95 + 1e-9
    assert len(a["mix"]) == int(tl["total"] * audio.SR)
    other = audio.mix({**plan, "music": {"progression": 1}}, tl, clips)
    assert not (other["mix"] == a["mix"]).all()


def test_caption_chunks_fit_mobile(sample_plan):
    for line in sample_plan["script"]:
        parts = subtitles.chunk_times(line["cap"], 3.0)
        assert parts[-1][1] == pytest.approx(3.0)
        for _, _, text in parts:
            assert len(text.split()) <= style.CAPTION_MAX_WORDS and len(text) <= style.CAPTION_MAX_CHARS
    assert subtitles.is_key("$23.") and subtitles.is_key("9.1%") and not subtitles.is_key("bill.")
    srt = subtitles.srt(sample_plan["script"][:2], [0.12, 2.5], [2.0, 1.8])
    assert srt.startswith("1\n00:00:00,120 --> ") and "It still lost\n" in srt


def test_safe_zone():
    assert style.SAFE_TOP < style.CAPTION_Y < style.SAFE_BOTTOM and style.SAFE_TOP < style.SOURCE_Y < style.SAFE_BOTTOM


def test_stack_bar_scene_renders(cpi):
    from pta.render.scenes import stack_bar
    c = style.Canvas(1080, 1920)
    before = c.im.tobytes()
    stack_bar(c, {"type": "stack_bar", "title": "A MEDIAN NURSE PAYCHECK", "total": {"label": "Monthly gross pay", "value": 7800},
                  "parts": [{"label": "Median rent", "value": 3100, "share": True}, {"label": "Everything else", "value": 4700}]},
              3.0, 4.0, {})
    assert c.im.tobytes() != before


BARS = {"type": "bar_compare", "title": "T", "fmt": "{:.0f} hrs",
        "bars": [{"label": "A", "value": 47, "delay": 0.0}, {"label": "B", "value": 71, "delay": 1.6}]}


def test_bars_reach_their_value_before_a_short_line_ends():
    """The first real short cut away at 1.9 s while a bar still read 33 instead of 71."""
    from pta.render import scenes
    for dur in (1.2, 1.93, 3.0, 6.0):
        delays, grow = scenes.bar_timing(BARS, dur)
        assert max(delays) + grow <= max(dur * scenes.BAR_SETTLE, 0) + 1e-9 or grow == scenes.BAR_GROW
        assert style.ease((dur - 0.12 - delays[-1]) / grow) == 1.0  # the last frame shows the true number
    assert scenes.bar_timing(BARS, 10.0) == ([0.0, 1.6], scenes.BAR_GROW)  # long lines keep the authored timing
    ev = scenes.events(BARS, 1.93)
    assert [e["sfx"] for e in ev] == ["rise", "chime", "rise", "chime"] and ev[-1]["t"] < 1.93 * 0.6


def test_music_and_effects_are_audible_on_a_phone_speaker(rendered):
    """Phone speakers play little below 250 Hz. The first mix had its bed 23 dB under the voice there (about
    -47 dBFS): present on paper, silent on a phone. With the real s003 voice the bed now sits about 11 dB under."""
    import numpy as np
    plan, tl, clips, _ = rendered
    tr = audio.mix(plan, tl, clips)
    bed = tr["mix"] - tr["voice"]
    spec = np.fft.rfft(bed)
    spec[np.fft.rfftfreq(len(bed), 1 / audio.SR) < 300] = 0
    level = 20 * np.log10(np.sqrt((np.fft.irfft(spec, len(bed)) ** 2).mean()) + 1e-9)
    assert -40 <= level <= -28, f"bed above 300 Hz is at {level:.1f} dBFS"
    assert audio.MUSIC_DUCK >= 0.5  # the music gives way while the narrator speaks


def test_lines_are_separated_by_a_breath(rendered):
    """Lines were 0.08 s apart and sounded run together. Every gap is now a sentence pause; a plan can only widen it."""
    plan, tl, _, _ = rendered
    gaps = [tl["starts"][i] - (tl["starts"][i - 1] + tl["durs"][i - 1]) for i in range(1, len(tl["starts"]))]
    assert min(gaps) >= frames.LINE_GAP["short"] - 1e-3 and max(gaps) <= 1.0
    for i, line in enumerate(plan["script"][1:], 1):
        if line["scene"]["type"] == "rehook":
            assert gaps[i - 1] >= frames.BREAK_GAP - 1e-3
    wide = {**plan, "script": [dict(l) for l in plan["script"]]}
    wide["script"][1]["gap"] = 0.9
    assert frames.line_gap(wide, 1) == 0.9 and frames.line_gap({**wide, "script": [wide["script"][0], {**wide["script"][1], "gap": 0.01}]}, 1) >= 0.34


def test_captions_follow_the_voice_across_breaths():
    """Real pauses of the s003 hook. Shared by characters alone, "One city takes" came up 0.66 s before the voice."""
    cap = "Same job. Same truck. One city takes this many more hours of driving, every month, just for rent."
    gaps = [[0.827, 1.12], [1.769, 2.383], [5.241, 5.396], [5.901, 6.262]]
    t = subtitles.chunk_times(cap, 7.39, gaps)
    assert [c for _, _, c in t][:3] == ["Same job.", "Same truck.", "One city takes"]
    assert t[0][1] == pytest.approx(1.12) and t[1][1] == pytest.approx(2.383)  # held through the breath, next one on the voice
    assert t[6][2] == "every month," and t[6][0] == pytest.approx(5.396)  # on the voice after the breath
    assert all(e > s for s, e, _ in t) and t[-1][1] == pytest.approx(7.39)
    plain = subtitles.chunk_times(cap, 7.39)
    assert plain[1][1] == pytest.approx(1.69, abs=0.02)  # the old timing (1.72 with the preset-9 chunks), still used when no pauses are known
    import numpy as np
    clip = np.concatenate([np.full(2400, 0.2), np.zeros(4800), np.full(2400, 0.2)])
    assert subtitles.pauses(clip, 24000) == [[pytest.approx(0.1, abs=0.01), pytest.approx(0.3, abs=0.01)]]


def test_limiter_trims_peaks_and_leaves_the_rest():
    import numpy as np
    rng = np.random.default_rng(0)
    x = np.clip(rng.standard_normal(audio.SR * 2), -2.5, 2.5) * 0.05
    x[10000] = 0.9   # one stray peak, 25 dB over the average
    y = audio.limit(x)
    assert np.abs(y).max() < 0.25 and np.abs(y).max() <= np.abs(x).max()
    quiet = np.ones(len(x), bool)
    quiet[9000:11000] = False
    assert np.allclose(y[quiet], x[quiet], atol=0.02)  # away from the peak nothing changes audibly


def test_caption_never_starts_inside_a_breath():
    # a breath with no punctuation near it: the boundary that lands in the silence moves to the end of the breath
    cap = "one two three four five six seven eight nine"
    plain = subtitles.chunk_times(cap, 6.0)
    cut = plain[0][1]
    t = subtitles.chunk_times(cap, 6.4, [[cut - 0.1, cut + 0.3]])
    for s, e, _ in t[1:]:
        assert not (cut - 0.1 <= s < cut + 0.3 - 1e-9)
    assert all(e > s for s, e, _ in t)


def _tone(dur: float, gaps: list) -> "np.ndarray":
    import numpy as np
    t = np.arange(int(dur * 24000)) / 24000
    v = 0.05 * np.sin(2 * np.pi * 180 * t)
    for a, b in gaps:
        v[int(a * 24000):int(b * 24000)] = 0
    return v


def test_real_narration_pauses_put_each_caption_on_its_words():
    """Pauses measured in the narration of l003, l004 and l005 (2026-12-01), each a line that was early or failed.
    The reviewer's own measurement must pass and the named caption must come up as the voice returns."""
    import json
    from pathlib import Path
    from pta.agents import reviewer
    cases = json.loads((Path(__file__).parent / "fixtures" / "caption_pauses.json").read_text())
    assert len(cases) == 6
    for c in cases:
        t = subtitles.chunk_times(c["cap"], c["dur"], c["gaps"])
        assert reviewer.check_sync(t, _tone(c["dur"], c["gaps"]), 24000)[0] == [], c["why"]
        start = next(s for s, _, text in t if text == c["chunk"])
        assert start == pytest.approx(c["starts_at"], abs=1e-6), c["why"]


def test_no_caption_starts_or_sits_in_a_silence_whatever_the_pauses():
    """Random breaths on real caption text, measured with the reviewer's check. Under the earlier timing about one
    line in 270 failed here (two chunk changes inside one breath left a caption up over silence)."""
    import json
    import random
    from pathlib import Path
    from pta.agents import reviewer
    caps = [c["cap"] for c in json.loads((Path(__file__).parent / "fixtures" / "caption_pauses.json").read_text())]
    rng = random.Random(7)
    for n in range(250):
        cap = rng.choice(caps)
        dur = len(cap.split()) * rng.uniform(0.3, 0.42)
        gaps, at = [], rng.uniform(0.3, 2.5)
        for _ in range(rng.randint(0, 5)):
            g = rng.uniform(0.13, 0.9)
            if at + g > dur - 0.4:
                break
            gaps.append([round(at, 3), round(at + g, 3)])
            at += g + rng.uniform(0.06, 3.0)
        t = subtitles.chunk_times(cap, dur, gaps)
        assert reviewer.check_sync(t, _tone(dur, gaps), 24000)[0] == [], (n, cap, dur, gaps)
        assert [x for _, _, x in t] == [" ".join(c) for c in subtitles.chunks(cap)]
        assert t[0][0] == 0 and t[-1][1] == pytest.approx(dur) and all(e > s for s, e, _ in t)
        assert not any(a - 1e-9 <= s < b - 1e-9 for s, _, _ in t[1:] for a, b in gaps), (n, cap, dur, gaps)


def test_two_chunk_changes_in_one_breath():
    # found by the random test against the earlier timing: 'comes from the' came up 0.86 s before its words
    cap = ("The retail salesperson's share is this multiple of the nurse's. The whole difference comes from the "
           "paycheck, because the rent on the chart never changed.")
    gaps = [[1.026, 1.613], [4.369, 5.265]]
    t = subtitles.chunk_times(cap, 8.136, gaps)
    assert not any(a <= s < b for s, _, _ in t for a, b in gaps)
    assert sum(1 for s, _, _ in t if s == pytest.approx(5.265)) == 1


def test_a_click_between_two_silences_is_not_speech():
    import numpy as np
    loud, quiet = np.full(4800, 0.2), np.zeros(4800)
    click = np.full(480, 0.2)  # 20 ms
    assert subtitles.pauses(np.concatenate([loud, quiet, click, quiet, loud]), 24000) == [
        [pytest.approx(0.2, abs=0.01), pytest.approx(0.62, abs=0.01)]]
    word = np.full(2400, 0.2)  # 100 ms is a word
    assert len(subtitles.pauses(np.concatenate([loud, quiet, word, quiet, loud]), 24000)) == 2


# l003 line c2a as the voice model timed it on 2026-12-02: one start per spoken word, and the silences in the clip
SAY = ("On its own, seventeen percent sounds light. It starts to look different once you stop counting in dollars "
       "and count in hours of work instead.")
CAP = "On its own, 17% sounds light. It starts to look different once you stop counting in dollars and count in hours of work instead."
WORDS = [0.03, 0.17, 0.35, 0.93, 1.48, 2.00, 2.35, 3.17, 3.30, 3.62, 3.73, 3.95, 4.25, 4.45, 4.58, 4.97, 5.40, 5.53, 6.33,
         6.47, 6.83, 7.00, 7.35, 7.45, 7.72]
GAPS = [[0.668, 0.823], [2.573, 3.131], [3.771, 3.908], [4.787, 4.91], [5.974, 6.276]]


def test_captions_come_up_on_the_measured_word_starts():
    from pta.agents import reviewer
    t = subtitles.chunk_times(CAP, 8.3, GAPS, SAY, WORDS)
    at = {text: s for s, _, text in t}
    assert at["17% sounds light."] == pytest.approx(0.823)      # "seventeen" (digits in the caption), on the voice coming back
    assert at["It starts"] == pytest.approx(3.131)              # 3.17 measured, 0.04 after the breath: on the voice coming back
    assert at["to look different"] == pytest.approx(3.62)       # the caption that was 0.34 s early on 2026-12-01 ("look" 3.73)
    assert at["once you stop"] == pytest.approx(4.25)
    assert at["of work instead."] == pytest.approx(7.35)
    assert reviewer.check_sync(t, _tone(8.3, GAPS), 24000)[0] == []
    assert all(e > s for s, e, _ in t) and t[-1][1] == pytest.approx(8.3)
    assert [x for _, _, x in t] == [x for _, _, x in subtitles.chunk_times(CAP, 8.3, GAPS)]  # same chunks either way


def test_numbers_written_as_digits_are_matched_to_the_spoken_words():
    say = "New York leaves fourteen thousand four hundred fifty-four dollars more each year, about seventeen percent."
    cap = "New York leaves $14,454 more each year, about 17%."
    words = [0.0, 0.3, 0.6, 1.0, 1.5, 2.0, 2.3, 2.8, 3.4, 3.9, 4.2, 4.5, 5.0, 5.4, 5.9]
    t = subtitles.word_times(cap, 6.5, say, words)
    assert [(round(s, 2), x) for s, _, x in t] == [(0.0, "New York leaves"), (1.0, "$14,454"), (3.9, "more each year,"), (5.0, "about 17%.")]


def test_word_times_that_do_not_fit_fall_back_to_the_estimate():
    est = subtitles.chunk_times(CAP, 8.3, GAPS)
    assert subtitles.chunk_times(CAP, 8.3, GAPS, SAY, WORDS[:-1]) == est            # one start missing
    assert subtitles.chunk_times(CAP, 8.3, GAPS, SAY, [1.0] * len(WORDS)) == est    # every word at once
    assert subtitles.chunk_times(CAP, 8.3, GAPS, None, WORDS) == est
    assert subtitles.word_timed([{"cap": CAP, "say": SAY}, {"cap": CAP, "say": SAY}], [8.3, 8.3], [GAPS, GAPS], [WORDS, None]) == 1


def test_word_starts_are_read_off_the_sounds_the_model_spoke():
    from pta.adapters import tts_kokoro
    # "out of every" is spoken as two words, "ˌaʊɾəv ˈɛvɹi": the t of "out" becomes a flap and "of" joins it
    spoken, t = [], 0.0
    for p in "ˌaʊɾəv ˈɛvɹi hˈʌndɹɪd.":
        spoken.append((p, round(t, 2), round(t + 0.05, 2)))
        t += 0.05
    starts = tts_kokoro.word_starts(["ˈaʊt", "ʌv", "ˈɛvɹi", "hˈʌndɹɪd."], spoken)
    assert starts == [0.0, pytest.approx(0.2), pytest.approx(0.35), pytest.approx(0.65)]  # the stress mark counts as the word's start
    assert tts_kokoro.align("abc", "abxc") == [0, 1, 3] and tts_kokoro.align("abc", "ac") == [0, 1, 1]


def test_a_word_timed_just_inside_a_silence_was_said_before_it():
    # l002, 2026-12-02: the model put "it." 0.02 s into the breath and "The" 0.02 s after it; both went to the end
    say = "Put the median one-bedroom next to it. The difference is the room left under the line, every month."
    words = [0.038, 0.163, 0.263, 0.713, 1.363, 1.613, 1.763, 2.363, 2.463, 2.888, 3.038, 3.188, 3.538, 3.763, 3.963, 4.063, 4.638, 4.938]
    gaps = [[1.743, 2.346], [4.392, 4.598]]
    t = subtitles.word_times(say, 5.24, say, words, gaps)
    at = {text: s for s, _, text in t}
    assert at["to it."] == pytest.approx(1.613) and at["The difference"] == pytest.approx(2.346)
    assert at["every month."] == pytest.approx(4.598)
    from pta.agents import reviewer
    assert reviewer.check_sync(t, _tone(5.24, gaps), 24000)[0] == []


@pytest.mark.slow
def test_the_timed_model_makes_the_same_audio_and_one_start_per_word(tmp_path, monkeypatch):
    """Needs the Kokoro model files (README); skipped without them."""
    import numpy as np
    from pta.adapters import tts_kokoro
    from pta.core import config
    if not all((config.MODEL_DIR / f).exists() for f in tts_kokoro.MODEL_FILES):
        pytest.skip("Kokoro model files are not present")
    pytest.importorskip("kokoro_onnx")
    pytest.importorskip("onnx")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    timed = tts_kokoro.KokoroTTS(verify=False)
    assert timed.timed
    audio, starts = timed.synth_timed(SAY, 0.97)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "plain")
    plain = tts_kokoro.KokoroTTS(verify=False, timed=False).synth(SAY, 0.97)
    assert len(audio) == len(plain) and np.abs(audio - plain).max() < 1e-4
    assert len(starts) == len(SAY.split()) and starts == sorted(starts) and starts[-1] < len(audio) / tts_kokoro.SR
    t = subtitles.word_times(CAP, len(audio) / tts_kokoro.SR, SAY, starts, subtitles.pauses(audio, tts_kokoro.SR))
    assert t is not None
    again, cached = timed.synth_timed(SAY, 0.97)
    assert cached == starts and np.array_equal(again, audio)


def test_timeline_and_subtitle_file_carry_the_word_times(tmp_path):
    plan = {"format": "short", "script": [{"say": SAY, "cap": CAP, "scene": {"type": "rehook"}}]}
    tl = frames.timeline(plan, [8.3], [GAPS], [WORDS])
    assert tl["words"] == [WORDS] and frames.timeline(plan, [8.3], [GAPS])["words"] == [None]
    text = subtitles.srt(plan["script"], tl["starts"], tl["durs"], tl["pauses"], tl["words"])
    assert "00:00:03,740 --> 00:00:04,370\nto look different" in text  # 0.12 lead-in + 3.62


def test_caption_chunks_do_not_end_mid_phrase():
    """Preset 10: chunks used to close every third word ("Every $100 a" / "in the New" / "York metro area")."""
    cut = lambda cap: [" ".join(c) for c in subtitles.chunks(cap)]
    assert cut("Every $100 a median-pay LA retail salesperson earns.") == ["Every $100", "a median-pay LA", "retail salesperson earns."]
    assert "the New York" in cut("Take a nurse on the median wage in the New York metro area.")
    assert cut("It still lost $23.") == ["It still lost", "$23."]  # a number may stand alone, other words rarely
    for cap in ("Out of every $100 a median-paid registered nurse in the New York metro area earns before tax,",
                "Subtract them, and the smaller paycheck can come out ahead."):
        for c in subtitles.chunks(cap):
            assert 1 <= len(c) <= style.CAPTION_MAX_WORDS and c[-1].lower() not in subtitles.WEAK_HARD


def test_opening_line_shows_its_result_sooner():
    """Preset 10: the first line's entrance plays at OPEN_TEMPO, every other line as before; sounds move with it."""
    from pta.render import scenes
    bars = {"type": "bar_compare", "bars": [{"label": "A", "value": 3, "delay": 0}, {"label": "B", "value": 2, "delay": 1.6}]}
    first, later = scenes.staged(bars, 0), scenes.staged(bars, 1)
    assert later is bars and scenes.settle_time(first, 6.0) < 1.4 < scenes.settle_time(later, 6.0)
    assert max(e["t"] for e in scenes.events(first, 6.0)) < max(e["t"] for e in scenes.events(later, 6.0))
    big = {"type": "big_number", "value": 58}
    assert scenes.settle_time(scenes.staged(big, 0), 5.0) < scenes.settle_time(big, 5.0)


def test_digits_weigh_as_spoken_words():
    # "17% sounds light." is spoken as "seventeen percent sounds light": the breath after it anchors to that chunk
    cap = "On its own, 17% sounds light. It starts to look different once you stop counting."
    say = "On its own, seventeen percent sounds light. It starts to look different once you stop counting."
    dur = 6.0
    words = say.split()
    said = dur * sum(len(w) + 1 for w in words[:7]) / sum(len(w) + 1 for w in words)  # voice time up to "light."
    t = subtitles.chunk_times(cap, dur + 0.5, [[said, said + 0.5]])
    nxt = next(x for x in t if x[2].startswith("It starts"))
    assert abs(nxt[0] - (said + 0.5)) < 1e-6


def test_source_line_stays_inside_its_column():
    from pta.render import frames
    from pta.render.style import font
    line = "Sources: BLS OEWS metro median wages · Census ACS 2024 1-year median gross rent (B25031)"
    rows = frames.source_rows(line, style.LONG_TEXT_W, 22)
    assert len(rows) == 2 and rows[0][0].endswith("wages") and rows[1][0].startswith("Census")
    assert all(font(sz, "Medium").getlength(t) <= style.LONG_TEXT_W for t, sz in rows)
    assert frames.source_rows("Source: BLS CPI-U", style.LONG_TEXT_W, 22) == [("Source: BLS CPI-U", 22)]
    one = frames.source_rows("Sources:" + "x" * 300, 600, 22)
    assert font(one[0][1], "Medium").getlength(one[0][0]) <= 600 or one[0][1] == 12


def test_title_band_keeps_the_title_and_the_safe_zone(cpi, sample_plan):
    import numpy as np
    from pta import plan as planmod
    from pta.agents import reviewer
    plan = planmod.resolve(sample_plan)
    rows, size = frames.title_rows(plan["titles"][0])
    assert " ".join(rows) == plan["titles"][0] and len(rows) == 2 and size == style.TITLE_SIZE  # the title, word for word
    assert frames.title_rows("Paycheck vs Rent: Nurses in Austin")[0] == ["Paycheck vs Rent:", "Nurses in Austin"]
    assert frames.title_rows("Rent")[0] == ["Rent"]
    # rows sit in the band, below the player's top icons, and the picture still ends at the bottom safe line
    assert style.TITLE_ROWS_Y[1] + style.TITLE_SIZE / 2 < style.TITLE_BAR_H and style.TITLE_ROWS_Y[0] - style.TITLE_SIZE / 2 > 200
    tl = frames.timeline(plan, [2.0] * len(plan["script"]))
    load = {"cpi_u": cpi}.__getitem__
    n = int((tl["starts"][1] + 1.5) * style.FPS)
    off, on = frames.render_frame(plan, tl, n, load), frames.render_frame({**plan, "title_bar": True}, tl, n, load)
    assert on.size == off.size and frames.render_frame({**plan, "title_bar": True}, tl, n, load).tobytes() == on.tobytes()
    a = np.asarray(on).astype(int)
    band = a[:style.TITLE_BAR_H]
    assert (band[:150] == np.array(style.INK)).all()  # empty above the rows
    assert (np.abs(band - np.array(style.CREAM)).sum(axis=2) < 30).any() and (np.abs(band - np.array(style.RED)).sum(axis=2) < 30).any()
    # nothing but paper where the frame was moved away from: under the bottom safe line and beside the smaller picture
    paper = np.abs(a - np.array(style.CREAM)).sum(axis=2) < 140  # the paper has a soft vignette (preset 9)
    assert paper[style.SAFE_BOTTOM + 8:].all() and paper[style.TITLE_BAR_H:, :40].all()
    # the lowest text (the source line) is still above the bottom safe line
    def lowest(im):
        ink = np.abs(np.asarray(im).astype(int) - np.array(style.CREAM)).sum(axis=2) > 220
        return int(np.where(ink.any(axis=1))[0].max())
    assert lowest(off) <= lowest(on) <= style.SAFE_BOTTOM
    long_title = {**plan, "title_bar": True, "titles": ["word " * 19 + "end", plan["titles"][1]]}
    assert reviewer.check_title_bar(long_title) and not reviewer.check_title_bar({**plan, "title_bar": True})
    assert not reviewer.check_title_bar({**long_title, "title_bar": False})
