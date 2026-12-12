"""English output must not move when the language-bound constants move into a language bundle.

`snapshot()` hashes what an English channel produces: frames of both sample plans (short with and without the title band,
long), every scene type drawn on its own, the caption file, the audio mix, caption chunks, the policy-wording finds and
the length limits. tests/fixtures/lang_en_golden.json was written by this same function on the engine before the change
(ce3c793). A difference here means an English render is no longer byte-identical.

Regenerate only for an intended visual change (one that also bumps PRESET_VERSION):
    PTA_WRITE_GOLDEN=1 pytest -q tests/test_lang_golden.py
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIX = Path(__file__).parent / "fixtures"
GOLDEN = FIX / "lang_en_golden.json"

CAPTIONS = [
    "Nobody touched your $100 bill.", "Every $100 a month in the New York metro area goes to rent.",
    "Prices rose 30.6% since January 2020, the fastest climb since 1981.", "That is the same as a $23 pay cut.",
    "In Austin, rent takes 31% of the median paycheck, and in Miami it takes more.",
]
TEXTS = [
    "In today's video, let's dive in: you should buy now, it's guaranteed.", "My friend once told me this is a secret trick.",
    "You need to refinance, never rent. This strategy will make you rich.", "A calm, plain sentence about prices.",
]
SCENE_SPECS = [
    {"type": "bill", "value": "100", "bite_pct": 23, "bite_label": "-$23", "note": "Jan 2020 dollars", "pop": True},
    {"type": "unit_grid", "base": 100, "add": 31, "label": "Every $100", "note": "one square = $1",
     "counter": {"from": 100, "to": 131, "prefix": "$"}, "sub": "same basket"},
    {"type": "bar_compare", "title": "Rent share of pay", "fmt": "{:.0f}%",
     "bars": [{"label": "Austin", "value": 31, "color": "accent"}, {"label": "Miami", "value": 42, "delay": 0.4}]},
    {"type": "big_number", "value": 30.6, "fmt": "+{:.1f}%", "kicker": "Since Jan 2020", "sub": "prices, not wages"},
    {"type": "rehook", "lines": ["But here is", "the catch"]},
    {"type": "stack_bar", "title": "A $5,000 paycheck", "total": {"label": "Take-home", "value": 5000},
     "parts": [{"label": "Rent", "value": 1800, "share": True}, {"label": "Everything else", "value": 3200}], "note": "median"},
    {"type": "text_card", "kicker": "Three steps", "lines": ["Check the index", "Compare the year", "Do the math"]},
    {"type": "vs_board", "sides": [{"label": "Austin", "value": 31}, {"label": "Miami", "value": 42}], "fmt": "{:.0f}%",
     "winner": 0, "question": "Where does pay go further?"},
]


def _h(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


def _plan(name: str) -> dict:
    from pta import plan as planmod
    return planmod.resolve(planmod.load_raw(ROOT / "ops.sample" / "plans" / name))


def _render(plan: dict, load, n_picks: int = 10) -> dict:
    from pta.adapters.tts_kokoro import SR, FakeTTS
    from pta.render import audio, frames, subtitles
    clips, words = zip(*[FakeTTS().synth_timed(line["say"], float(line.get("speed", 1.0))) for line in plan["script"]])
    tl = frames.timeline(plan, [len(c) / SR for c in clips], [subtitles.pauses(c, SR) for c in clips], list(words))
    picks = sorted({0, tl["frames"] - 1, *[int(tl["frames"] * (k + 0.5) / n_picks) for k in range(n_picks)]})
    out = {f"frame{n}": _h(frames.render_frame(plan, tl, n, load).tobytes()) for n in picks}
    out["srt"] = _h(subtitles.srt(plan["script"], tl["starts"], tl["durs"], tl["pauses"], tl["words"]).encode())
    out["timeline"] = _h(json.dumps(tl, sort_keys=True).encode())
    mix = audio.mix(plan, tl, list(clips))
    out["mix"] = _h(np.round(np.asarray(mix["mix"]), 6).tobytes())
    return out


def snapshot() -> dict:
    from pta.agents import packager, reviewer
    from pta.render import scenes, style, subtitles
    cpi = json.loads((FIX / "cpi_u.json").read_text())["series"]
    load = {"cpi_u": cpi}.__getitem__
    s = _plan("s001-cpi-100-dollars.json")
    snap = {"short": _render(s, load), "short_title_bar": _render({**s, "title_bar": True}, load, 3),
            "long": _render(_plan("l001-cpi-100-dollars-by-decade.json"), load, 6)}
    sc = {}
    for k, sp in enumerate(SCENE_SPECS):
        for lt in (0.05, 0.6, 2.5):
            for i in (0, 1):  # the opening line is staged differently
                c = style.Canvas(1080, 1920, sp["type"] in scenes.INVERTED)
                spec = scenes.staged(sp, i, None)
                scenes.SCENES[sp["type"]](c, spec, lt, 4.0, {"load": load})
                sc[f"{k}:{sp['type']}:{lt}:{i}"] = _h(c.im.tobytes())
        sc[f"{k}:events"] = _h(json.dumps(scenes.events(sp, 4.0), sort_keys=True).encode())
    snap["scenes"] = sc
    snap["chunks"] = [subtitles.chunks(c) for c in CAPTIONS]
    snap["chunk_times"] = [[list(map(lambda x: round(x, 6) if isinstance(x, float) else x, t)) for t in subtitles.chunk_times(c, 3.0)]
                           for c in CAPTIONS]
    snap["spoken_len"] = [subtitles.spoken_len(w) for w in "$100 17% 2020 rent".split()]
    snap["language"] = [reviewer.check_language({"titles": [t], "script": [], "description": "", "cta": ""}) for t in TEXTS]
    snap["limits"] = [reviewer.length_limits({"format": f, "length_variant": v}) for f, v in (("short", None), ("long", None), ("long", "L"))]
    snap["notices"] = [packager.AI_DISCLOSURE, packager.NOT_ADVICE]
    return json.loads(json.dumps(snap))


def test_english_output_is_byte_identical_to_the_engine_before_language_bundles():
    got = snapshot()
    if os.environ.get("PTA_WRITE_GOLDEN") == "1":
        GOLDEN.write_text(json.dumps(got, indent=1, ensure_ascii=False) + "\n")
    want = json.loads(GOLDEN.read_text())
    diff = {k: v for k, v in got.items() if want.get(k) != v}
    assert not diff, f"English output moved: {sorted(diff)}"
