"""Reviewer: the gate before packaging (SYSTEM_SPEC 6.4). A video that does not PASS cannot be packaged or uploaded.

Code checks come first (numbers against the datasets, policy wording, render, caption timing against the voice track).
In the test and prod environments the editor pass (`editor.py`, one Claude API call with rendered frames) then checks
spelling, narration against captions, statements without a data point, and the picture. If that pass cannot run, the
video fails: nothing is passed unread.
"""
from __future__ import annotations

import datetime as dt
import difflib
import json
import math
import re
import sqlite3
from collections import Counter
from pathlib import Path

from .. import calc, lang, rights
from .. import plan as planmod
from ..adapters.datasets import store
from ..core import config
from ..core.hashing import sha256_file
from ..render import audio, compose_ffmpeg, style, subtitles
from ..core.log import get_logger
from . import analysis, curiosity, editor, hookframe, legal, prechecks, producer

# 2: title/thumbnail numbers traced, promise_kept. 3: unique_insight, repetition checks. 4: one fixed series.
# 5: numbers_settled. 6: caption_sync measured on the voice track, description traced, editor pass (spelling,
#    narration = caption, every claim sourced, frames looked at) required outside dev; intro_delivers.
log = get_logger("reviewer")
REVIEWER_VERSION = "10"  # 10: legal checks (endorsement, commercial, description_terms, advice words, editor `legal` kind); 9: curiosity (plans stamped with plan["curiosity"]: surprising finding, question title, plain first line, pre-tax wording). 8: scene_values, data_period, text_hygiene (code checks, also run before rendering). 7: caption_words, and a caption may lead its words by 0.20 s (was 0.30)
SYNC_WINDOW = 0.02     # seconds per loudness window on the voice track
SYNC_ONSET = 0.20      # a caption may appear at most this long before its words start (0.30 until 2026-12-02; with captions
                       # on measured word starts the five videos made so far lead by 0.10 s at most)
WORD_TOLERANCE = 0.02  # shipped caption times against the times worked out from the measured word starts
SYNC_TAIL = 1.2        # a caption may stay this long after its last word (it is held through the pause that follows)
SYNC_UNCOVERED = 0.02  # share of speech with no caption on screen
EDITOR_ENVS = ("test", "prod")
EDITOR_CHECKS = {"spelling": ("spelling", "quality"), "caption_mismatch": ("narration_matches_caption", "facts"),
                 "unsupported_claim": ("claims_sourced", "facts"), "wrong_number": ("numbers_in_context", "facts"),
                 "visual": ("visual_qa", "quality"), "legal": ("legal_risk", "policy")}
# Word ranges follow from the time ranges at the measured pace of the voice: 171 words a minute including the
# pauses between lines (first real long-form render, 2026-12-01: 936 words came out at 5 min 28 s, under the floor).
# The word ranges are the English bundle's (lang.py); a channel in another language counts in its own unit.
WORDS = {"short": (80, 150), "long": (1050, 1450)}
SECONDS = {"short": (20.0, 60.0), "long": (360.0, 540.0)}
# exp005-long-length: the longer cut of a long-form video, marked by code with plan["length_variant"] == "L"
WORDS_L, SECONDS_L = (2100, 2500), (720.0, 900.0)


def length_limits(plan: dict) -> tuple[tuple[int, int], tuple[float, float]]:
    """(script length in the language's unit, seconds) a plan has to stay within."""
    band = lang.get()["review"]["length"]
    if plan.get("format") == "long" and plan.get("length_variant") == "L":
        return tuple(band["long_L"]), SECONDS_L
    return tuple(band[plan["format"]]), SECONDS[plan["format"]]
MAX_VOICE_GAP = 1.5
NUMBER_HOLD = 0.5  # seconds a counted-up number must stand at its true value before the cut
MAX_FREEZE = {"short": 2.0, "long": 3.0}
SIM_LIMIT, HOOK_LIMIT = 0.85, 0.80
# Repetition guard (YouTube channel monetization policy, "inauthentic content": mass-produced or repetitive
# videos made from a template with little variation; support.google.com/youtube/answer/1311392).
RECENT = 30                 # earlier videos every new one is compared with
DUP_DAYS = 14               # same data + same finding inside this window is a duplicate
TITLE_LIMIT = 0.80          # title shape (numbers blanked) too close to an earlier title
INSIGHT_LIMIT = 0.80
FRAME_LIMIT = 0.90          # scene-type sequence too close to one of the last FRAME_RECENT videos
FRAME_RECENT = 5
# The one fixed series (owner approval 2026-12-01, docs/GROWTH_STUDY.md): titles that start with this frame may repeat
# their structure, at most SERIES_MAX times in SERIES_DAYS days. Every other repetition check still applies to them,
# and no two episodes may rest on the same key number, however old.
SERIES = {"paycheck-vs-rent": "paycheck vs rent:"}
SERIES_MAX, SERIES_DAYS = 2, 7
OPENING_LINES = {"short": 2, "long": 4}  # where the title's promise must be delivered
# The promised number must be on its way by this second. Long: YouTube Analytics grades an intro by the share of
# viewers still watching at 30 s and ties a weak one to a title the opening did not match (docs/CRAFT_STUDY.md).
INTRO_SECONDS = {"short": 6.0, "long": 30.0}  # short: our own bound (two opening lines), no official figure exists
DATA_MAX_AGE_DAYS = 45

# English lists, kept for callers; the reviewer reads the active bundle's lists (lang.get()["review"]).
BANNED = [r"in today'?s video", r"let'?s dive in", r"buckle up", r"without further ado", r"smash that", r"you won'?t believe",
          r"\bshocking\b", r"\binsane\b", r"mind[- ]blowing", r"\bgame[- ]changer\b", r"\bsecret (trick|hack)\b"]
ADVICE = [r"\byou (should|need to|must|have to) (buy|sell|invest|move|quit|switch|refinance|save)\b", r"\b(buy|sell|invest) now\b",
          r"\bguaranteed\b", r"\bget rich\b", r"\b(best|top) (stock|stocks|crypto|investment)s?\b", r"\bi recommend\b",
          # 12-05 legal pass: telling a viewer what to do with money, or promising an outcome, is advice however worded
          r"\byou (should|need to|must|have to|ought to) (rent|lease|borrow|take out|apply for|negotiate|ask for|cancel|pay off|"
          r"put|spend|stop)\b", r"\b(don'?t|do not|never) (buy|sell|invest|rent|lease|borrow|refinance)\b",
          r"\b(risk[- ]free|can'?t lose|sure thing|passive income|financial freedom|get out of debt fast)\b",
          r"\bwill (make|save|earn) you\b", r"\b(this|my) (strategy|system|method) (will|can) (make|save)\b",
          r"\b(tax|legal|investment) (tip|hack|loophole)s?\b"]
ANECDOTE = [r"\bmy (friend|cousin|neighbou?r|wife|husband|mom|dad|boss|coworker)\b", r"\bi (once|remember|used to|personally)\b",
            r"\bwhen i was\b"]
TEXT_KEYS = {"title", "label", "note", "sub", "kicker", "text", "caption", "bite_label", "lines", "prefix", "suffix"}
NUM_KEYS = {"value", "add", "fade", "base", "bite_pct"}
_NUM = re.compile(r"(?<![\w.])(')?\$?(\d[\d,]*(?:\.\d+)?)")


def tokens(text: str) -> list[tuple[float, int, bool]]:
    """Numeric tokens as (value, decimals, is_abbreviated_year)."""
    out = []
    for m in _NUM.finditer(text):
        s = m.group(2).replace(",", "")
        out.append((float(s), len(s.split(".")[1]) if "." in s else 0, bool(m.group(1)) and len(s) == 2))
    return out


def _matches(tok: tuple[float, int, bool], dps: list[dict]) -> bool:
    v, dec, abbr = tok
    for dp in dps:
        x = planmod.dp_value(dp)
        if abbr and "literal" in dp and int(x) % 100 == int(v):
            return True
        if planmod.round_half_up(abs(x), dec) == v:
            return True
    return False


def _walk(node, key=None):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _walk(v, k)
    elif isinstance(node, list):
        for v in node:
            yield from _walk(v, key)
    else:
        yield key, node


def check_numbers(plan: dict, loader) -> list[str]:
    """Every number shown or captioned must trace to a data point recomputed from the dataset."""
    errs = []
    dps = plan["data_points"]
    for name, dp in dps.items():
        if "expr" in dp:
            if "value" not in dp:
                errs.append(f"data point {name}: no value")
                continue
            try:
                v = calc.evaluate(dp["expr"], loader)
            except calc.ExprError as e:
                errs.append(f"data point {name}: {e}")
                continue
            if abs(v - dp["value"]) > 1e-5 * max(1.0, abs(v)):
                errs.append(f"data point {name}: plan says {dp['value']}, dataset gives {v:.6f}")
    allv = list(dps.values())
    for line in plan["script"]:
        for tok in tokens(line.get("chapter", "")):
            if not _matches(tok, allv):
                errs.append(f"line {line['id']}: chapter title number {tok[0]:g} has no data point")
        missing = [f for f in line.get("facts", []) if f not in dps]
        if missing:
            errs.append(f"line {line['id']}: unknown facts {missing}")
        facts = [dps[f] for f in line.get("facts", []) if f in dps]
        for tok in tokens(line["cap"]):
            if not _matches(tok, facts):
                errs.append(f"line {line['id']}: caption number {tok[0]:g} is not backed by its facts")
        for key, val in _walk(line["scene"]):
            if key in TEXT_KEYS or (key == "value" and isinstance(val, str)):
                for tok in tokens(str(val)):
                    if not _matches(tok, allv):
                        errs.append(f"line {line['id']}: on-screen number {tok[0]:g} in {val!r} has no data point")
            elif key in NUM_KEYS and isinstance(val, (int, float)) and not isinstance(val, bool):
                dec = 0 if float(val).is_integer() else 6
                if not any(abs(planmod.dp_value(d) - val) < 1e-9 or planmod.round_half_up(abs(planmod.dp_value(d)), dec) == val
                           for d in allv):
                    errs.append(f"line {line['id']}: scene {key}={val} has no data point")
        ctr = line["scene"].get("counter")
        if ctr:
            for k in ("from", "to"):
                if not _matches((float(ctr[k]), 0, False), allv):
                    errs.append(f"line {line['id']}: counter {k}={ctr[k]} has no data point")
    return errs


def check_packaging_numbers(plan: dict) -> list[str]:
    """Titles, the description opening and the thumbnail may only show numbers that are data points of this plan."""
    errs = []
    dps = plan["data_points"]
    allv = list(dps.values())
    for t in plan["titles"]:
        errs += [f"title number {tok[0]:g} in {t!r} has no data point" for tok in tokens(t) if not _matches(tok, allv)]
    desc = plan.get("description", "")
    errs += [f"description number {tok[0]:g} has no data point" for tok in tokens(desc) if not _matches(tok, allv)]
    th = plan.get("thumbnail")
    if th:
        name = th["number"][1:].partition("|")[0]
        if name not in dps:
            errs.append(f"thumbnail number refers to unknown data point {name!r}")
        for key in ("label", "kicker"):
            errs += [f"thumbnail {key} number {tok[0]:g} has no data point" for tok in tokens(th.get(key, "")) if not _matches(tok, allv)]
    return errs


def check_promise(plan: dict) -> list[str]:
    """The title chosen before the script was written must be the title, and its key number must be
    stated in the opening lines (and be the thumbnail number). `plan` is the unresolved plan."""
    pk = plan.get("packaging")
    if not pk:
        return []
    errs = []
    dps, key = plan["data_points"], pk["key"]
    if plan["titles"][0] != pk["title"]:
        errs.append("title A is not the title chosen in the packaging step")
    if key not in dps:
        return errs + [f"promised key number {key!r} is not a data point"]
    n = OPENING_LINES[plan["format"]]
    shown = False
    for line in plan["script"][:n]:
        if key in line.get("facts", []) and (any(_matches(tok, [dps[key]]) for tok in tokens(line["cap"]))
                                              or f'"@{key}' in json.dumps(line["scene"])):
            shown = True
    if not shown:
        errs.append(f"the promised number ({key}) is not stated in the first {n} lines; the opening must deliver what the title promises")
    th = plan.get("thumbnail")
    if th and th["number"][1:].partition("|")[0] != key:
        errs.append("thumbnail number is not the promised key number")
    return errs


def check_intro(plan: dict, tl: dict) -> list[str]:
    """The line that states the title's promised number must start inside the opening seconds of the rendered
    (or estimated) timeline. `plan` is the unresolved plan; plans without a packaging step are not checked."""
    pk = plan.get("packaging")
    if not pk:
        return []
    first = next((i for i, line in enumerate(plan["script"]) if pk["key"] in line.get("facts", [])), None)
    if first is None:
        return []  # check_promise already reports a missing number
    limit = INTRO_SECONDS[plan["format"]]
    if tl["starts"][first] > limit:
        return [f"the promised number ({pk['key']}) is first stated at {tl['starts'][first]:.1f}s; it must start within the "
                f"first {limit:.0f}s, so shorten or drop what comes before it"]
    return []


def check_language(plan: dict) -> dict[str, list[str]]:
    th = plan.get("thumbnail") or {}
    text = " ".join([plan.get("description", ""), plan.get("cta", ""), *plan["titles"], th.get("label", ""), th.get("kicker", "")]
                    + [f"{line['say']} {line['cap']}" for line in plan["script"]]).lower()
    find = lambda pats: sorted({m.group(0) for p in pats for m in re.finditer(p, text)})  # noqa: E731
    r = lang.get()["review"]
    return {"banned": find(r["banned"]), "advice": find(r["advice"]), "anecdote": find(r["anecdote"])}


def _bigrams(text: str) -> Counter:
    w = re.findall(lang.get()["review"]["word_re"], text.lower())
    return Counter(zip(w, w[1:]))


def cosine(a: str, b: str) -> float:
    x, y = _bigrams(a), _bigrams(b)
    dot = sum(x[k] * y[k] for k in x.keys() & y.keys())
    n = math.sqrt(sum(v * v for v in x.values())) * math.sqrt(sum(v * v for v in y.values()))
    return dot / n if n else 0.0


def hook_shape(hook: str) -> str:
    return re.sub(r"[^a-z# ]", "", re.sub(r"\d[\d,.]*", "#", hook.lower())).strip()


def series_of(title: str | None) -> str | None:
    """Slug of the fixed series a title belongs to: the frame followed by words of its own."""
    t = " ".join((title or "").lower().split())
    return next((slug for slug, frame in SERIES.items() if t.startswith(frame) and len(t) > len(frame) + 3), None)


def series_closed(con: sqlite3.Connection, slug: str, video_id: str) -> bool:
    """True when the series already has its SERIES_MAX episodes inside the last SERIES_DAYS days."""
    rows = con.execute(f"SELECT title FROM scripts WHERE video_id<>? AND created_at >= datetime('now', '-{SERIES_DAYS} days')", (video_id,))
    return sum(series_of(r["title"]) == slug for r in rows) >= SERIES_MAX


def signature(plan: dict) -> dict:
    """What a video is made of, stored with its script and compared with later plans. `plan` is unresolved."""
    pk = plan.get("packaging") or {}
    key = plan["data_points"].get(pk.get("key", ""), {})
    m = plan.get("music") or {}
    return {"title": plan["titles"][0], "datasets": json.dumps(sorted({s["dataset"] for s in plan["sources"]})),
            "key_expr": re.sub(r"\s+", "", key.get("expr", "")) or None, "conclusion": plan.get("conclusion") or None,
            "insight": (plan.get("insight") or {}).get("text"), "scenes": json.dumps([line["scene"]["type"] for line in plan["script"]]),
            "music": f"{m.get('bpm', 96)}/{m.get('progression', 0)}"}


def check_insight(plan: dict) -> list[str]:
    """Every video must state the one new thing it tells the viewer, resting on a number computed from data
    that the script actually uses. `plan` is unresolved."""
    ins = plan.get("insight")
    if not ins:
        return ["no `insight`: state in one line what this video tells the viewer that no earlier video did"]
    dps = plan["data_points"]
    errs = [f"insight refers to unknown data point {f!r}" for f in ins["facts"] if f not in dps]
    facts = [dps[f] for f in ins["facts"] if f in dps]
    if not any("expr" in d for d in facts):
        errs.append("insight must rest on at least one number computed from a dataset (an expr data point), not only on literals")
    used = {f for line in plan["script"] for f in line.get("facts", [])}
    if not any(f in used for f in ins["facts"] if "expr" in dps.get(f, {})):
        errs.append("the computed number behind the insight never appears in the script")
    errs += [f"insight number {tok[0]:g} is not backed by its facts" for tok in tokens(ins["text"]) if not _matches(tok, facts)]
    return errs


def check_originality(plan: dict, con: sqlite3.Connection) -> list[str]:
    errs = []
    rows = con.execute(f"SELECT *, (created_at >= datetime('now', '-{DUP_DAYS} days')) AS recent FROM scripts WHERE video_id<>? "
                       f"ORDER BY created_at DESC, rowid DESC LIMIT {RECENT}", (plan["video_id"],)).fetchall()
    sig = signature(plan)
    ratio_of = lambda a, b: difflib.SequenceMatcher(None, a, b).ratio()  # noqa: E731
    seq = json.loads(sig["scenes"])
    series = series_of(sig["title"])
    if series and series_closed(con, series, plan["video_id"]):
        errs.append(f"series {series} already has {SERIES_MAX} episodes in the last {SERIES_DAYS} days")
    same_fmt = [r for r in rows if r["format"] == plan["format"]]
    for r in rows:
        if r["recent"] and r["datasets"] == sig["datasets"]:
            if sig["key_expr"] and r["key_expr"] == sig["key_expr"]:
                errs.append(f"same data and same key number as {r['video_id']} within {DUP_DAYS} days")
            elif sig["conclusion"] and r["conclusion"] and cosine(sig["conclusion"], r["conclusion"]) >= SIM_LIMIT:
                errs.append(f"same data and same conclusion as {r['video_id']} within {DUP_DAYS} days")
        if series and series_of(r["title"]) == series:
            if sig["key_expr"] and r["key_expr"] == sig["key_expr"] and not any(r["video_id"] in e for e in errs):
                errs.append(f"series episode rests on the same key number as {r['video_id']}")
        elif r["title"] and ratio_of(hook_shape(sig["title"]), hook_shape(r["title"])) >= TITLE_LIMIT:
            errs.append(f"title structure repeats {r['video_id']}")
        if sig["insight"] and r["insight"] and ratio_of(hook_shape(sig["insight"]), hook_shape(r["insight"])) >= INSIGHT_LIMIT:
            errs.append(f"insight repeats {r['video_id']}")
        if r["scenes"] and r["format"] == plan["format"] and json.loads(r["scenes"]) == seq:
            errs.append(f"same scene sequence as {r['video_id']}: the script frame is repeated")
    for r in same_fmt[:FRAME_RECENT]:
        if r["scenes"] and json.loads(r["scenes"]) != seq and ratio_of(json.loads(r["scenes"]), seq) >= FRAME_LIMIT:
            errs.append(f"scene sequence is nearly the same as {r['video_id']}: change the order and kinds of scenes")
    if same_fmt:
        last = same_fmt[0]
        if last["music"] and last["music"] == sig["music"]:
            errs.append(f"same music (bpm/progression {sig['music']}) as the previous {plan['format']} video {last['video_id']}")
        firsts = [json.loads(r["scenes"])[0] for r in same_fmt[:2] if r["scenes"]]
        if len(firsts) == 2 and firsts[0] == firsts[1] == seq[0]:
            errs.append(f"the last two {plan['format']} videos also opened on a {seq[0]} scene: open on a different one")
    text, hook = planmod.script_text(plan), hook_shape(plan["script"][0]["cap"])
    for r in rows:
        c = cosine(text, r["text"])
        if c >= SIM_LIMIT:
            errs.append(f"script similarity {c:.2f} with {r['video_id']} (limit {SIM_LIMIT})")
    for r in rows:
        ratio = difflib.SequenceMatcher(None, hook, hook_shape(r["hook"])).ratio()
        if ratio >= HOOK_LIMIT:
            errs.append(f"hook shape repeats {r['video_id']} ({ratio:.2f})")
    if rows:
        prev = rows[0]
        if plan.get("occupation") and plan["occupation"] == prev["occupation"]:
            errs.append(f"same occupation as previous video {prev['video_id']}")
        if plan.get("region") and plan["region"] != "US" and plan["region"] == prev["region"]:
            errs.append(f"same region as previous video {prev['video_id']}")
    return errs


def check_settled(plan: dict, tl: dict) -> list[str]:
    """Numbers that count up must reach their true value and hold it before the scene changes.

    s003 (2026-12-01) cut away mid-count and showed 33 hrs where the data said 71; every other check passed.
    """
    from ..render import scenes
    errs = []
    for i, line in enumerate(plan["script"]):
        span = tl["ends"][i] - tl["starts"][i]
        at = scenes.settle_time(scenes.staged(line["scene"], i, plan), span)
        if at == float("inf"):
            errs.append(f"line {line.get('id', i)}: a counter has two different ends but nothing on screen moves it, "
                        "so it shows its first value for the whole line")
        elif at is not None and span - at < NUMBER_HOLD:
            errs.append(f"line {line.get('id', i)}: numbers settle at {at:.2f}s of a {span:.2f}s scene (need {NUMBER_HOLD}s hold)")
    return errs


def parse_srt(text: str) -> list[tuple[float, float, str]]:
    def secs(ts: str) -> float:
        h, m, rest = ts.split(":")
        return int(h) * 3600 + int(m) * 60 + float(rest.replace(",", "."))
    out = []
    for block in text.strip().split("\n\n"):
        rows = block.splitlines()
        if len(rows) >= 3 and "-->" in rows[1]:
            a, b = (secs(x.strip()) for x in rows[1].split("-->"))
            out.append((a, b, " ".join(rows[2:])))
    return out


def check_sync(cues: list[tuple[float, float, str]], voice, sr: int) -> tuple[list[str], str]:
    """Measure the shipped captions against the narration track itself: every caption has its words under it,
    starts no earlier than SYNC_ONSET before them, and no speech runs without a caption."""
    import numpy as np
    w = max(1, int(sr * SYNC_WINDOW))
    n = len(voice) // w
    if not n or not cues:
        return ["no narration track or no captions to measure"], ""
    active = np.sqrt((np.asarray(voice[:n * w], dtype=float).reshape(n, w) ** 2).mean(axis=1)) > subtitles.PAUSE_LEVEL
    covered = np.zeros(n, dtype=bool)
    errs, worst = [], 0.0
    for a, b, text in cues:
        i, j = max(0, int(a / SYNC_WINDOW)), min(n, int(math.ceil(b / SYNC_WINDOW)))
        covered[max(0, i - 5):min(n, j + 5)] = True  # 0.1 s of grace on both sides
        seg = active[i:j]
        if not seg.any():
            errs.append(f"caption {text!r} at {a:.2f}s is on screen while nobody speaks")
            continue
        onset = float(np.argmax(seg)) * SYNC_WINDOW
        worst = max(worst, onset)
        if onset > SYNC_ONSET:
            errs.append(f"caption {text!r} at {a:.2f}s appears {onset:.2f}s before its words")
        else:
            tail = (len(seg) - 1 - int(np.flatnonzero(seg)[-1])) * SYNC_WINDOW
            if tail > SYNC_TAIL:
                errs.append(f"caption {text!r} at {a:.2f}s stays up {tail:.2f}s after its last word")
    bare = float((active & ~covered).sum()) / max(1, int(active.sum()))
    if bare > SYNC_UNCOVERED:
        errs.append(f"{bare:.1%} of the narration has no caption on screen")
    return errs, f"{len(cues)} captions measured on the voice track; earliest lead {worst:.2f}s, speech without caption {bare:.1%}"


def check_words(plan: dict, tl: dict, cues: list[tuple[float, float, str]]) -> tuple[list[str], str]:
    """Every caption sits on the measured start of its first word. `check_sync` hears only where the voice stops and
    starts; between two pauses a caption could be a second off and pass (measured 2026-12-02: the estimate was more
    than 0.3 s off on 127 of 1,436 captions, 1.7 s at worst). So a line whose captions are estimated does not pass,
    and the shipped subtitle file must carry the word-timed times."""
    lines, words = plan["script"], tl.get("words") or [None] * len(plan["script"])
    if not any(words):
        return ["the voice model gave no word times for this render (onnx or kokoro-onnx>=0.6 missing where it was made); "
                "every caption is an estimate"], ""
    errs = []
    for k, line in enumerate(lines):
        name = line.get("id", k)
        if not words[k]:
            errs.append(f"line {name}: no word times (the line is too long for one pass of the voice model; split it)")
        elif subtitles.word_times(line["cap"], tl["durs"][k], line.get("say", ""), words[k], tl["pauses"][k]) is None:
            errs.append(f"line {name}: the caption cannot be put on the spoken words; make 'cap' say the same words as 'say', "
                        f"numbers aside: {line['cap'][:80]!r}")
    want = parse_srt(subtitles.srt(lines, tl["starts"], tl["durs"], tl["pauses"], words))
    if len(want) != len(cues):
        errs.append(f"subs.srt has {len(cues)} captions, the word times give {len(want)}; render again")
    else:
        off = [(abs(a - c), text) for (a, _, text), (c, _, _) in zip(want, cues) if abs(a - c) > WORD_TOLERANCE]
        errs += [f"caption {text!r} is {d:.2f}s away from the start of its first word; render again" for d, text in off[:5]]
    return errs, f"{len(cues)} captions on the measured start of their first word, {len(lines)} of {len(lines)} lines"


def check_layout(plan: dict, tl: dict, load) -> list[str]:
    """Re-render three moments of every line and report text drawn partly outside the frame or stage."""
    from ..render import frames
    style.OVERFLOW.clear()
    style.TRACK_OVERFLOW = True
    try:
        for i, start in enumerate(tl["starts"]):
            span = tl["ends"][i] - start
            for frac in (0.35, 0.7, 0.97):
                frames.render_frame(plan, tl, int((start + span * frac) * style.FPS), load)
    finally:
        style.TRACK_OVERFLOW = False
        style.TEXT_BOXES.clear()
    return [f"text runs off the frame: {s!r}" for s in sorted(style.OVERFLOW)] + check_title_bar(plan)


CAPTION_PAD = 4  # px kept clear around the caption's letters


def caption_band() -> tuple[float, float]:
    """Top and bottom (virtual px) of the short's caption row: the tallest letters and descenders of the caption
    type at full size, its drop shadow (+4) and a margin. Scene text inside it collides with the caption."""
    x0, y0, x1, y1 = style.font(style.CAPTION_SIZE).getbbox("ÅHgjy", anchor="lm")
    return style.CAPTION_Y + y0 - CAPTION_PAD, style.CAPTION_Y + y1 + 4 + CAPTION_PAD


def caption_clear(plan: dict, tl: dict, load) -> list[dict]:
    """Scene text drawn on the caption row of a short, at the same three moments of every line as check_layout:
    [{"line", "t", "text", "px"}], px = rows of overlap. s009 (2026-12-05): a 137-square grid pushed its counter onto
    the caption and the frame review sent the plan back for a rewrite. Shadow for now: it changes no verdict."""
    from ..render import frames
    if plan.get("format") != "short":
        return []
    top, bottom = caption_band()
    found: dict[tuple, dict] = {}
    style.TRACK_OVERFLOW = True
    try:
        for i, start in enumerate(tl["starts"]):
            span = tl["ends"][i] - start
            for frac in (0.35, 0.7, 0.97):
                style.TEXT_BOXES.clear()
                t = start + span * frac
                frames.render_frame(plan, tl, int(t * style.FPS), load)
                for s, y0, y1 in style.TEXT_BOXES:
                    if y0 < bottom and y1 > top:
                        px = round(min(y1, bottom) - max(y0, top))
                        key = (i, s)
                        if key not in found or px > found[key]["px"]:
                            found[key] = {"line": plan["script"][i].get("id", i), "t": round(t, 2), "text": s, "px": px}
    finally:
        style.TRACK_OVERFLOW = False
        style.OVERFLOW.clear()
        style.TEXT_BOXES.clear()
    return list(found.values())


def check_title_bar(plan: dict) -> list[str]:
    """The fixed title band shows titles[0] and nothing else, so it can only fail by not fitting."""
    from ..render import frames
    if plan.get("format") != "short" or not plan.get("title_bar"):
        return []
    rows, size = frames.title_rows(plan["titles"][0])
    if size < style.TITLE_SIZE_FLOOR:
        return [f"title is too long for the title band ({' / '.join(rows)!r} needs {size} px type, the smallest allowed is "
                f"{style.TITLE_SIZE_FLOOR}): shorten titles[0]"]
    return []


def preflight(prep: dict) -> list[str]:
    """The review checks that need no picture, run on producer.prepare() before the frames are drawn. Returns
    "check: evidence" lines under the same check names as review(); empty means go on and render. It replaces
    nothing: review() runs every check again on the finished file. No API call."""
    raw, plan, tl = prep["raw"], prep["plan"], prep["tl"]
    load = prep["data"].__getitem__
    found: list[tuple[str, list[str]]] = [("numbers_vs_source", check_numbers(plan, load))]
    wording = check_language(plan)
    found += [("banned_phrases", wording["banned"]), ("advice_language", wording["advice"]), ("fake_anecdote", wording["anecdote"]),
              ("packaging_numbers", check_packaging_numbers(raw)), ("promise_kept", check_promise(raw)),
              ("intro_delivers", check_intro(raw, tl)), ("unique_insight", check_insight(raw)),
              ("curiosity", curiosity.check(raw, tl)),
              ("endorsement", legal.endorsement(raw)), ("commercial", legal.commercial(raw))]
    words, unit = lang.script_length([line["say"] for line in plan["script"]]), lang.get()["review"]["unit"]
    (wlo, whi), (lo, hi) = length_limits(plan)
    found.append(("word_count", [] if wlo <= words <= whi else [f"{words} {unit}, expected {wlo}-{whi}"]))
    found.append(("container", [] if lo <= tl["total"] <= hi else [f"duration {tl['total']:.1f}s outside {lo}-{hi}s"]))
    found.append(("numbers_settled", check_settled(plan, tl)))
    found += [("scene_values", prechecks.scene_values(plan)), ("data_period", prechecks.data_period(plan, prep["data"])),
              ("text_hygiene", prechecks.text_hygiene(plan))]
    found.append(("layout_overflow", check_layout(plan, tl, load)))
    cues = parse_srt(prep["srt"])
    found.append(("caption_sync", check_sync(cues, prep["tracks"]["voice"], audio.SR)[0]))
    found.append(("caption_words", check_words(plan, tl, cues)[0]))
    return [f"{name}: {'; '.join(problems)}" for name, problems in found if problems]


def review(video_id: str, con: sqlite3.Connection, write: bool = True, *, env: str | None = None, client=None) -> dict:
    """`env`: test and prod require the editor pass (paid Claude API call); dev runs the code checks only."""
    env = env or config.APP_ENV
    out = producer.latest(video_id)
    manifest = json.loads((out / "render_manifest.json").read_text())
    raw = planmod.load_raw(out / "plan.json")
    plan = planmod.resolve(raw)
    tl = json.loads((out / "timeline.json").read_text())
    fmt = plan["format"]
    checks: list[dict] = []

    def add(name: str, kind: str, problems: list[str] | None, ok_evidence: str, result: str | None = None) -> None:
        res = result or ("FAIL" if problems else "PASS")
        checks.append({"name": name, "kind": kind, "result": res,
                       "evidence": "; ".join(problems) if problems else ok_evidence})

    # 1 integrity: reviewed file is the rendered file
    video = out / "video.mp4"
    sha = sha256_file(video)
    add("artifact_hash", "integrity", [] if sha == manifest["files"]["video.mp4"] and planmod.plan_hash(raw) == manifest["plan_sha256"]
        else ["video or plan changed after render"], f"video.mp4@{sha[:12]}")

    # 2 numbers vs source
    cache, metas = {}, {}
    for ds in producer.used_datasets(plan):
        cache[ds], metas[ds] = store.load(ds)
    stale = [f"dataset {d} changed since render" for d in metas if metas[d]["sha256"] != manifest["datasets"][d]["sha256"]]
    n_expr = sum("expr" in d for d in plan["data_points"].values())
    add("numbers_vs_source", "facts", stale + check_numbers(plan, cache.__getitem__),
        f"{n_expr} computed values re-derived from dataset, all caption and on-screen numbers traced")
    age = [f"{d} retrieved {m['retrieved']} (> {DATA_MAX_AGE_DAYS} days)" for d, m in metas.items()
           if (dt.date.today() - dt.date.fromisoformat(m["retrieved"])).days > DATA_MAX_AGE_DAYS]
    add("data_freshness", "facts", age, "; ".join(f"{d} thru {m['last']}, retrieved {m['retrieved']}" for d, m in metas.items()))
    checked = {d: m["primary_check"] for d, m in metas.items() if m.get("primary_check")}
    mirror = [d for d, m in metas.items() if not m["is_primary_source"] and d not in checked]
    note = "; ".join(f"{d}: {c['overlap_rows']} rows {c['overlap_first']}..{c['overlap_last']} identical to publisher, older history from mirror"
                     for d, c in checked.items())
    add("primary_source", "facts", None,
        (f"{mirror} fetched from a mirror, spot-check key values against the publisher before upload" if mirror
         else note or "all from primary source"),
        "WARN" if mirror else "PASS")

    # 3 language, policy
    wording = check_language(plan)
    add("banned_phrases", "quality", wording["banned"], "none found")
    add("advice_language", "policy", wording["advice"], "no advice or investment language")
    add("fake_anecdote", "policy", wording["anecdote"], "no first-person or invented-person anecdotes")
    disc = []
    if manifest["tts"]["engine"] != "none" and not plan["disclosure"]["ai_voice"]:
        disc.append("synthetic narration used but disclosure.ai_voice is false")
    if plan["disclosure"]["realistic_synthetic_footage"]:
        disc.append("realistic synthetic footage is outside the approved style preset; needs owner approval and the YouTube altered-content label")
    add("ai_disclosure", "policy", disc, "AI voice disclosed; no realistic synthetic footage (code-rendered charts only)")
    add("endorsement", "policy", legal.endorsement(raw), "no wording that makes a data publisher endorse or recommend anything")
    add("commercial", "policy", legal.commercial(raw), "no links, sponsor, affiliate or promo wording (no paid promotion declared)")
    from .packager import build_description
    add("description_terms", "policy", legal.description_terms(build_description(raw, manifest, metas), metas),
        "description carries the data providers' required notices, the AI-voice line and the not-advice line")
    src = [] if plan["source_line"].lower().startswith("source") else ["source_line must start with 'Source'"]
    add("source_on_screen", "policy", src, plan["source_line"])
    t = plan["titles"]
    add("packaging_numbers", "facts", check_packaging_numbers(raw), "title and thumbnail numbers traced to data points")
    add("promise_kept", "quality", check_promise(raw),
        f"opening states the promised number ({raw['packaging']['key']})" if raw.get("packaging") else
        "no packaging step recorded for this plan", None if raw.get("packaging") else "NA")
    add("intro_delivers", "quality", check_intro(raw, tl),
        f"promised number starts within {INTRO_SECONDS[fmt]:.0f}s" if raw.get("packaging") else "no packaging step recorded for this plan",
        None if raw.get("packaging") else "NA")
    add("curiosity", "quality", curiosity.check(raw, tl),
        f"rules {raw.get('curiosity')}: surprising finding against an obvious measure, question title, plain first line" if raw.get("curiosity") else
        "plan made before the curiosity rules", None if raw.get("curiosity") else "NA")
    add("titles", "quality", (["A/B titles are identical"] if t[0].strip().lower() == t[1].strip().lower() else [])
        + [f"title is all caps: {x}" for x in t if x.isupper()], " | ".join(t))

    # 4 originality
    add("unique_insight", "originality", check_insight(raw), (raw.get("insight") or {}).get("text", ""))
    add("originality", "originality", check_originality(raw, con),
        f"compared with {con.execute('SELECT COUNT(*) FROM scripts WHERE video_id<>?', (video_id,)).fetchone()[0]} earlier scripts")

    # 5 rights
    add("rights", "rights", rights.problems(con, manifest["asset_ids"]), f"{len(manifest['asset_ids'])} assets cleared: " + ", ".join(manifest["asset_ids"]))

    # 6 script shape
    words, unit = lang.script_length([line["say"] for line in plan["script"]]), lang.get()["review"]["unit"]
    lo, hi = length_limits(plan)[0]
    add("word_count", "quality", [] if lo <= words <= hi else [f"{words} {unit}, expected {lo}-{hi}"], f"{words} {unit}")
    max_chars = lang.get()["caption"]["max_chars"]
    long_caps = [c for line in plan["script"] for _, _, c in subtitles.chunk_times(line["cap"], 1.0) if len(c) > max_chars]
    add("caption_length", "quality", [f"caption chunk over {max_chars} chars: {c!r}" for c in long_caps], "all chunks fit")
    gaps = [f"{tl['starts'][i + 1] - (tl['starts'][i] + tl['durs'][i]):.2f}s silence after line {i}" for i in range(len(tl["starts"]) - 1)
            if tl["starts"][i + 1] - (tl["starts"][i] + tl["durs"][i]) > MAX_VOICE_GAP]
    add("narration_gaps", "quality", gaps, f"no gap over {MAX_VOICE_GAP}s")

    # 7 render
    p = compose_ffmpeg.probe(video)
    w, h = style.FORMATS[fmt]
    bad = []
    if (p["width"], p["height"]) != (w, h):
        bad.append(f"resolution {p['width']}x{p['height']}")
    if abs(p["fps"] - style.FPS) > 0.01:
        bad.append(f"fps {p['fps']}")
    if p["vcodec"] != "h264" or p["pix_fmt"] != "yuv420p" or p["acodec"] != "aac":
        bad.append(f"codecs {p['vcodec']}/{p['pix_fmt']}/{p['acodec']}")
    if abs(p["duration"] - tl["total"]) > 0.25:
        bad.append(f"duration {p['duration']:.2f}s vs timeline {tl['total']:.2f}s")
    lo, hi = length_limits(plan)[1]
    if not lo <= p["duration"] <= hi:
        bad.append(f"duration {p['duration']:.1f}s outside {lo}-{hi}s")
    add("container", "quality", bad, f"{p['width']}x{p['height']} {p['fps']:.0f}fps {p['vcodec']}/{p['acodec']} {p['duration']:.1f}s {p['size_bytes'] / 1e6:.1f}MB")
    loud = compose_ffmpeg.measure_loudness(video)
    lb = []
    if abs(loud["input_i"] - compose_ffmpeg.TARGET_LUFS) > 1.0:
        lb.append(f"integrated loudness {loud['input_i']} LUFS, target {compose_ffmpeg.TARGET_LUFS}±1")
    if loud["input_tp"] > -1.0:
        lb.append(f"true peak {loud['input_tp']} dBTP > -1.0")
    add("loudness", "quality", lb, f"{loud['input_i']} LUFS, true peak {loud['input_tp']} dBTP")
    fr = compose_ffmpeg.freeze_spans(video, MAX_FREEZE[fmt])
    add("frozen_picture", "quality", [f"picture frozen {a:.1f}-{b:.1f}s" for a, b in fr], f"no still span over {MAX_FREEZE[fmt]}s")
    add("numbers_settled", "facts", check_settled(plan, tl), f"counted numbers hold their true value at least {NUMBER_HOLD}s")
    add("scene_values", "facts", prechecks.scene_values(plan), "every counter ends on the value of its own scene")
    add("data_period", "facts", prechecks.data_period(plan, cache), "months named in the script exist in the data; no unbroken-record claim over a gap")
    add("text_hygiene", "quality", prechecks.text_hygiene(plan), "no placeholders, doubled words or unbalanced quotes in anything shown or said")
    add("layout_overflow", "quality", check_layout(plan, tl, cache.__getitem__), f"no clipped text in {3 * len(tl['starts'])} sampled frames")
    vp = out / "voice.wav"
    if vp.exists():
        import soundfile as sf
        voice, sr = sf.read(vp, dtype="float64")
        problems, measured = check_sync(parse_srt((out / "subs.srt").read_text()), voice, sr)
        add("caption_sync", "quality", problems, measured)
    else:
        add("caption_sync", "quality", ["voice.wav is missing from this render; render again"], "")
    problems, measured = check_words(plan, tl, parse_srt((out / "subs.srt").read_text()))
    add("caption_words", "quality", problems, measured)

    # 8 editor pass: what code cannot read. Required outside dev; a pass that did not run is a failure, not a skip.
    names = list(EDITOR_CHECKS.values())
    if env not in EDITOR_ENVS:
        for name, kind in names:
            add(name, kind, None, f"editor pass runs in {'/'.join(EDITOR_ENVS)} only; look at {out / 'contact_sheet.png'}", "NA")
    elif any(c["result"] == "FAIL" for c in checks):
        for name, kind in names:
            add(name, kind, None, "not run: fix the failed code checks first (the verdict is already not PASS)", "NA")
    else:
        try:
            ed = editor.review(con, raw, plan, tl, metas, video, client=client, video_id=video_id)
        except Exception as e:  # noqa: BLE001  unread is never passed
            for name, kind in names:  # an unread video is held for another try (REVISE), not judged a policy breach
                add(name, "quality" if kind == "policy" else kind, [f"editor pass did not run ({type(e).__name__}: {str(e)[:160]}); the video is held"], "")
        else:
            for k, (name, kind) in EDITOR_CHECKS.items():
                hits = [f"{i['where']}: {i['quote']!r} - {i['problem']}" for i in ed["issues"] if i["kind"] == k]
                add(name, kind, hits, f"editor read {ed['lines']} lines and looked at {ed['frames']} frames: nothing found")

    fails = [c for c in checks if c["result"] == "FAIL"]
    verdict = "PASS" if not fails else ("REJECT" if any(c["kind"] == "policy" for c in fails) else "REVISE")
    result = {"video_id": video_id, "version": manifest["version"], "verdict": verdict, "reviewer_version": REVIEWER_VERSION,
              "reviewed_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
              "video_sha256": sha, "plan_sha256": manifest["plan_sha256"],
              "new_information": (raw.get("insight") or {}).get("text"), "opening": hookframe.record(raw), "checks": checks,
              "revision_requests": [f"{c['name']}: {c['evidence']}" for c in fails]}
    if write:
        (out / "review.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
        try:  # analysis P1 is a shadow record next to review.json: it never changes `result`, and its failure never blocks a review
            analysis.write(out)
        except Exception as e:  # noqa: BLE001
            log.warning(f"analysis.json not written: {type(e).__name__}: {str(e)[:120]}", extra={"video_id": video_id})
    return result
