"""Scorecard (SYSTEM_SPEC 11, docs/OPERATIONS.md 18): each public video against the targets, a hypothesis for every
miss, and one remedy at a time that is tried on the next videos and then kept or dropped.

All of it is code over numbers we already collect (analyst, learner): no model is called and nothing is paid for.

Observe   7 days after going public, each metric of a video is MET, MISS or NA (no data, or under the view floor).
Diagnose  A miss is set beside the videos of the same format that met the target: first-line length, the line where
          the retention curve fell most, length, title. What comes out is a hypothesis with its evidence, never a cause.
Remedy    Nothing changes after one bad video. When the same metric missed in several of the latest videos and the
          same hypothesis recurs, ONE instruction goes to the Planner for the next few videos. A variable that a
          running experiment is already assigning is left alone.
Evaluate  When those videos are 7 days old their median is set against the median before. Kept when it moved by more
          than the earlier spread or reached the target; dropped otherwise. Both outcomes are recorded.
"""
from __future__ import annotations

import collections
import datetime as dt
import json
import sqlite3
import statistics

from ..core import config
from ..core.log import get_logger
from . import learner

log = get_logger("scorecard")
CONFIG_PATH = config.OPS / "config" / "targets.json"
JUDGED = ("MET", "MISS")
MANUAL = {"ctr": "impressionsCtr"}  # read by hand in YouTube Studio and stored with `pta metric-set`
# Hypothesis variables per metric, the most direct first
CANDIDATES = {"stayed": ("hook",), "intro_30s": ("hook",), "finish": ("drop_scene", "length"),
              "avg_viewed": ("drop_scene", "length"), "ctr": ("title",), "subs_per_1k": ("cta",)}
# A variable that an unfinished pre-registered experiment assigns is never changed by a remedy
EXPERIMENT_OF = {("short", "style"): "exp001-short-style", ("long", "thumbnail"): "exp002-long-thumbnail",
                 ("long", "length"): "exp005-long-length"}
ASSIGNED = {"stayed": ("style", "variant", "스타일 변형"), "ctr": ("thumbnail", "thumb_variant", "썸네일 변형"),
            "avg_viewed": ("length", "length_variant", "길이 변형")}
SIZES = {"hook": ("첫 줄", "단어"), "length": ("영상 길이", "초"), "title": ("제목", "자")}
VARIABLE_KO = {"hook": "첫 줄 길이", "drop_scene": "이탈이 몰린 장면의 줄 길이와 화면 전환", "length": "영상 길이",
               "title": "제목 길이와 앞머리", "cta": "마무리의 구독 이유"}
METRIC_EN = {"stayed": "share of viewers who did not swipe away", "finish": "share still watching at the end",
             "subs_per_1k": "subscribers gained per 1,000 views", "ctr": "impressions click-through rate",
             "intro_30s": "share still watching at 30 seconds", "avg_viewed": "average percentage viewed"}
FORMAT_KO = {"short": "쇼츠", "long": "롱폼"}


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text())


def _target(cfg: dict, fmt: str, metric: str) -> dict:
    return next(t for t in cfg["targets"][fmt] if t["metric"] == metric)


def _fmt(v: float | None, unit: str = "") -> str:
    return "N/A" if v is None else f"{v:.1f}".rstrip("0").rstrip(".") + unit


# ---------- observe
def measure(con: sqlite3.Connection, video_id: str, fmt: str, cfg: dict) -> dict:
    """metric -> (value, why it is missing). Read from the first snapshot at or after the judging age."""
    names = [t["metric"] for t in cfg["targets"][fmt]]
    age = con.execute("SELECT MIN(age_hours) a FROM metrics WHERE video_id=? AND age_hours>=? AND name='views'",
                      (video_id, cfg["judge_age_hours"])).fetchone()["a"]
    if age is None:
        return {n: (None, "7일 지표가 아직 없음") for n in names}
    m = {r["name"]: r["value"] for r in con.execute("SELECT name, value FROM metrics WHERE video_id=? AND age_hours=?", (video_id, age))}
    engaged, views = m.get("engagedViews"), m.get("views")
    base = engaged if engaged is not None else views  # plain views count every start, including a swipe past
    if base is None or base < cfg["min_views"]:
        return {n: (None, f"조회 {base or 0:,.0f}회로 {cfg['min_views']}회 미만") for n in names}
    d = learner.diagnose(con, video_id)
    out: dict = {}
    for n in names:
        if n == "stayed":
            out[n] = (100 * engaged / views, None) if engaged is not None and views else (None, "engagedViews를 API가 주지 않음")
        elif n in ("finish", "intro_30s"):
            out[n] = (100 * d["end" if n == "finish" else "hold"], None) if d else (None, "시청 지속 곡선이 아직 없음")
        elif n == "avg_viewed":
            v = m.get("averageViewPercentage")
            out[n] = (v, None) if v is not None else (None, "averageViewPercentage 없음")
        elif n == "subs_per_1k":
            g = m.get("subscribersGained")
            out[n] = (1000 * g / base, None) if g is not None else (None, "subscribersGained 없음")
        elif n in MANUAL:
            r = con.execute("SELECT value FROM metrics WHERE video_id=? AND name=? ORDER BY age_hours DESC LIMIT 1",
                            (video_id, MANUAL[n])).fetchone()
            out[n] = (r["value"], None) if r and r["value"] is not None else (None, f"Studio 값 필요(pta metric-set {video_id} {MANUAL[n]} <값>)")
        else:
            out[n] = (None, "계산 방법이 없는 지표")
    return out


def set_manual(con: sqlite3.Connection, video_id: str, name: str, value: float, cfg: dict | None = None) -> None:
    """A number only YouTube Studio shows (impressions click-through rate). Stored like a collected metric."""
    if name not in MANUAL.values():
        raise ValueError(f"수기로 넣는 지표는 {', '.join(MANUAL.values())} 뿐이다")
    if not 0 <= value <= 100:
        raise ValueError("백분율(0~100)로 넣는다")
    if not con.execute("SELECT 1 FROM publications WHERE video_id=?", (video_id,)).fetchone():
        raise ValueError(f"기록에 없는 영상: {video_id}")
    con.execute("INSERT OR REPLACE INTO metrics(video_id, age_hours, name, value) VALUES(?,?,?,?)",
                (video_id, (cfg or load_config())["judge_age_hours"], name, float(value)))
    con.commit()


# ---------- diagnose
def _features(con: sqlite3.Connection, video_id: str) -> dict:
    s = con.execute("SELECT hook, title, timing FROM scripts WHERE video_id=?", (video_id,)).fetchone()
    if not s:
        return {}
    t = json.loads(s["timing"]) if s["timing"] else {}
    d = learner.diagnose(con, video_id)
    return {"hook": len((s["hook"] or "").split()) or None, "title": len(s["title"] or "") or None, "length": t.get("total"),
            "first_scene": (t.get("types") or [None])[0], "drop": d["drop"] if d else None}


def _peers(con: sqlite3.Connection, video_id: str, fmt: str, metric: str) -> list[dict]:
    """Videos of the same format that met this target: what a miss is compared with."""
    rows = con.execute("SELECT s.video_id FROM scorecard s JOIN scripts c ON c.video_id=s.video_id WHERE s.metric=? AND s.status='MET' "
                       "AND c.format=? AND s.video_id<>?", (metric, fmt, video_id)).fetchall()
    return [_features(con, r["video_id"]) for r in rows]


def open_experiment(con: sqlite3.Connection, fmt: str, variable: str) -> str | None:
    exp = EXPERIMENT_OF.get((fmt, variable))
    if not exp:
        return None
    r = con.execute("SELECT result FROM experiments WHERE id=?", (exp,)).fetchone()
    return None if r is not None and r["result"] else exp


def explain(con: sqlite3.Connection, video_id: str, fmt: str, metric: str, cfg: dict) -> tuple[str | None, str]:
    """(variable, evidence in Korean) for one miss. The variable is None when nothing sets this video apart."""
    f, peers = _features(con, video_id), _peers(con, video_id, fmt, metric)
    found: list[tuple[str, str, str]] = []  # (variable, strength, text)
    notes: list[str] = []
    for var in CANDIDATES.get(metric, ()):
        if exp := open_experiment(con, fmt, var):
            notes.append(f"{VARIABLE_KO[var]}는 {exp}에서 실험 중이라 판정을 기다린다")
            continue
        if var in SIZES:
            what, unit = SIZES[var]
            mine, theirs = f.get(var), [p[var] for p in peers if p.get(var) is not None]
            if mine is None:
                continue
            if len(theirs) < cfg["min_peers"]:
                found.append((var, "single", f"{what} {mine:g}{unit}. 목표를 넘긴 영상이 {len(theirs)}편이라 비교 불가(관찰만)"))
            elif mine > (med := statistics.median(theirs)):
                found.append((var, "supported", f"{what}이 길다: {mine:g}{unit}, 목표를 넘긴 {len(theirs)}편의 중앙값 {med:g}{unit}"))
        elif var == "drop_scene":
            if k := f.get("drop"):
                found.append((var, "supported", f"가장 큰 이탈이 {k['line'] + 1}번째 줄({k['type']} 장면, {k['at_s']:g}초)에서 "
                                               f"{k['points']:g}%p"))
            else:
                notes.append("한 줄에 몰린 이탈은 없음")
        elif var == "cta":
            earlier = [t for t in cfg["targets"][fmt] if t["metric"] != metric and con.execute(
                "SELECT 1 FROM scorecard WHERE video_id=? AND metric=? AND status='MISS'", (video_id, t["metric"])).fetchone()]
            if earlier:
                return None, f"앞 단계({earlier[0]['label']})가 먼저 미달이다. 구독은 그 결과일 수 있어 따로 가설을 세우지 않는다"
            found.append((var, "single", "시청은 목표를 넘겼는데 구독이 적다. 구독 유도 문구는 비교할 기록이 없음(관찰만)"))
    scenes = [p["first_scene"] for p in peers if p.get("first_scene")]
    if f.get("first_scene") and len(scenes) >= cfg["min_peers"] and metric in ("stayed", "intro_30s"):
        top = max(set(scenes), key=scenes.count)
        if top != f["first_scene"]:
            notes.append(f"첫 장면 {f['first_scene']}(목표를 넘긴 영상은 주로 {top}). 첫 장면 반복 금지 규칙이 있어 보완 변수로 쓰지 않는다")
    if metric in ASSIGNED:
        var, col, label = ASSIGNED[metric]
        p = con.execute(f"SELECT {col} v FROM publications WHERE video_id=? AND status='PUBLIC'", (video_id,)).fetchone()
        if p and p["v"] and (exp := open_experiment(con, fmt, var)) and not any(exp in n for n in notes):
            notes.append(f"{label} {p['v']}({exp} 실험 중, 판정 대기)")
    pick = next((x for x in found if x[1] == "supported"), None) or next(iter(found), None)
    if not pick:
        return None, "; ".join(["목표를 넘긴 영상과 비교해 뚜렷이 다른 점이 없음: 가설 없음"] + notes)
    return pick[0], "; ".join([pick[2]] + notes)


def evaluate(con: sqlite3.Connection, now: dt.datetime, cfg: dict) -> list[dict]:
    """Judge every public video that is old enough. A MET or MISS is written once and never revised; an NA is tried
    again on every run, so a late curve or a Studio number entered later still gets judged."""
    new = []
    rows = con.execute("SELECT p.video_id, MIN(p.publish_at) publish_at, c.format FROM publications p JOIN scripts c ON c.video_id=p.video_id "
                       "WHERE p.status='PUBLIC' AND p.publish_at IS NOT NULL GROUP BY p.video_id ORDER BY publish_at").fetchall()
    for p in rows:
        fmt = p["format"]
        pub = dt.datetime.fromisoformat(p["publish_at"].replace("Z", "+00:00"))
        if fmt not in cfg["targets"] or (now - pub).total_seconds() / 3600 < cfg["judge_age_hours"]:
            continue
        have = {r["metric"]: r["status"] for r in con.execute("SELECT metric, status FROM scorecard WHERE video_id=?", (p["video_id"],))}
        if all(have.get(t["metric"]) in JUDGED for t in cfg["targets"][fmt]):
            continue
        vals = measure(con, p["video_id"], fmt, cfg)
        for t in cfg["targets"][fmt]:  # funnel order, so a later metric can see an earlier miss of the same video
            if have.get(t["metric"]) in JUDGED:
                continue
            value, note = vals[t["metric"]]
            status = "NA" if value is None else "MET" if value >= t["target"] else "MISS"
            variable = None
            if status == "MISS":
                variable, note = explain(con, p["video_id"], fmt, t["metric"], cfg)
            con.execute("INSERT OR REPLACE INTO scorecard(video_id, metric, value, target, status, variable, note) VALUES(?,?,?,?,?,?,?)",
                        (p["video_id"], t["metric"], value, t["target"], status, variable, note))
            if status != "NA":
                new.append({"video_id": p["video_id"], "format": fmt, "metric": t["metric"], "value": round(value, 2),
                            "target": t["target"], "status": status, "variable": variable, "note": note})
    con.commit()
    return new


# ---------- remedy
def patterns(con: sqlite3.Connection, fmt: str, cfg: dict) -> list[dict]:
    """Per metric, in funnel order: how many of the latest judged videos missed it, and the variable a remedy could
    change (None with the reason when there is none)."""
    recent = [r["video_id"] for r in con.execute(
        "SELECT s.video_id FROM scorecard s JOIN scripts c ON c.video_id=s.video_id JOIN publications p ON p.video_id=s.video_id "
        "AND p.status='PUBLIC' WHERE c.format=? AND s.status IN ('MET','MISS') GROUP BY s.video_id ORDER BY MAX(p.publish_at) DESC LIMIT ?",
        (fmt, cfg["pattern_window"]))]
    out = []
    for t in cfg["targets"][fmt]:
        rows = [r for v in recent for r in con.execute("SELECT * FROM scorecard WHERE video_id=? AND metric=? AND status IN ('MET','MISS')",
                                                       (v, t["metric"]))]
        misses = [r for r in rows if r["status"] == "MISS"]
        item = {"metric": t["metric"], "label": t["label"], "judged": len(rows), "misses": len(misses), "variable": None,
                "videos": [r["video_id"] for r in misses], "values": [r["value"] for r in rows]}
        if len(misses) < cfg["pattern_min_misses"]:
            item["reason"] = f"최근 {len(rows)}편 중 {len(misses)}편 미달: 한두 편으로는 바꾸지 않는다({cfg['pattern_min_misses']}편부터)"
        else:
            tried = {r["variable"] for r in con.execute("SELECT variable FROM remedies WHERE format=? AND metric=?", (fmt, t["metric"]))}
            order = CANDIDATES.get(t["metric"], ())
            count = collections.Counter(r["variable"] for r in misses if r["variable"] and r["variable"] not in tried
                                        and not open_experiment(con, fmt, r["variable"]))
            best = max(count, key=lambda v: (count[v], -order.index(v) if v in order else 0), default=None)
            if best and count[best] >= cfg["remedy_min_support"]:
                item["variable"], item["support"] = best, count[best]
            else:
                item["reason"] = ("같은 가설이 두 편 이상 겹치지 않았거나, 해당 변수가 이미 시도됐거나 실험 중이다"
                                  f"(시도한 변수: {', '.join(sorted(v for v in tried if v)) or '없음'})")
        out.append(item)
    return out


def _directive(con: sqlite3.Connection, fmt: str, metric: str, variable: str, videos: list[str], cfg: dict) -> tuple[str, str]:
    """(the one instruction for the Planner, its basis in Korean)."""
    mine = [_features(con, v) for v in videos]
    met = _peers(con, "", fmt, metric)
    if variable in SIZES:
        what, unit = SIZES[variable]
        a = [f[variable] for f in mine if f.get(variable) is not None]
        b = [p[variable] for p in met if p.get(variable) is not None]
        basis = f"미달 {len(a)}편의 {what} 중앙값 {statistics.median(a):g}{unit}"
        ref = statistics.median(b) if len(b) >= cfg["min_peers"] else None
        basis += (f", 목표를 넘긴 {len(b)}편은 {ref:g}{unit}" if ref is not None else
                  ", 목표를 넘긴 영상이 모자라 비교 없이 시험한다")
        if variable == "hook":
            cap = int(ref) if ref is not None else max(6, int(statistics.median(a)) - 3)
            return (f"Make the first spoken line at most {cap} words: the viewer's own stake and the key number, with no "
                    "setup sentence before it."), basis
        if variable == "title":
            cap = int(ref) if ref is not None else max(30, int(statistics.median(a)) - 5)
            return (f"Keep the title at or under {cap} characters and put the named job, city or key number inside its "
                    "first 30 characters."), basis
        return ("Keep this script at the short end of the length allowed for the format"
                + (f" (about {ref:.0f} seconds)." if ref is not None else ".")), basis
    if variable == "drop_scene":
        types = [f["drop"]["type"] for f in mine if f.get("drop")]
        top = max(set(types), key=types.count)
        return (f"In our recent {fmt} videos the steepest loss of viewers kept landing on `{top}` scenes. Wherever this script "
                f"uses a `{top}` scene, keep its line to one short clause and bring a new number or a change of picture with it."), \
            f"미달 {len(videos)}편 중 {types.count(top)}편에서 가장 큰 이탈이 {top} 장면"
    return ("When the `cta` is not already pointing at this week's long video, make it name what the next video computes as "
            "the reason to subscribe. No generic ask."), f"미달 {len(videos)}편 모두 시청 목표는 넘겼고 구독만 적었다"


def start_remedy(con: sqlite3.Connection, fmt: str, now: dt.datetime, cfg: dict) -> dict | None:
    """One remedy per format at a time, for the first metric of the funnel that keeps missing and has a usable variable."""
    if con.execute("SELECT 1 FROM remedies WHERE format=? AND status='ACTIVE'", (fmt,)).fetchone():
        return None
    p = next((x for x in patterns(con, fmt, cfg) if x["variable"]), None)
    if not p:
        return None
    directive, basis = _directive(con, fmt, p["metric"], p["variable"], p["videos"], cfg)
    base = statistics.median(p["values"])
    spread = statistics.median(abs(v - base) for v in p["values"])
    con.execute("INSERT INTO remedies(format, metric, variable, directive, basis, baseline, baseline_n, spread, started_at) "
                "VALUES(?,?,?,?,?,?,?,?,?)", (fmt, p["metric"], p["variable"], directive, basis, base, p["judged"], spread,
                                              now.isoformat(timespec="seconds")))
    con.commit()
    return {"format": fmt, "metric": p["metric"], "label": p["label"], "variable": p["variable"], "misses": p["misses"],
            "judged": p["judged"], "basis": basis, "videos": cfg["remedy_videos"]}


def judge(con: sqlite3.Connection, fmt: str, now: dt.datetime, cfg: dict) -> dict | None:
    """Close the active remedy once enough videos made under it have been judged, or when its window ran out."""
    r = con.execute("SELECT * FROM remedies WHERE format=? AND status='ACTIVE'", (fmt,)).fetchone()
    if not r:
        return None
    t = _target(cfg, fmt, r["metric"])
    vals = [x["value"] for x in con.execute(
        "SELECT s.value FROM remedy_videos v JOIN scorecard s ON s.video_id=v.video_id WHERE v.remedy_id=? AND s.metric=? "
        "AND s.status IN ('MET','MISS')", (r["id"], r["metric"]))]
    head = f"{t['label']}, 바꾼 것은 {VARIABLE_KO[r['variable']]}"
    if len(vals) >= cfg["remedy_videos"]:
        after = statistics.median(vals)
        kept = after > r["baseline"] and (after >= t["target"] or after - r["baseline"] > r["spread"])
        status = "ADOPTED" if kept else "REVERTED"
        result = (f"{head}: 적용 {len(vals)}편 중앙값 {_fmt(after, t['unit'])}, 이전 {r['baseline_n']}편 {_fmt(r['baseline'], t['unit'])}"
                  f"(목표 {_fmt(t['target'], t['unit'])}, 이전 편차 {_fmt(r['spread'])}). "
                  + ("채택: 계속 적용한다" if kept else "되돌림: 적용을 멈춘다") + ". 전후 비교라 인과로 단정하지 않는다")
    elif (now - dt.datetime.fromisoformat(r["started_at"])).days > cfg["remedy_window_days"]:
        status = "INCONCLUSIVE"
        result = (f"{head}: {cfg['remedy_window_days']}일 안에 판정할 수 있는 영상이 {len(vals)}편뿐({cfg['remedy_videos']}편 필요). "
                  "판정 불가로 닫고 적용을 멈춘다")
    else:
        return None
    con.execute("UPDATE remedies SET status=?, result=?, closed_at=? WHERE id=?", (status, result, now.isoformat(timespec="seconds"), r["id"]))
    con.execute("INSERT INTO lessons(kind, text) VALUES('remedy_result', ?)", (f"[{fmt}] {result}",))  # negative results stay too
    con.commit()
    return {"format": fmt, "status": status, "result": result}


def planner_context(con: sqlite3.Connection, fmt: str, video_id: str | None = None, only: set[str] | None = None) -> str | None:
    """What the Planner is told: the one change under test for this format, and the changes that were kept.
    With `video_id` the video is recorded as made under the active remedy, which is what the later judgement counts."""
    lines = []
    r = con.execute("SELECT * FROM remedies WHERE format=? AND status='ACTIVE'", (fmt,)).fetchone()
    if r and (only is None or r["variable"] in only):
        if video_id:
            con.execute("INSERT OR IGNORE INTO remedy_videos(remedy_id, video_id) VALUES(?,?)", (r["id"], video_id))
            con.commit()
        lines.append(f"One change is being tried in this format because several recent videos missed a viewer target "
                     f"({METRIC_EN.get(r['metric'], r['metric'])}). Apply it in this video. It is the only change of this kind; "
                     f"every channel rule still holds:\n- {r['directive']}")
    kept: dict = {}
    for a in con.execute("SELECT variable, directive FROM remedies WHERE format=? AND status='ADOPTED' ORDER BY id DESC", (fmt,)):
        if only is None or a["variable"] in only:
            kept.setdefault(a["variable"], a["directive"])  # the latest one per variable
    if r:
        kept.pop(r["variable"], None)
    if kept:
        lines.append("Changes that held up when we compared our own videos before and after. Keep applying them:\n"
                     + "\n".join(f"- {d}" for d in list(kept.values())[:3]))
    return "\n\n".join(lines) or None


# ---------- run and report
def run(con: sqlite3.Connection, now: dt.datetime | None = None, cfg: dict | None = None) -> dict:
    now = now or dt.datetime.now(dt.timezone.utc)
    cfg = cfg or load_config()
    out: dict = {"judged": evaluate(con, now, cfg)}
    for fmt in cfg["targets"]:
        if closed := judge(con, fmt, now, cfg):
            out.setdefault("closed", []).append(closed)
        if started := start_remedy(con, fmt, now, cfg):
            out.setdefault("started", []).append(started)
    return out


def lines(step: dict, cfg: dict | None = None) -> list[str]:
    """The owner's lines for one run: a verdict per newly judged video, a remedy started, a remedy closed."""
    cfg = cfg or load_config()
    out = []
    by_video: dict = {}
    for j in step.get("judged", []):
        by_video.setdefault(j["video_id"], []).append(j)
    for vid, js in by_video.items():
        miss = [j for j in js if j["status"] == "MISS"]
        if not miss:
            out.append(f"지표 판정: {vid} 목표 달성 {len(js)}/{len(js)}")
            continue
        parts = []
        for j in miss:
            t = _target(cfg, j["format"], j["metric"])
            parts.append(f"{t['label']} {_fmt(j['value'], t['unit'])}(목표 {_fmt(j['target'], t['unit'])}). 가설: {j['note']}")
        out.append(f"지표 판정: {vid} 목표 달성 {len(js) - len(miss)}/{len(js)}. 미달: " + " / ".join(parts))
    for s in step.get("started", []):
        out.append(f"보완 시작({FORMAT_KO.get(s['format'], s['format'])}): {s['label']}이 최근 {s['judged']}편 중 {s['misses']}편 미달. "
                   f"다음 {s['videos']}편에 한 가지만 바꾼다: {VARIABLE_KO[s['variable']]}. 근거: {s['basis']}")
    for c in step.get("closed", []):
        out.append(f"보완 판정({FORMAT_KO.get(c['format'], c['format'])}): {c['result']}")
    return out


def report(con: sqlite3.Connection, cfg: dict | None = None, limit: int = 10) -> str:
    """`pta scorecard`: targets, the latest videos against them, what keeps missing and the remedies."""
    cfg = cfg or load_config()
    out = []
    for fmt, targets in cfg["targets"].items():
        out.append(f"== {FORMAT_KO.get(fmt, fmt)} 목표: " + ", ".join(f"{t['label']} {_fmt(t['target'], t['unit'])} 이상" for t in targets))
        vids = [r["video_id"] for r in con.execute(
            "SELECT s.video_id FROM scorecard s JOIN scripts c ON c.video_id=s.video_id WHERE c.format=? GROUP BY s.video_id "
            "ORDER BY MIN(s.created_at) DESC, s.video_id DESC LIMIT ?", (fmt, limit))]
        if not vids:
            out.append("  판정할 영상 없음(공개 7일이 지나야 한다)")
        for v in vids:
            rows = {r["metric"]: r for r in con.execute("SELECT * FROM scorecard WHERE video_id=?", (v,))}
            cells = []
            for t in targets:
                r = rows.get(t["metric"])
                cells.append(f"{t['label']} " + ("N/A" if not r or r["status"] == "NA" else f"{_fmt(r['value'], t['unit'])} {'달성' if r['status'] == 'MET' else '미달'}"))
            out.append(f"  {v}: " + " | ".join(cells))
            out += [f"    - {_target(cfg, fmt, m)['label']}: {r['note']}" for m, r in rows.items()
                    if r["note"] and r["status"] != "MET" and any(t["metric"] == m for t in targets)]
        for p in patterns(con, fmt, cfg):
            if p["misses"]:
                out.append(f"  반복 여부 · {p['label']}: " + (f"보완 대상, 변수 {VARIABLE_KO[p['variable']]}" if p["variable"] else p["reason"]))
        for r in con.execute("SELECT * FROM remedies WHERE format=? ORDER BY id DESC LIMIT 5", (fmt,)):
            n = con.execute("SELECT COUNT(*) FROM remedy_videos WHERE remedy_id=?", (r["id"],)).fetchone()[0]
            out.append(f"  보완 #{r['id']} [{r['status']}] {_target(cfg, fmt, r['metric'])['label']} / {VARIABLE_KO[r['variable']]} / 적용 {n}편: "
                       + (r["result"] or f"{r['basis']}. 지시: {r['directive']}"))
    return "\n".join(out)
