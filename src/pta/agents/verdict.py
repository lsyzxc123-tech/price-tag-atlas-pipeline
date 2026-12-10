"""First-metrics verdict (docs/OPERATIONS.md 18): one report over every public video that says where the numbers
point (script, design, topic, length) and what to decide next, or that the sample is too small to say.

Code over numbers we already collect (analyst, learner, scorecard): no model is called and nothing is paid for.
Every figure is tagged [실측] (read from YouTube), [추정] (our own reading of measured numbers) or N/A. Estimated
revenue is never used as a result. Below the sample floors the answer is 판단 보류, never a guess.

Config (optional, OPS/config/verdict.json) overrides DEFAULTS.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
import statistics

from ..core import config
from ..core.log import get_logger
from . import learner, scorecard

log = get_logger("verdict")
KST = dt.timezone(dt.timedelta(hours=9))
DEFAULTS = {
    "min_age_hours": 48,          # a snapshot younger than this says nothing
    "min_views": 100,             # same floor as the scorecard
    "min_group": 3,               # videos a verdict about one format or one side of a split needs
    "design_cutoff": "2026-12-04T04:32:53Z",  # render look v9 reached main (renders made after it are 'v9')
    "design_label": "v9",
    "cut_window_s": 2.0,          # a drop this close after a cut counts as 'at the cut'
    "script_share": 0.6,          # share of judged videos with a script cause that recommends a stronger script model
    "shorts_quality_share": 0.67,  # share of shorts meeting retention targets before a second daily short is worth testing
    "model_cost_usd": "10~20",
}
TAG = {"m": "[실측]", "e": "[추정]"}
HOLD = "판단 보류"


def load_config() -> dict:
    p = config.OPS / "config" / "verdict.json"
    return {**DEFAULTS, **(json.loads(p.read_text()) if p.exists() else {})}


def _med(xs: list[float]) -> float | None:
    return statistics.median(xs) if xs else None


def _n(v: float | None, unit: str = "") -> str:
    return "N/A" if v is None else (f"{v:.1f}".rstrip("0").rstrip(".") + unit)


def _parse(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")) if "T" in s else dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc)


# ---------- observe
def snapshot(con: sqlite3.Connection, video_id: str) -> dict | None:
    """Latest metric snapshot (2, 7 or 28 days) as {name: value, 'age_hours': n}."""
    age = con.execute("SELECT MAX(age_hours) a FROM metrics WHERE video_id=? AND name='views'", (video_id,)).fetchone()["a"]
    if age is None:
        return None
    m = {r["name"]: r["value"] for r in con.execute("SELECT name, value FROM metrics WHERE video_id=? AND age_hours=?", (video_id, age))}
    m["age_hours"] = age
    return m


def era(con: sqlite3.Connection, video_id: str, uploaded_at: str | None, cfg: dict) -> str | None:
    """'before' or 'after' the design cutoff, by when the uploaded render was made (artifacts table). None when unknown."""
    rows = [r["t"] for r in con.execute("SELECT MIN(created_at) t FROM artifacts WHERE video_id=? AND stage='produce' GROUP BY version", (video_id,))]
    if not rows:
        return None
    made = sorted(_parse(t) for t in rows)
    if uploaded_at:
        up = _parse(uploaded_at)
        prior = [t for t in made if t <= up]
        made = prior or made
    return "after" if made[-1] >= _parse(cfg["design_cutoff"]) else "before"


def collect(con: sqlite3.Connection, cfg: dict, targets: dict) -> list[dict]:
    out = []
    for p in con.execute("SELECT * FROM publications WHERE status='PUBLIC' ORDER BY publish_at, video_id").fetchall():
        m = snapshot(con, p["video_id"])
        s = con.execute("SELECT * FROM scripts WHERE video_id=?", (p["video_id"],)).fetchone()
        fmt = p["format"] or (s["format"] if s else None)
        if not m or not fmt:
            out.append({"video_id": p["video_id"], "format": fmt, "age_h": None, "views": None})
            continue
        views, engaged = m.get("views"), m.get("engagedViews")
        base = engaged if engaged is not None else views
        d = learner.diagnose(con, p["video_id"])
        ctr = con.execute("SELECT value FROM metrics WHERE video_id=? AND name='impressionsCtr' ORDER BY age_hours DESC LIMIT 1",
                          (p["video_id"],)).fetchone()
        gained = m.get("subscribersGained")
        api = con.execute("SELECT value FROM metrics WHERE video_id=? AND name='apiViews' AND age_hours=0", (p["video_id"],)).fetchone()
        v = {"video_id": p["video_id"], "format": fmt, "age_h": m["age_hours"], "views": views, "base": base,
             "engaged": engaged, "api_views": api["value"] if api else None,
             "stayed": 100 * engaged / views if engaged is not None and views else None,
             "finish": 100 * d["end"] if d else None, "hold": 100 * d["hold"] if d else None,
             "avg_viewed": m.get("averageViewPercentage"),
             "subs_per_1k": 1000 * gained / base if gained is not None and base else None,
             "ctr": ctr["value"] if ctr and ctr["value"] is not None else None,
             "drop": d["drop"] if d else None, "length": None, "title": s["title"] if s else None,
             "occupation": s["occupation"] if s else None, "region": s["region"] if s else None,
             "style": p["variant"], "title_bar": p["title_variant"], "topic_slot": p["topic_slot"],
             "era": era(con, p["video_id"], p["created_at"], cfg)}
        if s and s["timing"]:
            t = json.loads(s["timing"])
            v["length"] = t.get("total")
            if v["drop"]:  # seconds from the cut that starts the line the drop sits in
                v["drop"]["after_cut_s"] = round(v["drop"]["at_s"] - t["starts"][v["drop"]["line"]], 1)
        v["judgeable"] = (m["age_hours"] >= cfg["min_age_hours"] and base is not None and base >= cfg["min_views"])
        v["metrics"] = {t["metric"]: v.get(t["metric"]) for t in targets.get(fmt, [])}
        out.append(v)
    return out


def audience_axes(v: dict) -> int | None:
    """Audience axes in the topic: occupation and city/region each count one (0 = nationwide). None when the script row is missing."""
    if v.get("title") is None and v.get("occupation") is None and v.get("region") is None:
        return None
    return int(bool(v.get("occupation"))) + int(bool(v.get("region")))


def exp008_lines(vs: list[dict], cfg: dict) -> list[str]:
    """Read-only table for exp008 with one extra column, the audience axis count. Exploratory: assignment, metric and the
    adopt rule of exp008 are untouched, and a small sample never supports a causal or 'better performer' claim."""
    longs = [v for v in vs if v["format"] == "long" and v.get("topic_slot") in ("T", "B")]
    if not longs:
        return []
    out = ["## exp008 롱폼 주제 슬롯 + 청중축 열 (탐색적 분석)",
           "- 청중축 = 주제에 걸린 집단 축 수(직업·도시 각 1, 0 = 미국 전체). exp008의 배정·지표·채택 기준은 그대로이고 이 열은 판정에 쓰지 않는다. "
           "표본이 작으면 인과관계나 성과 우위를 말하지 않는다."]
    for v in longs:
        ax = audience_axes(v)
        out.append(f"- {v['video_id']}: 슬롯 {v['topic_slot']} · 청중축 {'N/A' if ax is None else ax}"
                   + (f" · {TAG['m']} 조회 {_n(v['views'])}회 · {v['age_h'] // 24}일째" if v.get("age_h") else f" · 지표 없음 N/A")
                   + ("" if v.get("judgeable") else f" · {HOLD}"))
    judged = [v for v in longs if v.get("judgeable") and audience_axes(v) is not None]
    by = {}
    for v in judged:
        by.setdefault(audience_axes(v), []).append(v["base"])
    ok = len(by) >= 2 and all(len(x) >= cfg["min_group"] for x in by.values())
    if ok:
        out.append("- 청중축별 중앙값 " + TAG["e"] + ": " + ", ".join(f"{k}축 {_n(_med(x))}회({len(x)}편)" for k, x in sorted(by.items()))
                   + " — 탐색적 수치일 뿐 슬롯 효과와 섞여 있어 원인으로 읽지 않는다")
    else:
        out.append(f"- 청중축별 비교: {HOLD}(축 수 두 군데 이상, 각 {cfg['min_group']}편 이상 필요: "
                   + (", ".join(f"{k}축 {len(x)}편" for k, x in sorted(by.items())) or "판정 가능 0편") + ")")
    return out + [""]


# ---------- diagnose
def cause(v: dict, targets: list[dict]) -> tuple[str, list[str]]:
    """One label per judged video from the metric that missed first in funnel order, plus the evidence lines."""
    ev, label = [], "달성"
    for t in targets:
        val = v.get(t["metric"])
        if val is None or val >= t["target"]:
            continue
        ev.append(f"{t['label']} {_n(val, t['unit'])}(목표 {_n(t['target'], t['unit'])})")
        if label != "달성":
            continue
        k = t["metric"]
        if k in ("stayed", "intro_30s"):
            label = "대본"          # the opening line did not hold them
        elif k in ("finish", "avg_viewed"):
            d = v.get("drop")
            label = "대본" if d and d.get("points", 0) >= 5 else "길이"
        elif k == "ctr":
            label = "주제"          # packaging: topic, title, thumbnail
        elif k == "subs_per_1k":
            label = "주제"          # they watched but did not subscribe: the promise or the topic
    return label, ev


def split(vs: list[dict], key, label_a: str, label_b: str, metric: str, cfg: dict) -> dict:
    a = [v[metric] for v in vs if key(v) == label_a and v.get(metric) is not None]
    b = [v[metric] for v in vs if key(v) == label_b and v.get(metric) is not None]
    ok = len(a) >= cfg["min_group"] and len(b) >= cfg["min_group"]
    return {"a": a, "b": b, "ok": ok, "ma": _med(a), "mb": _med(b)}


def analyse(vs: list[dict], cfg: dict, targets: dict) -> dict:
    out: dict = {"formats": {}}
    for fmt in targets:
        group = [v for v in vs if v["format"] == fmt]
        judged = [v for v in group if v.get("judgeable")]
        rec = {"public": len(group), "judged": len(judged), "causes": {}, "rows": [], "ok": len(judged) >= cfg["min_group"]}
        for v in judged:
            label, ev = cause(v, targets[fmt])
            v["cause"], v["evidence"] = label, ev
            rec["causes"][label] = rec["causes"].get(label, 0) + 1
        # views against peers: watched well but few came = topic/packaging, not script
        med_views = _med([v["base"] for v in judged])
        for v in judged:
            if v["cause"] == "달성" and med_views and v["base"] < 0.5 * med_views:
                v["cause"], v["evidence"] = "주제", [f"지표는 달성했으나 조회 {v['base']:.0f}회로 같은 형식 중앙값 {med_views:.0f}회의 절반 미만"]
                rec["causes"]["달성"] -= 1
                rec["causes"]["주제"] = rec["causes"].get("주제", 0) + 1
        rec["median_views"] = med_views
        rec["design"] = split(judged, lambda v: v["era"], "before", "after", "stayed" if fmt == "short" else "avg_viewed", cfg)
        if len(judged) >= 2 * cfg["min_group"]:
            lens = sorted(v["length"] for v in judged if v["length"])
            mid = lens[len(lens) // 2] if lens else None
            rec["length"] = split(judged, lambda v: "short" if v["length"] and v["length"] < mid else "long", "short", "long",
                                  "finish" if fmt == "short" else "avg_viewed", cfg) if mid else None
        cuts = [v for v in judged if v.get("drop")]
        rec["drops"], rec["drops_at_cut"] = len(cuts), sum(1 for v in cuts if v["drop"]["after_cut_s"] <= cfg["cut_window_s"])
        out["formats"][fmt] = rec
    return out


def experiments(con: sqlite3.Connection, vs: list[dict]) -> list[str]:
    lines = []
    by = {v["video_id"]: v for v in vs}
    for e in con.execute("SELECT * FROM experiments ORDER BY id"):
        if e["id"] == "exp001-short-style":
            ps = con.execute("SELECT video_id, variant FROM publications WHERE format='short' AND variant IS NOT NULL "
                             "AND status IN ('SCHEDULED','PRIVATE','PUBLIC')").fetchall()
            cnt = {k: sum(1 for p in ps if p["variant"] == k) for k in "AB"}
            got = {k: [by[p["video_id"]]["avg_viewed"] for p in ps if p["variant"] == k and p["video_id"] in by
                       and by[p["video_id"]].get("judgeable") and by[p["video_id"]].get("avg_viewed") is not None] for k in "AB"}
            lines.append(f"exp001 쇼츠 스타일 A/B: 올린 {len(ps)}/{e['sample_min']}편(A {cnt['A']}·B {cnt['B']}), 판정 가능 A {len(got['A'])}·B {len(got['B'])}편, "
                         f"평균 시청률 중앙값 A {_n(_med(got['A']), '%')} / B {_n(_med(got['B']), '%')} → "
                         + (f"기록된 결과: {e['result']}" if e["result"] else f"{HOLD}(표본 {e['sample_min']}편 전에 채택·기각 안 함)"))
    return lines


# ---------- decide
def decisions(con: sqlite3.Connection, an: dict, cfg: dict) -> list[tuple[str, str, str]]:
    """(question, answer, why). Answers are 진행 권장 / 보류 / 하지 않음; money steps still need the owner."""
    f = an["formats"]
    sh, lg = f.get("short", {}), f.get("long", {})
    out = []
    # 1. stronger script model
    judged = (sh.get("judged") or 0) + (lg.get("judged") or 0)
    scripty = sum(r["causes"].get("대본", 0) for r in f.values())
    if judged < cfg["min_group"]:
        out.append(("대본 상위 모델 업그레이드(월 +$%s)" % cfg["model_cost_usd"], HOLD, f"판정 가능한 영상 {judged}편, 최소 {cfg['min_group']}편 필요"))
    elif scripty / judged >= cfg["script_share"]:
        out.append(("대본 상위 모델 업그레이드(월 +$%s)" % cfg["model_cost_usd"], "시험 권장(오너 승인 필요)",
                    f"{judged}편 중 {scripty}편이 대본 원인(첫 줄·이탈 장면). 월 한도 변경이라 승인 후 한 모델만 바꿔 비교"))
    else:
        out.append(("대본 상위 모델 업그레이드(월 +$%s)" % cfg["model_cost_usd"], "하지 않음",
                    f"{judged}편 중 대본 원인 {scripty}편뿐. 대본이 병목이 아니면 돈을 쓰지 않는다"))
    # 2. two shorts a day
    if not sh.get("ok"):
        out.append(("쇼츠 하루 2개 시험", HOLD, f"판정 가능한 쇼츠 {sh.get('judged', 0)}편, 최소 {cfg['min_group']}편 필요"))
    else:
        met = sh["causes"].get("달성", 0)
        if met / sh["judged"] >= cfg["shorts_quality_share"]:
            out.append(("쇼츠 하루 2개 시험", "시험 가능", f"쇼츠 {sh['judged']}편 중 {met}편이 시청 지표 달성. 품질이 받쳐주는 상태에서만 늘린다"))
        else:
            out.append(("쇼츠 하루 2개 시험", "하지 않음", f"쇼츠 {sh['judged']}편 중 달성 {met}편. 조회가 낮다고 업로드만 늘리지 않는다. 원인(대본 {sh['causes'].get('대본', 0)}·주제 {sh['causes'].get('주제', 0)}·길이 {sh['causes'].get('길이', 0)})부터 고친다"))
    # 3. exp001
    r = con.execute("SELECT result FROM experiments WHERE id='exp001-short-style'").fetchone()
    out.append(("exp001 쇼츠 스타일 A/B 판정", "기록됨" if r and r["result"] else HOLD,
                (r["result"] if r and r["result"] else "표본이 사전 등록한 편수에 닿기 전에는 판정하지 않는다(위 실험 줄 참고)")))
    # 4. scene transitions
    cuts, at = sh.get("drops", 0), sh.get("drops_at_cut", 0)
    if cuts < cfg["min_group"]:
        out.append(("장면 전환 효과 추가", HOLD, f"가장 큰 이탈 구간이 읽힌 쇼츠 {cuts}편, 최소 {cfg['min_group']}편 필요"))
    elif at / cuts >= 0.5:
        out.append(("장면 전환 효과 추가", "시험 권장", f"이탈이 가장 큰 구간 {cuts}편 중 {at}편이 컷 직후 {cfg['cut_window_s']:g}초 안. 전환이 이탈 지점일 수 있다([추정])"))
    else:
        out.append(("장면 전환 효과 추가", "하지 않음", f"이탈이 가장 큰 구간 {cuts}편 중 컷 직후는 {at}편뿐. 컷이 원인이라는 근거 없음"))
    return out


# ---------- report
def build(con: sqlite3.Connection, now: dt.datetime | None = None, cfg: dict | None = None) -> tuple[str, str]:
    """(full report, short Telegram text)."""
    now = now or dt.datetime.now(dt.timezone.utc)
    cfg = cfg or load_config()
    targets = scorecard.load_config()["targets"]
    vs = collect(con, cfg, targets)
    an = analyse(vs, cfg, targets)
    dec = decisions(con, an, cfg)
    stamp = now.astimezone(KST).strftime("%Y-%m-%d %H:%M KST")
    ko = scorecard.FORMAT_KO
    head = [f"{d[0]}: {d[1]}" for d in dec]
    judged_total = sum(r["judged"] for r in an["formats"].values())
    first = (f"첫 지표 판정 {stamp}. 공개 {len(vs)}편 중 판정 가능 {judged_total}편(조회 {cfg['min_views']}회 이상·{cfg['min_age_hours']}시간 이상). "
             + ("표본이 작아 대부분 판단 보류." if judged_total < 2 * cfg["min_group"] else ""))
    full = [first, "", "## 결정할 것", *[f"- {q}: **{a}** — {why}" for q, a, why in dec], ""]
    for fmt, r in an["formats"].items():
        full.append(f"## {ko.get(fmt, fmt)} (공개 {r['public']}편, 판정 가능 {r['judged']}편{'' if r['ok'] else f' → {HOLD}'})")
        for v in (x for x in vs if x["format"] == fmt):
            if not v.get("age_h"):
                full.append(f"- {v['video_id']}: 지표 없음 N/A")
                continue
            tag = f"{TAG['m']} 조회 {_n(v['views'])}회 · {v['age_h'] // 24}일째"
            if v.get("engaged") is not None:
                tag += f" · 판정 기준 engaged {_n(v['engaged'])}회"
            if v.get("api_views") is not None:
                tag += f" · 공개 API 조회 {_n(v['api_views'])}회(참고, Studio 조회와 같은 기준)"
            if not v.get("judgeable"):
                full.append(f"- {v['video_id']}: {tag} · {HOLD}(조회 {cfg['min_views']}회 또는 {cfg['min_age_hours']}시간 미만)")
                continue
            cells = " / ".join(f"{t['label']} {_n(v.get(t['metric']), t['unit'])}" for t in targets[fmt])
            d = v.get("drop")
            full.append(f"- {v['video_id']}: {tag} · {cells} · 원인 {TAG['e']} **{v['cause']}**"
                        + (f" ({'; '.join(v['evidence'])})" if v["evidence"] else "")
                        + (f" · 큰 이탈 {d['at_s']}초 {d['points']}p, 장면 {d['type']}" if d else "") + f" · 길이 {_n(v['length'], '초')}")
        if r["ok"]:
            full.append("- 원인 분포 " + TAG["e"] + ": " + ", ".join(f"{k} {n}" for k, n in sorted(r["causes"].items()) if n))
        for name, sp, ma, mb in (("디자인 %s 전/후" % cfg["design_label"], r["design"], "전", "후"),
                                 ("길이 짧은쪽/긴쪽", r.get("length"), "짧은", "긴")):
            if sp is None or not r["judged"]:
                continue
            full.append(f"- {name}: " + (f"{ma} {_n(sp['ma'], '%')}({len(sp['a'])}편) vs {mb} {_n(sp['mb'], '%')}({len(sp['b'])}편) {TAG['m']}" if sp["ok"]
                                         else f"{HOLD}(양쪽 각 {cfg['min_group']}편 필요: {ma} {len(sp['a'])}편, {mb} {len(sp['b'])}편)"))
        full.append("")
    full += exp008_lines(vs, cfg)
    exp = experiments(con, vs)
    if exp:
        full += ["## 실험 진행", *[f"- {l}" for l in exp], ""]
    full.append("수익 추정은 성과로 쓰지 않았다. 표시: [실측]=YouTube 수치, [추정]=그 수치로 한 우리 해석, N/A=수치 없음.")
    tg = [first] + [f"· {h}" for h in head]
    if exp:
        tg.append("· " + exp[0].split(" → ")[0])
    return "\n".join(full), "\n".join(tg)


def new_path(folder, now: dt.datetime):
    """verdict-YYYYMMDD.md, or -2, -3 ... when that day already has one: a written verdict is a record and is never overwritten."""
    folder.mkdir(parents=True, exist_ok=True)
    base = f"verdict-{now:%Y%m%d}"
    path, n = folder / f"{base}.md", 1
    while path.exists():
        n += 1
        path = folder / f"{base}-{n}.md"
    return path


def run(con: sqlite3.Connection, uploader=None, now: dt.datetime | None = None) -> dict:
    """Collect what is due, then build. Returns {report, telegram}."""
    from . import analyst
    now = now or dt.datetime.now(dt.timezone.utc)
    got = {}
    if uploader is not None:
        got["metrics"] = analyst.collect(con, uploader, now)
        got["curves"] = learner.collect_retention(con, uploader, now, learner.load_config())
    full, tg = build(con, now)
    return {"collected": got, "report": full, "telegram": tg}
