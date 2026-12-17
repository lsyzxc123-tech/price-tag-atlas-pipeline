"""Read-only roll-up of a shorts baseline run (the first N shorts from a start number), straight from the saved state database.

  baseline_report.py <db> --from s018 --count 8 [--min-engaged N] [--floor N] [--due YYYY-MM-DD]

Per video: publish time, 7-day maturity (168 h read) and settled maturity (168 h + the re-read window), 7-day views,
engaged views, average viewed %, Shorts-feed views of the 7-day window, cost, and the topic side by number parity
(even = price series, odd = pay-rent). Then the group medians per side and the date the last video matures.
Nothing is written, no network. Thresholds are arguments, not stored here."""
import argparse
import datetime as dt
import pathlib
import sqlite3
import statistics
import sys

SEVEN_D_H, SETTLE_H = 168, 96  # same values as agents/analyst.py (AGES_HOURS 168, SETTLE_HOURS)
KST = dt.timezone(dt.timedelta(hours=9))


def num(vid: str) -> int:
    return int(vid[1:])


def parse(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def med(xs):
    return statistics.median(xs) if xs else None


def f(v, nd=1):
    return "N/A" if v is None else f"{v:.{nd}f}".rstrip("0").rstrip(".") if nd else f"{v:.0f}"


def collect(con, start: str, count: int) -> dict:
    con.row_factory = sqlite3.Row
    pubs = [r for r in con.execute("SELECT * FROM publications WHERE format='short' AND status IN ('PUBLIC','SCHEDULED')")
            if num(r["video_id"]) >= num(start)]
    pubs = sorted(pubs, key=lambda r: num(r["video_id"]))[:count]
    rows = []
    for p in pubs:
        vid = p["video_id"]
        at = parse(p["publish_at"])
        snap = {r["name"]: r["value"] for r in con.execute(
            "SELECT name, value FROM metrics WHERE video_id=? AND age_hours=?", (vid, SEVEN_D_H))}
        tr = con.execute("SELECT status, shorts_views, shorts_engaged FROM traffic_reads WHERE video_id=? AND age_hours=?",
                         (vid, SEVEN_D_H)).fetchone()
        cost = con.execute("SELECT COALESCE(SUM(usd),0) u FROM cost_ledger WHERE video_id=?", (vid,)).fetchone()["u"]
        rows.append({
            "id": vid, "publish_at": at, "status": p["status"], "topic": "price" if num(vid) % 2 == 0 else "pay",
            "style": p["variant"], "title": p["title_variant"],
            "seven_day_at": at + dt.timedelta(hours=SEVEN_D_H), "settled_at": at + dt.timedelta(hours=SEVEN_D_H + SETTLE_H),
            "has_7d": "views" in snap, "views": snap.get("views"), "engaged": snap.get("engagedViews"),
            "avg_pct": snap.get("averageViewPercentage"),
            "feed_status": tr["status"] if tr else None, "feed_views": tr["shorts_views"] if tr else None,
            "feed_engaged": tr["shorts_engaged"] if tr else None, "cost": cost,
        })
    ids = [r["id"] for r in rows]
    skipped = [f"s{n:03d}" for n in range(num(start), num(ids[-1]) + 1) if f"s{n:03d}" not in ids] if ids else []
    last = rows[-1]["publish_at"] if rows else None
    missing = max(0, count - len(rows))
    proj_last = last + dt.timedelta(days=missing) if last else None  # one a day after the last scheduled one
    return {"rows": rows, "skipped": skipped, "missing": missing, "projected_last_publish": proj_last,
            "projected_seven_day": proj_last + dt.timedelta(hours=SEVEN_D_H) if proj_last else None,
            "projected_settled": proj_last + dt.timedelta(hours=SEVEN_D_H + SETTLE_H) if proj_last else None}


def report(d: dict, count: int, min_engaged=None, floor=None, due=None) -> str:
    k = lambda t: "N/A" if t is None else t.astimezone(KST).strftime("%m-%d %H:%M")
    out = [f"{'id':5} {'topic':5} {'ab':3} {'public(KST)':11} {'7d':6} {'views':>5} {'engaged':>7} {'avg%':>5} {'feed':>5} {'cost$':>6} {'settled(KST)':>12}"]
    for r in d["rows"]:
        out.append(f"{r['id']:5} {r['topic']:5} {(r['style'] or '-') + (r['title'] or '-'):3} {k(r['publish_at']):11} "
                   f"{'yes' if r['has_7d'] else ('wait' if r['status'] == 'PUBLIC' else 'sched'):6} {f(r['views'], 0):>5} {f(r['engaged'], 0):>7} "
                   f"{f(r['avg_pct']):>5} {f(r['feed_views'], 0):>5} {r['cost']:>6.2f} {k(r['settled_at']):>12}")
    got = [r for r in d["rows"] if r["has_7d"]]
    out.append(f"\n올라온 {len(d['rows'])}편 / 필요 {count}편, 7일 읽힌 {len(got)}편, 빠진 번호 {d['skipped'] or '없음'}, 앞으로 더 필요 {d['missing']}편")
    for side in ("price", "pay"):
        g = [r for r in got if r["topic"] == side]
        use = [r for r in g if min_engaged is None or (r["engaged"] or 0) >= min_engaged]
        out.append(f"{side:5} n={len(g)} (최소 engaged 충족 {len(use)}) 7일 engaged 중앙값 {f(med([r['engaged'] for r in use if r['engaged'] is not None]))} "
                   f"views {f(med([r['views'] for r in g if r['views'] is not None]))} 평균시청% {f(med([r['avg_pct'] for r in g if r['avg_pct'] is not None]))} "
                   f"피드 {f(med([r['feed_views'] for r in g if r['feed_views'] is not None]))}")
    allv = [r["engaged"] for r in got if r["engaged"] is not None]
    if floor is not None:
        out.append(f"전체 engaged 중앙값 {f(med(allv))} vs 문턱 {floor} → {'넘음' if allv and med(allv) >= floor else '미달·표본 없음(HOLD 쪽)'}")
    out.append(f"마지막 편 공개 예상 {k(d['projected_last_publish'])} → 7일 {k(d['projected_seven_day'])} → 정착 {k(d['projected_settled'])} (KST, 하루 1편 가정)")
    if due and d["projected_settled"]:
        slack = (dt.datetime.fromisoformat(due).replace(tzinfo=KST) - d["projected_settled"]).total_seconds() / 86400
        out.append(f"판정일 {due} 대비 여유 {slack:.1f}일")
    return "\n".join(out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("db"); p.add_argument("--from", dest="start", default="s018"); p.add_argument("--count", type=int, default=8)
    p.add_argument("--min-engaged", type=float); p.add_argument("--floor", type=float); p.add_argument("--due", help="verdict date YYYY-MM-DD")
    a = p.parse_args(argv)
    con = sqlite3.connect(pathlib.Path(a.db).resolve().as_uri() + "?mode=ro", uri=True)
    print(report(collect(con, a.start, a.count), a.count, a.min_engaged, a.floor, a.due))
    return 0


if __name__ == "__main__":
    sys.exit(main())
