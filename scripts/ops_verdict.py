"""Read-only roll-up of the operations verdict (shorts numbers counted from a start time), straight from the saved state database.

  ops_verdict.py <db> --config <json> --after <ISO time> [--now <ISO time>] [--manual-recovery N] [--final-review-pct P]

Counts shorts numbers whose FIRST cost row is at or after --after (the first N numbers, N from the config stage list).
A number is a success when it has a PUBLIC/SCHEDULED short publication, a failure when it has none and its last cost row is
older than --settle-hours (default 12; younger ones are 'in progress' and not counted). Closed numbers are failures.
Thresholds are NOT stored here: they come from the --config file (kept in the private operations repo). Values the database
cannot know (manual recoveries, final review share) are arguments; when missing the gate prints UNKNOWN and the verdict can never be GO.
Nothing is written, no network."""
import argparse
import datetime as dt
import json
import pathlib
import sqlite3
import sys


def parse(s):
    t = dt.datetime.fromisoformat(s.replace("Z", "+00:00").replace(" ", "T"))
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


def collect(con, after, now, settle_hours=12):
    con.row_factory = sqlite3.Row
    pub = {}
    for r in con.execute("SELECT video_id, status, publish_at FROM publications WHERE format='short' AND status IN ('PUBLIC','SCHEDULED')"):
        pub[r["video_id"]] = parse(r["publish_at"])
    nums = {}
    for r in con.execute("SELECT video_id, MIN(ts) a, MAX(ts) b, SUM(usd) u FROM cost_ledger WHERE video_id GLOB 's[0-9]*' GROUP BY video_id"):
        if parse(r["a"]) >= after:
            nums[r["video_id"]] = {"id": r["video_id"], "first": parse(r["a"]), "last": parse(r["b"]), "usd": r["u"] or 0.0}
    rows = []
    for vid in sorted(nums, key=lambda v: int(v[1:])):
        n = nums[vid]
        n["published"] = vid in pub
        n["publish_at"] = pub.get(vid)
        if n["published"]:
            n["state"] = "ok"
        elif (now - n["last"]).total_seconds() < settle_hours * 3600:
            n["state"] = "pending"
        else:
            n["state"] = "fail"
        rows.append(n)
    return rows


def judge(rows, cfg, now, manual_recovery=None, final_review_pct=None):
    done = [r for r in rows if r["state"] != "pending"]
    res = []
    for st in cfg["stages"]:
        n = st["n"]
        part = done[:n]
        pend = [r for r in rows if r["state"] == "pending"]
        d = {"n": n, "counted": len(part), "pending": len(pend)}
        if len(part) < n:
            d["verdict"] = "IN_PROGRESS"; res.append(d); break
        fails = [r for r in part if r["state"] == "fail"]
        oks = [r for r in part if r["state"] == "ok"]
        total = sum(r["usd"] for r in part)
        fail_usd = sum(r["usd"] for r in fails)
        days = sorted({r["publish_at"].date() for r in oks})
        gap = 0
        for a, b in zip(days, days[1:]):
            gap = max(gap, (b - a).days - 1)
        if days:
            gap = max(gap, (now.date() - days[-1]).days - 1 if now.date() > days[-1] else 0)
        g = {
            "success_rate": len(oks) / n, "fail_cost_share": (fail_usd / total) if total else 0.0,
            "cost_per_post": (total / len(oks)) if oks else None, "max_gap_days": gap,
            "manual_recovery": manual_recovery, "final_review_pct": final_review_pct,
        }
        gates = {
            "success_rate": g["success_rate"] >= cfg["success_min"],
            "fail_cost_share": g["fail_cost_share"] <= cfg["fail_cost_share_max"],
            "cost_per_post": g["cost_per_post"] is not None and g["cost_per_post"] <= cfg["cost_per_post_max"],
            "max_gap_days": gap <= cfg["gap_days_max"],
            "manual_recovery": None if manual_recovery is None else manual_recovery <= cfg["manual_recovery_max"],
            "final_review_pct": None if final_review_pct is None else final_review_pct >= cfg["final_review_min"],
        }
        nf = len(fails)
        if nf >= st["no_min"]:
            v = "NO"
        elif nf <= st["go_max"]:
            v = "GO"
        else:
            v = "HOLD"
        if v == "GO" and (False in gates.values()):
            v = "HOLD"
        if v == "GO" and None in gates.values():
            v = "GO_PENDING_INPUT"  # counts are fine, a hand-entered gate is missing
        d.update({"fails": nf, "ok": len(oks), "gates": gates, "values": g, "total_usd": round(total, 4), "verdict": v})
        res.append(d)
        if v != "HOLD":
            break
    return res


def report(rows, res, now):
    out = [f"{'id':5} {'state':8} {'first(UTC)':16} {'usd':>6} {'publish_at':16}"]
    for r in rows:
        out.append(f"{r['id']:5} {r['state']:8} {r['first'].strftime('%m-%d %H:%M'):16} {r['usd']:>6.2f} "
                   f"{r['publish_at'].strftime('%m-%d %H:%M') if r['publish_at'] else '-':16}")
    for d in res:
        out.append(f"\n[{d['n']}번호] 센 번호 {d['counted']} / 진행 중 {d['pending']} → {d['verdict']}")
        if "gates" in d:
            out.append(f"  실패 {d['fails']} / 성공 {d['ok']} / 총비용 ${d['total_usd']}")
            for k, ok in d["gates"].items():
                val = d["values"][k]
                out.append(f"  {k:16} {val if val is not None else 'UNKNOWN'} → {'UNKNOWN' if ok is None else ('PASS' if ok else 'FAIL')}")
    return "\n".join(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("db"); p.add_argument("--config", required=True); p.add_argument("--after", required=True)
    p.add_argument("--now"); p.add_argument("--settle-hours", type=float, default=12)
    p.add_argument("--manual-recovery", type=int); p.add_argument("--final-review-pct", type=float)
    a = p.parse_args(argv)
    cfg = json.loads(pathlib.Path(a.config).read_text(encoding="utf-8"))
    now = parse(a.now) if a.now else dt.datetime.now(dt.timezone.utc)
    con = sqlite3.connect(pathlib.Path(a.db).resolve().as_uri() + "?mode=ro", uri=True)
    rows = collect(con, parse(a.after), now, a.settle_hours)
    print(report(rows, judge(rows, cfg, now, a.manual_recovery, a.final_review_pct), now))
    return 0


if __name__ == "__main__":
    sys.exit(main())
