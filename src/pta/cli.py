"""pta: command-line entry point. `publish` and `run-daily` upload; `plan` and `run-daily` call the paid Claude API."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

from . import plan as planmod
from . import rights
from .core import budget, config, db, secrets


def _loader():
    from .adapters.datasets import store
    cache: dict = {}

    def load(ds: str):
        if ds not in cache:
            cache[ds] = store.load(ds)[0]
        return cache[ds]
    return load


def cmd_init(a) -> int:
    con = db.connect()
    n = rights.sync(con)
    print(f"db: {config.DB_PATH}  rights ledger: {n} assets  env: {config.APP_ENV}")
    return 0


def cmd_fetch(a) -> int:
    from .adapters.datasets import store
    meta = store.fetch(a.dataset, db.connect())
    print(json.dumps(meta, indent=1))
    return 0


def cmd_fill(a) -> int:
    raw = planmod.load_raw(a.plan)
    filled = planmod.fill_values(raw, _loader())
    Path(a.plan).write_text(json.dumps(filled, indent=2, ensure_ascii=False) + "\n")
    for k, dp in filled["data_points"].items():
        if "expr" in dp:
            print(f"{k:>14} = {dp['value']:.4f}   {dp['expr']}")
    return 0


def cmd_produce(a) -> int:
    from .adapters import tts_kokoro
    from .agents import producer
    con = db.connect()
    rights.sync(con)
    tts = tts_kokoro.FakeTTS() if a.fake_tts else None
    m = producer.produce(a.plan, con, tts=tts, workers=a.workers)
    print(json.dumps({k: m[k] for k in ("video_id", "version", "duration", "frames", "preset", "cost_usd")}, indent=1))
    print(producer.latest(m["video_id"]) / "video.mp4")
    return 0


def cmd_review(a) -> int:
    from .agents import reviewer
    con = db.connect()
    rights.sync(con)
    r = reviewer.review(a.video_id, con)
    for c in r["checks"]:
        print(f"[{c['result']:>4}] {c['name']}: {c['evidence']}")
    print("VERDICT:", r["verdict"])
    return 0 if r["verdict"] == "PASS" else 2


def cmd_analyze(a) -> int:
    from .agents import analysis, producer
    out = producer.latest(a.video_id)
    r = analysis.write(out)
    for i in r["items"]:
        print(f"[{i['result']:>4}] {i['id']}/{i['source']}: " + (i.get("reason") or f"{i['measured']} {i['unit']}"))
    print(f"analysis.json written ({r['run_seconds']['total']}s, shadow)")
    return 0


def cmd_health(a) -> int:
    """Shadow health report: collection problems, title overlap with competitors, cost and time per video. Reads only."""
    from .agents import health
    con = db.connect()
    r = health.run(con)
    r["costs"] = health.costs(con)
    if a.json:
        print(json.dumps(r, indent=1, ensure_ascii=False))
        return 0
    print(f"health (shadow): {r['counts'] or 'nothing found'}")
    for i in r["items"]:
        print(f"- [{i['kind']}] {i['video_id'] or '-'}: {i['detail']}")
    for c in r["costs"]:
        tin = "N/A" if c["in_tokens"] is None else f"{c['in_tokens']}({c['in_known']}/{c['calls']} calls)"
        secs = "N/A" if c["run_seconds"] is None else f"{c['run_seconds']:.0f}s"
        print(f"cost {c['video_id']}: ${c['usd']:.4f} · {c['calls']} calls · in {tin} · out {c['out_tokens']} · run {secs}")
    return 0


def cmd_analysis_report(a) -> int:
    from .agents import analysis
    r = analysis.aggregate(Path(a.root) if a.root else config.ARTIFACT_DIR, fmt=a.format)
    if a.json:
        print(json.dumps(r, indent=1, ensure_ascii=False))
        return 0
    print(f"videos {r['videos']} (analysis files read {r['files_read']}, skipped {len(r['files_skipped'])})")
    for x in r["rows"]:
        res = " ".join(f"{k}={v}" for k, v in sorted(x["results"].items()))
        m = x["measured"]
        print(f"{x['format']}/{x['source']}/{x['id']}: n={x['n']} {res}" + (f" | {m['min']}..{m['median']}..{m['max']}" if m else "")
              + (f" | NA: {'; '.join(x['na_reasons'])}" if x["na_reasons"] else ""))
    return 0


def cmd_package(a) -> int:
    from .agents import packager
    out = packager.package(a.video_id, db.connect())
    print(out)
    return 0


def cmd_budget(a) -> int:
    con = db.connect()
    s, r = budget.spent(con), budget.remaining(con)
    print(f"month: spent ${s['month']:.2f} / cap ${config.CAP_PER_MONTH:.0f} -> left ${r['month']:.2f}")
    print(f"today: spent ${s['day']:.2f} / cap ${config.CAP_PER_DAY:.0f}")
    if budget.warning(con):
        print(budget.warning(con))
    return 0


def cmd_auth(a) -> int:
    from .adapters import youtube
    ch = youtube.login(a.client)
    print(f"저장됨: {secrets.env_path()} (YT_CLIENT_ID, YT_CLIENT_SECRET, YT_REFRESH_TOKEN, YT_CHANNEL_ID)")
    print(f"채널: {ch['title']}  ← 본 채널이 맞는지 확인. 값은 화면에 표시하지 않는다.")
    return 0


def cmd_plan(a) -> int:
    from .agents import planner
    print(planner.generate(db.connect(), fmt=a.format, topic=a.topic))
    return 0


def cmd_publish(a) -> int:
    from .agents import publisher
    con = db.connect()
    try:
        r = publisher.publish(a.video_id, con, dry_run=a.dry_run)
    except publisher.Hold as e:
        print("HOLD:", e)
        return 2
    print(json.dumps(r, indent=1, ensure_ascii=False))
    if not a.dry_run:  # a video that an earlier run stopped and that now passed: tell the owner it is resolved
        from .adapters import telegram
        from .agents import daily
        try:
            was = daily.resolved(con, a.video_id)
            if was:
                telegram.send(f"[Price Tag Atlas · {config.APP_ENV}]\n해결됨: {a.video_id}. 앞서 걸린 문제({was})를 고쳐 검수를 통과했고 "
                              f"비공개로 올렸다", con)
        except Exception as e:  # noqa: BLE001
            print(f"telegram: failed ({type(e).__name__})", file=sys.stderr)
    return 0


def cmd_redescribe(a) -> int:
    from .agents import publisher
    try:
        r = publisher.refresh_description(a.video_id, a.plan, db.connect())
    except publisher.Hold as e:
        print("HOLD:", e)
        return 2
    print(json.dumps(r, indent=1, ensure_ascii=False))
    return 0


def cmd_release(a) -> int:
    from .agents import publisher
    try:
        r = publisher.release(a.video_id, db.connect())
    except publisher.Hold as e:
        print("HOLD:", e)
        return 2
    print(json.dumps(r, indent=1, ensure_ascii=False))
    return 0


def cmd_chapters(a) -> int:
    from .agents import publisher
    try:
        r = publisher.check_chapters(a.video_id, db.connect())
    except publisher.Hold as e:
        print("HOLD:", e)
        return 2
    print(json.dumps(r, indent=1, ensure_ascii=False))
    return 0 if r["chapters"] == "OK" else 2


def cmd_confirm(a) -> int:
    from .agents import daily
    r = daily.confirm_public(db.connect())
    print(json.dumps(r, indent=1, ensure_ascii=False))
    return 2 if r.get("late") else 0


def cmd_retire(a) -> int:
    from .agents import publisher
    try:
        r = publisher.retire_superseded(a.video_id, db.connect())
    except publisher.Hold as e:
        print("HOLD:", e)
        return 2
    print(json.dumps(r, indent=1, ensure_ascii=False))
    return 0


def cmd_pause(a) -> int:
    from .agents import publisher
    publisher.pause(db.connect(), a.reason)
    print("게시 정지됨:", a.reason)
    return 0


def cmd_resume(a) -> int:
    from .agents import publisher
    publisher.resume(db.connect())
    print("게시 재개됨")
    return 0


def cmd_status(a) -> int:
    from .adapters import claude_api, youtube
    from .agents import publisher
    con = db.connect()
    pol = publisher.load_policy()
    print(f"env: {config.APP_ENV}")
    print(f"kill switch: {'정지: ' + publisher.paused(con) if publisher.paused(con) else '게시 가능'}")
    print(f"policy: enabled={pol['enabled']} per_day={pol['per_day']} per_week={pol['per_week']} delay={pol['min_delay_hours']}h")
    from .adapters import telegram
    print(f"YouTube 자격: {'있음' if youtube.configured() else '없음'}   Claude API 키: {'있음' if claude_api.available() else '없음'}"
          f"   텔레그램: {'있음' if telegram.configured() else '없음'}")
    print(f"Claude API 이번 달: ${claude_api.month_spent(con):.2f} / ${config.CAP_LLM_MONTH:.0f}")
    for r in con.execute("SELECT video_id, status, publish_at, platform_video_id FROM publications ORDER BY created_at DESC LIMIT 5"):
        print(f"  {r['video_id']}: {r['status']} {r['publish_at'] or ''} {r['platform_video_id'] or ''}")
    return 0


def cmd_run_daily(a) -> int:
    from .agents import daily
    con = db.connect()
    started = db.get_setting(con, daily.PRODUCTION_DAY)
    day = daily.claim_production_day(con) if a.once_a_day else None
    if a.once_a_day and not day:
        print(f"today's production already started ({db.get_setting(con, daily.PRODUCTION_DAY)}); nothing to do")
        return 0
    outs = daily.run_day(con, topic=a.topic, workers=a.workers, fmt=a.format)
    if a.standin:
        outs[0]["standin"] = "retry" if day and started == day else True  # the day was already started: this is a retry, not a missed start
    print(json.dumps(outs, indent=1, ensure_ascii=False))
    print(f"telegram: {daily.notify(con, outs)}", file=sys.stderr)
    warn = next((o["budget_warning"] for o in reversed(outs) if o.get("budget_warning")), None)
    if warn:
        _actions_warning("월 비용 경고", warn)
    return 0 if all(o["result"] == "OK" for o in outs) else 2


def _actions_warning(title: str, text: str) -> None:
    """Show the line on the GitHub Actions run page (annotation + job summary). Plain print elsewhere, and when
    the run keeps its output in a private log (PTA_RUN_LOG): the run page of a public repository is public."""
    import os
    if os.environ.get("GITHUB_ACTIONS") == "true" and not os.environ.get("PTA_RUN_LOG"):
        print(f"::warning title={title}::{text}")
        if os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
                f.write(f"### {title}\n\n{text}\n")
    else:
        print(f"[{title}] {text}")


def cmd_notify(a) -> int:
    from .adapters import telegram
    if not telegram.configured():
        print("TELEGRAM_BOT_TOKEN 또는 TELEGRAM_OWNER_CHAT_ID가 없다")
        return 2
    try:
        telegram.send(a.text, db.connect())
    except telegram.SendError as e:
        print(f"전송 실패: {e}")
        return 2
    print("전송됨")
    return 0


def cmd_metrics(a) -> int:
    from .agents import analyst, publisher
    print(json.dumps(analyst.collect(db.connect(), publisher.make_uploader(config.APP_ENV))))
    return 0


def cmd_tracker(a) -> int:
    from .agents import publisher, tracker
    con = db.connect()
    if not a.report_only:
        print(json.dumps(tracker.run(con, publisher.make_uploader(config.APP_ENV), force=a.force), indent=1, ensure_ascii=False))
    print(tracker.save_report(con))
    return 0


def cmd_benchmark(a) -> int:
    from .agents import benchmark, publisher
    con = db.connect()
    print(json.dumps(benchmark.run(con, publisher.make_uploader(config.APP_ENV), force=a.force), indent=1, ensure_ascii=False))
    print(benchmark.planner_context(con) or "(요약 없음)")
    return 0


def cmd_learn(a) -> int:
    from .agents import learner, publisher
    con = db.connect()
    print(json.dumps(learner.run(con, publisher.make_uploader(config.APP_ENV), force=a.force), indent=1, ensure_ascii=False))
    print(learner.planner_context(con) or "(아직 교훈 없음)")
    return 0


def cmd_scorecard(a) -> int:
    from .agents import analyst, scorecard
    con = db.connect()
    if a.run:
        analyst.register_experiments(con)
        print("\n".join(scorecard.lines(scorecard.run(con))) or "(새 판정 없음)")
    print(scorecard.report(con))
    return 0


def cmd_packscore(a) -> int:
    """Title-first gate: does the code score of the chosen title go with the real 7-day numbers? (no API cost)"""
    from .agents import packscore
    con = db.connect()
    print(json.dumps({"gate": packscore.gate(), "report": packscore.report(con)}, ensure_ascii=False, indent=1))
    return 0


def cmd_champions(a) -> int:
    """Champion / challenger view of the experiments and the share of uploads carrying a challenger (no API cost)."""
    from .agents import analyst
    con = db.connect()
    analyst.register_experiments(con)
    print(json.dumps(analyst.champion_board(con), ensure_ascii=False, indent=1))
    return 0


def cmd_verdict(a) -> int:
    """First-metrics verdict: collect what is due, print the full report (private run log) and send the short one."""
    from .adapters import telegram
    from .agents import publisher, verdict
    con = db.connect()
    out = verdict.run(con, None if a.no_collect else publisher.make_uploader(config.APP_ENV))
    print(json.dumps(out["collected"], ensure_ascii=False))
    print(out["report"])
    path = verdict.new_path(config.DATA_DIR / "verdicts", dt.datetime.now(dt.timezone.utc))
    path.write_text(out["report"] + "\n")
    print(f"written {path.name}")
    if a.send:
        try:
            print(f"telegram: {telegram.send('[Price Tag Atlas · ' + config.APP_ENV + ']\n' + out['telegram'], con)}")
        except telegram.SendError as e:
            print(f"telegram: failed ({e})", file=sys.stderr)
            return 2
    return 0


def cmd_audit(a) -> int:
    """Read-only visibility audit of every recorded upload; full table to the private run log, short line to Telegram."""
    from .adapters import telegram
    from .agents import audit, publisher
    con = db.connect()
    r = audit.run(publisher.make_uploader(config.APP_ENV), con, dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    print(json.dumps(r, indent=1, ensure_ascii=False))
    if a.send:
        try:
            telegram.send("[Price Tag Atlas · " + config.APP_ENV + "]\n" + audit.telegram_text(r), con)
        except telegram.SendError as e:
            print(f"telegram: failed ({e})", file=sys.stderr)
            return 2
    return 0


def cmd_metric_set(a) -> int:
    from .agents import scorecard
    try:
        scorecard.set_manual(db.connect(), a.video_id, a.name, a.value)
    except ValueError as e:
        print(e)
        return 2
    print(f"{a.video_id} {a.name} = {a.value:g} 저장. 다음 실행에서 판정된다")
    return 0


def cmd_fails(a) -> int:
    from .agents import failstats
    con = db.connect()
    print(failstats.report(con))
    if a.write:
        print(f"written: {failstats.write(con)}")
    return 0


def cmd_hooks(a) -> int:
    """Opening-line frame tags of every script in the database (a record, not a check)."""
    from .agents import hookframe
    con = db.connect()
    for r in con.execute("SELECT video_id, format, hook FROM scripts ORDER BY created_at, video_id"):
        print(f"{r['video_id']}\t{r['format']}\t{','.join(hookframe.tags(r['hook']))}\t{r['hook']}")
    return 0


def cmd_thumbnail(a) -> int:
    from .render import thumbnail
    plan = planmod.load_raw(a.plan)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(json.dumps(thumbnail.build(planmod.fill_values(plan, _loader()), out), indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="pta")
    sub = p.add_subparsers(required=True)
    sub.add_parser("init", help="create the database and load the rights ledger").set_defaults(fn=cmd_init)
    s = sub.add_parser("fetch", help="download and cache a dataset"); s.add_argument("dataset"); s.set_defaults(fn=cmd_fetch)
    s = sub.add_parser("fill", help="compute data point values in a plan from their expressions"); s.add_argument("plan"); s.set_defaults(fn=cmd_fill)
    s = sub.add_parser("produce", help="render a plan to video")
    s.add_argument("plan"); s.add_argument("--fake-tts", action="store_true"); s.add_argument("--workers", type=int, default=4)
    s.set_defaults(fn=cmd_produce)
    s = sub.add_parser("health", help="shadow: missing/stuck/odd metrics, title overlap with competitors, cost per video (reads only)"); s.add_argument("--json", action="store_true"); s.set_defaults(fn=cmd_health)
    s = sub.add_parser("analysis-report", help="roll up all analysis.json (shadow evidence, counts only)"); s.add_argument("--root"); s.add_argument("--format"); s.add_argument("--json", action="store_true"); s.set_defaults(fn=cmd_analysis_report)
    s = sub.add_parser("analyze", help="write analysis.json (shadow measurements) for the latest render"); s.add_argument("video_id"); s.set_defaults(fn=cmd_analyze)
    s = sub.add_parser("review", help="run Reviewer v1 on the latest render"); s.add_argument("video_id"); s.set_defaults(fn=cmd_review)
    s = sub.add_parser("package", help="build the manual upload package (requires PASS)"); s.add_argument("video_id"); s.set_defaults(fn=cmd_package)
    sub.add_parser("budget", help="show spend against caps").set_defaults(fn=cmd_budget)
    s = sub.add_parser("auth", help="one-time owner login; writes credentials to .env")
    s.add_argument("service", choices=["youtube"]); s.add_argument("--client", required=True, help="path to the OAuth client JSON")
    s.set_defaults(fn=cmd_auth)
    s = sub.add_parser("plan", help="write a plan with the Claude API (paid; off without a key)")
    s.add_argument("--format", choices=["short", "long"], default="short"); s.add_argument("--topic"); s.set_defaults(fn=cmd_plan)
    s = sub.add_parser("publish", help="upload a reviewed video as private with a scheduled publish time")
    s.add_argument("video_id"); s.add_argument("--dry-run", action="store_true"); s.set_defaults(fn=cmd_publish)
    s = sub.add_parser("redescribe", help="rewrite the description of an uploaded video in the current layout")
    s.add_argument("video_id"); s.add_argument("plan"); s.set_defaults(fn=cmd_redescribe)
    s = sub.add_parser("release", help="owner-approved: schedule a reviewed private upload public at the nearest slot")
    s.add_argument("video_id"); s.set_defaults(fn=cmd_release)
    s = sub.add_parser("chapters", help="read an uploaded video's description from YouTube and check the chapter conditions")
    s.add_argument("video_id"); s.set_defaults(fn=cmd_chapters)
    s = sub.add_parser("confirm", help="ask YouTube whether scheduled videos past their publish time are public; one Telegram line")
    s.set_defaults(fn=cmd_confirm)
    s = sub.add_parser("retire", help="delete earlier private uploads of a video that a newer upload replaced")
    s.add_argument("video_id"); s.set_defaults(fn=cmd_retire)
    s = sub.add_parser("pause", help="kill switch: stop all publishing"); s.add_argument("reason", nargs="?", default="owner"); s.set_defaults(fn=cmd_pause)
    sub.add_parser("resume", help="owner only: allow publishing again").set_defaults(fn=cmd_resume)
    sub.add_parser("status", help="kill switch, policy, credentials present, recent uploads").set_defaults(fn=cmd_status)
    s = sub.add_parser("run-daily", help="metrics -> plan -> render -> review -> schedule upload")
    s.add_argument("--topic"); s.add_argument("--workers", type=int, default=4)
    s.add_argument("--format", choices=["short", "long"], help="test runs only: make this format whatever the weekday")
    s.add_argument("--once-a-day", action="store_true", help="skip when today's production already started")
    s.add_argument("--standin", action="store_true", help="this run stands in for a scheduled production that did not start")
    s.set_defaults(fn=cmd_run_daily)
    s = sub.add_parser("notify", help="send a test message to the owner's Telegram")
    s.add_argument("text", nargs="?", default="Price Tag Atlas 알림 연결 확인"); s.set_defaults(fn=cmd_notify)
    sub.add_parser("metrics", help="collect YouTube Analytics snapshots").set_defaults(fn=cmd_metrics)
    s = sub.add_parser("tracker", help="competitor panel: daily public snapshots of channels and videos, then the report")
    s.add_argument("--force", action="store_true"); s.add_argument("--report-only", action="store_true", help="no API calls")
    s.set_defaults(fn=cmd_tracker)
    s = sub.add_parser("benchmark", help="weekly niche benchmark: titles, views and lengths of the most viewed videos (patterns only)")
    s.add_argument("--force", action="store_true", help="run even if the last run was under a week ago"); s.set_defaults(fn=cmd_benchmark)
    s = sub.add_parser("fails", help="which review checks turned videos back, counted; REPEAT marks a pattern")
    s.add_argument("--write", action="store_true", help="also save data/review_fails.md"); s.set_defaults(fn=cmd_fails)
    s = sub.add_parser("learn", help="retention curves of our videos, weekly patterns and notes from YouTube's official creator channels")
    s.add_argument("--force", action="store_true", help="run the weekly part even if it ran under a week ago"); s.set_defaults(fn=cmd_learn)
    s = sub.add_parser("scorecard", help="each video against the targets, hypotheses for misses, remedies (no API cost)")
    s.add_argument("--run", action="store_true", help="judge videos that are due before printing"); s.set_defaults(fn=cmd_scorecard)
    s = sub.add_parser("verdict", help="first-metrics verdict: cause (script/design/topic/length) per video, what to decide next (no API cost)")
    s.add_argument("--send", action="store_true", help="also send the short version to Telegram")
    s.add_argument("--no-collect", action="store_true", help="read stored numbers only, no YouTube calls"); s.set_defaults(fn=cmd_verdict)
    sub.add_parser("hooks", help="opening-line frame tags (vs/result/flip/question/stat_open/no_result) of every script; a record, not a check").set_defaults(fn=cmd_hooks)
    sub.add_parser("packscore", help="title-first gate: chosen-title scores against real 7-day numbers (no API cost)").set_defaults(fn=cmd_packscore)
    sub.add_parser("champions", help="experiments as champion vs challenger, and the share of uploads under test (no API cost)").set_defaults(fn=cmd_champions)
    s = sub.add_parser("audit", help="read-only check of the YouTube settings that can keep videos out of feeds")
    s.add_argument("--send", action="store_true"); s.set_defaults(fn=cmd_audit)
    s = sub.add_parser("metric-set", help="store a number only YouTube Studio shows, e.g. impressionsCtr 4.2 (percent)")
    s.add_argument("video_id"); s.add_argument("name"); s.add_argument("value", type=float); s.set_defaults(fn=cmd_metric_set)
    s = sub.add_parser("thumbnail", help="draw thumb_a.jpg and thumb_b.jpg from a plan that has a `thumbnail` block")
    s.add_argument("plan"); s.add_argument("--out", default="."); s.set_defaults(fn=cmd_thumbnail)
    secrets.load_env()
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
