"""One unattended run: collect metrics -> plan (Claude API) -> render -> review -> schedule the upload.

Safe to run again on the same day: limits, idempotency keys and `upload_key` stop repeats.
Every stop is reported with its reason; nothing is retried silently.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
import time

from .. import rights
from ..adapters import claude_api, telegram, tts_kokoro
from ..adapters.datasets import registry, store
from ..core import budget, config, db
from ..core.log import get_logger
from . import analyst, benchmark, failstats, health, learner, planner, producer, publisher, reviewer, scorecard, stalled, tracker

log = get_logger("daily")


MAX_ATTEMPTS = 4  # plans made per run: as chosen, fresh on the same topic, another question, a safe topic
MAX_FAILS_PER_DAY = 6  # failed attempts per local day over all runs
ATTEMPT_KINDS = ("plan", "fresh", "other", "safe")
FAILS = "review_fails"


def fails_today(con: sqlite3.Connection, day: str) -> int:
    d, _, n = str(db.get_setting(con, FAILS) or "").partition(":")
    return int(n) if d == day and n.isdigit() else 0


def bump_fails(con: sqlite3.Connection, day: str) -> None:
    db.set_setting(con, FAILS, f"{day}:{fails_today(con, day) + 1}")


def note_plan_failure(con: sqlite3.Connection, vid: str, now: dt.datetime, problems: list[str], step, trend_id: str = "") -> bool:
    """A plan turned back before it was saved: count a content failure day on its number (stalled.py). Bookkeeping only;
    it never stops or extends the run. True when this failure closed the number."""
    try:
        states = stalled.load(con)
        was = vid in stalled.closed_ids(states)
        st = stalled.record_failure(states, vid, now.astimezone(dt.timezone.utc).date().isoformat(),
                                    stalled.kind_of_problems(problems), stalled.known_questions(con, vid), trend_id=trend_id)
        stalled.save(con, states)
        if st.closed and not was:
            step("closed", video_id=vid, reason=st.reason)
            return True
    except Exception as e:  # noqa: BLE001
        log.warning(f"stalled bookkeeping failed: {type(e).__name__}: {e}"[:200])
    return False


def close_if_capped(con: sqlite3.Connection, vid: str | None, err: Exception, step, trend_id: str = "") -> None:
    """The per-video cap turned the call back: no later try could spend on this number, so it is closed and the next
    scheduled run draws a new one. The cap and the number's spent cost are unchanged; no attempt is added."""
    if not vid or not str(err).startswith("per-video cap"):
        return
    try:
        states = stalled.load(con)
        if vid in stalled.closed_ids(states):
            return
        st = stalled.close_for_cap(states, vid, stalled.known_questions(con, vid), trend_id=trend_id)
        stalled.save(con, states)
        step("closed", video_id=vid, reason=st.reason)
    except Exception as e:  # noqa: BLE001
        log.warning(f"stalled bookkeeping failed: {type(e).__name__}: {e}"[:200])


def close_if_no_room(con: sqlite3.Connection, fmt: str, vid: str, step, trend_id: str = "") -> bool:
    """Before any paid call of an attempt: a number whose own spend leaves less than one attempt under the per-video cap is
    closed now, so the packaging call is not paid only for the plan call to be stopped by the cap. Caps unchanged; True if closed."""
    try:
        if budget.spent(con, vid)["video"] + config.MIN_ATTEMPT_USD[fmt] <= config.CAP_PER_VIDEO:
            return False
        states = stalled.load(con)
        if vid in stalled.closed_ids(states):
            return False
        st = stalled.close_for_cap(states, vid, stalled.known_questions(con, vid), trend_id=trend_id)
        stalled.save(con, states)
        step("closed", video_id=vid, reason=st.reason)
        return True
    except Exception as e:  # noqa: BLE001
        log.warning(f"stalled preflight failed: {type(e).__name__}: {e}"[:200])
        return False


def other_topic(topic: str | None, failed: list[str]) -> str:
    """Attempt 3: another question than the one that kept failing. The findings are only the check names."""
    names = sorted({f.split(":", 1)[0] for f in failed if f})
    head = f"Choose a different question from the earlier attempt{' (' + topic[:120] + ')' if topic else ''}. "
    return head + ("The earlier plans were turned back at: " + ", ".join(names[:6]) + ". " if names else "") + \
        "Prefer a plain comparison between two dates in one dataset, with few moving parts."


def safe_topic(data: dict, today: dt.date | None = None) -> str:
    """Attempt 4: a plain question from OPS/config/safe_topics.json whose datasets are all on hand and have no missing
    month (the day picks among them). With none eligible: the dataset with the fewest missing months, a generic ask."""
    try:
        listed = json.loads((config.OPS / "config" / "safe_topics.json").read_text())["topics"]
    except (OSError, ValueError, KeyError):
        listed = []
    ok = [t for t in listed if t.get("datasets") and all(d in data and not planner.missing_months(data[d][0]) for d in t["datasets"])]
    if ok:
        t = ok[(today or dt.date.today()).toordinal() % len(ok)]
        return (f"Safe mode: {t['question']} Use only {', '.join(t['datasets'])}. Compare two dates, each a data point. "
                "No claims about streaks, continuity or 'every month', one plain conclusion.")
    ds = min(data, key=lambda k: (len(planner.missing_months(data[k][0])), k))
    return (f"Safe mode: use only the dataset {ds}. One comparison between two dates, stated once and computed by data points. "
            "No claims about streaks, continuity or 'every month', no ranking of many years, one plain conclusion.")


REPEAT_STOPS = {"visual_qa"}  # picture faults come from the renderer, not from the question: a new number draws them again


def fault_kinds(bad: list[str]) -> set[str]:
    """The kinds of review finding that stop a run when they repeat: the word before the first colon, picture faults only.
    Script faults (fact_check, wording ...) keep the owner's four attempts of 2026-12-04."""
    return {k for k in (str(b).split(":", 1)[0].strip() for b in bad if ":" in str(b)) if k in REPEAT_STOPS}


def repeated_faults(prev: set[str], bad: list[str]) -> set[str]:
    """Kinds that failed the review in the last attempt and fail it again now."""
    return prev & fault_kinds(bad)


def review_loop(con, path, vid, step, *, env, client, tts, workers, data):
    """Render and review a plan; a failed review goes back to the writer once. Returns (passed, last verdict, findings)."""
    revised = False
    while True:
        prep = producer.prepare(path, con, tts=tts)
        bad = reviewer.preflight(prep)
        if bad:
            verdict = "REVISE"
            step("review", verdict=verdict, issues=bad, preflight=True)
        else:
            m = producer.produce(path, con, tts=tts, workers=workers, prepared=prep)
            step("produce", duration=m["duration"], version=m["version"])
            r = reviewer.review(vid, con, env=env, client=client)
            verdict = r["verdict"]
            bad = [f"{c['name']}: {c['evidence']}" for c in r["checks"] if c["result"] in ("FAIL", "WARN")]
            step("review", verdict=verdict, issues=bad)
            if verdict == "PASS":
                return True, verdict, []
        con.execute("INSERT INTO lessons(video_id, kind, text) VALUES(?,?,?)", (vid, "review_fail", "; ".join(bad)[:500]))
        con.commit()
        if revised:
            return False, verdict, bad
        try:
            path = planner.revise(con, path, bad, client=client, data=data, env=env)
        except (claude_api.Disabled, claude_api.Refused, claude_api.budget.BudgetExceeded):
            raise
        except Exception as e:  # noqa: BLE001
            step("revise", error=f"{type(e).__name__}: {str(e)[:160]}")
            return False, verdict, bad
        step("revise", findings=len(bad))
        revised = True


def pick_format(con: sqlite3.Connection, policy: dict, now: dt.datetime, only: str | None = None) -> str | None:
    """First format with room left today and this week. Long-form only on its weekday, when one is set.
    `only`: consider just this format whatever the weekday (test runs); the limits still apply."""
    order = list(policy.get("daily_formats", ["short"]))
    wd = policy.get("long_weekday")
    if wd is not None and now.astimezone(publisher.ZoneInfo(policy["timezone"])).weekday() == wd:
        order.insert(0, "long")
    if only:
        order = [only]
    for fmt in order:
        n = publisher.counts(con, fmt, now, policy["timezone"])
        if n["day"] < policy["per_day"][fmt] and n["week"] < policy["per_week"][fmt]:
            return fmt
    return None


def run(con: sqlite3.Connection, *, now: dt.datetime | None = None, env: str | None = None, uploader=None,
        client=None, tts=None, topic: str | None = None, workers: int = 4, fetch=store.fetch,
        fmt: str | None = None) -> dict:
    env = env or config.APP_ENV
    only = fmt
    now = now or dt.datetime.now(dt.timezone.utc)
    policy = publisher.load_policy()
    rights.sync(con)
    t0 = time.monotonic()
    out: dict = {"started": now.isoformat(timespec="seconds"), "env": env, "steps": []}

    def step(name: str, **kw) -> None:
        out["steps"].append({"step": name, **kw})

    def stop(reason: str) -> dict:
        out["result"], out["reason"] = "HOLD", reason
        log.warning(f"daily run stopped: {reason}")
        _budget_note(con, out)
        _clock(out, t0)
        _save(out)
        return out

    if reason := config.prod_blocked_reason(env):
        return stop(f"owner switch: {reason}")  # before any call, paid or not
    try:
        uploader = uploader or publisher.make_uploader(env)
        step("metrics", **analyst.collect(con, uploader, now))
    except Exception as e:  # noqa: BLE001  metrics must not block the rest
        step("metrics", error=f"{type(e).__name__}: {e}")

    reason = publisher.paused(con)
    if reason:
        return stop(f"kill switch: {reason}")
    if env == "prod" and not policy.get("enabled"):
        return stop("auto-publish policy not approved (config/autopublish.json enabled=false)")
    if client is None and not claude_api.available():
        return stop("Claude API key is not set; Planner is off")
    zone_day = now.astimezone(publisher.ZoneInfo(policy["timezone"])).date().isoformat()
    if fails_today(con, zone_day) >= MAX_FAILS_PER_DAY:
        return stop("remake cap: today's failed attempts are used up")  # before any paid call
    if tts is None and env != "dev" and not tts_kokoro.timing_ready():
        # found before the script is paid for: without these the render would be estimated and the review would fail it
        return stop("caption word timing unavailable: onnx and kokoro-onnx>=0.6 must be installed")
    if only and env == "prod":
        return stop("a forced format is for test runs only; prod follows the schedule")
    fmt = pick_format(con, policy, now, only)
    if not fmt:
        return stop("publish limits reached for today or this week")

    fetched = {}
    for ds in registry.DATASETS:
        try:
            m = fetch(ds, con)
            verified = m["is_primary_source"] or m.get("primary_check")  # publisher data, or mirror history matched to it
            if verified or not (env == "prod" and policy.get("require_no_warn")):
                fetched[ds] = m["last"]
        except Exception as e:  # noqa: BLE001
            log.warning(f"dataset {ds} unavailable: {e}")
    step("fetch", datasets=fetched)
    data = {ds: store.load(ds) for ds in fetched}
    if not data:
        return stop("no dataset could be fetched from its primary source")

    try:  # weekly; a failure here never blocks the video
        b = benchmark.run(con, uploader, now, client=client)
        if "skipped" not in b:
            step("benchmark", **b)
    except Exception as e:  # noqa: BLE001
        step("benchmark", error=f"{type(e).__name__}: {e}"[:200])

    try:  # competitor panel: public numbers once a day, the only way to get 7/30/90-day curves; never blocks the video
        t = tracker.run(con, uploader, now)
        if "skipped" not in t:
            tracker.save_report(con, now)
            step("tracker", **t)
    except Exception as e:  # noqa: BLE001
        step("tracker", error=f"{type(e).__name__}: {e}"[:200])

    try:  # our own retention curves daily, patterns and official notes weekly; never blocks the video
        got = learner.run(con, uploader, now, client=client)
        if got["retention"].get("curves") or got["retention"].get("error") or got["retention"].get("late") or got.get("patterns") or "feeds" in got:
            step("learn", **got)
    except Exception as e:  # noqa: BLE001
        step("learn", error=f"{type(e).__name__}: {e}"[:200])

    try:  # targets against 7-day numbers, a hypothesis per miss, one remedy at a time; code only, never blocks the video
        analyst.register_experiments(con)
        card = scorecard.run(con, now)
        if card["judged"] or card.get("started") or card.get("closed"):
            step("scorecard", **card)
    except Exception as e:  # noqa: BLE001
        step("scorecard", error=f"{type(e).__name__}: {e}"[:200])

    try:  # shadow: missing / stuck / shrinking numbers, failed metrics steps, titles close to a competitor's; never blocks
        h = health.run(con, now)
        if h["items"]:
            step("health", counts=h["counts"], items=h["items"][:10])
    except Exception as e:  # noqa: BLE001
        step("health", error=f"{type(e).__name__}: {e}"[:200])

    try:  # weekly: which checks turned videos back this week; code only, never blocks the video
        f = failstats.weekly(con, now)
        if "skipped" not in f and f["checks"]:
            step("failstats", **f)
    except Exception as e:  # noqa: BLE001
        step("failstats", error=f"{type(e).__name__}: {e}"[:200])

    try:
        analyst.register_experiments(con)
        variant = analyst.next_variant(con, fmt)
        length = analyst.next_length_variant(con, fmt)
        title_bar = analyst.next_title_variant(con, fmt) == "T"
        slot, trend, topic, fallback = analyst.topic_slot(con, fmt, topic, data)
        if fallback:
            step("topic_slot", fallback=fallback)
    except (claude_api.Disabled, claude_api.Refused, claude_api.budget.BudgetExceeded) as e:
        return stop(f"planner: {e}")

    # Owner, 2026-12-04: a video that fails the review is made again, never uploaded as it is and never skipped. The day
    # has up to MAX_ATTEMPTS attempts: 1 the plan as chosen (+1 rewrite from the findings), 2 a fresh plan on the same
    # topic, 3 another question, 4 a safe topic picked by code from a dataset with no missing month. The review itself
    # is never loosened; the Claude API caps (per video, per day, per month) stop the loop like any other call.
    day = now.astimezone(publisher.ZoneInfo(policy["timezone"])).date().isoformat()
    failed_before = fails_today(con, day)
    failed: list[str] = []
    attempts = 0
    verdict = None
    path = None
    prev_kinds: set[str] = set()  # kinds of finding of the last failed review in this run
    closed_now = False  # a number closed in this run: its topic is not tried again under the next number
    while True:
        attempts += 1
        out["attempts"] = attempts
        kind = ATTEMPT_KINDS[min(attempts, len(ATTEMPT_KINDS)) - 1]
        if closed_now and kind in ("plan", "fresh"):
            kind = "other"
        if attempts > 1:
            step("remake", attempt=attempts, kind=kind)
        use_topic = {"plan": topic, "fresh": topic, "other": other_topic(topic, failed), "safe": safe_topic(data)}[kind]
        working = planner.next_id(con, fmt)  # the number this attempt's plan will carry until it is saved
        title_bar = analyst.next_title_variant(con, fmt, working) == "T"  # balanced inside this number's topic
        variant = analyst.next_variant(con, fmt, working, "T" if title_bar else "N")  # balanced inside this number's topic x title cell
        on_trend = trend["id"] if trend and kind in ("plan", "fresh") else ""
        if close_if_no_room(con, fmt, working, step, on_trend):  # no paid call yet: give the number up, take the next
            closed_now = True
            if kind in ("plan", "fresh"):
                kind, use_topic = "other", other_topic(topic, failed)
                on_trend = ""
            working = planner.next_id(con, fmt)
        try:
            try:
                path = planner.generate(con, fmt=fmt, topic=use_topic, client=client, data=data, variant=variant,
                                        length=length if attempts == 1 else None, title_bar=title_bar, env=env)
            except planner.PlanRejected as e:
                if length != "L" or attempts > 1:
                    raise
                step("plan_long_cut_rejected", error=str(e)[:200])  # exp005: fall back to the usual length, not counted as L
                length = "S"
                path = planner.generate(con, fmt=fmt, topic=use_topic, client=client, data=data, variant=variant, title_bar=title_bar, env=env)
        except planner.PlanRejected as e:
            verdict = None
            failed.append(f"plan rejected: {str(e)[:160]}")
            reason = f"plan rejected after {planner.MAX_REVISIONS} revisions: {e}"
            closed_now = note_plan_failure(con, working, now, getattr(e, "problems", [str(e)]), step, on_trend) or closed_now
        except (claude_api.Disabled, claude_api.Refused, claude_api.budget.BudgetExceeded) as e:
            close_if_capped(con, working, e, step, on_trend)
            return stop(f"planner: {e}")
        else:
            if kind in ("plan", "fresh"):
                analyst.mark_topic_slot(path, slot, trend)
            vid = json.loads(path.read_text())["video_id"]
            out["video_id"] = vid
            step("plan", file=path.name, style_variant=variant, length_variant=length if attempts == 1 else None,
                 title_variant="T" if title_bar else "N",
                 **({"topic_slot": slot, "trend_id": trend["id"] if trend else None} if slot and kind in ("plan", "fresh") else {}))
            try:
                ok, verdict, bad = review_loop(con, path, vid, step, env=env, client=client, tts=tts, workers=workers, data=data)
            except (claude_api.Disabled, claude_api.Refused, claude_api.budget.BudgetExceeded) as e:
                close_if_capped(con, vid, e, step, on_trend)
                return stop(f"planner: {e}")
            if ok:
                break
            failed.append("; ".join(bad)[:200])
            reason = f"review verdict {verdict}"
            repeat = repeated_faults(prev_kinds, bad)
            prev_kinds = fault_kinds(bad)
            if repeat:  # the same kind of fault twice in a row: another number would spend the day on it again
                bump_fails(con, day)
                return stop(f"same fault twice ({', '.join(sorted(repeat))}): {reason}")
        bump_fails(con, day)
        if attempts >= MAX_ATTEMPTS or failed_before + attempts >= MAX_FAILS_PER_DAY:
            return stop(reason)

    try:
        p = publisher.publish(vid, con, uploader=uploader, now=now, env=env, policy=policy)
    except publisher.Hold as e:
        return stop(f"publish: {e}")
    step("publish", **{k: p.get(k) for k in ("status", "platform_video_id", "publish_at", "thumbnail", "captions", "playlists", "chapters")})
    studio = (json.loads(path.read_text()).get("packaging") or {}).get("studio_titles") or []
    if len(studio) > 1 and p.get("platform_video_id"):  # title-first gate, long-form: the owner may start a Studio title test
        step("studio_titles", titles=studio, platform_video_id=p["platform_video_id"])
    out["result"] = "OK"
    _budget_note(con, out)
    _clock(out, t0)
    _save(out)
    return out


def run_day(con: sqlite3.Connection, max_videos: int = 2, **kw) -> list[dict]:
    """Make every video today's limits allow: on the long-form weekday that is the long video and then a short."""
    outs = [run(con, **kw)]
    while outs[-1]["result"] == "OK" and len(outs) < max_videos and not kw.get("fmt"):
        policy, now = publisher.load_policy(), kw.get("now") or dt.datetime.now(dt.timezone.utc)
        if not pick_format(con, policy, now):
            break
        outs.append(run(con, **kw))
    return outs


PRODUCTION_DAY = "production_day"


def claim_production_day(con: sqlite3.Connection, now: dt.datetime | None = None, tz: str | None = None) -> str | None:
    """The day's production runs once. Returns the local date it claims, or None when a production already started today.

    The 06:17 KST schedule, the 06:50 KST stand-in and a manual production=yes run all pass through here. They share
    one concurrency group, so they never run at the same time; a schedule that GitHub starts late finds the day taken.
    """
    now = now or dt.datetime.now(dt.timezone.utc)
    tz = tz or "Asia/Seoul"
    today = now.astimezone(publisher.ZoneInfo(tz)).date().isoformat()
    if db.get_setting(con, PRODUCTION_DAY) == today:
        # Owner, 2026-12-04: data needs a video every day. A day that ended without a passed, uploaded video stays open for
        # the next stand-in or manual production, until the day's failed attempts reach MAX_FAILS_PER_DAY.
        if video_today(con, today, tz) or fails_today(con, today) >= MAX_FAILS_PER_DAY:
            return None
        return today
    db.set_setting(con, PRODUCTION_DAY, today)
    return today


def video_today(con: sqlite3.Connection, day: str, tz: str = "Asia/Seoul") -> bool:
    """A video that passed the review was uploaded today (local day)."""
    zone = publisher.ZoneInfo(tz)
    for r in con.execute("SELECT created_at FROM publications WHERE status != 'REMOVED'").fetchall():
        made = dt.datetime.fromisoformat(r["created_at"]).replace(tzinfo=dt.timezone.utc)
        if made.astimezone(zone).date().isoformat() == day:
            return True
    return False


STANDIN_LINE = "예약 제작(06:17)이 시작되지 않아 06:50 대체 실행이 오늘 제작을 돌렸다. GitHub 예약 실행이 빠진 날이다"
RETRY_LINE = "오늘 제작은 이미 한 번 시작됐지만 영상이 아직 없어 대체 실행이 다시 시도했다"


def reminder_lines(today: dt.date | None = None) -> list[str]:
    """Dated things only the owner can do, such as renewing a token before it expires: OPS/config/reminders.json,
    a list of {"date": "YYYY-MM-DD", "text": ..., "days_before": 7}. Said every day from `days_before` days ahead
    until three days after the date. A missing or broken file says nothing: it must never stop the summary."""
    try:
        items = json.loads((config.OPS / "config" / "reminders.json").read_text())
        today = today or dt.datetime.now(publisher.ZoneInfo("Asia/Seoul")).date()
        lines = []
        for it in items:
            left = (dt.date.fromisoformat(it["date"]) - today).days
            if -3 <= left <= int(it.get("days_before", 7)):
                when = f"{left}일 남음" if left > 0 else "오늘" if left == 0 else f"{-left}일 지남"
                lines.append(f"기한 알림({it['date']}, {when}): {str(it['text'])[:200]}")
        return lines
    except (OSError, ValueError, KeyError, TypeError):
        return []


def message(outs: list[dict], tz: str = "Asia/Seoul", today: dt.date | None = None) -> str:
    """The owner's summary of one day's runs: what was scheduled, why a run stopped, and the cost warning."""
    standin = outs[0].get("standin") if outs else None
    lines = [RETRY_LINE if standin == "retry" else STANDIN_LINE] if standin else []
    for o in outs:
        vid = o.get("video_id") or "영상 없음"
        if o["result"] == "OK":
            p = next((s for s in o["steps"] if s["step"] == "publish"), {})
            when = p.get("publish_at")
            if when:
                when = dt.datetime.fromisoformat(when.replace("Z", "+00:00")).astimezone(publisher.ZoneInfo(tz)).strftime("%m-%d %H:%M KST")
            lines.append(f"업로드 완료: {vid} ({p.get('status')}), 공개 예정 {when or '없음'}")
            if str(p.get("thumbnail") or "").startswith("FAILED"):
                lines.append(f"썸네일 {p['thumbnail']}")
            for k, label in (("captions", "자막"), ("playlists", "재생목록")):
                if str(p.get(k) or "").startswith("FAILED"):
                    lines.append(f"{label} {p[k]}")
            if str(p.get("chapters") or "").startswith("FAILED"):
                lines.append(f"챕터 확인 실패: {vid}. YouTube에 저장된 설명란이 챕터 조건에 안 맞음(상세는 실행 기록). 영상은 올라갔다")
            if any(s.get("step") == "revise" and not s.get("error") for s in o["steps"]):
                lines.append(f"자동 수정: {vid}. 검수에서 한 번 걸려 대본을 고쳐 다시 만들었고 통과했다")
            st = next((s for s in o["steps"] if s["step"] == "studio_titles"), None)
            if st:
                lines.append(f"Studio 제목 A/B 후보 {len(st['titles'])}안 준비: {vid}. PC Studio에서 이 영상 제목 옆 A/B 테스트에 넣으면 된다"
                             f"(선택, 썸네일은 그대로). 제목: " + " / ".join(st["titles"]))
            if o.get("resolved"):
                lines.append(f"해결됨: {vid}. 앞서 걸린 문제({o['resolved']})를 고쳐 검수를 통과했다")
        else:
            lines.append(stop_line(o))
    lines += public_lines(outs, tz)
    lines += learn_lines(outs)
    lines += scorecard_lines(outs)
    warn = next((o["budget_warning"] for o in reversed(outs) if o.get("budget_warning")), None)
    if warn:
        lines.append(warn)
    lines += reminder_lines(today)
    return f"[Price Tag Atlas · {outs[0]['env']}]\n" + "\n".join(lines)


# What each review check means to the owner, in a few Korean words. The English evidence stays in the run log.
CHECK_KO = {
    "spelling": "오타·문법", "narration_matches_caption": "자막과 음성 내용 불일치", "claims_sourced": "출처 없는 문장",
    "numbers_in_context": "숫자가 틀리거나 엉뚱한 곳에 붙음", "visual_qa": "화면 깨짐·가림", "caption_sync": "자막 싱크",
    "caption_words": "자막이 단어 시각에 안 맞음", "scene_values": "화면 카운터·장면 값 불일치",
    "data_period": "데이터에 없는 달·기간 표현", "text_hygiene": "자막·화면 글자 오류(중복어·깨진 표시)",
    "container": "영상 길이·규격", "word_count": "대본 분량", "numbers_vs_source": "숫자가 원자료와 다름",
    "packaging_numbers": "제목·썸네일·설명란 숫자", "promise_kept": "제목의 약속을 도입부가 안 지킴",
    "intro_delivers": "도입부가 늦음", "layout_overflow": "글자가 화면 밖으로 나감", "originality": "이전 영상과 너무 비슷함",
    "unique_insight": "새 정보 없음", "loudness": "음량", "narration_gaps": "음성 공백", "frozen_picture": "화면 멈춤",
    "numbers_settled": "숫자가 멈추기 전에 장면 전환", "caption_length": "자막 길이", "data_freshness": "데이터가 오래됨",
    "primary_source": "1차 출처 아님", "banned_phrases": "금지 표현", "advice_language": "조언·투자 표현",
    "fake_anecdote": "지어낸 사례", "ai_disclosure": "AI 고지 누락", "source_on_screen": "화면 출처 표기", "titles": "제목 규칙",
    "rights": "권리 미확인 자산", "artifact_hash": "렌더 후 파일이 바뀜",
}
NEXT_RUN = "업로드 안 함. 다음 정기 실행이 새 대본으로 만든다"


def stop_line(o: dict) -> str:
    """One Korean line for the owner: what stopped, why, and whether anything retries by itself (owner, 2026-12-02:
    the English review evidence in the alert was unreadable on a phone). The evidence itself is in the run log."""
    vid, reason = o.get("video_id") or "영상 없음", str(o.get("reason") or "")
    rv = next((s for s in reversed(o.get("steps", [])) if s.get("step") == "review" and s.get("verdict") != "PASS"), None)
    if rv:
        names = list(dict.fromkeys(i.split(":", 1)[0].strip() for i in rv.get("issues", [])))
        what = ", ".join(CHECK_KO.get(n, n) for n in names[:4]) + (f" 외 {len(names) - 4}건" if len(names) > 4 else "")
        fix = next((s for s in o.get("steps", []) if s.get("step") == "revise"), None)
        tried = (f"자동 재제작 {o['attempts']}회 후에도 걸림(대본 수정·새 대본·다른 주제·안전 주제 순)" if o.get("attempts", 1) > 1 else
                 "자동 수정 1회 후에도 걸림" if fix and not fix.get("error") else
                 "자동 수정을 못 함(대본 재작성 실패)" if fix else "자동 수정 없음")
        return f"정지: {vid}. 검수에서 걸림({what or '사유는 실행 기록 참조'}). {tried}. {NEXT_RUN}"
    if reason.startswith("plan rejected"):
        return f"정지: {vid}. 대본이 사전 검사를 끝내 통과하지 못함. {NEXT_RUN}"
    low = reason.lower()
    if "login expired" in low or "invalid_grant" in low:
        return "정지: YouTube 로그인이 만료됐거나 갱신에 실패함. 업로드·공개 확인이 멈췄다. 오너가 `pta auth youtube`로 다시 로그인하고 YT_REFRESH_TOKEN을 바꾼 뒤 재개해야 한다"
    if reason.startswith("kill switch"):
        return f"정지: {vid}. 자동 정지 상태라 실행하지 않음({reason.split(': ', 1)[1][:80]}). 자동 재시도 없음, 원인을 고친 뒤 재개해야 한다"
    if "monthly cap" in low:
        return f"정지: {vid}. Claude API 이번 달 예산을 다 씀. 제작을 멈췄다. 다음 달 1일에 자동 재개(상한을 올리려면 오너 결정)"
    if "daily cap" in low or "per-video cap" in low:
        return f"정지: {vid}. Claude API 하루·영상당 예산 상한에 닿음. 다음 정기 실행에서 다시 시도한다"
    if "quota" in low or "ratelimitexceeded" in low:
        return f"정지: {vid}. YouTube API 하루 쿼터를 다 씀. 쿼터는 태평양 시간 자정에 초기화되고 다음 정기 실행에서 다시 시도한다"
    if reason.startswith("auto-publish policy"):
        return f"정지: {vid}. 자동 공개가 꺼져 있음(오너가 '공개 켜' 하기 전까지 정상)"
    if reason.startswith("remake cap"):
        return f"정지: {vid}. 오늘 재제작 실패 상한({MAX_FAILS_PER_DAY}회)을 다 씀. 비용 보호로 멈췄다. 다음 날 정기 실행에서 다시 시도한다"
    if reason.startswith("publish limits"):
        return f"정지: {vid}. 오늘·이번 주 업로드 한도를 채움. 다음 정기 실행에서 이어간다"
    if reason.startswith("no dataset"):
        return f"정지: {vid}. 통계 원자료를 받지 못함. 다음 정기 실행에서 다시 받는다"
    if reason.startswith("planner:") or reason.startswith("Claude API"):
        return f"정지: {vid}. 대본 작성(Claude API)을 못 함: 키·예산 확인 필요. 다음 정기 실행에서 다시 시도한다"
    if reason.startswith("caption word timing"):
        return f"정지: {vid}. 자막 단어 시각 도구(onnx, kokoro-onnx 0.6 이상)가 설치돼 있지 않음. 대본 비용은 쓰지 않았다. 자동 재시도 없음, 설치를 고쳐야 한다"
    if reason.startswith("publish:"):
        return f"정지: {vid}. 검수는 통과했지만 업로드 실패. 자동 재시도 없음, 실행 기록 확인 필요"
    return f"정지: {vid}. 사유는 실행 기록 참조. 자동 재시도 없음"


def remember_stops(con: sqlite3.Connection, outs: list[dict]) -> None:
    """Keep what stopped each video, so a later pass of the same video can be reported as resolved."""
    for o in outs:
        if o.get("result") != "OK" and o.get("video_id"):
            line = stop_line(o)
            db.set_setting(con, f"held:{o['video_id']}", line[line.index("(") + 1:line.index(")")] if "(" in line else "업로드 실패")
            rv = next((s for s in o.get("steps", []) if s.get("step") == "review"), {})
            for i in rv.get("issues", []):
                log.warning(f"review finding: {i}", extra={"video_id": o["video_id"]})


def resolved(con: sqlite3.Connection, video_id: str) -> str | None:
    """What had stopped this video, once, when it now passes: the caller reports it as resolved."""
    was = db.get_setting(con, f"held:{video_id}")
    if was:
        con.execute("DELETE FROM settings WHERE key=?", (f"held:{video_id}",))
        con.commit()
    return was or None


def public_lines(outs: list[dict], tz: str = "Asia/Seoul") -> list[str]:
    """What YouTube itself says after a publish time has passed: public, or still not (owner, 2026-12-02)."""
    lines, seen = [], set()
    for o in outs:
        for s in o.get("steps", []):
            if s.get("step") != "metrics":
                continue
            for vid, pid in s.get("public", []):
                if pid not in seen:
                    lines.append(f"공개 확인: {vid} 가 YouTube에서 공개 상태다 https://youtu.be/{pid}")
            for vid, pid, privacy in s.get("late", []):
                if pid not in seen:
                    lines.append(f"공개 지연: {vid} 예약 시각이 지났는데 YouTube에서 아직 {privacy} 상태다. Studio 확인 필요 ({pid})")
            seen.update(p[1] for p in s.get("public", []) + s.get("late", []))
    return lines


def confirm_public(con: sqlite3.Connection, *, uploader=None, env: str | None = None, now: dt.datetime | None = None,
                   send=telegram.send) -> dict:
    """Only the check: ask YouTube about every scheduled video whose publish time has passed, record it, and tell the
    owner in one line when one went public or is late. Makes no video."""
    env = env or config.APP_ENV
    out = analyst.collect(con, uploader or publisher.make_uploader(env), now)
    lines = public_lines([{"steps": [{"step": "metrics", **out}]}])
    if lines:
        try:
            out["telegram"] = "sent" if send(f"[Price Tag Atlas · {env}]\n" + "\n".join(lines), con) else "off"
        except Exception as e:  # noqa: BLE001
            out["telegram"] = f"failed ({type(e).__name__})"
    return out


def learn_lines(outs: list[dict]) -> list[str]:
    """Whether the 7-day retention curves arrived: said once when they do, and when one is two days overdue or the
    request failed. Silent on ordinary days."""
    lines, seen = [], set()
    for o in outs:
        for s in o.get("steps", []):
            if s.get("step") != "learn":
                continue
            if s.get("error"):
                lines.append(f"학습 단계 오류: {str(s['error'])[:160]}")
                continue
            r = s.get("retention") or {}
            got = [v for v in r.get("videos", []) if v not in seen]
            seen.update(got)
            if got:
                lines.append(f"시청 곡선 수집: {', '.join(got)} (교훈 {r.get('lessons', 0)}건, 조회 100 미만이면 교훈 없음)")
            late = [v for v in r.get("late", []) if v not in seen]
            seen.update(late)
            if late:
                lines.append(f"시청 곡선 미도착: {', '.join(late)} (공개 9일 넘음, 14일까지 매일 다시 시도)")
            if r.get("error"):
                lines.append(f"시청 곡선 요청 실패: {str(r['error'])[:160]}")
    return lines


def scorecard_lines(outs: list[dict]) -> list[str]:
    """Targets against the 7-day numbers: said on the day a video is judged or a remedy starts or closes."""
    lines = []
    for o in outs:
        for s in o.get("steps", []):
            if s.get("step") != "scorecard":
                continue
            new = [s2 for s2 in ([f"지표 판정 오류: {str(s['error'])[:160]}"] if s.get("error") else scorecard.lines(s)) if s2 not in lines]
            lines += new
    return lines


def notify(con: sqlite3.Connection, outs: list[dict], send=telegram.send) -> str:
    """Send the day's summary. A failed or missing bot never changes the run's result."""
    try:
        remember_stops(con, outs)
        for o in outs:
            if o.get("result") == "OK" and o.get("video_id"):
                o["resolved"] = resolved(con, o["video_id"])
    except Exception as e:  # noqa: BLE001
        log.warning(f"stop record failed: {e}")
    try:
        return "sent" if send(message(outs), con) else "off"
    except Exception as e:  # noqa: BLE001
        log.warning(f"telegram notify failed: {e}")
        return "failed"


def _budget_note(con: sqlite3.Connection, out: dict) -> None:
    w = budget.warning(con)
    if w:
        out["budget_warning"] = w
        log.warning(w)


def _clock(out: dict, t0: float) -> None:
    out["run_seconds"] = round(time.monotonic() - t0, 1)  # wall time of this run (production time per video, health.costs)


def _save(out: dict) -> None:
    d = config.DATA_DIR / "runs"
    d.mkdir(parents=True, exist_ok=True)
    name = out["started"][:10] + (f"-{out['video_id']}" if out.get("video_id") else "")
    (d / (name + ".json")).write_text(json.dumps(out, indent=1, ensure_ascii=False))
