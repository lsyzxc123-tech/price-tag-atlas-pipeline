"""Scorecard: targets against 7-day numbers, a hypothesis per miss, one remedy at a time, kept or dropped on a before/after reading."""
import datetime as dt
import json

import pytest

from pta.agents import analyst, daily, planner, scorecard
from test_learner import NOW, TIMING, curve

CFG = scorecard.load_config()


def add(con, vid, *, fmt="short", days_old=8, views=1000, engaged=800, avg=62.0, subs=4, hook="Your $100 lost $23.",
        title="What $100 buys now", pts=None, total=40.0):
    pub = (NOW - dt.timedelta(days=days_old)).strftime("%Y-%m-%dT%H:%M:%SZ")
    con.execute("INSERT INTO publications(upload_key, video_id, platform, platform_video_id, privacy, publish_at, status, format) "
                "VALUES(?,?,?,?,?,?,?,?)", (f"k-{vid}", vid, "youtube", f"yt-{vid}", "public", pub, "PUBLIC", fmt))
    con.execute("INSERT INTO scripts(video_id, format, hook, text, plan_sha256, timing, title) VALUES(?,?,?,?,?,?,?)",
                (vid, fmt, hook, "text", "sha", json.dumps({**TIMING, "total": total}), title))
    m = {"views": views, "averageViewPercentage": avg, "subscribersGained": subs}
    if engaged is not None:
        m["engagedViews"] = engaged
    for name, value in m.items():
        con.execute("INSERT INTO metrics(video_id, age_hours, name, value) VALUES(?,?,?,?)", (vid, 168, name, value))
    if pts is not False:
        con.executemany("INSERT INTO retention(video_id, ratio, watch, relative) VALUES(?,?,?,?)",
                        [(vid, a, b, c) for a, b, c in (pts or curve(drop=0.02))])
    con.commit()


def rows(con, vid):
    return {r["metric"]: r for r in con.execute("SELECT * FROM scorecard WHERE video_id=?", (vid,))}


LONG_HOOK = "So today we are going to look at what happened to the price of things over many years."  # 18 words


def test_each_metric_is_met_missed_or_na_and_a_verdict_is_written_once(con):
    add(con, "s010")                                        # 80% stayed, about 61% at the end, 5 subscribers per 1,000
    add(con, "s011", engaged=500, subs=1)                   # 50% stayed
    add(con, "s012", views=60, engaged=40)                  # under the view floor
    add(con, "s013", days_old=3)                            # too young
    add(con, "s014", engaged=None, pts=False)               # API gave no engaged views, no curve yet
    out = scorecard.run(con, NOW, CFG)
    a, b, c, e = rows(con, "s010"), rows(con, "s011"), rows(con, "s012"), rows(con, "s014")
    assert {m: r["status"] for m, r in a.items()} == {"stayed": "MET", "finish": "MET", "subs_per_1k": "MET"}
    assert a["stayed"]["value"] == 80 and a["subs_per_1k"]["value"] == 5
    assert b["stayed"]["status"] == "MISS" and b["subs_per_1k"]["status"] == "MISS" and b["subs_per_1k"]["value"] == 2
    assert all(r["status"] == "NA" and "100회 미만" in r["note"] for r in c.values())
    assert not rows(con, "s013")
    assert e["stayed"]["status"] == "NA" and e["finish"]["status"] == "NA" and e["subs_per_1k"]["status"] == "MET"
    assert {j["video_id"] for j in out["judged"]} == {"s010", "s011", "s014"} and "started" not in out  # NA is not reported
    # a verdict is never rewritten; an NA is tried again when the data arrives
    con.execute("UPDATE metrics SET value=900 WHERE video_id='s011' AND name='engagedViews'")
    con.execute("INSERT INTO metrics(video_id, age_hours, name, value) VALUES('s014', 168, 'engagedViews', 750)")
    again = scorecard.run(con, NOW + dt.timedelta(days=1), CFG)
    assert rows(con, "s011")["stayed"]["value"] == 50
    assert [(j["video_id"], j["metric"], j["status"]) for j in again["judged"]] == [("s014", "stayed", "MET")]


def test_a_miss_gets_a_hypothesis_from_comparison_or_says_there_is_none(con):
    add(con, "s010", hook="Your $100 lost $23.")
    add(con, "s011", hook="Rent took half of this paycheck.")
    add(con, "s012", engaged=500, hook=LONG_HOOK, pts=curve(drop=0.2))
    add(con, "s013", engaged=500, hook="Short one.", pts=curve(drop=0.5))
    scorecard.run(con, NOW, CFG)
    long_hook, short_hook = rows(con, "s012"), rows(con, "s013")
    assert long_hook["stayed"]["variable"] == "hook" and "18단어" in long_hook["stayed"]["note"] and "2편의 중앙값" in long_hook["stayed"]["note"]
    assert "exp001-short-style" not in long_hook["stayed"]["note"]  # no variant recorded on this upload
    assert short_hook["stayed"]["variable"] is None and "가설 없음" in short_hook["stayed"]["note"]  # shorter than the videos that met
    assert short_hook["finish"]["status"] == "MISS" and short_hook["finish"]["variable"] == "drop_scene"
    assert "4번째 줄(text_card 장면" in short_hook["finish"]["note"]
    assert short_hook["subs_per_1k"]["status"] == "MET"


def test_low_subscribers_after_an_earlier_miss_get_no_hypothesis_of_their_own(con):
    add(con, "s010", engaged=500, subs=0)
    add(con, "s011", subs=1)
    scorecard.run(con, NOW, CFG)
    assert rows(con, "s010")["subs_per_1k"]["variable"] is None and "앞 단계(넘기지 않고 본 비율)" in rows(con, "s010")["subs_per_1k"]["note"]
    assert rows(con, "s011")["subs_per_1k"]["variable"] == "cta"


def test_one_bad_video_changes_nothing_and_a_repeated_miss_starts_one_remedy(con):
    add(con, "s010", engaged=500, hook=LONG_HOOK)
    add(con, "s011", engaged=520, hook=LONG_HOOK, days_old=9)
    out = scorecard.run(con, NOW, CFG)
    assert "started" not in out and scorecard.planner_context(con, "short") is None
    add(con, "s012", engaged=540, hook=LONG_HOOK, days_old=10)
    out = scorecard.run(con, NOW, CFG)
    s = out["started"][0]
    assert (s["metric"], s["variable"], s["misses"], s["judged"]) == ("stayed", "hook", 3, 3) and len(out["started"]) == 1
    r = con.execute("SELECT * FROM remedies").fetchone()
    assert r["baseline"] == 52 and r["spread"] == 2 and "at most 15 words" in r["directive"] and "비교 없이 시험" in r["basis"]
    assert scorecard.run(con, NOW, CFG) == {"judged": []}  # nothing new, and no second remedy while one is active
    text = scorecard.planner_context(con, "short", "s020")
    assert "at most 15 words" in text and "only change of this kind" in text
    assert scorecard.planner_context(con, "long") is None and scorecard.planner_context(con, "short", only={"title"}) is None
    assert "at most 15 words" in planner.brief(con, "short", "s021", None)
    assert {r["video_id"] for r in con.execute("SELECT video_id FROM remedy_videos")} == {"s020", "s021"}
    msg = "\n".join(scorecard.lines(out, CFG))
    assert "지표 판정: s012 목표 달성 2/3. 미달: 넘기지 않고 본 비율 54%(목표 70%). 가설: 첫 줄 18단어" in msg
    assert "보완 시작(쇼츠): 넘기지 않고 본 비율이 최근 3편 중 3편 미달. 다음 4편에 한 가지만 바꾼다: 첫 줄 길이" in msg


def start(con):
    for i, e in enumerate((500, 520, 540)):
        add(con, f"s01{i}", engaged=e, hook=LONG_HOOK, days_old=20 + i)
    scorecard.run(con, NOW - dt.timedelta(days=10), CFG)
    return con.execute("SELECT id FROM remedies").fetchone()["id"]


@pytest.mark.parametrize("after, status, word", [((760, 740, 720, 700), "ADOPTED", "채택"), ((530, 500, 540, 520), "REVERTED", "되돌림")])
def test_remedy_is_kept_or_dropped_on_the_videos_made_under_it(con, after, status, word):
    rid = start(con)
    for i, e in enumerate(after):
        add(con, f"s02{i}", engaged=e, days_old=8)
        scorecard.planner_context(con, "short", f"s02{i}")
    add(con, "s030", engaged=100, days_old=8)  # public in the same days but not made under the remedy: not counted
    out = scorecard.run(con, NOW, CFG)
    assert out["closed"][0]["status"] == status and word in out["closed"][0]["result"] and "이전 3편 52%" in out["closed"][0]["result"]
    assert con.execute("SELECT status FROM remedies WHERE id=?", (rid,)).fetchone()["status"] == status
    assert "인과로 단정하지 않는다" in con.execute("SELECT text FROM lessons WHERE kind='remedy_result'").fetchone()["text"]
    text = scorecard.planner_context(con, "short")
    if status == "ADOPTED":
        assert "held up" in text and "at most 15 words" in text
    else:
        assert text is None
    # the same variable is not tried twice for the same metric
    assert all(p["variable"] != "hook" for p in scorecard.patterns(con, "short", CFG) if p["metric"] == "stayed")
    assert "보완 판정(쇼츠)" in "\n".join(scorecard.lines(out, CFG))


def test_remedy_without_enough_videos_stays_open_then_closes_as_inconclusive(con):
    start(con)
    add(con, "s020", engaged=900, days_old=8)
    scorecard.planner_context(con, "short", "s020")
    assert "closed" not in scorecard.run(con, NOW, CFG)
    out = scorecard.run(con, NOW + dt.timedelta(days=40), CFG)
    assert out["closed"][0]["status"] == "INCONCLUSIVE" and "1편뿐" in out["closed"][0]["result"]


def test_a_variable_under_a_running_experiment_is_left_alone(con):
    analyst.register_experiments(con)
    for i in range(3):
        add(con, f"l01{i}", fmt="long", engaged=None, avg=25.0, days_old=8 + i, total=600.0, pts=curve(drop=0.0))
    for i in range(2):
        add(con, f"l02{i}", fmt="long", engaged=None, avg=55.0, days_old=30 + i, total=300.0, pts=curve(drop=0.0))
    out = scorecard.run(con, NOW, CFG)
    r = rows(con, "l010")
    assert r["ctr"]["status"] == "NA" and "pta metric-set l010 impressionsCtr" in r["ctr"]["note"]
    assert r["intro_30s"]["status"] == "MET"
    assert r["avg_viewed"]["status"] == "MISS" and r["avg_viewed"]["variable"] is None and "exp005-long-length에서 실험 중" in r["avg_viewed"]["note"]
    assert "started" not in out
    con.execute("UPDATE experiments SET result='S kept' WHERE id='exp005-long-length'")
    con.execute("DELETE FROM scorecard WHERE metric='avg_viewed' AND status='MISS'")
    out = scorecard.run(con, NOW, CFG)
    assert rows(con, "l010")["avg_viewed"]["variable"] == "length" and out["started"][0]["variable"] == "length"
    assert "about 300 seconds" in con.execute("SELECT directive FROM remedies").fetchone()["directive"]


def test_studio_only_number_is_entered_by_hand_and_judged_on_the_next_run(con):
    add(con, "l010", fmt="long", engaged=None)
    scorecard.run(con, NOW, CFG)
    assert rows(con, "l010")["ctr"]["status"] == "NA"
    for bad in (("l010", "views", 5.0), ("l010", "impressionsCtr", 140.0), ("l999", "impressionsCtr", 5.0)):
        with pytest.raises(ValueError):
            scorecard.set_manual(con, *bad)
    scorecard.set_manual(con, "l010", "impressionsCtr", 2.5)
    out = scorecard.run(con, NOW, CFG)
    assert rows(con, "l010")["ctr"]["status"] == "MISS" and rows(con, "l010")["ctr"]["variable"] == "title"
    assert [(j["metric"], j["status"]) for j in out["judged"]] == [("ctr", "MISS")]
    report = scorecard.report(con, CFG)
    assert "롱폼 목표: 노출 클릭률 4% 이상" in report and "l010: 노출 클릭률 2.5% 미달" in report and "판정할 영상 없음" in report


def test_daily_message_carries_the_verdict_once_and_errors_do_not_stop_the_run(con):
    add(con, "s010", engaged=500)
    step = {"step": "scorecard", **scorecard.run(con, NOW, CFG)}
    base = {"env": "test", "result": "HOLD", "reason": "publish limits reached", "video_id": None}
    msg = daily.message([{**base, "steps": [step]}, {**base, "steps": [step]}])
    assert msg.count("지표 판정: s010") == 1 and "넘기지 않고 본 비율 50%(목표 70%)" in msg
    assert "지표 판정 오류: KeyError" in daily.message([{**base, "steps": [{"step": "scorecard", "error": "KeyError: 'x'"}]}])
    assert "지표" not in daily.message([{**base, "steps": []}])
