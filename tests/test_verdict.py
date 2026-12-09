"""First-metrics verdict: causes per video, the sample gates (판단 보류), and the four decisions."""
import datetime as dt

from pta.agents import verdict
from test_scorecard import add, NOW

CFG = verdict.load_config()


def made(con, vid, when):
    con.execute("INSERT INTO artifacts(video_id, stage, version, name, sha256, path, created_at) VALUES(?,?,?,?,?,?,?)",
                (vid, "produce", 1, "video.mp4", "x", "p", when))
    con.commit()


def test_small_sample_holds_every_decision(con):
    add(con, "s010")
    add(con, "s011", views=40, engaged=30)  # under the view floor
    full, tg = verdict.build(con, NOW)
    assert "판단 보류" in full and "하지 않음" not in tg and "시험 권장" not in tg
    assert full.count("판단 보류") >= 4 and "수익 추정은 성과로 쓰지 않았다" in full


def test_script_cause_recommends_model_trial_but_needs_the_owner(con):
    for i in range(4):
        add(con, f"s02{i}", engaged=450, subs=4)       # 45% stayed: the opening did not hold
    full, _ = verdict.build(con, NOW)
    assert "원인 [추정] **대본**" in full
    assert "시험 권장(오너 승인 필요)" in full
    assert "쇼츠 하루 2개 시험: **하지 않음**" in full  # low retention: never add uploads for it


def test_good_retention_allows_a_second_short_and_no_model_spend(con):
    for i in range(4):
        add(con, f"s03{i}")
    full, _ = verdict.build(con, NOW)
    assert "쇼츠 하루 2개 시험: **시험 가능**" in full
    assert "대본 상위 모델 업그레이드(월 +$10~20): **하지 않음**" in full


def test_good_retention_but_few_views_is_a_topic_cause(con):
    for i in range(3):
        add(con, f"s04{i}", views=2000, engaged=1700)
    add(con, "s049", views=400, engaged=300 + 120 * 0)  # watched ok, a fifth of the views
    con.execute("UPDATE metrics SET value=360 WHERE video_id='s049' AND name='engagedViews'")
    con.commit()
    full, _ = verdict.build(con, NOW)
    assert "s049" in full and "**주제**" in full


def test_design_split_needs_the_floor_on_both_sides(con):
    for i in range(3):
        add(con, f"s05{i}")
        made(con, f"s05{i}", "2026-12-01 10:00:00")
    for i in range(2):
        add(con, f"s06{i}")
        made(con, f"s06{i}", "2026-12-05 10:00:00")
    full, _ = verdict.build(con, NOW)
    assert "디자인 v9 전/후: 판단 보류(양쪽 각 3편 필요: 전 3편, 후 2편)" in full
    add(con, "s063")
    made(con, "s063", "2026-12-05 10:00:00")
    full, _ = verdict.build(con, NOW)
    assert "디자인 v9 전/후: 전 " in full and "디자인 v9 전/후: 판단 보류" not in full


def test_unmeasured_video_is_na_not_a_guess(con):
    add(con, "s070", days_old=1)
    con.execute("DELETE FROM metrics WHERE video_id='s070'")
    con.commit()
    full, _ = verdict.build(con, NOW)
    assert "s070: 지표 없음 N/A" in full


def test_cut_drops_counted_only_with_enough_videos(con):
    from test_learner import curve
    for i in range(3):
        add(con, f"s08{i}", pts=curve(drop_at=0.1, drop=0.2))
    full, _ = verdict.build(con, NOW)
    assert "장면 전환 효과 추가" in full
    assert "큰 이탈" in full


def _slot(con, vid, slot, occ=None, region=None):
    con.execute("UPDATE publications SET topic_slot=? WHERE video_id=?", (slot, vid))
    con.execute("UPDATE scripts SET occupation=?, region=? WHERE video_id=?", (occ, region, vid))
    con.commit()


def test_exp008_audience_axis_column_is_exploratory_and_holds_on_small_samples(con):
    add(con, "l010", fmt="long", engaged=None); _slot(con, "l010", "T")
    add(con, "l011", fmt="long", engaged=None); _slot(con, "l011", "B", "nurse", "Miami")
    full, _ = verdict.build(con, NOW)
    assert "l010: 슬롯 T · 청중축 0" in full and "l011: 슬롯 B · 청중축 2" in full
    assert "탐색적 분석" in full and "청중축별 비교: 판단 보류" in full
    assert "성과 우위" in full  # the caveat is printed


def test_exp008_axis_medians_only_with_enough_each_side_and_no_assignment_change(con):
    for i in range(3):
        add(con, f"l02{i}", fmt="long", engaged=None); _slot(con, f"l02{i}", "T")
        add(con, f"l03{i}", fmt="long", engaged=None); _slot(con, f"l03{i}", "B", "nurse", "Miami")
    full, _ = verdict.build(con, NOW)
    assert "청중축별 중앙값 [추정]: 0축" in full and "2축" in full and "원인으로 읽지 않는다" in full


def test_no_exp008_rows_no_section(con):
    add(con, "s070")
    full, _ = verdict.build(con, NOW)
    assert "청중축" not in full
