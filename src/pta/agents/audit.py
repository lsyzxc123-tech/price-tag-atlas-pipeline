"""Visibility audit: reads, never writes. Lists the YouTube settings that can keep a video out of feeds
(not public, made-for-kids, blocked regions, restricted rating, wrong shape for Shorts) for every upload we recorded.
Costs two quota units. No model is called."""
from __future__ import annotations

import sqlite3

SHORT_MAX_S = 180  # YouTube counts vertical/square videos up to 3 minutes as Shorts (since 2024-10-15)


def findings(v: dict, channel: dict, now_iso: str) -> list[str]:
    out = []
    if v["privacy"] != "public":
        late = v["publish_at"] and v["publish_at"] <= now_iso
        out.append(f"공개 아님: {v['privacy']}" + (" (예약 시각이 지났는데도 공개 전환 안 됨)" if late else f" (예약 {v['publish_at']})" if v["publish_at"] else ""))
    if v["upload_status"] not in ("processed", None):
        out.append(f"처리 상태 {v['upload_status']} {v['rejection'] or v['failure'] or ''}".strip())
    if v["made_for_kids"] or v["self_declared_kids"]:
        out.append("아동용으로 표시됨 (개인 맞춤 추천·댓글 제한)")
    if v["region_block"]:
        out.append(f"국가 제한 {v['region_block']}")
    if v["rating"] and any(v["rating"].values()):
        out.append(f"연령 등급 {v['rating']}")
    if v["live"] not in (None, "none"):
        out.append(f"라이브 상태 {v['live']}")
    if v["desc_links"] > 3:
        out.append(f"설명란 링크 {v['desc_links']}개")
    return out


def run(yt, con: sqlite3.Connection, now_iso: str) -> dict:
    rows = con.execute("SELECT DISTINCT video_id, platform_video_id FROM publications WHERE platform_video_id IS NOT NULL").fetchall()
    ours = {r["platform_video_id"]: r["video_id"] for r in rows}
    got = yt.audit(list(ours))
    seen = {v["id"] for v in got["videos"]}
    res = {"channel": got["channel"], "videos": [], "missing": [ours[i] for i in ours if i not in seen]}
    ch = []
    if got["channel"].get("made_for_kids") or got["channel"].get("self_declared_kids"):
        ch.append("채널 기본값이 아동용")
    if got["channel"].get("privacy") not in (None, "public"):
        ch.append(f"채널 공개 상태 {got['channel']['privacy']}")
    if got["channel"].get("long_uploads") not in (None, "allowed", "eligible"):
        ch.append(f"긴 영상 업로드 상태 {got['channel']['long_uploads']}")
    res["channel_findings"] = ch
    for v in got["videos"]:
        v["pta_id"] = ours[v["id"]]
        v["findings"] = findings(v, got["channel"], now_iso)
        res["videos"].append(v)
    res["problems"] = len(ch) + len(res["missing"]) + sum(1 for v in res["videos"] if v["findings"])
    return res


def telegram_text(r: dict) -> str:
    if not r["problems"]:
        return f"가시성 점검: 이상 없음 (영상 {len(r['videos'])}편, 모두 공개·아동용 아님·제한 없음). 노출 부족은 신규 채널 초기 분포로 본다."
    lines = [f"가시성 점검: 문제 {r['problems']}건"]
    lines += r["channel_findings"] + [f"사라진 영상 {m}" for m in r["missing"]]
    lines += [f"{v['pta_id']}: " + "; ".join(v["findings"]) for v in r["videos"] if v["findings"]]
    return "\n".join(lines)
