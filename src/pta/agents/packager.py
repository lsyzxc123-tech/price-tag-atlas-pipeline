"""Manual upload package (Publisher fallback, SYSTEM_SPEC 6.5). Stage 1 never uploads:
this only prepares files for the owner, and only for a video whose current file passed review.
"""
from __future__ import annotations

import json
import re
import shutil
import sqlite3
from pathlib import Path

from .. import lang
from .. import plan as planmod
from ..core import config
from ..core.hashing import sha256_file, sha256_json
from ..render import frames, thumbnail
from . import producer

AI_DISCLOSURE = lang.EN["package"]["ai_disclosure"]  # English; a description uses the active bundle's notices
NOT_ADVICE = lang.EN["package"]["not_advice"]


MIN_CHAPTERS, MIN_CHAPTER_S = 3, 10  # YouTube turns timestamps into chapters only from 3 entries of 10 s or more, first at 0:00


def chapter_lines(plan: dict, starts: list[float], total: float) -> list[str]:
    """`0:00 Title` lines for the description, from the plan's chapter titles and the rendered timeline.
    Empty when the video would not qualify for chapters (shorts, too few or too short), so nothing half-works."""
    chs = [(0 if i == 0 else int(starts[i]), title) for i, title in frames.chapters(plan)]
    if chs and chs[0][0] != 0:
        chs.insert(0, (0, "Intro"))
    ends = [t for t, _ in chs[1:]] + [total]
    if len(chs) < MIN_CHAPTERS or any(e - t < MIN_CHAPTER_S for (t, _), e in zip(chs, ends)):
        return []
    hours = total >= 3600
    return [(f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if hours else f"{t // 60}:{t % 60:02d}") + " " + title
            for t, title in chs]


LEAD_MAX = 200  # the part of a description a viewer sees before "more": one hook, not the method


def lead(plan: dict) -> str:
    """The opening of the description: the plan's own text when it is short, else its first sentences that fit,
    else the last title (usually the question form). Method detail belongs under Sources, never here."""
    text = " ".join(plan.get("description", "").split())
    if len(text) <= LEAD_MAX:
        return text or plan["titles"][-1]
    kept = ""
    for sentence in re.split(r"(?<=[.?!])\s+", text):
        if len(kept) + len(sentence) + 1 > LEAD_MAX:
            break
        kept = f"{kept} {sentence}".strip()
    return kept or plan["titles"][-1]


STAMP = re.compile(r"^(?:(\d+):)?(\d{1,2}):(\d{2})\s+\S")


def chapter_problems(description: str, total: float | None = None) -> tuple[list[str], int]:
    """Whether a description, as YouTube stores it, meets YouTube's conditions for chapters: timestamps on their own
    lines, the first at 0:00, at least three, ascending, each at least 10 seconds. Returns (problems, chapter count).
    The API has no field for "chapters are shown", so the stored text is checked against the published conditions."""
    at = [int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
          for m in (STAMP.match(line.strip()) for line in description.splitlines()) if m]
    if not at:
        return ["no timestamps in the stored description"], 0
    out = []
    if at[0] != 0:
        out.append("first timestamp is not 0:00")
    if len(at) < MIN_CHAPTERS:
        out.append(f"only {len(at)} timestamps, {MIN_CHAPTERS} needed")
    if any(b <= a for a, b in zip(at, at[1:])):
        out.append("timestamps are not ascending")
    ends = at[1:] + ([total] if total else [])
    if any(e - a < MIN_CHAPTER_S for a, e in zip(at, ends)):
        out.append(f"a chapter is shorter than {MIN_CHAPTER_S} seconds")
    return out, len(at)


def build_description(plan: dict, manifest: dict, metas: dict, chapters: list[str] | None = None,
                      sources: list[str] | None = None) -> str:
    """Only what has to be there (owner, 2026-12-01): hook, chapters when the video has them, one line per source
    (publisher, data name, period, retrieval date), the notices the data providers' API terms require, the AI-voice
    notice, the not-advice line, hashtags. `sources`: source lines to keep as they are (an uploaded video's own, so
    a rewrite never claims a newer data period than the one the video was made from)."""
    from ..adapters.datasets import registry
    lines = [lead(plan), ""]
    if chapters:
        lines += ["Chapters", *chapters, ""]
    lines.append("Sources")
    for d, m in ({} if sources else metas).items():
        lines.append(f"- {m['publisher']}: {m['title'].split(',')[0]}, data through {m['last']}, retrieved {manifest['datasets'][d]['retrieved']}")
    lines += sources or []
    lines += registry.notices(metas)
    lines += ["", lang.get()["package"]["ai_disclosure"], lang.get()["package"]["not_advice"]]
    if plan.get("hashtags"):
        lines += ["", " ".join(plan["hashtags"])]
    return "\n".join(lines).strip() + "\n"


def package(video_id: str, con: sqlite3.Connection) -> Path:
    from ..adapters.datasets import store
    out = producer.latest(video_id)
    rp = out / "review.json"
    if not rp.exists():
        raise RuntimeError("not reviewed; run `pta review` first")
    review = json.loads(rp.read_text())
    if review["verdict"] != "PASS":
        raise RuntimeError(f"review verdict is {review['verdict']}; failed assets are never packaged")
    if sha256_file(out / "video.mp4") != review["video_sha256"]:
        raise RuntimeError("video changed after review; review again")
    manifest = json.loads((out / "render_manifest.json").read_text())
    plan = planmod.load_raw(out / "plan.json")
    if planmod.plan_hash(plan) != review["plan_sha256"]:
        raise RuntimeError("plan changed after review; review again")
    metas = {d: store.load(d)[1] for d in manifest["datasets"]}

    pkg = config.ARTIFACT_DIR / video_id / "package" / f"v{manifest['version']}"
    pkg.mkdir(parents=True, exist_ok=True)
    for f in ("video.mp4", "subs.srt", "review.json", "contact_sheet.png"):
        shutil.copy(out / f, pkg / f)
    thumbs = thumbnail.build(plan, pkg) if plan.get("thumbnail") else {}
    tlp = out / "timeline.json"
    tl = json.loads(tlp.read_text()) if tlp.exists() else None
    desc = build_description(plan, manifest, metas, chapter_lines(plan, tl["starts"], tl["total"]) if tl else None)
    meta = {
        "video_id": video_id, "platform": "youtube", "titles": plan["titles"], "description": desc,
        "hashtags": plan.get("hashtags", []), "privacy": "private", "made_for_kids": False,
        # Owner decision 2026-11-30: only realistic synthetic footage is disclosed in Studio (SYSTEM_SPEC 1.3).
        # The AI-voice notice in the description stays on every video.
        "altered_or_synthetic_content": bool(plan["disclosure"]["realistic_synthetic_footage"]),
        "category": "Education", "language": lang.get()["package"]["language"], "video_sha256": review["video_sha256"],
        "requires_owner_approval": True,
    }
    if thumbs:
        meta["thumbnails"] = thumbs
    studio = (plan.get("packaging") or {}).get("studio_titles") or []
    if len(studio) > 1:
        meta["studio_titles"] = studio  # owner applies them by hand in YouTube Studio (no API for the title test)
    meta["metadata_sha256"] = sha256_json(meta)
    (pkg / "metadata.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    warns = [c for c in review["checks"] if c["result"] in ("WARN", "NA")]
    (pkg / "UPLOAD.md").write_text("\n".join([
        f"# 수동 업로드 패키지: {video_id} v{manifest['version']}", "",
        "**오너 승인 전 공개 금지.** 처음엔 반드시 비공개(Private)로 올린다.", "",
        f"- 파일: video.mp4 (sha256 {review['video_sha256'][:16]}…), 자막 subs.srt",
        f"- 길이 {manifest['duration']:.1f}초 · 제작비 ${manifest['cost_usd']:.2f} · 검수 {review['verdict']} (reviewer v{review['reviewer_version']})", "",
        "## 제목 (A/B)", f"- A: {plan['titles'][0]}", f"- B: {plan['titles'][1]}", "",
        *(["## 썸네일 (A/B)", f"- thumb_a.jpg, thumb_b.jpg · 큰 숫자 {thumbnail.number_text(plan)} (데이터 포인트 {plan['thumbnail']['number']})", ""]
          if thumbs else []),
        *(["## YouTube Studio 제목 A/B (데스크톱 Studio에서 손으로, API 없음)",
           "- 같은 약속·같은 핵심 숫자의 제목만 넣는다. 썸네일은 그대로 둔다(한 번에 한 변수, exp002 보호).",
           *[f"- {i + 1}안: {t}" for i, t in enumerate(studio)], ""] if len(studio) > 1 else []),
        "## 설명란 (그대로 붙여넣기)", "```", desc.rstrip(), "```", "",
        "## YouTube Studio 체크리스트",
        "- [ ] 공개 상태: 비공개(Private)로 업로드 → 오너 확인 후 공개",
        "- [ ] 시청자층: 아동용 아님",
        f"- [ ] AI 사용 공개(Altered or synthetic content): **{'예' if meta['altered_or_synthetic_content'] else '아니요'}** "
        "(오너 결정 2026-11-30: 사실적 합성 장면이 있는 영상만 '예'. 근거 support.google.com/youtube/answer/14328491. "
        "설명란의 AI 음성 고지는 그대로 둔다)",
        "- [ ] 유료 프로모션: 아니요",
        "- [ ] 카테고리: 교육 · 언어: 영어 · 자막 파일 subs.srt 업로드", "",
        "## 검수에서 사람이 볼 것", *[f"- {c['name']}: {c['evidence']}" for c in warns], ""]))
    from . import reviewer
    sig = reviewer.signature(plan)
    tl = json.loads((out / "timeline.json").read_text()) if (out / "timeline.json").exists() else None
    timing = json.dumps({"total": tl["total"], "starts": tl["starts"], "types": [l["scene"]["type"] for l in plan["script"]],
                         "caps": [l["cap"][:70] for l in plan["script"]]}) if tl else None
    con.execute("INSERT OR REPLACE INTO scripts(video_id, format, hook, text, occupation, region, plan_sha256, title, datasets, "
                "key_expr, conclusion, insight, scenes, music, timing) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (video_id, plan["format"], plan["script"][0]["cap"], planmod.script_text(plan), plan.get("occupation"),
                 plan.get("region"), manifest["plan_sha256"], sig["title"], sig["datasets"], sig["key_expr"], sig["conclusion"],
                 sig["insight"], sig["scenes"], sig["music"], timing))
    con.commit()
    return pkg
