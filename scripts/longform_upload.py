"""Hand-run upload of one finished long video: private upload, thumbnail, scheduled public time. No database rows.

A person starts it once per video (workflow longform-upload). It is separate from the daily run: it never touches the
state database, the publishing policy or the Shorts schedule, and it writes nothing into the pipeline's counts.

Safety, all checked before the first upload call:
  * the owner-approved video hash (LF_EXPECT_SHA) must equal the manifest's hash and the hash of the reassembled file;
  * the owner-approved public time (LF_EXPECT_PUBLISH_AT) must equal the manifest's, and lie 1 hour to 14 days ahead;
  * the logged-in channel must be the configured one (YT_CHANNEL_ID);
  * a title already present among the latest 50 uploads of the channel (private and scheduled included) stops the run,
    so one video cannot go up twice;
  * without LF_EXECUTE=yes it is a dry run: files and the manifest are checked and the channel is only read.
The video always goes up private with publishAt set; it is never made public here. Monetisation and ads are not touched.
Output goes to a result file in the private inbox directory, not to the (public) run log.

Manifest (JSON, in LF_DIR/manifest.json; every file name is relative to LF_DIR):
  id, title, description_file, description_sha256, thumbnail, thumbnail_sha256, video_parts [{file, sha256}], video_sha256,
  publish_at (UTC, "YYYY-MM-DDTHH:MM:SSZ"), altered_or_synthetic (bool), made_for_kids (must be false), category_id, language, tags
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pta.adapters import youtube  # noqa: E402

TITLE_MAX = 100
DESC_MAX_BYTES = 5000
MIN_AHEAD = dt.timedelta(hours=1)
MAX_AHEAD = dt.timedelta(days=14)
ISO = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")
ID = re.compile(r"[A-Za-z0-9_-]{1,40}")
SHA = re.compile(r"[0-9a-f]{64}")


class Refused(Exception):
    """A check failed before any upload call. Nothing was sent."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _file(base: Path, name: str) -> Path:
    p = (base / name).resolve()
    if base.resolve() not in p.parents:
        raise Refused(f"file outside the inbox directory: {name!r}")
    if not p.is_file():
        raise Refused(f"missing file: {name}")
    return p


def load_manifest(base: Path) -> dict:
    try:
        m = json.loads((base / "manifest.json").read_text())
    except (OSError, ValueError) as e:
        raise Refused(f"manifest unreadable: {type(e).__name__}")
    need = ("id", "title", "description_file", "description_sha256", "thumbnail", "thumbnail_sha256", "video_parts",
            "video_sha256", "publish_at", "altered_or_synthetic", "made_for_kids", "category_id", "language")
    miss = [k for k in need if k not in m]
    if miss:
        raise Refused("manifest lacks: " + ", ".join(miss))
    return m


def check(m: dict, base: Path, expect_sha: str, expect_at: str, now: dt.datetime) -> tuple[Path, str]:
    """All offline checks. Returns (description path, description text). Raises Refused."""
    if not ID.fullmatch(str(m["id"])):
        raise Refused("id is not a plain id")
    if not SHA.fullmatch(expect_sha or ""):
        raise Refused("LF_EXPECT_SHA is not a sha256")
    if m["video_sha256"] != expect_sha:
        raise Refused("the manifest's video hash is not the approved one")
    if not ISO.fullmatch(expect_at or "") or m["publish_at"] != expect_at:
        raise Refused("the manifest's public time is not the approved one")
    at = dt.datetime.strptime(expect_at, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
    if not (now + MIN_AHEAD <= at <= now + MAX_AHEAD):
        raise Refused("the public time must be between 1 hour and 14 days ahead")
    if m["made_for_kids"] is not False:
        raise Refused("made_for_kids must be false")
    if not isinstance(m["title"], str) or not m["title"].strip() or len(m["title"]) > TITLE_MAX or re.search(r"[<>]", m["title"]):
        raise Refused("title is empty, over 100 characters, or holds < >")
    desc_path = _file(base, m["description_file"])
    if sha256_file(desc_path) != m["description_sha256"]:
        raise Refused("description file changed after approval")
    desc = desc_path.read_text()
    if len(desc.encode()) > DESC_MAX_BYTES or re.search(r"[<>]", desc):
        raise Refused("description is over 5000 bytes or holds < >")
    thumb = _file(base, m["thumbnail"])
    if sha256_file(thumb) != m["thumbnail_sha256"]:
        raise Refused("thumbnail changed after approval")
    if thumb.stat().st_size > 2 * 1024 * 1024:
        raise Refused("thumbnail is over 2 MB")
    if not m["video_parts"]:
        raise Refused("no video parts")
    for part in m["video_parts"]:
        p = _file(base, part["file"])
        if sha256_file(p) != part["sha256"]:
            raise Refused(f"video part changed: {part['file']}")
    return desc_path, desc


def assemble(m: dict, base: Path, into: Path) -> Path:
    """Join the parts in the listed order and check the whole file against the approved hash."""
    out = into / "video.mp4"
    h = hashlib.sha256()
    with open(out, "wb") as w:
        for part in m["video_parts"]:
            with open(_file(base, part["file"]), "rb") as r:
                for block in iter(lambda: r.read(1 << 20), b""):
                    h.update(block)
                    w.write(block)
    if h.hexdigest() != m["video_sha256"]:
        raise Refused("the joined video does not match the approved hash")
    return out


def recent_titles(yt, channel_id: str) -> list[str]:
    """Titles of the latest 50 uploads of the channel, own private and scheduled ones included (1 quota unit)."""
    if not channel_id.startswith("UC"):
        raise Refused("channel id is not a UC id")
    uploads = "UU" + channel_id[2:]
    _, _, b = yt._call("GET", f"{youtube.API}/playlistItems?part=snippet&maxResults=50&playlistId={uploads}")
    return [i["snippet"]["title"] for i in json.loads(b).get("items", [])]


def request_body(m: dict, desc: str) -> dict:
    return {"snippet": {"title": m["title"], "description": desc, "tags": list(m.get("tags", []))[:15],
                        "categoryId": str(m["category_id"]), "defaultLanguage": m["language"], "defaultAudioLanguage": m["language"]},
            "status": {"privacyStatus": "private", "publishAt": m["publish_at"], "selfDeclaredMadeForKids": False,
                       "containsSyntheticMedia": bool(m["altered_or_synthetic"]), "embeddable": True}}


def run(base: Path, expect_sha: str, expect_at: str, execute: bool, *, yt, channel_id: str, now: dt.datetime | None = None,
        workdir: Path | None = None) -> dict:
    now = now or dt.datetime.now(dt.timezone.utc)
    m = load_manifest(base)
    _, desc = check(m, base, expect_sha, expect_at, now)
    me = yt.my_channel()
    if me["id"] != channel_id:
        raise Refused("the logged-in channel is not the configured one")
    if m["title"] in recent_titles(yt, channel_id):
        raise Refused("a video with this title is already among the latest uploads; check Studio before uploading again")
    result = {"id": m["id"], "mode": "execute" if execute else "dry-run", "checks": "ok"}
    with tempfile.TemporaryDirectory(dir=workdir) as tmp:
        video = assemble(m, base, Path(tmp))
        result["assembled"] = "ok"
        if not execute:
            return result
        session = yt.start_upload(video, request_body(m, desc))
        try:
            done = yt.resume_upload(session, video)
        except youtube.UploadUnknown:
            result.update(state="UNKNOWN", note="upload session lost; check Studio before any retry")
            return result
        vid = done["id"]
        result.update(video_id=vid, state="UPLOADED")
        try:
            yt.set_thumbnail(vid, _file(base, m["thumbnail"]))
            result["thumbnail"] = "OK"
        except youtube.YouTubeError as e:
            result["thumbnail"] = "FAILED: " + str(e)[:150]
        got = yt.find_video(vid) or {}
        result.update(privacy=got.get("privacy"), publish_at=got.get("publish_at"), upload_status=got.get("upload_status"))
        ok = got.get("privacy") == "private" and got.get("publish_at") and got["publish_at"].startswith(expect_at[:16])
        result["state"] = "SCHEDULED" if ok else "CHECK_STUDIO"
        return result


def main() -> int:
    env = os.environ
    base = Path(env.get("LF_DIR", ""))
    if not env.get("LF_DIR") or not base.is_dir():
        print("LF_DIR is not a directory")
        return 2
    execute = env.get("LF_EXECUTE", "").strip() == "yes"
    try:
        yt = youtube.YouTube(youtube.Credentials.from_env())
        res = run(base, env.get("LF_EXPECT_SHA", "").strip(), env.get("LF_EXPECT_PUBLISH_AT", "").strip(), execute,
                  yt=yt, channel_id=youtube.Credentials.from_env().channel_id)
    except Refused as e:
        out = {"state": "REFUSED", "reason": str(e)}
        code = 3
    except youtube.AuthExpired:
        out, code = {"state": "AUTH_EXPIRED"}, 4
    except youtube.YouTubeError as e:
        out, code = {"state": "ERROR", "reason": str(e)[:200]}, 5
    else:
        out = res
        code = 0 if res.get("state") in (None, "SCHEDULED") else 6
    (base / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    # the run page is public: the outcome class only, details stay in result.json inside the private inbox
    print(f"longform upload: {out.get('state', 'CHECKED')} (exit {code})")
    return code


if __name__ == "__main__":
    sys.exit(main())
