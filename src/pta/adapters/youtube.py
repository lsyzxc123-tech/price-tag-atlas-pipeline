"""YouTube Data API v3 + Analytics API v2 over the official REST endpoints (AUTONOMY_PLAN P1, P2).

Only documented OAuth and API calls are used. Secrets come from the environment
(`YT_CLIENT_ID`, `YT_CLIENT_SECRET`, `YT_REFRESH_TOKEN`, `YT_CHANNEL_ID`) and are never logged.
Network access goes through `transport`, which tests replace with a fake server.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import secrets as pysecrets
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ..core import config, secrets
from ..core.log import get_logger

log = get_logger("youtube")

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
API = "https://www.googleapis.com/youtube/v3"
UPLOAD_URL = "https://www.googleapis.com/upload/youtube/v3/videos?uploadType=resumable&part=snippet,status"
THUMB_URL = "https://www.googleapis.com/upload/youtube/v3/thumbnails/set"
CAPTION_URL = "https://www.googleapis.com/upload/youtube/v3/captions"
ANALYTICS_URL = "https://youtubeanalytics.googleapis.com/v2/reports"
SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",  # channels.list(mine) and videos.list of own private videos
    "https://www.googleapis.com/auth/yt-analytics.readonly",
    # captions.insert and playlists need channel management (owner approved 2026-12-01). This scope can do anything
    # to the channel, so the refresh token is the most valuable secret here. Beyond captions and playlists the code
    # uses it for three writes only: a description rewrite, a publish time on a private video, and deleting a
    # superseded upload that is still private, ours on record and on our channel (publisher.retire_superseded).
    "https://www.googleapis.com/auth/youtube.force-ssl",
]
ENV_KEYS = ("YT_CLIENT_ID", "YT_CLIENT_SECRET", "YT_REFRESH_TOKEN", "YT_CHANNEL_ID")
MAX_ATTEMPTS = 3
CHUNK = 8 * 1024 * 1024  # multiple of 256 KiB, as the resumable protocol requires
INSERT_QUOTA_UNITS = 1600
THUMB_QUOTA_UNITS = 50
SEARCH_QUOTA_UNITS = 100
LIST_QUOTA_UNITS = 1
CAPTION_QUOTA_UNITS = 400
UPDATE_QUOTA_UNITS = 50  # videos.update
PLAYLIST_QUOTA_UNITS = 50  # playlists.insert and playlistItems.insert each

Transport = Callable[[str, str, dict, bytes | None, float], tuple[int, dict, bytes]]


class YouTubeError(RuntimeError):
    pass


class AuthExpired(YouTubeError):
    """Refresh token expired or revoked (`invalid_grant`). Needs the owner to log in again; never retried."""


class NotConfigured(YouTubeError):
    pass


class UploadUnknown(YouTubeError):
    """The upload session is gone and the result cannot be confirmed. Must be checked by a person before any retry."""


def urllib_transport(method: str, url: str, headers: dict, body: bytes | None, timeout: float) -> tuple[int, dict, bytes]:
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read()
    except urllib.error.HTTPError as e:  # 308 "Resume Incomplete" arrives here too
        return e.code, {k.lower(): v for k, v in e.headers.items()}, e.read()


@dataclass
class Credentials:
    client_id: str
    client_secret: str
    refresh_token: str
    channel_id: str

    @classmethod
    def from_env(cls) -> "Credentials":
        vals = [secrets.get(k) for k in ENV_KEYS]
        missing = [k for k, v in zip(ENV_KEYS, vals) if not v]
        if missing:
            raise NotConfigured("missing " + ", ".join(missing) + "; run `pta auth youtube --client <JSON>` first")
        return cls(*vals)  # type: ignore[arg-type]


def configured() -> bool:
    return all(secrets.get(k) for k in ENV_KEYS)


class YouTube:
    name = "youtube"

    def __init__(self, creds: Credentials, transport: Transport = urllib_transport, *, backoff: float = 2.0,
                 chunk: int = CHUNK, _sleep=time.sleep):
        self.creds, self.transport, self.backoff, self.chunk, self._sleep = creds, transport, backoff, chunk, _sleep
        self._token: str | None = None
        self._token_exp = 0.0

    # ---- auth
    def access_token(self) -> str:
        if self._token and time.time() < self._token_exp - 60:
            return self._token
        tok = exchange(self.transport, {
            "client_id": self.creds.client_id, "client_secret": self.creds.client_secret,
            "refresh_token": self.creds.refresh_token, "grant_type": "refresh_token"})
        self._token, self._token_exp = tok["access_token"], time.time() + float(tok.get("expires_in", 3000))
        return self._token

    def _call(self, method: str, url: str, *, headers: dict | None = None, body: bytes | None = None,
              timeout: float = 60, ok=(200, 201)) -> tuple[int, dict, bytes]:
        """One API call with up to 3 attempts on network errors, 5xx, 429 and YouTube's "409 SERVICE_UNAVAILABLE"
        (a busy backend, seen on playlistItems.insert right after an upload), with exponential backoff."""
        last = "no attempt"
        for attempt in range(1, MAX_ATTEMPTS + 1):
            h = {"Authorization": "Bearer " + self.access_token(), **(headers or {})}
            try:
                st, rh, rb = self.transport(method, url, h, body, timeout)
            except OSError as e:
                last = f"network error: {type(e).__name__}"
            else:
                if st in ok:
                    return st, rh, rb
                last = f"HTTP {st}: {_reason(rb)}"
                if st == 401 and attempt == 1:
                    self._token = None  # stale access token; refresh once
                    continue
                busy = st == 409 and "SERVICE_UNAVAILABLE" in last
                if st < 500 and st != 429 and not busy:
                    break
            if attempt < MAX_ATTEMPTS:
                self._sleep(self.backoff ** attempt)
        raise YouTubeError(f"{method} {url.split('?')[0].replace(API, '')}: {last}")

    # ---- reads
    def my_channel(self) -> dict:
        _, _, b = self._call("GET", f"{API}/channels?part=id,snippet&mine=true")
        items = json.loads(b).get("items", [])
        if not items:
            raise YouTubeError("the logged-in account has no channel")
        return {"id": items[0]["id"], "title": items[0]["snippet"]["title"]}

    def find_video(self, video_id: str) -> dict | None:
        _, _, b = self._call("GET", f"{API}/videos?part=status,snippet&id={urllib.parse.quote(video_id)}")
        items = json.loads(b).get("items", [])
        if not items:
            return None
        v = items[0]
        return {"id": v["id"], "privacy": v["status"].get("privacyStatus"), "publish_at": v["status"].get("publishAt"),
                "upload_status": v["status"].get("uploadStatus"), "channel_id": v["snippet"].get("channelId"),
                "title": v["snippet"].get("title")}

    def audit(self, ids: list[str]) -> dict:
        """Read-only visibility audit (videos.list + channels.list, 2 quota units): the fields that can keep a video out of feeds."""
        q = urllib.parse.urlencode({"part": "status,snippet,contentDetails,statistics", "id": ",".join(ids[:50]), "maxResults": 50})
        _, _, b = self._call("GET", f"{API}/videos?{q}")
        vids = []
        for v in json.loads(b).get("items", []):
            st, sn, cd = v.get("status", {}), v.get("snippet", {}), v.get("contentDetails", {})
            vids.append({"id": v["id"], "privacy": st.get("privacyStatus"), "publish_at": st.get("publishAt"),
                         "upload_status": st.get("uploadStatus"), "rejection": st.get("rejectionReason"),
                         "failure": st.get("failureReason"), "made_for_kids": st.get("madeForKids"),
                         "self_declared_kids": st.get("selfDeclaredMadeForKids"), "license": st.get("license"),
                         "embeddable": st.get("embeddable"), "public_stats": st.get("publicStatsViewable"),
                         "synthetic": st.get("containsSyntheticMedia"), "published_at": sn.get("publishedAt"),
                         "title": sn.get("title", ""), "category": sn.get("categoryId"),
                         "lang": sn.get("defaultAudioLanguage"), "live": sn.get("liveBroadcastContent"),
                         "tags": len(sn.get("tags", []) or []), "desc_len": len(sn.get("description", "")),
                         "desc_links": len(re.findall(r"https?://", sn.get("description", ""))),
                         "desc_hashtags": re.findall(r"#\w+", sn.get("description", ""))[:6],
                         "title_hashtags": re.findall(r"#\w+", sn.get("title", "")),
                         "duration_s": iso_duration(cd.get("duration", "")), "definition": cd.get("definition"),
                         "region_block": cd.get("regionRestriction"), "rating": cd.get("contentRating"),
                         "views": int(v.get("statistics", {}).get("viewCount", 0) or 0)})
        _, _, cb = self._call("GET", f"{API}/channels?part=status,snippet,brandingSettings,statistics&mine=true")
        ch = (json.loads(cb).get("items") or [{}])[0]
        cs, csn = ch.get("status", {}), ch.get("snippet", {})
        channel = {"made_for_kids": cs.get("madeForKids"), "self_declared_kids": cs.get("selfDeclaredMadeForKids"),
                   "privacy": cs.get("privacyStatus"), "long_uploads": cs.get("longUploadsStatus"),
                   "country": csn.get("country"), "default_language": csn.get("defaultLanguage"),
                   "keywords_set": bool(ch.get("brandingSettings", {}).get("channel", {}).get("keywords")),
                   "videos": ch.get("statistics", {}).get("videoCount"), "subs_hidden": ch.get("statistics", {}).get("hiddenSubscriberCount")}
        return {"videos": vids, "channel": channel}

    def delete_video(self, video_id: str) -> None:
        """videos.delete (50 units). Cannot be undone; the publisher decides what may be deleted."""
        if reason := config.destructive_blocked_reason():
            raise RuntimeError(reason)  # the last line before the API: no caller can reach videos.delete without the owner switch
        self._call("DELETE", f"{API}/videos?id={urllib.parse.quote(video_id)}", ok=(200, 204))

    def schedule_public(self, video_id: str, publish_at: str) -> dict:
        """Set a private video to go public at `publish_at` (videos.update on status, 50 units). The other status
        fields are read first and sent back unchanged, because the API clears whatever an update leaves out."""
        _, _, b = self._call("GET", f"{API}/videos?part=status&id={urllib.parse.quote(video_id)}")
        items = json.loads(b).get("items", [])
        if not items:
            raise YouTubeError("video not found")
        st = items[0]["status"]
        keep = {k: st[k] for k in ("selfDeclaredMadeForKids", "embeddable", "license", "publicStatsViewable", "containsSyntheticMedia")
                if k in st}
        body = {"id": video_id, "status": {**keep, "privacyStatus": "private", "publishAt": publish_at}}
        _, _, rb = self._call("PUT", f"{API}/videos?part=status", headers={"Content-Type": "application/json"},
                              body=json.dumps(body).encode())
        got = json.loads(rb or b"{}").get("status", {})  # the update's own answer: a read right after it can lag behind
        return {"privacy": got.get("privacyStatus"), "publish_at": got.get("publishAt")}

    def get_snippet(self, video_id: str) -> dict | None:
        """The video's snippet as YouTube holds it (videos.list, 1 unit), or None when the video is gone."""
        _, _, b = self._call("GET", f"{API}/videos?part=snippet&id={urllib.parse.quote(video_id)}")
        items = json.loads(b).get("items", [])
        return items[0]["snippet"] if items else None

    def update_description(self, video_id: str, snippet: dict, description: str) -> None:
        """videos.update (50 units). `snippet` is the current one: title, category, tags and languages are sent back
        unchanged, because the API clears whatever an update leaves out."""
        keep = {k: snippet[k] for k in ("title", "categoryId", "tags", "defaultLanguage", "defaultAudioLanguage") if k in snippet}
        body = {"id": video_id, "snippet": {**keep, "description": description}}
        self._call("PUT", f"{API}/videos?part=snippet", headers={"Content-Type": "application/json"}, body=json.dumps(body).encode())

    def analytics(self, video_id: str, start: str, end: str) -> dict:
        """Lifetime-to-date totals for one video. Metrics the API does not return are simply absent.
        `engagedViews` is asked for first: since 2025-03-31 a Short's `views` count every start, and engaged views are
        the stricter count (docs/CRAFT_STUDY.md). If the API turns the longer list down, the base list is used."""
        base = "views,estimatedMinutesWatched,averageViewDuration,averageViewPercentage,subscribersGained,likes,comments"
        for metrics in (base + ",engagedViews", base):
            q = urllib.parse.urlencode({"ids": "channel==MINE", "startDate": start, "endDate": end, "metrics": metrics,
                                        "filters": f"video=={video_id}"})
            try:
                _, _, b = self._call("GET", f"{ANALYTICS_URL}?{q}")
                break
            except AuthExpired:
                raise
            except YouTubeError:
                if metrics == base:
                    raise
        d = json.loads(b)
        rows = d.get("rows") or []
        return dict(zip([c["name"] for c in d.get("columnHeaders", [])], rows[0])) if rows else {}

    def traffic_sources(self, video_id: str, start: str, end: str) -> dict:
        """Views of one video by traffic source type (Analytics API traffic-source report, the `yt-analytics.readonly`
        scope we already hold). `SHORTS` is views that began by swiping from the previous Short; it is not a count of
        feed impressions. Returns {TYPE: {"views": n, "engagedViews": n or None}}; `{}` means the API answered with no
        rows (no data yet, or no views), which is not a zero. A failed call raises, so the caller never stores a made-up
        number. `engagedViews` is asked for first and dropped if the API turns the longer list down."""
        for metrics in ("views,engagedViews", "views"):
            q = urllib.parse.urlencode({"ids": "channel==MINE", "startDate": start, "endDate": end, "metrics": metrics,
                                        "dimensions": "insightTrafficSourceType", "filters": f"video=={video_id}"})
            try:
                _, _, b = self._call("GET", f"{ANALYTICS_URL}?{q}")
                break
            except AuthExpired:
                raise
            except YouTubeError as e:
                if metrics == "views" or "HTTP 400" not in str(e):  # only "this metric list is not supported" falls back; quota, 403 and 5xx do not double the calls
                    raise
        d = json.loads(b)
        names = [c["name"] for c in d.get("columnHeaders", [])]
        out: dict = {}
        for row in d.get("rows") or []:
            r = dict(zip(names, row))
            if r.get("insightTrafficSourceType") is not None and r.get("views") is not None:
                eng = r.get("engagedViews")
                v, e2 = float(r["views"]), None if eng is None else float(eng)
                if not math.isfinite(v) or (e2 is not None and not math.isfinite(e2)):
                    raise YouTubeError("traffic sources: non-finite number in the answer")
                out[str(r["insightTrafficSourceType"])] = {"views": v, "engagedViews": e2}
        return out

    def retention(self, video_id: str, start: str, end: str) -> list[tuple[float, float, float | None]]:
        """Audience retention curve of one video: up to 100 points (share of the video elapsed, share of viewers
        watching, standing against videos of similar length 0..1). One video per request, as the API requires."""
        q = urllib.parse.urlencode({"ids": "channel==MINE", "startDate": start, "endDate": end,
                                    "metrics": "audienceWatchRatio,relativeRetentionPerformance",
                                    "dimensions": "elapsedVideoTimeRatio", "filters": f"video=={video_id}",
                                    "sort": "elapsedVideoTimeRatio"})
        _, _, b = self._call("GET", f"{ANALYTICS_URL}?{q}")
        d = json.loads(b)
        names = [c["name"] for c in d.get("columnHeaders", [])]
        out = []
        for row in d.get("rows") or []:
            r = dict(zip(names, row))
            if r.get("elapsedVideoTimeRatio") is not None and r.get("audienceWatchRatio") is not None:
                out.append((float(r["elapsedVideoTimeRatio"]), float(r["audienceWatchRatio"]),
                            None if r.get("relativeRetentionPerformance") is None else float(r["relativeRetentionPerformance"])))
        return out

    def search(self, query: str, published_after: str, max_results: int = 10, *, order: str = "viewCount",
               published_before: str | None = None) -> list[str]:
        """search.list: ids of public videos for a query, most viewed first by default (100 quota units per call)."""
        q = {"part": "id", "type": "video", "q": query, "order": order, "maxResults": max_results,
             "publishedAfter": published_after, "relevanceLanguage": "en", "regionCode": "US", "safeSearch": "moderate"}
        if published_before:
            q["publishedBefore"] = published_before
        _, _, b = self._call("GET", f"{API}/search?{urllib.parse.urlencode(q)}")
        return [i["id"]["videoId"] for i in json.loads(b).get("items", []) if i.get("id", {}).get("videoId")]

    def channel_info(self, ids: list[str] | None = None, handle: str | None = None) -> list[dict]:
        """channels.list for up to 50 ids, or one @handle: public subscriber count (rounded by YouTube), views, video
        count, creation date and the uploads playlist (1 quota unit)."""
        q = {"part": "snippet,statistics,contentDetails", "maxResults": 50}
        if handle:
            q["forHandle"] = handle if handle.startswith("@") else "@" + handle
        elif ids:
            q["id"] = ",".join(ids[:50])
        else:
            return []
        _, _, b = self._call("GET", f"{API}/channels?{urllib.parse.urlencode(q)}")
        out = []
        for c in json.loads(b).get("items", []):
            st, sn = c.get("statistics", {}), c.get("snippet", {})
            out.append({"id": c["id"], "title": sn.get("title", ""), "handle": sn.get("customUrl", ""),
                        "published_at": sn.get("publishedAt", ""), "country": sn.get("country", ""),
                        "subs": None if st.get("hiddenSubscriberCount") else int(st.get("subscriberCount", 0) or 0),
                        "views": int(st.get("viewCount", 0) or 0), "videos": int(st.get("videoCount", 0) or 0),
                        "uploads": c.get("contentDetails", {}).get("relatedPlaylists", {}).get("uploads", "")})
        return out

    def playlist_items(self, playlist_id: str, max_results: int = 50) -> list[dict]:
        """playlistItems.list: the newest videos of a playlist (id and publish time), one page (1 quota unit)."""
        q = urllib.parse.urlencode({"part": "contentDetails", "playlistId": playlist_id, "maxResults": min(max_results, 50)})
        _, _, b = self._call("GET", f"{API}/playlistItems?{q}")
        return [{"id": i["contentDetails"]["videoId"], "published_at": i["contentDetails"].get("videoPublishedAt", "")}
                for i in json.loads(b).get("items", []) if i.get("contentDetails", {}).get("videoId")]

    def video_stats(self, ids: list[str]) -> list[dict]:
        """videos.list for up to 50 ids: public title, channel, views and length (1 quota unit)."""
        if not ids:
            return []
        q = urllib.parse.urlencode({"part": "snippet,statistics,contentDetails", "id": ",".join(ids[:50]), "maxResults": 50})
        _, _, b = self._call("GET", f"{API}/videos?{q}")
        out = []
        for v in json.loads(b).get("items", []):
            out.append({"id": v["id"], "title": v["snippet"].get("title", ""), "channel": v["snippet"].get("channelTitle", ""),
                        "channel_id": v["snippet"].get("channelId", ""), "published_at": v["snippet"].get("publishedAt", ""),
                        "views": int(v.get("statistics", {}).get("viewCount", 0) or 0),
                        "likes": int(v.get("statistics", {}).get("likeCount", 0) or 0),
                        "comments": int(v.get("statistics", {}).get("commentCount", 0) or 0),
                        "duration_s": iso_duration(v.get("contentDetails", {}).get("duration", ""))})
        return out

    # ---- upload
    def set_thumbnail(self, video_id: str, path: Path) -> None:
        """thumbnails.set (50 quota units). The channel must be allowed custom thumbnails (phone verified)."""
        mime = "image/png" if str(path).lower().endswith(".png") else "image/jpeg"
        self._call("POST", f"{THUMB_URL}?videoId={urllib.parse.quote(video_id)}&uploadType=media",
                   headers={"Content-Type": mime}, body=Path(path).read_bytes(), timeout=120)

    def add_caption(self, video_id: str, path: Path, language: str = "en") -> None:
        """captions.insert (400 quota units): the reviewed subtitle file as the video's caption track."""
        boundary = "pta-" + hashlib.sha256(Path(path).read_bytes()).hexdigest()[:24]
        meta = {"snippet": {"videoId": video_id, "language": language, "name": "", "isDraft": False}}
        body = (f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n{json.dumps(meta)}\r\n"
                f"--{boundary}\r\nContent-Type: application/octet-stream\r\n\r\n").encode() \
            + Path(path).read_bytes() + f"\r\n--{boundary}--\r\n".encode()
        self._call("POST", f"{CAPTION_URL}?uploadType=multipart&part=snippet",
                   headers={"Content-Type": f"multipart/related; boundary={boundary}"}, body=body, timeout=120)

    def find_playlist(self, title: str) -> str | None:
        """Id of the channel's own playlist with exactly this title (playlists.list, 1 unit)."""
        _, _, b = self._call("GET", f"{API}/playlists?part=snippet&mine=true&maxResults=50")
        return next((p["id"] for p in json.loads(b).get("items", []) if p["snippet"].get("title") == title), None)

    def create_playlist(self, title: str) -> str:
        """playlists.insert (50 units): a public playlist, which only ever shows the videos that are public."""
        _, _, b = self._call("POST", f"{API}/playlists?part=snippet,status", headers={"Content-Type": "application/json"},
                             body=json.dumps({"snippet": {"title": title}, "status": {"privacyStatus": "public"}}).encode())
        return json.loads(b)["id"]

    def add_to_playlist(self, playlist_id: str, video_id: str) -> None:
        """playlistItems.insert (50 units)."""
        body = {"snippet": {"playlistId": playlist_id, "resourceId": {"kind": "youtube#video", "videoId": video_id}}}
        self._call("POST", f"{API}/playlistItems?part=snippet", headers={"Content-Type": "application/json"},
                   body=json.dumps(body).encode())

    def start_upload(self, path: Path, meta: dict) -> str:
        """Open a resumable session and return its URI (treat as a secret: it authorizes this one upload)."""
        size = path.stat().st_size
        _, rh, _ = self._call("POST", UPLOAD_URL, body=json.dumps(meta).encode(), headers={
            "Content-Type": "application/json; charset=UTF-8", "X-Upload-Content-Type": "video/mp4",
            "X-Upload-Content-Length": str(size)}, ok=(200,))
        if "location" not in rh:
            raise YouTubeError("resumable session was not opened (no Location header)")
        return rh["location"]

    def upload_status(self, session_uri: str, size: int) -> tuple[int, dict | None]:
        """Ask the session how many bytes it has. Returns (offset, video) and video is set when the upload is complete."""
        st, rh, rb = self._raw("PUT", session_uri, {"Content-Length": "0", "Content-Range": f"bytes */{size}"}, None)
        if st in (200, 201):
            return size, json.loads(rb)
        if st == 308:
            return _offset(rh), None
        if st in (404, 410):
            raise UploadUnknown("upload session expired; check YouTube Studio before uploading this video again")
        raise YouTubeError(f"upload status: HTTP {st}: {_reason(rb)}")

    def resume_upload(self, session_uri: str, path: Path, offset: int | None = None) -> dict:
        size = path.stat().st_size
        if offset is None:
            offset, done = self.upload_status(session_uri, size)
            if done:
                return done
        failures = 0
        with open(path, "rb") as f:
            while True:
                f.seek(offset)
                data = f.read(self.chunk)
                hdr = {"Content-Type": "video/mp4", "Content-Length": str(len(data)),
                       "Content-Range": f"bytes {offset}-{offset + len(data) - 1}/{size}"}
                try:
                    st, rh, rb = self._raw("PUT", session_uri, hdr, data)
                except OSError:
                    st, rh, rb = 599, {}, b""
                if st in (200, 201):
                    return json.loads(rb)
                if st == 308:
                    offset, failures = _offset(rh), 0
                    continue
                if st in (404, 410):
                    raise UploadUnknown("upload session expired; check YouTube Studio before uploading this video again")
                if st < 500 and st != 429:
                    raise YouTubeError(f"upload rejected: HTTP {st}: {_reason(rb)}")
                failures += 1
                if failures >= MAX_ATTEMPTS:
                    raise YouTubeError(f"upload interrupted {failures} times at byte {offset}; the session can be resumed")
                self._sleep(self.backoff ** failures)
                # after an interruption the server decides where to continue; it may also already be complete
                offset, done = self.upload_status(session_uri, size)
                if done:
                    return done

    def _raw(self, method: str, url: str, headers: dict, body: bytes | None) -> tuple[int, dict, bytes]:
        return self.transport(method, url, {"Authorization": "Bearer " + self.access_token(), **headers}, body, 300)


class FakeUploader:
    """dev environment: no network, no credentials. Mirrors the YouTube interface."""
    name = "fake"

    def __init__(self, channel_id: str = "UC_dev_fake_channel"):
        self.channel_id, self.videos, self.sessions = channel_id, {}, {}

    def my_channel(self) -> dict:
        return {"id": self.channel_id, "title": "dev fake channel"}

    def start_upload(self, path: Path, meta: dict) -> str:
        uri = f"fake://session/{len(self.sessions) + 1}"
        self.sessions[uri] = meta
        return uri

    def resume_upload(self, session_uri: str, path: Path, offset: int | None = None) -> dict:
        meta = self.sessions[session_uri]
        vid = "fake_" + hashlib.sha256(Path(path).read_bytes()).hexdigest()[:11]
        self.videos[vid] = {"id": vid, "privacy": meta["status"]["privacyStatus"], "publish_at": meta["status"].get("publishAt"),
                            "upload_status": "uploaded", "channel_id": self.channel_id, "title": meta["snippet"]["title"]}
        return {"id": vid}

    def find_video(self, video_id: str) -> dict | None:
        return self.videos.get(video_id)

    def get_snippet(self, video_id: str) -> dict | None:
        v = self.videos.get(video_id)
        return None if v is None else {"title": v["title"], "description": v.get("description", ""), "categoryId": "27",
                                       "channelId": self.channel_id}

    def update_description(self, video_id: str, snippet: dict, description: str) -> None:
        self.videos[video_id]["description"] = description

    def schedule_public(self, video_id: str, publish_at: str) -> dict:
        self.videos[video_id].update(privacy="private", publish_at=publish_at)
        return {"privacy": "private", "publish_at": publish_at}

    def delete_video(self, video_id: str) -> None:
        del self.videos[video_id]

    def analytics(self, video_id: str, start: str, end: str) -> dict:
        return {}

    def retention(self, video_id: str, start: str, end: str) -> list:
        return []

    def traffic_sources(self, video_id: str, start: str, end: str) -> dict:
        return {}

    def set_thumbnail(self, video_id: str, path: Path) -> None:
        self.videos[video_id]["thumbnail"] = Path(path).name

    def add_caption(self, video_id: str, path: Path, language: str = "en") -> None:
        self.videos[video_id]["caption"] = language

    def find_playlist(self, title: str) -> str | None:
        return getattr(self, "playlists", {}).get(title)

    def create_playlist(self, title: str) -> str:
        self.playlists = {**getattr(self, "playlists", {}), title: f"PL_fake_{len(getattr(self, 'playlists', {})) + 1}"}
        return self.playlists[title]

    def add_to_playlist(self, playlist_id: str, video_id: str) -> None:
        self.videos[video_id].setdefault("playlists", []).append(playlist_id)


def iso_duration(s: str) -> int:
    """'PT1H2M3S' -> seconds. Unknown shapes give 0."""
    m = re.fullmatch(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", s or "")
    if not m:
        return 0
    d, h, mi, sec = (int(x or 0) for x in m.groups())
    return ((d * 24 + h) * 60 + mi) * 60 + sec


def _reason(body: bytes) -> str:
    """Short error reason from a Google error body. Never echoes request data."""
    try:
        d = json.loads(body)
        e = d.get("error")
        if isinstance(e, dict):
            errs = e.get("errors") or [{}]
            return str(errs[0].get("reason") or e.get("status") or e.get("message", ""))[:120]
        return str(e)[:120]
    except Exception:  # noqa: BLE001
        return "unreadable error body"


def _offset(headers: dict) -> int:
    rng = headers.get("range")  # "bytes=0-12345"; absent when nothing was stored
    return int(rng.rsplit("-", 1)[1]) + 1 if rng else 0


def exchange(transport: Transport, form: dict) -> dict:
    """POST to the token endpoint. `invalid_grant` becomes AuthExpired."""
    last = "no attempt"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            st, _, b = transport("POST", TOKEN_URL, {"Content-Type": "application/x-www-form-urlencoded"},
                                 urllib.parse.urlencode(form).encode(), 30)
        except OSError as e:
            last = f"network error: {type(e).__name__}"
        else:
            if st == 200:
                return json.loads(b)
            last = f"HTTP {st}: {_reason(b)}"
            if "invalid_grant" in last:
                raise AuthExpired("refresh token expired or revoked; the owner must run `pta auth youtube` again")
            if st < 500:
                break
        if attempt < MAX_ATTEMPTS:
            time.sleep(0 if os.environ.get("PYTEST_CURRENT_TEST") else 2 ** attempt)
    raise YouTubeError(f"token endpoint: {last}")


# ---- one-time owner login (installed-app loopback flow with PKCE)
def read_client_json(path: str | Path) -> tuple[str, str]:
    d = json.loads(Path(path).read_text())
    c = d.get("installed")
    if not c:
        raise YouTubeError('this is not a "Desktop app" OAuth client JSON (no "installed" section)')
    return c["client_id"], c["client_secret"]


def consent_url(client_id: str, redirect_uri: str, state: str, verifier: str) -> str:
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    return AUTH_URL + "?" + urllib.parse.urlencode({
        "client_id": client_id, "redirect_uri": redirect_uri, "response_type": "code", "scope": " ".join(SCOPES),
        "access_type": "offline", "prompt": "consent", "state": state,
        "code_challenge": challenge, "code_challenge_method": "S256"})


def login(client_json: str | Path, *, transport: Transport = urllib_transport, open_browser: Callable[[str], object] | None = None,
          wait_for_code: Callable[[object, str], str] | None = None, save: Callable[[dict], None] = secrets.write_env) -> dict:
    """Run the consent flow on this machine and store the four values in `.env`. Returns only the channel id and title."""
    import http.server
    import webbrowser

    client_id, client_secret = read_client_json(client_json)
    state, verifier = pysecrets.token_urlsafe(24), pysecrets.token_urlsafe(64)
    got: dict = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            got.update({k: v[0] for k, v in q.items()})
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write("Price Tag Atlas: 로그인 완료. 이 창은 닫아도 된다.".encode())

        def log_message(self, *a):  # the request line holds the auth code; keep it out of the terminal
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    redirect = f"http://127.0.0.1:{srv.server_port}"
    url = consent_url(client_id, redirect, state, verifier)
    try:
        if wait_for_code:
            code = wait_for_code(srv, url)
        else:
            print("브라우저가 열리지 않으면 아래 주소를 직접 연다:\n" + url)
            (open_browser or webbrowser.open)(url)
            srv.timeout = 300
            while "code" not in got and "error" not in got:
                srv.handle_request()
            if got.get("error"):
                raise YouTubeError(f"consent was not given: {got['error']}")
            if got.get("state") != state:
                raise YouTubeError("state mismatch; start again")
            code = got["code"]
    finally:
        srv.server_close()
    tok = exchange(transport, {"client_id": client_id, "client_secret": client_secret, "code": code,
                               "code_verifier": verifier, "grant_type": "authorization_code", "redirect_uri": redirect})
    if not tok.get("refresh_token"):
        raise YouTubeError("Google returned no refresh token; remove the app at myaccount.google.com/permissions and log in again")
    yt = YouTube(Credentials(client_id, client_secret, tok["refresh_token"], ""), transport)
    yt._token, yt._token_exp = tok["access_token"], time.time() + float(tok.get("expires_in", 3000))
    ch = yt.my_channel()
    save({"YT_CLIENT_ID": client_id, "YT_CLIENT_SECRET": client_secret, "YT_REFRESH_TOKEN": tok["refresh_token"],
          "YT_CHANNEL_ID": ch["id"]})
    return ch
