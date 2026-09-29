"""Minimal YouTube Data API v3 client (standard library only).

Only public metadata is read: search results, video details (duration, statistics, title,
description, tags) and the public thumbnail images. Videos themselves are never downloaded.

Quota: a search costs 100 units, a batch of 50 video details 1 unit (daily default 10,000).
Usage is tracked locally so the UI can show how much of today's quota is left.
"""
from __future__ import annotations

import json
import ssl
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

from ..utils import CACHE_DIR, log

BASE = "https://www.googleapis.com/youtube/v3/"
DAILY_QUOTA = 10_000
COST = {"search": 100, "videos": 1, "channels": 1}
UA = "JJ-AI-Video-Studio/2.0 (+local)"


class YouTubeError(RuntimeError):
    def __init__(self, message: str, reason: str = ""):
        super().__init__(message)
        self.reason = reason


def _ssl_contexts():
    yield ssl.create_default_context()
    try:                               # python.org macOS builds may lack system CA certificates
        import certifi

        yield ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return


def http_get(url: str, timeout: float = 20.0) -> bytes:
    last = None
    for ctx in _ssl_contexts():
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "identity"})
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                return resp.read()
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, ssl.SSLError):
                last = exc
                continue
            raise
    raise last or urllib.error.URLError("SSL")


def _quota_day() -> str:
    # quota resets at midnight Pacific time
    return (datetime.now(timezone.utc) - timedelta(hours=8)).strftime("%Y-%m-%d")


def quota_used() -> int:
    try:
        data = json.loads((CACHE_DIR / "youtube" / "quota.json").read_text(encoding="utf-8"))
        return int(data.get(_quota_day(), 0))
    except Exception:
        return 0


def _add_quota(units: int) -> None:
    path = CACHE_DIR / "youtube" / "quota.json"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        day = _quota_day()
        path.write_text(json.dumps({day: quota_used() + units}), encoding="utf-8")
    except OSError:
        pass


def _explain(status: int, body: bytes) -> YouTubeError:
    reason, message = "", ""
    try:
        err = json.loads(body.decode("utf-8", "replace")).get("error", {})
        message = err.get("message", "")
        errs = err.get("errors") or [{}]
        reason = errs[0].get("reason", "") or (err.get("details") or [{}])[0].get("reason", "")
    except Exception:
        pass
    low = (reason + " " + message).lower()
    if "keyinvalid" in low or "api key not valid" in low or "api_key_invalid" in low:
        return YouTubeError("유튜브 API 키가 올바르지 않습니다. 키를 다시 확인해 주세요.", "keyInvalid")
    if "quota" in low:
        return YouTubeError("오늘 유튜브 API 사용량을 모두 썼습니다. 한국 시간 오후 4~5시에 초기화됩니다 "
                            "(그동안은 저장된 학습 결과로 편집합니다).", "quotaExceeded")
    if "accessnotconfigured" in low or "service_disabled" in low or "has not been used" in low:
        return YouTubeError("Google Cloud 콘솔에서 'YouTube Data API v3'를 사용 설정해 주세요.", "accessNotConfigured")
    if "referer" in low or "ip address" in low or "blocked" in low:
        return YouTubeError("API 키의 사용 제한(IP/웹사이트) 설정 때문에 요청이 막혔습니다. Google Cloud 콘솔에서 "
                            "키 제한을 확인해 주세요.", "blocked")
    return YouTubeError(f"유튜브 API 오류 ({status}): {message or reason or 'unknown'}", reason or str(status))


class YouTubeAPI:
    def __init__(self, key: str, timeout: float = 20.0):
        if not key:
            raise YouTubeError("유튜브 API 키가 설정되지 않았습니다. [설정]에서 키를 입력해 주세요.", "noKey")
        self.key = key
        self.timeout = timeout

    def _get(self, endpoint: str, params: dict) -> dict:
        q = {k: v for k, v in params.items() if v not in (None, "")}
        q["key"] = self.key
        url = BASE + endpoint + "?" + urllib.parse.urlencode(q)
        try:
            data = http_get(url, self.timeout)
        except urllib.error.HTTPError as exc:
            raise _explain(exc.code, exc.read()) from None
        except urllib.error.URLError as exc:
            raise YouTubeError(f"유튜브에 연결할 수 없습니다. 인터넷 연결을 확인해 주세요. ({exc.reason})", "network") from None
        except TimeoutError:
            raise YouTubeError("유튜브 응답이 너무 늦습니다. 잠시 후 다시 시도해 주세요.", "timeout") from None
        _add_quota(COST.get(endpoint, 1))
        return json.loads(data.decode("utf-8"))

    def search(self, q: str, max_results: int = 50, order: str = "viewCount", region: str = "KR", lang: str = "ko",
               duration: str = "medium", published_after: datetime | None = None, page_token: str = "") -> dict:
        params = {"part": "snippet", "type": "video", "q": q, "order": order, "maxResults": min(50, max_results),
                  "regionCode": region, "relevanceLanguage": lang, "videoDuration": duration, "safeSearch": "moderate",
                  "pageToken": page_token}
        if published_after:
            params["publishedAfter"] = published_after.strftime("%Y-%m-%dT%H:%M:%SZ")
        return self._get("search", params)

    def videos(self, ids: list[str]) -> list[dict]:
        out = []
        for k in range(0, len(ids), 50):
            chunk = ids[k:k + 50]
            data = self._get("videos", {"part": "snippet,contentDetails,statistics", "id": ",".join(chunk),
                                        "maxResults": 50})
            out += data.get("items", [])
        return out

    def most_popular(self, category_id: str = "22", region: str = "KR", max_results: int = 50) -> list[dict]:
        data = self._get("videos", {"part": "snippet,contentDetails,statistics", "chart": "mostPopular",
                                    "regionCode": region, "videoCategoryId": category_id,
                                    "maxResults": min(50, max_results)})
        return data.get("items", [])

    def check(self) -> tuple[bool, str]:
        """Cheap key check (1 unit)."""
        try:
            self._get("videos", {"part": "id", "chart": "mostPopular", "regionCode": "KR", "maxResults": 1})
            return True, "연결되었습니다."
        except YouTubeError as exc:
            return False, str(exc)


def fetch_thumbnail(video_id: str, quality: str = "mqdefault", timeout: float = 10.0) -> bytes | None:
    """Public thumbnail image (no API quota)."""
    try:
        return http_get(f"https://i.ytimg.com/vi/{urllib.parse.quote(video_id)}/{quality}.jpg", timeout)
    except Exception as exc:  # thumbnails are optional
        log.debug("thumbnail %s: %s", video_id, exc)
        return None
