"""What the most-viewed YouTube videos on a topic have in common -> editing hints.

From the official API (no video downloads) we can measure, per video:

* length                      -> how long a video on this topic "wants" to be
* chapters in the description -> how often top creators cut to a new part, how long the
                                 intro/cold open is, how parts are named (DAY 1 / 1일차 / 아침 / 1. 카페)
* music credit time ranges    -> how often the background music changes ("(01:28~02:06) 곡명")
* title / tags                -> title patterns ([vlog] prefix, "|" and "・" keyword lists, emoji, numbers)
                                 and the tags that come with them
* thumbnails (public images)  -> brightness, saturation, warmth, faces, where the text sits

Videos are weighted by views (log scale) and recency. The resulting profile tunes the director
(chapter length, music change interval, cold open), the colour grade (mildly), the thumbnail layout
and the YouTube title / description / tags that come with the finished video.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np

from ..utils import CACHE_DIR, log
from .api import YouTubeAPI, YouTubeError, fetch_thumbnail, quota_used

CACHE_DAYS = 3
_TS = r"(?:(\d{1,2}):)?(\d{1,2}):(\d{2})"
INTRO_WORDS = re.compile(r"intro|인트로|오프닝|opening|prologue|프롤로그|예고|preview|하이라이트|highlight|티저", re.I)
DAY_WORDS = re.compile(r"\bday\s*\d|\d+\s*일\s*차|\d+\s*일째|첫\s*날|둘째\s*날|셋째\s*날|마지막\s*날", re.I)
DAY_KO = re.compile(r"\d+\s*일\s*차|\d+\s*일째|첫\s*날|둘째\s*날|셋째\s*날", re.I)
TIME_WORDS = re.compile(r"아침|점심|저녁|새벽|오전|오후|밤|morning|lunch|afternoon|evening|night|\b\d{1,2}\s*(?:am|pm)\b|\d+시",
                        re.I)
NUMBERED = re.compile(r"^\s*(?:\d+\s*[.)]|#\d+|part\s*\d|ep\.?\s*\d|\d+\s*편)", re.I)
MUSIC_CTX = re.compile(r"bgm|music|음악|노래|배경음|song|track|provided by|artist|곡", re.I)
STOP = set("""브이로그 vlog 의 그리고 에서 으로 하는 있는 없는 이 가 을 를 은 는 에 와 과 도 로 the a an and of to in
for with my our 너무 진짜 정말 오늘 feat ft 나의 우리 1 2 3 4 5""".split())
EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿]")


def parse_duration(iso: str) -> float:
    m = re.fullmatch(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", iso or "")
    if not m:
        return 0.0
    d, h, mi, s = (int(x) if x else 0 for x in m.groups())
    return float(d * 86400 + h * 3600 + mi * 60 + s)


def _secs(h, m, s) -> int:
    return (int(h) if h else 0) * 3600 + int(m) * 60 + int(s)


def parse_chapters(desc: str) -> list[tuple[int, str]]:
    """YouTube chapters: lines that start with a timestamp, the first at 0:00."""
    out = []
    for line in (desc or "").splitlines():
        m = re.match(r"^\s*[\[(]?\s*" + _TS + r"\s*[\])]?\s*(?:[-–—:|~]\s*)?(.{1,80})$", line)
        if not m:
            continue
        t = _secs(*m.groups()[:3])
        title = m.group(4).strip()
        if re.match(r"^[~\-–]\s*" + _TS, title) or not re.search(r"[가-힣A-Za-z]", title):
            continue          # "(01:28~02:06)" style ranges are music credits, not chapters
        out.append((t, title))
    # creators sometimes add an out-of-order line ("12:44 Outro" after "15:51"); keep the increasing run
    clean = []
    for t, title in out:
        if not clean or t > clean[-1][0]:
            clean.append((t, title))
    if len(clean) < 3 or clean[0][0] > 5:
        return []
    return clean


def parse_music_ranges(desc: str) -> list[tuple[int, int]]:
    """Music credits with time ranges, e.g. "(01:28~02:06) Oneul - ..." or "00:00 - 02:10 BGM"."""
    ranges = []
    lines = (desc or "").splitlines()
    music_block = any(MUSIC_CTX.search(ln) for ln in lines)
    for ln in lines:
        for m in re.finditer(r"[\[(]?\s*" + _TS + r"\s*[~\-–—]\s*" + _TS + r"\s*[\])]?", ln):
            g = m.groups()
            a, b = _secs(*g[:3]), _secs(*g[3:])
            if b > a and (music_block or MUSIC_CTX.search(ln)):
                ranges.append((a, b))
    ranges = sorted(set(ranges))
    return ranges if len(ranges) >= 2 else []


def naming_kind(titles: list[str]) -> str:
    if not titles:
        return "other"
    n = len(titles)
    day = sum(1 for t in titles if DAY_WORDS.search(t))
    tim = sum(1 for t in titles if TIME_WORDS.search(t))
    num = sum(1 for t in titles if NUMBERED.search(t))
    best = max((day, "day"), (tim, "time"), (num, "numbered"))
    if best[0] >= max(2, n * 0.35):
        if best[1] == "day" and sum(1 for t in titles if DAY_KO.search(t)) > day / 2:
            return "day_ko"
        return best[1]
    return "place"


def _weighted_median(values, weights):
    if not values:
        return None
    order = np.argsort(values)
    v = np.asarray(values, float)[order]
    w = np.asarray(weights, float)[order]
    c = np.cumsum(w)
    return float(v[int(np.searchsorted(c, c[-1] / 2))])


def thumb_stats(data: bytes) -> dict | None:
    import cv2

    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    # mqdefault is 16:9 already; hqdefault has black bars top/bottom
    rows = rgb.mean(axis=(1, 2))
    keep = rows > 8
    if keep.sum() > h * 0.5:
        rgb = rgb[keep]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    f = rgb.astype(np.float32) / 255
    stats = {
        "brightness": float(gray.mean() / 255),
        "saturation": float(hsv[..., 1].mean() / 255),
        "warmth": float((f[..., 0] - f[..., 2]).mean()),
        "contrast": float(gray.std() / 255),
    }
    try:
        from ..analysis import FaceDetector

        faces = FaceDetector.detect(rgb, 0.7)
        stats["faces"] = len(faces)
        stats["face_area"] = float(max((a[2] * a[3] for a in faces), default=0.0))
    except Exception:
        stats["faces"], stats["face_area"] = 0, 0.0
    # where does big text probably sit? dense, high-contrast edges in horizontal bands
    edges = cv2.Canny(gray, 120, 240)
    hh = edges.shape[0]
    bands = {"top": edges[: hh // 3], "middle": edges[hh // 3: 2 * hh // 3], "bottom": edges[2 * hh // 3:]}
    dens = {k: float(v.mean() / 255) for k, v in bands.items()}
    stats["text_band"] = max(dens, key=dens.get)
    stats["edge_density"] = float(edges.mean() / 255)
    return stats


@dataclass
class TrendProfile:
    topic: str = ""
    query: str = ""
    fetched_at: float = 0.0
    n_videos: int = 0
    examples: list = field(default_factory=list)         # [{id,title,channel,views,duration,url,thumb,published}]
    duration: dict = field(default_factory=dict)         # median / p25 / p75 seconds
    chapters: dict = field(default_factory=dict)         # share, median_count, median_len, intro_len, naming
    music: dict = field(default_factory=dict)            # share, median_segment, median_tracks
    titles: dict = field(default_factory=dict)           # pattern rates, avg_len, keywords, samples
    tags: list = field(default_factory=list)
    thumbs: dict = field(default_factory=dict)           # mean brightness, saturation, warmth, faces, text_band
    source: str = "youtube"

    # ------------------------------------------------------------------ outputs
    def hints(self):
        from ..director import Hints

        ch = self.chapters or {}
        mu = self.music or {}
        hook = None
        if ch.get("share", 0) >= 0.15 and ch.get("intro_share") is not None:
            hook = ch["intro_share"] >= 0.3
        return Hints(
            chapter_seconds=float(np.clip(ch["median_len"], 30, 150)) if ch.get("median_len") else None,
            song_seconds=float(np.clip(mu["median_segment"], 50, 180)) if mu.get("median_segment") else None,
            chapter_naming=ch.get("naming") or None,
            hook=hook,
            max_duration=float(self.duration["median"]) if self.duration.get("median") else None,
            emoji_rate=self.titles.get("emoji_share"),
        )

    def grade_bias(self) -> dict:
        """A gentle nudge of the colour grade toward what top thumbnails on this topic look like."""
        t = self.thumbs or {}
        if not t.get("count"):
            return {}
        return {
            "exposure": float(np.clip((t["brightness"] - 0.47) * 0.35, -0.04, 0.05)),
            "saturation": float(np.clip((t["saturation"] - 0.40) * 0.45, -0.08, 0.1)),
            "warmth": float(np.clip(t["warmth"] * 0.25, -0.02, 0.03)),
        }

    def summary(self) -> list[str]:
        out = []
        if self.n_videos:
            out.append(f"인기 영상 {self.n_videos}개 분석 ('{self.query}')")
        d = self.duration or {}
        if d.get("median"):
            out.append(f"평균 길이 약 {int(d['median'] // 60)}분 {int(d['median'] % 60)}초 "
                       f"(대부분 {int(d.get('p25', 0) // 60)}~{int(d.get('p75', 0) // 60)}분)")
        ch = self.chapters or {}
        if ch.get("share"):
            s = f"챕터 사용 {int(ch['share'] * 100)}%"
            if ch.get("median_len"):
                s += f", 챕터당 약 {int(ch['median_len'])}초"
            if ch.get("intro_len"):
                s += f", 인트로 약 {int(ch['intro_len'])}초"
            naming = {"day": "DAY 1·2", "day_ko": "1일차·2일차", "time": "아침·점심·저녁", "numbered": "1. 2. 번호",
                      "place": "장소 이름"}.get(ch.get("naming", ""), "")
            if naming:
                s += f", 이름은 주로 '{naming}'"
            out.append(s)
        mu = self.music or {}
        if mu.get("median_segment"):
            out.append(f"배경음악은 약 {int(mu['median_segment'])}초마다 바뀜 (영상당 {mu.get('median_tracks', 0):.0f}곡)")
        ti = self.titles or {}
        if ti:
            bits = []
            if ti.get("bracket", 0) >= 0.2:
                bits.append("[vlog] 머리말")
            if ti.get("pipe", 0) >= 0.2:
                bits.append("'|' 구분")
            if ti.get("dotlist", 0) >= 0.15:
                bits.append("'・' 키워드 나열")
            if ti.get("emoji", 0) >= 0.2:
                bits.append("이모지")
            if ti.get("number", 0) >= 0.3:
                bits.append("숫자")
            s = f"제목 평균 {int(ti.get('avg_len', 0))}자"
            if bits:
                s += " · " + ", ".join(bits)
            out.append(s)
        th = self.thumbs or {}
        if th.get("count"):
            tone = "밝고" if th["brightness"] > 0.52 else "어둡고" if th["brightness"] < 0.4 else "적당히 밝고"
            sat = "선명한" if th["saturation"] > 0.45 else "차분한" if th["saturation"] < 0.3 else "자연스러운"
            warm = "따뜻한" if th["warmth"] > 0.05 else "시원한" if th["warmth"] < -0.03 else "중간"
            face = f"얼굴 {int(th.get('face_share', 0) * 100)}%"
            out.append(f"썸네일: {tone} {sat} 색, {warm} 톤, {face}, 글자는 주로 "
                       f"{ {'top': '위쪽', 'middle': '가운데', 'bottom': '아래쪽'}.get(th.get('text_band', ''), '가운데')}")
        if self.tags:
            out.append("많이 쓰는 태그: " + ", ".join(self.tags[:8]))
        return out

    def to_dict(self) -> dict:
        d = asdict(self)
        d["summary"] = self.summary()
        h = self.hints()
        d["hints"] = {k: v for k, v in asdict(h).items()}
        d["grade_bias"] = self.grade_bias()
        return d

    @staticmethod
    def from_dict(d: dict) -> "TrendProfile":
        keys = {f for f in TrendProfile.__dataclass_fields__}
        return TrendProfile(**{k: v for k, v in d.items() if k in keys})


# ---------------------------------------------------------------------------------------------- learn

def _cache_path(query: str, lang: str):
    h = hashlib.sha1(f"{query}|{lang}".encode("utf-8")).hexdigest()[:16]
    return CACHE_DIR / "youtube" / f"profile_{h}.json"


def cached_profile(query: str, lang: str = "ko", max_age_days: float = CACHE_DAYS) -> TrendProfile | None:
    p = _cache_path(query, lang)
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        if time.time() - d.get("fetched_at", 0) > max_age_days * 86400:
            return None
        return TrendProfile.from_dict(d)
    except Exception:
        return None


def default_query(topic: str, style: str = "", lang: str = "ko") -> str:
    topic = (topic or "").strip()
    if topic:
        if lang == "ko" and not re.search(r"브이로그|vlog|쇼츠|shorts", topic, re.I):
            return topic + " 브이로그"
        return topic
    by_style = {"travel": "여행 브이로그", "daily": "일상 브이로그", "food": "카페 브이로그", "routine": "루틴 브이로그",
                "camcorder": "캠코더 브이로그", "viral": "예능 브이로그", "cinematic": "시네마틱 여행 영상",
                "memories": "가족 여행 브이로그", "shorts": "브이로그 쇼츠", "lofi": "감성 브이로그"}
    q = by_style.get(style, "브이로그")
    return q if lang == "ko" else {"브이로그": "vlog"}.get(q, "travel vlog" if style == "travel" else "daily vlog")


def _video_info(item: dict) -> dict | None:
    sn = item.get("snippet", {})
    st = item.get("statistics", {})
    dur = parse_duration(item.get("contentDetails", {}).get("duration", ""))
    if dur < 60 or dur > 45 * 60:
        return None
    try:
        pub = datetime.fromisoformat(sn.get("publishedAt", "").replace("Z", "+00:00"))
    except ValueError:
        pub = datetime.now(timezone.utc)
    views = int(st.get("viewCount", 0) or 0)
    days = max(1.0, (datetime.now(timezone.utc) - pub).total_seconds() / 86400)
    desc = sn.get("description", "")
    thumbs = sn.get("thumbnails", {})
    thumb = (thumbs.get("medium") or thumbs.get("high") or thumbs.get("default") or {}).get("url", "")
    return {
        "id": item.get("id"), "title": sn.get("title", ""), "channel": sn.get("channelTitle", ""),
        "published": pub.strftime("%Y-%m-%d"), "duration": dur, "views": views,
        "likes": int(st.get("likeCount", 0) or 0), "comments": int(st.get("commentCount", 0) or 0),
        "tags": sn.get("tags", []) or [], "chapters": parse_chapters(desc), "music": parse_music_ranges(desc),
        "views_per_day": views / days, "thumb": thumb, "lang": sn.get("defaultAudioLanguage") or sn.get("defaultLanguage") or "",
        "url": f"https://www.youtube.com/watch?v={item.get('id')}",
    }


def build_profile(videos: list[dict], topic: str, query: str, thumbs: dict | None = None) -> TrendProfile:
    prof = TrendProfile(topic=topic, query=query, fetched_at=time.time(), n_videos=len(videos))
    if not videos:
        return prof
    w = [math.log10(max(10, v["views"])) * (1.0 + 0.3 * min(1.0, v["views_per_day"] / 20000)) for v in videos]
    durs = [v["duration"] for v in videos]
    prof.duration = {"median": _weighted_median(durs, w), "p25": float(np.percentile(durs, 25)),
                     "p75": float(np.percentile(durs, 75))}
    # chapters
    with_ch = [(v, wt) for v, wt in zip(videos, w) if v["chapters"]]
    if len(with_ch) >= 2:
        lens, lw, counts, intro_lens, names = [], [], [], [], []
        intro_flags = []
        for v, wt in with_ch:
            ts = [t for t, _ in v["chapters"]] + [v["duration"]]
            seg = [b - a for a, b in zip(ts, ts[1:]) if b > a]
            lens += seg
            lw += [wt] * len(seg)
            counts.append(len(v["chapters"]))
            first_title = v["chapters"][0][1]
            is_intro = bool(INTRO_WORDS.search(first_title)) and seg and seg[0] <= 90
            intro_flags.append(is_intro)
            if is_intro:
                intro_lens.append(seg[0])
            names += [t for _, t in v["chapters"][1 if is_intro else 0:]]
        prof.chapters = {
            "share": len(with_ch) / len(videos),
            "median_count": float(statistics.median(counts)),
            "median_len": _weighted_median(lens, lw),
            "intro_len": float(statistics.median(intro_lens)) if intro_lens else None,
            "intro_share": sum(intro_flags) / len(intro_flags),
            "naming": naming_kind(names),
            "examples": [t for t in names[:12]],
        }
    else:
        prof.chapters = {"share": len(with_ch) / len(videos)}
    # music changes
    with_mu = [v for v in videos if v["music"]]
    if len(with_mu) >= 3:          # one creator's credits are not a trend
        segs, tracks, cover = [], [], []
        for v in with_mu:
            s = [b - a for a, b in v["music"]]
            segs += s
            tracks.append(len(v["music"]))
            cover.append(min(1.0, sum(s) / max(1.0, v["duration"])))
        prof.music = {"share": len(with_mu) / len(videos), "median_segment": float(statistics.median(segs)),
                      "median_tracks": float(statistics.median(tracks)), "coverage": float(statistics.median(cover))}
    else:
        prof.music = {"share": len(with_mu) / len(videos)}
    # titles
    titles = [v["title"] for v in videos]
    n = len(titles)
    words = Counter()
    for v, wt in zip(videos, w):
        for tok in re.findall(r"[가-힣A-Za-z]{2,}", v["title"]):
            if tok.lower() not in STOP:
                words[tok] += wt
    prof.titles = {
        "avg_len": float(np.mean([len(t) for t in titles])),
        "bracket": sum(1 for t in titles if re.match(r"^\s*[\[(【]", t)) / n,
        "pipe": sum(1 for t in titles if "|" in t or "ㅣ" in t) / n,
        "dotlist": sum(1 for t in titles if re.search(r"[・·•]", t)) / n,
        "emoji": sum(1 for t in titles if EMOJI.search(t)) / n,
        "number": sum(1 for t in titles if re.search(r"\d", t)) / n,
        "question": sum(1 for t in titles if "?" in t) / n,
        "exclaim": sum(1 for t in titles if "!" in t) / n,
        "keywords": [k for k, _ in words.most_common(15)],
        "samples": [v["title"] for v in sorted(videos, key=lambda v: -v["views"])[:8]],
        **__import__("aivideo.youtube.emoji", fromlist=["emoji_stats"]).emoji_stats([v["title"] for v in videos]),
    }
    tags, tag_channels = Counter(), {}
    channels = {re.sub(r"\s+", "", v["channel"]).lower() for v in videos}
    for v, wt in zip(videos, w):
        for t in set(x.strip() for x in v["tags"] if x.strip()):
            if len(t) <= 20:
                tags[t] += wt
                tag_channels.setdefault(t, set()).add(v["channel"])
    # generic tags used by several different channels (not channel or member names)
    prof.tags = [t for t, _ in tags.most_common(60)
                 if len(tag_channels[t]) >= 2 and re.sub(r"\s+", "", t).lower() not in channels][:20]
    # thumbnails
    ts = [s for s in (thumbs or {}).values() if s]
    if ts:
        prof.thumbs = {
            "count": len(ts),
            "brightness": float(np.mean([s["brightness"] for s in ts])),
            "saturation": float(np.mean([s["saturation"] for s in ts])),
            "warmth": float(np.mean([s["warmth"] for s in ts])),
            "contrast": float(np.mean([s["contrast"] for s in ts])),
            "face_share": float(np.mean([1.0 if s.get("faces") else 0.0 for s in ts])),
            "text_band": Counter(s["text_band"] for s in ts).most_common(1)[0][0],
        }
    top = sorted(videos, key=lambda v: -v["views"])[:12]
    prof.examples = [{k: v[k] for k in ("id", "title", "channel", "views", "duration", "url", "thumb", "published")}
                     | {"chapters": len(v["chapters"])} for v in top]
    return prof


def learn(topic: str, key: str, lang: str = "ko", style: str = "", max_videos: int = 40, use_cache: bool = True,
          progress=None, thumbnails: bool = True) -> TrendProfile:
    """Search the most-viewed videos for the topic (last 3 years) and summarise them."""
    query = default_query(topic, style, lang)
    if use_cache:
        cached = cached_profile(query, lang)
        if cached is not None:
            if progress:
                progress(1.0, "저장된 유튜브 학습 결과 사용")
            return cached
    api = YouTubeAPI(key)
    if progress:
        progress(0.1, f"유튜브 인기 영상 검색: {query}")
    since = datetime.now(timezone.utc) - timedelta(days=3 * 365)
    region = "KR" if lang == "ko" else "US"
    res = api.search(query, 50, "viewCount", region, lang, "medium", since)
    ids = [it["id"]["videoId"] for it in res.get("items", []) if it.get("id", {}).get("videoId")]
    try:   # plus what is popular for this topic right now (last 12 months, relevance order)
        recent = api.search(query, 25, "relevance", region, lang, "medium",
                            datetime.now(timezone.utc) - timedelta(days=365))
        ids += [it["id"]["videoId"] for it in recent.get("items", []) if it.get("id", {}).get("videoId")]
    except YouTubeError as exc:
        if exc.reason == "quotaExceeded":
            raise
    if len(ids) < 10 and topic:
        # a very specific topic: widen to the generic genre
        generic = default_query("", style, lang)
        res2 = api.search(generic, 50, "viewCount", region, lang, "medium", since)
        ids += [it["id"]["videoId"] for it in res2.get("items", []) if it.get("id", {}).get("videoId")]
        query = f"{query} + {generic}"
    ids = list(dict.fromkeys(ids))
    if progress:
        progress(0.35, f"영상 {len(ids)}개 정보 분석 중")
    items = api.videos(ids)
    videos = [v for v in (_video_info(it) for it in items) if v]
    if lang == "ko":
        ko = [v for v in videos if re.search(r"[가-힣]", v["title"]) or v["lang"].startswith("ko")]
        videos = ko if len(ko) >= 8 else videos
    videos = [v for v in videos if v["views"] >= 1000]
    videos = sorted(videos, key=lambda v: -v["views"])[:max_videos]
    thumbs = {}
    if thumbnails and videos:
        if progress:
            progress(0.6, "썸네일 색감·구도 분석 중")

        def one(v):
            data = fetch_thumbnail(v["id"])
            return v["id"], (thumb_stats(data) if data else None)

        with ThreadPoolExecutor(8) as pool:
            thumbs = dict(pool.map(one, videos[:30]))
        if not any(thumbs.values()):
            log.info("썸네일 이미지를 받을 수 없어 색감 분석은 건너뜁니다.")
    prof = build_profile(videos, topic, query, thumbs)
    try:
        path = _cache_path(default_query(topic, style, lang), lang)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(prof), ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass
    if progress:
        progress(1.0, f"유튜브 학습 완료 (영상 {prof.n_videos}개)")
    return prof


__all__ = ["TrendProfile", "learn", "cached_profile", "default_query", "parse_chapters", "parse_music_ranges",
           "parse_duration", "YouTubeError", "quota_used"]
