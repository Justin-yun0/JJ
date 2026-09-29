import json

import pytest

from aivideo.director import Hints
from aivideo.director import Plan
from aivideo.styles import get_style
from aivideo.timeline import Timeline
from aivideo.youtube import api as yapi
from aivideo.youtube import profile as yp
from aivideo.youtube.package import build_package, youtube_chapters


def test_parsers():
    assert yp.parse_duration("PT1H2M3S") == 3723 and yp.parse_duration("PT7M52S") == 472
    desc = "여행 기록\n00:00 Intro\n00:21 1일차\n07:57 2일차\n10:55 3일차\n10:44 Outro"   # out-of-order last line
    assert yp.parse_chapters(desc) == [(0, "Intro"), (21, "1일차"), (477, "2일차"), (655, "3일차")]
    assert yp.parse_chapters("01:00 a\n02:00 b") == []                                   # must start at 0:00
    credits = "배경음악 출처\n(01:28~02:06)\nOneul - song\n(02:07~02:24) 김재영 - Put the Gun"
    assert yp.parse_music_ranges(credits) == [(88, 126), (127, 144)]
    assert yp.naming_kind(["1일차 공항", "2일차 바다", "3일차"]) == "day_ko"
    assert yp.naming_kind(["아침", "점심", "저녁 산책"]) == "time"


def _video(i, views, chapters=None, music=None, tags=None, channel="ch"):
    return {"id": f"v{i}", "title": f"[vlog] 제주 여행 {i} | 카페 ・ 바다 🌊", "channel": f"{channel}{i % 5}",
            "published": "2025-01-01", "duration": 600 + 30 * i, "views": views, "likes": 10, "comments": 1,
            "tags": tags or ["브이로그", "제주도", f"{channel}{i % 5}"], "chapters": chapters or [],
            "music": music or [], "views_per_day": views / 100, "thumb": "", "lang": "ko", "url": ""}


def test_profile_hints_and_summary():
    ch = [(0, "인트로"), (20, "1일차 공항"), (140, "2일차 바다"), (300, "3일차")]
    mu = [(0, 70), (71, 150), (151, 240)]
    vids = [_video(i, 10 ** (5 + i % 3), ch if i % 2 else None, mu if i % 3 == 0 else None) for i in range(12)]
    thumbs = {v["id"]: {"brightness": 0.6, "saturation": 0.5, "warmth": 0.06, "contrast": 0.2, "faces": 1,
                        "face_area": 0.1, "text_band": "bottom", "edge_density": 0.1} for v in vids}
    prof = yp.build_profile(vids, "제주 여행", "제주 여행 브이로그", thumbs)
    h = prof.hints()
    assert isinstance(h, Hints) and h.chapter_naming == "day_ko" and h.hook is True
    assert 60 <= h.chapter_seconds <= 150 and 50 <= h.song_seconds <= 180
    assert prof.titles["bracket"] == 1.0 and prof.titles["dotlist"] == 1.0
    assert "브이로그" in prof.tags and not any(t.startswith("ch") for t in prof.tags)   # channel names dropped
    bias = prof.grade_bias()
    assert bias["exposure"] > 0 and bias["saturation"] > 0
    text = " ".join(prof.summary())
    assert "챕터" in text and "배경음악" in text and "썸네일" in text
    rt = yp.TrendProfile.from_dict(json.loads(json.dumps(prof.to_dict(), default=list)))
    assert rt.hints() == h


def test_api_errors_are_explained():
    body = json.dumps({"error": {"message": "API key not valid.", "errors": [{"reason": "keyInvalid"}]}}).encode()
    assert yapi._explain(400, body).reason == "keyInvalid"
    body = json.dumps({"error": {"message": "quota", "errors": [{"reason": "quotaExceeded"}]}}).encode()
    assert "초기화" in str(yapi._explain(403, body))
    with pytest.raises(yapi.YouTubeError):
        yapi.YouTubeAPI("")


def test_learn_with_fake_api(monkeypatch):
    calls = {"search": 0}

    def fake_search(self, q, *a, **kw):
        calls["search"] += 1
        return {"items": [{"id": {"videoId": f"v{i}"}} for i in range(15)]}

    def fake_videos(self, ids):
        return [{"id": i, "snippet": {"title": f"제주 브이로그 {i}", "channelTitle": "c" + i[-1],
                                      "publishedAt": "2025-01-01T00:00:00Z",
                                      "description": "00:00 인트로\n00:15 DAY 1\n03:00 DAY 2\n", "tags": ["제주", "여행"]},
                 "contentDetails": {"duration": "PT9M30S"}, "statistics": {"viewCount": "120000"}} for i in ids]

    monkeypatch.setattr(yapi.YouTubeAPI, "search", fake_search)
    monkeypatch.setattr(yapi.YouTubeAPI, "videos", fake_videos)
    monkeypatch.setattr(yp, "fetch_thumbnail", lambda vid, *a, **k: None)
    prof = yp.learn("제주 여행", "fake-key-123456789", "ko", "travel")
    assert prof.n_videos == 15 and prof.query.startswith("제주 여행 브이로그")
    assert prof.chapters["naming"] == "day" and prof.duration["median"] == 570
    before = calls["search"]
    again = yp.learn("제주 여행", "fake-key-123456789", "ko", "travel")        # cached: no new quota spent
    assert calls["search"] == before and again.n_videos == 15


def test_package_titles_and_chapter_timeline():
    tl = Timeline(1920, 1080, 30, 130.0)
    tl.body_range = (4.0, 124.0)
    tl.chapters = [{"start": 5.0, "title": "공항", "sub": "8월 1일"}, {"start": 40.0, "title": "바다", "sub": ""},
                   {"start": 90.0, "title": "카페", "sub": ""}]
    marks = youtube_chapters(tl)
    assert marks[0] == (0.0, "공항 8월 1일")                  # an intro shorter than 10 s merges into chapter 1
    assert [m[0] for m in marks] == [0.0, 40.0, 90.0, 124.0]
    plan = Plan(title="제주 여행", subtitle="2025. 8. 1 - 3")
    pkg = build_package(plan, tl, get_style("travel"), "제주 여행", None, "ko", "🎵 음악: AI")
    assert pkg["titles"] and all(len(t) <= 90 for t in pkg["titles"])
    assert any("공항" in t for t in pkg["titles"])
    assert "00:00" in pkg["description"] and "🎵" in pkg["description"]
    assert "제주 여행" in pkg["tags"] and len(", ".join(pkg["tags"])) <= 500
