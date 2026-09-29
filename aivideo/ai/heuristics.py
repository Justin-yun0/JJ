"""Offline creative decisions (used when no Claude API key is configured, or as a fallback)."""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import numpy as np

from ..director import Plan
from ..media import MediaItem
from ..styles import Style

WEEKDAYS_KO = ["월", "화", "수", "목", "금", "토", "일"]
GENERIC_FOLDERS = {"photos", "photo", "pictures", "images", "image", "videos", "video", "dcim", "camera", "input",
                   "inputs", "media", "uploads", "upload", "download", "downloads", "desktop", "new folder",
                   "새 폴더", "사진", "동영상", "영상", "카메라", "input_media", "files", "samples", "sample", "tmp",
                   "temp", "100apple", "screenshots", "카카오톡 받은 파일", "kakaotalk", "kakaotalk downloads",
                   "스크린샷", "바탕화면", "바탕 화면", "다운로드", "문서", "documents", "사진첩", "갤러리", "gallery",
                   "camera roll", "all photos", "icloud photos", "export", "exports", "원본", "output", "outputs",
                   "영상편집", "편집", "새로운 폴더", "media files"}

PHRASES = {
    "ko": {
        "people": ["함께라서 더 좋은 순간", "우리만의 추억 한 페이지", "웃음이 끊이지 않던 날", "소중한 사람들과"],
        "portrait": ["오늘의 주인공", "이 표정, 잊지 말자", "자연스러운 한 컷"],
        "nature": ["초록빛 가득한 하루", "자연 속에서 숨 고르기", "바람이 좋았던 날"],
        "sky": ["하늘이 참 예뻤던 날", "파란 하늘 아래", "눈이 시원해지는 풍경"],
        "warm": ["따스한 빛이 머문 순간", "포근한 색감의 하루"],
        "night": ["밤이 깊어갈수록", "반짝이는 밤", "오늘 밤의 기록"],
        "bright": ["햇살 가득한 오후", "눈부신 하루"],
        "generic": ["잊고 싶지 않은 순간", "오늘의 기록", "그 순간, 그 장소", "소소하지만 확실한 행복",
                    "마음에 담아두고 싶은 장면", "천천히, 오래 기억하기"],
        "viral": ["분위기 실화?", "이건 못 참지", "텐션 최고", "레전드 순간", "여기서 멈춰", "이 맛에 산다"],
    },
    "en": {
        "people": ["Better together", "Our little moments", "Laughing all day", "With my favorite people"],
        "portrait": ["Main character energy", "Don't forget this smile", "Candid"],
        "nature": ["Green everywhere", "A breath of fresh air", "Windy and wonderful"],
        "sky": ["Look at that sky", "Under blue skies", "Views for days"],
        "warm": ["Golden light", "Warm and cozy"],
        "night": ["As the night goes on", "City lights", "Tonight's memories"],
        "bright": ["Sunshine afternoon", "A bright day"],
        "generic": ["A moment to remember", "Today's diary", "Right here, right now", "Small but certain joy",
                    "Scenes to keep", "Slow down, remember"],
        "viral": ["No way!", "Vibes on point", "Peak moment", "Wait for it", "Too good", "Legendary"],
    },
}


def _meaningful_folder(inputs: list[str]) -> str | None:
    for raw in inputs:
        p = Path(raw)
        name = p.name if p.is_dir() else p.parent.name
        clean = re.sub(r"[_\-]+", " ", name).strip()
        if not clean or clean.lower() in GENERIC_FOLDERS or re.fullmatch(r"[\d\s.]+", clean) or len(clean) > 30:
            continue
        if re.fullmatch(r"(job|tmp|session)?\s*[0-9a-f]{6,}", clean.lower()):
            continue
        if re.match(r"(새 폴더|new folder|untitled|제목 없음|img|dcim|pxl|dsc)", clean.lower()):
            continue
        return clean
    return None


def _date_range(items: list[MediaItem]) -> tuple[datetime | None, datetime | None]:
    ts = sorted(i.timestamp for i in items if i.timestamp and i.ts_source != "mtime")
    if not ts:
        ts = sorted(i.timestamp for i in items if i.timestamp)
    return (ts[0], ts[-1]) if ts else (None, None)


def date_text(items: list[MediaItem], lang: str) -> str:
    a, b = _date_range(items)
    if not a:
        return ""
    if lang == "ko":
        if a.date() == b.date():
            return f"{a.year}. {a.month}. {a.day} ({WEEKDAYS_KO[a.weekday()]})"
        if a.year == b.year and a.month == b.month:
            return f"{a.year}. {a.month}. {a.day} - {b.day}"
        return f"{a.year}. {a.month}. {a.day} - {b.month}. {b.day}"
    if a.date() == b.date():
        return a.strftime("%B %d, %Y")
    return f"{a.strftime('%b %d')} - {b.strftime('%b %d, %Y')}"


def title_from_topic(topic: str) -> str:
    t = re.sub(r"\s*(?:브이로그|vlog|영상)\s*$", "", (topic or "").strip(), flags=re.I).strip()
    return t[:24]


GENERIC_TOPICS = {"일상", "여행", "브이로그", "데일리", "카페", "루틴", "먹방", "맛집", "캠코더", "감성", "vlog", "travel",
                  "daily", "trip", "cafe", "routine"}


def _title(items, style: Style, lang: str, inputs, topic: str = "") -> str:
    t = title_from_topic(topic)
    if t and not all(w.lower() in GENERIC_TOPICS for w in t.split()):
        return t
    if t and lang == "ko":
        a, _ = _date_range(items)
        return f"{(a or datetime.now()).month}월의 {t}"
    folder = _meaningful_folder(inputs)
    if folder:
        return folder
    a, _ = _date_range(items)
    ko = lang == "ko"
    month = a.month if a else datetime.now().month
    year = a.year if a else datetime.now().year
    if ko:
        return {
            "viral": f"{month}월 하이라이트",
            "shorts": f"{month}월의 레전드 순간",
            "vlog": f"{month}월의 브이로그",
            "cinematic": f"{year}년 {month}월",
            "memories": "우리의 소중한 순간들",
            "lofi": f"{month}월, 우리의 하루",
        }.get(style.name, f"{month}월의 기록")
    mname = (a or datetime.now()).strftime("%B")
    return {
        "viral": f"{mname} Highlights", "shorts": f"Best of {mname}", "vlog": f"{mname} Vlog",
        "cinematic": f"{mname} {year}", "memories": "Our Precious Moments", "lofi": f"Slow days in {mname}",
    }.get(style.name, f"{mname} {year}")


OUTRO_TEXT = {
    "ko": {"thanks": "시청해주셔서 감사합니다", "subscribe": "시청해주셔서 감사합니다", "simple": "오늘의 기록, 끝.",
           "continue": "다음 편에 계속"},
    "en": {"thanks": "Thanks for watching", "subscribe": "Thanks for watching", "simple": "The End",
           "continue": "To be continued"},
}


def heuristic_plan(items: list[MediaItem], style: Style, settings, rng: np.random.Generator, topic: str = "") -> Plan:
    lang = "ko" if settings.lang.startswith("ko") else "en"
    plan = Plan(source="heuristic")
    plan.title = settings.title or _title(items, style, lang, settings.inputs, topic)
    plan.subtitle = settings.subtitle if settings.subtitle is not None else date_text(items, lang)
    plan.outro_text = settings.outro_text or OUTRO_TEXT[lang].get(style.outro_style, OUTRO_TEXT[lang]["thanks"])
    plan.outro_sub = "구독 · 좋아요 · 알림설정" if lang == "ko" else "Subscribe for more"
    bank = PHRASES[lang]
    ordered = sorted(items, key=lambda i: (i.timestamp or datetime.min, i.name))
    # sparse story captions
    used = set()
    median = float(np.median([i.score for i in items])) if items else 0.5
    since = 3
    for it in ordered:
        since += 1
        if it.speech:
            since = 0
            continue
        if since < 2 or it.score < median * 0.85:
            continue
        if style.name in ("viral", "shorts"):
            pool_key = "viral"
        elif len(it.faces) >= 2:
            pool_key = "people"
        elif len(it.faces) == 1:
            pool_key = "portrait"
        else:
            pool_key = next((t for t in ("night", "sky", "nature", "warm", "bright") if t in it.tags), "generic")
        choices = [p for p in bank[pool_key] if p not in used] or [p for p in bank["generic"] if p not in used]
        if not choices:
            continue
        text = choices[int(rng.integers(len(choices)))]
        used.add(text)
        plan.captions[it.id] = text
        since = 0
    best_face = max(items, key=lambda i: i.score + (0.25 if i.faces else 0))
    plan.thumbnail_item = best_face.id
    plan.thumbnail_text = plan.title if len(plan.title) <= 14 else plan.title[:14]
    plan.youtube = {
        "title": plan.title + (f" | {plan.subtitle}" if plan.subtitle else ""),
        "description": "",
        "tags": [plan.title, style.label.split(" ")[0]],
    }
    return plan
