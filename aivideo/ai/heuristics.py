"""Offline creative decisions (used when no Claude API key is configured, or as a fallback)."""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import numpy as np

from ..director import Plan
from ..media import MediaItem
from ..styles import Style
from ..utils import fmt_timestamp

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


def _title(items, style: Style, lang: str, inputs) -> str:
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


def heuristic_plan(items: list[MediaItem], style: Style, settings, rng: np.random.Generator) -> Plan:
    lang = "ko" if settings.lang.startswith("ko") else "en"
    plan = Plan(source="heuristic")
    plan.title = settings.title or _title(items, style, lang, settings.inputs)
    plan.subtitle = settings.subtitle if settings.subtitle is not None else date_text(items, lang)
    plan.outro_text = settings.outro_text or ("시청해주셔서 감사합니다" if lang == "ko" else "Thanks for watching")
    plan.outro_sub = "구독 · 좋아요 · 알림설정" if lang == "ko" else "Subscribe for more"
    bank = PHRASES[lang]
    ordered = sorted(items, key=lambda i: (i.timestamp or datetime.min, i.name))
    # chapters by day
    days = []
    for it in ordered:
        d = it.timestamp.date() if it.timestamp else None
        if d and (not days or days[-1][0] != d):
            days.append((d, it.id))
    if 2 <= len(days) <= 12:
        for n, (d, iid) in enumerate(days, 1):
            if lang == "ko":
                plan.chapters[iid] = (f"DAY {n}", f"{d.month}월 {d.day}일 ({WEEKDAYS_KO[d.weekday()]})")
            else:
                plan.chapters[iid] = (f"DAY {n}", d.strftime("%b %d, %a"))
    # sparse story captions
    used = set()
    median = float(np.median([i.score for i in items])) if items else 0.5
    since = 3
    for it in ordered:
        since += 1
        if it.id in plan.chapters or it.speech:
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
        "description": (f"{plan.title}\n{plan.subtitle}\n\n" if lang == "ko" else f"{plan.title}\n{plan.subtitle}\n\n"),
        "tags": [plan.title, style.label.split(" ")[0], "vlog" if style.name == "vlog" else style.name],
    }
    return plan


def youtube_text(plan: Plan, timeline, lang: str) -> str:
    yt = plan.youtube or {}
    lines = [yt.get("title") or plan.title, "", (yt.get("description") or "").strip(), ""]
    chapters = []
    a, _ = timeline.body_range
    chapters.append((0.0, "인트로" if lang == "ko" else "Intro"))
    for ev in timeline.texts:
        if ev.kind == "chapter":
            chapters.append((ev.start, f"{ev.text} {ev.sub}".strip()))
    if len(chapters) >= 3:
        lines.append("챕터" if lang == "ko" else "Chapters")
        for t, name in chapters:
            lines.append(f"{fmt_timestamp(t)} {name}")
        lines.append("")
    tags = yt.get("tags") or []
    if tags:
        lines.append(("태그: " if lang == "ko" else "Tags: ") + ", ".join(tags))
        lines.append(" ".join("#" + re.sub(r"\s+", "", t) for t in tags[:5]))
    return "\n".join(lines).strip() + "\n"
