"""Everything needed to upload the finished video: title ideas, description with chapters, tags.

Title ideas follow what the most-viewed videos on the topic do (bracketed "[vlog]" prefixes,
"|" and "・" keyword lists, an emoji, dates), filled with this video's own content: the topic,
chapter names and the AI title. The description gets a YouTube chapter timeline (00:00 first,
at least three entries at least 10 s apart - YouTube's rules) and a music credit.
"""
from __future__ import annotations

import re

from ..utils import fmt_timestamp, strip_emoji

EMOJI_BY_STYLE = {"travel": "✈️", "daily": "☕", "food": "🍰", "routine": "⏰", "camcorder": "📼", "memories": "💛",
                  "cinematic": "🎞️", "viral": "🔥", "shorts": "🔥", "lofi": "🌿", "vlog": "🌿"}
GENERIC_CHAPTER = re.compile(r"^(?:DAY\s*\d+|\d+일차|PART\s*\d+|새벽|아침|오전|점심|오후|저녁|밤|인트로)", re.I)


def _clip(text: str, n: int) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def title_ideas(plan, style_name: str, topic: str, chapters: list, profile=None, lang: str = "ko") -> list[str]:
    base = strip_emoji(plan.title or topic or "").strip() or ("오늘의 브이로그" if lang == "ko" else "Today's vlog")
    t = (profile.titles if profile else {}) or {}
    emoji = EMOJI_BY_STYLE.get(style_name, "🌿")
    places = [c["title"] for c in chapters if c.get("title") and not GENERIC_CHAPTER.match(c["title"])]
    keywords = list(dict.fromkeys(places))[:4]
    vlog_word = "vlog" if lang != "ko" or t.get("bracket", 0) >= 0.15 else "브이로그"
    ideas = []
    if plan.youtube.get("title") and plan.source == "claude":
        ideas.append(_clip(plan.youtube["title"], 70))
    # 1) [vlog] prefix + keyword list (the most common pattern among top Korean vlogs)
    head = f"[{vlog_word}] {base}" if not re.search(r"vlog|브이로그", base, re.I) else base
    if keywords:
        sep = " ・ " if t.get("dotlist", 0) >= 0.1 or len(keywords) >= 3 else ", "
        ideas.append(_clip(f"{head} {emoji} | {sep.join(keywords)}", 90))
    else:
        ideas.append(_clip(f"{head} {emoji}", 70))
    # 2) plain, emotional title with the topic
    bare_topic = re.sub(r"\s*(?:브이로그|vlog)\s*$", "", topic or "", flags=re.I).strip()
    if bare_topic and bare_topic not in base and base not in bare_topic:
        ideas.append(_clip(f"{base} | {topic}" + ("" if re.search("브이로그|vlog", topic, re.I) else " 브이로그"), 70))
    else:
        ideas.append(_clip(f"{base} " + ("브이로그" if lang == "ko" and "브이로그" not in base else "") + f" {emoji}", 70))
    # 3) with the date / a number (numbers are common in top titles)
    if plan.subtitle:
        ideas.append(_clip(f"{base} ({plan.subtitle})", 70))
    elif len(chapters) >= 2:
        ideas.append(_clip(f"{base} | {len(chapters)}일간의 기록" if any(re.match(r"DAY|\d+일차", c.get("title", ""))
                                                                     for c in chapters) else f"{base} | {len(chapters)}편의 이야기",
                           70))
    out = []
    for i in ideas:
        i = i.strip()
        if i and i not in out:
            out.append(i)
    return out[:4]


def youtube_chapters(tl, lang: str = "ko") -> list[tuple[float, str]]:
    marks = [(0.0, "인트로" if lang == "ko" else "Intro")]
    for ch in getattr(tl, "chapters", []) or []:
        name = f"{ch['title']} {ch.get('sub', '')}".strip()
        t = float(ch["start"])
        if t - marks[-1][0] >= 10:
            marks.append((t, name))
        elif len(marks) == 1:
            # the first chapter starts right after a short intro: it becomes the 00:00 chapter
            marks[0] = (0.0, name)
    a, b = tl.body_range
    end_mark = ("마무리" if lang == "ko" else "Outro", b)
    if b - marks[-1][0] >= 10 and tl.duration - b >= 3:
        marks.append((end_mark[1], end_mark[0]))
    return marks if len(marks) >= 3 else []


def tags_for(plan, topic: str, style_label: str, profile=None, chapters=None, lang: str = "ko") -> list[str]:
    tags = []
    if topic:
        tags.append(topic)
        tags += [w for w in topic.split() if len(w) >= 2]
    tags += [c["title"] for c in (chapters or []) if c.get("title") and not GENERIC_CHAPTER.match(c["title"])][:4]
    tags += list(plan.youtube.get("tags") or [])
    if profile is not None:
        tags += profile.tags[:8]
    tags += ["브이로그", "vlog"] if lang == "ko" else ["vlog"]
    tags.append(style_label.split(" ")[0])
    seen, out = set(), []
    for t in tags:
        t = strip_emoji(str(t)).strip().strip("#")
        k = re.sub(r"\s+", "", t).lower()
        if t and k not in seen and len(t) <= 30:
            seen.add(k)
            out.append(t)
    # YouTube allows 500 characters of tags in total
    total, final = 0, []
    for t in out:
        if total + len(t) + 2 > 480:
            break
        final.append(t)
        total += len(t) + 2
    return final[:20]


def build_package(plan, tl, style, topic: str = "", profile=None, lang: str = "ko", music_desc: str = "") -> dict:
    chapters = getattr(tl, "chapters", []) or []
    titles = title_ideas(plan, style.name, topic, chapters, profile, lang)
    tags = tags_for(plan, topic, style.label, profile, chapters, lang)
    marks = youtube_chapters(tl, lang)
    desc_lines = []
    first = (plan.youtube.get("description") or "").strip()
    if not first:
        if lang == "ko":
            first = f"{plan.title}{' - ' + plan.subtitle if plan.subtitle else ''}의 기록을 담았어요."
        else:
            first = f"{plan.title}{' - ' + plan.subtitle if plan.subtitle else ''}."
    desc_lines.append(first)
    if marks:
        desc_lines += ["", "⏱ 타임라인" if lang == "ko" else "⏱ Chapters"]
        desc_lines += [f"{fmt_timestamp(t)} {name}" for t, name in marks]
    if music_desc:
        desc_lines += ["", music_desc]
    hashtags = ["#" + re.sub(r"\s+", "", t) for t in tags[:3]]
    desc_lines += ["", " ".join(hashtags)]
    return {"titles": titles, "description": "\n".join(desc_lines).strip(), "tags": tags, "hashtags": hashtags,
            "chapters": [{"time": fmt_timestamp(t), "title": n} for t, n in marks]}


def package_text(pkg: dict, lang: str = "ko", learned: list[str] | None = None) -> str:
    ko = lang == "ko"
    lines = ["[제목 추천]" if ko else "[Title ideas]"]
    lines += [f"{k}. {t}" for k, t in enumerate(pkg["titles"], 1)]
    lines += ["", "[설명]" if ko else "[Description]", pkg["description"], "",
              "[태그]" if ko else "[Tags]", ", ".join(pkg["tags"])]
    if learned:
        lines += ["", "[참고한 유튜브 인기 영상 분석]" if ko else "[What top YouTube videos do]"]
        lines += [f"- {x}" for x in learned]
    return "\n".join(lines).strip() + "\n"
