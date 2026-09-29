"""Claude as creative director.

Claude looks at small thumbnails of every photo/video plus any speech transcripts and returns,
as schema-validated JSON: a title and subtitle, the story order, short story captions, chapters,
a hook line, the best title-card and thumbnail images, the thumbnail text, a music mood and
YouTube metadata. Any failure (no key, network, refusal) falls back to the offline heuristics.
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path

import cv2
import numpy as np

from ..director import Plan
from ..media import MediaItem
from ..styles import STYLE_NAMES, Style
from ..utils import log, strip_emoji

MAX_IMAGES = 40
GENRES = ["edm", "pop", "acoustic", "cinematic", "piano", "lofi"]

SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "subtitle": {"type": "string"},
        "hook_text": {"type": "string"},
        "style": {"type": "string", "enum": STYLE_NAMES},
        "music_genre": {"type": "string", "enum": GENRES},
        "order": {"type": "array", "items": {"type": "integer"}},
        "intro_id": {"type": "integer"},
        "thumbnail_id": {"type": "integer"},
        "thumbnail_text": {"type": "string"},
        "captions": {
            "type": "array",
            "items": {"type": "object", "properties": {"id": {"type": "integer"}, "text": {"type": "string"}},
                      "required": ["id", "text"], "additionalProperties": False},
        },
        "chapters": {
            "type": "array",
            "items": {"type": "object",
                      "properties": {"id": {"type": "integer"}, "title": {"type": "string"}, "sub": {"type": "string"}},
                      "required": ["id", "title", "sub"], "additionalProperties": False},
        },
        "outro_text": {"type": "string"},
        "youtube_title": {"type": "string"},
        "youtube_description": {"type": "string"},
        "youtube_tags": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["title", "subtitle", "hook_text", "style", "music_genre", "order", "intro_id", "thumbnail_id",
                 "thumbnail_text", "captions", "chapters", "outro_text", "youtube_title", "youtube_description",
                 "youtube_tags"],
    "additionalProperties": False,
}

SYSTEM = """You are the creative director of a top YouTube channel and a world-class video editor.
You write titles, captions and story structure that maximise watch time while staying truthful to
what is actually in the footage. You never invent people, places or events that are not visible or
spoken. Write in the requested language, naturally, like a native creator - no emoji, no hashtags
inside titles or captions."""


def available() -> bool:
    if os.environ.get("AIVIDEO_NO_LLM"):
        return False
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_PROFILE"):
        return True
    # `ant auth login` stores a profile the SDK picks up automatically
    try:
        return (Path.home() / ".config" / "anthropic").is_dir()
    except (OSError, RuntimeError):     # unreadable or undefined home directory
        return False


def _jpeg_b64(rgb: np.ndarray, max_side: int = 384) -> str:
    h, w = rgb.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        rgb = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 72])
    return base64.standard_b64encode(buf.tobytes()).decode("ascii")


def _label(item: MediaItem) -> str:
    ts = item.timestamp.strftime("%Y-%m-%d %H:%M") if item.timestamp else "unknown time"
    parts = [f"[id={item.id}]", "photo" if item.kind == "image" else f"video {item.duration:.1f}s", ts,
             f"faces={len(item.faces)}", f"quality={item.score:.2f}"]
    if item.speech:
        text = " ".join(s["text"] for s in item.speech)[:400]
        parts.append(f'speech: "{text}"')
    return " | ".join(parts)


def _extra_context(settings, learned: list[str] | None) -> str:
    parts = []
    req = (getattr(settings, "request", "") or "").strip()
    if req:
        parts.append("The creator's own request (follow it for titles, captions, chapter names and tone):\n" + req[:1500])
    if learned:
        parts.append("What the most-viewed YouTube videos on this topic do (match their title style and tone, "
                     "not their content):\n- " + "\n- ".join(learned[:10]))
    return ("\n\n" + "\n\n".join(parts)) if parts else ""


def _instructions(style: Style, settings, n_items: int, lang: str) -> str:
    language = "Korean (한국어)" if lang == "ko" else "English"
    style_line = ("Choose the best style for this footage." if settings.style == "auto"
                  else f"The user chose the '{style.name}' style ({style.label}); return style='{style.name}'.")
    title_line = (f'The user fixed the title: "{settings.title}". Return it unchanged as "title".'
                  if settings.title else "Write a catchy, specific title (max 16 Korean characters or 40 Latin characters).")
    return f"""Plan an edited video from the {n_items} media items above. Output language: {language}.
{style_line} Styles: viral (fast entertainment), vlog (daily/travel vlog), cinematic (travel film),
memories (family/wedding/emotional), shorts (vertical short-form), lofi (calm daily diary),
daily (aesthetic day-in-my-life), travel (travel vlog), food (cafe/restaurant), routine (routine/study),
camcorder (Y2K camcorder).
{title_line}
- subtitle: short context line such as the date or place if it is evident (max 24 chars), may be empty.
- hook_text: for viral/shorts styles a 4-12 character teaser shown over the cold open; otherwise "".
- order: every id exactly once, in the order that tells the best story (usually chronological,
  opening with an establishing shot and ending on a satisfying moment).
- intro_id: the most beautiful establishing image for the title card. thumbnail_id: the most
  eye-catching image (clear faces/emotion if any). thumbnail_text: 2-4 punchy words (max 12 chars).
- captions: short story captions (max 14 Korean chars / 30 Latin chars) for roughly every third
  item, describing what is really visible, warm and natural. Skip items that contain speech.
- chapters: only if the footage clearly has distinct parts (days, places); title max 10 chars,
  sub max 16 chars; the id is the first item of that part. Otherwise return [].
- music_genre: edm | pop | acoustic | cinematic | piano | lofi matching the mood.
- outro_text: a warm closing line (max 18 chars).
- youtube_title (max 60 chars), youtube_description (2-4 sentences), youtube_tags (5-12 tags).""" + \
        _extra_context(settings, getattr(settings, "_learned", None))


def claude_plan(items: list[MediaItem], style: Style, settings, fallback: Plan) -> Plan | None:
    if not settings.use_llm or not available():
        return None
    try:
        import anthropic
    except ImportError:
        return None
    lang = "ko" if settings.lang.startswith("ko") else "en"
    chosen = items
    if len(items) > MAX_IMAGES:
        idx = np.linspace(0, len(items) - 1, MAX_IMAGES).round().astype(int)
        chosen = [items[i] for i in sorted(set(idx))]
    content = []
    for it in chosen:
        try:
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                         "data": _jpeg_b64(it.thumb(384))}})
        except Exception as exc:
            log.debug("thumbnail failed for %s: %s", it.name, exc)
        content.append({"type": "text", "text": _label(it)})
    if len(items) > len(chosen):
        others = [_label(i) for i in items if i not in chosen]
        content.append({"type": "text", "text": "Other items (no preview):\n" + "\n".join(others)})
    content.append({"type": "text", "text": _instructions(style, settings, len(items), lang)})
    client = anthropic.Anthropic(timeout=180.0, max_retries=2)
    params = dict(model=settings.llm_model, max_tokens=16000, system=SYSTEM,
                  messages=[{"role": "user", "content": content}],
                  output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}})
    try:
        try:
            resp = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                                               **params)
        except anthropic.BadRequestError as exc:
            log.debug("retrying without server-side fallbacks: %s", exc)
            resp = client.messages.create(**params)
    except anthropic.AuthenticationError:
        log.warning("Claude API 키가 올바르지 않습니다 - 오프라인 AI로 진행합니다.")
        return None
    except anthropic.RateLimitError:
        log.warning("Claude API 사용량 제한 - 오프라인 AI로 진행합니다.")
        return None
    except anthropic.APIConnectionError:
        log.warning("Claude API에 연결할 수 없습니다 - 오프라인 AI로 진행합니다.")
        return None
    except anthropic.APIStatusError as exc:
        log.warning("Claude API 오류 (%s) - 오프라인 AI로 진행합니다.", exc.status_code)
        return None
    if resp.stop_reason == "refusal":
        log.warning("Claude가 요청을 거절했습니다 - 오프라인 AI로 진행합니다.")
        return None
    text = next((b.text for b in resp.content if getattr(b, "type", "") == "text"), "")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        log.warning("Claude 응답을 해석하지 못했습니다 - 오프라인 AI로 진행합니다.")
        return None
    return _to_plan(data, items, settings, fallback)


def _clean(s: str, limit: int) -> str:
    s = strip_emoji(str(s or "")).replace("\n", " ").strip().strip('"')
    return s[:limit].strip()


def _to_plan(data: dict, items: list[MediaItem], settings, fb: Plan) -> Plan:
    ids = {i.id for i in items}
    plan = Plan(source="claude")
    plan.title = settings.title or _clean(data.get("title"), 40) or fb.title
    plan.subtitle = settings.subtitle if settings.subtitle is not None else _clean(data.get("subtitle"), 40)
    plan.hook_text = _clean(data.get("hook_text"), 20)
    plan.outro_text = settings.outro_text or _clean(data.get("outro_text"), 30) or fb.outro_text
    plan.outro_sub = fb.outro_sub
    order = [i for i in data.get("order", []) if i in ids]
    seen = set()
    plan.order = [i for i in order if not (i in seen or seen.add(i))]
    plan.order += [i.id for i in items if i.id not in seen]
    for c in data.get("captions", []):
        if c.get("id") in ids and c.get("text"):
            plan.captions[c["id"]] = _clean(c["text"], 32)
    for c in data.get("chapters", []):
        if c.get("id") in ids and c.get("title"):
            plan.chapters[c["id"]] = (_clean(c["title"], 20), _clean(c.get("sub", ""), 30))
    plan.intro_item = data.get("intro_id") if data.get("intro_id") in ids else None
    plan.thumbnail_item = data.get("thumbnail_id") if data.get("thumbnail_id") in ids else fb.thumbnail_item
    plan.thumbnail_text = _clean(data.get("thumbnail_text"), 16) or fb.thumbnail_text
    plan.style = data.get("style") if data.get("style") in STYLE_NAMES else ""
    plan.music_genre = data.get("music_genre") if data.get("music_genre") in GENRES else ""
    plan.youtube = {"title": _clean(data.get("youtube_title"), 100) or plan.title,
                    "description": str(data.get("youtube_description") or "").strip(),
                    "tags": [_clean(t, 30) for t in data.get("youtube_tags", []) if t][:15]}
    return plan
