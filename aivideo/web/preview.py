"""Sample frames for the option pickers: every intro, chapter break, caption style and colour look
is rendered by the real renderer over a small procedural landscape, so what you pick is what you get."""
from __future__ import annotations

import functools

import cv2
import numpy as np

from ..render.grade import Look, clip_lut
from ..render.overlays import TextLayer
from ..styles import (CAPTION_PRESETS, CHAPTER_STYLES, INTRO_STYLES, LOOKS, OUTRO_STYLES, STYLE_NAMES, caption_preset,
                      get_style)
from ..timeline import TextEvent, Timeline

INTRO_T = {"minimal": 2.4, "handwriting": 2.8, "montage": 2.6, "magazine": 2.2, "split": 2.0, "film": 2.4,
           "camcorder": 2.6, "cinematic": 2.2, "pop": 1.6, "impact": 1.5, "soft": 2.0, "typewriter": 2.2, "shorts": 1.5}
CHAPTER_T = {"card": 1.2, "number": 1.0, "bold": 0.8, "film": 1.4, "minimal": 1.8, "stamp": 1.5, "lowerthird": 1.4}


@functools.lru_cache(maxsize=4)
def scene(W: int, H: int) -> np.ndarray:
    """A small sunset landscape with a person - enough to judge text placement and colour."""
    yy = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    xx = np.linspace(0, 1, W, dtype=np.float32)[None, :]
    top = np.array([70, 120, 190], np.float32)
    mid = np.array([250, 180, 120], np.float32)
    sky = top * (1 - yy[..., None] ** 1.4) + mid * (yy[..., None] ** 1.4)
    img = np.broadcast_to(sky, (H, W, 3)).copy()
    sun = np.exp(-(((xx - 0.72) / 0.07) ** 2 + ((yy - 0.52) / 0.07 * H / W) ** 2))
    img += sun[..., None] * np.array([255, 220, 160], np.float32) * 0.9
    for k, (amp, base, col) in enumerate([(0.06, 0.58, (70, 80, 110)), (0.05, 0.66, (45, 70, 60)),
                                          (0.03, 0.76, (60, 110, 55))]):
        ridge = base + amp * np.sin(xx * (5 + 3 * k) + k) + amp * 0.5 * np.sin(xx * (17 + k))
        mask = (yy >= ridge).astype(np.float32)
        img = img * (1 - mask[..., None]) + mask[..., None] * np.array(col, np.float32)
    # a person
    px, py = int(W * 0.34), int(H * 0.8)
    cv2.ellipse(img, (px, py - int(H * 0.22)), (int(H * 0.035), int(H * 0.042)), 0, 0, 360, (225, 180, 150), -1)
    cv2.rectangle(img, (px - int(H * 0.05), py - int(H * 0.18)), (px + int(H * 0.05), py + int(H * 0.05)),
                  (200, 70, 60), -1)
    noise = np.random.default_rng(3).normal(0, 3, img.shape).astype(np.float32)
    return np.clip(cv2.GaussianBlur(img, (0, 0), 1.0) + noise, 0, 255).astype(np.uint8)


def _size(aspect: str) -> tuple[int, int]:
    return {"9:16": (270, 480), "1:1": (400, 400), "4:5": (360, 450)}.get(aspect, (480, 270))


def _encode(frame: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 86])
    return buf.tobytes()


@functools.lru_cache(maxsize=256)
def render_preview(kind: str, name: str, aspect: str = "16:9", style_name: str = "vlog") -> bytes | None:
    W, H = _size(aspect)
    try:
        style = get_style(style_name)
    except ValueError:
        style = get_style("vlog")
    base = scene(W, H).copy()
    tl = Timeline(W, H, 30, 4.0)
    if kind == "look":
        if name not in LOOKS:
            return None
        grade = dict(style.grade.__dict__)
        grade.update(LOOKS[name][2])
        lut = clip_lut({"luma": 0.45, "mean_rgb": [0.5, 0.45, 0.4]}, grade)
        frame = Look(grade, W, H).apply(cv2.LUT(base, lut), 0)
        return _encode(frame)
    frame = cv2.convertScaleAbs(base, alpha=0.72, beta=0)
    if kind == "intro":
        if name not in INTRO_STYLES:
            return None
        ev = TextEvent("title", 0.0, 3.4, "제주 여행", "2026. 9. 29", template=name,
                       extra={"ts": "2026-09-29T14:31:00", "date": "2026.09.29", "reveal": 0.4})
        t = INTRO_T.get(name, 2.0)
    elif kind == "chapter":
        if name not in CHAPTER_STYLES:
            return None
        ev = TextEvent("chapter", 0.0, 2.2 if name != "minimal" else 3.0, "DAY 2", "9월 30일 (화)", template=name,
                       extra={"index": 2})
        t = CHAPTER_T.get(name, 1.2)
    elif kind == "caption":
        if name not in CAPTION_PRESETS:
            return None
        story, _ = caption_preset(name)
        style.captions = story
        ev = TextEvent("story", 0.0, 3.0, "바람이 좋았던 날", template=style.name)
        t = 1.2
        frame = base.copy()
    elif kind == "outro":
        if name not in OUTRO_STYLES:
            return None
        ev = TextEvent("outro", 0.0, 3.0, "시청해주셔서 감사합니다" if name != "continue" else "다음 편에 계속",
                       "구독" if name == "subscribe" else "", template=name)
        t = 1.8
    elif kind == "style":
        if name not in STYLE_NAMES:
            return None
        style = get_style(name)
        grade = dict(style.grade.__dict__)
        lut = clip_lut({"luma": 0.45, "mean_rgb": [0.5, 0.45, 0.4]}, grade)
        frame = Look(grade, W, H).apply(cv2.LUT(base, lut), 0)
        ev = TextEvent("title", 0.0, 3.4, "제주 여행", "2026. 9. 29", template=style.intro,
                       extra={"ts": "2026-09-29T14:31:00", "date": "2026.09.29", "reveal": 0.4})
        t = INTRO_T.get(style.intro, 2.0)
        frame = cv2.convertScaleAbs(frame, alpha=0.8, beta=0)
    else:
        return None
    tl.texts = [ev]
    layer = TextLayer(tl, style, W, H, "ko")
    layer.draw(frame, t)
    return _encode(frame)
