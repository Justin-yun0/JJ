"""Emoji stickers and transition animations, the way popular vlogs decorate captions and cuts.

* Stickers: an emoji pops in next to a caption (or on a moment without one), matched to what is said
  or seen (food, sea, night, friends ...), bobbing gently and fading out.
* Transition animations: at some cuts a graphic plays over the change of shot: a colour swipe,
  a warm light leak, a sparkle burst or an emoji burst.

How much of each depends on the style and on how often top YouTube videos of the topic use emojis
in their titles (learned by the YouTube profile). Emoji images: Noto Color Emoji (SIL OFL 1.1).
"""
from __future__ import annotations

import functools
import math
import re

import cv2
import numpy as np

from ..timeline import TextEvent
from ..utils import ASSETS_DIR, ease_out_cubic

EMOJI_DIR = ASSETS_DIR / "emoji"
EMOJI = {
    "laugh": "😆", "love": "🥰", "smile": "😊", "rofl": "🤣", "hands": "🙌", "thumbs": "👍", "hearts": "💕",
    "yum": "😋", "noodle": "🍜", "sushi": "🍣", "coffee": "☕", "cake": "🍰", "beer": "🍺", "plate": "🍽️",
    "leaf": "🌿", "blossom": "🌸", "sun": "☀️", "rainbow": "🌈", "sparkles": "✨", "moon": "🌙", "star": "⭐",
    "city": "🌃", "plane": "✈️", "luggage": "🧳", "pin": "📍", "map": "🗺️", "wave": "🌊", "beach": "🏖️",
    "camera": "📸", "fire": "🔥", "hundred": "💯", "cool": "😎", "starstruck": "🤩", "eyes": "👀", "bang": "‼️",
    "party": "🎉", "heart": "❤️", "clap": "👏", "wow": "😮",
}
CATEGORY = {
    "food": ["yum", "noodle", "sushi", "cake", "plate"], "cafe": ["coffee", "cake", "sparkles"],
    "sea": ["wave", "beach", "sun"], "sky": ["sun", "rainbow", "sparkles"], "night": ["moon", "star", "city"],
    "nature": ["leaf", "blossom", "sparkles"], "travel": ["plane", "luggage", "pin", "map"],
    "people": ["laugh", "love", "smile", "hands", "hearts"], "photo": ["camera", "sparkles"],
    "fun": ["fire", "hundred", "cool", "starstruck", "eyes", "party", "clap", "wow", "bang"],
    "warm": ["heart", "hearts", "sparkles"],
}
KEYWORDS = [
    (r"맛|먹|음식|식당|라멘|라면|초밥|스시|고기|디저트|food|eat|yum", "food"), (r"카페|커피|라떼|cafe|coffee", "cafe"),
    (r"바다|해변|파도|beach|sea|ocean", "sea"), (r"하늘|노을|햇살|날씨|sky|sunset", "sky"),
    (r"밤|야경|별|night", "night"), (r"숲|꽃|산책|공원|초록|나무|flower|park|forest", "nature"),
    (r"여행|출발|공항|비행|도착|trip|travel|airport", "travel"), (r"사진|찰칵|포토|photo", "photo"),
    (r"친구|함께|웃|행복|가족|우리|friend|family|happy", "people"), (r"대박|최고|미쳤|레전드|실화|ㅋㅋ|wow|best", "fun"),
]
TAG_CATEGORY = [("people", "people"), ("night", "night"), ("sky", "sky"), ("nature", "nature"), ("warm", "warm")]
STICKER_RATE = {"viral": 0.9, "shorts": 0.8, "vlog": 0.55, "daily": 0.5, "travel": 0.55, "food": 0.6,
                "routine": 0.45, "camcorder": 0.35, "lofi": 0.3, "memories": 0.3, "cinematic": 0.0}
TFX_STYLE = {
    "viral": (0.7, ["shape", "burst", "sparkle"]), "shorts": (0.6, ["shape", "burst", "sparkle"]),
    "vlog": (0.4, ["sparkle", "leak", "shape"]), "daily": (0.35, ["leak", "sparkle"]),
    "travel": (0.4, ["leak", "shape", "sparkle"]), "food": (0.4, ["sparkle", "burst", "leak"]),
    "routine": (0.3, ["leak", "sparkle"]), "camcorder": (0.25, ["leak"]), "lofi": (0.25, ["leak"]),
    "memories": (0.3, ["leak", "sparkle"]), "cinematic": (0.2, ["leak"]),
}
PALETTE = {"viral": [(255, 214, 0), (255, 70, 110)], "shorts": [(255, 214, 0), (80, 200, 255)],
           "food": [(255, 170, 60), (255, 255, 255)], "travel": [(80, 190, 255), (255, 255, 255)]}
DEFAULT_PALETTE = [(255, 204, 51), (255, 255, 255)]


# --------------------------------------------------------------------------- drawing

@functools.lru_cache(maxsize=64)
def emoji_rgba(name: str) -> np.ndarray | None:
    """Premultiplied RGBA float32 image of an emoji, or None when the asset is missing."""
    path = EMOJI_DIR / f"{name}.png"
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED) if path.exists() else None
    if img is None or img.ndim != 3 or img.shape[2] != 4:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA).astype(np.float32)
    img[..., :3] *= img[..., 3:4] / 255.0
    return img


def _ease_back(u: float) -> float:
    u = min(1.0, max(0.0, u))
    c = 1.9
    return 1 + (c + 1) * (u - 1) ** 3 + c * (u - 1) ** 2


def paste(frame: np.ndarray, img: np.ndarray, cx: float, cy: float, scale: float, angle: float = 0.0,
          alpha: float = 1.0) -> None:
    """Blend a premultiplied RGBA sprite onto ``frame`` in place, scaled/rotated about its centre."""
    if scale <= 0.01 or alpha <= 0.01:
        return
    h, w = img.shape[:2]
    box = int(math.ceil(max(h, w) * scale * 1.45)) + 2
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    M[0, 2] += box / 2 - w / 2
    M[1, 2] += box / 2 - h / 2
    spr = cv2.warpAffine(img, M, (box, box), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    H, W = frame.shape[:2]
    x0, y0 = int(round(cx - box / 2)), int(round(cy - box / 2))
    fx0, fy0, fx1, fy1 = max(0, x0), max(0, y0), min(W, x0 + box), min(H, y0 + box)
    if fx1 <= fx0 or fy1 <= fy0:
        return
    s = spr[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0]
    a = s[..., 3:4] * (alpha / 255.0)
    roi = frame[fy0:fy1, fx0:fx1].astype(np.float32)
    frame[fy0:fy1, fx0:fx1] = np.clip(roi * (1 - a) + s[..., :3] * alpha, 0, 255).astype(np.uint8)


def draw_sticker(frame: np.ndarray, ev: TextEvent, t: float) -> None:
    ex = ev.extra
    img = emoji_rgba(str(ex.get("emoji", "")))
    if img is None:
        return
    H, W = frame.shape[:2]
    u, dur = t - ev.start, max(0.1, ev.end - ev.start)
    out = min(1.0, max(0.0, (ev.end - t) / 0.25))
    seed = float(ex.get("seed", 0)) % 6.28
    x, y = float(ex.get("x", 0.85)) * W, float(ex.get("y", 0.22)) * H
    anim = ex.get("anim", "pop")
    ang = 0.0
    if anim == "float":
        y -= (u / dur) * 0.05 * H
        ang = 5 * math.sin(2 * math.pi * 0.5 * u + seed)
    elif anim == "wobble":
        ang = 16 * math.sin(2 * math.pi * 2.2 * u) * max(0.0, 1 - u / 1.2) + 4 * math.sin(u + seed)
    else:
        ang = 7 * math.sin(2 * math.pi * 0.6 * u + seed)
        y += math.sin(2 * math.pi * 0.9 * u) * 0.006 * H
    size = float(ex.get("size", 0.13)) * min(W, H)
    scale = size / max(img.shape[:2]) * max(0.0, _ease_back(u / 0.35)) * (0.85 + 0.15 * out)
    paste(frame, img, x, y, scale, ang, out)


def _fx_shape(frame, p, f, pal):
    H, W = frame.shape[:2]
    slant = 0.3 * W
    flip = int(f.get("seed", 0)) % 2 == 1
    for col, lag, width in ((pal[0], 0.0, 0.42), (pal[1], 0.14, 0.26)):
        q = min(1.0, max(0.0, (p - lag) / (1 - lag)))
        x = -1.0 * W + q * 2.45 * W
        pts = np.array([[x, 0], [x + width * W, 0], [x + width * W - slant, H], [x - slant, H]], np.float32)
        if flip:
            pts[:, 0] = W - pts[:, 0]
        cv2.fillPoly(frame, [pts.astype(np.int32)], tuple(int(c) for c in col), lineType=cv2.LINE_AA)
    return frame


@functools.lru_cache(maxsize=32)
def _leak_mask(w: int, h: int, cx: float, cy: float) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = ((xx / w - cx) ** 2 * 1.2 + (yy / h - cy) ** 2) / 0.22
    return np.exp(-d).astype(np.float32)


def _fx_leak(frame, p, f, pal):
    H, W = frame.shape[:2]
    rng = np.random.default_rng(int(f.get("seed", 0)))
    cx, cy = float(rng.choice([0.08, 0.92])), float(rng.uniform(0.15, 0.6))
    k = math.sin(math.pi * p) ** 1.4 * 0.8
    m = _leak_mask(max(8, W // 8), max(8, H // 8), round(cx + 0.25 * (p - 0.5) * (1 if cx < 0.5 else -1), 2),
                   round(cy, 2))
    warm = np.array([255, 150, 60], np.float32)
    layer = np.clip(m[..., None] * warm * k, 0, 255).astype(np.uint8)
    return cv2.add(frame, cv2.resize(layer, (W, H), interpolation=cv2.INTER_LINEAR))


def _fx_sparkle(frame, p, f, pal):
    H, W = frame.shape[:2]
    rng = np.random.default_rng(int(f.get("seed", 0)))
    n, side = 16, min(W, H)
    cx, cy = rng.uniform(0.3, 0.7) * W, rng.uniform(0.3, 0.6) * H
    ang, dist = rng.uniform(0, 2 * math.pi, n), rng.uniform(0.2, 0.55, n) * side
    size = rng.uniform(0.015, 0.035, n) * side
    e, fade = ease_out_cubic(p), (1 - p) ** 0.6
    for i in range(n):
        x, y = cx + math.cos(ang[i]) * dist[i] * e, cy + math.sin(ang[i]) * dist[i] * e
        s = size[i] * fade * (0.5 + 0.5 * math.sin(math.pi * min(1.0, p * 1.4)))
        if s < 1.5:
            continue
        t = s * 0.28
        pts = np.array([[x, y - s], [x + t, y - t], [x + s, y], [x + t, y + t], [x, y + s], [x - t, y + t],
                        [x - s, y], [x - t, y - t]], np.int32)
        col = (255, 255, 255) if i % 3 else tuple(int(c) for c in pal[0])
        cv2.fillPoly(frame, [pts], col, lineType=cv2.LINE_AA)
    return frame


def _fx_burst(frame, p, f, pal):
    H, W = frame.shape[:2]
    names = [n for n in (f.get("emojis") or ["sparkles", "party", "fire"]) if emoji_rgba(n) is not None]
    if not names:
        return _fx_sparkle(frame, p, f, pal)
    if not frame.flags.writeable:
        frame = frame.copy()
    rng = np.random.default_rng(int(f.get("seed", 0)))
    side = min(W, H)
    for k in range(5):
        img = emoji_rgba(names[k % len(names)])
        x, y = rng.uniform(0.12, 0.88) * W, rng.uniform(0.18, 0.82) * H
        u = (p - k * 0.07) / 0.55
        if u <= 0:
            continue
        a = min(1.0, max(0.0, (1 - p) / 0.3))
        scale = 0.11 * side / max(img.shape[:2]) * _ease_back(u)
        paste(frame, img, x, y - 0.04 * H * p, scale, rng.uniform(-18, 18), a)
    return frame


TFX_DRAW = {"shape": _fx_shape, "leak": _fx_leak, "sparkle": _fx_sparkle, "burst": _fx_burst}


class TransitionFx:
    """Plays the planned transition animations (``tl.meta['tfx']``) over the composited frame."""

    def __init__(self, tl):
        self.fx = [f for f in (tl.meta.get("tfx") or []) if f.get("kind") in TFX_DRAW]
        self.pal = [tuple(c) for c in (tl.meta.get("tfx_palette") or DEFAULT_PALETTE)]

    def draw(self, frame: np.ndarray, t: float) -> np.ndarray:
        for f in self.fx:
            if f["start"] <= t < f["end"]:
                if not frame.flags.writeable:
                    frame = frame.copy()
                p = (t - f["start"]) / max(1e-3, f["end"] - f["start"])
                frame = TFX_DRAW[f["kind"]](frame, p, f, self.pal)
        return frame


# --------------------------------------------------------------------------- planning

def _category(text: str, item, topic: str, style_name: str) -> str:
    for pat, cat in KEYWORDS:
        if text and re.search(pat, text, re.I):
            return cat
    tags = list(getattr(item, "tags", []) or [])
    for tag, cat in TAG_CATEGORY:
        if tag in tags:
            return cat
    for pat, cat in KEYWORDS:
        if topic and re.search(pat, topic, re.I):
            return cat
    return "fun" if style_name in ("viral", "shorts") else "warm"


def plan_fx(tl, items, style_name: str, settings, hints=None, seed: int = 0) -> list[str]:
    """Add emoji sticker events and transition animations to the timeline. Returns editing notes."""
    rng = np.random.default_rng(seed)
    by_id = {i.id: i for i in items}
    emoji_rate = getattr(hints, "emoji_rate", None) if hints is not None else None
    mult = 1.0 if emoji_rate is None else float(np.clip(0.6 + emoji_rate * 1.6, 0.6, 1.5))
    topic = f"{getattr(settings, 'youtube_topic', '') or ''} {getattr(settings, 'request', '') or ''}"
    portrait = tl.height > tl.width
    notes = []
    # ---- stickers
    want = getattr(settings, "stickers", None)
    rate = 0.0 if want is False else STICKER_RATE.get(style_name, 0.45) * mult
    if want is True:
        rate = max(rate, 0.75)
    if rate > 0 and emoji_rgba("laugh") is not None:
        busy = [(e.start - 0.3, e.end + 0.3) for e in tl.texts
                if e.kind in ("title", "chapter", "hook", "outro", "endscreen", "badge")]
        spots = [(0.84, 0.22), (0.16, 0.22)] if not portrait else [(0.78, 0.3), (0.22, 0.3)]
        size = 0.16 if style_name in ("viral", "shorts") else 0.13
        anims = ["wobble", "pop"] if style_name in ("viral", "shorts") else ["pop", "float"]
        placed: list[tuple[float, float]] = []

        def clip_item(t):
            c = next((c for c in tl.clips if c.start <= t < c.end), None)
            return by_id.get(getattr(c, "item_id", None)) if c is not None else None

        def add(a, b, text):
            if b - a < 1.0 or any(not (b <= s or a >= e) for s, e in busy) or any(abs(a - s) < 2.5 for s, _ in placed):
                return
            names = CATEGORY[_category(text, clip_item(a), topic, style_name)]
            k = len(placed)
            x, y = spots[k % 2]
            tl.texts.append(TextEvent("sticker", a, b, "", extra={
                "emoji": names[int(rng.integers(len(names)))], "x": x + float(rng.uniform(-0.03, 0.03)),
                "y": y + float(rng.uniform(-0.03, 0.04)), "size": size, "anim": anims[k % len(anims)],
                "seed": int(rng.integers(1000))}))
            placed.append((a, b))

        for ev in sorted([e for e in tl.texts if e.kind in ("story", "speech")], key=lambda e: e.start):
            if rng.random() < rate:
                add(ev.start + 0.15, min(ev.end, ev.start + 2.6), ev.text)
        limit = max(2, int(tl.duration / (4.5 if rate >= 0.75 else 7)))
        lively = ("people", "night", "sky", "nature") + (("warm", "fun") if rate >= 0.75 else ())
        for c in sorted(tl.clips, key=lambda c: c.start):
            if len(placed) >= limit:
                break
            it = by_id.get(getattr(c, "item_id", None))
            if it is None or c.end - c.start < 1.4 or rng.random() > rate * 0.6:
                continue
            if _category("", it, "", style_name) in lively:
                a = max(c.start, getattr(c, "body_start", c.start)) + 0.3
                add(a, min(c.end - 0.1, a + 1.8), "")
        if placed:
            notes.append(f"이모지 스티커 {len(placed)}개")
    # ---- transition animations
    want_t = getattr(settings, "transition_fx", None)
    trate, kinds = TFX_STYLE.get(style_name, (0.35, ["leak", "sparkle"]))
    kinds = list(kinds)
    if want_t is True:
        trate = max(trate, 0.7)
        kinds = kinds + [k for k in ("shape", "sparkle") if k not in kinds]
    if (emoji_rate or 0) >= 0.3 and "burst" not in kinds and style_name != "cinematic":
        kinds.append("burst")
    fx = []
    clip_item = {c.id: by_id.get(getattr(c, "item_id", None)) for c in tl.clips}
    if want_t is not False:
        off = int(rng.integers(len(kinds)))
        # every change of shot is a candidate: blended transitions and hard cuts on the beat
        cuts = [(tr.start + tr.duration / 2, max(0.3, tr.duration / 2 + 0.1), getattr(tr, "b", None))
                for tr in tl.transitions]
        blended = [m for m, _, _ in cuts]
        for c in tl.clips:
            if all(abs(c.start - m) > 0.5 for m in blended):
                cuts.append((c.start, 0.3, c.id))
        last = -9.0
        for mid, half, cid in sorted(cuts, key=lambda x: x[0]):
            if mid < 1.2 or mid > tl.duration - 1.5 or mid - last < 2.5 or rng.random() >= trate:
                continue
            last = mid
            kind = kinds[(off + len(fx)) % len(kinds)]
            cats = CATEGORY[_category("", clip_item.get(cid), topic, style_name)]
            fx.append({"start": mid - half, "end": mid + half, "kind": kind, "seed": int(rng.integers(1 << 30)),
                       "emojis": list(rng.choice(cats + ["sparkles"], size=3))})
    tl.meta["tfx"] = fx
    tl.meta["tfx_palette"] = [list(c) for c in PALETTE.get(style_name, DEFAULT_PALETTE)]
    if fx:
        notes.append(f"전환 애니메이션 {len(fx)}회")
    return notes


# --------------------------------------------------------------------------- captions

EDITABLE = ("title", "hook", "chapter", "story", "speech", "outro")
VARIETY = {"viral": 2, "shorts": 2, "lofi": 0, "memories": 0, "cinematic": 0}


def vary_captions(tl, style_name: str, settings=None, seed: int = 0) -> int:
    """Give each story caption its own look like edited vlogs do: position (bottom / left / top / right),
    entrance animation, size, one emphasised word, and for lively styles a box or a slight tilt.
    Spoken-word subtitles keep one steady look for readability."""
    want = getattr(settings, "caption_variety", None) if settings is not None else None
    if want is False:
        return 0
    level = 2 if want is True else VARIETY.get(style_name, 1)
    rng = np.random.default_rng(seed + 17)
    portrait = tl.height > tl.width
    poses = ["bottom", "top"] if portrait else ["bottom", "left", "top"] + (["right"] if level >= 2 else [])
    if level == 0:
        poses = ["bottom", "left"] if not portrait else ["bottom"]
    anims = [["fade", "rise"], ["pop", "slide", "rise", "typewriter"], ["pop", "slide", "typewriter", "pop"]][level]
    order = [str(x) for x in rng.permutation(poses)]
    n = 0
    for e in sorted((e for e in tl.texts if e.kind == "story"), key=lambda e: e.start):
        v = {"pos": order[n % len(order)], "anim": str(rng.choice(anims)),
             "scale": float(rng.uniform(0.92, 1.12 if level < 2 else 1.3))}
        words = e.text.split()
        if len(words) >= 2 and level > 0 and rng.random() < (0.4 if level < 2 else 0.75):
            v["emph"] = int(rng.integers(len(words)))
        if level >= 2:
            if rng.random() < 0.35:
                v["box"] = [0, 0, 0, 170]
            v["tilt"] = float(rng.uniform(-4, 4))
        e.extra = {**(e.extra or {}), **v}
        n += 1
    return n


def apply_caption_edits(tl, edits: dict) -> int:
    """Captions the creator rewrote (key "kind:start" -> new text; empty text removes the caption)."""
    if not edits:
        return 0
    n, keep = 0, []
    for e in tl.texts:
        k = f"{e.kind}:{e.start:.2f}"
        if e.kind in EDITABLE and k in edits:
            n += 1
            new = str(edits[k]).strip()
            if not new:
                continue
            if new != e.text:
                e.text, e.words = new, []
        keep.append(e)
    tl.texts = keep
    return n
