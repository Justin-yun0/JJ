"""High-CTR YouTube thumbnail: best frame, punchy grade, big outlined text opposite the subject."""
from __future__ import annotations

import cv2
import numpy as np

from ..media import MediaItem
from ..styles import Style
from .grade import Look, clip_lut
from .sources import _crop_box
from .text import blit, render_text


def _portrait_text(frame: np.ndarray, text: str, style: Style, out_path: str) -> str:
    """Vertical covers (Shorts/Reels/feed): big centred title in the upper third over a top gradient."""
    H, W = frame.shape[:2]
    grad = np.linspace(0.6, 0.0, int(H * 0.5), dtype=np.float32)
    mask = np.zeros(H, np.float32)
    mask[: len(grad)] = grad
    frame = (frame.astype(np.float32) * (1 - mask[:, None, None])).astype(np.uint8)
    size_px = int(W * 0.13)
    words = text.split()
    timg = render_text(text, "blackhan", size_px, (255, 255, 255), int(size_px * 0.1), (0, 0, 0), 0.7, None,
                       int(W * 0.86), "center", 0.0, 0.02, (len(words) - 1,) if len(words) > 1 else (),
                       tuple(style.accent) if style.accent else (255, 214, 0), 3)
    scale = min(1.0, (W * 0.88) / timg.shape[1], (H * 0.3) / timg.shape[0])
    if scale < 1:
        timg = cv2.resize(timg, (int(timg.shape[1] * scale), int(timg.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    blit(frame, timg, W / 2, H * 0.24)
    cv2.imwrite(out_path, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    return out_path


THUMB_SIZES = {"16:9": (1280, 720), "9:16": (1080, 1920), "1:1": (1080, 1080), "4:5": (1080, 1350)}


def make_thumbnail(item: MediaItem, text: str, style: Style, out_path: str, size=(1280, 720)) -> str:
    W, H = size
    img = item.thumb(1600) if item.kind == "video" else None
    if img is None:
        from ..media import load_image

        img = load_image(item.path, max_side=2400)
    ih, iw = img.shape[:2]
    x, y, cw, ch = _crop_box(iw, ih, W / H, item.focus, item.subject)
    crop = img[y:y + ch, x:x + cw]
    frame = cv2.resize(crop, (W, H), interpolation=cv2.INTER_AREA if cw > W else cv2.INTER_CUBIC)
    grade = dict(style.grade.__dict__)
    grade.update(contrast=max(0.18, grade.get("contrast", 0)), saturation=max(1.25, grade.get("saturation", 1)),
                 grain=0.0, letterbox=0.0, vignette=0.3)
    lut = clip_lut({"luma": item.luma_median, "mean_rgb": list(item.mean_rgb)}, grade)
    frame = cv2.LUT(frame, lut)
    frame = Look(grade, W, H).apply(frame, 0)
    if text and H > W * 1.05:
        return _portrait_text(frame, text, style, out_path)
    if text:
        # text goes on the side away from the subject, over a soft dark gradient
        fx = (item.focus[0] * iw - x) / max(1, cw)
        left = fx >= 0.5
        grad = np.linspace(0.62, 0.0, W // 2, dtype=np.float32)
        mask = np.zeros(W, np.float32)
        if left:
            mask[: W // 2] = grad
        else:
            mask[W - W // 2:] = grad[::-1]
        frame = (frame.astype(np.float32) * (1 - mask[None, :, None])).astype(np.uint8)
        size_px = int(H * 0.16)
        timg = render_text(text, "blackhan", size_px, (255, 255, 255), int(size_px * 0.1), (0, 0, 0), 0.7, None,
                           int(W * 0.55), "center", 0.0, 0.02, (len(text.split()) - 1,) if len(text.split()) > 1 else (),
                           tuple(style.accent) if style.accent else (255, 214, 0), 3)
        scale = min(1.0, (W * 0.56) / timg.shape[1], (H * 0.8) / timg.shape[0])
        if scale < 1:
            timg = cv2.resize(timg, (int(timg.shape[1] * scale), int(timg.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        cx = W * (0.29 if left else 0.71)
        blit(frame, timg, cx, H * 0.5)
    cv2.imwrite(out_path, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    return out_path


def _base_frame(item: MediaItem, style: Style, W: int, H: int, punch: bool = True) -> np.ndarray:
    img = item.thumb(1600) if item.kind == "video" else None
    if img is None:
        from ..media import load_image

        img = load_image(item.path, max_side=2400)
    ih, iw = img.shape[:2]
    x, y, cw, ch = _crop_box(iw, ih, W / H, item.focus, item.subject)
    frame = cv2.resize(img[y:y + ch, x:x + cw], (W, H), interpolation=cv2.INTER_AREA if cw > W else cv2.INTER_CUBIC)
    grade = dict(style.grade.__dict__)
    if punch:
        grade.update(contrast=max(0.18, grade.get("contrast", 0)), saturation=max(1.2, grade.get("saturation", 1)),
                     grain=0.0, letterbox=0.0, vignette=0.25, camcorder=0.0, halation=0.0)
    lut = clip_lut({"luma": item.luma_median, "mean_rgb": list(item.mean_rgb)}, grade)
    return Look(grade, W, H).apply(cv2.LUT(frame, lut), 0)


def _band_text(frame: np.ndarray, text: str, style: Style, band: str) -> np.ndarray:
    """Korean-YouTube style: huge yellow/white words with a thick outline in the top or bottom band."""
    H, W = frame.shape[:2]
    top = band == "top"
    grad = np.linspace(0.7, 0.0, int(H * 0.45), dtype=np.float32)
    mask = np.zeros(H, np.float32)
    if top:
        mask[: len(grad)] = grad
    else:
        mask[H - len(grad):] = grad[::-1]
    frame = (frame.astype(np.float32) * (1 - mask[:, None, None])).astype(np.uint8)
    size_px = int(min(W, H) * (0.17 if W >= H else 0.12))
    words = text.split()
    timg = render_text(text, "blackhan", size_px, (255, 255, 255), int(size_px * 0.12), (0, 0, 0), 0.8, None,
                       int(W * 0.9), "center", 0.0, 0.0, tuple(range(len(words) // 2, len(words))) if len(words) > 1 else (),
                       (255, 221, 0), 2)
    scale = min(1.0, (W * 0.92) / timg.shape[1], (H * 0.4) / timg.shape[0])
    if scale < 1:
        timg = cv2.resize(timg, (int(timg.shape[1] * scale), int(timg.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    cy = H * 0.23 if top else H * 0.78
    blit(frame, timg, W / 2, cy)
    return frame


def _collage_cover(items: list[MediaItem], text: str, style: Style, W: int, H: int) -> np.ndarray:
    from .sources import collage_layout

    n = len(items)
    frame = np.full((H, W, 3), 245, np.uint8)
    for it, (x, y, w, h) in zip(items, collage_layout(W, H, n, portrait=W >= H)):
        x, y, w, h = int(x), int(y), int(w), int(h)
        cell = _base_frame(it, style, max(2, w), max(2, h))
        frame[y:y + h, x:x + w] = cell
    # title on a solid accent band across the middle
    size_px = int(min(W, H) * (0.12 if W >= H else 0.09))
    timg = render_text(text, "blackhan", size_px, (20, 20, 20), 0, (0, 0, 0), 0.0, tuple(style.accent) + (245,),
                       int(W * 0.86), "center", 0.0, 0.0, (), (255, 255, 255), 2, 0.0, 0.35)
    scale = min(1.0, (W * 0.9) / timg.shape[1], (H * 0.35) / timg.shape[0])
    if scale < 1:
        timg = cv2.resize(timg, (int(timg.shape[1] * scale), int(timg.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    blit(frame, timg, W / 2, H / 2)
    return frame


def make_thumbnails(items: list[MediaItem], main_item: MediaItem, text: str, style: Style, stem: str,
                    size=(1280, 720), text_band: str | None = None) -> list[str]:
    """Three thumbnail options: side text (main), a bold text band, and a photo collage cover."""
    W, H = size
    paths = [make_thumbnail(main_item, text, style, stem + "_thumbnail.jpg", size=size)]
    ranked = sorted([i for i in items if i.id != main_item.id], key=lambda i: -(i.score + (0.2 if i.faces else 0)))
    try:
        second = ranked[0] if ranked else main_item
        band = text_band if text_band in ("top", "bottom") else ("bottom" if second.focus[1] < 0.5 else "top")
        frame = _band_text(_base_frame(second, style, W, H), text, style, band)
        p = stem + "_thumbnail_2.jpg"
        cv2.imwrite(p, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
        paths.append(p)
    except Exception:
        pass
    try:
        picks = [main_item] + ranked[: (2 if W >= H else 1)]
        if len(picks) >= 2:
            frame = _collage_cover(picks, text, style, W, H)
            p = stem + "_thumbnail_3.jpg"
            cv2.imwrite(p, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
            paths.append(p)
    except Exception:
        pass
    return paths
