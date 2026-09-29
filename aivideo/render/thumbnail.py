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
