"""Clip sources: turn a photo or a video segment into output frames with smooth camera motion.

Photos are pre-rendered once into a "canvas" (smart crop / panorama strip / blurred-fill
composite, colour-corrected) sized so the Ken Burns warp never upsamples more than needed and
never aliases: the per-frame work is a single sub-pixel ``warpAffine``.
"""
from __future__ import annotations

import functools
import math

import cv2
import numpy as np
from PIL import Image

from .. import ffmpeg
from ..media import load_image
from ..timeline import Clip
from ..utils import EASINGS, ease_in_out_sine, ease_out_cubic, lerp
from .grade import apply_lut


def _even(x: float) -> int:
    return max(2, int(round(x / 2)) * 2)


def _crop_box(iw: int, ih: int, aspect: float, focus, subject) -> tuple[int, int, int, int]:
    """Largest crop of the given aspect, centred on the focus but keeping the subject inside if possible."""
    if iw / ih > aspect:
        ch, cw = ih, ih * aspect
    else:
        cw, ch = iw, iw / aspect
    fx, fy = focus[0] * iw, focus[1] * ih
    sx0, sy0, sx1, sy1 = subject[0] * iw, subject[1] * ih, subject[2] * iw, subject[3] * ih
    x = fx - cw / 2
    y = fy - ch * 0.45  # keep a little more headroom than footroom
    # pull the window so the subject box fits when it can
    if sx1 - sx0 <= cw:
        x = min(max(x, sx1 - cw), sx0)
    if sy1 - sy0 <= ch:
        y = min(max(y, sy1 - ch), sy0)
    x = float(np.clip(x, 0, iw - cw))
    y = float(np.clip(y, 0, ih - ch))
    return int(round(x)), int(round(y)), int(round(cw)), int(round(ch))


def _blur_fill(fg: np.ndarray, W: int, H: int, dim: float = 0.55) -> np.ndarray:
    """Foreground contained in a WxH canvas over a blurred, dimmed copy of itself."""
    fh, fw = fg.shape[:2]
    s = min(W / fw, H / fh)
    nw, nh = max(2, int(fw * s)), max(2, int(fh * s))
    # background: cover-crop the image, tiny resize, blur, scale up
    x, y, cw, ch = _crop_box(fw, fh, W / H, (0.5, 0.5), (0, 0, 1, 1))
    bg_src = fg[y:y + ch, x:x + cw]
    small = cv2.resize(bg_src, (max(4, W // 24), max(4, H // 24)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 1.6)
    bg = cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)
    bg = cv2.convertScaleAbs(bg, alpha=dim, beta=0)
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    fgr = cv2.resize(fg, (nw, nh), interpolation=interp)
    x0, y0 = (W - nw) // 2, (H - nh) // 2
    # soft shadow around the foreground (constant per layout -> cached)
    bg = cv2.multiply(bg, _shadow_mask(W, H, nw, nh, fg.shape[2]), scale=1 / 255.0)
    bg[y0:y0 + nh, x0:x0 + nw] = fgr
    return bg


@functools.lru_cache(maxsize=16)
def _shadow_mask(W: int, H: int, nw: int, nh: int, channels: int = 3) -> np.ndarray:
    x0, y0 = (W - nw) // 2, (H - nh) // 2
    mask = np.zeros((H, W), np.float32)
    mask[y0:y0 + nh, x0:x0 + nw] = 1
    shadow = cv2.GaussianBlur(mask, (0, 0), max(3, min(W, H) * 0.018))
    m = np.clip((1 - 0.45 * shadow) * 255, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(np.repeat(m[..., None], channels, axis=2))


def _rgba(img: np.ndarray) -> np.ndarray:
    return img if img.shape[2] == 4 else cv2.cvtColor(img, cv2.COLOR_RGB2RGBA)


def _rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGBA2RGB) if img.shape[2] == 4 else img


def _sharpen(img: np.ndarray, amount: float = 0.35) -> np.ndarray:
    blur = cv2.GaussianBlur(img, (0, 0), 1.2)
    return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)


def _soft_blur(img: np.ndarray, amount: float) -> np.ndarray:
    if amount < 0.02:
        return img
    h, w = img.shape[:2]
    f = 1 + 20 * amount
    small = cv2.resize(img, (max(2, int(w / f)), max(2, int(h / f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


class Source:
    """Common motion model. Subclasses provide ``canvas_at(t_local)`` and base view size."""

    def __init__(self, clip: Clip, W: int, H: int, fps: int):
        self.clip, self.W, self.H, self.fps = clip, W, H, fps
        m = clip.motion
        self.zmax = max(m.z0, m.z1) * (1 + max(0.0, m.punch))
        self.duration = max(1e-3, clip.end - clip.start)
        self.ease = EASINGS.get(m.ease, EASINGS["smooth"])
        rng = np.random.default_rng(clip.id * 7919 + 13)
        # handheld shake: a few incommensurate slow sines per axis, like a hand holding a camera
        self._shake = [(float(rng.uniform(0.35, 1.9)), float(rng.uniform(0, 6.28)), float(rng.uniform(0.4, 1.0)))
                       for _ in range(6)]

    def view(self, t_local: float):
        m = self.clip.motion
        u = t_local / self.duration
        e = self.ease(u)
        z = lerp(m.z0, m.z1, e)
        if m.punch:
            z *= 1 + m.punch * (1 - ease_out_cubic(min(1.0, t_local / max(1e-3, m.punch_time))))
        cx, cy = lerp(m.x0, m.x1, e), lerp(m.y0, m.y1, e)
        if m.shake:
            t_abs = self.clip.start + t_local
            sx = sum(a * math.sin(2 * math.pi * f * t_abs + ph) for f, ph, a in self._shake[:3]) / 2.0
            sy = sum(a * math.sin(2 * math.pi * f * t_abs + ph) for f, ph, a in self._shake[3:]) / 2.0
            cx += sx * m.shake
            cy += sy * m.shake * 0.8
        return z, cx, cy

    def warp(self, canvas: np.ndarray, base_w: float, base_h: float, t_local: float) -> np.ndarray:
        """Sub-pixel Ken Burns camera over ``canvas``; returns a new RGB frame.

        Canvases are kept as RGBA: OpenCV's 4-channel warp is vectorised and ~2.5x faster than the
        3-channel one, which makes this the cheapest step it can be (it runs on every frame)."""
        z, cx, cy = self.view(t_local)
        Ch, Cw = canvas.shape[:2]
        vw, vh = base_w / z, base_h / z
        px = float(np.clip(cx * Cw, vw / 2, Cw - vw / 2)) if Cw > vw else Cw / 2
        py = float(np.clip(cy * Ch, vh / 2, Ch - vh / 2)) if Ch > vh else Ch / 2
        s = self.W / vw
        if abs(s - 1.0) < 1e-4 and abs(px - Cw / 2) < 0.01 and abs(py - Ch / 2) < 0.01 and Cw == self.W and Ch == self.H:
            return canvas.copy() if canvas.shape[2] == 3 else _rgb(canvas)
        M = np.float32([[s, 0, self.W / 2 - s * px], [0, s, self.H / 2 - s * py]])
        interp = cv2.INTER_LINEAR if s >= 0.75 else cv2.INTER_AREA
        return _rgb(cv2.warpAffine(_rgba(canvas), M, (self.W, self.H), flags=interp, borderMode=cv2.BORDER_REPLICATE))

    def post(self, frame: np.ndarray, t_local: float) -> np.ndarray:
        ofrom = self.clip.effects.get("outro_from")
        if ofrom is not None:
            t_abs = self.clip.start + t_local
            if t_abs >= ofrom:
                k = ease_in_out_sine(min(1.0, (t_abs - ofrom) / 1.1))
                frame = _soft_blur(frame, 0.55 * k)
                frame = cv2.convertScaleAbs(frame, alpha=1 - 0.5 * k, beta=0)
        return frame

    def close(self):
        pass


class ImageSource(Source):
    def __init__(self, clip: Clip, W: int, H: int, fps: int, lut: np.ndarray | None):
        super().__init__(clip, W, H, fps)
        S = self.zmax * 1.01
        iw, ih = clip.src_size
        aspect = W / H
        # decode just enough pixels (JPEG draft mode makes big photos fast)
        with Image.open(clip.path) as probe_img:
            raw_w, raw_h = probe_img.size
        longest = max(iw, ih)
        if clip.fit == "cover":
            _, _, cw, ch = _crop_box(iw, ih, aspect, clip.focus, clip.subject)
            need = W * S / max(1, cw) * longest
        elif clip.fit == "pan":
            need = H * S / ih * longest
        else:
            need = max(W, H) * S * 1.1 / longest * longest
        img = load_image(clip.path, max_side=int(min(max(raw_w, raw_h), need * 1.15) + 8))
        ih2, iw2 = img.shape[:2]
        if clip.fit == "cover":
            x, y, cw, ch = _crop_box(iw2, ih2, aspect, clip.focus, clip.subject)
            crop = img[y:y + ch, x:x + cw]
            cwid, chei = _even(W * S), _even(H * S)
            interp = cv2.INTER_AREA if cw > cwid else cv2.INTER_CUBIC
            canvas = cv2.resize(crop, (cwid, chei), interpolation=interp)
            self.base = (cwid, chei)
        elif clip.fit == "pan":
            strip_aspect = min(iw2 / ih2, aspect * 2.4)
            x, y, cw, ch = _crop_box(iw2, ih2, strip_aspect, clip.focus, clip.subject)
            crop = img[y:y + ch, x:x + cw]
            chei = _even(H * S)
            cwid = _even(chei * strip_aspect)
            interp = cv2.INTER_AREA if ch > chei else cv2.INTER_CUBIC
            canvas = cv2.resize(crop, (cwid, chei), interpolation=interp)
            self.base = (chei * aspect, chei)
        else:  # blur fill
            cwid, chei = _even(W * S), _even(H * S)
            canvas = _blur_fill(img, cwid, chei)
            self.base = (cwid, chei)
        if max(canvas.shape[:2]) >= 720:
            canvas = _sharpen(canvas, 0.25)
        if lut is not None:
            canvas = apply_lut(canvas, lut)
        dark = float(clip.effects.get("darken", 0.0) or 0.0)
        blur = float(clip.effects.get("blur", 0.0) or 0.0)
        if blur:
            canvas = _soft_blur(canvas, blur * 0.6)
        if dark:
            canvas = cv2.convertScaleAbs(canvas, alpha=1 - dark, beta=0)
        self.canvas = _rgba(np.ascontiguousarray(canvas))

    def frame(self, t_local: float) -> np.ndarray:
        out = self.warp(self.canvas, self.base[0], self.base[1], t_local)
        return self.post(out, t_local)


class VideoSource(Source):
    def __init__(self, clip: Clip, W: int, H: int, fps: int, lut: np.ndarray | None):
        super().__init__(clip, W, H, fps)
        self.lut = lut
        self.reader: ffmpeg.FrameReader | None = None
        self.t0 = 0.0
        S = self.zmax * 1.005
        iw, ih = clip.src_size
        aspect = W / H
        self.S = S
        if clip.fit == "blur":
            self.cw, self.ch = _even(W * S), _even(H * S)
            s = min(self.cw / iw, self.ch / ih)
            self.dec = (_even(iw * s), _even(ih * s))
            self.crop = None
        else:
            x, y, cw, ch = _crop_box(iw, ih, aspect, clip.focus, clip.subject)
            self.crop = (x, y, cw, ch)
            self.dec = (_even(W * S), _even(H * S))
            self.cw, self.ch = self.dec
        self.base = (self.cw, self.ch)
        self.dark = float(clip.effects.get("darken", 0.0) or 0.0)
        self.blur = float(clip.effects.get("blur", 0.0) or 0.0)

    def _open(self, t_local: float):
        c = self.clip
        self.t0 = t_local
        remaining = max(0.1, self.duration - t_local)
        self.reader = ffmpeg.FrameReader(c.path, c.src_start + t_local * c.speed, self.fps, self.dec[0], self.dec[1],
                                         crop=self.crop, speed=c.speed, duration=remaining, pix_fmt="rgba")

    def frame(self, t_local: float) -> np.ndarray:
        if self.reader is None:
            self._open(t_local)
        k = int(round((t_local - self.t0) * self.fps))
        raw = self.reader.frame(max(0, k))
        if self.clip.fit == "blur":
            canvas = _blur_fill(raw, self.cw, self.ch)
        else:
            canvas = raw
        out = self.warp(canvas, self.base[0], self.base[1], t_local)
        if self.lut is not None:   # per-pixel, so grading the output-sized frame looks the same and costs less
            out = cv2.LUT(out, self.lut, dst=out)
        if self.blur:
            out = _soft_blur(out, self.blur * 0.6)
        if self.dark:
            out = cv2.convertScaleAbs(out, alpha=1 - self.dark, beta=0)
        return self.post(out, t_local)

    def close(self):
        if self.reader is not None:
            self.reader.close()
            self.reader = None


def collage_layout(W: int, H: int, n: int, portrait: bool) -> list[tuple[float, float, float, float]]:
    """Cell rectangles (x, y, w, h) in pixels for 2-4 images, with thin gutters."""
    g = max(2.0, min(W, H) * 0.012)
    wide = W / H >= 1.2
    tall = H / W >= 1.2
    cells: list[tuple[float, float, float, float]] = []
    if n == 2 and (wide or not tall and portrait):
        cw = (W - 3 * g) / 2
        cells = [(g, g, cw, H - 2 * g), (2 * g + cw, g, cw, H - 2 * g)]
    elif n == 2:
        ch = (H - 3 * g) / 2
        cells = [(g, g, W - 2 * g, ch), (g, 2 * g + ch, W - 2 * g, ch)]
    elif n == 3 and wide:
        cw = (W - 4 * g) / 3
        cells = [(g + k * (cw + g), g, cw, H - 2 * g) for k in range(3)]
    elif n == 3 and tall:
        ch = (H - 4 * g) / 3
        cells = [(g, g + k * (ch + g), W - 2 * g, ch) for k in range(3)]
    elif n == 3:
        cw = (W - 3 * g) / 2
        ch = (H - 3 * g) / 2
        cells = [(g, g, cw, H - 2 * g), (2 * g + cw, g, cw, ch), (2 * g + cw, 2 * g + ch, cw, ch)]
    else:
        cw = (W - 3 * g) / 2
        ch = (H - 3 * g) / 2
        cells = [(g, g, cw, ch), (2 * g + cw, g, cw, ch), (g, 2 * g + ch, cw, ch), (2 * g + cw, 2 * g + ch, cw, ch)]
    return cells[:n]


class CollageSource(Source):
    """Split screen of 2-4 photos: cells slide in one after another, each with its own slow push-in."""

    def __init__(self, clip: Clip, W: int, H: int, fps: int, lut_fn):
        super().__init__(clip, W, H, fps)
        bg = tuple(clip.effects.get("collage_bg", (14, 14, 16)))
        self.bg = np.empty((H, W, 3), np.uint8)
        self.bg[:] = bg
        n = len(clip.cells)
        portrait = all(c["src_size"][1] > c["src_size"][0] for c in clip.cells)
        self.rects = collage_layout(W, H, n, portrait)
        self.cells = []
        for k, (cell, (x, y, w, h)) in enumerate(zip(clip.cells, self.rects)):
            iw, ih = cell["src_size"]
            S = 1.08
            cw_px, ch_px = _even(w * S), _even(h * S)
            img = load_image(cell["path"], max_side=int(max(cw_px, ch_px) * 2.2) + 8)
            ih2, iw2 = img.shape[:2]
            cx, cy, ccw, cch = _crop_box(iw2, ih2, w / h, cell["focus"], cell["subject"])
            crop = img[cy:cy + cch, cx:cx + ccw]
            canvas = cv2.resize(crop, (cw_px, ch_px), interpolation=cv2.INTER_AREA if ccw > cw_px else cv2.INTER_CUBIC)
            lut = lut_fn(cell.get("grade", {}))
            if lut is not None:
                canvas = apply_lut(canvas, lut)
            self.cells.append({"canvas": canvas, "rect": (int(round(x)), int(round(y)), int(round(w)), int(round(h))),
                               "delay": float(cell.get("delay", 0.12 * k)), "dir": (-1) ** k,
                               "zoom_in": k % 2 == 0})

    def frame(self, t_local: float) -> np.ndarray:
        out = self.bg.copy()
        u = t_local / self.duration
        for c in self.cells:
            x, y, w, h = c["rect"]
            appear = ease_out_cubic(min(1.0, max(0.0, (t_local - c["delay"]) / 0.35)))
            if appear <= 0.0:
                continue
            canvas = c["canvas"]
            Ch, Cw = canvas.shape[:2]
            z = lerp(1.0, 1.06, u) if c["zoom_in"] else lerp(1.06, 1.0, u)
            s = (w / (Cw / 1.08)) * z
            M = np.float32([[s, 0, w / 2 - s * Cw / 2], [0, s, h / 2 - s * Ch / 2]])
            cell = cv2.warpAffine(canvas, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            if appear < 1.0:
                off = int((1 - appear) * h * 0.18) * c["dir"]
                roi = out[y:y + h, x:x + w]
                shifted = roi.copy()
                if off > 0:
                    shifted[off:] = cell[:h - off]
                elif off < 0:
                    shifted[:h + off] = cell[-off:]
                else:
                    shifted = cell
                out[y:y + h, x:x + w] = cv2.addWeighted(roi, 1 - appear, shifted, appear, 0)
            else:
                out[y:y + h, x:x + w] = cell
        return self.post(out, t_local)


def make_source(clip: Clip, W: int, H: int, fps: int, lut, lut_fn=None) -> Source:
    if clip.kind == "collage":
        return CollageSource(clip, W, H, fps, lut_fn or (lambda _g: lut))
    return (ImageSource if clip.kind == "image" else VideoSource)(clip, W, H, fps, lut)
