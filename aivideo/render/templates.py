"""Motion-graphics templates modelled on popular YouTube vlog edits.

* Intros: minimal vlog title, handwriting write-on, highlight montage title, magazine cover,
  opening curtain, film frame, camcorder OSD.
* Chapter breaks ("중간 넘김"): title card, big numbering, variety-show colour slam, film burn
  typewriter, minimal centre title, camcorder stamp (the lower-third lives in overlays.py).
* Camcorder date stamps, speed badges, end cards (thanks / subscribe / simple / to be continued)
  and a YouTube end-screen hold.

All drawing is done on the RGB frame in place with premultiplied RGBA text images.
"""
from __future__ import annotations

import functools
import math
from datetime import datetime

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..utils import clamp, ease_in_out_cubic, ease_in_out_sine, ease_out_back, ease_out_cubic, ease_out_expo, has_hangul
from .text import blit, draw_rect, render_text, transform

MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def reveal_x(img: np.ndarray, frac: float, soft: float = 0.12) -> np.ndarray:
    """Left-to-right write-on mask applied to a premultiplied RGBA image."""
    if frac >= 1.0:
        return img
    w = img.shape[1]
    x = np.linspace(0, 1, w, dtype=np.float32)
    ramp = np.clip((frac * (1 + soft) - x) / soft, 0, 1)
    return img * ramp[None, :, None]


def reveal_y(img: np.ndarray, frac: float) -> np.ndarray:
    """Bottom-up reveal (text rising out of a mask)."""
    if frac >= 1.0:
        return img
    h = img.shape[0]
    cut = int(round(h * (1 - frac)))
    out = np.zeros_like(img)
    if cut < h:
        out[cut:] = img[: h - cut]
    return out


@functools.lru_cache(maxsize=64)
def shape_patch(kind: str, w: int, h: int, color: tuple, radius: int = 0, width: int = 0) -> np.ndarray:
    """Anti-aliased filled/outlined shapes as premultiplied RGBA (4x supersampled)."""
    ss = 4
    im = Image.new("RGBA", (max(1, w * ss), max(1, h * ss)), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    col = tuple(color) + ((255,) if len(color) == 3 else ())
    box = [0, 0, w * ss - 1, h * ss - 1]
    if kind == "circle":
        d.ellipse(box, fill=col)
    elif kind == "ring":
        d.ellipse(box, outline=col, width=max(1, width * ss))
    elif kind == "round":
        d.rounded_rectangle(box, radius=radius * ss, fill=col)
    elif kind == "round_outline":
        d.rounded_rectangle(box, radius=radius * ss, outline=col, width=max(1, width * ss))
    else:
        d.rectangle(box, fill=col)
    im = im.resize((max(1, w), max(1, h)), Image.LANCZOS)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    arr[..., :3] *= arr[..., 3:4]
    return arr


def hline(frame, cx: float, y: float, half: float, thick: int, color, alpha: float):
    if half > 1:
        draw_rect(frame, cx - half, y - thick / 2, cx + half, y + thick / 2 + 1, color, alpha)


def _fmt_date(ts: datetime | None, lang: str = "ko") -> str:
    ts = ts or datetime.now()
    return f"{ts.year}.{ts.month:02d}.{ts.day:02d}"


def _parse_ts(value) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str) and value:
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return None
    return None


class TemplateMixin:
    """Mixed into overlays.TextLayer (needs self.W, self.H, self.short, self.px, self.style)."""

    # ------------------------------------------------------------------ helpers
    def _fonts_for(self, text: str, hangul_font: str, latin_font: str) -> str:
        return hangul_font if has_hangul(text) else latin_font

    def _fade(self, t, ev, fin=0.35, fout=0.4):
        return clamp((t - ev.start) / fin) * clamp((ev.end - t) / fout)

    def _osd(self, text: str, size_frac: float, color=(255, 255, 255), shadow: float = 0.55):
        size = self.px(size_frac)
        return render_text(text, "osd", size, tuple(color), 0, (0, 0, 0), shadow, None, int(self.W * 0.9), "left",
                           float(size * 0.04), 0.05, (), (255, 255, 255), 1)

    def _film_frame(self, frame, t, alpha: float = 1.0, seed: int = 0):
        """Sprocket strips on both sides + flicker (film intro / chapter)."""
        W, H = self.W, self.H
        strip = int(W * (0.045 if W >= H else 0.07))
        draw_rect(frame, 0, 0, strip, H, (8, 8, 8), 0.92 * alpha)
        draw_rect(frame, W - strip, 0, W, H, (8, 8, 8), 0.92 * alpha)
        hw, hh = int(strip * 0.46), int(strip * 0.32)
        hole = shape_patch("round", hw, hh, (225, 220, 205), max(2, hh // 4))
        step = hh * 2.3
        off = (t * 60.0) % step       # the film runs through the gate
        y = -step + off
        while y < H + step:
            blit(frame, hole, strip / 2, y, 0.85 * alpha)
            blit(frame, hole, W - strip / 2, y, 0.85 * alpha)
            y += step
        rng = np.random.default_rng(int(t * 24) + seed)
        flick = float(rng.uniform(-0.05, 0.05)) * alpha
        if abs(flick) > 0.005:
            frame[:] = cv2.convertScaleAbs(frame, alpha=1 + flick, beta=0)

    def _osd_block(self, frame, t, ts: datetime | None, alpha: float, rec: bool = True, timecode: float | None = None):
        """Camcorder on-screen display: REC dot, battery, timecode, date/time."""
        W, H = self.W, self.H
        m = self.short * 0.05
        red = (255, 58, 48)
        if rec:
            if int(t * 1.6) % 2 == 0:
                r = int(self.px(0.018))
                blit(frame, shape_patch("circle", r * 2, r * 2, red), m + r, m + r * 1.1, alpha)
            img = self._osd("REC", 0.05)
            blit(frame, img, m + self.px(0.045) + img.shape[1] / 2, m + self.px(0.02), alpha)
        # battery
        bw, bh = int(self.px(0.06)), int(self.px(0.028))
        bx, by = W - m - bw, m + self.px(0.006)
        blit(frame, shape_patch("round_outline", bw, bh, (255, 255, 255), max(2, bh // 5), max(1, bh // 9)),
             bx + bw / 2, by + bh / 2, alpha)
        draw_rect(frame, bx + bw, by + bh * 0.3, bx + bw + bh * 0.18, by + bh * 0.7, (255, 255, 255), alpha)
        pad = max(2, bh // 5)
        for k in range(3):
            seg = (bw - pad * 4) / 3
            x0 = bx + pad + k * (seg + pad)
            draw_rect(frame, x0, by + pad, x0 + seg, by + bh - pad, (255, 255, 255), alpha * 0.95)
        if timecode is not None:
            tc = int(timecode)
            frames = int((timecode - tc) * 30)
            txt = f"{tc // 3600:01d}:{(tc // 60) % 60:02d}:{tc % 60:02d}:{frames:02d}"
            img = self._osd(txt, 0.045)
            blit(frame, img, m + img.shape[1] / 2, H - m - img.shape[0] / 2, alpha)
        if ts is not None:
            self._draw_datetime(frame, ts, alpha)

    def _draw_datetime(self, frame, ts: datetime, alpha: float, color=(255, 178, 64)):
        W, H = self.W, self.H
        m = self.short * 0.05
        hour = ts.hour % 12 or 12
        ampm = "AM" if ts.hour < 12 else "PM"
        l1 = self._osd(f"{ampm} {hour:2d}:{ts.minute:02d}", 0.05, color, 0.7)
        l2 = self._osd(f"{MONTHS[ts.month - 1]}. {ts.day:2d} {ts.year}", 0.05, color, 0.7)
        right = W - m - self.letterbox_bar * 0
        bottom = H - m - self.letterbox_bar
        blit(frame, l2, right - l2.shape[1] / 2, bottom - l2.shape[0] / 2, alpha)
        blit(frame, l1, right - l1.shape[1] / 2, bottom - l2.shape[0] * 0.95 - l1.shape[0] / 2, alpha)

    # ------------------------------------------------------------------ intro titles
    def _title_minimal(self, frame, ev, t):
        local, dur = t - ev.start, ev.end - ev.start
        latin = not has_hangul(ev.text)
        font = "serif_i" if latin else "batang"
        size = self.px(0.085 if latin else 0.07)
        img = render_text(ev.text, font, size, (250, 246, 240), 0, (0, 0, 0), 0.45, None, int(self.W * 0.8),
                          "center", float(size * (0.02 if latin else 0.08)), 0.15, (), (255, 255, 255), 2)
        out_k = clamp((local - (dur - 0.55)) / 0.55)
        k = clamp((local - 0.2) / 1.3)
        img = reveal_x(img, ease_in_out_sine(k), 0.25)
        cy = self.H * 0.46 - (1 - ease_out_cubic(clamp((local - 0.2) / 1.4))) * self.short * 0.012
        blit(frame, img, self.W / 2, cy, 1 - out_k)
        lk = ease_out_cubic(clamp((local - 0.9) / 0.8))
        y_line = cy + img.shape[0] / 2 + self.short * 0.012
        hline(frame, self.W / 2, y_line, self.short * 0.07 * lk, max(1, int(self.short * 0.0016)),
              (240, 232, 218), 0.8 * (1 - out_k))
        if ev.sub:
            ss = self.px(0.028)
            sub = render_text(ev.sub.upper() if not has_hangul(ev.sub) else ev.sub, "dodum", ss, (235, 228, 214), 0,
                              (0, 0, 0), 0.5, None, int(self.W * 0.8), "center", float(ss * 0.22), 0.1, (),
                              (255, 255, 255), 1)
            sa = ease_in_out_sine(clamp((local - 1.1) / 0.7)) * (1 - out_k)
            blit(frame, sub, self.W / 2, y_line + self.short * 0.012 + sub.shape[0] / 2, sa)

    def _title_handwriting(self, frame, ev, t):
        st = self.style
        local, dur = t - ev.start, ev.end - ev.start
        size = self.px(0.15 if self.W >= self.H else 0.13)
        img = render_text(ev.text, "pen", size, (255, 255, 255), int(size * 0.03), (40, 30, 25), 0.6, None,
                          int(self.W * 0.86), "center", 0.0, 0.0, (), (255, 255, 255), 2)
        out_k = clamp((local - (dur - 0.45)) / 0.45)
        write = clamp((local - 0.15) / max(0.8, min(1.6, 0.11 * len(ev.text))))
        cy = self.H * 0.45
        blit(frame, reveal_x(img, write, 0.08), self.W / 2, cy, 1 - out_k)
        # a hand-drawn underline swoosh once the words are written
        uk = ease_out_cubic(clamp((local - 0.15 - 0.9 * max(0.8, min(1.6, 0.11 * len(ev.text)))) / 0.5))
        if uk > 0:
            w = img.shape[1] * 0.78
            x0 = self.W / 2 - w / 2
            y0 = cy + img.shape[0] * 0.36
            n = max(2, int(40 * uk))
            xs = np.linspace(0, w * uk, n)
            ys = y0 + np.sin(xs / w * math.pi * 1.4 + 0.3) * self.short * 0.008 - xs / w * self.short * 0.01
            pts = np.stack([x0 + xs, ys], axis=1).astype(np.int32).reshape(-1, 1, 2)
            thick = max(2, int(self.short * 0.007))
            x_lo, x_hi = int(max(0, x0 - thick * 2)), int(min(self.W, x0 + w + thick * 2))
            y_lo, y_hi = int(max(0, ys.min() - thick * 3)), int(min(self.H, ys.max() + thick * 3))
            if x_hi > x_lo and y_hi > y_lo:
                roi = frame[y_lo:y_hi, x_lo:x_hi]
                layer = roi.copy()
                cv2.polylines(layer, [pts - np.array([x_lo, y_lo], np.int32)], False, tuple(int(c) for c in st.accent),
                              thick, cv2.LINE_AA)
                a = 0.95 * (1 - out_k)
                frame[y_lo:y_hi, x_lo:x_hi] = cv2.addWeighted(roi, 1 - a, layer, a, 0)
        if ev.sub:
            ss = self.px(0.06)
            sub = render_text(ev.sub, "pen", ss, (255, 244, 225), 0, (0, 0, 0), 0.6, None, int(self.W * 0.8),
                              "center", 0.0, 0.1, (), (255, 255, 255), 1)
            sa = clamp((local - 1.3) / 0.5) * (1 - out_k)
            blit(frame, sub, self.W / 2, cy + img.shape[0] * 0.5 + ss * 0.9, sa)

    def _title_montage(self, frame, ev, t):
        st = self.style
        local, dur = t - ev.start, ev.end - ev.start
        at = float(ev.extra.get("reveal", 0.5)) * dur
        if local < at:
            return
        k = local - at
        size = self.px(0.13 if self.W >= self.H else 0.11)
        img = render_text(ev.text, st.title_font, size, (255, 255, 255), int(size * 0.05), (0, 0, 0), 0.7, None,
                          int(self.W * 0.88), "center", float(size * 0.02), 0.05, (), st.accent, 2)
        scale = 1.35 - 0.35 * ease_out_expo(clamp(k / 0.35))
        out_k = clamp((local - (dur - 0.3)) / 0.3)
        alpha = clamp(k / 0.08) * (1 - out_k)
        cy = self.H * (0.46 if ev.sub else 0.5)
        if k < 0.12:
            w = 0.5 * (1 - k / 0.12)
            frame[:] = cv2.addWeighted(frame, 1 - w, np.full_like(frame, 255), w, 0)
        blit(frame, transform(img, scale), self.W / 2, cy, alpha)
        if ev.sub:
            ss = self.px(0.04)
            sub = render_text(ev.sub, st.subtitle_font, ss, tuple(st.accent), 0, (0, 0, 0), 0.7, None,
                              int(self.W * 0.8), "center", float(ss * 0.12), 0.1, (), (255, 255, 255), 1)
            blit(frame, sub, self.W / 2, cy + img.shape[0] * 0.5 + ss, clamp((k - 0.25) / 0.3) * (1 - out_k))

    def _title_magazine(self, frame, ev, t):
        st = self.style
        local, dur = t - ev.start, ev.end - ev.start
        out_k = clamp((local - (dur - 0.4)) / 0.4)
        a = 1 - out_k
        W, H = self.W, self.H
        m = self.short * 0.06
        # thin frame
        fk = ease_out_cubic(clamp(local / 0.7))
        th = max(1, int(self.short * 0.002))
        if fk > 0:
            ins = self.short * 0.035
            draw_rect(frame, ins, ins, ins + (W - 2 * ins) * fk, ins + th, (255, 255, 255), 0.8 * a)
            draw_rect(frame, W - ins - (W - 2 * ins) * fk, H - ins - th, W - ins, H - ins, (255, 255, 255), 0.8 * a)
        # header
        ha = clamp((local - 0.2) / 0.4) * a
        vol = render_text(f"VOL.{int(ev.extra.get('vol', 1)):02d}", "bebas", self.px(0.045), (255, 255, 255), 0,
                          (0, 0, 0), 0.5, None, W, "left", float(self.px(0.045) * 0.25), 0.05, (), (255, 255, 255), 1)
        blit(frame, vol, m + vol.shape[1] / 2, m + vol.shape[0] / 2, ha)
        date = ev.extra.get("date") or ""
        if date:
            d = render_text(date, "bebas", self.px(0.04), (255, 255, 255), 0, (0, 0, 0), 0.5, None, W, "left",
                            float(self.px(0.04) * 0.2), 0.05, (), (255, 255, 255), 1)
            blit(frame, d, W - m - d.shape[1] / 2, m + vol.shape[0] / 2, ha)
        # big title, bottom-left, rising out of a mask
        latin = not has_hangul(ev.text)
        font = "bebas" if latin else ("blackhan" if st.title_font in ("bebas", "blackhan") else st.title_font)
        size = self.px(0.2 if latin else 0.12)
        text = ev.text.upper() if latin else ev.text
        img = render_text(text, font, size, (255, 255, 255), 0, (0, 0, 0), 0.55, None, int(W * 0.8), "left",
                          float(size * (0.02 if latin else 0.0)), 0.0, (), (255, 255, 255), 2)
        rk = ease_out_cubic(clamp((local - 0.35) / 0.6))
        x = m + img.shape[1] / 2
        y = H - m * 1.6 - img.shape[0] / 2 - (self.px(0.04) * 1.8 if ev.sub else 0)
        blit(frame, reveal_y(img, rk), x, y, a)
        # accent bar + sub
        bk = ease_out_cubic(clamp((local - 0.7) / 0.5))
        draw_rect(frame, m, y - img.shape[0] / 2 - self.short * 0.02, m + self.short * 0.12 * bk,
                  y - img.shape[0] / 2 - self.short * 0.012, st.accent, a)
        if ev.sub:
            ss = self.px(0.036)
            sub = render_text(ev.sub, st.subtitle_font if st.subtitle_font != "bebas" else "gothic_r", ss,
                              (240, 240, 240), 0, (0, 0, 0), 0.6, None, int(W * 0.8), "left", float(ss * 0.1), 0.1, (),
                              (255, 255, 255), 1)
            blit(frame, sub, m + sub.shape[1] / 2, y + img.shape[0] / 2 + ss * 0.9, clamp((local - 0.9) / 0.4) * a)

    def _title_split(self, frame, ev, t):
        st = self.style
        local, dur = t - ev.start, ev.end - ev.start
        W, H = self.W, self.H
        opening = ease_in_out_cubic(clamp((local - 0.45) / 0.85))
        col = (16, 16, 18)
        top = H / 2 * (1 - opening)
        if top > 0.5:
            draw_rect(frame, 0, 0, W, top, col, 1.0)
            draw_rect(frame, 0, H - top, W, H, col, 1.0)
            # a thin accent seam at the opening edge
            draw_rect(frame, 0, top - 2, W, top, st.accent, 0.9)
            draw_rect(frame, 0, H - top, W, H - top + 2, st.accent, 0.9)
        size = self.px(0.1 if self.W >= self.H else 0.09)
        img = render_text(ev.text, st.title_font, size, (255, 255, 255), 0, (0, 0, 0), 0.6, None, int(W * 0.86),
                          "center", float(size * 0.04), 0.08, (), (255, 255, 255), 2)
        out_k = clamp((local - (dur - 0.4)) / 0.4)
        k = ease_out_cubic(clamp((local - 0.05) / 0.4))
        blit(frame, transform(img, 0.92 + 0.08 * k), W / 2, H * 0.47, k * (1 - out_k))
        if ev.sub:
            ss = self.px(0.034)
            sub = render_text(ev.sub, st.subtitle_font, ss, tuple(st.accent), 0, (0, 0, 0), 0.6, None, int(W * 0.8),
                              "center", float(ss * 0.2), 0.1, (), (255, 255, 255), 1)
            blit(frame, sub, W / 2, H * 0.47 + img.shape[0] * 0.55 + ss * 0.6,
                 clamp((local - 1.0) / 0.4) * (1 - out_k))

    def _title_film(self, frame, ev, t):
        local, dur = t - ev.start, ev.end - ev.start
        out_k = clamp((local - (dur - 0.45)) / 0.45)
        # warm light leak at the head of the intro
        if local < 0.9:
            from .transitions import light_leak

            frame[:] = light_leak(frame, frame, 0.5 + 0.5 * clamp(local / 0.9), seed=11)
        self._film_frame(frame, t, 1.0 - out_k * 0.3, seed=3)
        latin = not has_hangul(ev.text)
        font = "serif_i" if latin else "batang"
        size = self.px(0.085 if latin else 0.072)
        reveal = clamp((local - 0.3) / max(0.6, 0.08 * len(ev.text)))
        n = max(0, int(round(len(ev.text) * reveal)))
        if n:
            img = render_text(ev.text[:n], font, size, (250, 244, 232), 0, (0, 0, 0), 0.6, None, int(self.W * 0.78),
                              "center", float(size * 0.06), 0.12, (), (255, 255, 255), 2)
            blit(frame, img, self.W / 2, self.H * 0.47, 1 - out_k)
        if ev.sub:
            ss = self.px(0.03)
            sub = render_text(ev.sub, "dodum", ss, (230, 205, 160), 0, (0, 0, 0), 0.6, None, int(self.W * 0.7), "center",
                              float(ss * 0.25), 0.1, (), (255, 255, 255), 1)
            blit(frame, sub, self.W / 2, self.H * 0.47 + size * 1.0, clamp((local - 1.2) / 0.5) * (1 - out_k))

    def _title_camcorder(self, frame, ev, t):
        local, dur = t - ev.start, ev.end - ev.start
        out_k = clamp((local - (dur - 0.35)) / 0.35)
        ts = _parse_ts(ev.extra.get("ts"))
        self._osd_block(frame, t, ts, 1 - out_k * 0.2, rec=True, timecode=local)
        if local > 0.4:
            n = max(1, int(round(len(ev.text) * clamp((local - 0.4) / max(0.5, 0.06 * len(ev.text))))))
            txt = ev.text[:n] + ("_" if n < len(ev.text) or int(local * 2.5) % 2 == 0 else "")
            font = "osd" if not has_hangul(ev.text) else "gothic"
            size = self.px(0.1 if font == "osd" else 0.07)
            img = render_text(txt, font, size, (255, 255, 255), 0, (0, 0, 0), 0.6, None, int(self.W * 0.8), "center",
                              float(size * 0.04), 0.1, (), (255, 255, 255), 2, 0.35)
            blit(frame, img, self.W / 2, self.H * 0.48, 1 - out_k)
        if ev.sub and local > 1.0:
            sub = self._osd(ev.sub, 0.045, (255, 220, 120))
            blit(frame, sub, self.W / 2, self.H * 0.48 + self.px(0.08), clamp((local - 1.0) / 0.3) * (1 - out_k))

    # ------------------------------------------------------------------ chapter breaks
    def _chapter_card(self, frame, ev, t):
        st = self.style
        local, dur = t - ev.start, ev.end - ev.start
        out_k = clamp((local - (dur - 0.3)) / 0.3)
        a = 1 - out_k
        size = self.px(0.1 if self.W >= self.H else 0.09)
        latin = not has_hangul(ev.text)
        font = "bebas" if latin and st.title_font in ("bebas", "blackhan") else st.title_font
        text = ev.text.upper() if font == "bebas" else ev.text
        img = render_text(text, font, size, (255, 255, 255), 0, (0, 0, 0), 0.6, None, int(self.W * 0.84), "center",
                          float(size * (0.12 if font == "bebas" else 0.03)), 0.08, (), (255, 255, 255), 2)
        k = ease_out_cubic(clamp(local / 0.4))
        cy = self.H * 0.47 + (1 - k) * self.short * 0.03
        blit(frame, img, self.W / 2, cy, k * a)
        if ev.sub:
            ss = self.px(0.038)
            sub = render_text(ev.sub, "gothic", ss, (240, 236, 228), 0, (0, 0, 0), 0.7, None, int(self.W * 0.8),
                              "center", float(ss * 0.18), 0.1, (), (255, 255, 255), 1)
            sk = clamp((local - 0.18) / 0.35) * a
            y = cy + img.shape[0] * 0.5 + ss * 0.9
            blit(frame, sub, self.W / 2, y, sk)
            lw = self.short * 0.05 * ease_out_cubic(clamp((local - 0.2) / 0.5))
            gap = sub.shape[1] / 2 + ss * 0.8
            th = max(1, int(self.short * 0.0018))
            for sgn in (-1, 1):
                x_in = self.W / 2 + sgn * gap
                draw_rect(frame, min(x_in, x_in + sgn * lw), y - th / 2, max(x_in, x_in + sgn * lw), y + th / 2 + 1,
                          st.accent, sk)

    def _chapter_number(self, frame, ev, t):
        st = self.style
        local, dur = t - ev.start, ev.end - ev.start
        out_k = clamp((local - (dur - 0.3)) / 0.3)
        a = 1 - out_k
        idx = int(ev.extra.get("index", 1))
        num = render_text(f"{idx:02d}", "bebas", self.px(0.3), tuple(st.accent), 0, (0, 0, 0), 0.4, None, self.W,
                          "left", 0.0, 0.0, (), (255, 255, 255), 1)
        k = ease_out_cubic(clamp(local / 0.45))
        m = self.W * 0.1
        nx = m + num.shape[1] / 2 - (1 - k) * self.short * 0.08
        blit(frame, num, nx, self.H / 2, 0.95 * k * a)
        size = self.px(0.075)
        img = render_text(ev.text, st.title_font if st.title_font != "bebas" else "blackhan", size, (255, 255, 255), 0,
                          (0, 0, 0), 0.6, None, int(self.W * 0.55), "left", 0.0, 0.08, (), (255, 255, 255), 2)
        x_text = m + num.shape[1] + self.short * 0.03
        tk = ease_out_cubic(clamp((local - 0.12) / 0.4))
        ty = self.H / 2 - (self.px(0.02) if ev.sub else 0)
        blit(frame, reveal_x(img, tk, 0.2), x_text + img.shape[1] / 2, ty, a)
        if ev.sub:
            ss = self.px(0.032)
            sub = render_text(ev.sub, "gothic_r", ss, (230, 230, 230), 0, (0, 0, 0), 0.6, None, int(self.W * 0.5),
                              "left", float(ss * 0.1), 0.1, (), (255, 255, 255), 1)
            blit(frame, sub, x_text + sub.shape[1] / 2, ty + img.shape[0] / 2 + ss * 0.7,
                 clamp((local - 0.3) / 0.3) * a)

    def _chapter_bold(self, frame, ev, t):
        st = self.style
        local, dur = t - ev.start, ev.end - ev.start
        W, H = self.W, self.H
        # a colour panel wipes in diagonally, holds, then wipes out
        wi = ease_in_out_cubic(clamp(local / 0.22))
        wo = ease_in_out_cubic(clamp((local - (dur - 0.22)) / 0.22))
        col = tuple(int(c) for c in st.accent)
        x_in = (W + H * 0.3) * wi
        x_out = (W + H * 0.3) * wo
        pts = np.array([[x_out - H * 0.3, 0], [x_in, 0], [x_in - H * 0.3, H], [x_out - H * 0.6, H]], np.int32)
        if wi > 0 and wo < 1:
            cv2.fillPoly(frame, [pts], col, cv2.LINE_AA)
        if 0.12 < local < dur - 0.12:
            idx = int(ev.extra.get("index", 1))
            lab = render_text(f"PART {idx}", "bebas", self.px(0.05), (25, 25, 25), 0, (0, 0, 0), 0.0, None, W, "center",
                              float(self.px(0.05) * 0.25), 0.05, (), (255, 255, 255), 1)
            size = self.px(0.13 if W >= H else 0.11)
            img = render_text(ev.text, "blackhan", size, (255, 255, 255), int(size * 0.1), (25, 25, 25), 0.0, None,
                              int(W * 0.86), "center", 0.0, 0.05, (), (255, 255, 255), 2)
            k = clamp((local - 0.12) / 0.16)
            img = transform(img, 0.7 + 0.3 * ease_out_back(k, 2.4))
            a = clamp((local - 0.12) / 0.05) * clamp((dur - 0.12 - local) / 0.08)
            blit(frame, lab, W / 2, H * 0.47 - img.shape[0] / 2 - lab.shape[0] * 0.6, a)
            blit(frame, img, W / 2, H * 0.49, a)
            if ev.sub:
                ss = self.px(0.036)
                sub = render_text(ev.sub, "gothic", ss, (25, 25, 25), 0, (0, 0, 0), 0.0, None, int(W * 0.8), "center",
                                  0.0, 0.1, (), (255, 255, 255), 1)
                blit(frame, sub, W / 2, H * 0.49 + img.shape[0] / 2 + ss, a)

    def _chapter_film(self, frame, ev, t):
        local, dur = t - ev.start, ev.end - ev.start
        out_k = clamp((local - (dur - 0.3)) / 0.3)
        self._film_frame(frame, t, 1.0 - out_k, seed=int(ev.extra.get("index", 1)) * 5)
        latin = not has_hangul(ev.text)
        font = "serif_i" if latin else "batang"
        size = self.px(0.07)
        n = max(0, int(round(len(ev.text) * clamp((local - 0.15) / max(0.4, 0.07 * len(ev.text))))))
        if n:
            img = render_text(ev.text[:n], font, size, (250, 244, 232), 0, (0, 0, 0), 0.6, None, int(self.W * 0.78),
                              "center", float(size * 0.06), 0.1, (), (255, 255, 255), 2)
            blit(frame, img, self.W / 2, self.H * 0.47, 1 - out_k)
        if ev.sub:
            ss = self.px(0.03)
            sub = render_text(ev.sub, "dodum", ss, (230, 205, 160), 0, (0, 0, 0), 0.6, None, int(self.W * 0.7),
                              "center", float(ss * 0.25), 0.1, (), (255, 255, 255), 1)
            blit(frame, sub, self.W / 2, self.H * 0.47 + size * 0.95, clamp((local - 0.6) / 0.4) * (1 - out_k))

    def _chapter_minimal(self, frame, ev, t):
        local = t - ev.start
        a = self._fade(t, ev, 0.6, 0.6)
        latin = not has_hangul(ev.text)
        font = "serif_i" if latin else "batang"
        size = self.px(0.058)
        img = render_text(ev.text, font, size, (252, 248, 240), 0, (0, 0, 0), 0.7, None, int(self.W * 0.7), "center",
                          float(size * 0.06), 0.1, (), (255, 255, 255), 2)
        cy = self.H * 0.46 - self.letterbox_bar * 0.0
        blit(frame, reveal_x(img, ease_in_out_sine(clamp(local / 1.0)), 0.3), self.W / 2, cy, a)
        th = max(1, int(self.short * 0.0016))
        lw = self.short * 0.05 * ease_out_cubic(clamp((local - 0.4) / 0.6))
        gap = img.shape[1] / 2 + self.short * 0.025
        for sgn in (-1, 1):
            x_in = self.W / 2 + sgn * gap
            draw_rect(frame, min(x_in, x_in + sgn * lw), cy - th / 2, max(x_in, x_in + sgn * lw), cy + th / 2 + 1,
                      (245, 238, 225), 0.85 * a)
        if ev.sub:
            ss = self.px(0.026)
            sub = render_text(ev.sub, "dodum", ss, (238, 232, 220), 0, (0, 0, 0), 0.7, None, int(self.W * 0.7),
                              "center", float(ss * 0.22), 0.1, (), (255, 255, 255), 1)
            blit(frame, sub, self.W / 2, cy + img.shape[0] / 2 + ss * 0.8, clamp((local - 0.5) / 0.6) * a)

    def _chapter_stamp(self, frame, ev, t):
        local = t - ev.start
        a = self._fade(t, ev, 0.15, 0.3)
        m = self.short * 0.05
        blink = int(local * 2.5) % 2 == 0 or local > 1.2
        label = ev.text.upper() if not has_hangul(ev.text) else ev.text
        font = "osd" if not has_hangul(label) else "gothic"
        size = self.px(0.075 if font == "osd" else 0.05)
        img = render_text(label + ("_" if blink and local < 1.2 else ""), font, size, (255, 255, 255), 0, (0, 0, 0),
                          0.7, None, int(self.W * 0.7), "left", float(size * 0.04), 0.05, (), (255, 255, 255), 1)
        y = m + self.letterbox_bar + img.shape[0] / 2 + self.px(0.07)
        blit(frame, img, m + img.shape[1] / 2, y, a)
        if ev.sub:
            sub = self._osd(ev.sub, 0.045, (255, 220, 120))
            blit(frame, sub, m + sub.shape[1] / 2, y + img.shape[0] / 2 + sub.shape[0] / 2, a)

    # ------------------------------------------------------------------ stamps & badges
    def _draw_stamp(self, frame, ev, t):
        ts = _parse_ts(ev.extra.get("ts"))
        if ts is None:
            return
        a = self._fade(t, ev, 0.08, 0.08)
        self._draw_datetime(frame, ts, 0.92 * a)
        if ev.extra.get("rec"):
            m = self.short * 0.05
            if int((t - ev.start) * 1.6) % 2 == 0:
                r = int(self.px(0.014))
                blit(frame, shape_patch("circle", r * 2, r * 2, (255, 58, 48)), m + r, m + r + self.letterbox_bar, a)
            img = self._osd("PLAY", 0.042)
            blit(frame, img, m + self.px(0.04) + img.shape[1] / 2, m + self.px(0.015) + self.letterbox_bar, a)

    def _draw_badge(self, frame, ev, t):
        a = self._fade(t, ev, 0.15, 0.2)
        size = self.px(0.034)
        img = render_text(ev.text, "gothic", size, (255, 255, 255), 0, (0, 0, 0), 0.0, (0, 0, 0, 150),
                          int(self.W * 0.4), "center", float(size * 0.06), 0.1, (), (255, 255, 255), 1, 0.0, 0.45)
        m = self.short * 0.045
        blit(frame, img, self.W - m - img.shape[1] / 2, m + img.shape[0] / 2 + self.letterbox_bar, a)

    # ------------------------------------------------------------------ outro variants
    def _outro_simple(self, frame, ev, t):
        local = t - ev.start
        a = self._fade(t, ev, 0.8, 0.5)
        latin = not has_hangul(ev.text)
        size = self.px(0.075 if latin else 0.062)
        img = render_text(ev.text, "serif_i" if latin else "batang", size, (250, 246, 238), 0, (0, 0, 0), 0.5, None,
                          int(self.W * 0.8), "center", float(size * 0.08), 0.1, (), (255, 255, 255), 2)
        cy = self.H * 0.47
        blit(frame, img, self.W / 2, cy, a)
        lw = self.short * 0.05 * ease_out_cubic(clamp((local - 0.4) / 0.8))
        hline(frame, self.W / 2, cy + img.shape[0] / 2 + self.short * 0.015, lw, max(1, int(self.short * 0.0016)),
              (240, 232, 218), 0.8 * a)

    def _outro_continue(self, frame, ev, t):
        st = self.style
        local = t - ev.start
        a = self._fade(t, ev, 0.5, 0.5)
        size = self.px(0.07)
        img = render_text(ev.text, st.title_font if st.title_font != "bebas" else "blackhan", size, (255, 255, 255), 0,
                          (0, 0, 0), 0.6, None, int(self.W * 0.8), "center", 0.0, 0.1, (), (255, 255, 255), 2)
        cy = self.H * 0.45
        blit(frame, img, self.W / 2, cy, a)
        tbc = render_text("TO BE CONTINUED", "bebas", self.px(0.045), tuple(st.accent), 0, (0, 0, 0), 0.5, None,
                          self.W, "center", float(self.px(0.045) * 0.2), 0.05, (), (255, 255, 255), 1)
        k = ease_out_cubic(clamp((local - 0.5) / 0.6))
        blit(frame, reveal_x(tbc, k, 0.15), self.W / 2, cy + img.shape[0] / 2 + tbc.shape[0], a)

    def _outro_subscribe(self, frame, ev, t):
        st = self.style
        local = t - ev.start
        k = ease_out_cubic(clamp(local / 0.6))
        alpha = k * clamp((ev.end - t) / 0.5)
        size = self.px(0.075 if st.name in ("viral", "shorts") else 0.065)
        font = st.title_font if st.title_font != "bebas" or not has_hangul(ev.text) else "myeongjo"
        img = render_text(ev.text, font, size, (255, 255, 255), 0, (0, 0, 0), 0.6, None, int(self.W * 0.84), "center",
                          0.0, 0.12, (), (255, 255, 255), 2)
        cy = self.H * 0.42 + (1 - k) * self.H * 0.03
        blit(frame, img, self.W / 2, cy, alpha)
        ss = self.px(0.042)
        ko = has_hangul(ev.text) or self.lang == "ko"
        pills = [(("구독" if ko else "SUBSCRIBE"), (230, 33, 23, 240), (255, 255, 255)),
                 (("좋아요" if ko else "LIKE"), (255, 255, 255, 235), (25, 25, 25)),
                 (("알림 설정" if ko else "NOTIFY"), (255, 255, 255, 235), (25, 25, 25))]
        imgs = [render_text(txt, "gothic", ss, fg, 0, (0, 0, 0), 0.0, bg, int(self.W * 0.5), "center", 0.0, 0.1, (),
                            (255, 255, 255), 1, 0.0, 0.7) for txt, bg, fg in pills]
        gap = ss * 0.8
        total = sum(i.shape[1] for i in imgs) + gap * (len(imgs) - 1)
        x = self.W / 2 - total / 2
        y = cy + img.shape[0] / 2 + ss * 2.0
        for n, pim in enumerate(imgs):
            pk = ease_out_back(clamp((local - 0.5 - n * 0.18) / 0.35), 2.0)
            pa = clamp((local - 0.5 - n * 0.18) / 0.12) * clamp((ev.end - t) / 0.5)
            blit(frame, transform(pim, max(0.01, 0.5 + 0.5 * pk)), x + pim.shape[1] / 2, y, pa)
            x += pim.shape[1] + gap

    def _draw_endscreen(self, frame, ev, t):
        a = self._fade(t, ev, 0.6, 0.4)
        if a <= 0:
            return
        # darken and soften so YouTube's end-screen cards sit on a calm background
        frame[:] = cv2.convertScaleAbs(frame, alpha=1 - 0.35 * a, beta=0)
        if ev.text:
            ss = self.px(0.04)
            img = render_text(ev.text, "gothic", ss, (255, 255, 255), 0, (0, 0, 0), 0.6, None, int(self.W * 0.8),
                              "center", float(ss * 0.05), 0.1, (), (255, 255, 255), 1)
            blit(frame, img, self.W / 2, self.H * 0.14, a)
